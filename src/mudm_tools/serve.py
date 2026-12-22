#!/usr/bin/env python3
"""HTTP server for muDM tile viewers.

Serves 3D Tiles (GLB) or 2D vector tiles (MVT/PBF) with on-the-fly
Brotli/gzip compression, concurrently (one thread per connection) and over
keep-alive HTTP/1.1 connections. Bundles both the Three.js 3D viewer and the
deck.gl 2D viewer (with its Leaflet page at `leaflet.html`) as package data.

Usage:
    mudm-serve --tiles-base output/                    # 3D viewer (default)
    mudm-serve --tiles-base output/ --viewer 2d        # 2D viewer
    mudm-serve --tiles-base output/ --viewer-dir ./my-viewer  # custom viewer

The bundled viewers load data from the same server, so no CORS header is sent unless
`--cors` asks for one, and every response says `Cross-Origin-Resource-Policy: same-origin`
so that other sites cannot embed the files. Folders are never listed, and a request whose
Host header is not an allowed name is refused (421) as a defence against DNS rebinding.

Regular files answer a single `Range: bytes=...` request with 206 (or 416 when it cannot be
satisfied), as an object store would, and every response says `Accept-Ranges: bytes`. A malformed
or multi-range header gets the whole file; a ranged `.glb` is sent raw, not compressed.
"""

import argparse
import gzip as _gzip
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import threading
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal

try:
    import brotli

    _HAS_BROTLI = True
except ImportError:
    _HAS_BROTLI = False

# Serve .mjs as JavaScript — browsers reject ES module scripts with a non-JS MIME, which would blank the
# viewer (both viewers top-level `import` a .mjs). Python 3.11+ maps it; register explicitly for robustness.
mimetypes.add_type("text/javascript", ".mjs")

_VIEWERS_DIR = Path(__file__).resolve().parent / "viewers"

# Compressed file cache
_COMP_CACHE: dict[tuple, tuple[bytes, str]] = {}
_CACHE_MAX_BYTES = 512 * 1024 * 1024
_cache_total = 0
# Guards every read and write of _COMP_CACHE and _cache_total (requests run in threads).
_COMP_LOCK = threading.Lock()

# Generated on request, not read from disk.
_DATASETS_JSON = "/tiles2d/datasets.json"

# Host names always accepted in the Host header (compared lower-case, IPv6 in brackets).
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]"})
_MISDIRECTED_BODY = b"Misdirected Request\n"
# Host header: a name or a bracketed IPv6 literal, then an optional port.
_HOST_HEADER_RE = re.compile(r"(\[[^\]]*\]|[^:\[\]]*)(?::[0-9]*)?")
_HOST_NAME_RE = re.compile(r"[a-z0-9_]([a-z0-9_.-]*[a-z0-9_])?")
# A serialised origin: scheme://host[:port], with no path.
_ORIGIN_RE = re.compile(r"[a-z][a-z0-9+.-]*://([a-z0-9_.-]+|\[[0-9a-f:.]+\])(:[0-9]{1,5})?")
# Browsers serialise an origin without its scheme's default port.
_DEFAULT_PORTS = {"http": 80, "https": 443}
# Sent on every response: another origin may not embed the files (<img>, <script>, ...), which
# would reveal whether a file exists. CORS-mode fetches ignore it, so --cors clients still work.
_CORP_HEADER = ("Cross-Origin-Resource-Policy", "same-origin")
# C0 and C1 control characters and DEL, the set the standard request log escapes, percent-encoded
# instead: no backslash, so that log's own escaping (Python 3.11.1+) does not double it.
_LOG_ESCAPES = str.maketrans({c: f"%{c:02X}" for c in (*range(0x20), *range(0x7F, 0xA0))})


def _log_safe(text: str) -> str:
    """Client-supplied text for a log line, control characters percent-encoded."""
    return text.translate(_LOG_ESCAPES)


def _host_key(name: str) -> str | None:
    """A host name as the Host check compares it: lower-case, IPv6 in brackets; None if invalid."""
    name = name.strip(" \t").lower()  # HTTP's optional whitespace only, never Unicode spaces
    if not name.isascii():
        return None
    bare = name[1:-1] if name.startswith("[") and name.endswith("]") else name
    if ":" in bare:  # an IPv6 literal
        try:
            return f"[{ipaddress.IPv6Address(bare).compressed}]"
        except ValueError:
            return None
    return name if _HOST_NAME_RE.fullmatch(name) else None


def _allow_host_arg(value: str) -> str:
    """argparse type for --allow-host: a host name or address without a port."""
    key = _host_key(value)
    if key is None:
        raise argparse.ArgumentTypeError(
            f"not a host name or address (give it without a scheme or port): {value!r}"
        )
    return key


def _cors_arg(value: str) -> str:
    """argparse type for --cors: '*' or one origin such as https://viewer.example.org.

    The port is written as browsers send it: without leading zeros, and dropped when it is the
    scheme's default (https://x.org:443 becomes https://x.org), so the header can match.
    """
    if value == "*":
        return value
    origin = value.lower()
    m = _ORIGIN_RE.fullmatch(origin)
    port = int(m.group(2)[1:]) if m and m.group(2) else None
    if not m or (port is not None and port > 65535):
        raise argparse.ArgumentTypeError(
            f"not '*' or an origin such as https://viewer.example.org (no path): {value!r}"
        )
    if port is not None:
        scheme = origin.split("://", 1)[0]
        origin = origin[: m.start(2)] + ("" if port == _DEFAULT_PORTS.get(scheme) else f":{port}")
    return origin


def get_viewer_dir(name: str) -> Path:
    """Get the path to a bundled viewer by name ('3d' or '2d')."""
    mapping = {
        "3d": _VIEWERS_DIR / "viewer3d",
        "2d": _VIEWERS_DIR / "viewer2d",
    }
    d = mapping.get(name)
    if d is None or not d.exists():
        available = [k for k, v in mapping.items() if v.exists()]
        raise ValueError(f"Unknown viewer '{name}'. Available: {available}")
    return d


VIEWER_FILE_LIST = "viewer-files.json"

_VERSION_RE = re.compile(r"[A-Za-z0-9._-]+")
# Static import / re-export statement: starts a line, no '(' before `from` (so dynamic
# `import(...)` never matches); the braces may span lines. Group 3 is the specifier.
_JS_FROM_RE = re.compile(
    r"""(^[ \t]*(?:import|export)\b[^;'"`()]*?\bfrom\s*)(['"])([^'"\n]+)\2""", re.MULTILINE
)
_JS_BARE_RE = re.compile(r"""(^[ \t]*import\s*)(['"])([^'"\n]+)\2""", re.MULTILINE)
_HTML_SCRIPT_RE = re.compile(r"""(<script\b[^>]*?\ssrc\s*=\s*)(["'])([^"'\n]+)\2""", re.IGNORECASE)


def _stamp_js(text: str, version: str) -> str:
    def fix(m: re.Match) -> str:
        spec = m.group(3)
        if (
            not spec.startswith(("./", "../"))
            or "?" in spec
            or "#" in spec
            or "vendor" in spec.split("/")
        ):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{spec}?v={version}{m.group(2)}"

    return _JS_BARE_RE.sub(fix, _JS_FROM_RE.sub(fix, text))


def _stamp_html(text: str, version: str) -> str:
    def fix(m: re.Match) -> str:
        src = m.group(3)
        if (
            "#" in src
            or src.startswith("/")
            or re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", src)
            or "vendor" in src.split("?", 1)[0].split("/")
        ):
            return m.group(0)
        path, _, query = src.partition("?")
        if not path.endswith((".js", ".mjs")):
            return m.group(0)
        if not query:
            new = f"{path}?v={version}"
        else:
            parts = query.split("&")
            if not any(q == "v" or q.startswith("v=") for q in parts):
                return m.group(0)
            new = path + "?" + "&".join(
                f"v={version}" if (q == "v" or q.startswith("v=")) else q for q in parts
            )
        return f"{m.group(1)}{m.group(2)}{new}{m.group(2)}"

    return _HTML_SCRIPT_RE.sub(fix, text)


_HTML_LINK_RE = re.compile(r"""<link\b[^>]*?\shref\s*=\s*(["'])([^"'\n]+)\1""", re.IGNORECASE)
_HTML_IMPORTMAP_RE = re.compile(
    r"""<script\b[^>]*\btype\s*=\s*["']importmap["'][^>]*>(.*?)</script>""", re.IGNORECASE | re.DOTALL
)
_JS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
# A module asked for while the page runs: `import('./x.js')`, also through the viewer's `withVersion(`.
_JS_DYNAMIC_RE = re.compile(r"""\bimport\s*\(\s*(?:withVersion\s*\(\s*)?(['"])(\.{1,2}/[^'"\n]+)\1""")
# A file addressed beside the script (a worker) or beside the page.
_JS_URL_RE = re.compile(
    r"""\bnew\s+URL\s*\(\s*(?:withVersion\s*\(\s*)?(['"])([^'"\n]+)\1[^\n;]*?\b(import\.meta\.url|document\.baseURI)"""
)
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")


def _local_path(ref: str) -> str | None:
    """The file part of a reference a page or script makes to a file of the viewer, or None when it
    points elsewhere (another site, a data URL, an address from the site's root)."""
    if not ref or ref.startswith(("/", "#")) or _SCHEME_RE.match(ref):
        return None
    return ref.split("?", 1)[0].split("#", 1)[0] or None


def missing_viewer_files(kind: str, root: str | Path | None = None) -> list[str]:
    """Return the local files the bundled viewer `kind` ('3d' or '2d') names but does not hold.

    An empty list means the viewer is complete. A viewer with a file missing still serves its page;
    it fails in the browser, so a packaging check calls this (the release smoke test does). `root`
    checks a copy of the viewer in another folder instead of the bundled one.

    Looked at: in every `*.html` of the viewer's folder the script `src` values, the `<link href>`
    values and the targets of the import map; in every `.js`/`.mjs` file (unit tests `*.test.mjs`
    left out) the static imports and re-exports, `import('./x.js')`, and `new URL('x', import.meta.url)`
    or `new URL('x', document.baseURI)`. A name that is not a path (`three`) is looked up in the
    page's import map. References to other sites and query strings are ignored.

    Each entry reads `<file>: <reference>`, both relative to the viewer's folder, with
    ` -> <file>` after a name that the import map resolves, and `(not in the page's import map)`
    after one it does not. The list is sorted.
    """
    base = Path(root) if root is not None else get_viewer_dir(kind)
    base = base.resolve()
    missing: set[str] = set()
    imports: dict[str, str] = {}

    def rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(base).as_posix()
        except ValueError:
            return path.as_posix()

    for page in sorted(base.glob("*.html")):
        html = page.read_text(encoding="utf-8")
        refs = [m.group(3) for m in _HTML_SCRIPT_RE.finditer(html)]
        refs += [m.group(2) for m in _HTML_LINK_RE.finditer(html)]
        for ref in refs:
            local = _local_path(ref)
            if local is not None and not (base / local).is_file():
                missing.add(f"{page.name}: {local}")
        for block in _HTML_IMPORTMAP_RE.finditer(html):
            try:
                mapped = json.loads(block.group(1)).get("imports", {})
            except (ValueError, AttributeError):
                continue
            for name, target in mapped.items():
                local = _local_path(str(target))
                if local is None:
                    continue
                local = local[2:] if local.startswith("./") else local
                imports[name] = local
                there = (base / local).is_dir() if name.endswith("/") else (base / local).is_file()
                if not there:
                    missing.add(f"{page.name}: {local}")

    def mapped_file(spec: str) -> str | None:
        if spec in imports:
            return imports[spec]
        prefixes = [k for k in imports if k.endswith("/") and spec.startswith(k)]
        if not prefixes:
            return None
        key = max(prefixes, key=len)
        return imports[key] + spec[len(key) :]

    for script in sorted(p for p in base.rglob("*") if p.suffix in (".js", ".mjs")):
        if script.name.endswith(".test.mjs") or not script.is_file():
            continue
        text = _JS_BLOCK_COMMENT_RE.sub("", script.read_text(encoding="utf-8", errors="replace"))
        here = rel(script)
        specs = [m.group(3) for m in _JS_FROM_RE.finditer(text)] + [m.group(3) for m in _JS_BARE_RE.finditer(text)]
        for found in _JS_DYNAMIC_RE.finditer(text):
            line = text[text.rfind("\n", 0, found.start()) + 1 : found.start()]
            if "//" not in line:
                specs.append(found.group(2))
        for spec in specs:
            if spec.startswith(("./", "../")):
                local = _local_path(spec)
                if local is not None and not (script.parent / local).is_file():
                    missing.add(f"{here}: {local}")
            elif _local_path(spec) is not None:  # a bare name: the page's import map says where it is
                target = mapped_file(spec.split("?", 1)[0])
                if target is None:
                    missing.add(f"{here}: {spec} (not in the page's import map)")
                elif not (base / target).is_file():
                    missing.add(f"{here}: {spec} -> {target}")
        for found in _JS_URL_RE.finditer(text):
            line = text[text.rfind("\n", 0, found.start()) + 1 : found.start()]
            local = _local_path(found.group(2))
            if "//" in line or local is None:
                continue
            folder = script.parent if found.group(3) == "import.meta.url" else base
            if not (folder / local).is_file():
                missing.add(f"{here}: {local}")
    return sorted(missing)


def export_viewer(kind: str, dest: str | Path, version: str | None = None) -> Path:
    """Copy the bundled viewer `kind` ('3d' or '2d') to `dest` for publishing; return the file list's path.

    `dest` must not exist or be an empty folder (else FileExistsError). Copied: every file except
    `*.test.mjs`, `__pycache__` folders and dot-files. With `version` (letters, digits, '.', '_',
    '-'), only the copy gets the version token: relative non-vendor `.js`/`.mjs` script `src`
    values in `*.html` get `?v=<version>`, or, when they already carry a `v=` query parameter,
    that value is replaced (other parameters kept; a query without `v=` is left alone; sources
    through `vendor/` are never stamped; the import map is untouched). Static relative imports/re-exports
    (`from './x.js'`, `import './x.js'`) in `*.js`/`*.mjs` outside `vendor/` get `?v=<version>`. Bare specifiers,
    anything through `vendor/`, dynamic `import()`, `new Worker` and specifiers that already have
    a query are left alone (in JS); files under `vendor/` are byte-identical. Text is handled as UTF-8
    with newlines preserved. The file list `viewer-files.json` is
    `{"viewer", "version", "files"}`, `files` being every copied file as a sorted POSIX path
    relative to `dest` (the list itself excluded). `dest` inside the packaged viewer is refused
    (ValueError). If anything fails while writing, what this call created is removed again.
    """
    if version is not None and not _VERSION_RE.fullmatch(version):
        raise ValueError(f"version must match [A-Za-z0-9._-]+: {version!r}")
    src = get_viewer_dir(kind)  # ValueError for an unknown kind
    out = Path(dest)
    if out.resolve().is_relative_to(src.resolve()):
        raise ValueError(f"destination is inside the packaged viewer: {out}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"destination exists and is not an empty folder: {out}")
    created_dest = not out.exists()
    # Topmost missing folder, so a failed call removes every parent it created too.
    top = out
    while not top.parent.exists():
        top = top.parent
    try:
        out.mkdir(parents=True, exist_ok=True)
        files = []
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src)
            if not p.is_file() or p.name.endswith(".test.mjs"):
                continue
            if any(part == "__pycache__" or part.startswith(".") for part in rel.parts):
                continue
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            data = p.read_bytes()
            if version is not None and "vendor" not in rel.parts[:-1]:
                if p.suffix == ".html":
                    data = _stamp_html(data.decode("utf-8"), version).encode("utf-8")
                elif p.suffix in (".js", ".mjs"):
                    data = _stamp_js(data.decode("utf-8"), version).encode("utf-8")
            target.write_bytes(data)
            files.append(rel.as_posix())
        listing = out / VIEWER_FILE_LIST
        listing.write_text(
            json.dumps({"viewer": kind, "version": version, "files": sorted(files)}, indent=2) + "\n",
            encoding="utf-8",
        )
    except BaseException:
        if created_dest:
            shutil.rmtree(top, ignore_errors=True)
        else:
            for child in out.iterdir():
                shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink()
        raise
    return listing


class TileHandler(SimpleHTTPRequestHandler):
    # Keep-alive: every response must carry Content-Length (or close the connection).
    protocol_version = "HTTP/1.1"
    tiles_base: str = ""
    tiles2d_base: str = ""
    viewer_dir: str = ""
    viewer_2d_dir: str = ""
    # Access-Control-Allow-Origin value; None sends no CORS header (same-origin viewers only).
    cors_origin: str | None = None
    # Names accepted in the Host header (see _host_key); anything else gets 421.
    allowed_hosts: frozenset[str] = _LOOPBACK_HOSTS
    # A folder is served only through its index.html; it is never listed.
    index_pages = ("index.html",)

    @staticmethod
    def _clean_url_path(path: str) -> str:
        """Drop query/fragment, percent-decode once, and treat backslashes as separators."""
        path = path.split("?", 1)[0].split("#", 1)[0]
        return urllib.parse.unquote(path).replace("\\", "/")

    def _root_for(self, path: str) -> str:
        """Folder that the route for an already-cleaned URL path maps into."""
        if path == "/tiles/pyramids.json" or path.startswith(("/neuroglancer/", "/tiles/")):
            return self.tiles_base
        if path == "/2d" or path.startswith("/2d/"):
            return self.viewer_2d_dir
        if path.startswith("/tiles2d/"):
            return self.tiles2d_base
        return self.viewer_dir

    def _is_contained(self, url_path: str) -> bool:
        """True when the URL maps to a location inside the folder its route serves."""
        path = self._clean_url_path(url_path)
        # A NUL cannot be opened. A '..' segment is refused outright: the OS resolves it after
        # following a symlinked folder, so it could leave the root past the lexical check.
        if "\x00" in path or ".." in path.split("/"):
            return False
        if path == _DATASETS_JSON:
            return True  # generated response, not a file
        root = self._root_for(path)
        if not root:
            return False
        try:
            target = os.path.normpath(self.translate_path(url_path))
            norm_root = os.path.normpath(os.path.abspath(root))
            # Lexical containment: a symlinked dataset folder inside the root is served.
            return os.path.commonpath([target, norm_root]) == norm_root
        except ValueError:
            return False

    def translate_path(self, path: str) -> str:
        """Absolute, normalised file path for a URL, so the path checked is the path opened."""
        fs_path = self._map_path(path)
        if not fs_path:
            return fs_path
        norm = os.path.abspath(fs_path)
        # Keep a trailing separator: the base handler answers 404 for a file path that ends in one.
        if fs_path.endswith(("/", os.sep)) and not norm.endswith(os.sep):
            norm += os.sep
        return norm

    def _map_path(self, path: str) -> str:
        """File path for a URL path, per route (not yet normalised)."""
        path = self._clean_url_path(path)

        # Tile manifest
        if path == "/tiles/pyramids.json":
            return os.path.join(self.tiles_base, "pyramids.json")

        # Neuroglancer routes
        if path.startswith("/neuroglancer/"):
            rel = path[len("/neuroglancer/") :]
            parts = rel.split("/", 1)
            pyramid_id = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            return os.path.join(self.tiles_base, pyramid_id, "neuroglancer", rest)

        # 3D tile data
        if path.startswith("/tiles/"):
            rel = path[len("/tiles/") :]
            parts = rel.split("/", 1)
            pyramid_id = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            root_path = os.path.join(self.tiles_base, pyramid_id, rest)
            if os.path.isfile(root_path):
                return root_path
            return os.path.join(self.tiles_base, pyramid_id, "3dtiles", rest)

        # 2D viewer routes
        if path == "/2d" or path == "/2d/":
            if self.viewer_2d_dir:
                return os.path.join(self.viewer_2d_dir, "index.html")

        if path.startswith("/2d/"):
            if self.viewer_2d_dir:
                rel = path[4:]
                asset = os.path.join(self.viewer_2d_dir, rel)
                if os.path.isfile(asset):
                    return asset

        # 2D tile data (datasets.json is generated by do_GET/do_HEAD)
        if path == _DATASETS_JSON:
            return ""

        if path.startswith("/tiles2d/") and self.tiles2d_base:
            rel = path[len("/tiles2d/") :]
            tile_path = os.path.join(self.tiles2d_base, rel)
            if os.path.isfile(tile_path):
                return tile_path

        # Root → primary viewer
        if path == "/":
            return os.path.join(self.viewer_dir, "index.html")

        # Viewer assets
        rel = path.lstrip("/")
        return os.path.join(self.viewer_dir, rel)

    def _host_values(self) -> list[str]:
        """Every Host header value; none for HTTP/0.9, where the stdlib sets headers to a dict."""
        get_all = getattr(self.headers, "get_all", None)
        return (get_all("Host") or []) if get_all else []

    def _request_host(self) -> str | None:
        """Host header name without its port (see _host_key); None if missing, repeated or bad."""
        values = self._host_values()
        if len(values) != 1:
            return None
        m = _HOST_HEADER_RE.fullmatch(values[0].strip(" \t"))
        return _host_key(m.group(1)) if m else None

    def _is_bare_folder(self, fs_path: str) -> bool:
        """True for a folder without an index page: it gets 404, never a listing."""
        return os.path.isdir(fs_path) and not any(
            os.path.isfile(os.path.join(fs_path, name)) for name in self.index_pages
        )

    def _admit(self) -> bool:
        """Check the Host header, then the path; on failure send the refusal and return False."""
        if self._request_host() not in self.allowed_hosts:
            self._refuse_host()
            return False
        url_path = self.path
        if not self._is_contained(url_path) or self._is_bare_folder(self.translate_path(url_path)):
            self._refuse()
            return False
        return True

    def _refuse(self) -> None:
        # Escaped here: log_message itself escapes only from Python 3.11.1.
        self.log_message("%s %s refused", self.command, _log_safe(self.path))
        self.send_error(HTTPStatus.NOT_FOUND)

    def _refuse_host(self) -> None:
        """421 with a fixed body and no CORS or cache headers, for a Host that is not allowed."""
        self.log_message(
            "%s %s refused: Host %s not allowed (see --allow-host)",
            self.command,
            _log_safe(self.path),
            _log_safe(", ".join(self._host_values() or ["missing"])),
        )
        self.send_response(HTTPStatus.MISDIRECTED_REQUEST)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(_MISDIRECTED_BODY)))
        self.send_header("Connection", "close")
        self.send_header(*_CORP_HEADER)
        self.close_connection = True
        super().end_headers()  # the base method: of the headers this class adds, only CORP
        if self.command != "HEAD":
            self.wfile.write(_MISDIRECTED_BODY)

    def list_directory(self, path):
        """Never list a folder (send_head calls this for a folder without an index page)."""
        self._refuse()
        return None

    def do_HEAD(self):
        if not self._admit():
            return
        if self._clean_url_path(self.path) == _DATASETS_JSON:
            self._serve_2d_datasets_json()
            return
        super().do_HEAD()

    def do_GET(self):
        if not self._admit():
            return
        path = self._clean_url_path(self.path)
        if path == _DATASETS_JSON:
            self._serve_2d_datasets_json()
            return
        file_path = self.translate_path(self.path)

        range_header = self.headers.get("Range")
        if range_header and os.path.isfile(file_path):
            size = os.path.getsize(file_path)
            spec = _parse_range(range_header, size)
            if spec == "unsatisfiable":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if spec is not None:
                self._serve_range(file_path, spec)
                return

        if not range_header and path.endswith(".glb") and os.path.isfile(file_path):
            accept = self.headers.get("Accept-Encoding", "")
            if (_HAS_BROTLI and "br" in accept) or "gzip" in accept:
                self._serve_compressed(file_path, accept)
                return

        super().do_GET()

    def _serve_range(self, file_path: str, spec: tuple[int, int]) -> None:
        """206 with the inclusive byte range `spec`, streamed in 1 MiB reads."""
        start, end = spec
        length = end - start + 1
        try:
            f = open(file_path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        with f:
            size = os.fstat(f.fileno()).st_size
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(file_path))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _serve_compressed(self, file_path: str, accept: str):
        global _cache_total
        can_br = _HAS_BROTLI and "br" in accept
        preferred = "br" if can_br else "gzip"
        cache_key = (file_path, preferred)

        with _COMP_LOCK:
            cached = _COMP_CACHE.get(cache_key)
        if cached is not None:
            comp_data, encoding = cached
        else:
            with open(file_path, "rb") as f:
                raw = f.read()
            if preferred == "br":
                comp_data, encoding = brotli.compress(raw, quality=5), "br"
            else:
                comp_data, encoding = _gzip.compress(raw, compresslevel=6), "gzip"
            with _COMP_LOCK:
                if cache_key not in _COMP_CACHE and _cache_total + len(comp_data) < _CACHE_MAX_BYTES:
                    _COMP_CACHE[cache_key] = (comp_data, encoding)
                    _cache_total += len(comp_data)

        self.send_response(200)
        self.send_header("Content-Type", "model/gltf-binary")
        self.send_header("Content-Length", str(len(comp_data)))
        self.send_header("Content-Encoding", encoding)
        self.send_header("Vary", "Accept-Encoding")
        self.end_headers()  # adds the CORS and Cache-Control headers
        self.wfile.write(comp_data)

    def _serve_2d_datasets_json(self):
        """The generated dataset list; HEAD gets the same headers without the body."""
        import json as _json

        datasets = []
        base = Path(self.tiles2d_base) if self.tiles2d_base else None
        if base and base.exists():
            for d in sorted(base.iterdir()):
                # A dataset folder holds tilejson.json (the muDM descriptor) or the older
                # metadata.json; the name comes from the first of them that has one, else the folder.
                descriptors = [p for p in (d / "tilejson.json", d / "metadata.json") if p.is_file()]
                if not descriptors:
                    continue
                names = [_json.loads(p.read_text()).get("name") for p in descriptors]
                datasets.append({"id": d.name, "name": next((n for n in names if n), d.name)})

        body = _json.dumps(datasets).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def end_headers(self):
        """Add CORP, Accept-Ranges, the CORS header (only with --cors) and Cache-Control, once per response."""
        self.send_header(*_CORP_HEADER)
        self.send_header("Accept-Ranges", "bytes")
        if self.cors_origin:
            self.send_header("Access-Control-Allow-Origin", self.cors_origin)
        # self.path is unset when the request line could not be parsed.
        path = self._clean_url_path(getattr(self, "path", ""))
        if path.endswith(".glb"):
            self.send_header("Cache-Control", "public, max-age=86400")
        elif path.endswith((".js", ".mjs", ".html", ".json", ".css")):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def _parse_range(value: str, size: int) -> tuple[int, int] | None | Literal["unsatisfiable"]:
    """Inclusive (first, last) of a single `bytes=` range, None to serve the whole file, or "unsatisfiable"."""
    value = value.strip()
    if not value.startswith("bytes="):
        return None
    m = re.fullmatch(r"(\d*)\s*-\s*(\d*)", value[len("bytes="):].strip())
    if not m or (not m.group(1) and not m.group(2)):
        return None
    first, last = m.group(1), m.group(2)
    if not first:  # suffix: the last n bytes
        n = int(last)
        if n == 0 or size == 0:
            return "unsatisfiable"
        return (max(size - n, 0), size - 1)
    a = int(first)
    if last and int(last) < a:
        return None
    if a >= size:
        return "unsatisfiable"
    return (a, min(int(last), size - 1) if last else size - 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve muDM tile viewer")
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Bind address (default: 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=8080, help="Port (default: 8080)")
    parser.add_argument(
        "--tiles-base", type=str, required=True, help="Directory containing pyramids.json"
    )
    parser.add_argument(
        "--tiles2d-base", type=str, default="", help="Directory containing 2D tile datasets"
    )
    parser.add_argument(
        "--viewer",
        type=str,
        default="3d",
        choices=["3d", "2d"],
        help="Bundled viewer to use (default: 3d)",
    )
    parser.add_argument(
        "--viewer-dir", type=str, default=None, help="Custom viewer directory (overrides --viewer)"
    )
    parser.add_argument(
        "--cors",
        nargs="?",
        const="*",
        default=None,
        type=_cors_arg,
        metavar="ORIGIN",
        help="Let pages from another origin read the served files: bare --cors sends "
        "Access-Control-Allow-Origin: *, --cors ORIGIN sends that origin (default: no CORS header)",
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        type=_allow_host_arg,
        metavar="NAME",
        help="Also accept requests whose Host header names NAME (repeatable). localhost, "
        "127.0.0.1, [::1] and the --host address are always accepted; other names get 421.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    tiles_base = os.path.abspath(args.tiles_base)

    if args.viewer_dir:
        viewer_dir = os.path.abspath(args.viewer_dir)
    else:
        viewer_dir = str(get_viewer_dir(args.viewer))

    viewer_2d_dir = ""
    if args.viewer == "3d":
        # Also make 2D viewer available at /2d/ if it exists
        try:
            viewer_2d_dir = str(get_viewer_dir("2d"))
        except ValueError:
            pass

    manifest = os.path.join(tiles_base, "pyramids.json")
    if not os.path.isfile(manifest):
        print(f"WARNING: No pyramids.json in {tiles_base}")

    if not os.path.isfile(os.path.join(viewer_dir, "index.html")):
        print(f"ERROR: No index.html in {viewer_dir}")
        return 1

    TileHandler.tiles_base = tiles_base
    TileHandler.tiles2d_base = os.path.abspath(args.tiles2d_base) if args.tiles2d_base else ""
    TileHandler.viewer_dir = viewer_dir
    TileHandler.viewer_2d_dir = viewer_2d_dir
    TileHandler.cors_origin = args.cors
    bound = _host_key(args.host)
    TileHandler.allowed_hosts = _LOOPBACK_HOSTS.union(args.allow_host, [bound] if bound else [])

    comp = "Brotli" if _HAS_BROTLI else "gzip (install 'brotli' for better compression)"
    print(f"Compression: {comp}")
    print(f"Viewer:      http://{args.host}:{args.port} ({args.viewer})")
    if viewer_2d_dir:
        print(f"2D Viewer:   http://{args.host}:{args.port}/2d/")
    print(f"Tiles:       {tiles_base}")
    if TileHandler.tiles2d_base:
        print(f"2D Tiles:    {TileHandler.tiles2d_base}")
    if args.cors:
        print(f"CORS:        {args.cors}")
    print("Press Ctrl+C to stop")

    server = ThreadingHTTPServer((args.host, args.port), TileHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
