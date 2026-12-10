"""Tests for mudm-serve: loopback default, path containment, CORS, listings and the Host check.

No sockets are opened, except by the one keep-alive test, which binds a loopback port.
"""

import gzip
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from mudm_tools import serve

_UNSET = object()


class _FakeSocket:
    def __init__(self, request: bytes):
        self._in = io.BytesIO(request)
        self.out = bytearray()

    def makefile(self, mode="rb", *args, **kwargs):
        return self._in

    def sendall(self, data):
        self.out += bytes(data)


def _request(
    handler_cls,
    path: str,
    method: str = "GET",
    host=_UNSET,
    headers: list[tuple[str, str]] = (),
) -> tuple[int, bytes]:
    """Raw response bytes for one request; `host=None` sends no Host header."""
    lines = [f"{method} {path} HTTP/1.1"]
    if host is _UNSET:
        host = "127.0.0.1:8080"
    if host is not None:
        lines.append(f"Host: {host}")
    lines += [f"{k}: {v}" for k, v in headers]
    sock = _FakeSocket(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
    handler_cls(sock, ("127.0.0.1", 0), server=None)
    raw = bytes(sock.out)
    status = int(raw.split(b"\r\n", 1)[0].split()[1])
    return status, raw


def _split(raw: bytes) -> tuple[list[tuple[str, str]], bytes]:
    """(lower-cased name, value) header pairs and the body of a response."""
    head, _, body = raw.partition(b"\r\n\r\n")
    pairs = []
    for line in head.decode("latin-1").split("\r\n")[1:]:
        name, _, value = line.partition(":")
        pairs.append((name.strip().lower(), value.strip()))
    return pairs, body


def _header(raw: bytes, name: str) -> list[str]:
    """Every value of one header in a response."""
    return [v for n, v in _split(raw)[0] if n == name.lower()]


def _add_sub_index(served) -> None:
    """A viewer folder `sub/` that has an index page."""
    sub = served.root / "viewer" / "sub"
    sub.mkdir(exist_ok=True)
    (sub / "index.html").write_text("<html>sub</html>")


@pytest.fixture
def served(tmp_path):
    # Served roots sit two levels below tmp_path and a secret is planted at every ancestor level,
    # so any traversal that escapes a root lands on an existing file.
    base = tmp_path / "a" / "b"
    files = {
        "a/b/viewer/index.html": "<html></html>",
        "a/b/viewer/js/main.js": "//js",
        "a/b/viewer2d/index.html": "<html>2d</html>",
        "a/b/tiles/pyramids.json": "[]",
        "a/b/tiles/ds/features.json": "{}",
        "a/b/tiles/ds/3dtiles/tileset.json": "{}",
        "a/b/tiles/ds/neuroglancer/info": "{}",
        "a/b/tiles2d/a/metadata.json": "{}",
        "secret.txt": "TOPSECRET",
        "a/secret.txt": "TOPSECRET",
        "a/b/secret.txt": "TOPSECRET",
    }
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    names = (
        "tiles_base",
        "tiles2d_base",
        "viewer_dir",
        "viewer_2d_dir",
        "cors_origin",
        "allowed_hosts",
    )
    saved = {n: serve.TileHandler.__dict__.get(n, _UNSET) for n in names}
    serve.TileHandler.tiles_base = str(base / "tiles")
    serve.TileHandler.tiles2d_base = str(base / "tiles2d")
    serve.TileHandler.viewer_dir = str(base / "viewer")
    serve.TileHandler.viewer_2d_dir = str(base / "viewer2d")
    yield SimpleNamespace(tiles=base / "tiles", root=base)
    for n, v in saved.items():
        if v is not _UNSET:
            setattr(serve.TileHandler, n, v)
        elif n in serve.TileHandler.__dict__:
            delattr(serve.TileHandler, n)


def test_default_host_is_loopback():
    assert serve.build_parser().parse_args(["--tiles-base", "x"]).host == "127.0.0.1"


def test_main_binds_given_host(monkeypatch, served):
    recorded = []

    class FakeServer:
        def __init__(self, address, handler):
            recorded.append(address)

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(serve, "ThreadingHTTPServer", FakeServer)
    argv = ["--tiles-base", str(served.tiles), "--viewer-dir", str(served.root / "viewer")]
    assert serve.main([*argv, "--host", "0.0.0.0", "--port", "9999"]) == 0
    assert recorded == [("0.0.0.0", 9999)]


@pytest.mark.parametrize(
    "path",
    [
        "/tiles/../../secret.txt",
        "/tiles/%2e%2e/%2e%2e/secret.txt",
        "/../secret.txt",
        "/js/..%2f..%2fsecret.txt",
        "/2d/../../secret.txt",
        "/tiles2d/../secret.txt",
        "/neuroglancer/ds/../../../secret.txt",
        "/tiles/ds/..%5c..%5csecret.txt",
    ],
)
def test_traversal_is_refused(served, path):
    status, body = _request(serve.TileHandler, path)
    assert status == 404 and b"TOPSECRET" not in body


@pytest.mark.parametrize("prefix", ["/tiles/ds/", "/neuroglancer/ds/", "/tiles2d/", "/2d/"])
def test_absolute_path_join_is_refused(served, tmp_path, prefix):
    # A double slash makes the rest absolute, and os.path.join then drops the root.
    status, body = _request(serve.TileHandler, prefix + str(tmp_path / "secret.txt"))
    assert status == 404 and b"TOPSECRET" not in body


@pytest.mark.parametrize(
    "path",
    ["/", "/js/main.js", "/tiles/pyramids.json", "/tiles/ds/features.json", "/tiles/ds/tileset.json"],
)
def test_regular_paths_still_served(served, path):
    assert _request(serve.TileHandler, path)[0] == 200


@pytest.fixture
def linked(served, tmp_path):
    # A dataset folder symlinked into tiles_base, with a secret planted next to the link TARGET:
    # the OS resolves '..' after following the link, so an escape lands on that secret.
    real = tmp_path / "elsewhere" / "linked"
    (real / "3dtiles").mkdir(parents=True)
    (real / "sub").mkdir()
    (real / "features.json").write_text("{}")
    (real / "3dtiles" / "tileset.json").write_text("{}")
    (tmp_path / "elsewhere" / "secret.txt").write_text("TOPSECRET")
    os.symlink(real, served.tiles / "linked")
    return served


@pytest.mark.parametrize("path", ["/tiles/linked/features.json", "/tiles/linked/tileset.json"])
def test_symlinked_dataset_dir_is_served(linked, path):
    assert _request(serve.TileHandler, path)[0] == 200


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize(
    "path",
    [
        "/tiles/linked/..%2fsecret.txt",
        "/tiles/linked/..%5csecret.txt",
        "/tiles/linked/%2e%2e/secret.txt",
        "/tiles/linked/sub/../../secret.txt",
    ],
)
def test_escape_through_symlinked_dataset_is_refused(linked, capsys, path, method):
    status, body = _request(serve.TileHandler, path, method)
    assert status == 404 and b"TOPSECRET" not in body
    assert "refused" in capsys.readouterr().err


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("path", ["/tiles/ds/%00", "/tiles/ds/a%00b"])
def test_nul_byte_is_refused(served, capsys, path, method):
    assert _request(serve.TileHandler, path, method)[0] == 404
    assert "refused" in capsys.readouterr().err


@pytest.mark.parametrize(
    "path",
    ["/tiles/ds/./features.json", "/tiles/linked/./features.json", "/./js/main.js", "/tiles/ds/"],
)
def test_translate_path_returns_the_normalised_path_it_checks(linked, path):
    handler = serve.TileHandler.__new__(serve.TileHandler)
    fs_path = handler.translate_path(path)
    norm = os.path.normpath(os.path.abspath(fs_path))
    assert fs_path == (norm + os.sep if path.endswith("/") else norm)
    assert handler._is_contained(path)


@pytest.mark.parametrize("name", ["a..b.json", "v1.2.3.json"])
def test_names_containing_dots_still_served(served, name):
    (served.tiles / "ds" / name).write_text("{}")
    assert _request(serve.TileHandler, f"/tiles/ds/{name}")[0] == 200


def test_refusal_is_logged(served, capsys):
    assert _request(serve.TileHandler, "/../secret.txt")[0] == 404
    assert "refused" in capsys.readouterr().err


def _run_main(monkeypatch, served, *extra):
    """Run main() with a server that stops at once; TileHandler is configured as in a real run."""

    class FakeServer:
        def __init__(self, address, handler):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(serve, "ThreadingHTTPServer", FakeServer)
    argv = ["--tiles-base", str(served.tiles), "--viewer-dir", str(served.root / "viewer")]
    assert serve.main([*argv, *extra]) == 0


# --- CORS is opt-in ---------------------------------------------------------------------------


@pytest.mark.parametrize("configured", [False, True])
def test_no_cors_header_by_default(monkeypatch, served, configured):
    assert serve.build_parser().parse_args(["--tiles-base", "x"]).cors is None
    if configured:
        _run_main(monkeypatch, served)
    for path in ["/", "/js/main.js", "/tiles/ds/features.json", "/tiles2d/datasets.json"]:
        status, raw = _request(serve.TileHandler, path)
        assert status == 200
        assert _header(raw, "Access-Control-Allow-Origin") == []


def test_cors_star_with_flag(monkeypatch, served):
    assert serve.build_parser().parse_args(["--tiles-base", "x", "--cors"]).cors == "*"
    _run_main(monkeypatch, served, "--cors")
    status, raw = _request(serve.TileHandler, "/tiles/ds/features.json")
    assert status == 200
    assert _header(raw, "Access-Control-Allow-Origin") == ["*"]


def test_cors_specific_origin(monkeypatch, served):
    _run_main(monkeypatch, served, "--cors", "https://viewer.example.org")
    status, raw = _request(serve.TileHandler, "/tiles/ds/features.json")
    assert status == 200
    assert _header(raw, "Access-Control-Allow-Origin") == ["https://viewer.example.org"]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "null",
        "viewer.example.org",
        "https://viewer.example.org/",
        "https://a.example\r\nX: 1",
        "https://viewer.example.org:65536",
    ],
)
def test_cors_value_must_be_an_origin(value):
    with pytest.raises(SystemExit):
        serve.build_parser().parse_args(["--tiles-base", "x", "--cors", value])


@pytest.mark.parametrize(
    "value, origin",
    [
        ("https://viewer.example.org:443", "https://viewer.example.org"),
        ("http://viewer.example.org:80", "http://viewer.example.org"),
        ("HTTPS://Viewer.Example.org:0443", "https://viewer.example.org"),
        ("http://[::1]:80", "http://[::1]"),
        ("https://viewer.example.org:8443", "https://viewer.example.org:8443"),
        ("https://viewer.example.org:08443", "https://viewer.example.org:8443"),
        ("http://viewer.example.org:443", "http://viewer.example.org:443"),
        ("https://viewer.example.org:80", "https://viewer.example.org:80"),
    ],
)
def test_cors_origin_drops_default_port(value, origin):
    # Browsers send the origin without the scheme's default port, so the header must match that.
    assert serve.build_parser().parse_args(["--tiles-base", "x", "--cors", value]).cors == origin


@pytest.mark.parametrize(
    "method, path, status",
    [
        ("GET", "/../secret.txt", 404),
        ("GET", "/tiles/ds/missing.json", 404),
        ("HEAD", "/js/", 404),
        ("GET", "/sub", 301),
        ("OPTIONS", "/", 501),
        ("POST", "/", 501),
    ],
)
def test_non_200_responses_have_no_cors_header_by_default(served, method, path, status):
    _add_sub_index(served)
    got, raw = _request(serve.TileHandler, path, method)
    assert got == status
    assert _header(raw, "Access-Control-Allow-Origin") == []


# --- Cross-Origin-Resource-Policy -------------------------------------------------------------


@pytest.mark.parametrize("cors", [None, "*"])
@pytest.mark.parametrize(
    "method, path, host, status",
    [
        ("GET", "/", "127.0.0.1:8080", 200),
        ("HEAD", "/js/main.js", "127.0.0.1:8080", 200),
        ("GET", "/tiles/ds/t.glb", "127.0.0.1:8080", 200),
        ("GET", "/tiles2d/datasets.json", "127.0.0.1:8080", 200),
        ("HEAD", "/tiles2d/datasets.json", "127.0.0.1:8080", 200),
        ("GET", "/sub", "127.0.0.1:8080", 301),
        ("GET", "/../secret.txt", "127.0.0.1:8080", 404),
        ("GET", "/tiles/ds/missing.json", "127.0.0.1:8080", 404),
        ("GET", "/js/", "127.0.0.1:8080", 404),
        ("OPTIONS", "/", "127.0.0.1:8080", 501),
        ("GET", "/", "evil.example", 421),
    ],
)
def test_corp_same_origin_on_every_response(served, monkeypatch, cors, method, path, host, status):
    # A page on another origin cannot embed a served file (an <img> or <script> load would tell
    # whether it exists). CORS-mode fetches ignore this header, so it is sent with --cors too.
    monkeypatch.setattr(serve.TileHandler, "cors_origin", cors, raising=False)
    _add_sub_index(served)
    (served.tiles / "ds" / "3dtiles" / "t.glb").write_bytes(b"glTF" + bytes(64))
    got, raw = _request(
        serve.TileHandler, path, method, host=host, headers=[("Accept-Encoding", "gzip")]
    )
    assert got == status
    assert _header(raw, "Cross-Origin-Resource-Policy") == ["same-origin"]


# --- No directory listings --------------------------------------------------------------------


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("path", ["/tiles/ds/", "/neuroglancer/ds/", "/js/", "/js"])
def test_folder_without_index_is_404(served, capsys, path, method):
    status, raw = _request(serve.TileHandler, path, method)
    assert status == 404
    assert b"href=" not in raw and b"Directory listing" not in raw
    assert "refused" in capsys.readouterr().err


def test_folder_with_index_is_served(served):
    _add_sub_index(served)
    status, raw = _request(serve.TileHandler, "/sub/")
    assert status == 200 and _split(raw)[1] == b"<html>sub</html>"


def test_folder_with_index_without_slash_redirects(served):
    _add_sub_index(served)
    status, raw = _request(serve.TileHandler, "/sub")
    assert status == 301
    assert _header(raw, "Location") == ["/sub/"]
    assert b"<html>sub</html>" not in raw


def test_datasets_json_still_served(served):
    status, raw = _request(serve.TileHandler, "/tiles2d/datasets.json")
    assert status == 200
    body = _split(raw)[1]
    assert json.loads(body) == [{"id": "a", "name": "a"}]
    assert _header(raw, "Content-Length") == [str(len(body))]


def test_datasets_json_lists_tilejson_or_metadata_folders(served):
    # A folder is a dataset when it holds tilejson.json (the muDM descriptor) or metadata.json; the
    # name comes from tilejson.json first, then metadata.json, then the folder. A folder with
    # neither, and a file at the top level, are not listed.
    base = served.root / "tiles2d"
    files = {
        "b/tilejson.json": '{"name": "Stack B"}',
        "c/raster/0/0/0.png": "",
        "d/metadata.json": '{"name": "Meta D"}',
        "e/tilejson.json": '{"name": "Descriptor E"}',
        "e/metadata.json": '{"name": "Meta E"}',
        "f/tilejson.json": "{}",
        "g/metadata.json": '{"name": null}',
        "h.json": "{}",
    }
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    status, raw = _request(serve.TileHandler, "/tiles2d/datasets.json")
    assert status == 200
    assert json.loads(_split(raw)[1]) == [
        {"id": "a", "name": "a"},
        {"id": "b", "name": "Stack B"},
        {"id": "d", "name": "Meta D"},
        {"id": "e", "name": "Descriptor E"},
        {"id": "f", "name": "f"},
        {"id": "g", "name": "g"},
    ]


# --- Host header check ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "localhost:8080",
        "127.0.0.1",
        "127.0.0.1:8080",
        "[::1]",
        "[::1]:8080",
        "LocalHost:8080",
        "[0:0:0:0:0:0:0:1]",
        "[0:0:0:0:0:0:0:1]:8080",
        "localhost \t",
    ],
)
def test_host_header_allowed(served, host):
    assert _request(serve.TileHandler, "/", host=host)[0] == 200


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "evil.example:8080",
        "127.0.0.1.evil.example",
        "localhost.evil.example:8080",
        "localhost:8080:80",
        "[::1",
        "",
        None,
        "localhost.",
        "localhost.:8080",
        "[::ffff:127.0.0.1]",
        "localhost\xa0",
        "localhost\x85",
        "127.0.0.1\xa0:8080",
    ],
)
def test_host_header_refused_421(served, monkeypatch, capsys, host, method):
    monkeypatch.setattr(serve.TileHandler, "cors_origin", "*", raising=False)
    status, raw = _request(serve.TileHandler, "/", method, host=host)
    assert status == 421
    assert _split(raw)[1] == (b"" if method == "HEAD" else b"Misdirected Request\n")
    assert _header(raw, "Access-Control-Allow-Origin") == []
    assert "refused" in capsys.readouterr().err


def test_duplicate_host_header_refused(served):
    status, raw = _request(serve.TileHandler, "/", headers=[("Host", "evil.example")])
    assert status == 421 and b"<html></html>" not in raw


@pytest.mark.parametrize("path", [b"/", b"/js/main.js"])
def test_http09_request_refused(served, capsys, path):
    # HTTP/0.9 has no headers (the stdlib sets a plain dict), so there is no Host: refused, and
    # the reply is the bare 421 body (HTTP/0.9 has no status line or headers).
    sock = _FakeSocket(b"GET " + path + b"\r\n")
    serve.TileHandler(sock, ("127.0.0.1", 0), server=None)  # must not raise
    assert bytes(sock.out) == b"Misdirected Request\n"
    assert "refused" in capsys.readouterr().err


def test_allow_host_flag(monkeypatch, served):
    assert _request(serve.TileHandler, "/", host="viewer-box.lan:8080")[0] == 421
    _run_main(monkeypatch, served, "--allow-host", "viewer-box.lan", "--allow-host", "10.0.0.7")
    for host in ["viewer-box.lan:8080", "VIEWER-BOX.LAN", "10.0.0.7:8080", "localhost:8080"]:
        assert _request(serve.TileHandler, "/", host=host)[0] == 200
    assert _request(serve.TileHandler, "/", host="other-box.lan:8080")[0] == 421


def test_bound_host_is_allowed(monkeypatch, served):
    _run_main(monkeypatch, served, "--host", "192.168.0.9")
    assert _request(serve.TileHandler, "/", host="192.168.0.9:8080")[0] == 200


@pytest.mark.parametrize(
    "value", ["viewer-box.lan:8080", "", "a/b", "http://viewer-box.lan", "viewer-box.lan\xa0"]
)
def test_allow_host_value_must_be_a_name(value):
    with pytest.raises(SystemExit):
        serve.build_parser().parse_args(["--tiles-base", "x", "--allow-host", value])


# --- Small serve fixes ------------------------------------------------------------------------


def test_refuse_logs_escaped_path(served, capsys):
    status, _ = _request(serve.TileHandler, "/../\x1b[31mred")
    assert status == 404
    err = capsys.readouterr().err
    assert "\x1b" not in err and "/../%1B[31mred refused" in err


@pytest.mark.parametrize(
    "path, host, expected",
    [
        ("/../\x1b[31mred", "127.0.0.1:8080", "GET /../%1B[31mred refused"),
        ("/../a\x9bb\x7f", "127.0.0.1:8080", "GET /../a%9Bb%7F refused"),
        ("/", "evil\x1b[31m.example", "Host evil%1B[31m.example not allowed"),
    ],
)
def test_refusal_escapes_control_characters_itself(served, monkeypatch, path, host, expected):
    # Python 3.11.0's log_message writes the message unescaped, so the refusals escape it.
    logged = []
    monkeypatch.setattr(
        serve.TileHandler, "log_message", lambda self, fmt, *args: logged.append(fmt % args)
    )
    _request(serve.TileHandler, path, host=host)
    refusals = [m for m in logged if "refused" in m]
    assert len(refusals) == 1 and expected in refusals[0]
    assert not any(ord(c) < 0x20 or 0x7F <= ord(c) < 0xA0 for c in refusals[0])


def test_head_datasets_json_single_response(served):
    status, raw = _request(serve.TileHandler, "/tiles2d/datasets.json", "HEAD")
    assert status == 200
    assert raw.count(b"HTTP/1.") == 1
    assert _split(raw)[1] == b""
    get_body = _split(_request(serve.TileHandler, "/tiles2d/datasets.json")[1])[1]
    assert _header(raw, "Content-Length") == [str(len(get_body))]


@pytest.mark.parametrize(
    "path", ["/tiles/ds/t.glb", "/tiles2d/datasets.json", "/tiles/ds/features.json", "/js/main.js"]
)
@pytest.mark.parametrize("encoding", ["gzip", "identity"])
def test_headers_not_duplicated(served, monkeypatch, path, encoding):
    monkeypatch.setattr(serve.TileHandler, "cors_origin", "*", raising=False)
    (served.tiles / "ds" / "3dtiles" / "t.glb").write_bytes(b"glTF" + bytes(64))
    status, raw = _request(serve.TileHandler, path, headers=[("Accept-Encoding", encoding)])
    assert status == 200
    assert _header(raw, "Access-Control-Allow-Origin") == ["*"]
    assert len(_header(raw, "Cache-Control")) == 1


def test_glb_check_ignores_query(served):
    glb = b"glTF" + bytes(256)
    (served.tiles / "ds" / "3dtiles" / "t.glb").write_bytes(glb)
    status, raw = _request(
        serve.TileHandler, "/tiles/ds/t.glb?v=2", headers=[("Accept-Encoding", "gzip")]
    )
    assert status == 200
    assert _header(raw, "Content-Encoding") == ["gzip"]
    assert _header(raw, "Cache-Control") == ["public, max-age=86400"]
    assert gzip.decompress(_split(raw)[1]) == glb


def test_unparsable_request_line_gets_400(served):
    # parse_request answers before self.path is set; end_headers must not depend on it.
    sock = _FakeSocket(b"GARBAGE\r\n\r\n")
    serve.TileHandler(sock, ("127.0.0.1", 0), server=None)
    raw = bytes(sock.out)
    assert raw.split(b"\r\n", 1)[0].split()[1] == b"400"
    assert _header(raw, "Cross-Origin-Resource-Policy") == ["same-origin"]
    assert _header(raw, "Access-Control-Allow-Origin") == []


# --- Concurrent keep-alive server -------------------------------------------------------------


def test_handler_speaks_http_1_1():
    assert serve.TileHandler.protocol_version == "HTTP/1.1"
    assert serve.ThreadingHTTPServer.__name__ == "ThreadingHTTPServer"


def test_keep_alive_serves_two_requests_on_one_connection(served):
    """One HTTP/1.1 connection: the file twice, then a refusal (which closes it, as send_error does). With reconnects off, HTTP/1.0 would fail the second request."""
    import http.client, threading
    server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.TileHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.connect()
        conn.auto_open = 0   # a closed connection raises on the next request instead of reconnecting
        for path, status in (("/tiles/ds/features.json", 200), ("/tiles/ds/features.json", 200), ("/../secret.txt", 404)):
            conn.request("GET", path)
            resp = conn.getresponse()
            resp.read()
            assert resp.status == status
            assert resp.getheader("Content-Length") is not None
            if status == 200:
                assert not resp.will_close   # HTTP/1.0, or Connection: close, would end the connection here
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_compressed_cache_is_locked():
    src = (Path(serve.__file__)).read_text(encoding="utf-8")
    assert "_COMP_LOCK = threading.Lock()" in src
    body = src[src.index("def _serve_compressed("):src.index("def _serve_2d_datasets_json(")]
    assert "with _COMP_LOCK:" in body


# --- byte ranges ---------------------------------------------------------------------------------

_RANGE_BYTES = b"0123456789"


def _range_file(served) -> str:
    (served.tiles / "ds" / "blob.bin").write_bytes(_RANGE_BYTES)
    return "/tiles/ds/blob.bin"


def test_range_first_bytes(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", "bytes=0-3")])
    assert status == 206
    assert _split(raw)[1] == b"0123"
    assert _header(raw, "Content-Range") == ["bytes 0-3/10"]
    assert _header(raw, "Content-Length") == ["4"]
    assert _header(raw, "Accept-Ranges") == ["bytes"]


def test_range_open_end(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", "bytes=4-")])
    assert status == 206
    assert _split(raw)[1] == b"456789"
    assert _header(raw, "Content-Range") == ["bytes 4-9/10"]
    assert _header(raw, "Content-Length") == ["6"]


def test_range_suffix(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", "bytes=-3")])
    assert status == 206
    assert _split(raw)[1] == b"789"
    assert _header(raw, "Content-Range") == ["bytes 7-9/10"]


def test_range_end_is_clamped(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", "bytes=8-99")])
    assert status == 206
    assert _split(raw)[1] == b"89"
    assert _header(raw, "Content-Range") == ["bytes 8-9/10"]


def test_range_unsatisfiable(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", "bytes=10-")])
    assert status == 416
    assert _header(raw, "Content-Range") == ["bytes */10"]
    assert _header(raw, "Content-Length") == ["0"]
    assert _split(raw)[1] == b""


def test_multi_range_served_whole(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", "bytes=0-1,3-4")])
    assert status == 200
    assert _split(raw)[1] == _RANGE_BYTES
    assert _header(raw, "Content-Range") == []


def test_head_advertises_ranges(served):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, "HEAD")
    assert status == 200
    assert _header(raw, "Accept-Ranges") == ["bytes"]
    assert _split(raw)[1] == b""


def test_range_on_glb_is_raw(served):
    (served.tiles / "ds" / "3dtiles" / "t.glb").write_bytes(b"glTF" + bytes(64))
    status, raw = _request(
        serve.TileHandler,
        "/tiles/ds/t.glb",
        headers=[("Accept-Encoding", "gzip"), ("Range", "bytes=0-1")],
    )
    assert status == 206
    assert _header(raw, "Content-Encoding") == []
    assert _split(raw)[1] == b"gl"


def test_range_ignored_for_datasets_json(served):
    status, raw = _request(
        serve.TileHandler, "/tiles2d/datasets.json", headers=[("Range", "bytes=0-1")]
    )
    assert status == 200
    assert _header(raw, "Content-Range") == []


@pytest.mark.parametrize("value", ["bytes=a-b", "bytes=5-2", "items=0-1", "bytes=0-1,", "bytes=-"])
def test_malformed_range_served_whole(served, value):
    url = _range_file(served)
    status, raw = _request(serve.TileHandler, url, headers=[("Range", value)])
    assert status == 200
    assert _split(raw)[1] == _RANGE_BYTES


def test_range_on_missing_file_is_404(served):
    status, _ = _request(serve.TileHandler, "/tiles/ds/nope.bin", headers=[("Range", "bytes=0-1")])
    assert status == 404
