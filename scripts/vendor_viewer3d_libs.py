"""Vendor Three.js and the Draco decoder into the packaged 3D viewer (offline use).

Usage: python scripts/vendor_viewer3d_libs.py

Downloads from the jsDelivr npm mirror, follows relative imports of the add-ons the
viewer uses, and writes js/vendor/MANIFEST.json ({path relative to js/vendor: sha256}).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path, PurePosixPath

THREE_VERSION = "0.171.0"
BASE = f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/"
VENDOR = (
    Path(__file__).resolve().parents[1]
    / "src" / "mudm_tools" / "viewers" / "viewer3d" / "js" / "vendor"
)
ENTRIES = [
    "build/three.module.js",
    "build/three.core.js",
    "examples/jsm/controls/OrbitControls.js",
    "examples/jsm/loaders/GLTFLoader.js",
    "examples/jsm/loaders/DRACOLoader.js",
    "examples/jsm/libs/meshopt_decoder.module.js",
    "LICENSE",
]
# (path in the npm package, path under vendor/)
DRACO = [
    ("examples/jsm/libs/draco/draco_decoder.wasm", "draco/draco_decoder.wasm"),
    ("examples/jsm/libs/draco/draco_wasm_wrapper.js", "draco/draco_wasm_wrapper.js"),
]
_IMPORT_RE = re.compile(r"""(?:from\s+|import\s*\(?\s*)['"](\.{1,2}/[^'"]+)['"]""")


def fetch(rel: str) -> bytes:
    with urllib.request.urlopen(BASE + rel, timeout=60) as r:
        return r.read()


def _norm(rel: str) -> str:
    parts: list[str] = []
    for p in rel.split("/"):
        if p == "..":
            parts.pop()
        elif p != ".":
            parts.append(p)
    return "/".join(parts)


def main() -> None:
    for d in (VENDOR / "three", VENDOR / "draco"):
        if d.exists():
            shutil.rmtree(d)
    files: dict[str, bytes] = {}  # path relative to vendor/ -> bytes
    queue = list(ENTRIES)
    seen: set[str] = set()
    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        body = fetch(rel)
        files["three/" + rel] = body
        if rel.endswith(".js"):
            for spec in _IMPORT_RE.findall(body.decode("utf-8")):
                queue.append(_norm(str(PurePosixPath(rel).parent / spec)))
    for rel, dest in DRACO:
        files[dest] = fetch(rel)
    manifest = {}
    for rel, body in sorted(files.items()):
        out = VENDOR / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(body)
        manifest[rel] = hashlib.sha256(body).hexdigest()
    (VENDOR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for rel, body in sorted(files.items()):
        print(f"{len(body):>9}  {rel}")


if __name__ == "__main__":
    main()
