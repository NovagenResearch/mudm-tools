"""3D viewer, WebGPU renderer: pure logic run in JavaScriptCore through ``tests/jsc/gpu_harness.js``.

The harness runs once per session and prints one ``PASS <name>`` or ``FAIL <name> :: <detail>`` line per
check; one test per name in ``REQUIRED`` asserts it passed. Later tasks append names to ``REQUIRED``.
Skipped without the jsc binary, or without the Rust extension that builds the tile fixtures.

Fixture folder handed to the harness (built once per session):

- ``tiles/<id>/`` for ``raw`` (``none``), ``mo`` (``meshopt``), ``q14`` (``meshopt-q14``), all zoom 0, and
  ``pyr`` (``meshopt-q14``, zooms 0-1); each holds ``3dtiles/`` (with ``tileset.json``), ``features.json`` and
  ``tilejson3d.json``.
- ``tiles/cat/``: ``pyr`` in the catalog layout (``tileset.json`` at the dataset root, content paths
  prefixed ``3dtiles/``).
- ``tiles/pyramids.json`` and ``tiles/expected.json`` (world box and area of each feature).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("mudm_tools._rs")

JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
HARNESS = Path(__file__).resolve().parent / "jsc" / "gpu_harness.js"
JS_DIR = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d" / "js"

REQUIRED = [
    "boot-forced-webgl",
    "boot-no-gpu",
    "boot-no-adapter",
    "boot-no-manifest",
    "boot-draco",
    "boot-volume",
    "boot-optin",
    "boot-default",
    "boot-no-descriptor",
    "boot-version",
    "boot-with-version",
    "boot-fallback-url",
    "boot-dataset-url",
    "boot-pick-pyramid",
    "boot-descriptor-names",
    "ft-ids",
    "ft-base-colours",
    "ft-highlight",
    "ft-colour-by",
    "ft-colour-reset",
    "ft-highlight-unknown",
    "ft-parse-hsl",
    "ft-parse-forms",
    "ft-name-rule",
    "worker-raw-features",
    "worker-raw-box",
    "worker-raw-area",
    "worker-mo-features",
    "worker-mo-box",
    "worker-mo-area",
    "worker-q14-features",
    "worker-q14-box",
    "worker-q14-area",
    "worker-layouts",
    "worker-index-kinds",
    "worker-slot-in-vertex",
    "worker-indices-in-range",
    "worker-padding",
    "worker-feature-id-unset",
    "worker-extras",
    "worker-origin",
    "worker-smooth-normals",
    "worker-no-normals-by-default",
    "worker-split-bytes",
    "worker-split-slots",
    "worker-layout-pages",
    "worker-base-offsets",
    "worker-oversize-skipped",
    "worker-lines-points",
    "worker-empty",
    "worker-not-glb",
    "worker-draco",
    "worker-rotation",
    "worker-byte-positions",
    "worker-strip-mode",
    "worker-name-rule",
    "worker-no-extras",
    "worker-multi-primitive",
    "worker-own-buffers",
    "worker-timing",
    "worker-unindexed-draw",
    "worker-normals-world-scale",
    "worker-plain-views",
    "worker-parent-transform",
    "worker-name-rule-matches-table",
    "worker-meshopt-unknown-filter",
    "loader-pool-size",
    "loader-spreads-jobs",
    "loader-resolves",
    "loader-rejects-with-reason",
    "loader-worker-crash",
    "loader-versioned-url",
    "loader-dispose",
    "store-init",
    "store-nothing-selected",
    "store-requests-forced-zoom",
    "store-load-origin",
    "store-shows-after-load",
    "store-visible-version",
    "store-fallback-zoom",
    "store-load-cap",
    "store-load-cap-queue",
    "store-switches-zoom",
    "store-spatial-filter",
    "store-behind-camera",
    "store-budget-evicts",
    "store-gpu-bytes",
    "store-drops-big-buffers",
    "store-failed-load",
    "store-unsupported",
    "store-switch-in-flight",
    "store-switch-during-upload",
    "store-multi-node-feature",
    "store-slot-table-ids",
    "store-catalog-layout",
    "store-highlight-and-colour",
    "store-opacity",
    "store-props",
    "store-no-dom",
    "store-frustum-webgpu-near",
    "draw-groups",
    "draw-hidden",
    "draw-none",
    "draw-triangles",
    "renderer-upload",
    "renderer-upload-chunks",
    "renderer-drops-payload",
    "renderer-remove-destroys",
    "renderer-bundle-cache",
    "renderer-feature-state",
    "pick-pipelines",
    "pick-pass",
    "pick-value",
    "pick-bundle-cache",
    "pick-concurrent",
    "pick-targets",
    "pick-card-guards",
    "pick-card-show-hide",
    "pick-card-latest-click",
    "draw-blend-pipelines",
    "draw-blend-tile-order",
    "draw-lines-points",
    "draw-frame-lines",
    "slice-view-uniform",
    "slice-shader-discards",
    "slice-frame-from-panel",
    "draw-blend-tile-sort",
    "ov-selection-maths",
    "ov-click-and-wheel",
    "ov-overlay-lines",
    "ov-panel-frames",
    "ov-posters",
    "ov-quads-draw",
    "ov-lines-on-top",
    "ov-gizmo-order",
    "store-tile-loaded-record",
    "ov-clear-dataset",
    "colour-by-palette",
    "colour-by-ramp",
    "colour-by-discovery",
    "colour-by-flow",
    "colour-by-facets",
    "screenshot-compose",
    "switch-queue-latest-wins",
    "switch-queue-store-one-at-a-time",
    "switch-queue-no-stale-navigation",
    "switch-queue-superseded-error",
    "switch-main-wiring",
    "colour-by-stale-facet-column",
    "ft-parse-once",
    "store-frustum-memo",
    "store-evict-protects-wanted",
    "store-unload-outside-selection",
    "loader-worker-startup-failure",
    "loader-worker-crash-after-answer",
    "store-unsupported-worker-extension",
    "boot-with-timeout",
    "boot-old-viewer-url",
    "switch-main-store-descriptor",
    "main-fallback-keeps-dataset",
    "worker-required-extension",
    "store-zoom-keys-at-init",
]

# ---------------------------------------------------------------------------------------------
# Tile fixtures: three features in the unit cube, tiled into a 100-unit world box.
# ---------------------------------------------------------------------------------------------

WORLD_BOX = (0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
# (folder, max zoom, compression)
DATASETS = [("raw", 0, "none"), ("mo", 0, "meshopt"), ("q14", 0, "meshopt-q14"), ("pyr", 1, "meshopt-q14")]
EXPECTED = {
    "grid_a": {"box": [10.0, 10.0, 25.0, 40.0, 40.0, 25.0], "area": 900.0},
    "grid_b": {"box": [50.0, 50.0, 75.0, 90.0, 90.0, 75.0], "area": 1600.0},
    "tri_c": {"box": [20.0, 80.0, 50.0, 30.0, 90.0, 50.0], "area": 50.0},
}


def _grid(cells: int, lo: float, hi: float, z: float) -> tuple[list[float], list[float]]:
    """Flat square grid in the xy plane: two counter-clockwise triangles per cell."""
    ticks = [lo + (hi - lo) * i / cells for i in range(cells + 1)]
    xy: list[float] = []
    for j in range(cells):
        for i in range(cells):
            a, b = (ticks[i], ticks[j]), (ticks[i + 1], ticks[j])
            c, d = (ticks[i + 1], ticks[j + 1]), (ticks[i], ticks[j + 1])
            for p in (a, b, c, a, c, d):
                xy += p
    return xy, [z] * (len(xy) // 2)


def _feature(name: str, kind: str, xy: list[float], zs: list[float]) -> dict:
    xs, ys = xy[0::2], xy[1::2]
    return {"geometry": xy, "geometry_z": zs, "ring_lengths": [3] * (len(zs) // 3), "type": 5,
            "tags": {"name": name, "kind": kind},
            "minX": min(xs), "minY": min(ys), "minZ": min(zs),
            "maxX": max(xs), "maxY": max(ys), "maxZ": max(zs)}


def _features() -> list[dict]:
    return [
        _feature("grid_a", "x", *_grid(40, 0.1, 0.4, 0.25)),
        _feature("grid_b", "y", *_grid(300, 0.5, 0.9, 0.75)),
        _feature("tri_c", "x", [0.2, 0.8, 0.3, 0.8, 0.2, 0.9], [0.5, 0.5, 0.5]),
    ]


@contextmanager
def _generator_output_to(log_path: Path):
    """Send the generator's progress lines (written straight to fd 1 and 2) to a log file."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    try:
        with open(log_path, "w") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in saved:
            os.close(fd)


def _build_dataset(out: Path, max_zoom: int, compression: str) -> None:
    from mudm_tools._rs import StreamingTileGenerator
    from mudm_tools.feature_index import write_feature_index

    gen = StreamingTileGenerator(min_zoom=0, max_zoom=max_zoom)   # one generator per dataset
    for feat in _features():
        gen.add_feature(feat)
    gen.generate_3dtiles(str(out / "3dtiles"), WORLD_BOX, compression=compression)
    write_feature_index(out / "3dtiles", out, compression=compression)


def _to_catalog_layout(dataset: Path) -> None:
    """Move ``3dtiles/tileset.json`` to the dataset root and prefix every content path with ``3dtiles/``."""
    tileset = json.loads((dataset / "3dtiles" / "tileset.json").read_text())
    prefixed = 0

    def walk(tile: dict) -> None:
        nonlocal prefixed
        for content in [tile.get("content"), *tile.get("contents", [])]:
            if content and "uri" in content:
                content["uri"] = "3dtiles/" + content["uri"]
                prefixed += 1
        for child in tile.get("children", []):
            walk(child)

    walk(tileset["root"])
    assert prefixed, "catalog layout: the tileset names no content"
    (dataset / "tileset.json").write_text(json.dumps(tileset, indent=2))
    (dataset / "3dtiles" / "tileset.json").unlink()


def _gltf_json(glb_path: Path) -> dict:
    glb = glb_path.read_bytes()
    assert glb[:4] == b"glTF", f"{glb_path} is not a GLB"
    (json_len,) = struct.unpack_from("<I", glb, 12)
    return json.loads(glb[20:20 + json_len])


def _assert_q14_tile_shape(glb_path: Path) -> None:
    """The worker checks rely on this tile mixing meshopt streams, quantized positions and both index widths."""
    gltf = _gltf_json(glb_path)
    used = set(gltf.get("extensionsUsed", []))
    assert {"EXT_meshopt_compression", "KHR_mesh_quantization"} <= used, \
        f"q14 tile no longer lists meshopt + quantization: extensionsUsed={sorted(used)}"
    index_types = {gltf["accessors"][prim["indices"]]["componentType"]
                   for mesh in gltf.get("meshes", []) for prim in mesh["primitives"] if "indices" in prim}
    assert {5123, 5125} <= index_types, f"q14 tile no longer has u16 and u32 indices: {sorted(index_types)}"


@pytest.fixture(scope="session")
def gpu_fixtures(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("gpu_fixtures")
    tiles = root / "tiles"
    log_path = root / "generator.log"
    try:
        with _generator_output_to(log_path):
            for name, max_zoom, compression in DATASETS:
                _build_dataset(tiles / name, max_zoom, compression)
    except Exception as exc:
        raise RuntimeError(f"building the tile fixtures failed; generator output:\n{log_path.read_text()}") from exc
    shutil.copytree(tiles / "pyr", tiles / "cat")
    _to_catalog_layout(tiles / "cat")
    _assert_q14_tile_shape(tiles / "q14" / "3dtiles" / "0" / "0" / "0" / "0.glb")
    labels = {"raw": "float, uncompressed", "mo": "float, meshopt", "q14": "quantized, meshopt",
              "pyr": "quantized, two zooms", "cat": "quantized, two zooms, catalog layout"}
    pyramids = [{"id": name, "label": label, "feature_count": len(EXPECTED)} for name, label in labels.items()]
    (tiles / "pyramids.json").write_text(json.dumps({"pyramids": pyramids}, indent=2))
    (tiles / "expected.json").write_text(json.dumps(EXPECTED, indent=2))
    return root


@pytest.fixture(scope="session")
def harness_output(request):
    if not JSC.exists():
        pytest.skip("JavaScriptCore's jsc is not available")
    fixtures = request.getfixturevalue("gpu_fixtures")
    proc = subprocess.run([str(JSC), str(HARNESS), "--", str(JS_DIR), str(fixtures)],
                          capture_output=True, text=True, timeout=300)
    return proc


@pytest.mark.parametrize("name", REQUIRED)
def test_check_passes(harness_output, name):
    lines = harness_output.stdout.splitlines()
    if f"PASS {name}" in lines:
        return
    detail = [line for line in lines if line.startswith(f"FAIL {name}") or line.startswith("FAIL HARNESS ERROR")]
    assert False, "\n".join(detail) or f"no PASS line for {name}\n{harness_output.stdout}\n{harness_output.stderr}"
