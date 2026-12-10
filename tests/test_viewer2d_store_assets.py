"""The 2D viewer's descriptor adapter keeps OME-Zarr store assets apart from the tile channels."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def test_descriptor_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run(
        [node, "--test", str(JS / "descriptor.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def _between(src: str, start: str, end: str) -> str:
    i = src.index(start)
    return src[i : src.index(end, i)]


def _function(source: str, name: str) -> str:
    """The source of one top-level function of main.js."""
    start = source.index(f"function {name}(")
    following = re.search(r"\n(?:async )?function |\n// ---", source[start + 1 :])
    return source[start : start + 1 + following.start()] if following else source[start:]


def test_a_dataset_without_picture_tiles_gets_no_tile_layer_and_requests_no_tile_template():
    # A store-only or vector-only dataset has no tile raster: the viewer must not request the default
    # tile path (every tile a not-found response). The store is drawn by its own layers instead.
    main = (JS / "main.js").read_text()
    build = _function(main, "_buildRaster")
    layer = _between(build, "if (!_usesChannels(m)", "rasterLayer.addTo(map);")
    assert "_carrier === 'tiles'" in layer.splitlines()[0]
    assert "rasterLayer = _rasterLayerFor(_rasterUrl(datasetId, m)," in layer
    # every other tile template is a tile channel's, made after the store carrier has returned its own URL
    calls = [
        line
        for line in main.splitlines()
        if "_rasterUrl(" in line and "function _rasterUrl(" not in line
    ]
    assert len(calls) == 2, calls
    url = _function(main, "_chUrl")
    assert url.index("if (_carrier === 'store')") < url.index("_rasterUrl(")


def test_the_image_toggle_needs_a_carrier():
    # Either carrier gets the toggle; a vector-only dataset (no carrier) gets none.
    main = (JS / "main.js").read_text()
    assert "activeCarrier" in _between(main, "import {", 'from "./descriptor.js"')
    assert "LayerPanel.init(metadata, _carrier ? _rasterHandle : null," in main
    panel = (JS / "LayerPanel.js").read_text()
    toggle = _between(panel, "// Raster toggle", "// Vector layer toggles")
    assert "if (rasterLayer)" in toggle
