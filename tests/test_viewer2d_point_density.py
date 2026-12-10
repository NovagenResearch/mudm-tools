"""The 2D viewer starts a dense point layer unticked: with every point drawn it hides the image."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def test_point_density_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run(
        [node, "--test", str(JS / "PointDensity.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_dense_layers_are_hidden_before_the_grid_and_the_panel_are_made():
    src = (JS / "main.js").read_text()
    assert 'from "./PointDensity.mjs"' in src
    body = src[src.index("async function loadDataset(datasetId)") :]
    cleared = body.index("hiddenLayers.clear();")
    hidden = body.index("startsHidden(")
    assert cleared < hidden < body.index("L.vectorGrid.protobuf(", hidden)
    assert hidden < body.index("LayerPanel.init(")
    assert "hiddenLayers.add(layerDef.id)" in body[hidden : hidden + 200]


def test_the_panel_draws_a_layers_tick_from_the_hidden_set():
    src = (JS / "LayerPanel.js").read_text()
    toggles = src[src.index("metadata.vectors.layers.forEach((layerDef) => {") :]
    toggles = toggles[: toggles.index("// Gene filter")]
    assert "!hiddenLayers.has(layerDef.id)," in toggles


def test_every_point_style_takes_its_size_from_the_one_setting():
    src = (JS / "main.js").read_text()
    assert "pointSize(_pointRadius, weight)" in src
    grid = src[src.index("function setupVectorLayer(") : src.index("function initMap()")]
    # the three places a visible point is styled: colour by name, colour by category, the layer's own colour
    assert grid.count("_pointSize(") == 3
    for fixed in ("radius: 5", "radius: 4"):
        assert fixed not in grid, fixed


def test_the_point_size_survives_a_dataset_switch():
    src = (JS / "main.js").read_text()
    declared = src.index("let _pointRadius = POINT_RADIUS.initial;")
    assert declared < src.index("async function loadDataset(datasetId)")
    body = src[src.index("async function loadDataset(datasetId)") : src.index("function _updateZoomUI()")]
    # a load never resets it: the only assignment in there is the slider's own
    assert body.count("_pointRadius =") == 1 and "_pointRadius = pointRadius(value);" in body
    assert "value: _pointRadius" in body  # the panel's slider starts from it


def test_the_slider_restyles_the_loaded_tiles_without_a_request():
    src = (JS / "main.js").read_text()
    body = src[src.index("async function loadDataset(datasetId)") : src.index("function _updateZoomUI()")]
    handler = body[body.index("onChange") :][:300]
    assert "_pointRadius = pointRadius(" in handler
    assert "vectorGridLayer.restyleAll()" in handler
    assert "setUrl" not in handler and ".redraw(" not in handler


def test_a_size_change_repaints_each_loaded_tile_whole():
    """A restyled point is cleared only inside its new outline, so a jump from 5 px to 1 px would leave a rim of the
    old circles. The handler drops each tile's partial repaint area: the pending repaint then covers the tile."""
    src = (JS / "main.js").read_text()
    body = src[src.index("async function loadDataset(datasetId)") : src.index("function _updateZoomUI()")]
    handler = body[body.index("onChange") :][:400]
    assert handler.index("vectorGridLayer.restyleAll()") < handler.index("_repaintTilesWhole();")
    start = src.index("function _repaintTilesWhole()")
    helper = src[start : src.index("\n}\n", start)]
    assert "vectorGridLayer._vectorTiles" in helper
    assert "_redrawRequest" in helper and "_redrawBounds = null" in helper


def test_the_panel_shows_the_slider_only_with_a_point_layer():
    src = (JS / "LayerPanel.js").read_text()
    block = src[src.index("// Point size") : src.index("// Gene filter")]
    assert 'layerDef.type === "point"' in block
    assert "min_zoom > layerDef.max_zoom" in block  # a placeholder point layer does not count
    assert 'slider.id = "point-radius"' in block
    assert 'slider.type = "range"' in block
    assert "pointSize.onChange(" in block


def test_the_script_version_follows_the_change():
    html = (JS.parent / "leaflet.html").read_text()
    script = re.search(r"js/main\.js\?v=(\d+)", html)
    sheet = re.search(r"css/style\.css\?v=(\d+)", html)
    assert script and int(script.group(1)) >= 34
    assert sheet and int(sheet.group(1)) >= 28
