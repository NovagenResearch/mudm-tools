"""2D viewer on deck.gl (``deck.html``): static checks on the shipped files, and its JS unit tests."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "src" / "mudm_tools" / "viewers" / "viewer2d"
JS = V2 / "js"
DECK = JS / "deck"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_vendored_library_present_with_licences():
    bundle = _text(JS / "vendor" / "deck.gl.min.js")
    assert "MVTLayer" in bundle and "_Tileset2D" in bundle and "OrthographicView" in bundle
    assert (JS / "vendor" / "loaders.gl-mvt-worker.js").is_file()
    assert (JS / "vendor" / "deck.gl.LICENSE").is_file()
    assert (JS / "vendor" / "loaders.gl.LICENSE").is_file()


def test_page_loads_only_local_files():
    html = _text(V2 / "deck.html")
    for ref in re.findall(r'(?:src|href)="([^"]+)"', html):
        assert not re.match(r"(?:[a-z]+:)?//", ref), f"remote reference: {ref}"
        assert (V2 / ref.split("?")[0]).is_file(), f"missing: {ref}"
    assert html.index("js/vendor/deck.gl.min.js") < html.index("js/deck/main.js")
    assert html.index("js/vendor/pmtiles.js") < html.index("js/deck/main.js")


def test_page_has_the_panels_the_shared_modules_fill():
    html = _text(V2 / "deck.html")
    for element in ("map", "dataset-select", "layer-panel", "layer-toggles", "gene-filter-title", "gene-filter",
                    "color-legend", "info-panel", "info-content", "properties-panel", "properties-content",
                    "tile-loading", "channel-control", "coord-readout", "scale-bar", "zoom-in", "zoom-out"):
        assert f'id="{element}"' in html, element


def test_tile_parser_worker_is_the_vendored_one():
    main = _text(DECK / "main.js")
    assert "loaders.gl-mvt-worker.js" in main
    assert re.search(r"loadOptions:\s*\{\s*mvt:\s*\{\s*workerUrl:\s*MVT_WORKER", main)
    for path in sorted(DECK.glob("*.*js")):
        assert not re.search(r"https?://(?!www\.w3\.org)", _text(path)), path.name


def test_shared_modules_are_imported_not_copied():
    main = _text(DECK / "main.js")
    for module in ("LayerPanel.js", "InfoPanel.js", "PropertiesPanel.js", "descriptor.js", "ZarrStore.js",
                   "ZarrImage.js", "TileLoadCounter.mjs", "LoadingIndicator.js", "PointDensity.mjs",
                   "FacetStores.mjs"):
        assert re.search(r"from '\.\./" + re.escape(module) + "'", main), module
    assert "L." not in re.sub(r"//.*", "", main).replace("D.", "")  # no Leaflet calls


def test_tiles_are_placed_by_the_viewer_not_by_the_library():
    # deck.gl's vector tile layer places a tile correctly only on a web map; the tile's box is given here
    # (visgl/deck.gl#10265). When that lands, these two lines of _vectorSubLayer can go.
    main = _text(DECK / "main.js")
    body = main[main.index("function _vectorSubLayer("):]
    body = body[: body.index("\n}\n")]
    assert "modelMatrix:" in body and "coordinateOrigin: [0, 0, 0]" in body


def test_zero_filled_numeric_properties_are_dropped():
    main = _text(DECK / "main.js")
    assert "layerKeys(bytes)" in main
    assert main.index("layerKeys(bytes)") < main.index("globalThis.loaders.parse(bytes")
    assert "ownProperties(all, keys && keys.get(src.layerName))" in main


def test_polygon_outlines_are_lines_not_paths():
    # A path per outline segment costs a strip of triangles per frame; see featureLayer.js.
    layer = _text(DECK / "featureLayer.js")
    assert "setTopology('line-list')" in layer
    assert "id === 'polygons-stroke'" in layer and "edgeIndices(" in layer
    # Outlines go under the tile's lines and points, where deck.gl has its own (Leaflet paints points last).
    assert "return [layers[0], new PolygonEdgeLayer(" in layer and "}), layers.slice(1)];" in layer
    main = _text(DECK / "main.js")
    body = main[main.index("function _vectorSubLayer("):]
    assert "new TileFeaturesLayer(" in body[: body.index("\n}\n")]


def test_vector_layer_has_no_min_zoom_of_its_own():
    # deck.gl's TileLayer draws nothing while the view zoom is under its minZoom, unrounded; the viewer's
    # tileset rounds the view zoom, so the first tiles are due half a zoom step before that.
    main = _text(DECK / "main.js")
    body = main[main.index("function _vectorLayer("):]
    body = body[: body.index("\n}\n")]
    props = body[body.index("new D.MVTLayer("):]
    assert not re.search(r"^\s*(tileSize: 256, )?minZoom:", props, re.M)
    assert "_tileset({ tileSize: 256, minZoom: v.minZoom" in props


def test_memory_settings():
    main = _text(DECK / "main.js")
    assert "_typedArrayManagerProps: { overAlloc: 1, poolSize: 0 }" in main
    assert "maxCacheByteSize: VECTOR_CACHE_BYTES" in main
    assert "compactNumeric(content[kind])" in main and "content.byteLength = tileBytes(" in main
    assert "numericOf(_tileNumeric.get(content[kind]), info.index)" in main


def test_ships_with_package():
    toml = _text(ROOT / "pyproject.toml")
    for pattern in ('"**/*.html"', '"**/*.js"', '"**/*.mjs"', '"**/*.css"', '"**/*.LICENSE"'):
        assert pattern in toml, pattern


def test_node_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    tests = sorted(str(p) for p in DECK.glob("*.test.mjs"))
    assert len(tests) >= 5
    r = subprocess.run([node, "--test", *tests], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
