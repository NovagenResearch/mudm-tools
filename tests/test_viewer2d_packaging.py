"""2D viewer: reading PMTiles archives (static checks on the JS text)."""

import re
from pathlib import Path

V2 = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d"
JS = V2 / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_vendored_reader_present():
    assert "leafletRasterLayer" in _text(JS / "vendor" / "pmtiles.js")
    assert (JS / "vendor" / "pmtiles.LICENSE").is_file()


def test_index_loads_reader_before_main():
    html = _text(V2 / "leaflet.html")
    reader = html.index('src="js/vendor/pmtiles.js"')
    assert html.index("Leaflet.VectorGrid.bundled.js") < reader < html.index("js/main.js")


def test_raster_layers_go_through_factory():
    main = _text(JS / "main.js")
    assert "function _rasterLayerFor(" in main
    assert len(re.findall(r"L\.tileLayer\(", main)) == 1
    body = main[main.index("function _rasterLayerFor("):]
    assert "L.tileLayer(" in body[: body.index("\n}")]
    assert "leafletRasterLayer(" in body[: body.index("\n}")]
    assert "_mudmUrl" in body[: body.index("\n}")]
    assert "function _isArchive(" in main and r"\.pmtiles(\?|$)" in main
    assert "const _archives = new Map();" in main and "function _archiveFor(" in main


def test_prefetch_compares_mudm_url():
    main = _text(JS / "main.js")
    assert "l._mudmUrl === u" in main
    assert not re.search(r"\._url\b", main)


def test_archive_fetch_wrapper():
    main = _text(JS / "main.js")
    assert "const PMTILES_SCHEME = 'pmtiles://';" in main
    body = main[main.index("function _installArchiveFetch("):]
    body = body[: body.index("\n}\n")]
    assert "getZxy(" in body and "new Response(" in body and "status: 404" in body
    assert "application/x-protobuf" in body
    assert main.count("_installArchiveFetch();") == 1
    assert "function _vectorTemplate(" in main
    assert "realFetch(input, init)" in body and "instanceof Request" in body
    assert "catch" in body and body.index("catch") < body.index("new Response(result.data")


def test_license_ships_with_package():
    toml = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert '"**/*.LICENSE"' in toml


def test_vector_urls_go_through_template():
    main = _text(JS / "main.js")
    uses = re.findall(r"[^\n]*_vectorUrl\([^\n]*", main)
    uses = [u for u in uses if "function _vectorUrl" not in u]
    assert len(uses) >= 4
    for u in uses:
        assert "_vectorTemplate(_vectorUrl(" in u, u


def test_archive_layer_waits_for_the_image():
    main = _text(JS / "main.js")
    body = main[main.index("function _rasterLayerFor("):]
    body = body[: body.index("\n}")]
    assert "layer.createTile = function" in body and "el.complete" in body
    assert "addEventListener('load'" in body and "addEventListener('error'" in body
