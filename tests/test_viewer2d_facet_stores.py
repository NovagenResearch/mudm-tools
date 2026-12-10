"""The 2D viewer reads its long facet stores from the descriptor: the gene store and any further one."""

import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def _function(src: str, name: str) -> str:
    """The source of one top-level function of main.js."""
    start = src.index(f"function {name}(")
    return src[start : src.index("\n}\n", start)]


def test_facet_stores_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run(
        [node, "--test", str(JS / "FacetStores.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_store_reader_takes_its_columns_from_the_store():
    src = (JS / "main.js").read_text()
    assert 'from "./FacetStores.mjs"' in src
    assert "_facetGeneMap" not in src
    assert "_facetParquetHref" not in src
    reader = _function(src, "_facetLongMap")
    assert "'gene'" not in reader and '"gene"' not in reader
    assert "'count'" not in reader and '"count"' not in reader
    assert "store.nameColumn" in reader and "store.valueColumn" in reader
    assert "rowSpan(" in reader
    assert "cacheKey(datasetId, store, name)" in reader


def test_the_value_cache_is_not_keyed_by_the_name_alone():
    reader = _function((JS / "main.js").read_text(), "_facetLongMap")
    assert "_facetCache[name]" not in reader


def test_every_further_store_gets_a_dropdown_and_the_overlay_follows_it():
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    assert "furtherStores(" in setup
    assert "facet-store-filter" in setup
    assert "rampMax(" in setup


def test_the_hover_row_is_labelled_and_scaled_by_the_store():
    hover = _function((JS / "main.js").read_text(), "_withFacets")
    assert "hoverLabel(" in hover and "shownValue(" in hover


def test_the_overlay_repaint_keeps_a_whole_tile_zoom():
    # Leaflet's redraw() takes the map zoom unrounded and ignores the layer's zoom range, so at a
    # fractional zoom (the first, fitted view) it asked for tiles such as vectors/1.7/0/0.pbf.
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    assert ".redraw()" not in setup
    repaint = setup[setup.index("function _repaint(") :]
    repaint = repaint[: repaint.index("\n  }\n")]
    assert "_removeAllTiles()" in repaint and "_resetView()" in repaint
    assert "_repaint()" in _inner(setup, "async function _show(")


def _inner(setup: str, head: str) -> str:
    """The source of one function nested in the overlay's setup."""
    body = setup[setup.index(head) :]
    return body[: body.index("\n  }\n")]


def test_the_values_of_a_selection_are_shown_only_while_it_is_the_latest():
    # Two loads can be in flight (a gene picked while the tick's load runs, or two genes in a row):
    # the values are read into locals and become the shown ones only for the latest selection.
    src = (JS / "main.js").read_text()
    assert (
        "latestOnly"
        in src[src.index('from "./FacetStores.mjs"') - 300 : src.index('from "./FacetStores.mjs"')]
    )
    setup = _function(src, "_setupCellExpressionLayer")
    assert "async function _ensureData(" not in setup and "async function _recolor(" not in setup
    load = _inner(setup, "async function _loadSelection(")
    assert load.index("_exprLatest.next()") < load.index("await ")
    check = load.index("_exprLatest.isLatest(")
    assert check > load.rindex("await ")
    for target in ("window._facetMap =", "window._geneMax ="):
        assert target in load
        assert all(i > check for i in range(len(load)) if load.startswith(target, i))


def test_the_tick_and_every_dropdown_show_the_overlay_through_one_routine():
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    show = _inner(setup, "async function _show(")
    assert "await _loadSelection()" in show
    assert show.count("_cb.checked") == 2  # before the load, and again after it
    assert ".addTo(map)" in show and ".addTo(map)" not in setup.replace(show, "")
    # the tick, the gene dropdown, a further store's dropdown, the marker dropdown
    assert setup.count("_show();") == 4


def test_a_new_dataset_drops_the_loads_still_in_flight():
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    assert setup.index("_exprLatest.next()") < setup.index("document.getElementById('layer-panel')")


def test_an_untick_during_a_load_keeps_the_values_and_the_layer_off():
    # The values still belong to the selected name, so they are kept; the layer is not added because
    # the routine asks the box again after the load. The untick itself starts no new number.
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    show = _inner(setup, "async function _show(")
    assert (
        show.index("await _loadSelection()")
        < show.rindex("_cb.checked")
        < show.index(".addTo(map)")
    )
    tick = setup[setup.index("_cb.addEventListener('change'") :]
    untick = tick[tick.index("} else {") : tick.index("});")]
    assert "map.removeLayer(" in untick and "_exprLatest" not in untick


def test_the_previous_datasets_store_controls_go_before_any_early_return():
    # A dataset without a facet store returns early from the setup; the controls of the dataset shown
    # before it (marker and protein dropdowns) must be gone by then, or they pile up in the panel.
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    removal = setup.index("querySelectorAll('.facet-store-control')")
    assert removal < setup.index("return;")
    assert setup.count("querySelectorAll('.facet-store-control')") == 1


def test_the_previous_datasets_gene_listener_goes_before_any_early_return():
    # The same early return must not leave the previous dataset's gene-dropdown listener attached: its
    # closure would go on setting the overlay's store and name for a dataset that has no facet store.
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    early = setup.index("return;")
    assert setup.index("removeEventListener('change', _geneFilterOverlayHandler)") < early
    assert setup.index("window._exprStore = null;") < early
    assert setup.count("removeEventListener('change', _geneFilterOverlayHandler)") == 1


def test_the_marker_dropdown_is_removed_with_the_other_store_controls():
    setup = _function((JS / "main.js").read_text(), "_setupCellExpressionLayer")
    block = setup[setup.index("let _mf = null;") : setup.index("_mf.addEventListener")]
    assert "'Marker (Cell Expression)'" in block
    # the divider, the title and the dropdown itself
    assert block.count("facet-store-control") == 3
