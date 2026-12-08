"""2D viewer: the Cell Expression overlay across dataset switches, and the hover row it feeds.

The overlay's setup and the hover row's routine run from their own source in node, with stand-ins for the
map, Leaflet, the page and the store reads (each read waits until the scenario answers it). The decision
whether the hover row may be shown is ``sameSelection`` in ``FacetStores.mjs`` (tested in
``FacetStores.test.mjs``).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def _whole(source: str, name: str) -> str:
    """A top-level function of main.js from its keyword to its closing brace."""
    start = source.index(f"function {name}(")
    return source[start : source.index("\n}\n", start) + 2]


def _inner(setup: str, head: str) -> str:
    """The source of one function nested in the overlay's setup."""
    body = setup[setup.index(head) :]
    return body[: body.index("\n  }\n")]


_PRELUDE = r"""
import assert from 'node:assert/strict';
const [, setupSource, withFacetsSource, facetStoresUrl] = process.argv;
const facetStores = await import(facetStoresUrl);
// A failed store read is not caught by the overlay; the scenario only looks at what is shown after it.
process.on('unhandledRejection', () => {});

// Enough of the page for the tick box, the gene dropdown and a further store's dropdown.
function element(tag) {
  const on = {};
  return {
    tag, children: [], value: '', checked: false, className: '', dataset: {}, style: {}, textContent: '', innerHTML: '',
    appendChild(c) { this.children.push(c); return c; },
    addEventListener(type, fn) { (on[type] ??= []).push(fn); },
    removeEventListener(type, fn) { on[type] = (on[type] || []).filter((f) => f !== fn); },
    fire(type) { for (const fn of on[type] || []) fn(); },
    querySelectorAll() { return []; },
    remove() {},
  };
}
const gf = element('select'), panel = element('div'), toggles = element('div');
const byId = { 'gene-filter': gf, 'layer-panel': panel, 'layer-toggles': toggles };

// The map and Leaflet's vector grid: what is on the map, and every removal and making, in order.
const events = [], grids = [];
const map = {
  layers: new Set(),
  hasLayer(l) { return this.layers.has(l); },
  removeLayer(l) { events.push(['remove', grids.indexOf(l)]); this.layers.delete(l); return this; },
};
const L = {
  canvas: { tile: {} },
  vectorGrid: { protobuf(url, options) {
    const grid = { url, options, addTo(m) { m.layers.add(this); return this; }, _removeAllTiles() {}, _resetView() {} };
    events.push(['make', grids.length]);
    grids.push(grid);
    return grid;
  } },
};

// Every read of one name's values waits until the scenario resolves or rejects it.
const loads = [];
Object.assign(globalThis, facetStores, {
  window: {}, map, L, metadata: null, currentDatasetId: null, _geneFilterOverlayHandler: null,
  _exprLatest: facetStores.latestOnly(),
  document: { getElementById: (id) => byId[id] || null, createElement: element, createTextNode: (t) => ({ t }) },
  _vectorUrl: (id) => `/tiles2d/${id}/vectors/{z}/{x}/{y}.pbf`,
  _vectorTemplate: (url) => url,
  _facetStoreNames: () => Promise.resolve(['BBB2', 'DDD4']),
  _facetLongMap: (datasetId, store, name) =>
    new Promise((resolve, reject) => loads.push({ datasetId, store: store.name, name, resolve, reject })),
});
const make = (source) => new Function('return ' + source)();
const setup = make(setupSource);
const withFacets = make(withFacetsSource);
const settle = () => new Promise((r) => setTimeout(r, 0));
const values = (v) => new Map([['7', v]]);

const PARQUET = 'application/vnd.apache.parquet';
const longFacets = {
  layer: 'cells', key: 'cell_id', storage: 'asset', layout: 'long',
  fieldenums: { gene: ['AAA1', 'BBB2', 'CCC3'], protein: ['BBB2', 'DDD4'] },
  assets: [
    { role: 'facets', name: 'expression', href: 'facets/expression.parquet', media_type: PARQUET, facet: 'gene',
      layout: 'long', key: 'cell_id', layer: 'cells', value: 'count' },
    { role: 'facets', name: 'protein', href: 'facets/protein.parquet', media_type: PARQUET, facet: 'protein',
      layout: 'long', key: 'cell_id', layer: 'cells', value: 'intensity', value_metric: 'mean intensity per cell',
      value_scale: 10 },
  ],
};
const cellLayers = { path: 'vectors/{z}/{x}/{y}.pbf', layers: [{ id: 'cells', min_zoom: 0, max_zoom: 5 }] };
const withStores = { facets: longFacets, vectors: cellLayers };
const withoutStores = { vectors: cellLayers };

// A dataset switch as loadDataset makes it: the current dataset, its metadata, a fresh layer panel, the setup.
// Gives the Cell Expression tick box, or null when the dataset has none.
function open(id, meta) {
  globalThis.currentDatasetId = id;
  globalThis.metadata = meta;
  panel.children.length = 0;
  toggles.children.length = 0;
  setup(id, {}, 5);
  const label = toggles.children.at(-1);
  return label ? label.children[0] : null;
}
const tick = (cb, on) => { cb.checked = on; cb.fire('change'); };
const pick = (select, name) => { select.value = name; select.fire('change'); };
const proteinDropdown = () => panel.children.find((c) => c.dataset.store === 'protein');
// The hover row of cell 7: [label, value], or null when there is none.
const cell = { cell_id: 7, layer_type: 'cells' };
function row() {
  const out = withFacets(cell);
  const added = Object.keys(out).filter((k) => !(k in cell));
  return added.length ? [added[0], out[added[0]]] : null;
}
"""

_HOVER_SCENARIO = r"""
gf.value = 'AAA1';
let cb = open('one', withStores);
assert.equal(row(), null);                                   // nothing loaded yet
tick(cb, true);
assert.deepEqual(loads.map((l) => [l.datasetId, l.store, l.name]), [['one', 'expression', 'AAA1']]);
assert.equal(row(), null);                                   // for the duration of the load
loads[0].resolve(values(3)); await settle();
assert.deepEqual(row(), ['AAA1 (facet)', 3]);

// A name picked while the overlay is unticked makes no load: no row with the other name's values.
tick(cb, false);
pick(gf, 'BBB2');
assert.equal(loads.length, 1);
assert.equal(row(), null);
// Ticked again: no row while BBB2 loads, then its own value.
tick(cb, true);
assert.equal(row(), null);
loads[1].resolve(values(5)); await settle();
assert.deepEqual(row(), ['BBB2 (facet)', 5]);

// The same name in another store (the protein dropdown, unticked): not the gene's values.
tick(cb, false);
pick(proteinDropdown(), 'BBB2');
assert.equal(loads.length, 2);
assert.equal(row(), null);
pick(proteinDropdown(), '');                                 // the gene store colours the cells again
assert.deepEqual(row(), ['BBB2 (facet)', 5]);

// An untick during a load, then another name: the old load still lands, and its values are not that name's.
tick(cb, true);
pick(gf, 'CCC3');
assert.deepEqual(loads.slice(2).map((l) => l.name), ['BBB2', 'CCC3']);
loads[2].resolve(values(5));
tick(cb, false);
pick(gf, 'AAA1');
loads[3].resolve(values(8)); await settle();
assert.equal(loads.length, 4);
assert.equal(row(), null);

// A load that fails: the values shown are still CCC3's, so no row for AAA1.
tick(cb, true);
assert.equal(loads[4].name, 'AAA1');
loads[4].reject(new Error('could not read the store')); await settle();
assert.equal(row(), null);
pick(gf, 'CCC3');
loads[5].resolve(values(8)); await settle();
assert.deepEqual(row(), ['CCC3 (facet)', 8]);

// A switch to another dataset with the same store and name: dataset one's values give no row there, also
// while dataset two's own load is in flight; its own values do.
cb = open('two', withStores);
assert.equal(row(), null);
tick(cb, true);
assert.deepEqual([loads[6].datasetId, loads[6].store, loads[6].name], ['two', 'expression', 'CCC3']);
assert.equal(row(), null);
loads[6].resolve(values(2)); await settle();
assert.deepEqual(row(), ['CCC3 (facet)', 2]);
console.log('ok');
"""

_SWITCH_SCENARIO = r"""
gf.value = 'AAA1';
let cb = open('one', withStores);
tick(cb, true);
loads[0].resolve(values(3)); await settle();
const first = window._cellExprGrid;
assert.equal(map.hasLayer(first), true);

// A switch to a dataset with a store of its own, with a load of dataset one still in flight: the previous
// overlay leaves the map before the new one is made, the new one waits for its own tick, and the late load
// of dataset one does not bring the old overlay back.
pick(gf, 'BBB2');
assert.equal(loads.length, 2);
events.length = 0;
cb = open('two', withStores);
assert.deepEqual(events, [['remove', 0], ['make', 1]]);
assert.equal(window._cellExprGrid, grids[1]);
assert.equal(map.hasLayer(first), false);
assert.equal(map.hasLayer(grids[1]), false);
loads[1].resolve(values(5)); await settle();
assert.equal(map.layers.size, 0);
tick(cb, true);
loads[2].resolve(values(4)); await settle();
assert.deepEqual([...map.layers], [grids[1]]);

// A switch to a dataset without a facet store (the setup's early return): the overlay leaves the map and the
// page keeps no handle on it, so the slice step of a stack (_init25DControls) cannot point it at new tiles.
events.length = 0;
cb = open('three', withoutStores);
assert.equal(cb, null);
assert.deepEqual(events, [['remove', 1]]);
assert.equal(map.layers.size, 0);
assert.equal(window._cellExprGrid, null);

// From there to a dataset with a store, and on while its overlay is unticked: nothing to take off the map,
// and the handle is the newest overlay's.
open('four', withStores);
open('five', withStores);
assert.equal(grids.length, 4);
assert.equal(window._cellExprGrid, grids[3]);
assert.equal(map.layers.size, 0);
console.log('ok');
"""


def _run(scenario: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    main = (JS / "main.js").read_text(encoding="utf-8")
    r = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            _PRELUDE + scenario,
            _whole(main, "_setupCellExpressionLayer"),
            _whole(main, "_withFacets"),
            (JS / "FacetStores.mjs").as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


def test_the_hover_row_shows_only_the_values_of_the_selection_in_node():
    _run(_HOVER_SCENARIO)


def test_a_dataset_switch_takes_the_previous_overlay_off_the_map_in_node():
    _run(_SWITCH_SCENARIO)


def test_the_previous_datasets_overlay_goes_before_any_early_return():
    setup = _whole((JS / "main.js").read_text(encoding="utf-8"), "_setupCellExpressionLayer")
    early = setup.index("return;")
    removal = setup.index("map.removeLayer(window._cellExprGrid)")
    dropped = setup.index("window._cellExprGrid = null;")
    assert removal < dropped < early
    assert dropped < setup.index("L.vectorGrid.protobuf(")


def test_a_load_records_its_selection_where_its_values_become_the_shown_ones():
    main = (JS / "main.js").read_text(encoding="utf-8")
    load = _inner(_whole(main, "_setupCellExpressionLayer"), "async function _loadSelection(")
    check = load.index("_exprLatest.isLatest(")
    shown = load.index("window._facetMap = values;")
    record = load.index("window._facetMapOf = { datasetId, store: st, name };")
    assert check < shown and check < record
    # on one line: the values and the record of what they are become the shown ones together
    assert load.rindex("\n", 0, shown) == load.rindex("\n", 0, record)
    hover = _whole(main, "_withFacets")
    assert "sameSelection(window._facetMapOf, currentDatasetId, st, g)" in hover


_DROP_SCENARIO = r"""
import assert from 'node:assert/strict';
const [, dropSource, facetStoresUrl] = process.argv;
const { latestOnly } = await import(facetStoresUrl);
const removed = [];
const overlay = {};
const map = { removeLayer(l) { removed.push(l); } };
Object.assign(globalThis, { window: {}, map, _exprLatest: latestOnly() });
const drop = new Function('return ' + dropSource)();

// With an overlay on the map: it is taken off, and a load numbered before the call is no longer the latest.
window._cellExprGrid = overlay;
const number = _exprLatest.next();
assert.equal(_exprLatest.isLatest(number), true);
drop();
assert.deepEqual(removed, [overlay]);
assert.equal(_exprLatest.isLatest(number), false);
// The handle is left to the setup, which clears it (the slice step of a stack reads it until then).
assert.equal(window._cellExprGrid, overlay);

// Without one: nothing to remove, nothing thrown, and the loads in flight are dropped all the same.
window._cellExprGrid = null;
removed.length = 0;
const later = _exprLatest.next();
drop();
assert.deepEqual(removed, []);
assert.equal(_exprLatest.isLatest(later), false);
delete window._cellExprGrid;
drop();
assert.deepEqual(removed, []);
console.log('ok');
"""


def test_dropping_the_previous_overlay_before_the_view_changes_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    main = (JS / "main.js").read_text(encoding="utf-8")
    r = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            _DROP_SCENARIO,
            _whole(main, "_dropExpressionOverlay"),
            (JS / "FacetStores.mjs").as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


def test_source_pin_loaddataset_drops_the_previous_overlay_before_the_view_changes():
    main = (JS / "main.js").read_text(encoding="utf-8")
    start = main.index("async function loadDataset(")
    body = main[start:]
    descriptor = body.index("await loadDescriptor(")
    guard = body.index("if (load !== datasetLoad) return;", descriptor)
    drop = body.index("_dropExpressionOverlay();", guard)
    assert guard < drop
    assert drop < body.index("_firstView(", guard)
    assert drop < body.index("_initStackView(", guard)
    assert drop < body.index("await fetch(", guard)
    # with the other removals of the previous dataset's layers, before the second _resetLoading()
    assert drop < body.index("_resetLoading();", guard)


_STALE_SCENARIO = r"""
gf.value = 'AAA1';
let cb = open('one', withStores);
tick(cb, true);
loads[0].resolve(values(3)); await settle();
assert.equal(map.layers.size, 1);

// The page has switched to dataset two (loadDataset set currentDatasetId), its setup not yet run: the box and
// the gene dropdown of dataset one add no layer and start no load.
map.layers.clear();
globalThis.currentDatasetId = 'two';
tick(cb, false);
tick(cb, true);
pick(gf, 'BBB2');
await settle();
assert.equal(loads.length, 1);
assert.equal(map.layers.size, 0);

// A load of dataset one started before the switch answers after it: no layer.
globalThis.currentDatasetId = 'one';
tick(cb, false);
tick(cb, true);
assert.equal(loads.length, 2);
globalThis.currentDatasetId = 'two';
loads[1].resolve(values(5)); await settle();
assert.equal(map.layers.size, 0);

// On the dataset now shown a tick still adds the layer.
cb = open('two', withStores);
tick(cb, true);
loads[2].resolve(values(4)); await settle();
assert.equal(map.layers.size, 1);
console.log('ok');
"""


def test_an_earlier_datasets_controls_add_no_layer_after_the_switch_in_node():
    _run(_STALE_SCENARIO)
