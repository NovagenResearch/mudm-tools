"""2D viewer: the default page is the deck.gl page, the Leaflet page is kept (static checks and node tests).

The faults a default page must not have are run in node: the deck page's own script, with the browser
around it stood in for (a DOM made from the page's body, deck.gl's classes, the server behind fetch).
"""

import base64
import io
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

V2 = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d"
JS = V2 / "js"
DECK = JS / "deck"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _title(html: str) -> str:
    return re.search(r"<title>(.*?)</title>", html, re.S).group(1).strip()


def _addresses(html: str) -> list[str]:
    return re.findall(r'\b(?:src|href)="([^"]*)"', html)


def test_the_default_page_is_the_deck_page():
    html = _text(V2 / "index.html")
    gl = html.index('src="js/vendor/deck.gl.min.js"')
    reader = html.index('src="js/vendor/pmtiles.js"')
    main = re.search(r'<script type="module" src="js/deck/main\.js\?v=\d+"></script>', html)
    assert main, "the deck script is not loaded as a module"
    assert gl < reader < main.start()
    assert not [a for a in _addresses(html) if re.match(r"https?://", a)]
    assert _title(html) == "muDM 2D Viewer"


def test_the_leaflet_page_is_kept():
    html = _text(V2 / "leaflet.html")
    vector_grid = html.index('src="js/Leaflet.VectorGrid.bundled.js"')
    reader = html.index('src="js/vendor/pmtiles.js"')
    main = re.search(r'<script type="module" src="js/main\.js\?v=\d+"></script>', html)
    assert main, "the Leaflet script is not loaded as a module"
    assert vector_grid < reader < main.start()
    assert _title(html) == "muDM 2D Viewer (Leaflet)"
    assert not (V2 / "deck.html").exists()


@pytest.mark.parametrize("page", ["index.html", "leaflet.html"])
def test_every_local_file_a_page_names_exists(page):
    local = [a for a in _addresses(_text(V2 / page)) if not re.match(r"[a-z]+:|//|#", a)]
    assert local
    missing = [a for a in local if not (V2 / a.split("?")[0]).is_file()]
    assert not missing


def test_the_first_view_comment_carries_the_two_marker_words():
    main = _text(DECK / "main.js")
    fn = main.index("function _firstView")
    block = main[:fn].split("\n")
    lines = []
    for line in reversed(block[:-1]):
        if not line.startswith("//"):
            break
        lines.append(line)
    comment = "\n".join(reversed(lines))
    assert comment, "no comment directly above _firstView"
    for word in ("muDM-min-zoom", "muDM-cap-maxzoom"):
        assert main.count(word) == 1, word
        assert word in comment, word


def _node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    return node


@pytest.mark.parametrize("name", ["edges", "mvtKeys", "numericProps", "planes", "style", "tiles", "webgl"])
def test_deck_unit_tests(name):
    r = subprocess.run(
        [_node(), "--test", str(DECK / f"{name}.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_tile_load_counter_unit_tests():
    r = subprocess.run(
        [_node(), "--test", str(JS / "TileLoadCounter.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_colour_picker_unit_tests():
    r = subprocess.run(
        [_node(), "--test", str(JS / "ColorPicker.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_search_select_unit_tests():
    r = subprocess.run(
        [_node(), "--test", str(JS / "SearchSelect.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


# The gene filter of both pages: the layer panel puts a search box before the select and hides the select,
# which stays in the page with its id, for everything that reads its value or listens for its change.
_GENE_SEARCH = r"""
const { LayerPanel } = await import(new URL('LayerPanel.js', jsUrl));
const panel = byId('layer-panel');
const geneSelect = byId('gene-filter');
assert.equal(geneSelect.getAttribute('aria-labelledby'), 'gene-filter-title');
const vectors = { path: 'vectors/{z}/{x}/{y}.pbf', layers: [{ id: 'points', name: 'points', type: 'point', min_zoom: 0, max_zoom: 2 }] };
const grid = { restyleAll() {}, on() {} };
answers.set('/tiles2d/a/gene_list.json', async () => found(['GENE_A', 'GENE_B']));

LayerPanel.init({ name: 'a', vectors }, null, grid, new Set(), 'a', null);
await settle();
const boxes = () => panel.querySelectorAll('.search-select');
assert.equal(boxes().length, 1);
const box = boxes()[0];
assert.equal(box.nextSibling, geneSelect);                       // the box stands where the select stood
assert.equal(geneSelect.parentNode, panel);
assert.equal(geneSelect.style.display, 'none');
assert.equal(box.style.display, '');
const input = box.querySelector('input');
assert.equal(input.getAttribute('role'), 'combobox');
assert.equal(input.getAttribute('aria-labelledby'), 'gene-filter-title');
assert.deepEqual(geneSelect.querySelectorAll('option').map((o) => o.value), ['GENE_A', 'GENE_B']);

// Another dataset: the same box, and one only. An image without vectors has nothing to filter: no box shown.
LayerPanel.init({ name: 'b', vectors }, null, grid, new Set(), 'b', null);
await settle();
assert.equal(boxes().length, 1);
LayerPanel.init({ name: 'c', raster: { label: 'Image' }, vectors: { layers: [] } }, { setOpacity() {} }, null, new Set(), 'c', null);
await settle();
assert.equal(boxes()[0].style.display, 'none');
assert.equal(geneSelect.style.display, 'none');
LayerPanel.init({ name: 'a', vectors }, null, grid, new Set(), 'a', null);
await settle();
assert.equal(boxes()[0].style.display, '');
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_shared_panel_puts_a_search_box_in_front_of_the_gene_filter():
    """The panel both pages share still makes the name filter of a page that asks it to (the Leaflet page)."""
    assert 'import { searchSelect } from "./SearchSelect.js";' in _text(JS / "LayerPanel.js")
    assert ".search-select-list" in _text(V2 / "css" / "style.css")
    _run("", _GENE_SEARCH, "leaflet.html")


# ---- The layer panel's sections (deck.gl page): "Color by", "Filter by", the legend, Outlines, Opacity.
_SECTIONS_PREAMBLE = r"""
const CELLS = { id: 'cells', name: 'Cells', type: 'polygon', min_zoom: 0, max_zoom: 2, color: '#ff8800' };
const NUCLEI = { id: 'nuclei', name: 'Nuclei', type: 'polygon', min_zoom: 0, max_zoom: 2, color: '#0088ff' };
const SPOTS = { id: 'transcripts', name: 'Transcripts', type: 'point', min_zoom: 0, max_zoom: 2, color: '#ff4444' };
const serveAs = (id, layers, more = {}) => answers.set(`/tiles2d/${id}/metadata.json`, async () => found(Object.assign({
  name: 'Dataset ' + id, um_per_px: 0.5, raster: { image_size_px: [1024, 768], max_zoom: 2, tile_size: 256 },
  vectors: Object.assign({ path: 'vectors/{z}/{x}/{y}.pbf', layers }, more.vectors || {}),
}, more.top || {})));
const colourMap = (id, map) => answers.set(`/tiles2d/${id}/gene_colormap.json`, async () => found(map));
const nameList = (id, names) => answers.set(`/tiles2d/${id}/gene_list.json`, async () => found(names));
const TYPES = { categories: { 'T cell': { color: '#ff0000', genes: ['T cell'] }, 'B cell': { color: '#00ff00', genes: ['B cell'] } } };
const GROUPS = { default_color: '#777777', categories: { Immune: { color: '#ff0000', genes: ['CD3E', 'CD4'] },
                                                         Stroma: { color: '#0000ff', genes: ['COL1A1'] } } };
const tileOf = (z = 2) => vectorLayer().props.renderSubLayers({
  data: {}, tile: { index: { x: 0, y: 0, z }, bbox: { left: 0, top: 0, right: 32, bottom: 32 } },
}).props;
const cellOf = (more = {}) => ({ properties: Object.assign({ layerName: 'cells', cell_id: 7 }, more) });
const spot = (gene) => ({ properties: { layerName: 'transcripts', gene_name: gene } });
const fill = (f) => tileOf().getFillColor(f), line = (f) => tileOf().getLineColor(f), drawn = (f) => tileOf().getFilterValue(f);
const env = () => globalThis._deckViewer.env;
const cellsBox = () => byId('cells-controls'), pointsBox = () => byId('points-controls');
const optionsOf = (select) => select.querySelectorAll('option').map((o) => [o.value, o.textContent]);
const pick = async (select, value) => { select.value = value; select.fire('change'); await settle(); };
const legendOf = (box) => {
  const l = box.querySelector('.color-legend');
  if (!l || l.style.display === 'none') return null;
  return { title: l.querySelector('h4').textContent,
           items: l.querySelectorAll('.legend-item').map((i) => [i.querySelector('.legend-label').textContent, i.querySelector('.legend-swatch').style.background]) };
};
const ticks = (box) => box.querySelectorAll('.filter-value-item').map((label) => ({
  label, box: label.querySelector('input'), name: label.querySelectorAll('span').map((x) => x.textContent).join(''),
}));
const tick = async (t, on) => { t.box.checked = on; t.box.fire('change'); await settle(); };
const titleOf = (box) => box.querySelector('.color-legend').querySelector('h4');
const until = async (done) => { for (let i = 0; i < 300 && !done(); i++) await settle(); assert.ok(done(), 'it never came'); };
const TOP = [224, 41, 41, 230], DIM = [26, 26, 26, 31];
"""

_SECTIONS_CATEGORIES = _SECTIONS_PREAMBLE + r"""
datasets('A');
serveAs('A', [CELLS, NUCLEI], { vectors: { feature_label: 'Cell type' } });
colourMap('A', TYPES);
await openPage();

// The rows are the layers; the Cells section draws the cells, and a dataset without points has no points section.
// (each vector row ends in its badge: the zoom its layer is drawn from)
assert.deepEqual(byId('layer-toggles').querySelectorAll('.layer-toggle').map((r) => r.textContent), ['Image', 'Cellsz0+', 'Nucleiz0+']);
assert.equal(byId('cells-section').hidden, false);
assert.equal(byId('cells-title').textContent, 'Cells');
assert.equal(byId('points-section').hidden, true);
assert.equal(byId('layer-panel').querySelectorAll('.search-select').filter((b) => b.style.display !== 'none').length, 0);

// Color by: None and the dataset's categories; it opens on the categories, and the legend shows them.
const colorBy = byId('color-by-select');
assert.deepEqual(optionsOf(colorBy), [['original', 'None'], ['category', 'Cell type (2)']]);
assert.equal(colorBy.value, 'category');
assert.deepEqual(legendOf(cellsBox()), { title: 'Cell type', items: [['T cell', '#ff0000'], ['B cell', '#00ff00']] });
assert.ok(!titleOf(cellsBox()).classList.contains('legend-name'));
assert.deepEqual(fill(cellOf({ cell_type: 'T cell' })), [255, 0, 0, 115]);
assert.deepEqual(line(cellOf({ cell_type: 'T cell' })), [255, 0, 0, 255]);

// None: the layer's colour as an outline, no legend.
await pick(colorBy, 'original');
assert.deepEqual(fill(cellOf({ cell_type: 'T cell' })), [255, 136, 0, 0]);
assert.deepEqual(line(cellOf({ cell_type: 'T cell' })), [255, 136, 0, 204]);
assert.equal(legendOf(cellsBox()), null);
// Another polygon layer keeps its own drawing.
assert.deepEqual(fill({ properties: { layerName: 'nuclei', cell_type: 'T cell' } }), [255, 0, 0, 115]);

// Filter by, under every colouring: nothing ticked shows everything, a ticked name shows only itself.
const filterBy = cellsBox().querySelector('.feature-filter-select');
assert.deepEqual(optionsOf(filterBy), [['', 'Filter by...'], ['category', 'Cell type (2)']]);
assert.equal(ticks(cellsBox()).length, 0);
await pick(filterBy, 'category');
assert.deepEqual(ticks(cellsBox()).map((t) => [t.name, t.box.checked]), [['T cell', false], ['B cell', false]]);
assert.deepEqual(ticks(cellsBox()).map((t) => t.label.querySelector('.legend-swatch').style.background), ['#ff0000', '#00ff00']);
assert.equal(drawn(cellOf({ cell_type: 'B cell' })), 1);
await tick(ticks(cellsBox())[0], true);
assert.equal(drawn(cellOf({ cell_type: 'T cell' })), 1);
assert.equal(drawn(cellOf({ cell_type: 'B cell' })), 0);
await pick(colorBy, 'category');                                  // the filter stays when the colouring changes
assert.equal(drawn(cellOf({ cell_type: 'B cell' })), 0);
const buttons = cellsBox().querySelectorAll('.filter-toggle-btn');
assert.deepEqual(buttons.map((b) => b.textContent), ['All', 'Clear']);
buttons[1].fire('click'); await settle();                          // Clear
assert.deepEqual(ticks(cellsBox()).map((t) => t.box.checked), [false, false]);
assert.equal(drawn(cellOf({ cell_type: 'B cell' })), 1);
// All ticks what the search shows.
const search = cellsBox().querySelector('.filter-value-search');
assert.equal(search.placeholder, 'Search cell type...');
search.value = 'b c'; search.fire('input');
assert.deepEqual(ticks(cellsBox()).map((t) => t.label.style.display), ['none', '']);
buttons[0].fire('click'); await settle();                          // All
assert.deepEqual(ticks(cellsBox()).map((t) => t.box.checked), [false, true]);
assert.equal(drawn(cellOf({ cell_type: 'T cell' })), 0);
// Back to no filter: everything is shown again.
await pick(filterBy, '');
assert.equal(ticks(cellsBox()).length, 0);
assert.equal(drawn(cellOf({ cell_type: 'T cell' })), 1);

// Outlines is its own switch.
const outlines = cellsBox().querySelector('.outline-toggle').querySelector('input');
assert.equal(outlines.checked, true);
outlines.checked = false; outlines.fire('change'); await settle();
assert.deepEqual(line(cellOf({ cell_type: 'T cell' })), [0, 0, 0, 0]);
assert.deepEqual(fill(cellOf({ cell_type: 'T cell' })), [255, 0, 0, 115]);
outlines.checked = true; outlines.fire('change'); await settle();

// Opacity scales the layer's fill and outline; the last step of a drag is drawn.
const slider = cellsBox().querySelector('.opacity-slider');
assert.equal(slider.value, '100');
slider.value = '70'; slider.fire('input');
slider.value = '50'; slider.fire('input');
assert.equal(cellsBox().querySelector('.opacity-label').textContent, '50%');
await new Promise((r) => setTimeout(r, 150));
assert.deepEqual(fill(cellOf({ cell_type: 'T cell' })), [255, 0, 0, 58]);
assert.deepEqual(line(cellOf({ cell_type: 'T cell' })), [255, 0, 0, 128]);

// The row hides the whole layer.
toggleCells(); await settle();
assert.equal(drawn(cellOf({ cell_type: 'T cell' })), 0);
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""

_SECTIONS_POINTS = _SECTIONS_PREAMBLE + r"""
const store = (facet, more = {}) => Object.assign({ role: 'facets', facet, href: facet + 's.parquet', name: facet + 's',
                                                    media_type: 'application/vnd.apache.parquet' }, more);
datasets('A', 'B', 'C');
serveAs('A', [CELLS, SPOTS], { vectors: { feature_label: 'Gene' }, top: { facets: {
  layer: 'cells', layout: 'long', storage: 'asset', fieldenums: { gene: ['CD3E', 'ACTB'], protein: ['CD45'] },
  assets: [store('protein', { value: 'intensity' }), store('gene')] } } });
colourMap('A', GROUPS);
nameList('A', ['ACTB', 'CD3E', 'COL1A1']);
serveAs('B', [CELLS]);                       // cells only, no colour map, no store
answers.set('/tiles2d/C/metadata.json', async () => found({
  name: 'Dataset C', um_per_px: 0.5, raster: { image_size_px: [1024, 768], max_zoom: 2, tile_size: 256 }, vectors: { layers: [] } }));
await openPage();

// The points section: the name filter is the gene filter, a search box over its select.
assert.equal(byId('points-section').hidden, false);
assert.equal(byId('points-title').textContent, 'Transcripts');
const filter = byId('gene-filter');
assert.deepEqual(optionsOf(filter), [['', 'All genes'], ['ACTB', 'ACTB'], ['CD3E', 'CD3E'], ['COL1A1', 'COL1A1']]);
const nameBox = pointsBox().querySelector('.search-select');
assert.equal(nameBox.style.display, '');
assert.equal(filter.style.display, 'none');
await pick(filter, 'CD3E');
assert.equal(drawn(spot('CD3E')), 1);
assert.equal(drawn(spot('ACTB')), 0);
assert.equal(env().cells.gene, '');                                // the name filter does not colour the cells
assert.equal(env().cells.mode, 'original');
await pick(filter, '');

// The groups of names: Filter by and a legend, with "Other" for a name in no group.
const groups = pointsBox().querySelector('.feature-filter-select');
assert.deepEqual(optionsOf(groups), [['', 'Filter by...'], ['group', 'Gene group (3)']]);
assert.deepEqual(legendOf(pointsBox()), { title: 'Gene group', items: [['Immune', '#ff0000'], ['Stroma', '#0000ff'], ['Other', '#777777']] });
await pick(groups, 'group');
await tick(ticks(pointsBox()).find((t) => t.name === 'Immune'), true);
assert.equal(drawn(spot('CD3E')), 1);
assert.equal(drawn(spot('COL1A1')), 0);
assert.equal(drawn(spot('ACTB')), 0);                               // Other
assert.equal(drawn(cellOf()), 1);                                   // the cells are not a group of names
await pick(groups, '');
assert.equal(drawn(spot('ACTB')), 1);

// Color by: None and one entry per store, the gene store first; no categories of features, so no Filter by.
const colorBy = byId('color-by-select');
assert.deepEqual(optionsOf(colorBy), [['original', 'None'], ['store:genes', 'Gene (range)'], ['store:proteins', 'Protein (range)']]);
assert.equal(colorBy.value, 'original');
assert.equal(legendOf(cellsBox()), null);
assert.equal(cellsBox().querySelector('.feature-filter-select'), null);
const names = byId('color-by-name');
const colourBox = cellsBox().querySelector('.search-select');
assert.equal(colourBox.style.display, 'none');
await pick(colorBy, 'store:genes');
assert.equal(colourBox.style.display, '');
assert.deepEqual(optionsOf(names), [['', 'Select gene…'], ['CD3E', 'CD3E'], ['ACTB', 'ACTB']]);
assert.equal(env().cells.mode, 'value');
assert.deepEqual(fill(cellOf()), [255, 136, 0, 0]);                 // no name yet: drawn as with None
assert.deepEqual(line(cellOf()), [255, 136, 0, 204]);
await pick(colorBy, 'store:proteins');
assert.deepEqual(optionsOf(names), [['', 'Select protein…'], ['CD45', 'CD45']]);
await pick(colorBy, 'original');
assert.equal(colourBox.style.display, 'none');
assert.equal(env().cells.mode, 'original');

// Another dataset: its own sections. Cells without anything to choose: no Color by, no Filter by, no points section.
choose('B'); await settle();
assert.equal(byId('cells-section').hidden, false);
assert.equal(byId('color-by-select'), null);
assert.equal(cellsBox().querySelector('.feature-filter-select'), null);
assert.ok(cellsBox().querySelector('.outline-toggle'));
assert.ok(cellsBox().querySelector('.opacity-slider'));
assert.equal(byId('points-section').hidden, true);
assert.deepEqual(optionsOf(filter), [['', 'All genes']]);
assert.equal(pointsBox().querySelectorAll('.feature-filter-select').length, 0);
assert.equal(env().cells.layer, 'cells');
assert.equal(env().filterValue, '');
assert.equal(env().hiddenCats, null);

// An image without vector layers: neither section.
choose('C'); await settle();
assert.equal(byId('cells-section').hidden, true);
assert.equal(byId('points-section').hidden, true);
assert.equal(env().cells, null);
assert.equal(byId('layer-panel').querySelectorAll('.search-select').filter((b) => b.style.display !== 'none').length, 0);

// Back: one search box per select, however often a dataset is shown.
choose('A'); await settle();
assert.equal(pointsBox().querySelectorAll('.search-select').length, 1);
assert.equal(pointsBox().querySelectorAll('.feature-filter-select').length, 1);
assert.equal(pointsBox().querySelectorAll('.color-legend').length, 1);
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""

_SECTIONS_VALUES = _SECTIONS_PREAMBLE + r"""
datasets('A', 'B');
serveAs('A', [CELLS], { top: { expression_lod: { enabled: true, layer: 'cells' } } });
nameList('A', ['CD3E', 'ACTB']);
serveAs('B', [CELLS]);
await openPage();

const colorBy = byId('color-by-select');
assert.deepEqual(optionsOf(colorBy), [['original', 'None'], ['inline:total', 'Total counts (range)'], ['inline:name', 'Gene (range)']]);
const range = cellsBox().querySelector('.color-by-range');
assert.equal(range.style.display, 'none');

// The total: no name to choose; the range inputs and the legend come with the values.
await pick(colorBy, 'inline:total');
assert.deepEqual(fill(cellOf({ total_counts: 300 })), TOP);
assert.deepEqual(fill(cellOf({ total_counts: 0 })), DIM);
assert.deepEqual(line(cellOf({ total_counts: 300 })), [255, 136, 0, 204]);
assert.equal(range.style.display, '');
assert.equal(range.querySelector('.filter-range-hint').textContent, 'Range: 0 – 300');
assert.deepEqual(range.querySelectorAll('.filter-numeric-label').map((l) => l.textContent), ['≥', '≤']);
assert.deepEqual(legendOf(cellsBox()), { title: 'Total counts',
  items: [['> 0', '#2929e0'], ['4.69', '#29e0e0'], ['37.5', '#29e029'], ['127', '#e0e029'], ['300', '#e02929'],
          ['0 or no value', '#1a1a1a']] });
assert.ok(!titleOf(cellsBox()).classList.contains('legend-name'));   // a title that is not a name
assert.equal(cellsBox().querySelector('.search-select').style.display, 'none');

// The range inputs: a value outside them is dim, and the legend says so.
const [low, high] = range.querySelectorAll('.filter-numeric-input');
low.value = '200'; low.fire('change'); await settle();
assert.deepEqual(fill(cellOf({ total_counts: 100 })), DIM);
assert.deepEqual(fill(cellOf({ total_counts: 300 })), TOP);
assert.deepEqual(legendOf(cellsBox()).items[5], ['0, no value or out of range', '#1a1a1a']);
high.value = '250'; high.fire('change'); await settle();
assert.deepEqual(fill(cellOf({ total_counts: 300 })), DIM);
low.value = ''; low.fire('change'); high.value = 'x'; high.fire('change'); await settle();
assert.deepEqual(fill(cellOf({ total_counts: 100 })), [...fill(cellOf({ total_counts: 100 })).slice(0, 3), 230]);
assert.deepEqual(legendOf(cellsBox()).items[5], ['0 or no value', '#1a1a1a']);

// A name carried in the tiles: the search box lists the dataset's names; until one is chosen, as with None.
await pick(colorBy, 'inline:name');
assert.equal(range.style.display, 'none');
assert.equal(legendOf(cellsBox()), null);
const names = byId('color-by-name');
assert.deepEqual(optionsOf(names), [['', 'Select gene…'], ['CD3E', 'CD3E'], ['ACTB', 'ACTB']]);
assert.deepEqual(fill(cellOf({ expression: '{"CD3E":1}', total_counts: 300 })), [255, 136, 0, 0]);
await pick(names, 'CD3E');
assert.deepEqual(fill(cellOf({ expression: '{"CD3E":1}' })), TOP);
assert.deepEqual(fill(cellOf({ expression: '{"ACTB":1}' })), DIM);
assert.equal(legendOf(cellsBox()).title, 'CD3E');
assert.ok(titleOf(cellsBox()).classList.contains('legend-name'));   // a name keeps its case
assert.equal(range.querySelector('.filter-range-hint').textContent, 'Range: 0 – 1');
// No name again: as with None, no legend.
await pick(names, '');
assert.deepEqual(fill(cellOf({ expression: '{"CD3E":1}' })), [255, 136, 0, 0]);
assert.equal(legendOf(cellsBox()), null);
assert.equal(range.style.display, 'none');

// Another dataset starts from its own first choice; nothing of the earlier colouring stays.
await pick(names, 'CD3E');
let release; const gate = new Promise((r) => { release = r; });
answers.set('/tiles2d/B/gene_colormap.json', async () => { await gate; return missing(); });
choose('B'); await settle();
assert.equal(env().cells, null);                 // while B's own files load, nothing of A's colouring is left
release(); await settle();
assert.equal(env().cells.mode, 'original');
assert.equal(env().cells.gene, '');
assert.deepEqual(fill(cellOf({ expression: '{"CD3E":1}', total_counts: 300 })), [255, 136, 0, 0]);
assert.equal(byId('color-by-select'), null);
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


# ---- Cells drawn as points (their centres) that carry the dataset's facets: one layer, one section.
_SECTIONS_POINT_CELLS = _SECTIONS_PREAMBLE + r"""
const CELL_POINTS = { id: 'cells', name: 'Cells', type: 'point', min_zoom: 0, max_zoom: 2, color: '#ff8800' };
const labels = { feature_label: 'Cell type', feature_label_plural: 'cell types' };
datasets('P', 'Q', 'R');
serveAs('P', [CELL_POINTS], { vectors: labels, top: { facets: {
  layer: 'cells', layout: 'long', storage: 'asset', fieldenums: { gene: ['CD3E'] },
  assets: [{ role: 'facets', facet: 'gene', href: 'genes.parquet', name: 'genes', media_type: 'application/vnd.apache.parquet' }] } } });
colourMap('P', TYPES); nameList('P', ['B cell', 'T cell']);
serveAs('Q', [CELL_POINTS], { vectors: labels });   // points alone, no facets
colourMap('Q', TYPES); nameList('Q', ['B cell', 'T cell']);
serveAs('R', [CELLS]);                              // cells as polygons
await openPage();
const point = (type) => ({ properties: { layerName: 'cells', cell_id: 7, gene_name: type } });

// One section for the layer: the Cells section. No second one with the name filter.
assert.deepEqual(byId('layer-toggles').querySelectorAll('.layer-toggle').map((r) => r.textContent), ['Image', 'Cellsz0+']);
assert.equal(byId('cells-section').hidden, false);
assert.equal(byId('cells-title').textContent, 'Cells');
assert.equal(byId('points-section').hidden, true);
assert.equal(byId('layer-panel').querySelectorAll('.search-select').filter((b) => b.style.display !== 'none').length, 0);
// A point has no outline to switch off.
assert.equal(cellsBox().querySelector('.outline-toggle'), null);
// Its controls work on the points: the categories colour them, "Filter by" shows the ticked ones.
const colorBy = byId('color-by-select');
assert.deepEqual(optionsOf(colorBy), [['original', 'None'], ['category', 'Cell type (2)'], ['store:genes', 'Gene (range)']]);
assert.equal(colorBy.value, 'category');
assert.deepEqual(fill(point('T cell')), [255, 0, 0, 179]);
const filterBy = cellsBox().querySelector('.feature-filter-select');
assert.deepEqual(optionsOf(filterBy), [['', 'Filter by...'], ['category', 'Cell type (2)']]);
await pick(filterBy, 'category');
await tick(ticks(cellsBox()).find((t) => t.name === 'B cell'), true);
assert.equal(drawn(point('B cell')), 1);
assert.equal(drawn(point('T cell')), 0);
await pick(colorBy, 'original');
assert.deepEqual(fill(point('B cell')), [255, 136, 0, 179]);        // None: the layer's colour

// Points alone: no Cells section, and the points section with its name filter, as before.
choose('Q'); await settle();
assert.equal(byId('cells-section').hidden, true);
assert.equal(byId('points-section').hidden, false);
assert.equal(byId('points-title').textContent, 'Cells');
assert.deepEqual(optionsOf(byId('gene-filter')).map((o) => o[1]), ['All cell types', 'B cell', 'T cell']);

// Cells as polygons keep their Outlines switch.
choose('R'); await settle();
assert.equal(byId('cells-section').hidden, false);
assert.notEqual(cellsBox().querySelector('.outline-toggle'), null);
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


@pytest.mark.parametrize(
    "scenario",
    [_SECTIONS_CATEGORIES, _SECTIONS_POINTS, _SECTIONS_VALUES, _SECTIONS_POINT_CELLS],
    ids=["categories", "points-and-stores", "values", "cells-as-points"],
)
def test_the_layer_panel_sections(scenario):
    _run(_page_module(), scenario)


# ---- Stores read as the browser reads them: Parquet files, by HTTP range. A wide store (one column per name)
# with a long gene store beside it in the same block.
def _parquet(columns: dict) -> str:
    """A small Parquet file as base64 text."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    sink = io.BytesIO()
    pq.write_table(pa.table(columns), sink, compression="NONE")
    return base64.b64encode(sink.getvalue()).decode()


def _store_files() -> dict[str, str]:
    ids = [str(i) for i in range(1, 201)]
    # m_small: cell 1 has zero, cells 2..199 rise to 0.00995, cell 200 is one bright cell (0.5)
    small = [0.0] + [i / 200 * 0.01 for i in range(2, 200)] + [0.5]
    return {
        "__WIDE__": _parquet({"cell_id": ids, "m_small": small, "m_big": [10.0 * i for i in range(1, 201)]}),
        "__LONG__": _parquet({
            "cell_id": ["1", "2", "3", "2"],
            "gene": ["GENE_A", "GENE_A", "GENE_A", "GENE_B"],
            "count": [5, 9, 2, 4],
        }),
        "__TERMS__": _parquet({"gene": ["GENE_A", "GENE_B"]}),
    }


_SECTIONS_STORE_FILES = _SECTIONS_PREAMBLE + r"""
// Files of the server, read whole or by range.
const files = new Map();
const plainFetch = globalThis.fetch;
globalThis.fetch = async (url, init = {}) => {
  const bytes = files.get(String(url));
  if (!bytes) return plainFetch(url, init);
  requests.push(String(url));
  if ((init.method || 'GET') === 'HEAD') return { ok: true, status: 200, headers: new Headers({ 'Content-Length': String(bytes.length) }) };
  const range = /bytes=(\d+)-(\d*)/.exec(new Headers(init.headers || {}).get('Range') || '');
  const a = range ? +range[1] : 0, b = range && range[2] !== '' ? +range[2] : bytes.length - 1;
  const part = bytes.slice(a, b + 1);
  return { ok: true, status: range ? 206 : 200, body: {}, headers: new Headers({ 'Content-Length': String(part.length) }),
           arrayBuffer: async () => part.buffer };
};
const serveFile = (url, base64) => files.set(url, Uint8Array.from(Buffer.from(base64, 'base64')));

datasets('W');
const PARQUET = 'application/vnd.apache.parquet';
serveAs('W', [CELLS], { top: { facets: { layer: 'cells', key: 'cell_id', storage: 'asset', layout: 'wide',
  fields: { m_small: 'float', m_big: 'float' },
  assets: [
    { role: 'facets', name: 'markers', href: 'facets/markers.parquet', media_type: PARQUET, layout: 'wide', title: 'Stain' },
    { role: 'facets', name: 'expression', href: 'facets/expression.parquet', media_type: PARQUET, layout: 'long', facet: 'gene',
      key: 'cell_id', value: 'count', terms: { href: 'facets/expression_terms.parquet', key: 'gene' } },
  ] } } });
serveFile('/tiles2d/W/facets/markers.parquet', '__WIDE__');
serveFile('/tiles2d/W/facets/expression.parquet', '__LONG__');
serveFile('/tiles2d/W/facets/expression_terms.parquet', '__TERMS__');
await openPage();

// The long store of a wide block is offered too, the gene store first; the wide entry has the store's title.
const colorBy = byId('color-by-select');
assert.deepEqual(optionsOf(colorBy), [['original', 'None'], ['store:expression', 'Gene (range)'], ['wide', 'Stain (range)']]);
const names = byId('color-by-name');
const range = cellsBox().querySelector('.color-by-range');

// The wide store. Its values are far below 1: the ramp ends at the 99th percentile of the positive ones, so
// one bright cell does not flatten it and the others are not all the bottom colour.
await pick(colorBy, 'wide');
assert.deepEqual(optionsOf(names), [['', 'Select stain…'], ['m_big', 'm_big'], ['m_small', 'm_small']]);
await pick(names, 'm_small');
await until(() => env().cells.values);
assert.ok(Math.abs(env().cells.max - 0.00995) < 1e-9, String(env().cells.max));
assert.equal(range.querySelector('.filter-range-hint').textContent, 'Range: 0 – 0.00995');
assert.deepEqual(fill(cellOf({ cell_id: '199' })), TOP);
assert.deepEqual(fill(cellOf({ cell_id: '200' })), TOP);            // the bright cell: past the top
assert.deepEqual(fill(cellOf({ cell_id: '1' })), DIM);              // zero
assert.deepEqual(fill(cellOf({ cell_id: 'none' })), DIM);           // no value
const mid = fill(cellOf({ cell_id: '100' }));
assert.notDeepEqual(mid, DIM); assert.notDeepEqual(mid, TOP);
// The legend names what is not filled, and the name keeps its case.
const legend = legendOf(cellsBox());
assert.equal(legend.title, 'm_small');
assert.ok(titleOf(cellsBox()).classList.contains('legend-name'));
assert.deepEqual(legend.items.map((i) => i[0]), ['> 0', '0.000155', '0.00124', '0.0042', '0.00995', '0 or no value']);
assert.deepEqual(legend.items[5], ['0 or no value', '#1a1a1a']);

// The long gene store: its names come from its own table of names; counts end at the largest.
await pick(colorBy, 'store:expression');
await until(() => names.querySelectorAll('option').length > 1);
assert.deepEqual(optionsOf(names), [['', 'Select gene…'], ['GENE_A', 'GENE_A'], ['GENE_B', 'GENE_B']]);
await pick(names, 'GENE_A');
await until(() => env().cells.values);
assert.equal(env().cells.max, 9);
assert.equal(range.querySelector('.filter-range-hint').textContent, 'Range: 0 – 9');
assert.deepEqual(fill(cellOf({ cell_id: '2' })), TOP);
assert.deepEqual(fill(cellOf({ cell_id: '4' })), DIM);              // no row in the store
// Hovering a cell shows the chosen name's value from the long store, in a wide block as in a long one.
const hoverText = (id) => { vectorLayer().props.onHover({ object: cellOf({ cell_id: id }), index: -1 }); return byId('info-content').textContent; };
assert.match(hoverText('2'), /GENE_A \(facet\): 9$/);   // a gene store's row is labelled so
assert.match(hoverText('4'), /GENE_A \(facet\): 0$/);
// With a column of the wide store chosen, no value of the gene store is shown (the wide store's values have a
// row of their own, "markers", when the store is small enough to be read whole).
await pick(colorBy, 'wide');
await pick(names, 'm_big');
await until(() => env().cells.values && env().cells.max > 100);
assert.doesNotMatch(hoverText('2'), /GENE_A|\(facet\)/);        // nor the column as if it were a gene
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_cells_are_coloured_from_store_files():
    scenario = _SECTIONS_STORE_FILES
    for mark, content in _store_files().items():
        assert scenario.count(mark) == 1, mark
        scenario = scenario.replace(mark, content)
    _run(_page_module(), scenario)


def test_the_layer_panel_is_made_of_folding_sections():
    html = _text(V2 / "index.html")
    for part in (
        '<details class="section" data-section="layers" open>',
        '<details class="section" id="cells-section" data-section="cells" open hidden>',
        '<details class="section" id="points-section" data-section="points" open hidden>',
        '<select id="gene-filter" aria-labelledby="points-title">',
    ):
        assert part in html, part
    assert 'id="color-legend"' not in html and "gene-filter-title" not in html
    main = _text(DECK / "main.js")
    assert "rememberSections(document.getElementById('layer-panel'));" in main
    assert "{ filters: false }" in main
    assert "window._hiddenGeneCategories" not in main and "Cell Expression" not in main


def test_colour_by_unit_tests():
    for name in ("colorBy.test.mjs",):
        r = subprocess.run([_node(), "--test", str(DECK / name)], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([_node(), "--test", str(JS / "ValueRamp.test.mjs")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


_SHARED_BLOCK = re.compile(r"[ \t]*/\* shared-panel-controls:begin.*?shared-panel-controls:end \*/", re.S)


def test_the_two_viewers_share_their_panel_styles_ramp_and_picker():
    """One look in 2D and 3D: the same rules for the shared controls, the same ramp, the same colour picker."""
    v3 = V2.parent / "viewer3d"
    block3 = _SHARED_BLOCK.search(_text(v3 / "index.html"))
    block2 = _SHARED_BLOCK.search(_text(V2 / "css" / "deck.css"))
    assert block3 and block2
    assert block3.group(0) == block2.group(0)
    for rule in ("details.section {", ".color-by-select", ".filter-value-list {", ".color-legend {", ".opacity-row {"):
        assert rule in block3.group(0), rule
    assert (JS / "ValueRamp.js").read_bytes() == (v3 / "js" / "ValueRamp.js").read_bytes()
    assert (JS / "ColorPicker.js").read_bytes() == (v3 / "js" / "ColorPicker.js").read_bytes()
    for page in ("index.html", "leaflet.html"):
        assert 'href="css/style.css?v=31"' in _text(V2 / page), page
    # one accent in both
    for sheet in ("css/style.css", "css/deck.css"):
        assert "#63b3ed" not in _text(V2 / sheet), sheet


@pytest.mark.parametrize("script", ["js/deck/main.js", "js/main.js"])
def test_a_swatch_opens_the_colour_picker_and_does_not_cycle(script):
    text = _text(V2 / script)
    assert "toggleColorPicker(sw, _TINTS, c.color" in text
    assert "_TINTS.indexOf(c.color) + 1" not in text


def test_layer_panel_unit_tests():
    r = subprocess.run(
        [_node(), "--test", str(JS / "LayerPanel.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_worker_is_named_relative_to_the_page():
    main = _text(DECK / "main.js")
    m = re.search(r"new URL\('([^']+)', document\.baseURI\)", main)
    assert m and m.group(1) == "js/vendor/loaders.gl-mvt-worker.js"
    assert (V2 / m.group(1)).is_file()


def test_the_pages_name_the_new_versions():
    index = _text(V2 / "index.html")
    assert 'src="js/deck/main.js?v=14"' in index
    assert 'href="css/deck.css?v=7"' in index
    assert 'src="js/main.js?v=45"' in _text(V2 / "leaflet.html")


# ---------------------------------------------------------------------------------------------------------
# The deck page in node. Its script runs from its own text, with its imports made absolute; the browser is
# stood in for: a small DOM made from the page's body, deck.gl's classes (which record what the page makes
# of them), and a server behind fetch whose answers each scenario sets.

_VOID = {"area", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}


class _Body(HTMLParser):
    """A page's body as nested lists, [tag, {attribute: value}, [children]], text as strings; no scripts."""

    def __init__(self):
        super().__init__()
        self.tree = None
        self._open = []

    def handle_starttag(self, tag, attrs):
        if tag == "body":
            self.tree = ["body", {}, []]
            self._open = [self.tree]
        elif self._open and tag != "script":
            node = [tag, {k: "" if v is None else v for k, v in attrs}, []]
            self._open[-1][2].append(node)
            if tag not in _VOID:
                self._open.append(node)

    def handle_endtag(self, tag):
        if tag == "body":
            self._open = []
        elif self._open and tag != "script" and tag not in _VOID:
            self._open.pop()

    def handle_data(self, data):
        if self._open and data.strip():
            self._open[-1][2].append(data.strip())


def _body(page: str) -> str:
    parser = _Body()
    parser.feed(_text(V2 / page))
    return json.dumps(parser.tree)


def _page_module() -> str:
    """The deck page's script with every import made absolute, so that node can run it from its text."""
    src = _text(DECK / "main.js")
    out = re.sub(
        r"(from ')(\.{1,2}/[^']+)(')",
        lambda m: m.group(1) + (DECK / m.group(2)).resolve().as_uri() + m.group(3),
        src,
    )
    assert "from '." not in out
    return out


def _load_dataset(script: str) -> str:
    """A page script's loadDataset, from its keyword to its closing brace."""
    start = script.index("async function loadDataset(")
    return script[start : script.index("\n}\n", start) + 2]


def _first_await(body: str) -> int:
    """Where the first `await` outside a comment is."""
    for m in re.finditer(r"\bawait\b", body):
        if "//" not in body[body.rfind("\n", 0, m.start()) + 1 : m.start()]:
            return m.start()
    raise AssertionError("no await")


_BROWSER = r"""
import assert from 'node:assert/strict';
const [, script, bodyTree, jsUrl] = process.argv;

// ---- A small DOM: the page's body made from its HTML; elements found by id and by simple selectors
// (tag, #id, .class, descendants, lists). innerHTML is kept as the string set; its text is that string
// without tags.
function textNode(data) {
  return { nodeType: 3, parentNode: null, data: String(data), get textContent() { return this.data; } };
}
function descendants(e) {
  const out = [];
  for (const c of e.childNodes) if (c.nodeType === 1) out.push(c, ...descendants(c));
  return out;
}
function matchesOne(e, simple) {
  const m = /^([a-z0-9]*)((?:[#.][\w-]+)*)$/i.exec(simple);
  if (!m) throw new Error('a selector this DOM does not read: ' + simple);
  if (m[1] && e.tagName !== m[1].toUpperCase()) return false;
  return (m[2].match(/[#.][\w-]+/g) || []).every((p) =>
    (p[0] === '#' ? e.id === p.slice(1) : e.classList.contains(p.slice(1))));
}
function matches(e, selector) {
  return selector.split(',').some((one) => {
    const parts = one.trim().split(/\s+/);
    if (!matchesOne(e, parts[parts.length - 1])) return false;
    let i = parts.length - 2;
    for (let p = e.parentNode; p && i >= 0; p = p.parentNode) if (matchesOne(p, parts[i])) i--;
    return i < 0;
  });
}
function element(tag) {
  const listeners = {};
  const e = {
    nodeType: 1, tagName: tag.toUpperCase(), id: '', className: '', parentNode: null, childNodes: [], html: '',
    hidden: false, value: '', checked: false, type: '', title: '', href: '', dataset: {}, attributes: {},
    style: { setProperty(name, value) { this[name] = value; } },
    clientWidth: 800, clientHeight: 600,
    getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; },
    get children() { return this.childNodes.filter((n) => n.nodeType === 1); },
    get firstChild() { return this.childNodes[0] || null; },
    get nextSibling() {
      const s = this.parentNode ? this.parentNode.childNodes : [];
      return s[s.indexOf(this) + 1] || null;
    },
    get classList() {
      const names = () => this.className.split(/\s+/).filter(Boolean);
      return {
        contains: (c) => names().includes(c),
        add: (...cs) => { this.className = [...new Set([...names(), ...cs])].join(' '); },
        remove: (...cs) => { this.className = names().filter((c) => !cs.includes(c)).join(' '); },
      };
    },
    get textContent() {
      return this.html.replace(/<[^>]*>/g, '') + this.childNodes.map((n) => n.textContent).join('');
    },
    set textContent(t) { this.html = ''; this.childNodes = []; if (String(t)) this.appendChild(textNode(t)); },
    get innerHTML() {
      return this.html + this.childNodes.map((n) => (n.nodeType === 1 ? n.innerHTML : n.data)).join('');
    },
    set innerHTML(h) { this.childNodes = []; this.html = String(h); },
    appendChild(n) { return this.insertBefore(n, null); },
    insertBefore(n, ref) {
      if (n.parentNode) n.parentNode.removeChild(n);
      const at = ref ? this.childNodes.indexOf(ref) : -1;
      if (at < 0) this.childNodes.push(n); else this.childNodes.splice(at, 0, n);
      n.parentNode = this;
      return n;
    },
    removeChild(n) { this.childNodes.splice(this.childNodes.indexOf(n), 1); n.parentNode = null; return n; },
    remove() { if (this.parentNode) this.parentNode.removeChild(this); },
    after(n) { this.parentNode.insertBefore(n, this.nextSibling); },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; },
    querySelectorAll(selector) { return descendants(this).filter((d) => matches(d, selector)); },
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
    closest(selector) {
      for (let n = this; n && n.nodeType === 1; n = n.parentNode) if (matches(n, selector)) return n;
      return null;
    },
    addEventListener(type, fn) { (listeners[type] ??= []).push(fn); },
    removeEventListener(type, fn) { listeners[type] = (listeners[type] || []).filter((f) => f !== fn); },
    fire(type, event = {}) {
      for (const fn of [...(listeners[type] || [])]) fn(Object.assign({ target: e, stopPropagation() {} }, event));
    },
  };
  return e;
}
function build(node) {
  if (typeof node === 'string') return textNode(node);
  const [tag, attributes, kids] = node;
  const e = element(tag);
  for (const [k, v] of Object.entries(attributes)) {
    if (k === 'id') e.id = v;
    else if (k === 'class') e.className = v;
    else if (k === 'hidden') e.hidden = true;
    else e.setAttribute(k, v);
  }
  for (const k of kids) e.appendChild(build(k));
  return e;
}
const body = build(JSON.parse(bodyTree));
const byId = (id) => descendants(body).find((e) => e.id === id) || null;
// The dataset selector as a browser has it: one option selected, the first by default, or none once its index is
// set to -1 or its value names no option; its value is the selected option's.
function selectLike(select) {
  let index = null;
  const options = () => select.querySelectorAll('option');
  Object.defineProperty(select, 'selectedIndex', {
    get() { const n = options().length; return index === null || index >= n ? (n ? 0 : -1) : index; },
    set(i) { index = Number(i) >= 0 && Number(i) < options().length ? Number(i) : -1; },
  });
  Object.defineProperty(select, 'value', {
    get() { const o = options()[select.selectedIndex]; return o ? o.value : ''; },
    set(v) { index = options().findIndex((o) => o.value === String(v)); },
  });
}
if (byId('dataset-select')) selectLike(byId('dataset-select'));

// What a canvas answers when asked for a context (a WebGL2 context by default); every kind asked is recorded.
let webgl2 = () => ({ getExtension: () => null });
const contextsAsked = [];
globalThis.document = {
  body, baseURI: 'http://localhost/viewer2d/',
  getElementById: byId,
  createElement(tag) {
    const e = element(tag);
    if (tag === 'canvas') e.getContext = (kind) => { contextsAsked.push(kind); return webgl2(kind); };
    return e;
  },
  createTextNode: textNode,
  querySelectorAll: (selector) => body.querySelectorAll(selector),
  querySelector: (selector) => body.querySelector(selector),
};
globalThis.window = globalThis;

// ---- deck.gl: every Deck and layer the page makes is kept with its props; nothing is drawn.
class Layer { constructor(props) { this.props = props; } }
const decks = [];
globalThis.deck = {
  Deck: class {
    constructor(props) { this.props = Object.assign({}, props); decks.push(this); }
    setProps(props) { Object.assign(this.props, props); }
    getViewports() { return [{ unproject: ([x, y]) => [x / 4, y / 4] }]; }
  },
  OrthographicView: class {},
  // Keeps the keys it was built with, so a scenario can read what a transition runs over.
  LinearInterpolator: class { constructor(keys) { this.keys = keys; } },
  DataFilterExtension: class {}, _Tileset2D: class {},
  TileLayer: class extends Layer {}, MVTLayer: class extends Layer {}, BitmapLayer: class extends Layer {},
  SolidPolygonLayer: class extends Layer {}, GeoJsonLayer: class extends Layer {},
};

// ---- The server: every address asked for is recorded; one without an answer is missing (404).
const requests = [];
const answers = new Map();
const missing = () => ({ ok: false, status: 404, json: async () => { throw new SyntaxError('not JSON'); } });
const found = (content) => ({ ok: true, status: 200, json: async () => structuredClone(content) });
globalThis.fetch = async (url) => {
  requests.push(String(url));
  const answer = answers.get(String(url));
  return answer ? answer() : missing();
};
function descriptor(id) {
  return {
    name: 'Dataset ' + id, um_per_px: 0.5,
    raster: { image_size_px: [1024, 768], max_zoom: 2, tile_size: 256 },
    vectors: { path: 'vectors/{z}/{x}/{y}.pbf',
               layers: [{ id: 'cells', name: 'Cells', type: 'polygon', min_zoom: 0, max_zoom: 2, color: '#ff8800' }] },
    properties: { Tissue: 'tissue of ' + id },
  };
}
function datasets(...list) {
  answers.set('/tiles2d/datasets.json', async () => found(list.map((id) => ({ id, name: 'Dataset ' + id }))));
}
function serve(id) { answers.set(`/tiles2d/${id}/metadata.json`, async () => found(descriptor(id))); }
function fail(id, message) { answers.set(`/tiles2d/${id}/metadata.json`, async () => { throw new Error(message); }); }
// A descriptor that comes when the scenario says: .serve(), or .fail(message).
function slow(id) {
  let answer;
  const promise = new Promise((resolve, reject) => {
    answer = { serve: () => resolve(found(descriptor(id))), fail: (message) => reject(new Error(message)) };
  });
  answers.set(`/tiles2d/${id}/metadata.json`, () => promise);
  return answer;
}
// Any address answered when the scenario says: .serve(content), or .missing().
function pending(url) {
  let answer;
  const promise = new Promise((resolve) => {
    answer = { serve: (content) => resolve(found(content)), missing: () => resolve(missing()) };
  });
  answers.set(url, () => promise);
  return answer;
}

const warnings = [];
console.warn = (...args) => { warnings.push(args.map(String).join(' ')); };
const rejections = [];
process.on('unhandledRejection', (reason) => { rejections.push(String(reason)); });
async function settle() { for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0)); }

// ---- The page.
const { InfoPanel } = await import(new URL('InfoPanel.js', jsUrl));
async function openPage(search = '') {
  globalThis.location = { search };
  await import('data:text/javascript;base64,' + Buffer.from(script).toString('base64'));
  await settle();
}
const select = () => byId('dataset-select');
// A visitor's choice in the selector: as in a browser, `change` comes only when the selection changes.
function choose(id) {
  const before = select().selectedIndex;
  select().value = id;
  if (select().selectedIndex !== before) select().fire('change');
}
const layers = () => (decks.length ? decks[0].props.layers : []);
const ids = () => layers().map((l) => l.props.id);
// deck.gl 9.4.2 draws the per-axis zoom when the view state has one, and `zoom` otherwise.
const handed = () => decks[0].props.viewState;
const drawnZoom = () => handed().zoomX ?? handed().zoom;
// A view state as deck.gl reports it (a wheel step, a drag, a step of a transition): the per-axis zoom keys
// and its own limits come with it.
function fromDeck(zoom, target = [500, 400], interactionState = {}, extra = {}) {
  decks[0].props.onViewStateChange({
    interactionState,
    viewState: {
      height: 600, maxBounds: null, maxBoundsPadding: 0, maxZoomX: Infinity, maxZoomY: Infinity,
      minZoomX: -Infinity, minZoomY: -Infinity, rubberBand: false, target, width: 800, zoom,
      zoomAxis: 'all', zoomX: zoom, zoomY: zoom, ...extra,
    },
  });
}
const click = (id) => byId(id).fire('click');
const vectorLayer = () => layers().find((l) => l instanceof deck.MVTLayer);
// The addresses the layers drawn ask for, for their first tile.
async function tileRequests() {
  const from = requests.length;
  for (const l of layers()) {
    const signal = new AbortController().signal;
    if (l.props.getTileData) await l.props.getTileData({ index: { x: 0, y: 0, z: 0 }, signal });
    if (l instanceof deck.MVTLayer) {
      await l.props.fetch(l.props.data, { loadOptions: { mvt: { tileIndex: { x: 0, y: 0, z: 0 } } }, signal });
    }
  }
  return requests.slice(from);
}
// A click on the cell layer's box in the layer panel: the page draws its layers again.
function toggleCells() {
  const row = byId('layer-toggles').querySelectorAll('.layer-toggle')
    .find((r) => r.textContent.includes('Cells'));
  const box = row.querySelector('input');
  box.checked = !box.checked;
  box.fire('change');
}
const notes = () => byId('layer-toggles').querySelectorAll('.raster-note').map((n) => n.textContent);
const info = () => byId('info-content').textContent;
const feature = (cell) => ({ object: { properties: { layerName: 'cells', cell_id: cell } }, index: -1 });
const descriptorAsks = (id) => requests.filter((u) => u === `/tiles2d/${id}/metadata.json`).length;
"""


def _run(script: str, scenario: str, page: str = "index.html") -> None:
    r = subprocess.run(
        [
            _node(),
            "--input-type=module",
            "-e",
            _BROWSER + scenario,
            script,
            _body(page),
            JS.as_uri() + "/",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith("ok"), r.stdout + r.stderr


_NO_WEBGL2 = r"""
webgl2 = __CANVAS__;
await openPage('?dataset=x&debug');
assert.equal(decks.length, 0);                       // no map
assert.deepEqual(requests, []);                      // no datasets.json, nothing at all
assert.deepEqual(contextsAsked, ['webgl2']);
assert.equal(globalThis._deckViewer, undefined);
const map = byId('map');
const sentence = 'This viewer needs WebGL2, which this browser does not provide.';
const links = map.querySelectorAll('a');
assert.equal(links.length, 1);
assert.equal(links[0].textContent, 'Open the Leaflet viewer');
assert.equal(links[0].href, 'leaflet.html?dataset=x&debug');
assert.equal(map.textContent, sentence + 'Open the Leaflet viewer');
assert.ok(body.classList.contains('without-webgl2'), body.className);   // the controls that do nothing go
assert.deepEqual(rejections, []);
console.log('ok');
"""


@pytest.mark.parametrize(
    "canvas",
    ["() => null", "() => { throw new Error('WebGL2 is blocklisted on this GPU'); }"],
    ids=["null", "throws"],
)
def test_without_webgl2_the_page_says_so_and_makes_no_map(canvas):
    _run(_page_module(), _NO_WEBGL2.replace("__CANVAS__", canvas))


def _css_rules(css: str) -> list[tuple[list[str], str]]:
    """Each rule of a stylesheet as (its selectors, its declarations), comments left out."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return [
        ([s.strip() for s in selectors.split(",")], body)
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
    ]


def _z_index(declarations: str) -> int:
    m = re.search(r"z-index\s*:\s*(\d+)", declarations)
    return int(m.group(1)) if m else 0


# Every control of the page sits in one of these; without WebGL2 none of them does anything.
_CONTROLS = [
    "#dataset-selector",
    "#controls-topleft",
    "#controls-bottomright",
    "#layer-panel",
    "#info-panel",
]


def test_without_webgl2_only_the_message_is_shown_and_it_is_on_top():
    rules = _css_rules(_text(V2 / "css" / "deck.css"))
    hidden = {
        s.removeprefix("body.without-webgl2 ")
        for selectors, body in rules
        if re.search(r"display\s*:\s*none", body)
        for s in selectors
        if s.startswith("body.without-webgl2 ")
    }
    assert set(_CONTROLS) <= hidden, sorted(set(_CONTROLS) - hidden)
    # The message is above every panel.
    note = max(_z_index(body) for selectors, body in rules if ".no-webgl2" in selectors)
    panels = [
        _z_index(body)
        for selectors, body in _css_rules(_text(V2 / "css" / "style.css")) + rules
        if any(s in _CONTROLS for s in selectors)
    ]
    assert panels and note > max(panels), (note, panels)
    # The map, where the message goes, comes first; every other focusable element is inside a control hidden then.
    parser = _Body()
    parser.feed(_text(V2 / "index.html"))
    first = next(k for k in parser.tree[2] if not isinstance(k, str))
    assert first[1].get("id") == "map"

    def focusable_outside(node, inside):
        tag, attributes, kids = node
        here = inside or ("#" + attributes.get("id", "")) in _CONTROLS
        found = (
            []
            if here or tag not in ("a", "button", "input", "select", "textarea")
            else [attributes]
        )
        return found + [
            f for k in kids if not isinstance(k, str) for f in focusable_outside(k, here)
        ]

    assert not focusable_outside(parser.tree, False)


_FAILED_AFTER_A = r"""
datasets('A', 'B', 'C');
serve('A');
fail('B', 'the server did not answer');
await openPage();
assert.equal(decks.length, 1);
assert.deepEqual(ids(), ['raster-A', 'vector-A']);

choose('B');
await settle();
assert.deepEqual(rejections, []);
const note = 'Dataset B cannot be loaded: the server did not answer';
assert.deepEqual(notes(), [note]);
assert.ok(warnings.includes(note), warnings.join('\n'));
assert.equal(select().value, 'A');
assert.equal(_deckViewer.metadata.name, 'Dataset A');
assert.equal(byId('properties-panel').hidden, false);
assert.match(byId('properties-content').textContent, /tissue of A/);

// A toggle draws the layers again: they are dataset A's, under A's ids, and ask for A's tiles.
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
assert.ok(vectorLayer().props.data.startsWith('/tiles2d/A/vectors/'));
assert.deepEqual(await tileRequests(), ['/tiles2d/A/raster/0/0/0.png', '/tiles2d/A/vectors/0/0/0.pbf']);
assert.deepEqual(requests.filter((u) => u.includes('/B/')), ['/tiles2d/B/tilejson.json', '/tiles2d/B/metadata.json']);

// B can be chosen again: its descriptor is asked for again, and B is drawn when it comes.
serve('B');
choose('B');
await settle();
assert.equal(descriptorAsks('B'), 2);
assert.deepEqual(ids(), ['raster-B', 'vector-B']);
assert.equal(select().value, 'B');
assert.deepEqual(notes(), []);
assert.deepEqual(rejections, []);

// A dataset with no descriptor at either address (both answered 404) is said with the status, not a parser's words.
choose('C');
await settle();
assert.deepEqual(notes(), ['Dataset C cannot be loaded: HTTP 404']);
assert.equal(select().value, 'B');
assert.deepEqual(ids(), ['raster-B', 'vector-B']);
assert.deepEqual(rejections, []);
console.log('ok');
"""


# A stack shown, then a failed switch: its slider and its channel rows still drive it, and ask for its tiles.
_FAILED_AFTER_A_STACK = r"""
const stack = (id) => ({
  name: 'Dataset ' + id, um_per_px: 0.5, depth: { slice_count: 5 },
  rasters: [
    { id: '405', name: 'Nuclei', path: 'raster/405/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768], max_zoom: 2,
      tile_size: 256, is_default: true },
    { id: '488', name: 'Membrane', path: 'raster/488/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768], max_zoom: 2,
      tile_size: 256 },
  ],
  vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: [{ id: 'cells', name: 'Cells', type: 'polygon', min_zoom: 0, max_zoom: 2 }] },
});
datasets('A', 'B');
answers.set('/tiles2d/A/metadata.json', async () => found(stack('A')));
fail('B', 'the server did not answer');
await openPage();
choose('B');
await settle();
assert.deepEqual(rejections, []);

const slider = byId('z-sl');                  // the slice slider moves A's stack ...
slider.value = '3';
slider.fire('input');
await settle();
for (const l of layers()) if (l.props.id.endsWith('-z003')) l.props.onViewportLoad();
await settle();
assert.equal(byId('z-lab').textContent, '3');
assert.equal(_deckViewer.slice.shown, 3);
const second = byId('channel-control').querySelectorAll('.ch-row').find((r) => r.dataset.ch === '1');
second.querySelector('.ch-on').checked = true;    // ... and a channel turned on is A's
second.querySelector('.ch-on').fire('change');
await settle();
assert.ok(ids().includes('ch-A-tiles-1-z003'), ids().join());
assert.ok(ids().every((id) => !id.includes('B')), ids().join());
const asked = await tileRequests();
assert.ok(asked.includes('/tiles2d/A/raster/488/z003/0/0/0.png'), asked.join());
assert.ok(asked.every((u) => u.startsWith('/tiles2d/A/')), asked.join());
console.log('ok');
"""


def test_a_failed_descriptor_leaves_the_shown_dataset_as_it_is():
    _run(_page_module(), _FAILED_AFTER_A)
    _run(_page_module(), _FAILED_AFTER_A_STACK)


_FIRST_FAILS = r"""
datasets('B', 'A');
fail('B', 'the server did not answer');
await openPage();
assert.deepEqual(rejections, []);
const note = 'Dataset B cannot be loaded: the server did not answer';
// In the layer panel as the page has it before any dataset is shown.
assert.deepEqual(notes(), [note]);
assert.ok(warnings.includes(note), warnings.join('\n'));
assert.deepEqual(ids(), []);
assert.equal(byId('properties-panel').hidden, true);
// Nothing is shown, so no dataset is selected: choosing any, the failed one included, is a change.
assert.equal(select().selectedIndex, -1);
assert.equal(select().value, '');

// A second try asks for the descriptor again.
serve('B');
choose('B');
await settle();
assert.equal(descriptorAsks('B'), 2);
assert.deepEqual(ids(), ['raster-B', 'vector-B']);
assert.equal(select().value, 'B');
assert.deepEqual(notes(), []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_first_dataset_failing_says_so():
    _run(_page_module(), _FIRST_FAILS)


# A switch fails while the previous one is half built: its descriptor is in, its colour map is not yet, so the
# dataset shown before is gone and the next one is not drawn.
_FAILED_WHILE_HALF_BUILT = r"""
datasets('A', 'B', 'C');
serve('A');
await openPage();
serve('B');
const colourMapB = pending('/tiles2d/B/gene_colormap.json');
fail('C', 'the server did not answer');
choose('B');
await settle();
assert.deepEqual(ids(), []);
choose('C');
await settle();
assert.deepEqual(notes(), ['Dataset C cannot be loaded: the server did not answer']);
assert.deepEqual(ids(), []);
// Nothing is shown, so no dataset is selected.
assert.equal(select().selectedIndex, -1);
assert.equal(select().value, '');
// B's switch was given up: its colour map finishes nothing.
colourMapB.missing();
await settle();
assert.deepEqual(ids(), []);
assert.equal(select().selectedIndex, -1);

// The failed dataset itself can be chosen again.
serve('C');
choose('C');
await settle();
assert.equal(descriptorAsks('C'), 2);
assert.deepEqual(ids(), ['raster-C', 'vector-C']);
assert.equal(select().value, 'C');
assert.deepEqual(notes(), []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_a_failure_with_nothing_drawn_selects_no_dataset():
    _run(_page_module(), _FAILED_WHILE_HALF_BUILT)


# The colour map of a switch given up arrives after the next dataset is drawn: it colours nothing.
_GIVEN_UP_COLOUR_MAP = r"""
const colourMap = (color, fallback) => ({ categories: { Markers: { color, genes: ['Alpha', 'Beta'] } },
                                          default_color: fallback });
datasets('A', 'B', 'C', 'D');
serve('A');
await openPage();

// C has a colour map of its own.
serve('B');
let colourMapB = pending('/tiles2d/B/gene_colormap.json');
serve('C');
answers.set('/tiles2d/C/gene_colormap.json', async () => found(colourMap('#00ff00', '#0000ff')));
choose('B');
await settle();
choose('C');
await settle();
assert.deepEqual(ids(), ['raster-C', 'vector-C']);
assert.deepEqual(_deckViewer.env.colors.get('Alpha'), [0, 255, 0]);
colourMapB.serve(colourMap('#ff0000', '#ffff00'));
await settle();
assert.equal(_deckViewer.metadata.name, 'Dataset C');
assert.deepEqual(_deckViewer.env.colors.get('Alpha'), [0, 255, 0]);
assert.deepEqual(_deckViewer.env.defaultRgb, [0, 0, 255]);

// D has none.
colourMapB = pending('/tiles2d/B/gene_colormap.json');
serve('D');
choose('B');
await settle();
choose('D');
await settle();
assert.deepEqual(ids(), ['raster-D', 'vector-D']);
assert.equal(_deckViewer.env.colors, null);
colourMapB.serve(colourMap('#ff0000', '#ffff00'));
await settle();
assert.equal(_deckViewer.metadata.name, 'Dataset D');
assert.equal(_deckViewer.env.colors, null);
assert.notDeepEqual(_deckViewer.env.defaultRgb, [255, 255, 0]);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_colour_map_of_a_switch_given_up_colours_nothing():
    _run(_page_module(), _GIVEN_UP_COLOUR_MAP)


_REDRAW_DURING_THE_WAIT = r"""
datasets('A', 'B');
serve('A');
await openPage();
const b = slow('B');
choose('B');
await settle();
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
assert.ok(vectorLayer().props.data.startsWith('/tiles2d/A/vectors/'));
assert.deepEqual(await tileRequests(), ['/tiles2d/A/raster/0/0/0.png', '/tiles2d/A/vectors/0/0/0.pbf']);

b.serve();
await settle();
assert.deepEqual(ids(), ['raster-B', 'vector-B']);
assert.ok(vectorLayer().props.data.startsWith('/tiles2d/B/vectors/'));
assert.deepEqual(await tileRequests(), ['/tiles2d/B/raster/0/0/0.png', '/tiles2d/B/vectors/0/0/0.pbf']);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_a_redraw_during_the_wait_draws_the_previous_dataset():
    _run(_page_module(), _REDRAW_DURING_THE_WAIT)


_ABANDONED_SWITCH = r"""
datasets('A', 'B', 'C', 'D', 'E', 'F');
serve('A');
await openPage();

// A -> B (slow) -> C (slow); C answers first, B after it: C is drawn, the selector says C.
const b = slow('B'), c = slow('C');
choose('B');
choose('C');
await settle();
c.serve();
await settle();
b.serve();
await settle();
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-C', 'vector-C']);
assert.deepEqual(await tileRequests(), ['/tiles2d/C/raster/0/0/0.png', '/tiles2d/C/vectors/0/0/0.pbf']);
assert.equal(select().value, 'C');
assert.equal(_deckViewer.metadata.name, 'Dataset C');

// C -> D (slow) -> E (slow); D answers while E still loads: C stays drawn, under its own ids.
const d = slow('D'), e = slow('E');
choose('D');
choose('E');
await settle();
d.serve();
await settle();
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-C', 'vector-C']);
assert.deepEqual(await tileRequests(), ['/tiles2d/C/raster/0/0/0.png', '/tiles2d/C/vectors/0/0/0.pbf']);
assert.equal(_deckViewer.metadata.name, 'Dataset C');
e.serve();
await settle();
assert.deepEqual(ids(), ['raster-E', 'vector-E']);
assert.equal(select().value, 'E');

// E -> F (slow) -> A; F fails after A is drawn: that switch was given up, so it says and changes nothing.
const f = slow('F');
choose('F');
choose('A');
await settle();
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
f.fail('the server did not answer');
await settle();
assert.deepEqual(rejections, []);
assert.deepEqual(notes(), []);
assert.ok(!warnings.some((w) => w.includes('cannot be loaded')), warnings.join('\n'));
assert.equal(select().value, 'A');
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
console.log('ok');
"""


def test_a_late_descriptor_of_an_abandoned_switch_changes_nothing():
    _run(_page_module(), _ABANDONED_SWITCH)


# Sequence (d): a switch fails while an earlier one still loads; the earlier one's answer then comes late.
_FAILED_WHILE_ANOTHER_LOADS = r"""
datasets('A', 'B', 'C', 'D');
serve('A');
await openPage();

// A drawn, B asked (slow), C asked and failing: A is the dataset again, under every guard.
let b = slow('B');
fail('C', 'the server did not answer');
choose('B');
choose('C');
await settle();
const note = 'Dataset C cannot be loaded: the server did not answer';
assert.deepEqual(notes(), [note]);
assert.equal(select().value, 'A');

// B's answer comes late: it is dropped, and A stays as it was.
b.serve();
await settle();
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
assert.deepEqual(await tileRequests(), ['/tiles2d/A/raster/0/0/0.png', '/tiles2d/A/vectors/0/0/0.pbf']);
assert.equal(select().value, 'A');
assert.equal(_deckViewer.metadata.name, 'Dataset A');
assert.equal(byId('properties-panel').hidden, false);
assert.match(byId('properties-content').textContent, /tissue of A/);
assert.deepEqual(notes(), [note]);
assert.deepEqual(requests.filter((u) => u.includes('/B/')), ['/tiles2d/B/tilejson.json', '/tiles2d/B/metadata.json']);
assert.deepEqual(rejections, []);

// Again, with a switch to D made after C's failure while B is still out: D's load has a number of its own,
// so B's late answer is not taken for D's.
b = slow('B');
choose('B');
choose('C');
await settle();
const d = slow('D');
choose('D');
await settle();
b.serve();
await settle();
toggleCells();
await settle();
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
assert.equal(_deckViewer.metadata.name, 'Dataset A');
d.serve();
await settle();
assert.deepEqual(ids(), ['raster-D', 'vector-D']);
assert.equal(select().value, 'D');
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_a_failed_switch_while_an_earlier_one_loads_goes_back_to_the_shown_dataset():
    _run(_page_module(), _FAILED_WHILE_ANOTHER_LOADS)


# A dataset with its image as tiles and as an OME-Zarr store: after a failed switch, its Pixels switch works.
_PIXELS_AFTER_A_FAILURE = r"""
const twoCarriers = (id) => Object.assign(descriptor(id), {
  raster_carriers: ['tiles', 'store'],
  store_rasters: [{ href: 'image.ome.zarr', channel_index: 0, name: 'Nuclei', image_size_px: [1024, 768],
                    max_zoom: 2, tile_size: 256, is_default: true }],
});
const group = {
  zarr_format: 3, node_type: 'group',
  attributes: { ome: {
    version: '0.5',
    multiscales: [{
      axes: [{ name: 'c', type: 'channel' }, { name: 'y', type: 'space' }, { name: 'x', type: 'space' }],
      datasets: [{ path: '0', coordinateTransformations: [{ type: 'scale', scale: [1, 1, 1] }] }],
    }],
    omero: { channels: [{ label: 'Nuclei', color: 'FFFFFF', window: { start: 0, end: 255, min: 0, max: 255 } }] },
  } },
};
const level = {
  zarr_format: 3, node_type: 'array', shape: [1, 768, 1024], data_type: 'uint8',
  chunk_grid: { name: 'regular', configuration: { chunk_shape: [1, 256, 256] } },
  chunk_key_encoding: { name: 'default', configuration: { separator: '/' } },
  codecs: [{ name: 'bytes', configuration: { endian: 'little' } }], fill_value: 0,
};
datasets('A', 'B');
answers.set('/tiles2d/A/metadata.json', async () => found(twoCarriers('A')));
answers.set('/tiles2d/A/image.ome.zarr/zarr.json', async () => found(group));
answers.set('/tiles2d/A/image.ome.zarr/0/zarr.json', async () => found(level));
fail('B', 'the server did not answer');
await openPage();
const pixels = (kind) => byId('layer-toggles').querySelectorAll('.raster-carrier button')
  .find((button) => button.dataset.carrier === kind);
assert.deepEqual(ids(), ['raster-A', 'vector-A']);
assert.equal(pixels('tiles').getAttribute('aria-pressed'), 'true');

choose('B');
await settle();
assert.equal(select().value, 'A');
assert.deepEqual(notes(), ['Dataset B cannot be loaded: the server did not answer']);

// `stored values`: A's raster is built again from its store.
pixels('store').fire('click');
await settle();
assert.deepEqual(ids(), ['backdrop-A', 'ch-A-store-0-z000', 'vector-A']);
assert.equal(pixels('store').getAttribute('aria-pressed'), 'true');
assert.equal(pixels('tiles').getAttribute('aria-pressed'), 'false');
const asked = await tileRequests();
assert.ok(asked.some((u) => u.startsWith('/tiles2d/A/image.ome.zarr/0/')), asked.join());
assert.ok(asked.every((u) => u.startsWith('/tiles2d/A/')), asked.join());
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_pixels_switch_works_after_a_failed_switch():
    _run(_page_module(), _PIXELS_AFTER_A_FAILURE)


_INFO_DECK = r"""
datasets('A', 'B');
serve('A');
await openPage();
const b = slow('B');
vectorLayer().props.onClick(feature(7));
assert.match(info(), /cell_id: 7/);
assert.match(info(), /Click to unpin/);
choose('B');                                  // before the wait for B's descriptor: the pin is let go
assert.equal(info(), 'Hover over a feature');
await settle();
// A is drawn while B loads: a feature of A pinned now is let go once B is drawn.
vectorLayer().props.onClick(feature(8));
assert.match(info(), /cell_id: 8/);
b.serve();
await settle();
assert.equal(info(), 'Hover over a feature');
vectorLayer().props.onHover(feature(9));
assert.match(info(), /cell_id: 9/);
assert.doesNotMatch(info(), /Click to unpin/);
console.log('ok');
"""

_INFO_LEAFLET = r"""
const loadDataset = new Function('return ' + script)();
const { PropertiesPanel } = await import(new URL('PropertiesPanel.js', jsUrl));
Object.assign(globalThis, {
  BASE_URL: '', currentDatasetId: 'one', datasetLoad: 1, InfoPanel, PropertiesPanel,
  _resetLoading() {},
  loadDescriptor: () => new Promise(() => {}),   // never answers: what runs is the part before the wait
});
InfoPanel.pin({ cell_id: 7 }, { name: 'Cells' });
assert.match(info(), /cell_id: 7/);
loadDataset('two');
assert.equal(info(), 'Hover over a feature');
InfoPanel.show({ cell_id: 9 }, { name: 'Cells' });
assert.match(info(), /cell_id: 9/);
assert.doesNotMatch(info(), /Click to unpin/);
console.log('ok');
"""


@pytest.mark.parametrize("page", ["index.html", "leaflet.html"])
def test_a_switch_releases_the_info_panel_on_both_pages(page):
    script = _text(DECK / "main.js" if page == "index.html" else JS / "main.js")
    body = _load_dataset(script)
    guard = body.index("if (datasetId === currentDatasetId) return;")
    unpin = body.index("InfoPanel.unpin();")
    clear = body.index("PropertiesPanel.clear();")
    assert guard < unpin < _first_await(body)
    # beside the Properties panel's clear: on the line after it
    assert body.count("\n", clear, unpin) == 1
    # Again once the descriptor is in and the previous dataset's layers go, before the wait for the colour map: the
    # previous dataset's layers stay clickable while the descriptor loads, and a pin made then must not stay.
    descriptor_in = body.index("if (load !== datasetLoad) return;")
    colour_map = body.index("await fetch(`${BASE_URL}/tiles2d/${datasetId}/gene_colormap.json`)")
    again = body.index("InfoPanel.unpin();", unpin + 1)
    assert descriptor_in < again < colour_map
    assert "_dropStack();" in body[descriptor_in:colour_map]
    if page == "index.html":
        _run(_page_module(), _INFO_DECK)
    else:
        _run(_load_dataset(script), _INFO_LEAFLET, page)


_READOUT = r"""
datasets('A', 'B');
serve('A');
await openPage();
const b = slow('B');
const readout = () => byId('coord-readout').textContent;
const map = byId('map');
assert.equal(readout(), '—');
map.fire('pointermove', { clientX: 40, clientY: 80 });
assert.equal(readout(), '40, 80 px · 0.02, 0.04 mm');
choose('B');                                  // before the wait for B's descriptor
assert.equal(readout(), '—');
await settle();
map.fire('pointermove', { clientX: 40, clientY: 80 });   // A is drawn while B loads
assert.equal(readout(), '40, 80 px · 0.02, 0.04 mm');
b.serve();
await settle();
assert.equal(readout(), '—');                // once B is drawn, nothing of A
console.log('ok');
"""


def test_a_switch_resets_the_cursor_readout():
    body = _load_dataset(_text(DECK / "main.js"))
    guard = body.index("if (datasetId === currentDatasetId) return;")
    assert guard < body.index("_readoutEl.textContent = '—';") < _first_await(body)
    _run(_page_module(), _READOUT)


_ZOOM_PREAMBLE = r"""
// A deep pyramid, so that the view has whole zoom levels on both sides of the first view.
datasets('A');
answers.set('/tiles2d/A/metadata.json', async () => {
  const d = descriptor('A');
  d.raster = { image_size_px: [16384, 12288], max_zoom: 6, tile_size: 256 };
  d.vectors.layers[0].max_zoom = 6;
  return found(d);
});
await openPage();
const lim = { min: _deckViewer.view.minZoom, max: _deckViewer.view.maxZoom };
assert.ok(lim.min < 2.4 && lim.max >= 5, JSON.stringify(lim));
"""

_ZOOM_BUTTONS_AFTER_DECK = (
    _ZOOM_PREAMBLE
    + r"""
fromDeck(2.4);
click('zoom-in');
assert.equal(drawnZoom(), 3);
fromDeck(3);                                  // deck reports the state it was given
click('zoom-in');
assert.equal(drawnZoom(), 4);
fromDeck(4);
click('zoom-out');
assert.equal(drawnZoom(), 3);
console.log('ok');
"""
)

_ZOOM_BUTTON_STATE = (
    _ZOOM_PREAMBLE
    + r"""
fromDeck(2.4);
click('zoom-in');
const s = handed();
assert.equal(s.zoom, 3);
assert.equal(s.zoomX, 3);
assert.equal(s.zoomY, 3);
assert.equal(s.transitionDuration, 200);
assert.deepEqual(s.transitionInterpolator.keys, ['zoomX', 'zoomY']);
console.log('ok');
"""
)

_ZOOM_BUTTON_LIMITS = (
    _ZOOM_PREAMBLE
    + r"""
fromDeck(2.2);
for (let i = 0; i < 8; i++) { click('zoom-in'); assert.ok(drawnZoom() <= lim.max, drawnZoom()); fromDeck(drawnZoom()); }
assert.equal(drawnZoom(), lim.max);
for (let i = 0; i < 9; i++) { click('zoom-out'); assert.ok(drawnZoom() >= lim.min, drawnZoom()); fromDeck(drawnZoom()); }
assert.equal(drawnZoom(), lim.min);
console.log('ok');
"""
)

_ZOOM_SET_VIEW = (
    _ZOOM_PREAMBLE
    + r"""
fromDeck(2.4);
_deckViewer.setView({ zoom: 3.5 });
assert.equal(drawnZoom(), 3.5);
assert.equal(handed().zoom, 3.5);
console.log('ok');
"""
)

_ZOOM_TARGET = (
    _ZOOM_PREAMBLE
    + r"""
const [x, y] = _deckViewer.view.target;       // inside the pan limit
fromDeck(2.4, [x, y]);
assert.equal(handed().target.length, 2);
assert.deepEqual(handed().target, [x, y]);
fromDeck(2.4, [x, y, 0]);
assert.equal(handed().target.length, 3);
assert.deepEqual(handed().target, [x, y, 0]);
console.log('ok');
"""
)

_ZOOM_CLAMP = (
    _ZOOM_PREAMBLE
    + r"""
for (const z of [lim.max + 3, lim.min - 3]) {
  fromDeck(z);
  const want = z > lim.max ? lim.max : lim.min;
  assert.deepEqual([handed().zoom, handed().zoomX, handed().zoomY], [want, want, want]);
}
console.log('ok');
"""
)


_ZOOM_STEP_KEEPS_TARGET = (
    _ZOOM_PREAMBLE
    + r"""
// Far outside the pan limit.
fromDeck(3, [1e6, -1e6], { inTransition: true });
assert.deepEqual(handed().target, [1e6, -1e6]);
console.log('ok');
"""
)

_ZOOM_DRAG_STEP_LIMITED = (
    _ZOOM_PREAMBLE
    + r"""
for (const state of [{}, { isDragging: true }, { isZooming: true }]) {
  fromDeck(3, [1e6, -1e6], state);
  assert.equal(handed().target.length, 2);
  assert.ok(handed().target[0] < 1e5 && handed().target[1] > -1e5, JSON.stringify(handed().target));
}
console.log('ok');
"""
)

_ZOOM_DECK_TRANSITION_START = (
    _ZOOM_PREAMBLE
    + r"""
for (const state of [{ isZooming: true }, { inTransition: true }]) {
  const own = new deck.LinearInterpolator(['target', 'zoom']);
  fromDeck(lim.max + 3, [1e6, -1e6], state, {
    transitionDuration: 300, transitionInterpolator: own, transitionEasing: () => 0.5,
  });
  const s = handed();
  assert.equal(s.target.length, 2);
  assert.ok(s.target[0] < 1e5 && s.target[1] > -1e5, JSON.stringify(s.target));
  assert.deepEqual([s.zoom, s.zoomX, s.zoomY], [lim.max, lim.max, lim.max]);
  assert.equal(s.transitionDuration, 300);
  assert.equal(typeof s.transitionEasing, 'function');
  assert.notEqual(s.transitionInterpolator, own);
  assert.deepEqual(s.transitionInterpolator.keys, ['target', 'zoomX', 'zoomY']);
}
console.log('ok');
"""
)

_ZOOM_FIRST_VIEW_TARGET = r"""
const stack = (id) => ({
  name: 'Dataset ' + id, um_per_px: 0.5, depth: { slice_count: 5 },
  rasters: [
    { id: '405', name: 'Nuclei', path: 'raster/405/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768], max_zoom: 2,
      tile_size: 256, is_default: true },
    { id: '488', name: 'Membrane', path: 'raster/488/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768], max_zoom: 2,
      tile_size: 256 },
  ],
  vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: [{ id: 'cells', name: 'Cells', type: 'polygon', min_zoom: 0, max_zoom: 2 }] },
});
datasets('A', 'S');
serve('A');
answers.set('/tiles2d/S/metadata.json', async () => found(stack('S')));
await openPage();
assert.equal(_deckViewer.view.target.length, 2);
assert.equal(handed().target.length, 2);
choose('S');
await settle();
assert.equal(_deckViewer.metadata.name, 'Dataset S');
assert.equal(_deckViewer.view.target.length, 2);
assert.equal(handed().target.length, 2);
console.log('ok');
"""


@pytest.mark.parametrize(
    "scenario",
    [
        _ZOOM_STEP_KEEPS_TARGET,
        _ZOOM_DRAG_STEP_LIMITED,
        _ZOOM_DECK_TRANSITION_START,
        _ZOOM_FIRST_VIEW_TARGET,
    ],
    ids=["step-keeps-target", "drag-step-limited", "deck-transition-start", "first-view-target"],
)
def test_the_pan_limit_leaves_a_running_transition_alone(scenario):
    _run(_page_module(), scenario)


@pytest.mark.parametrize(
    "scenario",
    [
        _ZOOM_BUTTONS_AFTER_DECK,
        _ZOOM_BUTTON_STATE,
        _ZOOM_BUTTON_LIMITS,
        _ZOOM_SET_VIEW,
        _ZOOM_TARGET,
        _ZOOM_CLAMP,
    ],
    ids=[
        "buttons-after-deck",
        "button-state",
        "button-limits",
        "set-view",
        "target-length",
        "clamp",
    ],
)
def test_the_zoom_controls_follow_what_deck_reads(scenario):
    _run(_page_module(), scenario)


# ---------------------------------------------------------------------------------------------------------
# A z-stack with a per-plane vector source (`vectors_planes`) beside its plain one. The rules themselves are in
# deck/planes.mjs (planes.test.mjs); here, the page's wiring of them.

_PLANES_PREAMBLE = r"""
const planesStack = (id, change = (d) => d) => change({
  name: 'Dataset ' + id, um_per_px: 0.5, depth: { slice_count: 5, z_origin_um: 12.5 },
  rasters: [{ id: '405', name: 'Nuclei', path: 'raster/405/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768], max_zoom: 2,
              tile_size: 256, is_default: true }],
  vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: [
    { id: 'cells', name: 'Cells', type: 'polygon', min_zoom: 0, max_zoom: 3, color: '#ff8800' },
    { id: 'points', name: 'points', type: 'point', min_zoom: 3, max_zoom: 3, color: '#ff4444' },
  ] },
  vectors_planes: { path: 'vectors_planes/{d}/{z}/{x}/{y}.pbf', per_plane_of: 'vectors',
    layers: [{ id: 'points', name: 'points', type: 'point', color: '#ff4444', min_zoom: 2, max_zoom: 4, feature_count: 1200,
               tag_scales: { z: 0.1, qv: 0.1 } }] },
});
const serveAs = (id, body) => answers.set(`/tiles2d/${id}/metadata.json`, async () => found(body));
const switches = () => byId('layer-toggles').querySelectorAll('.plane-switch');
const pressed = (box) => box.querySelectorAll('button').map((b) => [b.textContent, b.getAttribute('aria-pressed')]);
const choosePlanes = (mode) => switches()[0].querySelectorAll('button').find((b) => b.dataset.mode === mode).fire('click');
const planesLayer = () => layers().find((l) => l.props.id.startsWith('planes-'));
const rowOf = (id) => byId('layer-toggles').childNodes.find((r) => r.dataset && r.dataset.layer === id);
const MiB = 1024 * 1024;
// The layer a source's layer draws one tile of zoom z with, and a feature's filter value in it (1 drawn, 0 not).
const tileOf = (layer, z) => layer.props.renderSubLayers({
  data: {}, tile: { index: { x: 0, y: 0, z }, bbox: { left: 0, top: 0, right: 32, bottom: 32 } },
});
const drawn = (layer, z, properties) => tileOf(layer, z).props.getFilterValue({ properties });
const pt = (gene, more = {}) => ({ layerName: 'points', layer_type: 'points', gene_name: gene, ...more });
const cell = { layerName: 'cells', layer_type: 'cells', cell_id: 3 };
// The zooms of the tiles a source's layer asks for at a view zoom.
const tileZooms = (layer, zoom) => [...new Set(new layer.props.TilesetClass()
  .getTileIndices({ viewport: { zoom, getBounds: () => [0, 0, 256, 192] } }).map((t) => t.z))];
"""

_PLANES = (
    _PLANES_PREAMBLE
    + r"""
datasets('S', 'T');
serveAs('S', planesStack('S'));
serveAs('T', planesStack('T'));
await openPage();
assert.deepEqual(warnings, []);

// The switch: under the points row, and only there; All planes is on.
assert.equal(switches().length, 1);
const rows = byId('layer-toggles').childNodes;
assert.equal(rows.indexOf(switches()[0]), rows.indexOf(rowOf('points')) + 1);
assert.deepEqual(pressed(switches()[0]), [['All planes', 'true'], ['This plane', 'false']]);

// All planes: no layer and no request for the per-plane source.
assert.equal(planesLayer(), undefined);
assert.ok(ids().includes('vector-S'), ids().join());
let asked = await tileRequests();
assert.ok(!asked.some((u) => u.includes('vectors_planes')), asked.join());
assert.equal(vectorLayer().props.maxCacheByteSize, 128 * MiB);
assert.equal(drawn(vectorLayer(), 3, pt('A')), 1);
// One definition per layer id: the merged points show their scaled tags too.
vectorLayer().props.onHover({ object: { properties: pt('A', { z: 123 }) }, index: -1 });
assert.match(info(), /z: 12\.3/);
// The zoom limits count the per-plane source: its layers reach zoom 4, the plain ones 3, the image 2.
assert.equal(_deckViewer.view.maxZoom, 4);
assert.match(byId('zoom-readout').textContent, / \/ 4$/);
assert.deepEqual(tileZooms(vectorLayer(), 7), [3]);

// This plane: the points come from the per-plane source at the slider's plane (the middle one, z002).
choosePlanes('plane');
await settle();
assert.deepEqual(pressed(switches()[0]), [['All planes', 'false'], ['This plane', 'true']]);
assert.equal(planesLayer().props.id, 'planes-S-z002');
assert.ok(planesLayer().props.data.startsWith('/tiles2d/S/vectors_planes/z002/'), planesLayer().props.data);
asked = await tileRequests();
assert.ok(asked.includes('/tiles2d/S/vectors_planes/z002/0/0/0.pbf'), asked.join());
assert.ok(asked.includes('/tiles2d/S/vectors/0/0/0.pbf'), asked.join());
// Each source asks for tiles of its own zoom range only.
assert.deepEqual(tileZooms(planesLayer(), 1.4), []);
assert.deepEqual(tileZooms(planesLayer(), 2), [2]);
assert.deepEqual(tileZooms(planesLayer(), 7), [4]);
assert.deepEqual(tileZooms(vectorLayer(), 7), [3]);
// The plain source's points are not drawn, so not picked; its cells are. The per-plane source draws the points
// only, from its own first zoom (2, where the plain points start at 3).
assert.equal(drawn(vectorLayer(), 3, pt('A')), 0);
assert.equal(drawn(vectorLayer(), 3, cell), 1);
assert.equal(drawn(planesLayer(), 2, pt('A')), 1);
assert.equal(drawn(planesLayer(), 1, pt('A')), 0);
assert.equal(drawn(planesLayer(), 3, cell), 0);
assert.deepEqual(tileOf(planesLayer(), 3).props.getFillColor({ properties: pt('A') }),
                 tileOf(vectorLayer(), 3).props.getFillColor({ properties: pt('A') }));
// Two sources drawn: each keeps half of the vector tile memory.
assert.equal(vectorLayer().props.maxCacheByteSize, 64 * MiB);
assert.equal(planesLayer().props.maxCacheByteSize, 64 * MiB);

// The gene filter and the layer's tick box act on the per-plane points.
const filter = byId('gene-filter');
filter.value = 'B'; filter.fire('change');
await settle();
assert.equal(drawn(planesLayer(), 3, pt('A')), 0);
assert.equal(drawn(planesLayer(), 3, pt('B')), 1);
filter.value = ''; filter.fire('change');
const tick = rowOf('points').querySelector('input');
// An unticked layer reads no per-plane tile, in any order of actions, and ticked again it reads the plane on the slider.
tick.checked = false; tick.fire('change');
await settle();
assert.equal(planesLayer(), undefined);
byId('z-sl').value = '1'; byId('z-sl').fire('input');
await settle();
assert.equal(planesLayer(), undefined);
choosePlanes('all'); choosePlanes('plane');   // a switch of mode while unticked
await settle();
assert.equal(planesLayer(), undefined);
asked = await tileRequests();
assert.ok(!asked.some((u) => u.includes('vectors_planes')), asked.join());
tick.checked = true; tick.fire('change');
await settle();
assert.equal(planesLayer().props.id, 'planes-S-z001');
assert.equal(drawn(planesLayer(), 3, pt('B')), 1);
byId('z-sl').value = '2'; byId('z-sl').fire('input');
await settle();
// A card of a feature of a layer on This plane goes with a change of plane; a cell's card stays.
planesLayer().props.onClick({ object: { properties: pt('A', { z: 5 }) }, index: -1 });
assert.match(info(), /z: 0\.5/);
byId('z-sl').value = '3'; byId('z-sl').fire('input');
await settle();
assert.doesNotMatch(info(), /GENE|z: 0\.5/);
vectorLayer().props.onClick({ object: { properties: cell }, index: -1 });
byId('z-sl').value = '2'; byId('z-sl').fire('input');
await settle();
assert.match(info(), /Click to unpin/);
InfoPanel.unpin();
// A hover card of a This plane point goes too, and a switch of mode removes the card of the layer's plain point.
planesLayer().props.onHover({ object: { properties: pt('A', { z: 5 }) }, index: -1 });
assert.match(info(), /z: 0\.5/);
byId('z-sl').value = '3'; byId('z-sl').fire('input');
await settle();
assert.doesNotMatch(info(), /z: 0\.5/);
choosePlanes('all');
vectorLayer().props.onClick({ object: { properties: pt('A') }, index: -1 });
assert.match(info(), /Click to unpin/);
choosePlanes('plane');
await settle();
assert.doesNotMatch(info(), /Click to unpin/);

// Hover and pin: the tags in tag_scales as value x scale, under their own names; the others as they are.
planesLayer().props.onHover({ object: { properties: pt('A', { z: 123, qv: -4, n: 7 }) }, index: -1 });
assert.match(info(), /Layer: points/);
assert.match(info(), /z: 12\.3/);
assert.match(info(), /qv: -0\.4/);
assert.match(info(), /n: 7/);
planesLayer().props.onClick({ object: { properties: pt('A', { z: 5 }) }, index: -1 });
assert.match(info(), /z: 0\.5/);
assert.match(info(), /Click to unpin/);
InfoPanel.unpin();

// A per-plane tile counts in the loading indicator; a plane without it (404) settles it as an empty tile.
const slowTile = pending('/tiles2d/S/vectors_planes/z002/2/0/0.pbf');
const fetching = planesLayer().props.fetch('x', { loadOptions: { mvt: { tileIndex: { x: 0, y: 0, z: 2 } } },
                                                   signal: new AbortController().signal });
assert.equal(_tileLoadCounter.state.active, true);
slowTile.missing();
assert.equal(await fetching, null);
await settle();
assert.equal(_tileLoadCounter.state.active, false);

// The slider: the next plane's tiles, and no more of the plane left.
const slider = byId('z-sl');
slider.value = '3'; slider.fire('input');
await settle();
assert.deepEqual(layers().filter((l) => l.props.id.startsWith('planes-')).map((l) => l.props.id), ['planes-S-z003']);
asked = await tileRequests();
assert.ok(asked.includes('/tiles2d/S/vectors_planes/z003/0/0/0.pbf'), asked.join());
assert.ok(!asked.some((u) => u.includes('vectors_planes/z002')), asked.join());

// After the switch, the zoom buttons step from where deck.gl reports the view, again and again.
fromDeck(2.4);
click('zoom-in');
assert.equal(drawnZoom(), 3);
fromDeck(3);
click('zoom-in');
assert.equal(drawnZoom(), 4);
fromDeck(4);
click('zoom-out');
assert.equal(drawnZoom(), 3);

// Back to All planes: the plain layer alone, with its whole cache.
choosePlanes('all');
await settle();
assert.deepEqual(pressed(switches()[0]), [['All planes', 'true'], ['This plane', 'false']]);
assert.equal(planesLayer(), undefined);
assert.equal(drawn(vectorLayer(), 3, pt('A')), 1);
assert.equal(vectorLayer().props.maxCacheByteSize, 128 * MiB);
asked = await tileRequests();
assert.ok(!asked.some((u) => u.includes('vectors_planes')), asked.join());

// Every dataset load starts on All planes.
choosePlanes('plane');
await settle();
choose('T');
await settle();
assert.equal(switches().length, 1);
assert.deepEqual(pressed(switches()[0]), [['All planes', 'true'], ['This plane', 'false']]);
assert.equal(planesLayer(), undefined);
choose('S');
await settle();
assert.deepEqual(pressed(switches()[0]), [['All planes', 'true'], ['This plane', 'false']]);
assert.equal(planesLayer(), undefined);
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""
)

_PLANES_IGNORED = (
    _PLANES_PREAMBLE
    + r"""
datasets('A', 'B', 'C', 'D', 'E');
serveAs('A', planesStack('A', (d) => { d.vectors_planes.path = 'vectors_planes/{z}/{x}/{y}.pbf'; return d; }));
serveAs('B', planesStack('B', (d) => { delete d.depth; return d; }));
serveAs('C', planesStack('C', (d) => {
  d.vectors_planes.layers.unshift({ id: 'nuclei', type: 'polygon', min_zoom: 2, max_zoom: 4 }); return d; }));
serveAs('D', planesStack('D', (d) => { d.vectors_planes.layers[0].tag_scales.qv = -1; return d; }));
serveAs('E', planesStack('E', (d) => { delete d.vectors_planes; return d; }));
await openPage();
// Ignored as a whole: one line that says why, and the dataset as without it.
assert.deepEqual(warnings, ['Dataset A: vectors_planes is ignored: its path has no {d}']);
assert.equal(switches().length, 0);
assert.equal(_deckViewer.view.maxZoom, 3);
choose('B');
await settle();
assert.deepEqual(warnings.slice(1), ['Dataset B: vectors_planes is ignored: the dataset has no depth']);
assert.equal(switches().length, 0);
// One layer ignored: the others keep their form.
choose('C');
await settle();
assert.deepEqual(warnings.slice(2), ['Dataset C: vectors_planes layer "nuclei" is ignored: vectors has no layer "nuclei"']);
assert.deepEqual(switches().map((s) => s.dataset.layer), ['points']);
assert.equal(_deckViewer.view.maxZoom, 4);
// One tag ignored: shown as it is; the other tag scaled.
choose('D');
await settle();
assert.deepEqual(warnings.slice(3), ['Dataset D: tag_scales "qv" of layer "points" is ignored: -1 is not a finite number above 0']);
choosePlanes('plane');
await settle();
planesLayer().props.onHover({ object: { properties: pt('A', { z: 123, qv: -4 }) }, index: -1 });
assert.match(info(), /z: 12\.3/);
assert.match(info(), /qv: -4/);
// Without vectors_planes: no switch, no per-plane layer, nothing said.
choose('E');
await settle();
assert.equal(warnings.length, 4);
assert.equal(switches().length, 0);
assert.equal(planesLayer(), undefined);
assert.equal(_deckViewer.view.maxZoom, 3);
assert.ok(!(await tileRequests()).some((u) => u.includes('vectors_planes')));
assert.deepEqual(rejections, []);
console.log('ok');
"""
)


def test_a_layer_switches_between_all_planes_and_this_plane():
    _run(_page_module(), _PLANES)


def test_a_per_plane_source_the_page_cannot_use_is_ignored_and_said_once():
    _run(_page_module(), _PLANES_IGNORED)


def test_the_plane_switch_is_made_with_the_layer_panel():
    body = _load_dataset(_text(DECK / "main.js"))
    panel = body.index("LayerPanel.init(metadata,")
    switch = body.index("_planeSwitches(")
    assert panel < switch < body.index("_initStackView(metadata);")
    # one definition per layer id: the per-plane source's definitions are made from the plain ones
    assert "readPlanes(metadata," in body
    assert "LayerPanel.js" in _text(DECK / "main.js")


# The Leaflet page keeps drawing the plain source of a dataset with a per-plane source: what it reads from the
# shared loader and its own vector address are those of the same dataset without the block, and it says nothing.
_LEAFLET_PLANES = r"""
const { loadDescriptor } = await import(new URL('descriptor.js', jsUrl));
const { LayerPanel } = await import(new URL('LayerPanel.js', jsUrl));
const page = new Function('BASE_URL', 'window', script + '\nreturn { _vectorUrl, _realLayers };')('', { __curZ: 2 });
const layersOf = () => [
  { id: 'cells', name: 'Cells', type: 'polygon', min_zoom: 0, max_zoom: 3, color: '#ff8800' },
  { id: 'points', name: 'points', type: 'point', min_zoom: 2, max_zoom: 4, color: '#ff4444', feature_count: 1200 },
];
const stack = (planes) => Object.assign({
  name: 'stack', um_per_px: 0.5, depth: { slice_count: 5, z_origin_um: 12.5 },
  rasters: [{ id: '405', name: 'Nuclei', path: 'raster/405/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768], max_zoom: 2,
              tile_size: 256, is_default: true }],
  vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: layersOf() },
}, planes ? { vectors_planes: { path: 'vectors_planes/{d}/{z}/{x}/{y}.pbf', per_plane_of: 'vectors',
  layers: [Object.assign(layersOf()[1], { tag_scales: { z: 0.1, qv: 0.1 } })] } } : {});
const MVT = 'application/vnd.mapbox-vector-tile';
const model = (planes) => ({
  name: 'stack', 'mudm:um_per_px': 0.5,
  multiscale: { axes: [{ name: 'x' }, { name: 'y' }, { name: 'z' }], 'mudm:slice_count': 5, 'mudm:z_index_format': 'z{:03d}' },
  vector_layers: [{ id: 'cells', 'mudm:type': 'polygon', minzoom: 0, maxzoom: 3 },
                  { id: 'points', 'mudm:type': 'point', minzoom: 2, maxzoom: 4, 'mudm:tag_scales': { z: 0.1 } }],
  assets: [
    // the per-plane asset first: the plain source is still the asset without mudm:per_plane_of
    ...(planes ? [{ role: 'vector', href: 'vectors_planes/{d}/{z}/{x}/{y}.pbf', media_type: MVT, 'mudm:layers': ['points'],
                    'mudm:per_plane_of': 'vectors/{z}/{x}/{y}.pbf' }] : []),
    { role: 'raster', href: 'raster/405/{d}/{z}/{x}/{y}.png', media_type: 'image/png', channel: '405', is_default: true,
      image_size_px: [1024, 768], max_zoom: 2, tile_size: 256 },
    { role: 'vector', href: 'vectors/{z}/{x}/{y}.pbf', media_type: MVT },
  ],
});
async function leafletLoad(id, file, body) {
  answers.set(`/tiles2d/${id}/${file}`, async () => found(body));
  const vm = await loadDescriptor('', id);
  LayerPanel.init(vm.meta, { setOpacity() {} }, { restyleAll() {}, on() {} }, new Set(), id, null);
  await settle();
  const panel = byId('layer-toggles');
  return {
    vectorUrl: page._vectorUrl(id, vm.meta).replace(`/${id}/`, '/X/'),
    realLayers: page._realLayers(vm.meta).map((l) => l.id),
    vectors: vm.meta.vectors, depth: vm.meta.depth, rasters: vm.meta.rasters,
    rows: panel.querySelectorAll('.layer-toggle').map((r) => r.textContent),
    switches: panel.querySelectorAll('.plane-switch').length,
  };
}
for (const [file, make] of [['metadata.json', stack], ['tilejson.json', model]]) {
  const without = await leafletLoad('A-' + file, file, make(false));
  const withPlanes = await leafletLoad('B-' + file, file, make(true));
  assert.equal(withPlanes.vectorUrl, '/tiles2d/X/vectors/{z}/{x}/{y}.pbf', file);
  assert.deepEqual(withPlanes, without, file);
  assert.equal(withPlanes.switches, 0);
}
assert.deepEqual(warnings, []);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_leaflet_page_loads_a_dataset_with_a_per_plane_source_as_without_it():
    leaflet = _text(JS / "main.js")

    def whole(name: str) -> str:
        start = leaflet.index(f"function {name}(")
        line = leaflet[start : leaflet.index("\n", start)]
        if line.endswith("}"):  # a function on one line
            return line + "\n"
        return leaflet[start : leaflet.index("\n}\n", start) + 2]

    script = "\n".join(whole(n) for n in ("_sliceTok", "_vectorUrl", "_realLayers"))
    assert "vectors_planes" not in leaflet  # the Leaflet page reads the plain source only
    _run(script, _LEAFLET_PLANES, "leaflet.html")


# ---- The channel rows at the top left have a label.
_CHANNEL_LIST_LABEL = _PLANES_PREAMBLE + r"""
datasets('S', 'M', 'P');
serveAs('S', planesStack('S'));                                   // a stack with one channel
serveAs('M', planesStack('M', (d) => {
  d.rasters.push({ id: '488', name: 'Membrane', path: 'raster/488/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 768],
                   max_zoom: 2, tile_size: 256 });
  return d;
}));
serve('P');                                                        // one plain image: no channel rows
await openPage();

// The channel rows (top left) are labelled as the image's row in the layer panel is.
const slot = byId('channel-control');
const title = () => slot.querySelector('.ch-title');
const imageRow = () => byId('layer-toggles').querySelectorAll('.layer-toggle')[0].textContent;
assert.equal(title().textContent, 'Image');
assert.ok(imageRow().includes('Image'));
// It stands over the rows it names, under the slice slider.
const parts = () => slot.querySelector('.zslice-ctrl').childNodes.filter((n) => n.nodeType === 1);
const at = (found) => parts().indexOf(found);
assert.ok(at(byId('z-sl')) < at(title()) && at(title()) < at(slot.querySelector('.ch-rows')));

choose('M'); await settle();
assert.equal(title().textContent, 'Image channels');
assert.ok(imageRow().includes('Image channels'));
assert.equal(slot.querySelectorAll('.ch-title').length, 1);
assert.equal(slot.querySelectorAll('.ch-row').length, 2);

choose('P'); await settle();
assert.equal(slot.querySelector('.ch-title'), null);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_the_channel_list_has_a_label():
    _run(_page_module(), _CHANNEL_LIST_LABEL)
    assert ".zslice-ctrl .ch-title {" in _text(V2 / "css" / "deck.css")   # it has a style of its own


# ---- A colour picture (a stained section, say) among an image's channels: drawn as stored, not in a channel's colour.
_COLOUR_PICTURE = r"""
const raster = (id, name, more = {}) => Object.assign({
  id, name, path: `raster/${id}/{z}/{x}/{y}.png`, image_size_px: [1024, 768], max_zoom: 2, tile_size: 256 }, more);
datasets('A', 'B');
answers.set('/tiles2d/A/metadata.json', async () => found({
  name: 'Dataset A', um_per_px: 0.5,
  rasters: [
    raster('dapi', 'Nuclei', { is_default: true }),
    raster('stain', 'Stain', { color_model: 'rgb', color: 'ff00ff' }),   // its colour does not count
    raster('mem', 'Membrane'),
  ],
  vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: [] },
}));
// B: the same three channels, none of them a colour picture.
answers.set('/tiles2d/B/metadata.json', async () => found({
  name: 'Dataset B', um_per_px: 0.5,
  rasters: [raster('dapi', 'Nuclei', { is_default: true }), raster('stain', 'Stain'), raster('mem', 'Membrane')],
  vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: [] },
}));
await openPage();

const rows = () => byId('channel-control').querySelectorAll('.ch-row');
const row = (i) => rows().find((r) => r.dataset.ch === String(i));
const swatch = (i) => row(i).querySelector('.ch-swatch');
const turnOn = async (i) => { row(i).querySelector('.ch-on').checked = true; row(i).querySelector('.ch-on').fire('change'); await settle(); };
const tint = (i) => {
  const layer = layers().find((l) => l.props.id.startsWith(`ch-${select().value}-tiles-${i}-`));
  assert.ok(layer, ids().join());
  return layer.props.renderSubLayers({ id: 'tile', data: {}, tile: { bbox: { left: 0, top: 0, right: 256, bottom: 256 } } }).props.tintColor;
};
const pickerOpen = () => document.body.querySelectorAll('.color-pop').length > 0;

assert.deepEqual(rows().map((r) => r.querySelector('.ch-name').textContent), ['Nuclei', 'Stain', 'Membrane']);
// The colour picture has a mark where the colour swatch is, with no colour to choose.
assert.ok(swatch(1).classList.contains('ch-colour-picture'));
assert.equal(swatch(1).title, 'A colour picture: drawn as stored');
assert.equal(swatch(1).style.background || '', '');
assert.ok(!swatch(0).classList.contains('ch-colour-picture'));
swatch(1).fire('click');                     // nothing opens (the picker would throw in this DOM)
assert.equal(pickerOpen(), false);
// It takes no colour of the palette: the other channels have the colours they would have without it.
assert.equal(swatch(0).style.background, '#ffffff');
assert.equal(swatch(2).style.background, '#00ffff');
// Drawn as stored: white, whatever colour its entry names, and its opacity dims it as it dims any channel.
await turnOn(1); await turnOn(2);
assert.deepEqual(tint(1), [255, 255, 255]);
assert.deepEqual(tint(2), [0, 255, 255]);
const slider = row(1).querySelector('.ch-op');
slider.value = '50'; slider.fire('input'); await settle();
assert.deepEqual(tint(1), [128, 128, 128]);
// An ordinary channel still has its colours to choose from (this DOM cannot open the picker itself).
assert.equal(swatch(2).title, 'Click to choose the colour');

// Without the marker the same channel is one of intensities: a palette colour, and a swatch to change it.
choose('B'); await settle();
assert.ok(!swatch(1).classList.contains('ch-colour-picture'));
assert.equal(swatch(1).style.background, '#00ffff');
assert.equal(swatch(2).style.background, '#ff00ff');
await turnOn(1);
assert.deepEqual(tint(1), [0, 255, 255]);
assert.deepEqual(rejections, []);
console.log('ok');
"""


def test_a_colour_picture_among_the_channels_is_drawn_as_stored():
    _run(_page_module(), _COLOUR_PICTURE)
    css = _text(V2 / "css" / "deck.css")
    assert ".zslice-ctrl .ch-swatch.ch-colour-picture {" in css
