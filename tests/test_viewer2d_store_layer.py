"""2D viewer: an OME-Zarr store drawn as channel layers, the carrier on show, and the channel rows.

Static checks on the page's script and stylesheet, and the store layer driven in node with stand-ins for
Leaflet and for the store. How it all looks is checked in a browser.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d"
JS = VIEWER / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _function(source: str, name: str) -> str:
    """The source of one top-level function."""
    start = source.index(f"function {name}(")
    following = re.search(r"\n(?:async )?function |\n// ---", source[start + 1 :])
    return source[start : start + 1 + following.start()] if following else source[start:]


def _statements(body: str) -> str:
    """The code of a function without its comments."""
    return "\n".join(line.split("//")[0] for line in body.splitlines())


def _inside(code: str, guard: str, needle: str) -> bool:
    """Whether ``needle`` sits inside the block that ``guard`` opens (the last such guard before it)."""
    at = code.index(needle)
    start = code.rfind(guard, 0, at)
    if start < 0:
        return False
    between = code[start:at]  # the guard's own brace included
    return between.count("{") - between.count("}") > 0


# --- the store layer ------------------------------------------------------------------------------------


def test_the_store_layer_is_a_grid_layer_of_512_pixel_tiles():
    layer = _text(JS / "ZarrChannelLayer.js")
    assert "L.GridLayer.extend(" in layer
    assert re.search(r"\btileSize: (?:512|TILE)\b", layer)
    if "tileSize: TILE" in layer:
        assert "const TILE = 512;" in layer
    assert "minNativeZoom: table.minZoom" in layer and "maxNativeZoom: table.maxZoom" in layer
    assert (
        "export function createZarrChannelLayer(store, { channel, slice, window, options })"
        in layer
    )


def test_the_store_layer_aborts_a_dropped_tile_and_answers_from_memory():
    layer = _text(JS / "ZarrChannelLayer.js")
    assert "new AbortController()" in layer
    unload = re.search(r"""on\(['"]tileunload['"]""", layer)
    assert unload, "the layer must listen to tileunload"
    assert ".abort()" in layer[unload.start() : unload.start() + 400]
    assert re.search(r"^\s+setWindow\(", layer, re.M)
    assert re.search(r"^\s+valueAt\(", layer, re.M)
    value_at = layer[re.search(r"^\s+valueAt\(", layer, re.M).start() :]
    value_at = value_at[: value_at.index("\n    },")]
    assert ".peek(" in value_at and ".chunk(" not in value_at  # memory only: never a request
    set_window = layer[re.search(r"^\s+setWindow\(", layer, re.M).start() :]
    set_window = set_window[: set_window.index("\n    },")]
    assert ".chunk(" not in set_window


def test_the_store_layer_imports_only_the_image_module():
    layer = _text(JS / "ZarrChannelLayer.js")
    assert re.findall(r"""^import .* from ['"](.+?)['"];""", layer, re.M) == ["./ZarrImage.js"]


_LAYER_HARNESS = r"""
import assert from 'node:assert/strict';

// Stand-ins: the parts of Leaflet the layer uses, a canvas that records what is put on it, and a store
// whose chunks are answered by the test.
class Evented {
  initialize(options) { this.options = Object.assign({}, options); }
  on(type, fn, ctx) { (this._on ??= {})[type] = [...(this._on[type] || []), [fn, ctx]]; return this; }
  fire(type, data) { for (const [fn, ctx] of (this._on?.[type] || [])) fn.call(ctx || this, { type, target: this, ...data }); return this; }
  // Leaflet 1.9's GridLayer hands createTile this as `done` (bound to the coords): an error fires `tileerror`.
  _tileReady(coords, err, tile) { if (err) this.fire('tileerror', { error: err, tile, coords }); }
}
function canvas() {
  const el = { width: 0, height: 0, paints: 0, pixels: null };
  el.getContext = () => ({ putImageData(image) { el.paints++; el.pixels = Uint8ClampedArray.from(image.data); } });
  return el;
}
globalThis.L = {
  GridLayer: {
    prototype: Evented.prototype,
    extend(proto) {
      function Layer(...args) { this._tiles = {}; this.initialize(...args); }
      Layer.prototype = Object.assign(Object.create(Evented.prototype), proto);
      return Layer;
    },
  },
  extend: (target, ...sources) => Object.assign(target, ...sources),
  setOptions(obj, options) { obj.options = Object.assign({}, obj.options, options); return obj.options; },
  DomUtil: { create: (tag) => { assert.equal(tag, 'canvas'); return canvas(); } },
};
globalThis.ImageData = class { constructor(w, h) { this.width = w; this.height = h; this.data = new Uint8ClampedArray(w * h * 4); } };

const { createZarrChannelLayer } = await import(process.argv[1]);

// A 4 x 4 image in 2 x 2 chunks at zoom 1, and a 2 x 2 level of one chunk at zoom 0.
const meta = (w, h) => ({ shape: [h, w], chunk: [2, 2], dtype: 'uint8', fillValue: 9, separator: '/', shard: null, endian: 'little' });
const fine = { zoom: 1, path: '0', width: 4, height: 4, factor: 1, meta: meta(4, 4) };
const coarse = { zoom: 0, path: '1', width: 2, height: 2, factor: 2, meta: meta(2, 2) };
const table = { levels: [coarse, fine], minZoom: 0, maxZoom: 1, channelAxis: 0, sliceAxis: null, channelCount: 3, sliceCount: 1, dtype: 'uint8', notes: [] };
const asked = [];
const held = new Map();
const store = {
  url: 'http://host/data/image.ome.zarr', table, omero: null,
  chunk(level, channel, slice, cy, cx, signal) {
    return new Promise((resolve, reject) => {
      const ask = { level, channel, slice, cy, cx, signal, resolve, reject };
      asked.push(ask);
      signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
    });
  },
  peek(level, channel, slice, cy, cx) { return held.get(`${level.path}|${channel}|${cy}|${cx}`); },
};
const settle = () => new Promise((r) => setTimeout(r, 0));
const at = (el, x, y) => Array.from(el.pixels.slice((y * 512 + x) * 4, (y * 512 + x) * 4 + 4));
const results = {};

const layer = createZarrChannelLayer(store, {
  channel: 2, slice: 0, window: [0, 100],
  options: { pane: 'ch-2', opacity: 0.5, className: 'ch-layer', tileSize: 256, maxNativeZoom: 7, minZoom: 0, maxZoom: 4 },
});
assert.equal(layer._mudmUrl, 'http://host/data/image.ome.zarr#c2z0');
assert.equal(layer.options.tileSize, 512);
assert.equal(layer.options.minNativeZoom, 0);
assert.equal(layer.options.maxNativeZoom, 1);
assert.equal(layer.options.pane, 'ch-2');
assert.equal(layer.options.className, 'ch-layer');
assert.equal(layer.options.maxZoom, 4);
assert.equal(layer.createTile.length, 2);   // Leaflet waits for done() only when createTile takes it

// A tile: its four chunks are asked for with one signal, painted through the window, and done() is called once.
const done = [];
const tile = layer.createTile({ x: 0, y: 0, z: 1 }, (err, el) => done.push([err, el]));
assert.equal(tile.width, 512);
assert.equal(tile.height, 512);
assert.equal(asked.length, 4);
assert.ok(asked.every((a) => a.signal === asked[0].signal && a.channel === 2 && a.slice === 0 && a.level === fine));
for (const a of asked) a.resolve(Uint8Array.from([0, 50, 100, 200]));
await settle();
assert.equal(done.length, 1);
assert.equal(done[0][0], undefined);
assert.equal(done[0][1], tile);
assert.deepEqual(at(tile, 0, 0), [0, 0, 0, 255]);
assert.deepEqual(at(tile, 1, 0), [128, 128, 128, 255]);   // 50 of 0..100
assert.deepEqual(at(tile, 0, 1), [255, 255, 255, 255]);   // 100
assert.deepEqual(at(tile, 4, 0), [0, 0, 0, 0]);           // outside the image
results.painted = true;

// A window change repaints the tiles on show from memory: no request.
layer._tiles['0:0:1'] = { el: tile, coords: { x: 0, y: 0, z: 1 } };
const paints = tile.paints;
layer.setWindow([0, 50]);
assert.equal(asked.length, 4);
assert.equal(tile.paints, paints + 1);
assert.deepEqual(at(tile, 1, 0), [255, 255, 255, 255]);   // 50 is now the top of the window
results.window = true;

// A chunk that fails is drawn as the fill value, and done() carries the error: Leaflet's `tileerror`, once per
// tile, with the first chunk's error.
asked.length = 0;
const failed = [];
const tileErrors = [];
layer.on('tileerror', (e) => tileErrors.push(e));
const leaflet = (coords, sink) => (err, el) => { sink.push([err, el]); layer._tileReady(coords, err, el); };
const second = layer.createTile({ x: 0, y: 0, z: 1 }, leaflet({ x: 0, y: 0, z: 1 }, failed));
const boom = new Error('HTTP 500');
asked[0].reject(boom);
asked[3].reject(new Error('HTTP 502'));
for (const a of asked.slice(1, 3)) a.resolve(Uint8Array.from([0, 50, 100, 200]));
await settle();
assert.equal(failed.length, 1);
assert.equal(failed[0][0], boom);
assert.deepEqual(at(second, 0, 0), [46, 46, 46, 255]);    // the fill value 9 through the window 0..50
assert.equal(tileErrors.length, 1);
assert.equal(tileErrors[0].error, boom);
assert.equal(tileErrors[0].tile, second);
results.failure = true;

// A tile dropped while its chunks are on the way: the requests are aborted, nothing is painted, no done(), so
// no `tileerror`; also when one of its chunks had already failed.
asked.length = 0;
const dropped = [];
const third = layer.createTile({ x: 0, y: 0, z: 1 }, leaflet({ x: 0, y: 0, z: 1 }, dropped));
layer.fire('tileunload', { tile: third, coords: { x: 0, y: 0, z: 1 } });
assert.ok(asked.length === 4 && asked.every((a) => a.signal.aborted));
await settle();
assert.equal(dropped.length, 0);
assert.equal(third.paints, 0);
asked.length = 0;
const fourth = layer.createTile({ x: 0, y: 0, z: 1 }, leaflet({ x: 0, y: 0, z: 1 }, dropped));
asked[0].reject(new Error('HTTP 500'));
await settle();
layer.fire('tileunload', { tile: fourth, coords: { x: 0, y: 0, z: 1 } });
await settle();
assert.equal(dropped.length, 0);
assert.equal(fourth.paints, 0);
assert.equal(tileErrors.length, 1);
results.abort = true;

// The value under the cursor comes from memory only, at the level on show.
asked.length = 0;
held.set('0|2|0|0', Uint8Array.from([7, 8, 9, 10]));
held.set('0|2|1|1', null);                 // a chunk that is the fill value
held.set('1|2|0|0', Uint8Array.from([1, 2, 3, 4]));
assert.deepEqual(layer.valueAt(1, 1, 1), { value: 10, exact: true });
assert.deepEqual(layer.valueAt(3, 3, 1), { value: 9, exact: true });
assert.equal(layer.valueAt(2, 0, 1), null);              // not in memory
assert.equal(layer.valueAt(-1, 0, 1), null);
assert.equal(layer.valueAt(4, 0, 1), null);
assert.deepEqual(layer.valueAt(3, 1, 0), { value: 2, exact: false });   // one level down: its mean
assert.deepEqual(layer.valueAt(3, 1, 0.4), { value: 2, exact: false });
assert.equal(asked.length, 0);
results.value = true;

console.log(JSON.stringify(results));
"""


def test_the_store_layer_paints_aborts_and_reads_values_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run(
        [node, "--input-type=module", "-e", _LAYER_HARNESS, (JS / "ZarrChannelLayer.js").as_uri()],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    done = json.loads(r.stdout.strip().splitlines()[-1])
    assert done == {"painted": True, "window": True, "failure": True, "abort": True, "value": True}


def _whole(source: str, name: str) -> str:
    """A top-level function of main.js from its first keyword (``async`` included) to its closing brace."""
    match = re.search(rf"^(?:async )?function {name}\(", source, re.M)
    assert match, name
    return source[match.start() : source.index("\n}\n", match.start()) + 2]


_CHUNK_FAILURE_HARNESS = r"""
import assert from 'node:assert/strict';
// main.js's globals that the function reads, as stand-ins.
const warned = [];
const notes = [];
console.warn = (...a) => warned.push(a.join(' '));
globalThis.LayerPanel = { rasterNote: (text) => notes.push(text) };
globalThis._chunkFailures = new Set();
globalThis._rasterBuilds = 3;
globalThis.currentDatasetId = 'ds1';
const say = new Function('return ' + process.argv[1])();
function layer() {
  const on = {};
  return {
    on(type, fn) { (on[type] ??= []).push(fn); return this; },
    fire(type, data) { for (const fn of on[type] || []) fn.call(this, { type, target: this, ...data }); },
  };
}
const line = (id, href, first) =>
  `Dataset ${id}: the OME-Zarr store ${href}: some chunks could not be read and are drawn as the fill value (first: ${first})`;
const note = (href, first) =>
  `The OME-Zarr store ${href}: some chunks could not be read and are drawn as the fill value (first: ${first})`;

// Two channels of one store and one of another: several failing tiles of a store give one line and one note.
const a = layer(), b = layer(), c = layer();
say(a, 'raster/image.ome.zarr');
say(b, 'raster/image.ome.zarr');
say(c, 'raster/other.ome.zarr');
a.fire('tileerror', { error: new Error('could not read x (HTTP 500)') });
a.fire('tileerror', { error: new Error('unsupported blosc frame: truncated') });
b.fire('tileerror', { error: new Error('could not read y (HTTP 503)') });
assert.deepEqual(warned, [line('ds1', 'raster/image.ome.zarr', 'could not read x (HTTP 500)')]);
assert.deepEqual(notes, [note('raster/image.ome.zarr', 'could not read x (HTTP 500)')]);
c.fire('tileerror', { error: new Error('network down') });
c.fire('tileerror', { error: new Error('network down') });
assert.equal(warned.length, 2);
assert.equal(warned[1], line('ds1', 'raster/other.ome.zarr', 'network down'));
assert.equal(notes[1], note('raster/other.ome.zarr', 'network down'));

// A new build (a dataset or a carrier switch) empties the set: its layers say it again. A layer of an earlier
// build says nothing.
globalThis._rasterBuilds = 4;
globalThis._chunkFailures.clear();
globalThis.currentDatasetId = 'ds2';
const d = layer();
say(d, 'raster/image.ome.zarr');
a.fire('tileerror', { error: new Error('late') });
assert.equal(warned.length, 2);
d.fire('tileerror', { error: new Error('could not read z (HTTP 500)') });
assert.deepEqual(warned.slice(2), [line('ds2', 'raster/image.ome.zarr', 'could not read z (HTTP 500)')]);
assert.deepEqual(notes.slice(2), [note('raster/image.ome.zarr', 'could not read z (HTTP 500)')]);
console.log('ok');
"""


def test_a_store_whose_chunks_fail_says_so_once_per_build_in_node():
    main = _text(JS / "main.js")
    # every store channel layer gets the listener; a build starts with nothing said
    new = _statements(_function(main, "_chNew"))
    assert _inside(new, "if (_carrier === 'store') {", "_sayChunkFailures(l, c.asset.href);")
    assert "_chunkFailures.clear();" in _statements(_function(main, "_buildRaster"))
    assert main.count("const _chunkFailures = new Set();") == 1
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            _CHUNK_FAILURE_HARNESS,
            _whole(main, "_sayChunkFailures"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


# --- main.js: the carrier, the channel layers and rows ---------------------------------------------------


def _imports(main: str) -> dict[str, str]:
    return {
        m.group(2): m.group(1)
        for m in re.finditer(r'^import \{([^}]*)\} from "([^"]+)";', main, re.M)
    }


def test_main_imports_the_store_layer_the_store_reader_and_the_carrier_choice():
    imports = _imports(_text(JS / "main.js"))
    assert "createZarrChannelLayer" in imports["./ZarrChannelLayer.js"]
    assert "openStore" in imports["./ZarrStore.js"] and "ChunkCache" in imports["./ZarrStore.js"]
    assert "activeCarrier" in imports["./descriptor.js"]
    assert "decompress" in imports["./vendor/fzstd.mjs"]  # a local module, not a CDN script


def test_the_carrier_is_chosen_from_the_descriptor_before_the_raster_is_sized():
    load = _function(_text(JS / "main.js"), "loadDataset")
    chosen = load.index("_carrier = activeCarrier(metadata, _rasterAsked);")
    assert load.index("metadata = vm.meta;") < chosen < load.index("_rasterOf(metadata)")
    assert "_buildRaster(datasetId)" in load


def test_a_channel_layer_is_made_for_the_carrier_on_show():
    main = _text(JS / "main.js")
    new = _statements(_function(main, "_chNew"))
    store = new.index("if (_carrier === 'store')")
    assert store < new.index("createZarrChannelLayer(") < new.index("_rasterLayerFor(")
    assert "_wireTileCounting(" in new
    # a store channel's identity is the layer's: the store, the channel and the slice
    url = _statements(_function(main, "_chUrl"))
    assert "if (_carrier === 'store')" in url and "'#c'" in url and "'z'" in url
    assert url.index("if (_carrier === 'store')") < url.index("_rasterUrl(")
    slice_ = _statements(_function(main, "_chSlice"))
    assert "window.__curZ" in slice_ and "sliceAxis === null" in slice_


def test_the_prefetch_leaves_store_channels_and_flat_datasets_alone():
    body = _statements(_function(_text(JS / "main.js"), "_prefetch"))
    first = [line.strip() for line in body.splitlines()[1:] if line.strip()][0]
    assert first == "if (_carrier === 'store') return;"
    assert "_stack.m.depth" in body  # neighbouring slices only for a dataset with a slice axis


def test_channels_mode_replaces_the_stack_test_for_the_channel_rows():
    main = _text(JS / "main.js")
    uses = _statements(_function(main, "_usesChannels"))
    assert "_carrier === 'store'" in uses and "_isStack(m)" in uses and "> 1" in uses
    ctl = _statements(_function(main, "_init25DControls"))
    assert "if (!_usesChannels(m)) return;" in ctl
    assert "_isStack(m)) return" not in ctl
    # the slice slider (its markup and its listener) only with a slice axis
    assert _inside(ctl, "if (m.depth) {", 'id="z-sl"')
    assert _inside(ctl, "if (m.depth) {", "querySelector('#z-sl')")
    # the rows sit in their own box, which scrolls; the wheel scrolls it rather than zooming the map
    assert "'ch-rows'" in ctl and "disableScrollPropagation(" in ctl


def test_the_stack_view_is_set_once_per_dataset_and_not_by_the_raster_build():
    main = _text(JS / "main.js")
    view = _statements(_function(main, "_initStackView"))
    assert "if (!m.depth || !_usesChannels(m)) return;" in view
    assert "window.__curZ = Math.floor(" in view and "map.setZoom(" in view
    build = _statements(_function(main, "_buildRaster"))
    for call in (
        "window.__curZ =",
        "map.setZoom(",
        "map.setMinZoom(",
        "map.setMaxZoom(",
        "map.fitBounds(",
        "setupVectorLayer(",
    ):
        assert call not in build, call
    load = _function(main, "loadDataset")
    assert load.index("_initStackView(metadata, map, datasetId);") < load.index(
        "_buildRaster(datasetId);"
    )


def test_starting_channels_and_colours():
    main = _text(JS / "main.js")
    start = _statements(_function(main, "_startChannels"))
    assert ".is_default" in start and ".slice(0, _MAX_STORE_CHANNELS)" in start
    assert "String(r.id) === '405'" in start  # a tile stack keeps its rule
    assert "const _MAX_STORE_CHANNELS = 6;" in main
    ctl = _statements(_function(main, "_init25DControls"))
    assert "r.color" in ctl and ".omero" in ctl and "_TINTS[0]" in ctl
    tint = _statements(_function(main, "_applyTint"))
    assert "_chans[i].color" in tint and "_TINTS[_chans[i].tint]" not in tint


def test_a_seventh_store_channel_is_refused():
    main = _text(JS / "main.js")
    assert "At most six channels at once." in main
    row = _statements(_function(main, "_chRow"))
    refuse = row.index("_MAX_STORE_CHANNELS")
    assert "_carrier === 'store'" in row[refuse - 200 : refuse]
    assert "on.checked = false;" in row[refuse:]
    assert "3000" in _statements(_function(main, "_chLimit"))


def test_the_chunk_cache_is_one_for_the_page_and_sized_from_the_url():
    main = _text(JS / "main.js")
    assert main.count("new ChunkCache(") == 1
    size = _statements(_function(main, "_rasterCacheMiB"))
    assert re.search(r"""\.get\(['"]rasterCache['"]\)""", size)
    assert "256" in size and "> 0" in size


def test_stores_are_opened_once_per_url_and_kept():
    main = _text(JS / "main.js")
    open_ = _statements(_function(main, "_storeFor"))
    assert "openStore(" in open_ and "zstd: decompress" in open_ and "cache: _chunkCache" in open_
    assert "_stores.get(" in open_ and "_stores.set(" in open_


def test_a_store_that_cannot_be_drawn_is_said_so_and_gives_way_to_the_tiles():
    main = _text(JS / "main.js")
    build = _statements(_function(main, "_buildRaster"))
    warn = build.index("console.warn(")
    assert (
        "the OME-Zarr store " in build[warn : warn + 200]
        and " cannot be drawn: " in build[warn : warn + 200]
    )
    assert "LayerPanel.rasterNote(" in build
    assert "activeCarrier(m, 'tiles')" in build  # the tiles when listed, else no image
    # a later dataset load (or a later build) drops what the opening returns
    awaited = build.index("await ")
    assert build.index("load !== datasetLoad", awaited) > awaited
    panel = _text(JS / "LayerPanel.js")
    note = panel[panel.index("rasterNote(text)") :]
    note = note[: note.index("\n    },")]
    assert "raster-note" in note and "textContent = text" in note and "innerHTML" not in note


_BUILD_HARNESS = r"""
import assert from 'node:assert/strict';
const [, buildSource, storeForSource, storeUrlSource, descriptorUrl] = process.argv;
const { activeCarrier, channelsOf } = await import(descriptorUrl);
// What the build says and does, in order; main.js's other globals as stand-ins.
const said = [];
console.warn = (...a) => said.push(['warn', a.join(' ')]);
console.error = (...a) => said.push(['error', a.map((x) => (x instanceof Error ? x.message : String(x))).join(' ')]);
const unhandled = [];
process.on('unhandledRejection', (e) => unhandled.push(String((e && e.message) || e)));
let initThrows = null;
let onInit = null;
const openings = [];
Object.assign(globalThis, {
  BASE_URL: '', datasetLoad: 1, _rasterBuilds: 0, currentDatasetId: 'ds1', metadata: null, _carrier: null,
  _rasterOpts: {}, rasterLayer: null, _rasterHidden: false, _stores: new Map(), _chunkFailures: new Set(),
  _chunkCache: null, decompress: null, activeCarrier, channelsOf,
  LayerPanel: { rasterNote: (text) => said.push(['note', text]), markCarrier: (kind) => said.push(['carrier', kind]) },
  _rasterOf: () => ({ max_zoom: 0, tile_size: 256, image_size_px: [10, 10] }),
  L: { extend: (target, ...sources) => Object.assign(target, ...sources), latLngBounds: () => ({}) },
  map: { unproject: () => [0, 0] },
  _init25DControls(m, map, id, stores) {
    said.push(['rows', stores ? [...stores.keys()] : null]);
    onInit?.();
    if (initThrows) throw initThrows;
  },
  _usesChannels: () => globalThis._carrier === 'store',
  _rasterUrl: (id) => `/tiles2d/${id}/raster/{z}/{x}/{y}.png`,
  _rasterLayerFor: (url) => ({ addTo() { said.push(['tiles', url]); } }),
  _wireTileCounting() {},
  openStore: (url) => new Promise((resolve, reject) => openings.push({ url, resolve, reject })),
});
const make = (source) => new Function('return ' + source)();
globalThis._storeUrl = make(storeUrlSource);
globalThis._storeFor = make(storeForSource);
const buildRaster = make(buildSource);
const settle = () => new Promise((r) => setTimeout(r, 0));
const tiles = [{ id: 'dapi', path: 'raster/{z}/{x}/{y}.png', image_size_px: [10, 10], max_zoom: 0, is_default: true }];
const both = (store) => ({ rasters: tiles, store_rasters: [store], raster_carriers: ['store', 'tiles'] });

// A store asset without `href`: opening it throws. That store cannot be drawn (the usual line and note), the tiles
// are drawn instead, and the build goes on; a build starts with no chunk failure said.
globalThis.metadata = both({ id: 'dapi', channel_index: 0, image_size_px: [10, 10], max_zoom: 0 });
globalThis._carrier = 'store';
globalThis._chunkFailures.add('raster/image.ome.zarr');
buildRaster('ds1');   // started unawaited, as main.js starts it
assert.equal(globalThis._chunkFailures.size, 0);
await settle();
assert.equal(said.length, 5, JSON.stringify(said));
assert.equal(said[0][0], 'warn');
assert.match(said[0][1], /^Dataset ds1: the OME-Zarr store undefined cannot be drawn: \S/);
assert.deepEqual(said[1], ['note', said[0][1].replace('Dataset ds1: the', 'The')]);
assert.deepEqual(said.slice(2), [['carrier', 'tiles'], ['rows', null], ['tiles', '/tiles2d/ds1/raster/{z}/{x}/{y}.png']]);

// Any other throw: one console.error naming the dataset, and the build ends there.
said.length = 0;
globalThis.metadata = { rasters: tiles, raster_carriers: ['tiles'] };
globalThis._carrier = 'tiles';
initThrows = new Error('no room for the rows');
await buildRaster('ds1');
assert.deepEqual(said.map((s) => s[0]), ['rows', 'error']);
assert.ok(said[1][1].startsWith('Dataset ds1: ') && said[1][1].includes('no room for the rows'), said[1][1]);
initThrows = null;

// A stale build says nothing: a store whose opening fails after another dataset was picked, or after a later
// build (the later one says it once) ...
said.length = 0;
globalThis.metadata = both({ id: 'dapi', href: 'raster/image.ome.zarr', channel_index: 0, image_size_px: [10, 10], max_zoom: 0 });
globalThis._carrier = 'store';
buildRaster('ds1');
await settle();
assert.equal(openings.length, 1);
globalThis.datasetLoad++;
openings[0].reject(new Error('could not read raster/image.ome.zarr/zarr.json (HTTP 500)'));
await settle();
assert.deepEqual(said, []);
globalThis._carrier = 'store';
buildRaster('ds1');
buildRaster('ds1');
await settle();
assert.equal(openings.length, 2);   // one opening for the store, shared by both builds
openings[1].reject(new Error('could not read raster/image.ome.zarr/zarr.json (HTTP 500)'));
await settle();
assert.deepEqual(said.map((s) => s[0]), ['warn', 'note', 'carrier', 'rows', 'tiles']);
// ... and a build that turns stale before something throws in it.
said.length = 0;
globalThis.metadata = { rasters: tiles, raster_carriers: ['tiles'] };
globalThis._carrier = 'tiles';
onInit = () => { globalThis.datasetLoad++; };
initThrows = new Error('late');
await buildRaster('ds1');
assert.deepEqual(said, [['rows', null]]);

await settle();
assert.deepEqual(unhandled, []);
console.log('ok');
"""


def test_a_raster_build_never_ends_in_an_unhandled_rejection_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    main = _text(JS / "main.js")
    r = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            _BUILD_HARNESS,
            _whole(main, "_buildRaster"),
            _whole(main, "_storeFor"),
            _whole(main, "_storeUrl"),
            (JS / "descriptor.js").as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


def test_the_image_toggle_comes_with_either_carrier():
    main = _text(JS / "main.js")
    assert "LayerPanel.init(metadata, _carrier ? _rasterHandle : null," in main


def test_the_page_loads_the_new_script():
    html = _text(VIEWER / "leaflet.html")
    assert 'src="js/main.js?v=40"' in html


def test_store_canvases_stay_sharp_and_the_rows_scroll():
    css = re.sub(r"/\*.*?\*/", "", _text(VIEWER / "css" / "style.css"), flags=re.S)
    sharp = re.search(r"(?m)^\.ch-layer canvas\s*\{([^}]*)\}", css)
    assert sharp and "image-rendering: pixelated" in sharp.group(1)
    rows = re.search(r"(?m)^\.zslice-ctrl \.ch-rows\s*\{([^}]*)\}", css)
    assert rows and "overflow-y: auto" in rows.group(1) and "max-height:" in rows.group(1)
    assert re.search(r"(?m)^\.raster-note\s*\{", css)


# --- windows and the carrier switch ----------------------------------------------------------------------


def test_a_window_row_is_built_for_a_store_channel_that_is_on():
    main = _text(JS / "main.js")
    win = _statements(_function(main, "_chWin"))
    # the old row goes first; a tile channel, or a channel that is off, gets none
    guard = next(line for line in win.splitlines() if "_carrier !== 'store'" in line)
    assert "!c.on" in guard and guard.rstrip().endswith("return;")
    assert win.index(".remove()") < win.index(guard) < win.index("'ch-win'")
    # two range inputs, the two numbers and `auto`
    assert win.count("L.DomUtil.create('input', 'ch-win', ") == 2
    assert "type = 'range'" in win
    assert "'ch-win-val'" in win and "textContent = 'auto'" in win
    # over the store's range, from the starting window: step 1 for integers, a thousandth of the range for floats
    assert "windowRange(" in win and "displayWindow(" in win
    assert "'float32'" in win and "/ 1000" in win
    # the row comes and goes with the channel's checkbox, and with the rows
    row = _statements(_function(main, "_chRow"))
    change = row[row.index("on.addEventListener('change'") :]
    assert change.index("_chHide(i)") < change.index("_chWin(i, row)")
    assert "_chWin(" in _statements(_function(main, "_init25DControls"))


def test_a_window_change_repaints_from_memory_and_stays_with_the_channel():
    main = _text(JS / "main.js")
    win = _statements(_function(main, "_chWin"))
    assert "addEventListener('input'" in win and "_windowKept(" in win
    assert ".setWindow(" in win and "_pending" in win  # also a slice still loading
    assert ".chunk(" not in win
    assert "c.window = " in win
    # a new slice and a re-checked channel start from the channel's window, not from the asset's
    new = _statements(_function(main, "_chNew"))
    assert "window: c.window" in new and "displayWindow(" not in new
    ctl = _statements(_function(main, "_init25DControls"))
    assert re.search(r"\bwindow: store \? displayWindow\(", ctl)


_KEPT_HARNESS = r"""
import assert from 'node:assert/strict';
const kept = new Function('return ' + process.argv[1])();
const r = [0, 100];
assert.deepEqual(kept(20, 80, 0, r, 1), [20, 80]);      // apart: as dragged
assert.deepEqual(kept(90, 80, 0, r, 1), [79, 80]);      // lo dragged across hi: a step below it
assert.deepEqual(kept(80, 80, 0, r, 1), [79, 80]);
assert.deepEqual(kept(20, 10, 1, r, 1), [20, 21]);      // hi dragged across lo: a step above it
assert.deepEqual(kept(0, 0, 0, r, 1), [0, 1]);          // no room below hi: hi gives way
assert.deepEqual(kept(100, 100, 1, r, 1), [99, 100]);   // no room above lo: lo gives way
const f = [0, 1], step = 0.001;                         // a float range: a thousandth of it
for (const [lo, hi, moved] of [[0.5, 0.2, 0], [0.5, 0.2, 1], [1, 1, 0], [0, 0, 1], [0.3, 0.3, 1]]) {
  const [a, b] = kept(lo, hi, moved, f, step);
  assert.ok(b - a > step * 0.999 && a >= 0 && b <= 1, `${lo} ${hi} ${moved}: ${a} ${b}`);
}
console.log('ok');
"""


def test_the_window_sliders_never_cross_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    source = _function(_text(JS / "main.js"), "_windowKept")
    source = source[: source.index("\n}\n") + 2]
    r = subprocess.run(
        [node, "--input-type=module", "-e", _KEPT_HARNESS, source],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


_WINDOW_TEXT_HARNESS = r"""
import assert from 'node:assert/strict';
const text = new Function('return ' + process.argv[1])();
// A measured window need not be whole: an integer type's end is shown rounded to the nearest integer.
assert.equal(text(28698.540000000503, 'uint16'), '28699');
assert.equal(text(251, 'uint16'), '251');
assert.equal(text(250.4, 'uint8'), '250');
assert.equal(text(-12.6, 'int16'), '-13');
assert.equal(text(-0.2, 'int8'), '0');
// float32: four significant digits, as before
assert.equal(text(0.123456, 'float32'), '0.1235');
assert.equal(text(1, 'float32'), '1.000');
console.log('ok');
"""


def test_the_window_row_shows_short_numbers_in_node():
    main = _text(JS / "main.js")
    # the row's numbers have their own formatter; the window applied keeps its exact value
    win = _statements(_function(main, "_chWin"))
    shown = win[win.index("shown.textContent = ") :]
    shown = shown[: shown.index(";")]
    assert "_windowText(w[0], dtype)" in shown and "_windowText(w[1], dtype)" in shown
    assert "_storedText(" not in shown
    assert "c.window = w;" in win
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    source = _function(main, "_windowText")
    source = source[: source.index("}\n") + 1]
    r = subprocess.run(
        [node, "--input-type=module", "-e", _WINDOW_TEXT_HARNESS, source],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


def test_the_carrier_switch_is_offered_for_two_carriers_only():
    panel = _text(JS / "LayerPanel.js")
    switch = panel[panel.index("carrierSwitch(carriers, active, onPick)") :]
    switch = switch[: switch.index("\n    },")]
    assert switch.index("carriers.length !== 2") < switch.index("createElement(")
    assert '"Pixels:"' in switch and '"rendered"' in switch and '"stored values"' in switch
    assert "aria-pressed" in switch and "onPick(" in switch
    mark = panel[panel.index("markCarrier(kind)") :]
    mark = mark[: mark.index("\n    },")]
    assert "aria-pressed" in mark
    # notes about the image go under the switch
    note = panel[panel.index("rasterNote(text)") :]
    assert ".raster-carrier" in note[: note.index("\n    },")]
    # every dataset is offered it; a click on the panel of an earlier load does nothing
    load = _statements(_function(_text(JS / "main.js"), "loadDataset"))
    at = load.index("LayerPanel.carrierSwitch(metadata.raster_carriers, _carrier,")
    call = load[at : load.index("});", at)]
    assert "load === datasetLoad" in call and "_setCarrier(kind)" in call
    assert load.index("LayerPanel.init(") < at < load.index("_buildRaster(datasetId);")


def test_the_carrier_switch_rebuilds_the_raster_in_place():
    main = _text(JS / "main.js")
    switch = _statements(_function(main, "_setCarrier"))
    first = [line.strip() for line in switch.splitlines()[1:] if line.strip()][0]
    assert "kind === _carrier" in first and "activeCarrier(metadata, kind) !== kind" in first
    assert first.endswith("return;")
    assert (
        switch.index("_dropStack();")
        < switch.index("_carrier = kind;")
        < switch.index("_buildRaster(currentDatasetId);")
    )
    # the view, the slice, the vector layers, the facet overlay and the layer toggles stay
    for call in (
        "map.fitBounds(",
        "map.setView(",
        "map.setZoom(",
        "_firstView(",
        "setupVectorLayer(",
        "_initStackView(",
        "window.__curZ =",
        "LayerPanel.init(",
        "_setupCellExpressionLayer(",
        "hiddenLayers",
        "vectorGridLayer",
    ):
        assert call not in switch, call
    # the image toggle's state outlives the drop; layers removed mid-load do not hold the loading pill
    assert switch.index("_dropStack();") < switch.index("_rasterHidden = ")
    assert "_releaseLoading" in switch
    assert "LayerPanel.markCarrier(kind);" in switch
    # the build marks the carrier it fell back to; a rebuilt single image keeps the image toggle's state
    build = _statements(_function(main, "_buildRaster"))
    assert _inside(build, "if (stores.size < hrefs.length) {", "LayerPanel.markCarrier(_carrier);")
    assert "opacity: _rasterHidden ? 0 : 1" in build


def test_the_carrier_can_be_asked_for_in_the_url():
    main = _text(JS / "main.js")
    assert "const _rasterAsked = new URLSearchParams(location.search).get('raster');" in main
    assert "_carrier = activeCarrier(metadata, _rasterAsked);" in _function(main, "loadDataset")


def test_the_switch_and_the_window_row_are_styled():
    css = re.sub(r"/\*.*?\*/", "", _text(VIEWER / "css" / "style.css"), flags=re.S)
    assert re.search(r'(?m)^\.raster-carrier button\[aria-pressed="true"\]\s*\{', css)
    assert re.search(r"(?m)^\.zslice-ctrl \.ch-window\s*\{", css)
