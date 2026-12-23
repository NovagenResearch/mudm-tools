import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  activeCarrier, channelsOf, dataMaxZoom, frameSizeFromBounds, hasTileRaster, loadDescriptor, metadataToViewModel,
  tileModelToMetadata,
  isColourPicture,
} from './descriptor.js';
import { readPlanes } from './deck/planes.mjs';

const ZARR = 'application/vnd.ome.zarr';

const vector = { role: 'vector', href: 'vectors/{z}/{x}/{y}.pbf', media_type: 'application/x-protobuf' };
const tile = (channel, isDefault) => ({
  role: 'raster', href: `raster/${channel}/{z}/{x}/{y}.png`, media_type: 'image/png', channel,
  title: channel, is_default: isDefault, image_size_px: [2000, 1500], max_zoom: 3,
});
const store = (channel, isDefault) => ({
  role: 'raster', href: 'raster/image.ome.zarr', media_type: ZARR, channel, title: channel,
  is_default: isDefault, image_size_px: [2000, 1500], max_zoom: 3, 'mudm:channel_index': 0,
});

function model(assets) {
  return {
    name: 'demo', 'mudm:um_per_px': 0.5, bounds: [0, 0, 1000, 750],
    vector_layers: [{ id: 'cells', 'mudm:type': 'polygon', minzoom: 0, maxzoom: 3 }],
    assets,
  };
}

const stores = [store('alpha', true), store('beta', false)];

// --- the two carriers: tile pyramids and OME-Zarr stores ------------------------------------------------

for (const [label, tiles] of [
  ['one tile raster', [tile('alpha', true)]],
  ['two tile rasters', [tile('alpha', true), tile('beta', false)]],
]) {
  test(`${label}: the carriers are listed in the order of their first assets, and rasters are the tile assets`, () => {
    const plain = tileModelToMetadata(model([vector, ...tiles]));
    const tilesFirst = tileModelToMetadata(model([vector, ...tiles, ...stores]));
    const storeFirst = tileModelToMetadata(model([vector, ...stores, ...tiles]));
    assert.deepEqual(plain.raster_carriers, ['tiles']);
    assert.equal(plain.store_rasters, undefined);
    assert.deepEqual(tilesFirst.raster_carriers, ['tiles', 'store']);
    assert.deepEqual(storeFirst.raster_carriers, ['store', 'tiles']);
    for (const meta of [tilesFirst, storeFirst]) {
      assert.equal(meta.rasters.length, tiles.length);
      assert.deepEqual(meta.rasters, plain.rasters);
      assert.deepEqual(meta.raster, plain.raster);
      assert.equal(meta.store_rasters.length, stores.length);
      // apart from the store's own members, the metadata is the tile-only one
      const { store_rasters, raster_carriers, ...rest } = meta;
      const { raster_carriers: plainCarriers, ...plainRest } = plain;
      assert.deepEqual(rest, plainRest);
      assert.equal('_store_only_href' in meta, false);
    }
  });
}

test('the carriers follow the first asset of each kind, not the number of assets', () => {
  const meta = tileModelToMetadata(model([vector, store('alpha', true), tile('alpha', true), store('beta', false)]));
  assert.deepEqual(meta.raster_carriers, ['store', 'tiles']);
  assert.deepEqual(tileModelToMetadata(model([vector])).raster_carriers, []);
});

test('a tile entry carries its colour, and none when the asset names none', () => {
  const stained = { ...tile('brightfield', false), 'mudm:color': '#ffffff' };
  const meta = tileModelToMetadata(model([vector, tile('alpha', true), stained]));
  assert.equal(meta.rasters[1].color, '#ffffff');
  assert.equal('color' in meta.rasters[0], false);
});

test('a tile entry says when its tiles are a colour picture', () => {
  const picture = { ...tile('stain', false), 'mudm:color_model': 'rgb', 'mudm:color': 'ff00ff' };
  const meta = tileModelToMetadata(model([vector, tile('alpha', true), picture]));
  assert.equal(meta.rasters[1].color_model, 'rgb');
  assert.equal('color_model' in meta.rasters[0], false);
  // a colour picture is drawn as stored; anything else is one intensity per pixel, drawn in the channel's colour
  assert.equal(isColourPicture(meta.rasters[1]), true);
  assert.equal(isColourPicture(meta.rasters[0]), false);
  assert.equal(isColourPicture({ color_model: 'RGB' }), true);
  assert.equal(isColourPicture({ color_model: 'cmyk' }), false);
  assert.equal(isColourPicture({ color: 'ffffff' }), false);          // white is a colour, not the marker
  assert.equal(isColourPicture(null), false);
});

test('a store entry carries the members the viewer draws with', () => {
  const asset = {
    ...store('nuclei', true), title: 'Nuclei', description: 'a nuclear stain',
    'mudm:channel_index': 2, 'mudm:window': [120, 4200], 'mudm:color': 'ff8000',
  };
  const meta = tileModelToMetadata(model([vector, asset]));
  assert.deepEqual(meta.store_rasters, [{
    id: 'Nuclei', name: 'Nuclei', channel: 'nuclei', href: 'raster/image.ome.zarr',
    image_size_px: [2000, 1500], max_zoom: 3, is_default: true, description: 'a nuclear stain',
    channel_index: 2, window: [120, 4200], color: 'ff8000',
  }]);
});

const unindexed = (channel, isDefault, href = 'raster/image.ome.zarr') => {
  const a = { ...store(channel, isDefault), href };
  delete a['mudm:channel_index'];
  return a;
};

test('a store asset without mudm:channel_index takes its position among the assets of its store', () => {
  const three = tileModelToMetadata(model([vector, unindexed('a', true), unindexed('b', false), unindexed('c', false)]));
  assert.deepEqual(three.store_rasters.map((r) => r.channel_index), [0, 1, 2]);
  // the position counts the assets sharing the href only, in descriptor order
  const two = tileModelToMetadata(model([
    vector, unindexed('a', true), unindexed('x', false, 'raster/other.ome.zarr'), unindexed('b', false),
    unindexed('y', false, 'raster/other.ome.zarr'),
  ]));
  assert.deepEqual(two.store_rasters.map((r) => [r.channel, r.channel_index]), [['a', 0], ['x', 0], ['b', 1], ['y', 1]]);
});

test('a store asset with mudm:channel_index keeps its value', () => {
  const withIndex = (channel, index) => ({ ...store(channel, false), 'mudm:channel_index': index });
  const meta = tileModelToMetadata(model([vector, withIndex('a', 2), withIndex('b', 0), unindexed('c', false)]));
  assert.deepEqual(meta.store_rasters.map((r) => r.channel_index), [2, 0, 2]);
});

test('a store-only descriptor lists the store carrier only, and has no raster and no rasters', () => {
  const meta = tileModelToMetadata(model([vector, ...stores]));
  assert.deepEqual(meta.raster_carriers, ['store']);
  assert.equal(meta.raster, undefined);
  assert.equal(meta.rasters, undefined);
  assert.deepEqual(meta.store_rasters.map((r) => r.channel), ['alpha', 'beta']);
  assert.equal('_store_only_href' in meta, false);
});

test('activeCarrier: the wanted carrier when it is listed, else the first listed', () => {
  const tilesFirst = tileModelToMetadata(model([vector, tile('alpha', true), ...stores]));
  const storeFirst = tileModelToMetadata(model([vector, ...stores, tile('alpha', true)]));
  const tilesOnly = tileModelToMetadata(model([vector, tile('alpha', true)]));
  const storeOnly = tileModelToMetadata(model([vector, ...stores]));
  assert.equal(activeCarrier(tilesFirst, null), 'tiles');
  assert.equal(activeCarrier(storeFirst, null), 'store');
  assert.equal(activeCarrier(tilesFirst, 'store'), 'store');
  assert.equal(activeCarrier(storeFirst, 'tiles'), 'tiles');
  assert.equal(activeCarrier(tilesOnly, 'store'), 'tiles');
  assert.equal(activeCarrier(storeOnly, 'tiles'), 'store');
  assert.equal(activeCarrier(storeOnly, 'nonsense'), 'store');
});

test('activeCarrier: none without a raster, and the tiles of a metadata.json without the carrier list', () => {
  assert.equal(activeCarrier(tileModelToMetadata(model([vector])), null), null);
  assert.equal(activeCarrier(tileModelToMetadata(model([vector])), 'store'), null);
  assert.equal(activeCarrier({ raster: { max_zoom: 3 } }, null), 'tiles');   // the older metadata.json shape
  assert.equal(activeCarrier({ rasters: [{ path: 'a/{z}/{x}/{y}.png' }] }, 'store'), 'tiles');
  assert.equal(activeCarrier({}, null), null);
  assert.equal(activeCarrier(null, null), null);
});

test('channelsOf: the tile assets or the store assets', () => {
  const meta = tileModelToMetadata(model([vector, tile('alpha', true), tile('beta', false), ...stores]));
  assert.equal(channelsOf(meta, 'tiles'), meta.rasters);
  assert.equal(channelsOf(meta, 'store'), meta.store_rasters);
  assert.deepEqual(channelsOf(meta, null), []);
  assert.deepEqual(channelsOf(tileModelToMetadata(model([vector, ...stores])), 'tiles'), []);
  assert.deepEqual(channelsOf(tileModelToMetadata(model([vector, tile('alpha', true)])), 'store'), []);
});

// loadDescriptor, with fetch and the console stubbed
async function loadLogged(descriptor) {
  const realFetch = globalThis.fetch;
  const real = { info: console.info, log: console.log, warn: console.warn };
  const calls = [];
  globalThis.fetch = async (url) => {
    assert.equal(url, 'http://host/tiles2d/demo/tilejson.json');
    return { ok: true, json: async () => descriptor };
  };
  for (const level of Object.keys(real)) console[level] = (...args) => { calls.push(args.join(' ')); };
  let vm;
  try {
    vm = await loadDescriptor('http://host', 'demo');
  } finally {
    globalThis.fetch = realFetch;
    Object.assign(console, real);
  }
  return { calls, vm };
}

test('a store-only dataset logs nothing while its descriptor loads', async () => {
  const { calls, vm } = await loadLogged(model([vector, ...stores]));
  assert.deepEqual(calls, []);
  assert.deepEqual(vm.meta.raster_carriers, ['store']);
});

test('a dataset with tiles and a store logs nothing', async () => {
  const { calls } = await loadLogged(model([vector, tile('alpha', true), ...stores]));
  assert.deepEqual(calls, []);
});

// loadDescriptor's two addresses, with fetch stubbed: tilejson.json first, then metadata.json when tilejson.json is
// not there or cannot be read. An address without an answer is missing: a 404 whose body is an HTML page.
const TILEJSON = 'http://host/tiles2d/demo/tilejson.json';
const METADATA = 'http://host/tiles2d/demo/metadata.json';
const answered = (status, json) => ({ ok: status >= 200 && status < 300, status, json });
const found = (content) => answered(200, async () => structuredClone(content));
const page = (status) => answered(status, async () => JSON.parse('<!DOCTYPE html><title>Not Found</title>'));
const parserMessage = (text) => { try { JSON.parse(text); } catch (e) { return e.message; } };

async function loadFrom(answers) {
  const realFetch = globalThis.fetch;
  const asked = [];
  globalThis.fetch = async (url) => {
    asked.push(url);
    const answer = answers[url];
    if (answer instanceof Error) throw answer;
    return answer || page(404);
  };
  let vm, error;
  try {
    vm = await loadDescriptor('http://host', 'demo');
  } catch (e) {
    error = e;
  } finally {
    globalThis.fetch = realFetch;
  }
  return { asked, vm, error };
}

test('a dataset with a descriptor at neither address fails with the HTTP status of the second', async () => {
  const { asked, error } = await loadFrom({});
  assert.deepEqual(asked, [TILEJSON, METADATA]);
  assert.ok(error instanceof Error);
  assert.equal(error.message, 'HTTP 404');
  assert.equal((await loadFrom({ [TILEJSON]: page(500), [METADATA]: page(403) })).error.message, 'HTTP 403');
});

test('a dataset whose tilejson.json is missing loads from its metadata.json', async () => {
  const { asked, vm, error } = await loadFrom({ [METADATA]: found({ name: 'demo', um_per_px: 0.5 }) });
  assert.equal(error, undefined);
  assert.deepEqual(asked, [TILEJSON, METADATA]);
  assert.equal(vm.meta._source, 'metadata');
  assert.equal(vm.meta.um_per_px, 0.5);
});

test('a tilejson.json that cannot be read or parsed falls back to metadata.json', async () => {
  const meta = found({ name: 'demo', um_per_px: 0.5 });
  for (const broken of [new Error('the server did not answer'), answered(200, async () => JSON.parse('{'))]) {
    const { asked, vm, error } = await loadFrom({ [TILEJSON]: broken, [METADATA]: meta });
    assert.equal(error, undefined);
    assert.deepEqual(asked, [TILEJSON, METADATA]);
    assert.equal(vm.meta._source, 'metadata');
  }
});

test('a dataset with a tilejson.json is not asked for its metadata.json', async () => {
  const { asked, vm } = await loadFrom({ [TILEJSON]: found(model([vector, tile('alpha', true)])) });
  assert.deepEqual(asked, [TILEJSON]);
  assert.equal(vm.meta._source, 'tilejson');
});

test('a metadata.json that is there but is not JSON fails with the parser\'s message', async () => {
  const { error } = await loadFrom({ [METADATA]: answered(200, async () => JSON.parse('cells,area')) });
  assert.ok(error instanceof SyntaxError);
  assert.equal(error.message, parserMessage('cells,area'));
});

test('a request for metadata.json that fails passes its error on', async () => {
  const { error } = await loadFrom({ [METADATA]: new Error('the server did not answer') });
  assert.equal(error.message, 'the server did not answer');
});

// --- the single raster's label -------------------------------------------------------------------------

const untitled = { role: 'raster', href: 'raster/{z}/{x}/{y}.png', media_type: 'image/png', channel: 'morphology',
  is_default: true, image_size_px: [2000, 1500], max_zoom: 3 };

test('a single raster asset with a title labels the image toggle with it', () => {
  const meta = tileModelToMetadata(model([vector, { ...untitled, title: 'Immunofluorescence' }]));
  assert.equal(meta.raster.label, 'Immunofluorescence');
  // the label names the toggle only; the channel the rest of the viewer reads stays the asset's
  assert.equal(metadataToViewModel(meta).rasters[0].channel, 'morphology');
});

test('a single raster asset without a title sets no label, so the platform default names it', () => {
  const meta = tileModelToMetadata(model([vector, untitled]));
  assert.ok(meta.raster);
  assert.equal('label' in meta.raster, false);
  const blank = tileModelToMetadata(model([vector, { ...untitled, title: '' }]));
  assert.equal('label' in blank.raster, false);
});

test('a store listed beside a titled single raster does not change its label', () => {
  const titled = { ...untitled, title: 'Immunofluorescence' };
  const meta = tileModelToMetadata(model([vector, store('other', true), titled]));
  assert.equal(meta.raster.label, 'Immunofluorescence');
});

// --- does the dataset have picture tiles at all? --------------------------------------------------------

test('a dataset has picture tiles when its metadata has a raster or a non-empty rasters list', () => {
  assert.equal(hasTileRaster(tileModelToMetadata(model([vector, tile('alpha', true)]))), true);
  assert.equal(hasTileRaster(tileModelToMetadata(model([vector, tile('alpha', true), tile('beta', false)]))), true);
  assert.equal(hasTileRaster({ raster: { max_zoom: 3 } }), true);   // the older metadata.json shape
});

test('a store-only and a vector-only dataset have no picture tiles', () => {
  assert.equal(hasTileRaster(tileModelToMetadata(model([vector, ...stores]))), false);
  assert.equal(hasTileRaster(tileModelToMetadata(model([vector]))), false);
  assert.equal(hasTileRaster({ rasters: [] }), false);
  assert.equal(hasTileRaster(null), false);
});

// A dataset without a raster is placed by its bounds. Pixels are micrometres over the pixel size, counted
// from the frame's origin, so the frame reaches the bounds' far corner wherever the data starts.
test('the frame of a dataset without a raster reaches the far corner of its bounds', () => {
    assert.deepEqual(frameSizeFromBounds([0, 0, 3000, 1800], 1), [3000, 1800]);
    assert.deepEqual(frameSizeFromBounds([700, 500, 3700, 2300], 1), [3700, 2300]);
    assert.deepEqual(frameSizeFromBounds([10, 20, 100.3, 50], 0.5), [201, 100]);
});

test('a dataset without bounds or pixel size gets a one-pixel frame', () => {
    assert.deepEqual(frameSizeFromBounds(null, 1), [1, 1]);
    assert.deepEqual(frameSizeFromBounds([0, 0, 40, 30], undefined), [40, 30]);
});

// --- the deepest zoom of a dataset's data (the zoom readout's second number) --------------------------------
// dataMaxZoom(the drawn raster's max_zoom or null without a raster, the dataset's real vector layers)

test('a raster alone gives its own max_zoom', () => {
    assert.equal(dataMaxZoom(8, []), 8);
});

test('vector layers deeper than the raster give the deepest layer', () => {
    assert.equal(dataMaxZoom(8, [{ max_zoom: 9 }, { max_zoom: 6 }]), 9);
});

test('a raster deeper than the vector layers gives the raster', () => {
    assert.equal(dataMaxZoom(8, [{ max_zoom: 5 }, { max_zoom: 7 }]), 8);
});

test('without a raster the vector layers alone count', () => {
    assert.equal(dataMaxZoom(null, [{ max_zoom: 4 }, { max_zoom: 2 }]), 4);
});

test('neither a raster nor a vector layer gives 0, never -Infinity', () => {
    assert.equal(dataMaxZoom(null, []), 0);
    assert.equal(dataMaxZoom(undefined, undefined), 0);
    assert.equal(dataMaxZoom(null, [{ id: 'cells' }]), 0);   // a layer without max_zoom counts as 0
});

// --- a per-plane vector source beside the plain one (a z-stack) ---------------------------------------------
// The TileModel form: a second vector asset with `mudm:per_plane_of` and `mudm:layers`; the metadata.json form:
// a `vectors_planes` block beside `vectors`. Both must give the page the same thing (readPlanes, deck/planes.mjs).

const PLAIN_HREF = 'vectors/{z}/{x}/{y}.pbf';
const PLANES_HREF = 'vectors_planes/{d}/{z}/{x}/{y}.pbf';
const MVT = 'application/vnd.mapbox-vector-tile';
const plainAsset = { role: 'vector', href: PLAIN_HREF, media_type: MVT };
const planesAsset = (layerIds = ['points'], href = PLANES_HREF) => ({
  role: 'vector', href, media_type: MVT, 'mudm:layers': layerIds, 'mudm:per_plane_of': PLAIN_HREF,
});
const stackRaster = {
  role: 'raster', href: 'raster/405/{d}/{z}/{x}/{y}.png', media_type: 'image/png', channel: '405', title: 'Nuclei',
  is_default: true, image_size_px: [1024, 1024], max_zoom: 2, tile_size: 256,
};
const cellsEntry = { id: 'cells', 'mudm:type': 'polygon', 'mudm:color': '#44aaff', minzoom: 0, maxzoom: 4, 'mudm:feature_count': 40 };
const pointsEntry = { id: 'points', 'mudm:type': 'point', 'mudm:color': '#ff4444', minzoom: 2, maxzoom: 4, 'mudm:feature_count': 1200 };
const SCALES = { z: 0.1, qv: 0.1 };

function stackModel({ vectorAssets = [plainAsset, planesAsset()], scales = SCALES, zOrigin = 10, z = true } = {}) {
  const multiscale = {
    axes: [{ name: 'x' }, { name: 'y' }, ...(z ? [{ name: 'z' }] : [])],
    coordinateTransformations: [{ type: 'scale', scale: z ? [0.5, 0.5, 1.5] : [0.5, 0.5] }],
  };
  if (z) Object.assign(multiscale, { 'mudm:slice_count': 3, 'mudm:z_index_format': 'z{:03d}' });
  if (z && zOrigin != null) multiscale['mudm:z_origin_um'] = zOrigin;
  return {
    name: 'stack', 'mudm:um_per_px': 0.5, bounds: [0, 0, 512, 512], multiscale,
    vector_layers: [cellsEntry, scales ? { ...pointsEntry, 'mudm:tag_scales': scales } : pointsEntry],
    assets: [stackRaster, ...vectorAssets],
  };
}

// The same dataset as a metadata.json: `vectors` as without the per-plane source, `vectors_planes` beside it.
function stackMetadata() {
  return {
    name: 'stack', um_per_px: 0.5, bounds_um: [0, 0, 512, 512],
    depth: { slice_count: 3, z_index_format: 'z{:03d}', z_spacing_um: 1.5, z_origin_um: 10 },
    rasters: [{ id: '405', name: 'Nuclei', path: 'raster/405/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 1024], max_zoom: 2,
                tile_size: 256, is_default: true }],
    vectors: { path: PLAIN_HREF, layers: [
      { id: 'cells', name: 'cells', type: 'polygon', color: '#44aaff', min_zoom: 0, max_zoom: 4, feature_count: 40 },
      { id: 'points', name: 'points', type: 'point', color: '#ff4444', min_zoom: 2, max_zoom: 4, feature_count: 1200 },
    ] },
    vectors_planes: {
      path: PLANES_HREF, per_plane_of: 'vectors',
      layers: [{ id: 'points', name: 'points', type: 'point', color: '#ff4444', min_zoom: 2, max_zoom: 4,
                 feature_count: 1200, tag_scales: { z: 0.1, qv: 0.1 } }],
    },
  };
}

function readLogged(meta) {
  const warned = [];
  return Object.assign(readPlanes(meta, (text) => { warned.push(text); }), { warned });
}

test('the TileModel\'s per-plane asset is read as the metadata.json form\'s vectors_planes', () => {
  const meta = tileModelToMetadata(stackModel());
  assert.deepEqual(meta.vectors_planes, stackMetadata().vectors_planes);
  assert.equal(meta.vectors.path, PLAIN_HREF);
  assert.equal(meta.depth.z_origin_um, 10);
});

test('both descriptor forms give the page the same per-plane source, scales and depth', async () => {
  const fromModel = await loadFrom({ [TILEJSON]: found(stackModel()) });
  const fromMetadata = await loadFrom({ [METADATA]: found(stackMetadata()) });
  const a = readLogged(fromModel.vm.meta), b = readLogged(fromMetadata.vm.meta);
  assert.deepEqual(a.warned, []);
  assert.deepEqual(b.warned, []);
  assert.ok(a.planes);
  assert.deepEqual(a, b);
  assert.deepEqual(a.tagScales, { points: SCALES });
  assert.deepEqual(fromModel.vm.meta.vectors_planes, fromMetadata.vm.meta.vectors_planes);
  assert.deepEqual(fromModel.vm.meta.depth, fromMetadata.vm.meta.depth);   // z_origin_um kept in both
  assert.deepEqual(fromModel.vm.meta.vectors.path, fromMetadata.vm.meta.vectors.path);
  for (const k of ['layers', 'vectorPath', 'depth', 'zoomMax']) assert.deepEqual(fromModel.vm[k], fromMetadata.vm[k], k);
});

test('the plain source is the first vector asset without mudm:per_plane_of, wherever the per-plane one is listed', () => {
  const meta = tileModelToMetadata(stackModel({ vectorAssets: [planesAsset(), plainAsset] }));
  assert.equal(meta.vectors.path, PLAIN_HREF);
  assert.equal(meta.vectors_planes.path, PLANES_HREF);
  // a second per-plane asset is not read: the first one is the per-plane source
  const two = tileModelToMetadata(stackModel({
    vectorAssets: [plainAsset, planesAsset(), planesAsset(['cells'], 'other/{d}/{z}/{x}/{y}.pbf')],
  }));
  assert.equal(two.vectors_planes.path, PLANES_HREF);
  assert.deepEqual(two.vectors_planes.layers.map((l) => l.id), ['points']);
});

test('the per-plane layers are the vector_layers entries named in mudm:layers, with their zoom range and fields', () => {
  const meta = tileModelToMetadata(stackModel({ vectorAssets: [plainAsset, planesAsset(['points', 'cells'])] }));
  const byId = Object.fromEntries(meta.vectors.layers.map((l) => [l.id, l]));
  assert.deepEqual(meta.vectors_planes.layers, [byId.points, byId.cells]);
  assert.notEqual(meta.vectors_planes.layers[0], byId.points);   // a copy, not the plain entry itself
});

test('mudm:tag_scales reaches both the plain and the per-plane layer entry', () => {
  const meta = tileModelToMetadata(stackModel());
  assert.deepEqual(meta.vectors.layers.find((l) => l.id === 'points').tag_scales, SCALES);
  assert.deepEqual(meta.vectors_planes.layers[0].tag_scales, SCALES);
  assert.equal('tag_scales' in meta.vectors.layers.find((l) => l.id === 'cells'), false);
});

test('each ignored case of the TileModel form: one line that says why, and the dataset as without it', () => {
  const noD = readLogged(tileModelToMetadata(stackModel({ vectorAssets: [plainAsset, planesAsset(['points'], 'vp/{z}/{x}/{y}.pbf')] })));
  assert.equal(noD.planes, null);
  assert.deepEqual(noD.warned, ['vectors_planes is ignored: its path has no {d}']);
  const flat = readLogged(tileModelToMetadata(stackModel({ z: false })));
  assert.equal(flat.planes, null);
  assert.deepEqual(flat.warned, ['vectors_planes is ignored: the dataset has no depth']);
  const unknown = readLogged(tileModelToMetadata(stackModel({ vectorAssets: [plainAsset, planesAsset(['points', 'nuclei'])] })));
  assert.deepEqual(unknown.planes.layers.map((l) => l.id), ['points']);
  assert.deepEqual(unknown.warned, ['vectors_planes layer "nuclei" is ignored: vectors has no layer "nuclei"']);
  const scale = readLogged(tileModelToMetadata(stackModel({ scales: { z: 0.1, qv: 0 } })));
  assert.deepEqual(scale.tagScales, { points: { z: 0.1 } });
  // the bad scale is on the one entry both layers come from: said once
  assert.deepEqual(scale.warned, ['tag_scales "qv" of layer "points" is ignored: 0 is not a finite number above 0']);
});

test('z_origin_um is kept in what the descriptor gives, in both forms', async () => {
  assert.equal(tileModelToMetadata(stackModel({ vectorAssets: [plainAsset] })).depth.z_origin_um, 10);
  assert.equal((await loadFrom({ [METADATA]: found(stackMetadata()) })).vm.meta.depth.z_origin_um, 10);
  assert.equal('z_origin_um' in tileModelToMetadata(stackModel({ zOrigin: null })).depth, false);
});

// What the descriptor gives for a z-stack without a per-plane source, as literals (node's util.inspect of its
// results), so that a change in the plain form shows.
const BEFORE_STACK_META = {
  name: 'stack', platform: null, um_per_px: 0.5, bounds_um: [0, 0, 512, 512],
  vectors: {
    path: 'vectors/{z}/{x}/{y}.pbf',
    layers: [
      { id: 'cells', name: 'cells', type: 'polygon', color: '#44aaff', min_zoom: 0, max_zoom: 4, feature_count: 40 },
      { id: 'points', name: 'points', type: 'point', color: '#ff4444', min_zoom: 2, max_zoom: 4, feature_count: 1200 },
    ],
    feature_label: undefined, feature_label_plural: undefined,
  },
  rasters: [{
    id: 'Nuclei', name: 'Nuclei', channel: '405', path: 'raster/405/{d}/{z}/{x}/{y}.png', image_size_px: [1024, 1024],
    max_zoom: 2, tile_size: 256, is_default: true, description: undefined,
  }],
  raster_carriers: ['tiles'],
  depth: { slice_count: 3, z_index_format: 'z{:03d}', z_spacing_um: 1.5 },
};
const BEFORE_VIEW = (rasterChannel) => ({
  name: 'stack', platform: null, properties: null, umPerPx: 0.5, boundsUm: [0, 0, 512, 512], zoomMin: 0, zoomMax: 4,
  rasters: [{ channel: rasterChannel, pathTemplate: 'raster/405/{d}/{z}/{x}/{y}.png', imageSizePx: [1024, 1024], maxZoom: 2,
              tileSize: 256, isDefault: true }],
  vectorPath: 'vectors/{z}/{x}/{y}.pbf',
  layers: [
    { id: 'cells', type: 'polygon', color: '#44aaff', label: 'cells', minZoom: 0, maxZoom: 4, featureCount: 40 },
    { id: 'points', type: 'point', color: '#ff4444', label: 'points', minZoom: 2, maxZoom: 4, featureCount: 1200 },
  ],
  featureLabel: 'Gene', featureLabelPlural: 'genes',
  depth: { sliceCount: 3, zSpacingUm: 1.5, zIndexFormat: 'z{:03d}' },
  facets: null, geneListHref: 'gene_list.json', colormapHref: 'gene_colormap.json',
});

test('a dataset without vectors_planes gives exactly what it gave before, in both forms', async () => {
  const model = stackModel({ vectorAssets: [plainAsset], scales: null, zOrigin: null });
  assert.deepStrictEqual(tileModelToMetadata(model), BEFORE_STACK_META);
  const fromModel = await loadFrom({ [TILEJSON]: found(model) });
  assert.deepStrictEqual(fromModel.vm, { ...BEFORE_VIEW('405'), meta: { ...BEFORE_STACK_META, _source: 'tilejson' } });
  const metadata = stackMetadata();
  delete metadata.vectors_planes;
  delete metadata.depth.z_origin_um;
  const fromMetadata = await loadFrom({ [METADATA]: found(metadata) });
  assert.deepStrictEqual(fromMetadata.vm, { ...BEFORE_VIEW('Nuclei'), meta: { ...metadata, _source: 'metadata' } });
  // and the page reads no per-plane source from either, and says nothing
  for (const vm of [fromModel.vm, fromMetadata.vm]) {
    assert.deepEqual(readLogged(vm.meta), { planes: null, tagScales: {}, warned: [] });
  }
});
