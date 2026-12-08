import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  activeCarrier, channelsOf, dataMaxZoom, frameSizeFromBounds, hasTileRaster, loadDescriptor, metadataToViewModel,
  tileModelToMetadata,
} from './descriptor.js';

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
