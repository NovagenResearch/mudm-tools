import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { decompress } from './vendor/fzstd.mjs';
import { decodeBytes } from './ZarrDecode.js';
import { parseGroup, parseArray, parseShardIndex, shardIndexLength } from './ZarrVolume.js';
import {
  imageLevels, levelFor, tilePieces, chunkRef, typedChunk, displayWindow, windowRange, makeShade, shadeValue, paintTile, pixelRef,
} from './ZarrImage.js';

// The fixture folder (stores written by the Python test) comes with MUDM_ZARR_FIXTURES.
const root = process.env.MUDM_ZARR_FIXTURES;
const skip = root ? false : 'MUDM_ZARR_FIXTURES is not set';
const info = root ? JSON.parse(fs.readFileSync(`${root}/stores.json`, 'utf8')) : {};
const expected = name => JSON.parse(fs.readFileSync(`${root}/expected/${name}.json`, 'utf8'));
const json = path => JSON.parse(fs.readFileSync(path, 'utf8'));

/** A store's group, arrays (finest first) and level table. */
function open(name, { sliceCount } = {}) {
  const dir = `${root}/${info[name].dir}`;
  const group = parseGroup(json(`${dir}/zarr.json`));
  const arrays = group.multiscale.datasets.map(d => parseArray(json(`${dir}/${d.path}/zarr.json`), `level ${d.path}`));
  const asset = info[name].assets[0];
  const table = imageLevels(group, arrays, { imageSizePx: asset.image_size_px, maxZoom: asset.max_zoom, sliceCount });
  return { dir, group, arrays, asset, table };
}

/** A chunk's typed values read from the store's files, or null for a chunk or shard that is not there. */
async function readChunk(store, level, channel, slice, cy, cx) {
  const ref = chunkRef(store.table, level, channel, slice, cy, cx);
  const file = `${store.dir}/${ref.file}`;
  if (!fs.existsSync(file)) return null;
  const bytes = new Uint8Array(fs.readFileSync(file));
  let stored = bytes;
  if (ref.entry !== null) {
    const n = level.meta.indexLocation === 'start' ? 0 : bytes.length - shardIndexLength(level.meta, ref.entries);
    const index = level.meta.indexLocation === 'start' ? bytes.subarray(0, shardIndexLength(level.meta, ref.entries)) : bytes.subarray(n);
    const { offset, length } = parseShardIndex(index, ref.entries)[ref.entry];
    if (length === 0) return null;
    stored = bytes.subarray(offset, offset + length);
  }
  const decoded = await decodeBytes(stored, level.meta.compressor, decompress);
  assert.equal(decoded.length, ref.bytes);
  return typedChunk(decoded, level.meta);
}

/** The pieces of a tile, each with its chunk's values (null for a hole), row length and fill value. */
async function loadPieces(store, level, enlarge, x, y, tile, channel = 0, slice = 0) {
  const pieces = tilePieces(level, enlarge, x, y, tile);
  for (const p of pieces) {
    p.data = await readChunk(store, level, channel, slice, p.cy, p.cx);
    p.width = chunkRef(store.table, level, channel, slice, p.cy, p.cx).width;
    p.fill = level.meta.fillValue;
  }
  return pieces;
}

// --- the parser's compressor ---

test('parseArray names the compressor of a store', { skip }, () => {
  const plain = open('plain').arrays[0];
  assert.equal(plain.compressor, 'blosc');
  assert.equal(plain.gzip, false);
  assert.deepEqual(plain.chunk.slice(-2), [64, 64]);
  assert.deepEqual(plain.shard.slice(-2), [256, 256]);
  assert.equal(plain.indexLocation, 'start');
  const gzip = open('gzip').arrays[0];
  assert.equal(gzip.compressor, 'gzip');
  assert.equal(gzip.gzip, true);
  const foreign = open('foreign').arrays[0];
  assert.equal(foreign.compressor, 'zstd');
  assert.equal(foreign.shard, null);
});

const arrayJson = codecs => ({
  zarr_format: 3, node_type: 'array', shape: [64, 64], data_type: 'uint16',
  chunk_grid: { name: 'regular', configuration: { chunk_shape: [64, 64] } },
  chunk_key_encoding: { name: 'default', configuration: { separator: '/' } },
  fill_value: 0, codecs,
});
const bytesCodec = { name: 'bytes', configuration: { endian: 'little' } };

test('parseArray: no compressor, a bit-shuffled blosc, two compressors, another codec', () => {
  assert.equal(parseArray(arrayJson([bytesCodec])).compressor, null);
  assert.equal(parseArray(arrayJson([bytesCodec, { name: 'zstd', configuration: { level: 3 } }])).compressor, 'zstd');
  assert.throws(() => parseArray(arrayJson([bytesCodec, { name: 'blosc', configuration: { cname: 'zstd', shuffle: 'bitshuffle' } }])),
    /^Error: unsupported Zarr codec: blosc \(bitshuffle\)$/);
  assert.throws(() => parseArray(arrayJson([bytesCodec, { name: 'blosc', configuration: { cname: 'zstd' } }, { name: 'gzip', configuration: { level: 1 } }])),
    /^Error: unsupported Zarr codec: gzip$/);
  assert.throws(() => parseArray(arrayJson([bytesCodec, { name: 'bz2' }])), /^Error: unsupported Zarr codec: bz2$/);
  const sharded = arrayJson([{ name: 'sharding_indexed', configuration: { chunk_shape: [32, 32], codecs: [bytesCodec, { name: 'zstd' }, { name: 'gzip' }] } }]);
  assert.throws(() => parseArray(sharded), /^Error: unsupported Zarr codec: gzip$/);
});

test('parseArray: blosc with zstd, lz4 or lz4hc inside parses; another compressor inside is refused', () => {
  const blosc = cname => ({ name: 'blosc', configuration: { cname, clevel: 5, shuffle: 'shuffle', typesize: 2, blocksize: 0 } });
  const sharded = codec => arrayJson([{ name: 'sharding_indexed', configuration: { chunk_shape: [32, 32], codecs: [bytesCodec, codec] } }]);
  for (const cname of ['zstd', 'lz4', 'lz4hc']) {
    assert.equal(parseArray(arrayJson([bytesCodec, blosc(cname)])).compressor, 'blosc', cname);
    assert.equal(parseArray(sharded(blosc(cname))).compressor, 'blosc', `${cname} in a shard`);
  }
  for (const cname of ['zlib', 'blosclz', 'snappy']) {
    const refused = new RegExp(`^Error: unsupported Zarr codec: blosc \\(${cname}\\)$`);
    assert.throws(() => parseArray(arrayJson([bytesCodec, blosc(cname)])), refused);
    assert.throws(() => parseArray(sharded(blosc(cname))), refused);
  }
  // blosc's metadata must name what is inside; without it the store is refused too
  assert.throws(() => parseArray(arrayJson([bytesCodec, { name: 'blosc', configuration: { shuffle: 'shuffle' } }])),
    /^Error: unsupported Zarr codec: blosc \(/);
});

test('a Zarr v2 group is refused by the shared parser', { skip }, () => {
  assert.throws(() => parseGroup({ zarr_format: 2 }), /Zarr v2 is not supported/);
});

// --- levels ---

test('imageLevels: the store of a plain image', { skip }, () => {
  const { table, asset } = open('plain');
  assert.equal(asset.max_zoom, 3);
  const sizes = [[163, 113], [325, 225], [650, 450], [1300, 900]];
  sizes.forEach(([w, h], zoom) => {
    assert.deepEqual([table.levels[zoom].width, table.levels[zoom].height], [w, h], `zoom ${zoom}`);
    assert.equal(table.levels[zoom].zoom, zoom);
    assert.equal(table.levels[zoom].factor, 2 ** (3 - zoom));
    assert.equal(table.levels[zoom].path, String(3 - zoom));
  });
  assert.equal(table.levels.length, 4);   // the store's two still coarser levels are absent
  assert.equal(table.minZoom, 0);
  assert.equal(table.maxZoom, 3);
  assert.equal(table.channelAxis, 0);
  assert.equal(table.sliceAxis, null);
  assert.equal(table.channelCount, 3);
  assert.equal(table.dtype, 'uint16');
  assert.deepEqual(table.notes, []);
  assert.deepEqual(expected('plain').shapes.slice(0, 4).map(s => [s[2], s[1]]).reverse(), sizes);
});

test('imageLevels: a stack has a slice axis, a rgb image three uint8 channels', { skip }, () => {
  const stack = open('stack', { sliceCount: 3 }).table;
  assert.equal(stack.sliceAxis, 1);
  assert.equal(stack.sliceCount, 3);
  assert.equal(stack.channelAxis, 0);
  assert.equal(stack.channelCount, 2);
  const rgb = open('rgb').table;
  assert.equal(rgb.dtype, 'uint8');
  assert.equal(rgb.channelCount, 3);
});

test('imageLevels: a foreign store with factor-4 steps has levels at every second zoom', { skip }, () => {
  const { table } = open('foreign');
  assert.deepEqual(Array.from(table.levels, (l, z) => (l ? z : null)).filter(z => z !== null), [0, 2, 4]);
  assert.equal(table.levels[3], undefined);
  assert.deepEqual([table.levels[4].width, table.levels[2].width, table.levels[0].width], [1000, 250, 63]);
  assert.equal(table.minZoom, 0);
  assert.equal(table.levels[2].factor, 4);
  const gap = levelFor(table, 3);
  assert.equal(gap.level.zoom, 2);
  assert.equal(gap.enlarge, 2);
  assert.deepEqual([levelFor(table, 4).level.zoom, levelFor(table, 4).enlarge], [4, 1]);
  assert.deepEqual([levelFor(table, 1).level.zoom, levelFor(table, 1).enlarge], [0, 2]);
  assert.deepEqual([levelFor(table, 5).level.zoom, levelFor(table, 5).enlarge], [4, 2]);
  assert.deepEqual([levelFor(table, 0).level.zoom, levelFor(table, 0).enlarge], [0, 1]);
});

test('imageLevels: the descriptor must agree with the store', { skip }, () => {
  const { group, arrays } = open('plain');
  assert.throws(() => imageLevels(group, arrays, { imageSizePx: [1301, 900], maxZoom: 3 }),
    /^Error: the store is 1300 x 900 pixels, the descriptor says 1301 x 900$/);
  const stack = open('stack', { sliceCount: 3 });
  assert.throws(() => imageLevels(stack.group, stack.arrays, { imageSizePx: [200, 150], maxZoom: 0, sliceCount: 4 }),
    /^Error: the store has 3 slices, the descriptor says 4$/);
});

const handArray = (shape, chunk = [1, 64, 64]) => ({
  shape, chunk, shard: null, dtype: 'uint8', endian: 'little', gzip: false, compressor: null, indexLocation: null,
  indexCrc: false, indexEndian: null, separator: '/', fillValue: 0,
});
const handGroup = (axes, scales) => ({
  multiscale: { axes, datasets: scales.map((scale, i) => ({ path: String(i), scale, translation: scale.map(() => 0) })) },
  channels: null, rangesPath: null,
});
const cyx = [{ name: 'c', type: 'channel' }, { name: 'y', type: 'space' }, { name: 'x', type: 'space' }];

test('imageLevels: a level whose factors differ is skipped with a note; so are other levels it cannot use', () => {
  const group = handGroup(cyx, [[1, 1, 1], [1, 2, 4], [1, 3, 3], [1, 2, 2]]);
  const arrays = [handArray([1, 100, 100]), handArray([1, 50, 25]), handArray([1, 33, 33]), handArray([1, 50, 50])];
  const table = imageLevels(group, arrays, { imageSizePx: [100, 100], maxZoom: 3 });
  assert.deepEqual(Array.from(table.levels, l => l?.path), [undefined, undefined, '3', '0']);
  assert.equal(table.notes.length, 2);
  assert.match(table.notes[0], /^level 1 is skipped: /);
  assert.match(table.notes[1], /^level 2 is skipped: /);
});

test('imageLevels: a stack whose slice axis is reduced skips that level', () => {
  const axes = [cyx[0], { name: 'z', type: 'space' }, cyx[1], cyx[2]];
  const group = handGroup(axes, [[1, 1, 1, 1], [1, 2, 2, 2], [1, 1, 2, 2]]);
  const arrays = [handArray([1, 4, 100, 100], [1, 1, 64, 64]), handArray([1, 2, 50, 50], [1, 1, 64, 64]), handArray([1, 4, 50, 50], [1, 1, 64, 64])];
  const table = imageLevels(group, arrays, { imageSizePx: [100, 100], maxZoom: 2, sliceCount: 4 });
  assert.deepEqual(Array.from(table.levels, l => l?.path), [undefined, '2', '0']);
  assert.equal(table.sliceAxis, 1);
  assert.match(table.notes[0], /^level 1 is skipped: /);
});

test('imageLevels: axes by type and name, never by position', () => {
  const swapped = [cyx[0], { name: 'x', type: 'space' }, { name: 'y', type: 'space' }];
  assert.throws(() => imageLevels(handGroup(swapped, [[1, 1, 1]]), [handArray([1, 100, 100])], { imageSizePx: [100, 100], maxZoom: 0 }),
    /unsupported axes/);
  const six = [{ name: 't', type: 'time' }, cyx[0], { name: 'z', type: 'space' }, { name: 'w', type: 'space' }, cyx[1], cyx[2]];
  assert.throws(() => imageLevels(handGroup(six, [[1, 1, 1, 1, 1, 1]]), [handArray([1, 1, 1, 1, 100, 100], [1, 1, 1, 1, 64, 64])],
    { imageSizePx: [100, 100], maxZoom: 0 }), /unsupported axes/);
  const plane = imageLevels(handGroup(cyx.slice(1), [[1, 1]]), [handArray([100, 100], [64, 64])], { imageSizePx: [100, 100], maxZoom: 0 });
  assert.equal(plane.channelAxis, null);
  assert.equal(plane.channelCount, 1);
  const five = [{ name: 't', type: 'time' }, cyx[0], { name: 'z', type: 'space' }, cyx[1], cyx[2]];
  const withTime = imageLevels(handGroup(five, [[1, 1, 1, 1, 1]]), [handArray([1, 2, 1, 100, 100], [1, 1, 1, 64, 64])], { imageSizePx: [100, 100], maxZoom: 0 });
  assert.equal(withTime.channelAxis, 1);
  assert.equal(withTime.sliceAxis, null);   // a slice axis of size 1 is dropped
  assert.equal(withTime.channelCount, 2);
});

// --- geometry ---

const area = pieces => pieces.reduce((n, p) => n + p.w * p.h, 0);

test('tilePieces: whole chunks, an edge remainder and a tile outside the image', { skip }, () => {
  const { table } = open('plain');
  const level = table.levels[3];
  assert.deepEqual(tilePieces(level, 1, 0, 0, 64), [{ cy: 0, cx: 0, sx: 0, sy: 0, w: 64, h: 64, dx: 0, dy: 0 }]);
  const last = tilePieces(level, 1, 20, 0, 64);
  assert.deepEqual(last, [{ cy: 0, cx: 20, sx: 0, sy: 0, w: 20, h: 64, dx: 0, dy: 0 }]);   // 1300 - 20 * 64
  assert.equal(area(tilePieces(level, 1, 20, 14, 64)), 20 * 4);
  assert.deepEqual(tilePieces(level, 1, 30, 30, 64), []);
  assert.deepEqual(tilePieces(level, 1, 21, 0, 64), []);
  const four = tilePieces(level, 1, 1, 1, 128).map(p => [p.cy, p.cx, p.dx, p.dy, p.w, p.h]).sort();
  assert.deepEqual(four, [[2, 2, 0, 0, 64, 64], [2, 3, 64, 0, 64, 64], [3, 2, 0, 64, 64, 64], [3, 3, 64, 64, 64, 64]]);
});

/** Marks the destination squares the pieces cover (after enlarge); returns the count of squares covered more than once. */
function coverage(pieces, tile, enlarge) {
  const seen = new Uint8Array(tile * tile);
  let twice = 0;
  for (const p of pieces) {
    for (let r = 0; r < p.h * enlarge; r++) {
      for (let c = 0; c < p.w * enlarge; c++) {
        const at = (p.dy + r) * tile + p.dx + c;
        if (seen[at]++) twice++;
      }
    }
  }
  return { covered: seen.reduce((n, v) => n + (v ? 1 : 0), 0), twice };
}

test('tilePieces: chunks of 48 x 80 tile a square without gap or overlap', { skip }, () => {
  const { table } = open('foreign');
  const level = table.levels[4];
  for (const [x, y] of [[0, 0], [1, 1], [2, 3], [15, 10]]) {
    const pieces = tilePieces(level, 1, x, y, 64);
    const w = Math.min(64, 1000 - x * 64), h = Math.min(64, 700 - y * 64);
    assert.equal(area(pieces), w * h, `tile ${x},${y}`);
    assert.deepEqual(coverage(pieces, 64, 1), { covered: w * h, twice: 0 });
    for (const p of pieces) {
      assert.ok(p.sx >= 0 && p.sy >= 0 && p.sx + p.w <= 80 && p.sy + p.h <= 48);
      assert.equal(p.cx * 80 + p.sx - x * 64, p.dx);
      assert.equal(p.cy * 48 + p.sy - y * 64, p.dy);
    }
  }
});

test('tilePieces: enlarged by two, the source rectangle is half the tile', { skip }, () => {
  const { table } = open('foreign');
  const level = table.levels[2];   // 250 x 175
  const pieces = tilePieces(level, 2, 1, 1, 64);   // level columns 32..64, rows 32..64
  assert.equal(area(pieces), 32 * 32);
  assert.deepEqual(coverage(pieces, 64, 2), { covered: 64 * 64, twice: 0 });
  const edge = tilePieces(level, 2, 3, 2, 64);   // level columns 96..128 (of 250), rows 64..96 (of 175)
  assert.equal(area(edge), 32 * 32);
  const corner = tilePieces(level, 2, 7, 5, 64);   // columns 224..250, rows 160..175
  assert.equal(area(corner), 26 * 15);
  assert.deepEqual(coverage(corner, 64, 2), { covered: 52 * 30, twice: 0 });
});

test('chunkRef: a shard, a slice in the key, an unsharded chunk', { skip }, () => {
  const plain = open('plain');
  const level = plain.table.levels[3];
  assert.deepEqual(chunkRef(plain.table, level, 0, 0, 1, 5), { file: '0/c/0/0/1', entry: 1 * 4 + 1, entries: 16, bytes: 64 * 64 * 2, width: 64 });
  assert.deepEqual(chunkRef(plain.table, level, 2, 0, 0, 0), { file: '0/c/2/0/0', entry: 0, entries: 16, bytes: 64 * 64 * 2, width: 64 });
  assert.equal(chunkRef(plain.table, level, 1, 0, 14, 20).file, '0/c/1/3/5');
  const stack = open('stack', { sliceCount: 3 });
  const ref = chunkRef(stack.table, stack.table.levels[0], 1, 2, 2, 3);
  assert.equal(ref.file, '0/c/1/2/0/0');   // channel 1, slice 2, shard (0, 0): the shard is 192 x 256
  assert.equal(ref.entries, 12);
  assert.equal(ref.entry, 2 * 4 + 3);
  const foreign = open('foreign');
  assert.deepEqual(chunkRef(foreign.table, foreign.table.levels[4], 0, 0, 1, 1), { file: '0/c/0/1/1', entry: null, entries: null, bytes: 48 * 80 * 2, width: 80 });
});

test('typedChunk: little and big endian, signed, and bytes that do not start at an aligned offset', () => {
  const little = typedChunk(Uint8Array.from([1, 0, 255, 255]), { dtype: 'int16', endian: 'little' });
  assert.deepEqual([...little], [1, -1]);
  const big = typedChunk(Uint8Array.from([0, 1, 1, 0]), { dtype: 'uint16', endian: 'big' });
  assert.deepEqual([...big], [1, 256]);
  const shifted = new Uint8Array(9).subarray(1);
  new DataView(shifted.buffer, shifted.byteOffset).setFloat32(0, 1.5, true);
  assert.equal(typedChunk(shifted.subarray(0, 4), { dtype: 'float32', endian: 'little' })[0], 1.5);
  assert.ok(typedChunk(Uint8Array.from([200]), { dtype: 'uint8', endian: 'little' }) instanceof Uint8Array);
  assert.ok(typedChunk(Uint8Array.from([200]), { dtype: 'int8', endian: 'little' }) instanceof Int8Array);
});

test('pixelRef: the chunk and offset hold the stored value at the finest and at coarser levels', { skip }, async () => {
  const store = open('plain');
  for (const { zoom, channel, col, row, value } of expected('plain').pixels) {
    const level = levelFor(store.table, zoom).level;
    const { cy, cx, offset } = pixelRef(level, col, row);
    const chunk = await readChunk(store, level, channel, 0, cy, cx);
    assert.equal(chunk[offset], value, `zoom ${zoom} pixel ${col},${row}`);
  }
});

test('pixelRef: a shard whose index ends the file, and a foreign store without shards', { skip }, async () => {
  const end = open('end');
  const rawEnd = new Uint16Array(new Uint8Array(fs.readFileSync(`${root}/expected/end.raw`)).buffer);
  assert.equal(end.arrays[0].indexLocation, 'end');
  for (const [col, row] of [[0, 0], [199, 299], [130, 70], [64, 128]]) {
    const { cy, cx, offset } = pixelRef(end.table.levels[0], col, row);
    assert.equal((await readChunk(end, end.table.levels[0], 0, 0, cy, cx))[offset], rawEnd[row * 200 + col], `${col},${row}`);
  }
  const foreign = open('foreign');
  const level = foreign.table.levels[2];
  const rawLevel = new Uint16Array(new Uint8Array(fs.readFileSync(`${root}/expected/foreign1.raw`)).buffer);
  for (const [col, row] of [[0, 0], [999, 699], [403, 211]]) {
    const { cy, cx, offset } = pixelRef(level, col, row);
    const chunk = await readChunk(foreign, level, 0, 0, cy, cx);
    assert.equal(chunk[offset], rawLevel[Math.floor(row / 4) * 250 + Math.floor(col / 4)], `${col},${row}`);
  }
});

// --- shading ---

test('displayWindow: uint8 ignores the asset window, other types take it', () => {
  assert.deepEqual(displayWindow({ 'mudm:window': [100, 3000] }, undefined, 'uint8'), [0, 255]);
  assert.deepEqual(displayWindow({ 'mudm:window': [100, 3000] }, undefined, 'uint16'), [100, 3000]);
  assert.deepEqual(displayWindow({}, { window: { start: 5, end: 50 } }, 'uint16'), [5, 50]);
  assert.deepEqual(displayWindow({}, undefined, 'int16'), [-32768, 32767]);
});

test('windowRange: the omero min and max when both are finite, else the type range', () => {
  assert.deepEqual(windowRange({ window: { min: 0, max: 4095, start: 1, end: 2 } }, 'uint16'), [0, 4095]);
  assert.deepEqual(windowRange({ window: { min: 0, start: 1, end: 2 } }, 'uint16'), [0, 65535]);
  assert.deepEqual(windowRange(undefined, 'int16'), [-32768, 32767]);
  assert.deepEqual(windowRange({ window: { start: 0.25, end: 0.75 } }, 'float32'), [0.25, 0.75]);
  assert.deepEqual(windowRange({ window: { min: 0.1, max: 0.9, start: 0.25, end: 0.75 } }, 'float32'), [0.1, 0.9]);
  assert.deepEqual(windowRange(undefined, 'float32'), [0, 1]);
});

test('makeShade: the window mapping rounds half up and clamps', () => {
  const shade = makeShade('uint16', [100, 300]);
  assert.equal(shade.table.length, 65536);
  assert.deepEqual([100, 200, 300, 301, 0, 65535].map(v => shadeValue(shade, v)), [0, 128, 255, 255, 0, 255]);
  const flat = makeShade('uint16', [5, 5]);
  assert.deepEqual([4, 5, 6].map(v => shadeValue(flat, v)), [0, 0, 255]);
  const signed = makeShade('int16', [-100, 100]);
  assert.equal(signed.bias, 32768);
  assert.deepEqual([-32768, -100, 0, 100, 32767].map(v => shadeValue(signed, v)), [0, 0, 128, 255, 255]);
  assert.equal(makeShade('int8', [-128, 127]).bias, 128);
  const bytes = makeShade('uint8', [0, 255]);
  assert.equal(bytes.table.length, 256);
  assert.deepEqual([0, 1, 200, 255].map(v => shadeValue(bytes, v)), [0, 1, 200, 255]);
  const float = makeShade('float32', [0, 1]);
  assert.equal(float.table, null);
  assert.deepEqual(float.window, [0, 1]);
  assert.deepEqual([0, 0.5, 1, 2, -1, NaN].map(v => shadeValue(float, v)), [0, 128, 255, 255, 0, 0]);
  assert.equal(shadeValue(makeShade('float32', [3, 3]), 4), 255);
});

test('paintTile: grey in R, G and B, alpha 255 inside the image and 0 outside, nearest neighbour when enlarged', () => {
  const shade = makeShade('uint8', [0, 255]);
  const rgba = new Uint8ClampedArray(8 * 8 * 4).fill(9);
  const piece = { cy: 0, cx: 0, sx: 0, sy: 0, w: 2, h: 2, dx: 0, dy: 0, data: Uint8Array.from([10, 20, 30, 40]), width: 2, fill: 0 };
  paintTile(rgba, 8, [piece], 2, shade);
  const at = (c, r) => [...rgba.subarray((r * 8 + c) * 4, (r * 8 + c) * 4 + 4)];
  assert.deepEqual(at(0, 0), [10, 10, 10, 255]);
  assert.deepEqual(at(1, 1), [10, 10, 10, 255]);
  assert.deepEqual(at(2, 0), [20, 20, 20, 255]);
  assert.deepEqual(at(3, 3), [40, 40, 40, 255]);
  assert.deepEqual(at(4, 0), [0, 0, 0, 0]);
  assert.deepEqual(at(7, 7), [0, 0, 0, 0]);
  const hole = { ...piece, data: null, fill: 7, dx: 4 };
  paintTile(rgba, 8, [hole], 2, shade);
  assert.deepEqual(at(5, 1), [7, 7, 7, 255]);
  assert.deepEqual(at(0, 0), [0, 0, 0, 0]);   // painted afresh: the first piece is gone
});

test('paintTile: the tiles of a plain image equal the grey bytes computed in Python', { skip }, async () => {
  const store = open('plain');
  let checked = 0;
  for (const t of expected('plain').tiles) {
    const level = store.table.levels[t.zoom];
    const pieces = await loadPieces(store, level, 1, t.x, t.y, t.tile, t.channel);
    const shade = makeShade('uint16', displayWindow(info.plain.assets[t.channel], store.group.channels[t.channel], 'uint16'));
    const rgba = new Uint8ClampedArray(t.tile * t.tile * 4);
    paintTile(rgba, t.tile, pieces, 1, shade);
    for (let r = 0; r < t.tile; r++) {
      for (let c = 0; c < t.tile; c++) {
        const px = rgba.subarray((r * t.tile + c) * 4, (r * t.tile + c) * 4 + 4);
        if (r < t.h && c < t.w) {
          assert.deepEqual([...px], [t.grey[r * t.w + c], t.grey[r * t.w + c], t.grey[r * t.w + c], 255], `tile ${t.zoom}/${t.x}/${t.y}@${t.tile} channel ${t.channel} at ${c},${r}`);
        } else {
          assert.equal(px[3], 0, `outside the image at ${c},${r}`);
        }
      }
    }
    // the stored values are the chunks' values
    for (const p of pieces) {
      for (let j = 0; j < p.h; j++) for (let i = 0; i < p.w; i++) {
        assert.equal(p.data[(p.sy + j) * p.width + p.sx + i], t.values[(p.dy + j) * t.w + p.dx + i]);
      }
    }
    checked++;
  }
  assert.equal(checked, expected('plain').tiles.length);
});

test('paintTile: a float image paints its NaN block black', { skip }, async () => {
  const store = open('float');
  const e = expected('float');
  const shade = makeShade('float32', e.window);
  for (const t of e.tile) {
    const level = store.table.levels[t.zoom];
    const pieces = await loadPieces(store, level, 1, t.x, t.y, t.tile);
    const rgba = new Uint8ClampedArray(t.tile * t.tile * 4);
    paintTile(rgba, t.tile, pieces, 1, shade);
    for (let r = 0; r < t.h; r++) for (let c = 0; c < t.w; c++) {
      assert.equal(rgba[(r * t.tile + c) * 4], t.grey[r * t.w + c], `${t.x},${t.y} at ${c},${r}`);
      assert.equal(rgba[(r * t.tile + c) * 4 + 3], 255);
    }
  }
  // the block of NaN (rows 100..159, columns 200..299) inside tile (3, 1): black, opaque
  const pieces = await loadPieces(store, store.table.levels[2], 1, 3, 1, 64);
  const rgba = new Uint8ClampedArray(64 * 64 * 4);
  paintTile(rgba, 64, pieces, 1, shade);
  const nan = ((110 - 64) * 64 + (210 - 192)) * 4;
  assert.deepEqual([...rgba.subarray(nan, nan + 4)], [0, 0, 0, 255]);
  const aside = ((70 - 64) * 64 + (195 - 192)) * 4;
  assert.ok(rgba[aside] > 0);
});

test('paintTile: a chunk file that is missing is drawn as the fill value, nothing throws', { skip }, async () => {
  const store = open('foreign');
  const level = store.table.levels[4];
  const rawLevel = new Uint16Array(new Uint8Array(fs.readFileSync(`${root}/expected/foreign0.raw`)).buffer);
  const shade = makeShade('uint16', [0, 65535]);
  const grey = v => Math.max(0, Math.min(255, Math.round(v / 65535 * 255)));
  for (const [x, y] of [[1, 1], [1, 0], [0, 0]]) {
    const pieces = await loadPieces(store, level, 1, x, y, 64);
    if (x === 1 && y === 1) assert.ok(pieces.some(p => p.data === null), 'the deleted chunk (row 1, column 1) lies under this tile');
    const rgba = new Uint8ClampedArray(64 * 64 * 4);
    paintTile(rgba, 64, pieces, 1, shade);
    for (let r = 0; r < 64; r++) for (let c = 0; c < 64; c++) {
      assert.equal(rgba[(r * 64 + c) * 4], grey(rawLevel[(y * 64 + r) * 1000 + x * 64 + c]), `${x},${y} at ${c},${r}`);
    }
  }
});
