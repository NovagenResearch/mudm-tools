import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { decompress } from './vendor/fzstd.mjs';
import { parseGroup, parseArray } from './ZarrVolume.js';
import { imageLevels, chunkRef } from './ZarrImage.js';
import { ChunkCache, openStore } from './ZarrStore.js';

// The fixture folder (stores written by the Python test) comes with MUDM_ZARR_FIXTURES.
const root = process.env.MUDM_ZARR_FIXTURES;
const skip = root ? false : 'MUDM_ZARR_FIXTURES is not set';
const info = root ? JSON.parse(fs.readFileSync(`${root}/stores.json`, 'utf8')) : {};
const json = path => JSON.parse(fs.readFileSync(path, 'utf8'));
const raw = (name, Type) => {
  const b = fs.readFileSync(`${root}/expected/${name}.raw`);
  return new Type(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

const HOST = 'http://host.test/';

/**
 * A fetch stand-in over the fixture folder. Honours Range (206; suffix ranges too), answers 404 for a
 * missing file, counts requests per `<path> <range>`. `opts` can be changed while a test runs:
 * ignoreRange, forbid (a path substring answered 403), delay (ms), reject (throw before any status).
 */
function host() {
  const state = { requests: [], ignoreRange: false, forbid: null, delay: 0, reject: false };
  const fetchLike = async (url, init = {}) => {
    const path = url.slice(HOST.length);
    const range = init.headers?.Range ?? null;
    state.requests.push(`${path} ${range ?? ''}`.trim());
    if (state.reject) throw new TypeError('network down');
    if (state.delay) {
      await new Promise((resolve, reject) => {
        const timer = setTimeout(resolve, state.delay);
        init.signal?.addEventListener('abort', () => {
          clearTimeout(timer);
          reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
        }, { once: true });
      });
    }
    if (init.signal?.aborted) throw Object.assign(new Error('aborted'), { name: 'AbortError' });
    if (state.forbid && path.includes(state.forbid)) return response(403, new Uint8Array(0));
    const file = `${root}/${path}`;
    if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) return response(404, new Uint8Array(0));
    const body = new Uint8Array(fs.readFileSync(file));
    if (!range || state.ignoreRange) return response(200, body);
    const m = /^bytes=(\d*)-(\d*)$/.exec(range);
    const start = m[1] === '' ? body.length - Number(m[2]) : Number(m[1]);
    const end = m[1] === '' ? body.length - 1 : Number(m[2]);
    return response(206, body.slice(start, end + 1));
  };
  state.fetch = fetchLike;
  state.count = (fragment) => state.requests.filter(r => r.includes(fragment)).length;
  return state;
}

function response(status, bytes) {
  return {
    status,
    ok: status >= 200 && status < 300,
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    json: async () => JSON.parse(new TextDecoder().decode(bytes)),
    text: async () => new TextDecoder().decode(bytes),
  };
}

/** Open a fixture store through a fresh host; returns the host, the logged lines, the cache and the store. */
async function open(name, { sliceCount = null, budget = 1 << 30, setup } = {}) {
  const h = host();
  setup?.(h);
  const lines = [];
  const cache = new ChunkCache(budget);
  const store = await openStore(`${HOST}${info[name].dir}`, info[name].assets[0], sliceCount,
    { fetch: h.fetch, zstd: decompress, cache, log: line => lines.push(line) });
  return { h, lines, cache, store };
}

/** The chunk (cy, cx) of a full plane (rows x columns) of `chunk` pixels per side, edge chunks padded with 0. */
function sliceOf(plane, columns, rows, side, cy, cx) {
  const out = new plane.constructor(side * side);
  for (let r = 0; r < side; r++) {
    const row = cy * side + r;
    if (row >= rows) break;
    for (let c = 0; c < side; c++) {
      const col = cx * side + c;
      if (col < columns) out[r * side + c] = plane[row * columns + col];
    }
  }
  return out;
}

const same = (a, b) => assert.ok(a.length === b.length && a.every((v, i) => v === b[i]), 'chunk values differ');

// --- open ---

test('openStore asks for the group and every level once; the table is imageLevels of the same JSON', { skip }, async () => {
  const { h, store } = await open('plain');
  const dir = `${root}/${info.plain.dir}`;
  const group = parseGroup(json(`${dir}/zarr.json`));
  const arrays = group.multiscale.datasets.map(d => parseArray(json(`${dir}/${d.path}/zarr.json`)));
  const a = info.plain.assets[0];
  const table = imageLevels(group, arrays, { imageSizePx: a.image_size_px, maxZoom: a.max_zoom });
  assert.deepEqual(store.table, table);
  assert.equal(h.requests.length, 1 + group.multiscale.datasets.length);
  assert.equal(h.count('/zarr.json'), 1 + group.multiscale.datasets.length);
  assert.equal(store.omero.length, 3);
  assert.equal(store.url, `${HOST}${info.plain.dir}`);
});

test('openStore passes each note of the table to log, once', { skip }, async () => {
  // foreign with level 1 at a factor of 3 (not a power of two): imageLevels skips it with a note
  const dir = `${root}/${info.foreign.dir}`;
  const group = json(`${dir}/zarr.json`);
  group.attributes.ome.multiscales[0].datasets[1].coordinateTransformations[0].scale = [1, 3, 3];
  const h = host();
  const fetchGroup = (url, init) => (url === `${HOST}${info.foreign.dir}/zarr.json`
    ? Promise.resolve(response(200, new TextEncoder().encode(JSON.stringify(group))))
    : h.fetch(url, init));
  const lines = [];
  const store = await openStore(`${HOST}${info.foreign.dir}`, info.foreign.assets[0], null,
    { fetch: fetchGroup, zstd: decompress, cache: new ChunkCache(1000), log: line => lines.push(line) });
  assert.deepEqual(store.table.notes, ['level 1 is skipped: its factor is not a power of two']);
  assert.deepEqual(lines, store.table.notes);
  // an untouched store has no notes and logs nothing
  assert.deepEqual((await open('foreign')).lines, []);
});

test('openStore rejects with the message of a refusal, unchanged', { skip }, async () => {
  await assert.rejects(open('v2'), /zarr\.json.*Zarr v3/);
  await assert.rejects(open('stack', { sliceCount: 5 }), /slices/);
  const h = host();
  await assert.rejects(
    openStore(`${HOST}nowhere/x.ome.zarr`, { image_size_px: [10, 10], max_zoom: 0 }, null,
      { fetch: h.fetch, zstd: decompress, cache: new ChunkCache(1000), log() {} }),
    /404/);
});

// --- chunks ---

test('a chunk of plain equals the stored values; one shard of 16 chunks costs one index and 16 chunk requests', { skip }, async () => {
  const { h, store } = await open('plain');
  const plane = raw('plain_c0', Uint16Array);
  const level = store.table.levels[3];
  assert.equal(level.path, '0');
  h.requests.length = 0;
  const asks = [];
  for (let cy = 0; cy < 4; cy++) for (let cx = 0; cx < 4; cx++) asks.push([cy, cx]);
  const got = await Promise.all(asks.map(([cy, cx]) => store.chunk(level, 0, 0, cy, cx)));
  asks.forEach(([cy, cx], i) => same(got[i], sliceOf(plane, 1300, 900, 64, cy, cx)));
  const index = h.requests.filter(r => /bytes=0-\d+$/.test(r) && r.startsWith(`${info.plain.dir}/0/c/0/0/0 `));
  assert.equal(index.length, 1, h.requests.join('\n'));
  assert.equal(h.requests.length, 17);
  // an edge chunk (stored whole) is right too
  same(await store.chunk(level, 0, 0, 14, 20), sliceOf(plane, 1300, 900, 64, 14, 20));
});

test('a chunk asked twice, also at once, is one request', { skip }, async () => {
  const { h, store } = await open('plain', { setup: s => { s.delay = 5; } });
  const level = store.table.levels[3];
  h.requests.length = 0;
  const [a, b] = await Promise.all([store.chunk(level, 1, 0, 2, 2), store.chunk(level, 1, 0, 2, 2)]);
  const c = await store.chunk(level, 1, 0, 2, 2);
  assert.equal(a, b);
  assert.equal(a, c);
  const ref = chunkRef(store.table, level, 1, 0, 2, 2);
  assert.equal(h.requests.length, 2, h.requests.join('\n'));   // the index and the chunk
  assert.ok(h.requests.every(r => r.startsWith(`${info.plain.dir}/${ref.file} `)));
});

test('the all-zero channel gives a chunk of zeros', { skip }, async () => {
  const { store } = await open('zero');
  const level = store.table.levels[0];
  const plane = raw('zero_a', Uint16Array);
  same(await store.chunk(level, 0, 0, 1, 1), sliceOf(plane, 200, 150, 64, 1, 1));
  const zeros = await store.chunk(level, 1, 0, 1, 1);
  // our writer leaves no holes: the chunk is stored and decodes to zeros
  assert.ok(zeros !== null);
  assert.ok(zeros.every(v => v === 0));
  assert.equal(zeros.length, 64 * 64);
});

test('on end the index comes by a suffix range and the chunks are right', { skip }, async () => {
  const { h, store } = await open('end');
  const level = store.table.levels[0];
  const plane = raw('end', Uint16Array);
  h.requests.length = 0;
  for (const [cy, cx] of [[0, 0], [1, 2], [4, 3], [2, 1]]) {
    same(await store.chunk(level, 0, 0, cy, cx), sliceOf(plane, 200, 300, 64, cy, cx));
  }
  assert.ok(h.requests.some(r => /bytes=-\d+$/.test(r)), h.requests.join('\n'));
});

test('on foreign a deleted chunk is null after one 404, never asked again', { skip }, async () => {
  const { h, store, cache, lines } = await open('foreign');
  const level = store.table.levels[4];
  const plane = raw('foreign0', Uint16Array);
  const columns = 1000;
  const present = await store.chunk(level, 0, 0, 0, 0);
  const frame = (cy, cx) => {
    const out = new Uint16Array(48 * 80);
    for (let r = 0; r < 48 && cy * 48 + r < 700; r++) {
      for (let c = 0; c < 80 && cx * 80 + c < columns; c++) out[r * 80 + c] = plane[(cy * 48 + r) * columns + cx * 80 + c];
    }
    return out;
  };
  same(present, frame(0, 0));
  h.requests.length = 0;
  assert.equal(await store.chunk(level, 0, 0, 1, 1), null);
  assert.equal(h.requests.length, 1);
  assert.equal(await store.peek(level, 0, 0, 1, 1), null);
  assert.equal(await store.chunk(level, 0, 0, 1, 1), null);
  assert.equal(h.requests.length, 1);
  assert.equal(cache.bytes >= 0, true);
  assert.deepEqual(lines, []);
});

test('a missing chunk is remembered even after the cache dropped its entry', { skip }, async () => {
  const { h, store } = await open('foreign', { budget: 0 });
  const level = store.table.levels[4];
  h.requests.length = 0;
  assert.equal(await store.chunk(level, 0, 0, 1, 1), null);
  assert.equal(await store.chunk(level, 0, 0, 1, 1), null);
  assert.equal(h.requests.length, 1);
});

test('a 403 on a chunk gives null and one log line per store', { skip }, async () => {
  const { store, lines } = await open('foreign', { setup: h => { h.forbid = '/0/c/0/'; } });
  const level = store.table.levels[4];
  assert.equal(await store.chunk(level, 0, 0, 0, 0), null);
  assert.equal(await store.chunk(level, 0, 0, 0, 1), null);
  assert.equal(lines.length, 1, lines.join('\n'));
});

test('a host that ignores Range still gives the right chunk, with one log line', { skip }, async () => {
  const { h, store, lines } = await open('plain', { setup: s => { s.ignoreRange = true; } });
  const plane = raw('plain_c0', Uint16Array);
  const level = store.table.levels[3];
  same(await store.chunk(level, 0, 0, 3, 3), sliceOf(plane, 1300, 900, 64, 3, 3));
  same(await store.chunk(level, 0, 0, 0, 1), sliceOf(plane, 1300, 900, 64, 0, 1));
  assert.equal(lines.length, 1, lines.join('\n'));
  assert.match(lines[0], /Range/);
  assert.ok(h.requests.length > 0);
  const end = await open('end', { setup: s => { s.ignoreRange = true; } });
  same(await end.store.chunk(end.store.table.levels[0], 0, 0, 1, 2), sliceOf(raw('end', Uint16Array), 200, 300, 64, 1, 2));
  assert.equal(end.lines.length, 1);
});

test('a suffix range longer than a file answered whole gives the whole file', { skip }, async () => {
  // As HTTP has it, a suffix longer than the file selects all of it. A shard index of `end` is four entries and a
  // checksum (68 bytes); this shard file is 64 bytes: four entries saying "not stored", without the checksum.
  const h = host();
  h.ignoreRange = true;
  const shard = `${HOST}${info.end.dir}/0/c/0/0/0`;
  const short = (url, init) => (url === shard
    ? Promise.resolve(response(200, new Uint8Array(64).fill(0xff)))
    : h.fetch(url, init));
  const lines = [];
  const store = await openStore(`${HOST}${info.end.dir}`, info.end.assets[0], null,
    { fetch: short, zstd: decompress, cache: new ChunkCache(1 << 20), log: line => lines.push(line) });
  assert.equal(await store.chunk(store.table.levels[0], 0, 0, 0, 0), null);   // read from all 64 bytes: not stored
  assert.equal(lines.length, 1, lines.join('\n'));
  assert.match(lines[0], /Range/);
});

test('gzip and stack (slice 2, channel 1) chunks equal the stored values', { skip }, async () => {
  const g = await open('gzip');
  const plane = raw('plain_c0', Uint16Array);
  const level = g.store.table.levels[3];
  same(await g.store.chunk(level, 0, 0, 5, 7), sliceOf(plane, 1300, 900, 64, 5, 7));
  const s = await open('stack', { sliceCount: 3 });
  const sl = s.store.table.levels[0];
  const cube = raw('stack_s2c1', Uint16Array);
  same(await s.store.chunk(sl, 1, 2, 0, 3), sliceOf(cube, 200, 150, 64, 0, 3));
  same(await s.store.chunk(sl, 1, 2, 2, 1), sliceOf(cube, 200, 150, 64, 2, 1));
});

test('a decoded chunk of the wrong length rejects', { skip }, async () => {
  const { store } = await open('foreign');
  const level = store.table.levels[4];
  const wrong = { ...level, meta: { ...level.meta, chunk: [1, 48, 40] } };
  await assert.rejects(store.chunk(wrong, 0, 0, 0, 0), /has \d+ bytes, expected \d+/);
});

// --- failures and aborts ---

test('a rejected fetch rejects the chunk and a retry asks again', { skip }, async () => {
  const { h, store } = await open('foreign');
  const level = store.table.levels[4];
  h.reject = true;
  h.requests.length = 0;
  await assert.rejects(store.chunk(level, 0, 0, 0, 0), /network down/);
  h.reject = false;
  const values = await store.chunk(level, 0, 0, 0, 0);
  assert.equal(values.length, 48 * 80);
  assert.equal(h.requests.length, 2);
});

test('an aborted request rejects with AbortError, caches nothing, and a later ask fetches', { skip }, async () => {
  const { h, store, cache } = await open('foreign', { setup: s => { s.delay = 30; } });
  const level = store.table.levels[4];
  const ctl = new AbortController();
  const asked = store.chunk(level, 0, 0, 0, 0, ctl.signal);
  setTimeout(() => ctl.abort(), 5);
  await assert.rejects(asked, e => e.name === 'AbortError');
  await new Promise(r => setTimeout(r, 60));
  assert.equal(cache.bytes, 0);
  assert.equal(store.peek(level, 0, 0, 0, 0), undefined);
  await assert.rejects(store.chunk(level, 0, 0, 0, 0, AbortSignal.abort()), e => e.name === 'AbortError');
  h.requests.length = 0;
  h.delay = 0;
  const values = await store.chunk(level, 0, 0, 0, 0);
  assert.equal(values.length, 48 * 80);
  assert.equal(h.requests.length, 1);
});

test('an aborted missing chunk is not remembered as fill', { skip }, async () => {
  const { h, store } = await open('foreign', { setup: s => { s.delay = 30; } });
  const level = store.table.levels[4];
  const ctl = new AbortController();
  const asked = store.chunk(level, 0, 0, 1, 1, ctl.signal);
  setTimeout(() => ctl.abort(), 5);
  await assert.rejects(asked, e => e.name === 'AbortError');
  await new Promise(r => setTimeout(r, 60));
  assert.equal(store.peek(level, 0, 0, 1, 1), undefined);
  h.requests.length = 0;
  h.delay = 0;
  assert.equal(await store.chunk(level, 0, 0, 1, 1), null);
  assert.equal(h.requests.length, 1);
});

test('two askers, one aborting: the other still gets the chunk; both aborting aborts the request', { skip }, async () => {
  const { h, store } = await open('foreign', { setup: s => { s.delay = 20; } });
  const level = store.table.levels[4];
  const one = new AbortController();
  h.requests.length = 0;
  const a = store.chunk(level, 0, 0, 0, 0, one.signal);
  const b = store.chunk(level, 0, 0, 0, 0);
  setTimeout(() => one.abort(), 3);
  await assert.rejects(a, e => e.name === 'AbortError');
  assert.equal((await b).length, 48 * 80);
  assert.equal(h.requests.length, 1);

  const x = new AbortController();
  const y = new AbortController();
  const p = store.chunk(level, 0, 0, 0, 1, x.signal);
  const q = store.chunk(level, 0, 0, 0, 1, y.signal);
  setTimeout(() => { x.abort(); y.abort(); }, 3);
  await assert.rejects(p, e => e.name === 'AbortError');
  await assert.rejects(q, e => e.name === 'AbortError');
  await new Promise(r => setTimeout(r, 40));
  assert.equal(store.peek(level, 0, 0, 0, 1), undefined);
});

test('a sharded chunk aborted while its index is on the way leaves the shard readable', { skip }, async () => {
  const { h, store } = await open('plain', { setup: s => { s.delay = 20; } });
  const level = store.table.levels[3];
  const ctl = new AbortController();
  const asked = store.chunk(level, 0, 0, 0, 0, ctl.signal);
  setTimeout(() => ctl.abort(), 5);
  await assert.rejects(asked, e => e.name === 'AbortError');
  h.delay = 0;
  const plane = raw('plain_c0', Uint16Array);
  same(await store.chunk(level, 0, 0, 0, 0), sliceOf(plane, 1300, 900, 64, 0, 0));
});

// --- the cache ---

test('ChunkCache holds the chunks used last and never exceeds its budget', () => {
  const cache = new ChunkCache(300);
  const mk = n => new Uint8Array(n);
  cache.set('a', mk(100), 100);
  cache.set('b', mk(100), 100);
  cache.set('c', mk(100), 100);
  assert.equal(cache.bytes, 300);
  assert.ok(cache.get('a'));          // a is now the most recently used
  cache.set('d', mk(100), 100);       // b goes
  assert.equal(cache.get('b'), undefined);
  assert.ok(cache.get('a') && cache.get('c') && cache.get('d'));
  assert.ok(cache.bytes <= 300);
  cache.set('big', mk(400), 400);     // larger than the budget: not kept
  assert.equal(cache.get('big'), undefined);
  assert.equal(cache.bytes, 300);
  cache.set('e', null, 0);            // fill costs nothing and is kept
  assert.equal(cache.get('e'), null);
  assert.equal(cache.bytes, 300);
  cache.set('a', mk(50), 50);         // replacing a key counts the new size only
  assert.equal(cache.bytes, 250);
});

test('with a budget of three chunks the store holds the three used last; peek says undefined for the evicted', { skip }, async () => {
  const { store, cache } = await open('foreign', { budget: 3 * 48 * 80 * 2 });
  const level = store.table.levels[4];
  const keys = [[0, 0], [0, 1], [0, 2], [0, 3]];
  const held = [];
  for (const [cy, cx] of keys) {
    held.push(await store.chunk(level, 0, 0, cy, cx));
    assert.ok(cache.bytes <= 3 * 48 * 80 * 2);
  }
  assert.equal(store.peek(level, 0, 0, 0, 0), undefined);
  for (let i = 1; i < 4; i++) assert.equal(store.peek(level, 0, 0, 0, i), held[i]);
  assert.equal(cache.bytes, 3 * 48 * 80 * 2);
});

test('cache keys include the store url, so two stores sharing a cache do not mix', { skip }, async () => {
  const h = host();
  const cache = new ChunkCache(1 << 30);
  const opts = { fetch: h.fetch, zstd: decompress, cache, log() {} };
  const one = await openStore(`${HOST}${info.plain.dir}`, info.plain.assets[0], null, opts);
  const two = await openStore(`${HOST}${info.gzip.dir}`, info.gzip.assets[0], null, opts);
  const a = await one.chunk(one.table.levels[3], 0, 0, 0, 0);
  assert.equal(two.peek(two.table.levels[3], 0, 0, 0, 0), undefined);
  const b = await two.chunk(two.table.levels[3], 0, 0, 0, 0);
  assert.notEqual(a, b);
  same(a, b);
});
