// JavaScriptCore harness for the OME-Zarr store path of the 3D viewer's volume layer.
//
// Usage: jsc zarr_harness.js -- <viewer js folder> <fixture folder>
//
// Loads ZarrVolume.js and VolumeLayer.js as they are, with stand-ins for what a browser provides: a minimal
// `three` (Data3DTexture, Matrix4, Box3, Vector3), `fetch` over the fixture folder (HTTP byte ranges, suffix
// ranges included; a missing file answers 404; a switch makes it ignore Range like a server without range
// support; another answers 403 for the files under a prefix), `URL` and `location`. The fixtures (written by
// tests/test_viewer3d_zarr_jsc.py) are uncompressed, blosc or zstd, so no DecompressionStream is needed: the
// decoder (ZarrDecode.js) and the zstd reader (vendor/fzstd.mjs) are loaded as they are. Prints one `PASS <name>` or `FAIL <name> :: <detail>` line per check.

const [jsDir, fx] = arguments;
const ORIGIN = 'http://h/';
const results = [];
const check = (name, ok, detail = '') => results.push(ok ? `PASS ${name}` : `FAIL ${name}${detail ? ' :: ' + detail : ''}`);

// --- Browser stand-ins ---

const logs = [];
globalThis.console = {
    info: (...a) => logs.push(a.join(' ')),
    log: (...a) => logs.push(a.join(' ')),
    warn: (...a) => logs.push('WARN ' + a.join(' ')),
    error: (...a) => logs.push('ERR ' + a.join(' ')),
};
globalThis.location = { href: ORIGIN };

globalThis.URL = class URL {
    constructor(url, base) {
        const u = String(url);
        if (/^[a-z]+:\/\//i.test(u)) { this.href = u; return; }
        const b = String(base);
        const origin = /^[a-z]+:\/\/[^/]*/i.exec(b)[0];
        this.href = u.startsWith('/') ? origin + u : b.slice(0, b.lastIndexOf('/') + 1) + u;
    }
    toString() { return this.href; }
};

const requests = [];     // {path, range, status} per fetch
let ignoreRange = null;  // a path prefix whose ranged requests are answered 200 with the whole file
let forbidden = [];      // path prefixes answered 403
const missing = () => ({ status: 404, ok: false, arrayBuffer: async () => new ArrayBuffer(0), json: async () => { throw new SyntaxError('404'); } });
globalThis.fetch = async (url, opts = {}) => {
    const href = String(url);
    if (!href.startsWith(ORIGIN)) throw new TypeError(`unexpected URL ${href}`);
    const path = href.slice(ORIGIN.length);
    const range = opts.headers?.Range ?? null;
    if (forbidden.some(prefix => path.startsWith(prefix))) {
        requests.push({ path, range, status: 403 });
        return { status: 403, ok: false, arrayBuffer: async () => new ArrayBuffer(0), json: async () => { throw new SyntaxError('403'); } };
    }
    let data;
    try { data = readFile(`${fx}/${path}`, 'binary'); } catch (e) { data = null; }
    if (!data) { requests.push({ path, range, status: 404 }); return missing(); }
    let status = 200, body = data.slice();
    if (range && !(ignoreRange && path.startsWith(ignoreRange))) {
        let m;
        if ((m = /^bytes=(\d+)-(\d+)$/.exec(range))) body = data.slice(+m[1], Math.min(+m[2], data.length - 1) + 1);
        else if ((m = /^bytes=-(\d+)$/.exec(range))) body = data.slice(Math.max(0, data.length - +m[1]));
        else if ((m = /^bytes=(\d+)-$/.exec(range))) body = data.slice(+m[1]);
        else throw new Error(`unexpected Range ${range}`);
        status = 206;
    }
    requests.push({ path, range, status });
    return { status, ok: true, arrayBuffer: async () => body.buffer, json: async () => JSON.parse(read(`${fx}/${path}`)) };
};

class Vector3 {
    constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
    clone() { return new Vector3(this.x, this.y, this.z); }
    applyMatrix4(m) {
        const e = m.elements, { x, y, z } = this;
        this.x = e[0] * x + e[4] * y + e[8] * z + e[12];
        this.y = e[1] * x + e[5] * y + e[9] * z + e[13];
        this.z = e[2] * x + e[6] * y + e[10] * z + e[14];
        return this;
    }
}
class Matrix4 {   // elements column-major, as three.js keeps them; set() takes row-major arguments
    constructor() { this.elements = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; }
    set(...rowMajor) {
        for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) this.elements[c * 4 + r] = rowMajor[r * 4 + c];
        return this;
    }
    clone() { const m = new Matrix4(); m.elements = this.elements.slice(); return m; }
    copy(m) { this.elements = m.elements.slice(); return this; }
    multiply(m) {   // this = this · m
        const a = this.elements, b = m.elements, out = new Array(16).fill(0);
        for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) for (let k = 0; k < 4; k++) out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
        this.elements = out;
        return this;
    }
    invert() {   // Gauss-Jordan on the row-major copy
        const a = [], inv = [];
        for (let r = 0; r < 4; r++) {
            a.push([0, 1, 2, 3].map(c => this.elements[c * 4 + r]));
            inv.push([0, 1, 2, 3].map(c => (r === c ? 1 : 0)));
        }
        for (let c = 0; c < 4; c++) {
            let p = c;
            for (let r = c + 1; r < 4; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
            [a[c], a[p]] = [a[p], a[c]];
            [inv[c], inv[p]] = [inv[p], inv[c]];
            const d = a[c][c];
            for (let k = 0; k < 4; k++) { a[c][k] /= d; inv[c][k] /= d; }
            for (let r = 0; r < 4; r++) {
                if (r === c) continue;
                const f = a[r][c];
                for (let k = 0; k < 4; k++) { a[r][k] -= f * a[c][k]; inv[r][k] -= f * inv[c][k]; }
            }
        }
        return this.set(...inv.flat());
    }
}
class Box3 {
    constructor(min = new Vector3(), max = new Vector3()) { this.min = min; this.max = max; }
    clone() { return new Box3(this.min.clone(), this.max.clone()); }
    applyMatrix4(m) {
        const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        for (const x of [this.min.x, this.max.x]) for (const y of [this.min.y, this.max.y]) for (const z of [this.min.z, this.max.z]) {
            const p = new Vector3(x, y, z).applyMatrix4(m);
            [p.x, p.y, p.z].forEach((v, i) => { lo[i] = Math.min(lo[i], v); hi[i] = Math.max(hi[i], v); });
        }
        this.min = new Vector3(...lo);
        this.max = new Vector3(...hi);
        return this;
    }
}
class Data3DTexture {
    constructor(data, width, height, depth) { this.image = { data, width, height, depth }; this.needsUpdate = false; this.disposed = false; }
    dispose() { this.disposed = true; }
}
globalThis.THREE = { Vector3, Matrix4, Box3, Data3DTexture, RedFormat: 1028, UnsignedByteType: 1009, LinearFilter: 1006 };

// --- The modules, as served: their imports dropped (one scope holds both), `export` removed ---

const zarrSource = read(`${jsDir}/ZarrVolume.js`);
let layerSource = read(`${jsDir}/VolumeLayer.js`);
const imports = [
    /^import \* as THREE from 'three';\n/m,
    /^import \{[^}]*\} from '\.\/ZarrVolume\.js';\n/m,
    /^import \{ decodeBytes \} from '\.\/ZarrDecode\.js';\n/m,
    /^import \{ decompress \} from '\.\/vendor\/fzstd\.mjs';\n/m,
];
for (const pattern of imports) {
    if (!pattern.test(layerSource)) throw new Error(`VolumeLayer.js: import not found: ${pattern}`);
    layerSource = layerSource.replace(pattern, '');
}
if (/^import /m.test(zarrSource) || /^import /m.test(layerSource)) throw new Error('an import is left');
// fzstd's helpers get a scope of their own; ZarrDecode.js shares the one of the others.
const fzstdSource = read(`${jsDir}/vendor/fzstd.mjs`).replace(/^export \{[^}]*\};?\s*$/m, '').replace(/^export /gm, '');
const decodeSource = read(`${jsDir}/ZarrDecode.js`);
if (/^import /m.test(decodeSource)) throw new Error('ZarrDecode.js imports');
(0, eval)(`"use strict";\nconst decompress = (() => {\n${fzstdSource}\nreturn decompress;\n})();\n${decodeSource.replace(/^export /gm, '')}\n${zarrSource.replace(/^export /gm, '')}\n${layerSource.replace(/^export /gm, '')}
globalThis.VolumeLayer = VolumeLayer;
globalThis.levelMatrix = levelMatrix;
globalThis.Z = { parseArray, parseShardIndex, chooseLevel };`);

// --- Helpers ---

const F = JSON.parse(read(`${fx}/fixtures.json`));
const raw = (store, channel, zoom, ext = 'raw') => readFile(`${fx}/raw/${store}/${channel}/${zoom}.${ext}`, 'binary');
const mismatches = (a, b) => {
    if (!a || !b) return 'missing';
    if (a.length !== b.length) return `length ${a.length} != ${b.length}`;
    let n = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
    return n === 0 ? null : `${n} voxels differ`;
};
const near = (a, b) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) < 1e-9);
const errors = () => logs.filter(l => l.startsWith('ERR'));

async function layer(name, options = {}) {
    const L = new VolumeLayer();
    await L.load(ORIGIN, F.stores[name].assets, F.matrix, { eager: false, ...options });
    return L;
}

/** Assemble one channel's level `zoom` as the chosen level; resolves with the level kept for refills. */
async function assemble(L, channel, zoom, skipBelow = 0) {
    L.zoom = zoom;
    L.skipBelow = skipBelow;
    await L._assembleLevel(channel, zoom);
    return L._loaded.get(channel) ?? null;
}

/** Record the shard index entries every run of the layer takes (wraps _runs). */
function recordRuns(L) {
    const taken = [];
    L._runs = function (bricks, entries, gx, gy) {
        const runs = VolumeLayer.prototype._runs.call(this, bricks, entries, gx, gy);
        for (const run of runs) for (const b of run) taken.push(entries[b.index]);
        return runs;
    };
    return taken;
}

async function rejection(promise) {
    try { await promise; return null; } catch (err) { return String(err?.message ?? err); }
}

// --- Checks ---

(async () => {
    // Level tables: dims, chunks, shards, scale and offset per zoom, as the writer's rule gives them.
    for (const name of ['sharded', 'plain', 'wide']) {
        const L = await layer(name);
        const want = F.stores[name].levels;
        const bad = want.map((w, zoom) => {
            const got = L._levels[zoom];
            const shard = name === 'plain' ? got.shard === null : near(got.shard, w.shard);
            return near(got.dims, w.dims) && near(got.chunk, w.chunk) && shard && near(got.scale, w.scale) && near(got.offset, w.offset)
                ? null : `zoom ${zoom}: ${JSON.stringify({ dims: got.dims, chunk: got.chunk, shard: got.shard, scale: got.scale, offset: got.offset })}`;
        }).filter(Boolean);
        check(`level table ${name}`, L._levels.length === want.length && L.maxZoom === F.stores[name].maxZoom && bad.length === 0, bad.join('; '));
    }

    // The ranges companion on the display scale, in the bricks' order (uint16: the windowed interval ends).
    for (const [name, channels] of [['sharded', ['alpha', 'zero']], ['wide', ['wide']]]) {
        const L = await layer(name);
        const bad = [];
        for (const channel of channels) {
            for (let zoom = 0; zoom <= L.maxZoom; zoom++) {
                const { ranges, entries } = await L._fetchDirectory(L._channel(channel), zoom);
                const m = mismatches(ranges, raw(name, channel, zoom, 'ranges'));
                if (m || entries !== null) bad.push(`${channel} zoom ${zoom}: ${m}`);
            }
        }
        check(`ranges ${name}`, bad.length === 0, bad.join('; '));
    }

    // Every level of every channel equals the Python read-back (as display bytes).
    const odd = [];
    for (const [name, channels] of [['sharded', ['alpha', 'zero']], ['plain', ['alpha', 'zero']], ['wide', ['wide']]]) {
        const L = await layer(name);
        const bad = [];
        for (const channel of channels) {
            for (let zoom = 0; zoom <= L.maxZoom; zoom++) {
                const level = await assemble(L, channel, zoom);
                const m = mismatches(level?.bytes, raw(name, channel, zoom));
                if (m) bad.push(`${channel} zoom ${zoom}: ${m}`);
                if (name !== 'wide') odd.push(m);
            }
        }
        check(`assemble ${name}`, bad.length === 0 && errors().length === 0, bad.concat(errors()).join('; '));
    }
    // 100 x 70 x 40 with 32-voxel chunks: every level has edge chunks the store pads to the chunk shape.
    check('odd-sized levels equal the Python read-back (padded edge chunks)', odd.length > 0 && odd.every(m => m === null));

    // Sharded: every request to a shard file carries a range; each shard's index is read once, by a suffix range.
    {
        const L = await layer('sharded');
        requests.length = 0;
        await assemble(L, 'alpha', 2);
        await assemble(L, 'alpha', 2);   // again: the index comes from the store's cache
        const shardRequests = requests.filter(r => /\/volume\.ome\.zarr\/0\/c\//.test(r.path));
        const suffix = shardRequests.filter(r => /^bytes=-\d+$/.test(r.range ?? ''));
        const ok = shardRequests.length > 1 && shardRequests.every(r => r.range && r.status === 206)
            && suffix.length === 1 && suffix[0].path.endsWith('/0/c/0/0/0/0');
        check('sharded store: shard files read by ranges only, one suffix request per shard index', ok, JSON.stringify(shardRequests));
    }

    // A foreign store (no ranges): every chunk fetched, nothing skipped, and a threshold change refills nothing.
    let foreignSentinels = 0;   // its zero-slab chunks, never written by zarr-python (checked with the fill-7 store below)
    {
        const L = await layer('foreign');
        const taken = recordRuns(L);
        const { ranges } = await L._fetchDirectory(L._channel('alpha'), 2);
        const level = await assemble(L, 'alpha', 2, 200);
        const index = await L._channel('alpha').store.indexes.get(`${L._levels[2].path}/c/0/0/0/0`);
        const sentinels = index.filter(e => e.length === 0).length;
        const [gx, gy, gd] = L._levels[2].dims.map((n, a) => Math.ceil(n / L._levels[2].chunk[a]));
        const ok = ranges === null && level && level.skipped.length === 0 && level.ranges === null
            && taken.length + sentinels === gx * gy * gd && !mismatches(level.bytes, raw('foreign', 'alpha', 2));
        check('foreign store: every chunk fetched, nothing skipped', ok,
            `ranges ${ranges}, skipped ${level?.skipped.length}, taken ${taken.length}, sentinels ${sentinels}, ${mismatches(level?.bytes, raw('foreign', 'alpha', 2))}`);
        foreignSentinels = ok ? sentinels : 0;
        const before = requests.length, logsBefore = logs.length;
        let thrown = null;
        try {
            L.setSkipBelow(255);
            L.setSkipBelow(0);
            await L._assembling.get('alpha');
        } catch (err) { thrown = err; }
        const quiet = !logs.slice(logsBefore).some(l => /refill/.test(l)) && requests.length === before;
        check('foreign store: setSkipBelow neither refills nor throws', thrown === null && quiet && L._wanted('alpha').length === 0,
            `${thrown} ${logs.slice(logsBefore).join(' | ')}`);
        // The all-zero channel has no shard file at any level: each answers 404 and the level is all zero.
        const bad = [];
        for (let zoom = 0; zoom <= L.maxZoom; zoom++) {
            requests.length = 0;
            const z = await assemble(L, 'zero', zoom);
            if (!z || z.bytes.some(v => v !== 0) || !requests.some(r => r.status === 404 && r.range)) bad.push(`zoom ${zoom}`);
        }
        check('all-zero channel without shard files loads all zero', bad.length === 0 && errors().length === 0, bad.concat(errors()).join('; '));
    }

    // Sharded with each index at the start of its shard (big-endian, no crc32c: 16 bytes per chunk) and fill value 7.
    // The level starts at the fill value: chunks never written (sentinels) and shards never written (404) show 7.
    // Each index is read by a prefix range; the runs read the stored chunks' bytes and nothing else, so a run that
    // took in a sentinel ({offset 0, length 0}) would reach back into the index and fail this.
    {
        const { assets: [{ channel }], shards, indexBytes } = F.stores.fill7;
        const L = await layer('fill7');
        requests.length = 0;
        const level = await assemble(L, channel, 0);
        const m = mismatches(level?.bytes, raw('fill7', channel, 0));
        const shardRequests = requests.filter(r => r.path.startsWith('fill7/0/c/'));
        const indexRequests = shardRequests.filter(r => r.range === `bytes=0-${indexBytes - 1}`);
        const missingShards = indexRequests.filter(r => r.status === 404).length;
        const sevens = level ? level.bytes.filter(v => v === 7).length : 0;
        check("a store's fill value fills its unwritten chunks and shards", !m && missingShards > 0 && sevens > 0 && errors().length === 0,
            `${m} ${missingShards} ${sevens} ${errors().join(' | ')}`);
        const store = L._channel(channel).store;
        let stored = 0, sentinels = 0;
        for (const r of indexRequests.filter(r => r.status === 206)) {
            const entries = await store.indexes.get(r.path.slice('fill7/'.length));
            stored += entries.reduce((sum, e) => sum + e.length, 0);
            sentinels += entries.filter(e => e.length === 0).length;
        }
        const runs = shardRequests.filter(r => !indexRequests.includes(r));
        const runBytes = runs.reduce((sum, r) => {
            const span = /^bytes=(\d+)-(\d+)$/.exec(r.range ?? '');
            return sum + (span ? +span[2] - +span[1] + 1 : Infinity);
        }, 0);
        const prefixOnly = shardRequests.every(r => r.range && !r.range.startsWith('bytes=-'));
        check('a shard index at the start of the file is read by a prefix range', !m && indexRequests.length === shards && prefixOnly
            && runs.every(r => r.status === 206), JSON.stringify(shardRequests));
        check('sentinel chunks are left out of every run', foreignSentinels > 0 && sentinels > 0 && !m && runBytes === stored,
            `foreign ${foreignSentinels}, sentinels ${sentinels}, ${runBytes} read, ${stored} stored`);
    }

    // A store whose chosen level is zoom 0: the preview is the final level. Nothing can show when it starts (every
    // chunk skipped); the threshold drops while it loads (before any assembly is on record, so setSkipBelow finds
    // nothing to refill), and loadTexture chains the refill once it lands.
    {
        const L = new VolumeLayer();
        L.setSkipBelow(256);
        const fetchInto = L._fetchInto.bind(L);
        let dropped = false;
        L._fetchInto = (...args) => {
            if (!dropped) { dropped = true; L.setSkipBelow(0); }
            return fetchInto(...args);
        };
        const logsBefore = logs.length;
        const [x0, y0, z0] = F.stores.sharded.levels[0].dims;   // a budget the coarsest level fits, no finer one
        await L.load(ORIGIN, F.stores.sharded.assets, F.matrix, { levelBudgetBytes: x0 * y0 * z0 });
        const skippedFirst = L._loaded.get('alpha')?.skipped.length ?? 0;
        await L._assembling.get('alpha');
        const m = mismatches(L.texture('alpha')?.image.data, raw('sharded', 'alpha', 0));
        const refilled = logs.slice(logsBefore).some(l => l.endsWith('alpha: 1 bricks refilled'));
        check("a store's zoom 0, chosen, refills after the threshold drops during its preview",
            L.zoom === 0 && dropped && skippedFirst === 1 && !m && refilled, `${L.zoom} ${skippedFirst} ${m} ${refilled}`);
    }

    // A load disposed after its store's metadata arrives sets nothing and fetches no chunk.
    {
        const L = new VolumeLayer();
        const open = L._openStore.bind(L);
        L._openStore = async base => {
            const store = await open(base);
            L.dispose();
            return store;
        };
        requests.length = 0;
        const message = await rejection(L.load(ORIGIN, F.stores.sharded.assets, F.matrix));
        const chunkRequests = requests.filter(r => /\/(0|1|2)\/c\//.test(r.path));
        check('a load disposed while its store opens sets nothing', message === null && L.size === null && L.channels.length === 0
            && L.maxZoom === 0 && L._levels.length === 0 && !L.texture('alpha') && chunkRequests.length === 0,
            `${message} ${L.size} ${L.channels.length} ${chunkRequests.length}`);
    }

    // An unsharded store whose ranges files answer 404: every chunk file is requested (the unwritten ones answer 404).
    {
        const L = await layer('foreign-plain');
        requests.length = 0;
        const level = await assemble(L, 'alpha', 2, 200);
        const chunkRequests = requests.filter(r => /\/volume\.ome\.zarr\/0\/c\//.test(r.path));
        const [gx, gy, gd] = L._levels[2].dims.map((n, a) => Math.ceil(n / L._levels[2].chunk[a]));
        const ok = level && level.skipped.length === 0 && chunkRequests.length === gx * gy * gd
            && chunkRequests.some(r => r.status === 404) && !mismatches(level.bytes, raw('foreign-plain', 'alpha', 2));
        check('unsharded store without its ranges file: every chunk fetched', ok, `${chunkRequests.length} of ${gx * gy * gd}`);
    }

    // A deleted chunk file of real data: its request answers 404 and its region keeps the fill value.
    {
        const L = await layer('missing');
        requests.length = 0;
        const level = await assemble(L, 'alpha', F.missing.zoom);
        const [x, y, d] = F.missing.brick;
        const gone = requests.find(r => r.path.endsWith(`/0/c/0/${d}/${y}/${x}`));
        const m = mismatches(level?.bytes, raw('missing', 'alpha', F.missing.zoom));
        check('a deleted chunk file leaves its region at the fill value', !m && gone?.status === 404 && errors().length === 0, `${m} ${JSON.stringify(gone)}`);
    }

    // uint16 under the window 100..4000: a chunk whose max is 4000 (range byte 15) shows 255 and is fetched at a
    // ramp low of 20; a chunk whose max is 100 (range byte 0, at most 255 stored, shown 10) is skipped.
    {
        const L = await layer('wide');
        const { zoom, threshold, keep, skip } = F.wide;
        const level = await assemble(L, 'wide', zoom, threshold);
        const [gx, gy] = L._levels[zoom].dims.map((n, a) => Math.ceil(n / L._levels[zoom].chunk[a]));
        const indexOf = ([x, y, d]) => (d * gy + y) * gx + x;
        const ok = level && !level.skipped.includes(indexOf(keep)) && level.skipped.includes(indexOf(skip))
            && level.ranges[2 * indexOf(keep) + 1] === 255 && !mismatches(level.bytes, raw('wide', 'wide', zoom));
        check('uint16 narrow window: a chunk with max at the window top is not skipped', ok,
            `skipped ${JSON.stringify(level?.skipped)}, ${mismatches(level?.bytes, raw('wide', 'wide', zoom))}`);
    }

    // Rank 3 (no channel axis) and rank 5 (time 1, two channels) load, one level each; a time axis of 2 is refused.
    {
        const L = new VolumeLayer();
        await L.load(ORIGIN, F.stores.r3.assets, F.matrix);
        const channel = F.stores.r3.assets[0].channel;
        const m = mismatches(L.texture(channel)?.image.data, raw('r3', channel, 0));
        check('rank 3 store loads', !m && L.maxZoom === 0 && near(L.dimsOf(channel), [7, 6, 5]), `${m} ${L.dimsOf(channel)}`);
    }
    {
        const L = new VolumeLayer();
        await L.load(ORIGIN, F.stores.r5.assets, F.matrix);
        const bad = [];
        for (const { channel } of F.stores.r5.assets) {
            await L.loadTexture(channel);
            const m = mismatches(L.texture(channel)?.image.data, raw('r5', channel, 0));
            if (m) bad.push(`${channel}: ${m}`);
        }
        check('rank 5 store with a time axis of 1 loads', bad.length === 0 && F.stores.r5.assets.length === 2, bad.join('; '));
    }
    {
        const message = await rejection(new VolumeLayer().load(ORIGIN, F.stores.t2.assets, F.matrix));
        check('time axis of 2 is refused', message === 'a time axis of size above 1 is not supported', message);
    }

    // Compressed stores load to the source voxels: blosc and zstd with a chunk file each; sharded uint16 stores with
    // blosc (zstd inside, byte shuffle), blosc (lz4, no shuffle) and plain zstd inside, against the bytes the
    // viewer should show and against their uncompressed twin.
    {
        const bad = [];
        for (const name of ['blosc', 'zstd']) {
            const L = await layer(name);
            const channel = F.stores[name].assets[0].channel;
            const level = await assemble(L, channel, 0);
            const m = mismatches(level?.bytes, raw(name, channel, 0));
            if (m) bad.push(`${name}: ${m}`);
        }
        check('blosc and zstd stores (a chunk file each) load to the source voxels', bad.length === 0 && errors().length === 0, bad.concat(errors()).join('; '));
    }
    const sharded = ['sblosc', 'slz4', 'szstd'];
    {
        const bad = [];
        const twin = F.stores.sraw.assets[0].channel;
        const L0 = await layer('sraw');
        const base = (await assemble(L0, twin, 0))?.bytes;
        for (const name of sharded) {
            const L = await layer(name);
            const channel = F.stores[name].assets[0].channel;
            const level = await assemble(L, channel, 0);
            const m = mismatches(level?.bytes, raw(name, channel, 0)) ?? mismatches(level?.bytes, base);
            if (m) bad.push(`${name}: ${m}`);
        }
        check('sharded blosc, lz4, zstd stores load to the source voxels and to their uncompressed twin',
            bad.length === 0 && !mismatches(base, raw('sraw', twin, 0)) && errors().length === 0, bad.concat(errors()).join('; '));
    }

    // A host that ignores Range (answers 200 with the whole file): the asked bytes are cut from the body, the
    // shard's whole file is fetched once per level load (its index and its runs share it), and the host is
    // named once; the level is the same as with ranges.
    {
        const bad = [];
        for (const name of ['sraw', ...sharded]) {
            ignoreRange = `${name}/`;
            const L = await layer(name);
            const channel = F.stores[name].assets[0].channel;
            const logsBefore = logs.length;
            requests.length = 0;
            const level = await assemble(L, channel, 0);
            const shards = requests.filter(r => /\/0\/c\//.test(r.path));
            const counts = new Map();
            for (const r of shards) counts.set(r.path, (counts.get(r.path) ?? 0) + 1);
            const warns = logs.slice(logsBefore).filter(l => l.startsWith('WARN') && l.includes('ignores Range'));
            ignoreRange = null;
            const m = mismatches(level?.bytes, raw(name, channel, 0));
            const once = [...counts.values()].every(n => n === 1) && counts.size === 8;   // seven files, whole; the eighth has none: one 404
            if (m || !once || warns.length !== 1) {
                bad.push(`${name}: ${m} ${JSON.stringify([...counts])} ${warns.length}`);
            }
            logs.splice(logsBefore);
        }
        check('compressed sharded stores through a host that ignores Range: one whole-file request per shard, same voxels', bad.length === 0, bad.join('; '));
        // A second load of the level (its indexes cached): each shard's body once, for all its runs.
        const L = await layer('sblosc');
        ignoreRange = 'sblosc/';
        const channel = F.stores.sblosc.assets[0].channel;
        await assemble(L, channel, 0);
        requests.length = 0;
        await assemble(L, channel, 0);
        const again = requests.filter(r => /\/0\/c\//.test(r.path) && r.status === 200);
        ignoreRange = null;
        check('a host that ignores Range: a later load fetches each shard once, for all its runs',
            again.length > 0 && new Set(again.map(r => r.path)).size === again.length, JSON.stringify(again));
        logs.splice(0, logs.length, ...logs.filter(l => !l.startsWith('WARN') ));
    }

    // 403 on a chunk file, a shard file or a ranges chunk is the fill value (the file read as not there), with
    // one warning per store; on a level's zarr.json it stays an error.
    {
        const bad = [];
        const cases = [['blosc', 'blosc/0/c/0/0/0'], ['zstd', 'zstd/0/c/0/0/0'], ['sblosc', 'sblosc/0/c/0/0/0'], ['szstd', 'szstd/0/c/0/0/0']];
        for (const [name, prefix] of cases) {
            forbidden = [prefix];
            const logsBefore = logs.length;
            const L = await layer(name);
            const channel = F.stores[name].assets[0].channel;
            const level = await assemble(L, channel, 0);
            forbidden = [];
            const m = mismatches(level?.bytes, raw(`${name}-forbidden`, channel, 0));
            const warns = logs.slice(logsBefore).filter(l => l.startsWith('WARN') && l.includes('HTTP 403'));
            if (m || warns.length !== 1 || errors().length) bad.push(`${name}: ${m} ${warns.length} ${errors()}`);
            logs.splice(logsBefore);
        }
        // Through a host that also ignores Range, the shard's file answers 403 on its index request.
        forbidden = ['sblosc/0/c/0/0/0'];
        ignoreRange = 'sblosc/';
        const L = await layer('sblosc');
        const channel = F.stores.sblosc.assets[0].channel;
        const level = await assemble(L, channel, 0);
        forbidden = [];
        ignoreRange = null;
        const m = mismatches(level?.bytes, raw('sblosc-forbidden', channel, 0));
        if (m) bad.push(`ignoring Range and 403: ${m}`);
        logs.splice(0, logs.length, ...logs.filter(l => !l.startsWith('WARN')));
        check('a 403 on a shard or chunk file is the fill value, with one warning per store', bad.length === 0, bad.join('; '));
        forbidden = ['blosc/0/zarr.json'];
        const message = await rejection(new VolumeLayer().load(ORIGIN, F.stores.blosc.assets, F.matrix, { eager: false }));
        forbidden = [];
        forbidden = ['blosc/zarr.json'];
        const group = await rejection(new VolumeLayer().load(ORIGIN, F.stores.blosc.assets, F.matrix, { eager: false }));
        forbidden = [];
        check("a 403 on a level's zarr.json stays an error", message === "the store's level 0 answered 403" && group !== null, `${message} | ${group}`);
    }

    // A blosc frame the decoder refuses: the layer's usual failure (a level that fails is logged, a preview rejects),
    // with the decoder's message.
    {
        const L = await layer('badblosc');
        const channel = F.stores.badblosc.assets[0].channel;
        const logsBefore = logs.length;
        await L._assembleLevel(channel, 0);
        const logged = logs.slice(logsBefore).filter(l => l.startsWith('ERR'));
        const message = await rejection(L._assembleLevel(channel, 0, { preview: true }));
        check("a blosc frame the decoder refuses fails with the decoder's message",
            logged.length === 1 && logged[0].endsWith('failed: unsupported blosc frame: truncated') && !L._loaded.get(channel)
            && message === 'unsupported blosc frame: truncated', `${logged} | ${message}`);
        logs.splice(logsBefore);
    }

    // loadTexture: the coarsest level lands first (the preview), then the chosen level; affineOf follows the level.
    {
        const L = new VolumeLayer();
        const logsBefore = logs.length;
        await L.load(ORIGIN, F.stores.sharded.assets, F.matrix);   // eager: the first channel's preview
        const preview = L.texture('alpha');
        const p = mismatches(preview?.image.data, raw('sharded', 'alpha', 0));
        const previewDims = L.dimsOf('alpha');
        await L._assembling.get('alpha');
        const final = L.texture('alpha');
        const f = mismatches(final?.image.data, raw('sharded', 'alpha', 2));
        const lines = logs.slice(logsBefore).filter(l => l.includes('alpha: zoom'));
        const ok = !p && !f && final !== preview && preview.disposed && L.zoom === 2
            && near(previewDims, F.stores.sharded.levels[0].dims) && near(L.dimsOf('alpha'), F.stores.sharded.levels[2].dims)
            && lines.length === 2 && lines[0].endsWith('alpha: zoom 0 of 2') && lines[1].endsWith('alpha: zoom 2 of 2');
        check('loadTexture lands the preview, then the chosen level', ok, `${p} ${f} ${JSON.stringify(lines)}`);
        const fine = near(L.affineOf('alpha').elements, levelMatrix(L.affine, 0).elements);
        const coarse = near(L.affineOf('zero').elements, levelMatrix(L.affine, 2).elements);   // no texture: zoom 0's
        const box = L.box3;
        const boxOk = Math.abs(box.min.x - (-0.5 * 0.9 + 1)) < 1e-9 && Math.abs(box.max.z - ((40 - 0.5) * 2 + 3)) < 1e-9;
        check("affineOf places each level as the bricks' levelMatrix", fine && coarse && boxOk);
    }

    // A threshold that skips the dim chunks, then lowered: the skipped chunks are fetched into the level in place.
    {
        const L = await layer('sharded');
        requests.length = 0;
        const level = await assemble(L, 'alpha', 2, 150);
        const skipped = level?.skipped.length ?? 0;
        // The runs read the fetched chunks' bytes and nothing else: a skipped chunk (over SKIP_FETCH_BYTES) splits a run,
        // although zarr-python stores a shard's chunks in Morton order, not in the order the level lists them.
        const index = await L._channel('alpha').store.indexes.get(`${L._levels[2].path}/c/0/0/0/0`);
        const wantedBytes = index.reduce((sum, e, i) => sum + (level.skipped.includes(i) ? 0 : e.length), 0);
        const runBytes = requests.filter(r => /^bytes=\d+-\d+$/.test(r.range ?? '')).reduce((sum, r) => {
            const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(r.range);
            return sum + (+b - +a + 1);
        }, 0);
        check('shard runs read only the wanted chunks', skipped > 0 && runBytes === wantedBytes, `${runBytes} read, ${wantedBytes} wanted`);
        const partial = mismatches(level?.bytes, raw('sharded', 'alpha', 2));
        const logsBefore = logs.length;
        L.texture('alpha').needsUpdate = false;   // set at creation; the refill must set it again
        L.setSkipBelow(0);
        await L._assembling.get('alpha');
        const after = L._loaded.get('alpha');
        const m = mismatches(after?.bytes, raw('sharded', 'alpha', 2));
        const refilled = logs.slice(logsBefore).some(l => l.endsWith('bricks refilled'));
        check('a lowered threshold refills the skipped chunks', skipped > 0 && partial !== null && !m && refilled
            && L.texture('alpha').needsUpdate === true, `${skipped} ${partial} ${m} ${refilled}`);
    }

    // A volume listed in several carriers: the first-listed kind is drawn, the other kind's assets dropped with one line.
    {
        const bricks = { role: 'raster', media_type: 'application/vnd.mudm.volume-bricks', channel: 'b', href: 'x/{z}/{x}/{y}/{d}.bin.gz',
            'mudm:range': 'x/{z}/range.bin', volume_size_vx: [4, 4, 4], max_zoom: 0, tile_size: [4, 4, 4] };
        const line = '[VolumeLayer] a volume lists several carriers; drawing the first-listed kind';
        let L = new VolumeLayer();
        requests.length = 0;
        let logsBefore = logs.length;
        let message = await rejection(L.load(ORIGIN, [bricks, ...F.stores.sharded.assets], F.matrix, { eager: false }));
        const bricksFirst = message === null && near(L.size, [4, 4, 4]) && L.channels.map(c => c.name).join() === 'b'
            && L._channels.every(c => !c.zarr) && requests.length === 0 && logs.slice(logsBefore).filter(l => l === line).length === 1;
        check('a volume listed as bricks, then a store, draws the bricks', bricksFirst,
            `${message} ${L.size} ${JSON.stringify(requests)} ${logs.slice(logsBefore).join(' | ')}`);
        L = new VolumeLayer();
        requests.length = 0;
        logsBefore = logs.length;
        message = await rejection(L.load(ORIGIN, [...F.stores.sharded.assets, bricks], F.matrix));
        const m = mismatches(L.texture('alpha')?.image.data, raw('sharded', 'alpha', 0));
        const storeFirst = message === null && !m && L.channels.map(c => c.name).join() === 'alpha,zero'
            && L._channels.every(c => c.zarr) && !requests.some(r => r.path.startsWith('x/'))
            && logs.slice(logsBefore).filter(l => l === line).length === 1;
        check('a volume listed as a store, then bricks, draws the store', storeFirst, `${message} ${m} ${L.channels.map(c => c.name)}`);
        await L._assembling.get('alpha');   // let its chosen level land before the next checks
    }

    // Refusals with the reader's messages.
    {
        requests.length = 0;
        let message = await rejection(new VolumeLayer().load(ORIGIN, F.stores.sharded.assets, F.matrix, { levelBudgetBytes: 1000 }));
        check('a coarsest level above the level budget is refused',
            message === "the store's coarsest level exceeds the level budget (raise ?volumeBudget=)" && !requests.some(r => /\/c\//.test(r.path)),
            `${message} ${JSON.stringify(requests.filter(r => /\/c\//.test(r.path)))}`);
        message = await rejection(new VolumeLayer().load(ORIGIN, F.stores.sharded.assets, F.matrix, { eager: false, max3DTextureSize: 16 }));
        check('a coarsest level above the texture size is refused', message === "the store's coarsest level exceeds the GPU's 3D texture size", message);
        message = await rejection(new VolumeLayer().load(ORIGIN, F.stores.v2.assets, F.matrix, { eager: false }));
        check('a Zarr v2 store is refused', message === 'OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)', message);
        requests.length = 0;
        message = await rejection(new VolumeLayer().load(ORIGIN, F.stores.zlibblosc.assets, F.matrix, { eager: false }));
        check('a blosc store with zlib inside is refused when it is opened',
            message === 'unsupported Zarr codec: blosc (zlib)' && !requests.some(r => /\/c\//.test(r.path)),
            `${message} ${JSON.stringify(requests.filter(r => /\/c\//.test(r.path)))}`);
    }

    // Pure functions.
    {
        const meta = Z.parseArray(JSON.parse(read(`${fx}/gzip/volume/volume.ome.zarr/0/zarr.json`)));
        check("a gzip store's array parses with gzip", meta.gzip === true && meta.shard !== null && meta.indexCrc === true
            && meta.indexLocation === 'end' && meta.dtype === 'uint8', JSON.stringify(meta));
        const compressorOf = path => Z.parseArray(JSON.parse(read(`${fx}/${path}/0/zarr.json`))).compressor;
        const named = [compressorOf('r3'), compressorOf('gzip/volume/volume.ome.zarr'), compressorOf('blosc'), compressorOf('zstd')];
        check('arrays name their compressor: none, gzip, blosc, zstd', JSON.stringify(named) === '[null,"gzip","blosc","zstd"]', JSON.stringify(named));
        const buffer = new Uint8Array(2 * 16 + 4);
        const view = new DataView(buffer.buffer);
        view.setBigUint64(0, 0xffffffffffffffffn, true);
        view.setBigUint64(8, 0xffffffffffffffffn, true);
        view.setBigUint64(16, 10n, true);
        view.setBigUint64(24, 20n, true);
        const entries = Z.parseShardIndex(buffer, 2);
        check('parseShardIndex maps the sentinel to an empty entry', JSON.stringify(entries) === '[{"offset":0,"length":0},{"offset":10,"length":20}]',
            JSON.stringify(entries));
        const levels = F.stores.sharded.levels;
        const [x, y, z] = levels[1].dims;
        check('chooseLevel picks the finest level within the budget', Z.chooseLevel(levels, { max3DTextureSize: 2048, levelBudgetBytes: x * y * z }) === 1
            && Z.chooseLevel(levels, { max3DTextureSize: 2048, levelBudgetBytes: 1 }) === 0
            && Z.chooseLevel(levels, { max3DTextureSize: 2048, levelBudgetBytes: 1e9 }) === 2);
    }

    check('no unexpected error lines', errors().length === 0, errors().join(' | '));
    print(results.join('\n'));
})().catch(err => {
    print(results.join('\n'));
    print(`HARNESS ERROR ${err}\n${err?.stack ?? ''}`);
});
