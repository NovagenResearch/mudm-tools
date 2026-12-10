/**
 * An opened OME-Zarr store: fetches chunks (ranged reads into shards), decodes them, and keeps them in a
 * byte-budgeted cache. The only module of the image reader that talks to the network; `fetch` is handed in,
 * and there is no DOM and no Leaflet here.
 *
 * A chunk result is a typed array, or `null` for "the fill value" (a chunk or shard file that is not there,
 * a shard index entry of length 0, a 403). One request is in flight per chunk (and per shard index) however
 * many askers there are; it is aborted only when every asker has aborted, and an aborted request leaves
 * nothing behind.
 */
import { parseGroup, parseArray, parseShardIndex, shardIndexLength } from './ZarrVolume.js';
import { decodeBytes } from './ZarrDecode.js';
import { imageLevels, chunkRef, typedChunk } from './ZarrImage.js';

/** Least recently used values out first, by the bytes the caller says each one costs. */
export class ChunkCache {
    /** @param {number} budgetBytes */
    constructor(budgetBytes) {
        this.budget = budgetBytes;
        this.total = 0;
        this.map = new Map();   // key -> {value, bytes}; insertion order is use order, oldest first
    }

    /** @returns the value (null is a value), or undefined when the key is not held; a hit becomes the newest */
    get(key) {
        const entry = this.map.get(key);
        if (entry === undefined) return undefined;
        this.map.delete(key);
        this.map.set(key, entry);
        return entry.value;
    }

    /** Keep `value` at a cost of `bytes`; a value larger than the budget is not kept. */
    set(key, value, bytes) {
        const old = this.map.get(key);
        if (old) {
            this.total -= old.bytes;
            this.map.delete(key);
        }
        if (bytes > this.budget) return;
        this.map.set(key, { value, bytes });
        this.total += bytes;
        for (const [k, e] of this.map) {
            if (this.total <= this.budget) break;
            this.map.delete(k);
            this.total -= e.bytes;
        }
    }

    /** The bytes held. */
    get bytes() {
        return this.total;
    }
}

function abortError() {
    return Object.assign(new Error('aborted'), { name: 'AbortError' });
}

/**
 * Join (or start) the shared job under `key` in `jobs`. `run(signal)` does the work; its signal fires when
 * every asker has aborted. A finished job leaves `jobs` unless `keep`; a failed or aborted one always does.
 * @returns {Promise} the job's result, or a rejection with an AbortError when this asker's `signal` fires
 */
function join(jobs, key, signal, run, keep) {
    if (signal?.aborted) return Promise.reject(abortError());
    let job = jobs.get(key);
    if (!job) {
        const controller = new AbortController();
        job = { controller, askers: 0, done: false };
        const started = job;
        job.drop = () => { if (jobs.get(key) === started) jobs.delete(key); };
        job.promise = run(controller.signal);
        jobs.set(key, job);
        job.promise.then(() => { started.done = true; if (!keep) started.drop(); }, started.drop);
    }
    const mine = job;
    mine.askers++;
    return new Promise((resolve, reject) => {
        let settled = false;
        const onAbort = () => {
            if (settled) return;
            settled = true;
            if (--mine.askers === 0 && !mine.done) {
                mine.drop();
                mine.controller.abort();
            }
            reject(abortError());
        };
        signal?.addEventListener('abort', onAbort, { once: true });
        mine.promise.then(
            value => { if (!settled) { settled = true; signal?.removeEventListener('abort', onAbort); resolve(value); } },
            error => { if (!settled) { settled = true; signal?.removeEventListener('abort', onAbort); reject(error); } },
        );
    });
}

/**
 * Open the store at `url`.
 * @param {string} url - the store's root (no trailing slash needed)
 * @param {{image_size_px: number[], max_zoom: number}} asset - the descriptor's store asset
 * @param {number|null} sliceCount - the stack's slice count, null without one
 * @param {{fetch: Function, zstd: Function, cache: ChunkCache, log: (line: string) => void}} env
 * @returns {Promise<{url: string, table: object, omero: Array|null,
 *   chunk: (level: object, channel: number, slice: number, cy: number, cx: number, signal?: AbortSignal) => Promise<ArrayBufferView|null>,
 *   peek: (level: object, channel: number, slice: number, cy: number, cx: number) => ArrayBufferView|null|undefined}>}
 * @throws {Error} a message the viewer shows: a file that could not be read, or a refusal of ZarrVolume.js
 *   or ZarrImage.js, unchanged
 */
export async function openStore(url, asset, sliceCount, { fetch, zstd, cache, log }) {
    const root = url.replace(/\/+$/, '');

    async function readJson(path) {
        const res = await fetch(`${root}/${path}`, {});
        if (res.status < 200 || res.status >= 300) {
            const hint = path === 'zarr.json' ? '; only OME-Zarr 0.5 on Zarr v3 is supported' : '';
            throw new Error(`could not read ${root}/${path} (HTTP ${res.status}${hint})`);
        }
        return res.json();
    }

    const group = parseGroup(await readJson('zarr.json'));
    const arrays = await Promise.all(group.multiscale.datasets.map(
        d => readJson(`${d.path}/zarr.json`).then(j => parseArray(j, `level ${d.path}`)),
    ));
    const table = imageLevels(group, arrays, {
        imageSizePx: asset.image_size_px, maxZoom: asset.max_zoom, sliceCount: sliceCount ?? undefined,
    });
    for (const note of table.notes) log(note);

    const missing = new Set();   // chunk and shard files answered 404
    const indexes = new Map();   // shard file -> job of its parsed index (null when the shard is not there)
    const flying = new Map();    // cache key -> job of a chunk
    let forbidden = false;
    let ignoresRange = false;

    /** The bytes of a file, or of a range of it ('bytes=a-b' or 'bytes=-n'); null for fill (404, 403). */
    async function getFile(file, range, signal) {
        if (missing.has(file)) return null;
        const res = await fetch(`${root}/${file}`, { headers: range ? { Range: range } : {}, signal });
        if (signal.aborted) throw abortError();
        if (res.status === 404) {
            missing.add(file);
            return null;
        }
        if (res.status === 403) {
            if (!forbidden) {
                forbidden = true;
                log(`the store refuses some of its files (HTTP 403, first ${file}); they are drawn as empty`);
            }
            return null;
        }
        if (res.status !== 200 && res.status !== 206) throw new Error(`could not read ${root}/${file} (HTTP ${res.status})`);
        const body = new Uint8Array(await res.arrayBuffer());
        if (signal.aborted) throw abortError();
        if (res.status === 206 || !range) return body;
        if (!ignoresRange) {
            ignoresRange = true;
            log('the host ignores Range requests: files are fetched whole and cut here');
        }
        const [, from, to] = /^bytes=(\d*)-(\d*)$/.exec(range);
        // A suffix longer than the file is the whole file.
        return from === '' ? body.slice(Math.max(0, body.length - Number(to))) : body.slice(Number(from), Number(to) + 1);
    }

    /** A shard's index entries, or null when the shard file is not there. */
    async function loadIndex(level, ref, signal) {
        const n = shardIndexLength(level.meta, ref.entries);
        const range = level.meta.indexLocation === 'start' ? `bytes=0-${n - 1}` : `bytes=-${n}`;
        const bytes = await getFile(ref.file, range, signal);
        return bytes === null ? null : parseShardIndex(bytes, ref.entries, level.meta.indexEndian !== 'big');
    }

    async function load(level, ref, signal) {
        let stored;
        if (ref.entry === null) {
            stored = await getFile(ref.file, null, signal);
        } else {
            const entries = await join(indexes, ref.file, signal, s => loadIndex(level, ref, s), true);
            if (entries === null) return null;
            const { offset, length } = entries[ref.entry];
            if (length === 0) return null;
            stored = await getFile(ref.file, `bytes=${offset}-${offset + length - 1}`, signal);
        }
        if (stored === null) return null;
        const decoded = await decodeBytes(stored, level.meta.compressor, zstd);
        if (signal.aborted) throw abortError();
        if (decoded.length !== ref.bytes) {
            const name = ref.entry === null ? ref.file : `${ref.file}[${ref.entry}]`;
            throw new Error(`chunk ${name} has ${decoded.length} bytes, expected ${ref.bytes}`);
        }
        return typedChunk(decoded, level.meta);
    }

    const keyOf = (level, channel, slice, cy, cx) => `${root}|${level.path}|${channel}|${slice}|${cy}|${cx}`;

    return {
        url: root,
        table,
        omero: group.channels,
        peek(level, channel, slice, cy, cx) {
            return cache.get(keyOf(level, channel, slice, cy, cx));
        },
        chunk(level, channel, slice, cy, cx, signal) {
            const key = keyOf(level, channel, slice, cy, cx);
            const held = cache.get(key);
            if (held !== undefined) return Promise.resolve(held);
            const ref = chunkRef(table, level, channel, slice, cy, cx);
            return join(flying, key, signal, async s => {
                const value = await load(level, ref, s);
                if (s.aborted) throw abortError();
                cache.set(key, value, value === null ? 0 : value.byteLength);
                return value;
            }, false);
        },
    };
}
