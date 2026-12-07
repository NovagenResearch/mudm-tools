/**
 * An OME-Zarr store as a 2D image: which levels serve which map zooms, which chunks a tile needs and
 * where their pixels land, and the shading that turns stored values into grey bytes. Pure functions over
 * the parsed JSON of ZarrVolume.js (parseGroup, parseArray) and over decoded chunks; no DOM, no network.
 *
 * Placement: pixel (column, row) of the store's finest level is pixel (column, row) of the descriptor's
 * frame; the store's own scale and translation of level 0 are not applied. A level with factor f = s_i /
 * s_0 is shown at map zoom `maxZoom - log2(f)`, aligned at the top-left corner; between its zooms it is
 * enlarged by a power of two (nearest neighbour).
 *
 * Axes come from the group by `type` and `name`: the last two are `y`, `x`; before them, in this order and
 * each optional, a `time` axis (size 1), a `channel` axis and a `space` axis `z` (the slices; dropped when
 * its size is 1). Chunk indices are in array axis order.
 */
import { chunkKey, windowOf } from './ZarrVolume.js';

/** The byte size of each data type the parser reads, and the typed array that holds its values. */
const DTYPES = {
    uint8: { size: 1, array: Uint8Array, get: 'getUint8' },
    int8: { size: 1, array: Int8Array, get: 'getInt8' },
    uint16: { size: 2, array: Uint16Array, get: 'getUint16' },
    int16: { size: 2, array: Int16Array, get: 'getInt16' },
    float32: { size: 4, array: Float32Array, get: 'getFloat32' },
};

/** How far from equal two scale factors may be, and how far from a power of two one may be (a fraction). */
const TOLERANCE = 0.01;

/** The axes before y and x, in the order they may appear. */
const ROLES = [
    { role: 'time', fits: a => a.type === 'time' },
    { role: 'channel', fits: a => a.type === 'channel' },
    { role: 'z', fits: a => a.name === 'z' && (a.type === 'space' || a.type === undefined) },
];

/** The axis indices of a group (rank 2 to 5), or null when its axes are not an image's. */
function axisRoles(axes) {
    const n = axes.length;
    if (n < 2 || n > 5) return null;
    const spatial = (a, name) => a?.name === name && (a.type === 'space' || a.type === undefined);
    if (!spatial(axes[n - 2], 'y') || !spatial(axes[n - 1], 'x')) return null;
    const found = { time: null, channel: null, z: null };
    let next = 0;
    for (let i = 0; i < n - 2; i++) {
        const at = ROLES.findIndex((r, k) => k >= next && r.fits(axes[i]));
        if (at < 0) return null;
        found[ROLES[at].role] = i;
        next = at + 1;
    }
    return found;
}

/**
 * The levels of a store that serve map zooms, and what the viewer needs to know of the store.
 * @param {ReturnType<import('./ZarrVolume.js').parseGroup>} group
 * @param {Array<ReturnType<import('./ZarrVolume.js').parseArray>>} arrays - the datasets' arrays, finest first
 * @param {{imageSizePx: number[], maxZoom: number, sliceCount?: number}} descriptor - the asset's `image_size_px`
 *   [width, height], `max_zoom`, and the stack's slice count when it has one
 * @returns {{levels: Array<{zoom: number, path: string, width: number, height: number, factor: number, meta: object}|undefined>,
 *   minZoom: number, maxZoom: number, channelAxis: number|null, sliceAxis: number|null, channelCount: number,
 *   sliceCount: number, dtype: string, notes: string[]}} levels[zoom], undefined where no level serves that zoom
 * @throws {Error} 'unsupported axes: <names>', 'a time axis of size above 1 is not supported', 'the store is
 *   <w> x <h> pixels, the descriptor says <w> x <h>', 'the store has <n> slices, the descriptor says <m>', or
 *   a refusal of the finest level's chunking
 */
export function imageLevels(group, arrays, { imageSizePx, maxZoom, sliceCount }) {
    const { axes, datasets } = group.multiscale;
    const roles = axisRoles(axes);
    if (!roles || !arrays.length || arrays.length !== datasets.length || arrays[0].shape.length !== axes.length) {
        throw new Error(`unsupported axes: ${axes.map(a => a.name).join(', ')}`);
    }
    const rank = axes.length;
    const first = arrays[0];
    if (roles.time !== null && first.shape[roles.time] !== 1) throw new Error('a time axis of size above 1 is not supported');
    const channelAxis = roles.channel;
    const sliceAxis = roles.z !== null && first.shape[roles.z] > 1 ? roles.z : null;
    const [width, height] = [first.shape[rank - 1], first.shape[rank - 2]];
    if (imageSizePx[0] !== width || imageSizePx[1] !== height) {
        throw new Error(`the store is ${width} x ${height} pixels, the descriptor says ${imageSizePx[0]} x ${imageSizePx[1]}`);
    }
    if (sliceAxis !== null && sliceCount !== first.shape[sliceAxis]) {
        throw new Error(`the store has ${first.shape[sliceAxis]} slices, the descriptor says ${sliceCount}`);
    }
    const levels = new Array(maxZoom + 1);
    const notes = [];
    const scale0 = datasets[0].scale;
    arrays.forEach((meta, i) => {
        const path = datasets[i].path;
        const skip = reason => {
            if (i === 0) throw new Error(`unsupported chunking: ${reason}`);
            notes.push(`level ${path} is skipped: ${reason}`);
        };
        // The chunk of a channel, time or slice axis must be one value wide, or a chunk holds several images.
        const spanning = [roles.time, channelAxis, sliceAxis].some(a => a !== null && meta.shape[a] > 1 && meta.chunk[a] !== 1);
        if (spanning) return skip('its chunks span more than one channel or slice');
        let k = 0;
        let factor = 1;
        if (i > 0) {
            const same = meta.shape.length === rank && meta.dtype === first.dtype
                && (channelAxis === null || meta.shape[channelAxis] === first.shape[channelAxis]);
            if (!same) return skip('its shape or data type differs from the finest level');
            const s = datasets[i].scale;
            const fy = s[rank - 2] / scale0[rank - 2];
            const fx = s[rank - 1] / scale0[rank - 1];
            if (!(fy > 0 && fx > 0 && Number.isFinite(fy) && Number.isFinite(fx))) return skip('its scale is not positive');
            if (Math.abs(fx - fy) > TOLERANCE * Math.max(fx, fy)) return skip('its factors differ on y and x');
            factor = (fx + fy) / 2;
            k = Math.round(Math.log2(factor));
            if (Math.abs(factor / 2 ** k - 1) > TOLERANCE) return skip('its factor is not a power of two');
            if (k <= 0) return skip('it is not coarser than the finest level');
            if (sliceAxis !== null && (meta.shape[sliceAxis] !== first.shape[sliceAxis]
                || Math.abs(s[sliceAxis] / scale0[sliceAxis] - 1) > TOLERANCE)) return skip('its slice axis is reduced');
            factor = 2 ** k;
        }
        const zoom = maxZoom - k;
        if (zoom < 0) return undefined;   // the map never shows it
        levels[zoom] = { zoom, path, width: meta.shape[rank - 1], height: meta.shape[rank - 2], factor, meta };
        return undefined;
    });
    const minZoom = levels.findIndex(l => l !== undefined);
    return {
        levels, minZoom, maxZoom, channelAxis, sliceAxis,
        channelCount: channelAxis === null ? 1 : first.shape[channelAxis],
        sliceCount: sliceAxis === null ? 1 : first.shape[sliceAxis],
        dtype: first.dtype, notes,
    };
}

/**
 * The level that draws a map zoom: the kept level with the largest zoom at or below it, else the coarsest.
 * @returns {{level: object, enlarge: number}} enlarge = 2^(zoom - level.zoom), at least 1
 */
export function levelFor(table, zoom) {
    let at = Math.min(zoom, table.maxZoom);
    while (at > table.minZoom && !table.levels[at]) at--;
    const level = table.levels[Math.max(at, table.minZoom)];
    return { level, enlarge: Math.max(1, 2 ** (zoom - level.zoom)) };
}

/**
 * The chunks a tile needs and where their pixels go. Tile (x, y) of `tile` map pixels shows level pixels
 * x * tile / enlarge up to (x + 1) * tile / enlarge, clipped to the image.
 * @param {{width: number, height: number, meta: {chunk: number[]}}} level
 * @param {number} enlarge - the level's magnification at the tile's zoom (a power of two)
 * @returns {Array<{cy: number, cx: number, sx: number, sy: number, w: number, h: number, dx: number, dy: number}>}
 *   the chunk's grid position (rows, columns), the source rectangle in the chunk (sx, sy, w, h in level
 *   pixels) and its destination in the tile (dx, dy in tile pixels, w * enlarge wide); none when the tile
 *   lies outside the image
 */
export function tilePieces(level, enlarge, x, y, tile = 512) {
    const rank = level.meta.chunk.length;
    const chunkH = level.meta.chunk[rank - 2];
    const chunkW = level.meta.chunk[rank - 1];
    const left = x * tile / enlarge;
    const top = y * tile / enlarge;
    const c0 = Math.max(0, Math.floor(left));
    const c1 = Math.min(level.width, Math.ceil((x + 1) * tile / enlarge));
    const r0 = Math.max(0, Math.floor(top));
    const r1 = Math.min(level.height, Math.ceil((y + 1) * tile / enlarge));
    const pieces = [];
    if (c0 >= c1 || r0 >= r1) return pieces;
    for (let cy = Math.floor(r0 / chunkH); cy <= Math.floor((r1 - 1) / chunkH); cy++) {
        const ra = Math.max(r0, cy * chunkH);
        const rb = Math.min(r1, (cy + 1) * chunkH);
        for (let cx = Math.floor(c0 / chunkW); cx <= Math.floor((c1 - 1) / chunkW); cx++) {
            const ca = Math.max(c0, cx * chunkW);
            const cb = Math.min(c1, (cx + 1) * chunkW);
            pieces.push({ cy, cx, sx: ca - cx * chunkW, sy: ra - cy * chunkH, w: cb - ca, h: rb - ra, dx: (ca - left) * enlarge, dy: (ra - top) * enlarge });
        }
    }
    return pieces;
}

/**
 * Where a chunk of one channel and slice is stored.
 * @param {{channelAxis: number|null, sliceAxis: number|null}} table
 * @param {{path: string, meta: object}} level
 * @param {number} channel
 * @param {number} slice - ignored without a slice axis
 * @param {number} cy - the chunk's row in the level's chunk grid
 * @param {number} cx - its column
 * @returns {{file: string, entry: number|null, entries: number|null, bytes: number, width: number}} the file under
 *   the store (the shard's, when sharded), the inner chunk's position in the shard's index (C order over all axes
 *   of the shard's inner grid) and the index's length, the chunk's decoded length (edge chunks are stored whole)
 *   and its row length in values
 */
export function chunkRef(table, level, channel, slice, cy, cx) {
    const { meta } = level;
    const rank = meta.shape.length;
    const at = new Array(rank).fill(0);
    at[rank - 2] = cy;
    at[rank - 1] = cx;
    if (table.channelAxis !== null) at[table.channelAxis] = channel;
    if (table.sliceAxis !== null) at[table.sliceAxis] = slice;
    const bytes = meta.chunk.reduce((n, c) => n * c, DTYPES[meta.dtype].size);
    const width = meta.chunk[rank - 1];
    if (!meta.shard) return { file: `${level.path}/${chunkKey(meta.separator, at)}`, entry: null, entries: null, bytes, width };
    const per = meta.shard.map((s, a) => s / meta.chunk[a]);
    const shard = at.map((v, a) => Math.floor(v / per[a]));
    let entry = 0;
    at.forEach((v, a) => { entry = entry * per[a] + (v % per[a]); });
    return {
        file: `${level.path}/${chunkKey(meta.separator, shard)}`, entry, entries: per.reduce((n, p) => n * p, 1), bytes, width,
    };
}

/**
 * A chunk's bytes (after any compressor) as the array's values.
 * @param {Uint8Array} bytes
 * @param {{dtype: string, endian: string}} meta
 * @returns {Uint8Array|Int8Array|Uint16Array|Int16Array|Float32Array}
 */
export function typedChunk(bytes, meta) {
    const { size, array, get } = DTYPES[meta.dtype];
    const n = Math.floor(bytes.byteLength / size);
    if (size === 1) return new array(bytes.buffer, bytes.byteOffset, n);
    if (meta.endian !== 'big') {
        const aligned = bytes.byteOffset % size === 0 ? bytes : bytes.slice();   // a view must start on a value
        return new array(aligned.buffer, aligned.byteOffset, n);
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new array(n);
    for (let i = 0; i < n; i++) out[i] = view[get](i * size, false);
    return out;
}

/** A channel's display window: for `uint8` the data itself (the asset's window is an input range), else the asset's, the store's, the type's. */
export function displayWindow(asset, omeroChannel, dtype) {
    return windowOf(dtype === 'uint8' ? {} : asset, omeroChannel, dtype);
}

/** The range a window slider moves over: the store's omero `min`, `max` when both are numbers, else the type's range (a float's display window). */
export function windowRange(omeroChannel, dtype) {
    const w = omeroChannel?.window;
    if (Number.isFinite(w?.min) && Number.isFinite(w?.max)) return [w.min, w.max];
    return windowOf({}, dtype === 'float32' ? omeroChannel : null, dtype);
}

/** One value on 0..255 through a window: floor((v - lo) / (hi - lo) * 255 + 0.5) clamped, NaN 0; hi <= lo: 255 above lo, else 0. */
function grey(v, lo, hi) {
    const u = hi > lo ? Math.round((v - lo) / (hi - lo) * 255) : (v > lo ? 255 : 0);
    return u > 0 ? (u >= 255 ? 255 : u) : 0;   // NaN fails u > 0: 0
}

/**
 * The shading of a data type through a window.
 * @param {string} dtype
 * @param {number[]} window - [lo, hi] in stored units
 * @returns {{table: Uint8Array|null, bias: number, window: number[]}} a table over every value of an integer
 *   type (index value + bias; bias 128 or 32768 for the signed ones), null for float32 (mapped per pixel)
 */
export function makeShade(dtype, window) {
    const [lo, hi] = window;
    if (dtype === 'float32') return { table: null, bias: 0, window: [lo, hi] };
    const size = DTYPES[dtype].size === 1 ? 256 : 65536;
    const bias = dtype === 'int8' || dtype === 'int16' ? size / 2 : 0;
    const table = new Uint8Array(size);
    for (let i = 0; i < size; i++) table[i] = grey(i - bias, lo, hi);
    return { table, bias, window: [lo, hi] };
}

/** The grey byte of one stored value. */
export function shadeValue(shade, v) {
    return shade.table ? shade.table[v + shade.bias] : grey(v, shade.window[0], shade.window[1]);
}

/**
 * Paint a tile's pieces into RGBA bytes: grey in R, G and B, alpha 255 inside the image and 0 outside it,
 * each source pixel `enlarge` pixels square (nearest neighbour). The tile is cleared first.
 * @param {Uint8ClampedArray} rgba - tile * tile * 4 bytes
 * @param {number} tile
 * @param {Array<object>} pieces - tilePieces' pieces, each with `data` (the chunk's values, or null for a hole),
 *   `width` (the chunk's row length) and `fill` (the value of a hole)
 * @param {number} enlarge
 * @param {{table: Uint8Array|null, bias: number, window: number[]}} shade
 */
export function paintTile(rgba, tile, pieces, enlarge, shade) {
    rgba.fill(0);
    for (const p of pieces) {
        const hole = p.data ? 0 : shadeValue(shade, p.fill);
        for (let j = 0; j < p.h; j++) {
            const y0 = Math.max(0, p.dy + j * enlarge);
            const y1 = Math.min(tile, p.dy + (j + 1) * enlarge);
            for (let i = 0; i < p.w; i++) {
                const g = p.data ? shadeValue(shade, p.data[(p.sy + j) * p.width + p.sx + i]) : hole;
                const x0 = Math.max(0, p.dx + i * enlarge);
                const x1 = Math.min(tile, p.dx + (i + 1) * enlarge);
                for (let y = y0; y < y1; y++) {
                    for (let x = x0, at = (y * tile + x0) * 4; x < x1; x++, at += 4) {
                        rgba[at] = g;
                        rgba[at + 1] = g;
                        rgba[at + 2] = g;
                        rgba[at + 3] = 255;
                    }
                }
            }
        }
    }
}

/**
 * The chunk and the index in it of a pixel.
 * @param {{factor: number, meta: {chunk: number[]}}} level
 * @param {number} col - the column at full resolution
 * @param {number} row - the row at full resolution
 * @returns {{cy: number, cx: number, offset: number}} the chunk's grid position and the index of the pixel in
 *   the chunk's values (see typedChunk)
 */
export function pixelRef(level, col, row) {
    const rank = level.meta.chunk.length;
    const chunkH = level.meta.chunk[rank - 2];
    const chunkW = level.meta.chunk[rank - 1];
    const c = Math.floor(col / level.factor);
    const r = Math.floor(row / level.factor);
    return { cy: Math.floor(r / chunkH), cx: Math.floor(c / chunkW), offset: (r % chunkH) * chunkW + (c % chunkW) };
}
