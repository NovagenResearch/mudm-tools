/**
 * OME-Zarr volumes — the small subset of OME-NGFF 0.5 on Zarr v3 the volume layer reads, as pure
 * functions over parsed JSON and bytes (no three.js, no fetch: VolumeLayer.js does the fetching).
 *
 * A store is an OME-Zarr image group: `zarr.json` with `attributes.ome.multiscales[0]` (axes and
 * datasets, finest first, each with its `scale` and `translation`), optionally `attributes.ome.omero`
 * (channel labels, colours, windows) and `attributes.mudm.ranges` (the path of a companion group
 * holding each inner chunk's min and max per dataset, for skipping chunks that cannot show). Each
 * dataset is a Zarr v3 array whose last three axes are slice, row and column (z, y, x), whatever their
 * names: rank 3 has no channel axis, rank 4 has the channel axis first, rank 5 a time axis of size 1
 * then the channel axis.
 *
 * Read: `chunk_grid` regular; `chunk_key_encoding` default (separator '/' or '.'); data types uint8,
 * int8, uint16, int16, float32; codecs `bytes` optionally followed by one compressor (`gzip`, `blosc`
 * or `zstd`; blosc only with zstd, lz4 or lz4hc inside and byte shuffle or none), or `sharding_indexed`
 * whose inner codecs are those and whose index codecs are `bytes` optionally followed by `crc32c`. The
 * array reports the compressor (parseArray's `compressor`); both viewers decode all three through
 * ZarrDecode.js.
 * Not read: Zarr v2 (OME-NGFF 0.4), transpose and every other codec.
 *
 * Levels: zoom 0 is the coarsest dataset (the last), zoom levels.length - 1 the finest (dataset 0),
 * as the bricks number them. Level i's placement relative to level 0, per space axis: f = s_i / s_0
 * and h = (t_i - t_0) / s_0 (s the dataset's scale, t its translation, zero when absent), so its
 * voxel j is centred at the finest level's index f * j + h.
 *
 * Display values: uint8 voxels are shown as stored; every other type is mapped onto 0..255 through a
 * window [lo, hi] (round((v - lo) / (hi - lo) * 255), clamped, NaN to 0), so the textures stay one
 * byte per voxel.
 */

/** The media type of a raster asset whose voxels are an OME-Zarr image group. */
export const OME_ZARR_MEDIA_TYPE = 'application/vnd.ome.zarr';

/** The data types read, with their byte size, DataView getter and default window (the type's range; floats 0..1). */
const DTYPES = {
    uint8: { size: 1, get: 'getUint8', range: [0, 255] },
    int8: { size: 1, get: 'getInt8', range: [-128, 127] },
    uint16: { size: 2, get: 'getUint16', range: [0, 65535] },
    int16: { size: 2, get: 'getInt16', range: [-32768, 32767] },
    float32: { size: 4, get: 'getFloat32', range: [0, 1] },
};

/** The sentinel of a shard index entry whose chunk is not stored (both words 2^64 - 1). */
const MISSING = 0xffffffffffffffffn;

/**
 * The transform of one type ('scale' or 'translation') in a list of coordinate transformations, as
 * numbers, or null when the list has none.
 */
function transformOf(transforms, type) {
    const t = (transforms ?? []).find(x => x?.type === type);
    const values = t?.[type];
    return Array.isArray(values) ? values.map(Number) : null;
}

/**
 * Parse an OME-Zarr image group's `zarr.json`.
 * @param {object} json - the group's parsed `zarr.json`
 * @returns {{multiscale: {axes: Array<{name: string, type: string, unit: string}>,
 *   datasets: Array<{path: string, scale: number[], translation: number[]}>},
 *   channels: Array<{label: string, color: string, window: object}>|null, rangesPath: string|null}}
 *   each dataset's scale (ones when absent) and translation (zeros when absent) have one entry per axis
 * @throws {Error} 'not an OME-Zarr image group', 'OME-Zarr on Zarr v2 is not supported (only 0.5 on
 *   Zarr v3)' or 'the store has no levels'
 */
export function parseGroup(json) {
    if (!json || typeof json !== 'object') throw new Error('not an OME-Zarr image group');
    if (json.zarr_format !== 3) throw new Error('OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)');
    const ome = json.attributes?.ome;
    const ms = Array.isArray(ome?.multiscales) ? ome.multiscales[0] : null;
    if (!ms || typeof ms !== 'object') throw new Error('not an OME-Zarr image group');
    const axes = (Array.isArray(ms.axes) ? ms.axes : []).map(a => ({ name: a?.name, type: a?.type, unit: a?.unit }));
    if (!Array.isArray(ms.datasets) || ms.datasets.length === 0) throw new Error('the store has no levels');
    const datasets = ms.datasets.map(d => {
        const transforms = d?.coordinateTransformations;
        const scale = transformOf(transforms, 'scale');
        const translation = transformOf(transforms, 'translation');
        const rank = scale?.length ?? translation?.length ?? axes.length;
        return {
            path: String(d?.path ?? ''),
            scale: scale ?? new Array(rank).fill(1),
            translation: translation ?? new Array(rank).fill(0),
        };
    });
    const omero = ome.omero?.channels;
    const channels = Array.isArray(omero)
        ? omero.map(c => ({ label: c?.label, color: c?.color, window: c?.window ?? null }))
        : null;
    const ranges = json.attributes?.mudm?.ranges;
    return { multiscale: { axes, datasets }, channels, rangesPath: typeof ranges === 'string' && ranges ? ranges : null };
}

/** The compressors a chain may end in (at most one). */
const COMPRESSORS = ['gzip', 'blosc', 'zstd'];

/** The compressors a blosc frame may hold inside (the ones ZarrDecode.js decodes). */
const BLOSC_INNER = ['zstd', 'lz4', 'lz4hc'];

/**
 * The codec list `codecs` as {endian, gzip, compressor}: `bytes` (its endianness, little by default),
 * then optionally one compressor (`gzip`, `blosc` with zstd, lz4 or lz4hc inside and not bit-shuffled,
 * `zstd`).
 */
function parseCodecs(codecs) {
    if (!Array.isArray(codecs) || codecs.length === 0) throw new Error('unsupported Zarr codec: none');
    const [bytes, ...rest] = codecs;
    if (bytes?.name !== 'bytes') throw new Error(`unsupported Zarr codec: ${bytes?.name}`);
    const endian = bytes.configuration?.endian ?? 'little';
    if (endian !== 'little' && endian !== 'big') throw new Error(`unsupported Zarr codec: bytes (${endian})`);
    let compressor = null;
    for (const c of rest) {
        if (!COMPRESSORS.includes(c?.name) || compressor) throw new Error(`unsupported Zarr codec: ${c?.name}`);
        if (c.name === 'blosc' && c.configuration?.shuffle === 'bitshuffle') throw new Error('unsupported Zarr codec: blosc (bitshuffle)');
        if (c.name === 'blosc' && !BLOSC_INNER.includes(c.configuration?.cname)) {
            throw new Error(`unsupported Zarr codec: blosc (${c.configuration?.cname})`);
        }
        compressor = c.name;
    }
    return { endian, gzip: compressor === 'gzip', compressor };
}

/**
 * Parse a Zarr v3 array's `zarr.json` into what the reader needs.
 * @param {object} json - the array's parsed `zarr.json`
 * @param {string} [name='the array'] - the array in messages, e.g. 'level 0'
 * @returns {{shape: number[], chunk: number[], shard: number[]|null, dtype: string, endian: string,
 *   gzip: boolean, compressor: null|'gzip'|'blosc'|'zstd', indexLocation: string|null, indexCrc: boolean, indexEndian: string|null,
 *   separator: string, fillValue: number}} chunk is the inner chunk (the stored unit), shard the outer
 *   chunk of a sharded array (one file each) or null; indexLocation 'end' or 'start' (sharded only)
 * @throws {Error} 'unsupported Zarr codec: <name>' (also a second compressor,
 *   'unsupported Zarr codec: blosc (bitshuffle)' and 'unsupported Zarr codec: blosc (<compressor inside>)'),
 *   'unsupported Zarr data type: <type>',
 *   'unsupported chunk key encoding', '<name> is not a Zarr array' (no object, or no shape), or the v2
 *   message for zarr_format other than 3
 */
export function parseArray(json, name = 'the array') {
    if (!json || typeof json !== 'object') throw new Error(`${name} is not a Zarr array`);
    if (json.zarr_format !== 3) throw new Error('OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)');
    const shape = json.shape;
    if (!Array.isArray(shape) || !shape.every(n => Number.isInteger(n) && n >= 0)) {
        throw new Error(`${name} is not a Zarr array: its shape is not a list of sizes`);
    }
    const dtype = json.data_type;
    if (typeof dtype !== 'string' || !DTYPES[dtype]) throw new Error(`unsupported Zarr data type: ${typeof dtype === 'string' ? dtype : JSON.stringify(dtype)}`);
    const grid = json.chunk_grid;
    const outer = grid?.configuration?.chunk_shape;
    if (grid?.name !== 'regular' || !Array.isArray(outer) || outer.length !== shape.length) {
        throw new Error(`unsupported Zarr chunk grid: ${grid?.name}`);
    }
    const keys = json.chunk_key_encoding;
    const separator = keys?.configuration?.separator ?? '/';
    if (keys?.name !== 'default' || (separator !== '/' && separator !== '.')) throw new Error('unsupported chunk key encoding');
    const codecs = json.codecs;
    let chunk = outer, shard = null, indexLocation = null, indexCrc = false, indexEndian = null, endian, gzip, compressor;
    if (Array.isArray(codecs) && codecs.length === 1 && codecs[0]?.name === 'sharding_indexed') {
        const config = codecs[0].configuration ?? {};
        const inner = config.chunk_shape;
        if (!Array.isArray(inner) || inner.length !== shape.length || inner.some((c, a) => !(c > 0) || outer[a] % c !== 0)) {
            throw new Error('unsupported Zarr codec: sharding_indexed');
        }
        ({ endian, gzip, compressor } = parseCodecs(config.codecs));
        const index = config.index_codecs ?? [{ name: 'bytes', configuration: { endian: 'little' } }, { name: 'crc32c' }];
        const [ib, ...irest] = index;
        if (ib?.name !== 'bytes') throw new Error(`unsupported Zarr codec: ${ib?.name}`);
        indexEndian = ib.configuration?.endian ?? 'little';
        if (indexEndian !== 'little' && indexEndian !== 'big') throw new Error(`unsupported Zarr codec: bytes (${indexEndian})`);
        for (const c of irest) {
            if (c?.name === 'crc32c' && !indexCrc) indexCrc = true;
            else throw new Error(`unsupported Zarr codec: ${c?.name}`);
        }
        indexLocation = config.index_location ?? 'end';
        if (indexLocation !== 'end' && indexLocation !== 'start') throw new Error(`unsupported Zarr codec: sharding_indexed (${indexLocation})`);
        chunk = inner;
        shard = outer;
    } else {
        ({ endian, gzip, compressor } = parseCodecs(codecs));
    }
    return {
        shape: [...shape], chunk: [...chunk], shard: shard ? [...shard] : null, dtype, endian, gzip, compressor,
        indexLocation, indexCrc, indexEndian, separator, fillValue: fillValueOf(json.fill_value, dtype),
    };
}

/** A Zarr v3 fill value as a number: a number, 'NaN', 'Infinity', '-Infinity', or a float's bits as '0x...'. */
function fillValueOf(value, dtype) {
    if (typeof value === 'number') return value;
    if (value === 'NaN') return NaN;
    if (value === 'Infinity') return Infinity;
    if (value === '-Infinity') return -Infinity;
    if (typeof value === 'string' && /^0x[0-9a-f]+$/i.test(value) && dtype === 'float32') {
        const view = new DataView(new ArrayBuffer(4));
        view.setUint32(0, parseInt(value.slice(2), 16));
        return view.getFloat32(0);
    }
    return 0;
}

/**
 * The level table of a store: one entry per dataset, keyed by zoom (0 the coarsest dataset, the last).
 * @param {ReturnType<typeof parseGroup>} group
 * @param {Array<ReturnType<typeof parseArray>>} arrays - the datasets' arrays in the group's order, finest first
 * @returns {{levels: Array<{path: string, dims: number[], chunk: number[], shard: number[]|null,
 *   scale: number[], offset: number[], meta: object}>, channelAxis: number|null, channelCount: number}}
 *   dims [nx, ny, nz], chunk [cx, cy, cz] and shard [sx, sy, sz] are the last three axes reversed;
 *   scale [fx, fy, fz] and offset [hx, hy, hz] place the level relative to the finest; meta is its array
 * @throws {Error} on a rank outside 3..5, a time axis above 1, levels of different ranks or channel
 *   counts, or a scale ratio that is not finite and positive ('the store's levels do not nest')
 */
export function levelTable(group, arrays) {
    const datasets = group.multiscale.datasets;
    if (!arrays.length || arrays.length !== datasets.length) throw new Error('the store has no levels');
    const rank = arrays[0].shape.length;
    if (rank < 3 || rank > 5) throw new Error(`unsupported rank ${rank}: expected 3 to 5 axes`);
    const channelAxis = rank === 3 ? null : rank - 4;
    const channelCount = channelAxis === null ? 1 : arrays[0].shape[channelAxis];
    for (const a of arrays) {
        if (a.shape.length !== rank) throw new Error("the store's levels do not nest");
        if (rank === 5 && a.shape[0] !== 1) throw new Error('a time axis of size above 1 is not supported');
        if (channelAxis !== null && a.shape[channelAxis] !== channelCount) throw new Error("the store's levels do not nest");
    }
    const space = values => values.slice(-3).reverse();   // (z, y, x) -> [x, y, z]
    const s0 = space(datasets[0].scale);
    const t0 = space(datasets[0].translation);
    const levels = new Array(arrays.length);
    arrays.forEach((meta, i) => {
        const s = space(datasets[i].scale);
        const t = space(datasets[i].translation);
        const scale = s.map((v, a) => v / s0[a]);
        const offset = t.map((v, a) => (v - t0[a]) / s0[a]);
        if (scale.length !== 3 || !scale.every(f => Number.isFinite(f) && f > 0) || !offset.every(Number.isFinite)) {
            throw new Error("the store's levels do not nest");
        }
        levels[arrays.length - 1 - i] = {
            path: datasets[i].path,
            dims: space(meta.shape),
            chunk: space(meta.chunk),
            shard: meta.shard ? space(meta.shard) : null,
            scale,
            offset,
            meta,
        };
    });
    return { levels, channelAxis, channelCount };
}

/**
 * The zoom to load from a level table: from the finest down, the first level with every axis at most
 * max3DTextureSize and at most levelBudgetBytes voxels (one byte each); 0 when none finer fits.
 * @param {Array<{dims: number[]}>} levels - levels[zoom], zoom 0 the coarsest
 * @param {{max3DTextureSize: number, levelBudgetBytes: number}} limits
 * @returns {number}
 */
export function chooseLevel(levels, { max3DTextureSize, levelBudgetBytes }) {
    for (let zoom = levels.length - 1; zoom > 0; zoom--) {
        const [nx, ny, nz] = levels[zoom].dims;
        if (Math.max(nx, ny, nz) <= max3DTextureSize && nx * ny * nz <= levelBudgetBytes) return zoom;
    }
    return 0;
}

/**
 * A chunk's key under the default chunk key encoding: 'c', then the indices, each after the separator.
 * @param {string} separator - '/' or '.'
 * @param {number[]} indices - the chunk's (or, sharded, the shard's) grid position in array axis order
 * @returns {string}
 */
export function chunkKey(separator, indices) {
    return 'c' + separator + indices.join(separator);
}

/**
 * The byte length of a shard's index: 16 bytes per inner chunk (offset and length, uint64 each),
 * plus 4 when the index ends in a crc32c checksum.
 * @param {{indexCrc: boolean}} meta - the array (parseArray)
 * @param {number} chunksPerShard
 * @returns {number}
 */
export function shardIndexLength(meta, chunksPerShard) {
    return 16 * chunksPerShard + (meta.indexCrc ? 4 : 0);
}

/**
 * A shard index's entries in C order of the shard's inner chunk grid: {offset, length} in bytes from the
 * shard file's start; a chunk not stored (the sentinel, both words 2^64 - 1) gives {offset: 0, length: 0}.
 * The checksum after the entries, when there is one, is not checked.
 * @param {ArrayBuffer|Uint8Array} buffer - the index bytes (the entries first)
 * @param {number} n - the inner chunks per shard
 * @param {boolean} [littleEndian=true]
 * @returns {Array<{offset: number, length: number}>}
 */
export function parseShardIndex(buffer, n, littleEndian = true) {
    const view = buffer instanceof ArrayBuffer
        ? new DataView(buffer)
        : new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    if (view.byteLength < 16 * n) throw new Error('the shard index is truncated');
    const entries = new Array(n);
    for (let i = 0; i < n; i++) {
        const offset = view.getBigUint64(16 * i, littleEndian);
        const length = view.getBigUint64(16 * i + 8, littleEndian);
        entries[i] = offset === MISSING && length === MISSING
            ? { offset: 0, length: 0 }
            : { offset: Number(offset), length: Number(length) };
    }
    return entries;
}

/**
 * One stored value on the display scale (0..255): uint8 as it is (clamped and rounded); every other type
 * through the window, round((v - lo) / (hi - lo) * 255) clamped to 0..255, NaN to 0 (a window with hi
 * at or below lo shows values above lo as 255).
 * @param {number} v
 * @param {string} dtype
 * @param {number[]} window - [lo, hi]
 * @returns {number}
 */
export function displayValue(v, dtype, [lo, hi]) {
    if (dtype === 'uint8') return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
    const u = hi > lo ? Math.round((v - lo) / (hi - lo) * 255) : (v > lo ? 255 : 0);
    if (Number.isNaN(u)) return 0;
    return u <= 0 ? 0 : u >= 255 ? 255 : u;
}

/**
 * A chunk's decoded voxels on the display scale, one byte each in the chunk's own order: uint8 as stored
 * (a view of the same bytes); other types read with the array's endianness and mapped through the window
 * (displayValue).
 * @param {ArrayBuffer|Uint8Array} buffer - the chunk's bytes after any gzip
 * @param {{dtype: string, endian: string}} meta - the array (parseArray)
 * @param {number[]} window - [lo, hi] in stored units (windowOf); unused for uint8
 * @returns {Uint8Array}
 */
export function decodeChunk(buffer, meta, window) {
    const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : buffer;
    if (meta.dtype === 'uint8') return bytes;
    const { size, get } = DTYPES[meta.dtype];
    if (bytes.byteLength % size !== 0) return new Uint8Array(0);   // not whole values: the caller's size check fails
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const little = meta.endian !== 'big';
    const n = bytes.byteLength / size;
    const out = new Uint8Array(n);
    const [lo, hi] = window;
    const span = hi - lo;
    for (let i = 0; i < n; i++) {
        const v = view[get](i * size, little);
        // displayValue's mapping, inline: round((v - lo) / (hi - lo) * 255), clamped, NaN to 0.
        const u = span > 0 ? Math.round((v - lo) / span * 255) : (v > lo ? 255 : 0);
        out[i] = u > 0 ? (u >= 255 ? 255 : u) : 0;   // NaN fails u > 0: 0
    }
    return out;
}

/**
 * A channel's window [lo, hi] in stored units: the asset's `mudm:window`, else the store's `omero`
 * window (`start`, `end`) of that channel, else the data type's range (floats 0..1).
 * @param {object} asset - the raster asset
 * @param {{window: object}|null|undefined} channel - the store's omero channel (parseGroup), if any
 * @param {string} dtype
 * @returns {number[]}
 */
export function windowOf(asset, channel, dtype) {
    const own = asset?.['mudm:window'];
    if (Array.isArray(own) && own.length === 2 && own.every(v => Number.isFinite(Number(v)))) return own.map(Number);
    const w = channel?.window;
    if (w && Number.isFinite(Number(w.start)) && Number.isFinite(Number(w.end))) return [Number(w.start), Number(w.end)];
    return [...(DTYPES[dtype]?.range ?? [0, 255])];
}
