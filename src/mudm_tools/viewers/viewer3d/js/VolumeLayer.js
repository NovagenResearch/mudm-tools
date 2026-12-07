/**
 * Volume layer — one volume: its channels' bricks, their textures, its placement and the
 * channels' state. It draws nothing itself: the VolumeSet's one ray march samples every layer's
 * visible channels (see VolumeSet.js).
 *
 * A volume is one 3D raster asset per channel (`role: "raster"`, media type
 * `application/vnd.mudm.volume-bricks` or `application/vnd.mudm.volume-shard`), all of one size: `volume_size_vx` [nx, ny, nz]
 * (columns, rows, slices at full resolution), `max_zoom` (the zoom of full resolution),
 * `tile_size` [bx, by, bz] (the brick in voxels), `href` (the brick template, with {z}, {x}, {y},
 * {d}), `mudm:range` (the template of a level's brick index, with {z}) and `mudm:window` (the
 * input range that was mapped onto 0..255). A shard asset has no `mudm:range`: its `href` has only
 * {z} and names one file per level, `<z>.shard`: a 24-byte header (magic `mudmshrd`, version 1, three
 * reserved zero bytes, the brick grid gx, gy, gd as uint32 little-endian), a directory of 14-byte
 * entries per brick in range.bin order (offset from the file start as uint64, length as uint32, min,
 * max), then the gzipped bricks in that order; it is read with HTTP byte ranges (the directory, then
 * runs of wanted bricks); a length of 0 means all zero. The caller gives the matrix: 4x4 row-major, from
 * voxel index (column, row, slice) at full resolution to world (the asset's own `multiscale`, else
 * the descriptor's).
 *
 * Levels: zoom max_zoom is full resolution; each lower zoom halves every axis (levelSize, rounding
 * up), and zoom 0 is one brick. Brick (x, y, d) of a level holds the level's voxels
 * [x*bx, min((x+1)*bx, nx)) along columns, and likewise along rows (y, by, ny) and slices (d, bz,
 * nz): uint8, column fastest, then row, then slice, cropped at the edges, gzipped. A level's
 * `range.bin` holds two bytes per brick, min then max, bricks x fastest, then y, then d.
 *
 * Loading: load() chooses one level for the whole volume (chooseLevel on the level table: the finest
 * that fits the GPU's 3D texture size and the byte budget). A channel's first enable fetches zoom 0, one brick,
 * and shows it at once; when the chosen level is finer, its bricks are then fetched in the
 * background (at most IN_FLIGHT at a time; a brick whose max is below max(1, skipBelow) is not
 * fetched and stays 0), assembled into one texture that replaces the preview, and `onChange` is
 * called. skipBelow is the set's (setSkipBelow, from its ramp: bricks that cannot show);
 * when it is lowered, the bricks of an assembled level that now reach it are fetched into that
 * level in place and the texture is re-uploaded (a refill, one at a time per channel, after any
 * assembly still running). A channel's texture is kept until dispose(). The set owns visibility
 * (its slots, at most maxSlots across the scene) and records it here through markVisible(); tint
 * and opacity changes, a level that lands and a refill call `onChange`, which the set installs to
 * repack its slots.
 *
 * OME-Zarr stores (media type `application/vnd.ome.zarr`, ZarrVolume.js): every asset of the volume
 * names a store's group folder (`href`) and its channel (`mudm:channel_index`, else its position among
 * the assets sharing that href; a rank-3 store has one channel). load() first reads the group's
 * zarr.json, each dataset's and, when the group names a ranges companion (`attributes.mudm.ranges`),
 * each level's ranges array (_openStore). Dataset i is zoom (levels - 1 - i); its chunks play the
 * bricks' part (the chunk grid is the brick grid, the companion's min and max per chunk the range.bin);
 * a sharded level is read by byte ranges (each shard's index by a suffix range, then runs of wanted
 * chunks), an unsharded one a file per chunk; a chunk or shard that answers 404 is the fill value.
 * Stored values other than uint8 are mapped onto 0..255 through the channel's window (windowOf), so
 * every texture stays one byte per voxel. A store's first enable assembles its coarsest level through
 * the common path (the preview), then the chosen level as for bricks.
 *
 * Level table: `this._levels[zoom]` = {dims [nx, ny, nz], chunk [bx, by, bz] (the brick or the
 * store's inner chunk), shard, scale [fx, fy, fz], offset [hx, hy, hz]} for zoom 0 .. maxZoom, built
 * from volume_size_vx, max_zoom and tile_size for bricks and shards (scale 2^k, offset (2^k - 1) / 2,
 * k = maxZoom - zoom) and from the store's metadata for a store (levelTable).
 *
 * Coordinate convention: voxel (i, j, k) of a level is centred at index (i, j, k) of that level,
 * so the level spans -0.5 .. n - 0.5 on each of its index axes; affineOf(name) takes the index of
 * the level in that channel's texture to world (levelMatrixOf with the level's scale and offset), and
 * `box3` is the full-resolution index box carried to world (axis-aligned around it).
 */
import * as THREE from 'three';
import {
    OME_ZARR_MEDIA_TYPE, parseGroup, parseArray, levelTable, chooseLevel, chunkKey, shardIndexLength, parseShardIndex,
    decodeChunk, displayValue, windowOf,
} from './ZarrVolume.js';
import { decodeBytes } from './ZarrDecode.js';
import { decompress } from './vendor/fzstd.mjs';

/**
 * Channel tints, 0..1 RGB: white, then the 2D viewer's channel palette in its order
 * (#ffffff, #00ffff, #ff00ff, #ffff00, #00ff00, #ff0000, #0000ff).
 */
export const PALETTE = [[1, 1, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]];

/** The most brick fetches (or shard runs) in flight while a level is assembled. */
const IN_FLIGHT = 6;

/** The cell, in voxels along each axis, of the occupancy grid a level's texture gets (occupancyOf). */
const OCC_CELL = 8;

/** The media type of a shard asset (one file per channel and level, read by byte ranges). */
export const SHARD_MEDIA_TYPE = 'application/vnd.mudm.volume-shard';

/** A shard's header and directory entry sizes, and its magic. */
const SHARD_HEADER_BYTES = 24;
const SHARD_ENTRY_BYTES = 14;
const SHARD_MAGIC = 'mudmshrd';

/** The longest span (bytes) one shard run may cover. */
const RUN_BYTES = 8 * 1024 * 1024;

/** Skipped bricks in between that a shard run still reads through (bytes at most), instead of splitting the run. */
const SKIP_FETCH_BYTES = 4096;

/** The level choice's limits when the caller gives none: voxels (bytes) per channel, and the largest 3D texture axis. */
const DEFAULT_LEVEL_BUDGET = 134217728;   // 128 MiB
const DEFAULT_MAX_3D_TEXTURE_SIZE = 2048;

/**
 * The size [nx, ny, nz] of the level at `zoom`: each axis of the full-resolution size divided by
 * 2 ** (maxZoom - zoom), rounded up.
 * @param {number[]} size - [nx, ny, nz] at full resolution (zoom maxZoom)
 * @param {number} maxZoom
 * @param {number} zoom - 0 .. maxZoom
 * @returns {number[]}
 */
export function levelSize(size, maxZoom, zoom) {
    const f = 2 ** (maxZoom - zoom);
    return size.map(n => Math.ceil(n / f));
}

/**
 * The zoom to load: from maxZoom down, the first level with every axis at most max3DTextureSize
 * and at most levelBudgetBytes voxels (one byte each). Zoom 0, one brick, is the floor: it is the
 * answer when no finer level fits.
 * @param {number[]} size - [nx, ny, nz] at full resolution
 * @param {number} maxZoom
 * @param {{max3DTextureSize: number, levelBudgetBytes: number}} limits
 * @returns {number}
 */
export function chooseZoom(size, maxZoom, { max3DTextureSize, levelBudgetBytes }) {
    for (let zoom = maxZoom; zoom > 0; zoom--) {
        const [nx, ny, nz] = levelSize(size, maxZoom, zoom);
        if (Math.max(nx, ny, nz) <= max3DTextureSize && nx * ny * nz <= levelBudgetBytes) return zoom;
    }
    return 0;
}

/**
 * Voxel index of a level to world: M · S with S = [[fx,0,0,hx], [0,fy,0,hy], [0,0,fz,hz], [0,0,0,1]],
 * so the level's voxel j along x is centred at full-resolution index fx * j + hx (and likewise along y
 * and z). Scale [1, 1, 1] and offset [0, 0, 0] give M itself.
 * @param {THREE.Matrix4} matrix4 - M, full resolution's voxel index to world
 * @param {number[]} scale - [fx, fy, fz], the level's voxel in full-resolution voxels
 * @param {number[]} offset - [hx, hy, hz], the full-resolution index of the level's voxel 0
 * @returns {THREE.Matrix4} a new matrix
 */
export function levelMatrixOf(matrix4, [fx, fy, fz], [hx, hy, hz]) {
    const s = new THREE.Matrix4().set(   // row-major arguments
        fx, 0, 0, hx,
        0, fy, 0, hy,
        0, 0, fz, hz,
        0, 0, 0, 1,
    );
    return matrix4.clone().multiply(s);   // M · S
}

/**
 * Voxel index to world for the level `levelsDown` zooms below full resolution (the bricks' 2x2x2
 * pyramid): levelMatrixOf with s = 2 ** levelsDown on every axis and h = (s - 1) / 2, so the level's
 * voxel j is centred at full-resolution index s * j + h (the middle of the s voxels it averages).
 * levelsDown 0 gives M itself.
 * @param {THREE.Matrix4} matrix4 - M, full resolution's voxel index to world
 * @param {number} levelsDown - maxZoom - zoom
 * @returns {THREE.Matrix4} a new matrix
 */
export function levelMatrix(matrix4, levelsDown) {
    const s = 2 ** levelsDown;
    const h = (s - 1) / 2;
    return levelMatrixOf(matrix4, [s, s, s], [h, h, h]);
}

/**
 * The level table of a bricks or shard volume: levels[zoom] for zoom 0 .. maxZoom, each {path: null,
 * dims (levelSize), chunk (the brick), shard: null, scale 2^k and offset (2^k - 1) / 2 on every axis,
 * k = maxZoom - zoom}.
 */
function brickLevels(size, maxZoom, brick) {
    return Array.from({ length: maxZoom + 1 }, (_, zoom) => {
        const s = 2 ** (maxZoom - zoom);
        const h = (s - 1) / 2;
        return { path: null, dims: levelSize(size, maxZoom, zoom), chunk: [...brick], shard: null, scale: [s, s, s], offset: [h, h, h] };
    });
}

/** Two stores' level tables agree: the same levels, sizes and placement. */
function sameLevels(a, b) {
    return a.length === b.length && a.every((level, zoom) => ['dims', 'scale', 'offset'].every(
        key => level[key].every((v, i) => v === b[zoom][key][i])));
}

/** A brick or range template with its {z}, {x}, {y} and {d} filled in. */
function fillTemplate(template, z, [x, y, d] = [0, 0, 0]) {
    const values = { z, x, y, d };
    return template.replace(/\{([zxyd])\}/g, (_, key) => String(values[key]));
}

/**
 * The maximum of each c x c x c cell of a level's voxels (column fastest, then row, then slice):
 * grid [gx, gy, gd] (the cells along each axis, rounded up), cell [c, c, c] and max, a Uint8Array
 * with each cell's maximum, x fastest, then y, then d. One pass over the bytes.
 */
export function cellMaxima(bytes, [nx, ny, nz], c) {
    const gx = Math.ceil(nx / c), gy = Math.ceil(ny / c), gd = Math.ceil(nz / c);
    const max = new Uint8Array(gx * gy * gd);
    let i = 0;
    for (let z = 0; z < nz; z++) {
        const slab = Math.floor(z / c) * gy;
        for (let y = 0; y < ny; y++) {
            const row = (slab + Math.floor(y / c)) * gx;
            for (let x0 = 0; x0 < nx; x0 += c) {
                const at = row + x0 / c;   // x0 is a multiple of c
                const end = Math.min(x0 + c, nx);
                let m = max[at];
                for (let x = x0; x < end; x++) {
                    const v = bytes[i++];
                    if (v > m) m = v;
                }
                max[at] = m;
            }
        }
    }
    return { grid: [gx, gy, gd], cell: [c, c, c], max };
}

export class VolumeLayer {
    constructor() {
        /** Called after a tint or opacity change, when a finer level lands and after a refill of skipped bricks; the VolumeSet sets it to repack its slots. */
        this.onChange = null;
        /** The zoom of full resolution (the assets' max_zoom; a store's levels less one); 0 when none is loaded. */
        this.maxZoom = 0;
        /** The brick [bx, by, bz] in voxels (the assets' tile_size; a store's finest inner chunk); null when none is loaded. */
        this.brick = null;
        /** The level chosen at load (chooseLevel), the one every channel ends at. */
        this.zoom = 0;
        /**
         * The fetch threshold, a uint8 value (setSkipBelow; the set's, from its ramp): a
         * level's brick is fetched only when its max is at least max(1, skipBelow), so 0 fetches every
         * brick whose max is above 0. A display setting: kept across loads and dispose().
         */
        this.skipBelow = 0;
        this._size = null;       // [nx, ny, nz] at full resolution
        this._base = null;       // the URL the templates resolve against
        this._affine = null;     // THREE.Matrix4, full resolution's voxel index -> world
        this._box3 = null;
        this._token = 0;         // bumped by dispose(): a fetch that finds it changed drops its result
        // The level table, levels[zoom] for zoom 0 .. maxZoom (see the header); empty when none is loaded. A store's
        // channels read their own store's table (the same sizes and placement; its chunks may differ).
        this._levels = [];
        // per channel, in asset order: bricks and shards {name, href, range, shard, window, visible, tint, opacity};
        // stores {name, zarr: true, store, channelIndex, window, visible, tint, opacity}
        this._channels = [];
        this._textures = new Map();   // channel name -> Data3DTexture of its current level; freed by dispose()
        this._zoomOf = new Map();     // channel name -> the zoom its texture holds
        this._pending = new Map();    // channel name -> the promise of its zoom-0 texture, while it loads
        // channel name -> its assembled level, kept for refills: {zoom, bytes (the texture's own array),
        // ranges (the level's range.bin, or the shard's min and max), entries (a shard's directory,
        // {offset, length} per brick; null for bricks), skipped (the indices of the bricks not fetched)}; none while
        // the texture is the zoom-0 preview
        this._loaded = new Map();
        // channel name -> the promise of its level work in flight (the assembly, then each refill
        // chained after it), so a refill never runs beside other work on that level; never rejects
        this._assembling = new Map();
        // channel name -> {texture, occ}: the cell maxima of the level in its texture (occupancyOf), for the
        // set's empty-space skipping; dropped when the texture is replaced or its bytes are refilled
        this._occupancy = new Map();
    }

    /**
     * Load a volume, replacing any volume loaded before, and choose its level (chooseLevel on the level
     * table) once. A store's metadata is read first (_openStore). Eager (the default): the first
     * channel's zoom 0 is fetched too (its chosen level follows in the background) and the channel
     * starts on in white. Not eager: nothing else is fetched and every channel starts off. The other
     * channels start off, their tints the palette's next colours in order; every opacity starts at 1.
     * A volume listed in several carriers (bricks or shards beside an OME-Zarr store) is drawn from the
     * first-listed kind; the assets of the other kind are dropped, with one console line. A failed eager
     * fetch rejects and leaves the layer empty; so does a store that cannot be read and a store whose
     * coarsest level exceeds max3DTextureSize or levelBudgetBytes.
     * @param {string} baseUrl - the URL the assets' `href` and `mudm:range` templates resolve against
     * @param {Array<object>} assets - the volume's raster assets, one channel each, in order: bricks or shard
     *   assets (the first gives the size), or OME-Zarr assets (the store gives the size)
     * @param {number[][]} matrix - 4x4 row-major, voxel index (column, row, slice) at full resolution to world
     * @param {{eager?: boolean, paletteOffset?: number, levelBudgetBytes?: number, max3DTextureSize?: number}} [options]
     *   paletteOffset: the palette index of the first channel's default tint; levelBudgetBytes: the most voxels
     *   (bytes) one channel's level may hold; max3DTextureSize: the GPU's largest 3D texture axis
     */
    async load(baseUrl, assets, matrix, { eager = true, paletteOffset = 0, levelBudgetBytes = DEFAULT_LEVEL_BUDGET,
                                          max3DTextureSize = DEFAULT_MAX_3D_TEXTURE_SIZE } = {}) {
        this.dispose();
        const token = this._token;
        const first = assets?.[0];
        if (!first) throw new Error('the volume lists no channel');
        const zarr = first.media_type === OME_ZARR_MEDIA_TYPE;
        if (assets.some(a => (a.media_type === OME_ZARR_MEDIA_TYPE) !== zarr)) {
            // The same volume in several carriers: the first-listed kind is drawn, the other kind's assets dropped.
            assets = assets.filter(a => (a.media_type === OME_ZARR_MEDIA_TYPE) === zarr);
            console.info('[VolumeLayer] a volume lists several carriers; drawing the first-listed kind');
        }
        if (zarr) {
            const base = new URL(baseUrl, location.href);
            // One store per distinct href (usually one for the whole volume), read before anything is set.
            const hrefs = [...new Set(assets.map(a => a.href))];
            const stores = await Promise.all(hrefs.map(href => this._openStore(new URL(href.endsWith('/') ? href : `${href}/`, base))));
            if (token !== this._token) return;   // disposed or replaced meanwhile
            const levels = stores[0].levels;
            if (stores.some(s => !sameLevels(s.levels, levels))) throw new Error("the volume's stores differ in their levels");
            if (Math.max(...levels[0].dims) > max3DTextureSize) {
                throw new Error("the store's coarsest level exceeds the GPU's 3D texture size");
            }
            // Every finer level that is chosen fits the budget; the coarsest is chosen when none does, and a store's
            // coarsest level (unlike the bricks' zoom 0, one brick) may be any size.
            const [cx, cy, cz] = levels[chooseLevel(levels, { max3DTextureSize, levelBudgetBytes })].dims;
            if (cx * cy * cz > levelBudgetBytes) {
                throw new Error("the store's coarsest level exceeds the level budget (raise ?volumeBudget=)");
            }
            const seen = new Map();   // href -> the assets naming it so far (a channel index's default)
            const channels = assets.map((asset, i) => {
                const store = stores[hrefs.indexOf(asset.href)];
                const position = seen.get(asset.href) ?? 0;
                seen.set(asset.href, position + 1);
                const own = asset['mudm:channel_index'];
                const channelIndex = store.channelAxis === null ? 0 : (Number.isInteger(own) ? own : position);
                if (channelIndex < 0 || channelIndex >= store.channelCount) {
                    throw new Error(`channel ${asset.channel} has index ${channelIndex}, beyond the store's ${store.channelCount}`);
                }
                return {
                    name: asset.channel,
                    zarr: true,
                    store,
                    channelIndex,
                    window: windowOf(asset, store.group.channels?.[channelIndex], store.dtype),
                    visible: eager && i === 0,
                    tint: [...PALETTE[(paletteOffset + i) % PALETTE.length]],
                    opacity: 1,
                };
            });
            this._base = base;
            this._levels = levels;
            this.maxZoom = levels.length - 1;
            this._size = [...levels[this.maxZoom].dims];
            this.brick = [...levels[this.maxZoom].chunk];
            this._channels = channels;
        } else {
            const size = first.volume_size_vx;
            const brick = first.tile_size;
            if (!Array.isArray(size) || size.length !== 3 || !Array.isArray(brick) || brick.length !== 3
                || !Number.isInteger(first.max_zoom)) {
                throw new Error('the bricks asset lacks volume_size_vx, max_zoom or tile_size');
            }
            this._base = new URL(baseUrl, location.href);
            this._size = [...size];
            this.maxZoom = first.max_zoom;
            this.brick = [...brick];
            this._levels = brickLevels(this._size, this.maxZoom, this.brick);
            this._channels = assets.map((asset, i) => ({
                name: asset.channel,
                href: asset.href,
                range: asset['mudm:range'],
                shard: asset.media_type === SHARD_MEDIA_TYPE,
                window: asset['mudm:window'],
                visible: eager && i === 0,
                tint: [...PALETTE[(paletteOffset + i) % PALETTE.length]],
                opacity: 1,
            }));
        }
        // The bricks' chooseZoom on the table: the finest level that fits the GPU limits.
        this.zoom = chooseLevel(this._levels, { max3DTextureSize, levelBudgetBytes });
        this._place(matrix);
        if (!eager) return;
        try {
            await this.loadTexture(first.channel);   // zoom 0 now; the chosen level follows in the background
        } catch (err) {
            if (token === this._token) this.dispose();
            throw err;
        }
    }

    /**
     * Show another level: every channel with a texture is re-assembled at `zoom` (clamped to
     * 0..maxZoom) after any work in flight on it, and replaces its texture when it lands (onChange,
     * as a finer level landing does); a level that lands after a newer request is dropped. A check
     * control: the level chosen at load is the finest that fits the GPU limits.
     * @param {number} zoom
     */
    setZoom(zoom) {
        if (!this._size) return;
        const z = Math.max(0, Math.min(this.maxZoom, Math.round(zoom)));
        if (z === this.zoom) return;
        this.zoom = z;
        for (const [name] of this._textures) {
            if (this._zoomOf.get(name) === z) continue;
            const running = this._assembling.get(name);
            this._chain(name, running ? running.then(() => this._assembleLevel(name, z)) : this._assembleLevel(name, z));
        }
    }

    /** The loaded volume's channels in asset order (copies): [{name, visible, tint, opacity}]. */
    get channels() {
        return this._channels.map(c => ({ name: c.name, visible: c.visible, tint: [...c.tint], opacity: c.opacity }));
    }

    /**
     * Record a channel's visible flag. The VolumeSet's call: it owns the slots that draw the
     * visible channels and keeps this flag in step with them. Returns false for an unknown name.
     * @param {string} name @param {boolean} on
     */
    markVisible(name, on) {
        const ch = this._channel(name);
        if (!ch) return false;
        ch.visible = !!on;
        return true;
    }

    /** @param {string} name @param {number[]} rgb - [r, g, b], each 0..1 */
    setChannelTint(name, rgb) {
        const ch = this._channel(name);
        if (!ch) return;
        ch.tint = [rgb[0], rgb[1], rgb[2]];
        this.onChange?.();
    }

    /** @param {string} name @param {number} o - 0..1 */
    setChannelOpacity(name, o) {
        const ch = this._channel(name);
        if (!ch) return;
        ch.opacity = o;
        this.onChange?.();
    }

    /** The channel's texture once its zoom 0 is in (later its chosen level), else null. */
    texture(name) {
        return this._textures.get(name) ?? null;
    }

    /**
     * Set the fetch threshold (skipBelow). A level assembled from now on fetches the bricks whose max
     * is at least max(1, value). A threshold that rises changes nothing loaded; one that falls refills
     * every channel whose assembled level skipped bricks that now reach it (_refill). A channel whose
     * level is still being assembled (the assembly keeps the threshold it started with) or refilled
     * gets its refill chained after that work, which then fetches what the threshold of that moment
     * needs. A channel with only its preview, or none, needs nothing: its assembly reads the value.
     * @param {number} value - 0..255 (the set passes 256 when nothing can show)
     */
    setSkipBelow(value) {
        this.skipBelow = value;
        const token = this._token;
        for (const { name } of this._channels) {
            const running = this._assembling.get(name);
            if (running) {
                this._chain(name, running.then(() => (token === this._token ? this._refill(name) : undefined)));
            } else if (this._wanted(name).length > 0) {
                this._chain(name, this._refill(name));
            }
        }
    }

    // --- Levels: zoom 0 at once, then the chosen level in the background ---

    /**
     * Assemble one channel's level `zoom` from its bricks (a store's chunks) and put it in the channel's
     * texture. Fetches the level's directory (range.bin, the shard's, or a store's ranges), then every
     * brick whose max is at least max(1, skipBelow), the threshold read once at the start (the others
     * stay 0, as the empty level starts; a brick whose max is 0 is all 0), through _fetchInto; a store
     * without ranges fetches every chunk and skips none, and its level starts at its windowed fill value.
     * On success the level is kept for refills (_loaded: its bytes, range.bin and the bricks skipped
     * under that threshold). Never rejects: a failure keeps the texture there was and logs one line; a
     * dispose meanwhile drops the result. Resolves with the texture when the level lands, else with
     * nothing. The preview (loadTexture's coarsest level of a store) lands whatever level is chosen,
     * calls no onChange and rejects on a failure.
     * @param {string} name
     * @param {number} zoom - 1 .. maxZoom (0 for a store's preview, or when the chosen level is 0)
     * @param {{preview?: boolean}} [options]
     */
    async _assembleLevel(name, zoom, { preview = false } = {}) {
        const token = this._token;
        const threshold = Math.max(1, this.skipBelow);   // read once: a later change refills after this lands
        const ch = this._channel(name);
        if (!ch) return;
        try {
            const level = this._levelOf(ch, zoom);
            const [nx, ny, nz] = level.dims;
            const [bx, by, bz] = level.chunk;
            const gx = Math.ceil(nx / bx);   // the level's brick grid
            const gy = Math.ceil(ny / by);
            const gd = Math.ceil(nz / bz);
            const { ranges, entries } = await this._fetchDirectory(ch, zoom);
            if (token !== this._token) return;   // disposed or replaced meanwhile: dropped
            const todo = [];      // [x, y, d] of the bricks to fetch
            const skipped = [];   // the indices of the bricks not fetched
            if (ranges) {
                if (ranges.length !== 2 * gx * gy * gd) throw new Error(`range.bin for zoom ${zoom} has the wrong size`);
                for (let d = 0; d < gd; d++) {
                    for (let y = 0; y < gy; y++) {
                        for (let x = 0; x < gx; x++) {
                            // Brick index (d * gy + y) * gx + x; its max is the second of its two bytes.
                            const index = (d * gy + y) * gx + x;
                            if (ranges[2 * index + 1] >= threshold) todo.push([x, y, d]);
                            else skipped.push(index);
                        }
                    }
                }
            } else {
                // A store without ranges: every chunk is fetched (one that is not stored is the fill value).
                for (let d = 0; d < gd; d++) for (let y = 0; y < gy; y++) for (let x = 0; x < gx; x++) todo.push([x, y, d]);
            }
            const out = new Uint8Array(nx * ny * nz);   // a brick not fetched stays 0
            if (ch.zarr) {
                const fill = displayValue(level.meta.fillValue, level.meta.dtype, ch.window);   // the store's fillValue, shown
                if (fill !== 0) out.fill(fill);
            }
            await this._fetchInto(ch, zoom, todo, out, token, entries);
            if (token !== this._token) return;   // disposed or replaced meanwhile: dropped
            if (!preview) {   // the preview lands while a finer level is chosen
                if (zoom !== this.zoom) return;      // another level was asked for meanwhile (setZoom): dropped
            }
            const texture = this._setLevel(name, zoom, out);
            this._loaded.set(name, { zoom, bytes: out, ranges, entries, skipped });   // out is the texture's own array
            if (!preview) this.onChange?.();
            return texture;
        } catch (err) {
            if (preview) throw err;   // loadTexture's caller sees it
            if (token === this._token) console.error(`[VolumeLayer] level ${zoom} of ${name} failed: ${err?.message ?? err}`);
        }
    }

    /**
     * Fetch the bricks of the channel's assembled level that were skipped and now reach the
     * threshold (_wanted) into that level's own array, in place (each brick's region is 0 until
     * then), re-upload the texture (needsUpdate), drop them from the skipped list, log their count
     * and call onChange. Runs after any other work on the level (setSkipBelow chains it), and
     * fetches only what the threshold of the moment it starts needs. Never rejects: a failure logs
     * one line and leaves the level as it was (the texture is not re-uploaded and every brick stays
     * on the skipped list, so a later refill fetches them again); a dispose meanwhile drops the result.
     * @param {string} name
     */
    async _refill(name) {
        const token = this._token;
        const ch = this._channel(name);
        const level = this._loaded.get(name);
        const wanted = this._wanted(name);
        if (!ch || !level || wanted.length === 0) return;
        try {
            const { dims: [nx, ny], chunk: [bx, by] } = this._levelOf(ch, level.zoom);
            const gx = Math.ceil(nx / bx);   // the level's brick grid, as the assembly had it
            const gy = Math.ceil(ny / by);
            // Brick index (d * gy + y) * gx + x back to [x, y, d].
            const bricks = wanted.map(index => [index % gx, Math.floor(index / gx) % gy, Math.floor(index / (gx * gy))]);
            await this._fetchInto(ch, level.zoom, bricks, level.bytes, token, level.entries);
            if (token !== this._token) return;   // disposed or replaced meanwhile: dropped
            const fetched = new Set(wanted);
            level.skipped = level.skipped.filter(index => !fetched.has(index));
            this._textures.get(name).needsUpdate = true;   // level.bytes is its array: upload it again
            this._occupancy.delete(name);                  // its cell maxima changed with the bytes
            console.info(`[VolumeLayer] ${name}: ${wanted.length} bricks refilled`);
            this.onChange?.();
        } catch (err) {
            if (token === this._token) console.error(`[VolumeLayer] refill of ${name} failed: ${err?.message ?? err}`);
        }
    }

    /**
     * The channel's texture: cached, or its zoom 0 fetched once (callers during the fetch share
     * it); when the chosen level is finer, it is then assembled in the background and replaces this
     * texture when it lands. A store's zoom 0 is its coarsest level, assembled through the common path
     * (_assembleLevel with the preview flag: one chunk for a store mudm-tools writes, every chunk of it
     * for a foreign one); when that is the chosen level too, it is kept for refills like any assembled
     * level. Resolves null for an unknown name, or when the volume was disposed or replaced meanwhile; a
     * failed zoom-0 fetch rejects (a later call tries again).
     * @param {string} name
     * @returns {Promise<THREE.Data3DTexture|null>}
     */
    loadTexture(name) {
        const ch = this._channel(name);
        if (!ch) return Promise.resolve(null);
        const cached = this._textures.get(name);
        if (cached) return Promise.resolve(cached);
        let pending = this._pending.get(name);
        if (!pending) {
            const token = this._token;
            const dims = this._levels[0].dims;   // zoom 0 is one brick: its extent is the level
            const first = ch.zarr
                ? this._assembleLevel(name, 0, { preview: true })   // a store: lands its own texture (nothing when dropped)
                : (ch.shard
                    ? this._fetchDirectory(ch, 0).then(async ({ entries }) => {   // a shard: its directory, then the one brick by range
                        const out = new Uint8Array(dims[0] * dims[1] * dims[2]);
                        await this._fetchInto(ch, 0, [[0, 0, 0]], out, token, entries);
                        return out;
                    })
                    : this._fetchBrick(ch, 0, [0, 0, 0], dims));
            pending = first.then(
                landed => {   // bricks and shards: zoom 0's bytes; a store: its texture, already in place
                    if (token !== this._token) return null;   // disposed or replaced meanwhile: dropped
                    this._pending.delete(name);
                    const texture = ch.zarr ? landed : this._setLevel(name, 0, landed);
                    // Not awaited; never rejects. Kept as the channel's work in flight: a refill chains after it.
                    if (this.zoom > 0) this._chain(name, this._assembleLevel(name, this.zoom));
                    // A store's zoom 0 that is also the chosen level: a threshold lowered while it loaded refills it.
                    else if (this._wanted(name).length > 0) this._chain(name, this._refill(name));
                    return texture;
                },
                err => {
                    if (token === this._token) this._pending.delete(name);   // a later enable tries again
                    throw err;
                },
            );
            this._pending.set(name, pending);
        }
        return pending;
    }

    /**
     * [nx, ny, nz] of the level in the channel's texture (zoom 0 while the preview shows, then the
     * chosen level); zoom 0's for a channel with no texture yet; null when none is loaded.
     * @param {string} name
     */
    dimsOf(name) {
        if (!this._size) return null;
        return [...this._levels[this._zoomOf.get(name) ?? 0].dims];
    }

    /**
     * Voxel index of the level in the channel's texture to world (levelMatrixOf with the level's scale
     * and offset from the table), a new matrix; zoom 0's for a channel with no texture yet; null when
     * none is loaded.
     * @param {string} name
     */
    affineOf(name) {
        if (!this._affine) return null;
        const level = this._levels[this._zoomOf.get(name) ?? 0];
        return levelMatrixOf(this._affine, level.scale, level.offset);
    }

    /**
     * The occupancy of the level in the channel's texture, for the set's empty-space skipping: the
     * maximum of each OCC_CELL-voxel cell of its bytes (cellMaxima: grid [gx, gy, gd], cell [c, c, c]
     * in that level's index units, max a Uint8Array x fastest, then y, then d), computed once per
     * texture and again after a refill changed the bytes. Null when the channel has no texture.
     * @param {string} name
     * @returns {{grid: number[], cell: number[], max: Uint8Array}|null}
     */
    occupancyOf(name) {
        const texture = this._textures.get(name);
        if (!texture) return null;
        const cached = this._occupancy.get(name);
        if (cached && cached.texture === texture) return cached.occ;
        const occ = cellMaxima(texture.image.data, this.dimsOf(name), OCC_CELL);
        this._occupancy.set(name, { texture, occ });
        return occ;
    }

    /** [nx, ny, nz] at full resolution (a copy), or null when none is loaded. */
    get size() {
        return this._size ? [...this._size] : null;
    }

    /** Voxel index (column, row, slice) at full resolution to world, as a copy; null when none is loaded. */
    get affine() {
        return this._affine ? this._affine.clone() : null;
    }

    /** World-space box of the volume (every level covers it), or null when none is loaded. */
    get box3() {
        return this._box3 ? this._box3.clone() : null;
    }

    /** Free every channel texture and forget the volume (skipBelow stays). The layer can load again. */
    dispose() {
        this._token++;
        for (const texture of this._textures.values()) texture.dispose();
        this._textures.clear();
        this._zoomOf.clear();
        this._levels = [];
        this._pending.clear();   // their fetches, and any level being assembled or refilled, see the new token and drop their bytes
        this._loaded.clear();
        this._assembling.clear();
        this._occupancy.clear();
        this._channels = [];
        this._size = null;
        this._base = null;
        this._affine = null;
        this._box3 = null;
        this.maxZoom = 0;
        this.brick = null;
        this.zoom = 0;
    }

    // --- Internals ---

    _channel(name) {
        return this._channels.find(c => c.name === name) ?? null;
    }

    /** The table entry of level `zoom` the channel reads: its store's, or the volume's for bricks and shards. */
    _levelOf(ch, zoom) {
        return (ch.zarr ? ch.store.levels : this._levels)[zoom];
    }

    /** Record `promise` as the channel's latest work in flight; the entry goes when it settles, unless later work replaced it. */
    _chain(name, promise) {
        this._assembling.set(name, promise);
        const settled = () => {
            if (this._assembling.get(name) === promise) this._assembling.delete(name);
        };
        promise.then(settled, settled);
    }

    /** The indices of the bricks the channel's assembled level skipped whose max is now at least max(1, skipBelow); none without one. */
    _wanted(name) {
        const level = this._loaded.get(name);
        if (!level) return [];
        const threshold = Math.max(1, this.skipBelow);
        return level.skipped.filter(index => level.ranges[2 * index + 1] >= threshold);
    }

    /**
     * Fetch the bricks `bricks` ([x, y, d] each) of level `zoom` and copy each into `out`, that
     * level's voxels (column fastest, then row, then slice): IN_FLIGHT workers each take the next
     * brick, decode it, check its length against its cropped extent and copy it row by row. Stops
     * taking bricks when the token is no longer `token` (a dispose; the caller checks it after).
     * Rejects with the first worker's failure, once every worker has stopped (the others stop after the brick
     * they have in flight), so nothing writes into `out` after it settles.
     * With `entries` (a shard's directory) the bricks, in directory order, are grouped into runs and
     * each worker takes the next run: one ranged fetch, its bytes cut per brick. A store channel's
     * bricks are its chunks, fetched as _chunkWork lays out (by shard runs, or a file each).
     */
    async _fetchInto(ch, zoom, bricks, out, token, entries = null) {
        const { dims: [nx, ny, nz], chunk: [bx, by, bz] } = this._levelOf(ch, zoom);
        const gx = Math.ceil(nx / bx);
        const gy = Math.ceil(ny / by);
        // Copy a brick into the level: its row (j, k) is ex voxels at (k * sy + j) * sx, [sx, sy] the extent it
        // was stored with (cropped at the edges for bricks; a store's full chunk, as Zarr pads edge chunks to the
        // chunk shape, so a cropped region keeps the full chunk's row stride); in the level the row starts at
        // voxel (x0, y0 + j, d0 + k), offset ((d0 + k) * ny + (y0 + j)) * nx + x0.
        const place = (x, y, d, bytes, [ex, ey, ed], [sx, sy] = [ex, ey]) => {
            const x0 = x * bx, y0 = y * by, d0 = d * bz;   // the brick's first voxel in the level
            for (let k = 0; k < ed; k++) {
                for (let j = 0; j < ey; j++) {
                    const from = (k * sy + j) * sx;
                    out.set(bytes.subarray(from, from + ex), ((d0 + k) * ny + (y0 + j)) * nx + x0);
                }
            }
        };
        const extentOf = (x, y, d) => [
            Math.min(x * bx + bx, nx) - x * bx,   // its extent, cropped at the edges
            Math.min(y * by + by, ny) - y * by,
            Math.min(d * bz + bz, nz) - d * bz,
        ];
        let next = 0;   // the next entry of the work list a worker takes
        let work;       // bricks, or (with entries) the runs of bricks; a store's chunks or shard runs
        let doOne;
        if (ch.zarr) {
            ({ work, doOne } = await this._chunkWork(ch, zoom, bricks, token, extentOf, place));
        } else if (entries) {
            work = this._runs(bricks, entries, gx, gy);
            doOne = async (run) => {
                const first = entries[run[0].index], last = entries[run[run.length - 1].index];
                const start = first.offset, end = last.offset + last.length - 1;
                const resp = await fetch(new URL(fillTemplate(ch.href, zoom), this._base), { headers: { Range: `bytes=${start}-${end}` } });
                if (resp.status !== 206) throw new Error(resp.ok ? 'range requests not supported' : `shard ${zoom} not found`);
                const buffer = new Uint8Array(await resp.arrayBuffer());
                if (buffer.length < end - start + 1) throw new Error(`shard ${zoom} truncated`);
                for (const { x, y, d, index } of run) {
                    const { offset, length } = entries[index];
                    const slice = buffer.subarray(offset - start, offset - start + length);
                    const raw = await new Response(new Blob([slice]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
                    const extent = extentOf(x, y, d);
                    const bytes = new Uint8Array(raw);
                    if (bytes.length !== extent[0] * extent[1] * extent[2]) throw new Error(`brick ${zoom}/${x}/${y}/${d} has the wrong size`);
                    place(x, y, d, bytes, extent);
                }
            };
        } else {
            work = bricks;
            doOne = async ([x, y, d]) => {
                const extent = extentOf(x, y, d);
                place(x, y, d, await this._fetchBrick(ch, zoom, [x, y, d], extent), extent);
            };
        }
        const worker = async () => {
            while (next < work.length && token === this._token) {
                try {
                    await doOne(work[next++]);
                } catch (err) {
                    next = work.length;   // the other workers stop after the item they have in flight
                    throw err;
                }
            }
        };
        const results = await Promise.allSettled(Array.from({ length: Math.min(IN_FLIGHT, work.length) }, () => worker()));
        const failed = results.find(r => r.status === 'rejected');
        if (failed) throw failed.reason;
    }

    /**
     * Group the wanted bricks (in directory order) into runs of [{x, y, d, index}]: a run extends
     * while the bytes skipped between consecutive wanted bricks stay at or under SKIP_FETCH_BYTES and
     * the run's span at or under RUN_BYTES; zero-length bricks (not stored: all zero) are left out.
     */
    _runs(bricks, entries, gx, gy) {
        const runs = [];
        let run = null, start = 0, end = 0;
        for (const [x, y, d] of bricks) {
            const index = (d * gy + y) * gx + x;
            const { offset, length } = entries[index];
            if (length === 0) continue;
            if (run && offset - end <= SKIP_FETCH_BYTES && offset + length - start <= RUN_BYTES) {
                run.push({ x, y, d, index });
            } else {
                run = [{ x, y, d, index }];
                runs.push(run);
                start = offset;
            }
            end = offset + length;
        }
        return runs;
    }

    /**
     * One channel's level directory: {ranges, entries}. Bricks: the level's range.bin (two bytes per
     * brick, min then max) and entries null. Shard: the first bytes of `<z>.shard` by a ranged fetch
     * (24 + 14 n of them, n the level's brick count), checked for magic and grid; ranges holds each
     * entry's min and max as range.bin gives them, entries each one's {offset, length}. A store:
     * _storeDirectory (its ranges on the display scale, or null; entries null).
     */
    async _fetchDirectory(ch, zoom) {
        if (ch.zarr) return this._storeDirectory(ch, zoom);
        if (!ch.shard) {
            if (!ch.range) throw new Error(`range.bin not found for zoom ${zoom}`);
            const resp = await fetch(new URL(fillTemplate(ch.range, zoom), this._base));
            if (!resp.ok) throw new Error(`range.bin not found for zoom ${zoom}`);
            return { ranges: new Uint8Array(await resp.arrayBuffer()), entries: null };
        }
        const { dims: [nx, ny, nz], chunk: [bx, by, bz] } = this._levels[zoom];
        const [gx, gy, gd] = [Math.ceil(nx / bx), Math.ceil(ny / by), Math.ceil(nz / bz)];
        const n = gx * gy * gd;
        const resp = await fetch(new URL(fillTemplate(ch.href, zoom), this._base), { headers: { Range: `bytes=0-${24 + 14 * n - 1}` } });
        if (resp.status !== 206) throw new Error(resp.ok ? 'range requests not supported' : `shard ${zoom} not found`);
        const buffer = await resp.arrayBuffer();
        if (buffer.byteLength < SHARD_HEADER_BYTES + SHARD_ENTRY_BYTES * n) throw new Error(`shard ${zoom} truncated`);
        const view = new DataView(buffer);
        let magic = '';
        for (let i = 0; i < 8; i++) magic += String.fromCharCode(view.getUint8(i));
        if (magic !== SHARD_MAGIC || view.getUint8(8) !== 1) throw new Error(`shard ${zoom} is not a shard`);
        if (view.getUint32(12, true) !== gx || view.getUint32(16, true) !== gy || view.getUint32(20, true) !== gd) {
            throw new Error(`shard ${zoom} has the wrong grid`);
        }
        const ranges = new Uint8Array(2 * n);
        const entries = new Array(n);
        for (let i = 0; i < n; i++) {
            const at = SHARD_HEADER_BYTES + SHARD_ENTRY_BYTES * i;
            entries[i] = { offset: Number(view.getBigUint64(at, true)), length: view.getUint32(at + 8, true) };
            ranges[2 * i] = view.getUint8(at + 12);
            ranges[2 * i + 1] = view.getUint8(at + 13);
        }
        return { ranges, entries };
    }

    /** Fetch one gzipped brick and check its length against its extent [ex, ey, ed]. */
    async _fetchBrick(ch, zoom, [x, y, d], [ex, ey, ed]) {
        const where = `${zoom}/${x}/${y}/${d}`;
        const resp = await fetch(new URL(fillTemplate(ch.href, zoom, [x, y, d]), this._base));
        if (!resp.ok) throw new Error(`brick ${where} not found`);
        const buffer = await new Response(resp.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
        const bytes = new Uint8Array(buffer);
        if (bytes.length !== ex * ey * ed) throw new Error(`brick ${where} has the wrong size`);
        return bytes;
    }

    /**
     * The work list of a store channel's chunks for _fetchInto's workers, and a worker's step. Unsharded:
     * one item per chunk, its file fetched whole (a 404 leaves the fill value). Sharded: the chunks grouped
     * by shard (its grid position, floor(index · chunk / shard) per axis; the chunk's place in it the
     * rest); each shard's index read once per store (_shardIndex; a shard that answers 404 holds only the
     * fill value and is left out); its stored chunks (length > 0) sorted by offset and grouped into runs
     * (_runs, the RUN_BYTES and SKIP_FETCH_BYTES rule), one item per run: one ranged fetch, its bytes cut
     * per chunk. Each chunk is decompressed by its array's compressor (decodeBytes), decoded onto the display scale
     * (decodeChunk) and placed with the full chunk's row stride; a decoded length equal to the cropped
     * extent is accepted too; any other fails ('chunk <key> has the wrong size'). A chunk file, shard file or
     * run that answers 403 is the fill value, as a 404 is.
     * @returns {Promise<{work: Array, doOne: Function}>}
     */
    async _chunkWork(ch, zoom, chunks, token, extentOf, place) {
        const store = ch.store;
        const level = store.levels[zoom];
        const meta = level.meta;
        const [cx, cy, cz] = level.chunk;
        const voxels = cx * cy * cz;
        // The channel's index on the leading axes ([channel], or [time 0, channel] for rank 5; none for rank 3), the
        // index of its chunk on them, and its block among the chunk's leading positions (C order; 0 when, as usual,
        // a chunk holds one channel). A chunk's grid position in array axis order is [...front, d, y, x].
        const pos = store.channelAxis === null ? [] : store.channelAxis === 1 ? [0, ch.channelIndex] : [ch.channelIndex];
        const front = pos.map((p, a) => Math.floor(p / meta.chunk[a]));
        const blocks = pos.reduce((n, _, a) => n * meta.chunk[a], 1);
        const block = pos.reduce((b, p, a) => b * meta.chunk[a] + (p % meta.chunk[a]), 0);
        const indicesOf = (x, y, d) => [...front, d, y, x];
        const keyOf = (x, y, d) => `${level.path}/${chunkKey(meta.separator, indicesOf(x, y, d))}`;
        const put = async (x, y, d, stored) => {
            const raw = await decodeBytes(stored, meta.compressor, decompress);
            const bytes = decodeChunk(raw, meta, ch.window);
            const extent = extentOf(x, y, d);
            if (bytes.length === blocks * voxels) {   // padded to the chunk shape: the full chunk's row stride
                place(x, y, d, blocks > 1 ? bytes.subarray(block * voxels, (block + 1) * voxels) : bytes, extent, [cx, cy]);
            } else if (blocks === 1 && bytes.length === extent[0] * extent[1] * extent[2]) {
                place(x, y, d, bytes, extent);
            } else {
                throw new Error(`chunk ${keyOf(x, y, d)} has the wrong size`);
            }
        };
        if (!meta.shard) {
            const doOne = async ([x, y, d]) => {
                const key = keyOf(x, y, d);
                const stored = await this._storeBytes(store, key, null, `chunk ${key}`);
                if (stored === null) return;   // not stored (404) or refused (403): the fill value, as the level started
                await put(x, y, d, stored);
            };
            return { work: chunks, doOne };
        }
        const per = meta.shard.map((s, a) => s / meta.chunk[a]);   // chunks per shard along each array axis
        const n = per.reduce((p, v) => p * v, 1);
        const [px, py, pz] = per.slice(-3).reverse();
        const shards = new Map();   // shard key -> {key, origin [x, y, d] in chunks, slab, wanted: [[x, y, d]] within it}
        for (const [x, y, d] of chunks) {
            const indices = indicesOf(x, y, d);
            const at = indices.map((i, a) => Math.floor(i / per[a]));
            const key = `${level.path}/${chunkKey(meta.separator, at)}`;
            let shard = shards.get(key);
            if (!shard) {
                // Where this channel's chunks start in the index (C order): the leading axes' place in the shard.
                let lead = 0;
                for (let a = 0; a < indices.length - 3; a++) lead = lead * per[a] + (indices[a] - at[a] * per[a]);
                const r = at.length;
                shard = { key, origin: [at[r - 1] * px, at[r - 2] * py, at[r - 3] * pz], slab: lead * px * py * pz, wanted: [] };
                shards.set(key, shard);
            }
            shard.wanted.push([x - shard.origin[0], y - shard.origin[1], d - shard.origin[2]]);
        }
        const list = [...shards.values()];
        const whole = new Map();   // shard key -> job of its whole file, for a host that ignores Range (see _storeBytes)
        let next = 0;
        const indexWorker = async () => {
            while (next < list.length && token === this._token) {
                const shard = list[next++];
                shard.entries = await this._shardIndex(store, level, shard.key, n, whole);
            }
        };
        await Promise.all(Array.from({ length: Math.min(IN_FLIGHT, list.length) }, () => indexWorker()));
        const work = [];
        for (const shard of list) {
            if (!shard.entries) continue;   // no shard file: every chunk in it is the fill value
            const slab = shard.entries.slice(shard.slab, shard.slab + px * py * pz);
            const entryOf = ([x, y, d]) => slab[(d * py + y) * px + x];
            const sorted = [...shard.wanted].sort((a, b) => entryOf(a).offset - entryOf(b).offset);
            const runs = this._runs(sorted, slab, px, py);
            shard.left = runs.length;
            if (runs.length === 0) whole.delete(shard.key);
            for (const run of runs) work.push({ shard, slab, run });
        }
        const doOne = async ({ shard, slab, run }) => {
            let start = Infinity, end = 0;   // the run's bytes, [start, end)
            for (const { index } of run) {
                start = Math.min(start, slab[index].offset);
                end = Math.max(end, slab[index].offset + slab[index].length);
            }
            try {
                const buffer = await this._storeBytes(store, shard.key, `bytes=${start}-${end - 1}`, `shard ${shard.key}`, whole);
                if (buffer === null) return;   // refused (403): the fill value
                if (buffer.length < end - start) throw new Error(`shard ${shard.key} truncated`);
                for (const { x, y, d, index } of run) {
                    const { offset, length } = slab[index];
                    const [ox, oy, od] = shard.origin;
                    await put(x + ox, y + oy, d + od, buffer.subarray(offset - start, offset - start + length));
                }
            } finally {
                if (--shard.left === 0) whole.delete(shard.key);   // the shard's other runs are done: its body is dropped
            }
        };
        return { work, doOne };
    }

    /**
     * The bytes of a store file, or of a range of it ('bytes=a-b' or 'bytes=-n'); null for the fill value (404, or
     * 403, which says so once per store); any other status fails as `<what> answered <status>`. A host that
     * answers a ranged request with 200 and the whole file (said once per store) has the asked bytes cut from
     * the body. With `whole` (a Map of the current level load) and a host known to ignore Range, a file's body
     * is fetched once and every range of it cut from that; the caller drops the entry when it is done with it.
     */
    async _storeBytes(store, key, range, what, whole = null) {
        let got;
        if (whole && range && (whole.has(key) || store.ignoresRange)) {
            if (!whole.has(key)) whole.set(key, this._fetchStore(store, key, range, what));
            got = await whole.get(key);
            if (got && !got.whole) got = await this._fetchStore(store, key, range, what);   // that answer was another range's
        } else {
            got = await this._fetchStore(store, key, range, what);
            if (got?.whole && whole) whole.set(key, Promise.resolve(got));
        }
        if (got === null) return null;
        if (!got.whole) return got.bytes;
        const [, from, to] = /^bytes=(\d*)-(\d*)$/.exec(range);
        return from === '' ? got.bytes.subarray(Math.max(0, got.bytes.length - Number(to))) : got.bytes.subarray(Number(from), Number(to) + 1);
    }

    /** One request for _storeBytes: null for 404 and 403, else {bytes, whole}, `whole` true when a ranged request got the whole file. */
    async _fetchStore(store, key, range, what) {
        const url = new URL(key, store.base);
        const resp = await (range ? fetch(url, { headers: { Range: range } }) : fetch(url));
        if (resp.status === 404) return null;
        if (resp.status === 403) {
            if (!store.forbidden) {
                store.forbidden = true;
                console.warn(`[VolumeLayer] the store refuses some of its files (HTTP 403, first ${key}); they are drawn as empty`);
            }
            return null;
        }
        if (!resp.ok) throw new Error(`${what} answered ${resp.status}`);
        const bytes = new Uint8Array(await resp.arrayBuffer());
        const whole = range !== null && resp.status !== 206;
        if (whole && !store.ignoresRange) {
            store.ignoresRange = true;
            console.warn('[VolumeLayer] the host ignores Range requests: files are fetched whole and cut here');
        }
        return { bytes, whole };
    }

    /**
     * A shard's index entries (parseShardIndex), fetched once per store and shard (callers meanwhile share
     * the fetch): the last shardIndexLength bytes by a suffix range (`index_location` "end"), or the first
     * ones ("start"). Null when the shard answers 404 (zarr-python writes no shard whose every chunk is the
     * fill value) or 403. A host that answers 200 to the ranged request is read as _storeBytes says (`whole`
     * keeps the body for the shard's runs); a failure is not kept.
     */
    _shardIndex(store, level, key, n, whole) {
        let pending = store.indexes.get(key);
        if (!pending) {
            const meta = level.meta;
            const length = shardIndexLength(meta, n);
            const range = meta.indexLocation === 'start' ? `bytes=0-${length - 1}` : `bytes=-${length}`;
            pending = this._storeBytes(store, key, range, `shard ${key}`, whole).then(buffer => {
                if (buffer === null) return null;   // never written, or refused: every chunk in it is the fill value
                if (buffer.length !== length) throw new Error(`shard ${key} truncated`);
                return parseShardIndex(buffer, n, meta.indexEndian !== 'big');
            });
            store.indexes.set(key, pending);
            pending.catch(() => { if (store.indexes.get(key) === pending) store.indexes.delete(key); });   // a later assembly tries again
        }
        return pending;
    }

    /**
     * A store channel's level directory: {ranges, entries: null}. With a ranges array for the level, its
     * one chunk is fetched once per store and level (rangeBytes; callers meanwhile share the fetch) and the
     * channel's (gz, gy, gx, 2) slice returned in the bricks' order (C order over (z, y, x): x fastest,
     * then y, then d), on the display scale: a uint8 store's bytes as they are; a uint16 store's byte q,
     * which stands for stored values 256q .. 256q + 255, windowed as 256q + 255 for the max and 256q for the
     * min (so a chunk that can show is never skipped). Without one (no companion, another data type, or a
     * ranges chunk that answers 404 or 403): ranges null, so every chunk is fetched.
     */
    async _storeDirectory(ch, zoom) {
        const store = ch.store;
        const meta = store.ranges.get(zoom);
        if (!meta) return { ranges: null, entries: null };
        const level = store.levels[zoom];
        let pending = store.rangeBytes.get(zoom);
        if (!pending) {
            const key = `${store.rangesPath}/${level.path}/${chunkKey(meta.separator, meta.shape.map(() => 0))}`;
            // 404 or 403: no ranges after all, every chunk is fetched
            pending = this._storeBytes(store, key, null, `the ranges of level ${zoom}`).then(
                bytes => bytes && decodeBytes(bytes, meta.compressor, decompress));
            store.rangeBytes.set(zoom, pending);
            pending.catch(() => { if (store.rangeBytes.get(zoom) === pending) store.rangeBytes.delete(zoom); });
        }
        const bytes = await pending;
        if (!bytes) return { ranges: null, entries: null };
        const [nx, ny, nz] = level.dims;
        const [bx, by, bz] = level.chunk;
        const grid = [Math.ceil(nz / bz), Math.ceil(ny / by), Math.ceil(nx / bx), 2];
        const n = grid[0] * grid[1] * grid[2];
        const lead = meta.shape.slice(0, -4);   // the channel axis (and a time axis), if the array has them
        const count = lead.reduce((p, v) => p * v, 1);
        const at = lead.length > 0 ? ch.channelIndex : 0;
        if (meta.shape.length < 4 || meta.shape.slice(-4).some((v, a) => v !== grid[a]) || bytes.length !== 2 * n * count || at >= count) {
            throw new Error(`the ranges of level ${zoom} have the wrong size`);
        }
        const own = bytes.subarray(2 * n * at, 2 * n * (at + 1));
        if (level.meta.dtype === 'uint8') return { ranges: own, entries: null };
        const ranges = new Uint8Array(2 * n);
        for (let i = 0; i < n; i++) {
            ranges[2 * i] = displayValue(256 * own[2 * i], 'uint16', ch.window);
            ranges[2 * i + 1] = displayValue(256 * own[2 * i + 1] + 255, 'uint16', ch.window);
        }
        return { ranges, entries: null };
    }

    /**
     * Read a store's metadata (the group's zarr.json, each dataset's, and the ranges arrays the group's
     * `attributes.mudm.ranges` names, uint8 and uint16 stores only; a level whose ranges zarr.json answers
     * 404 has none) and build its level table. Rejects with the reader's message: a missing zarr.json is
     * 'OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)' when the folder has a .zgroup, else
     * 'not an OME-Zarr image group'.
     * @param {URL} base - the group folder, ending in '/'
     * @returns {Promise<{base: URL, group: object, levels: Array, channelAxis: number|null, channelCount: number,
     *   dtype: string, rangesPath: string|null, ranges: Map, indexes: Map, rangeBytes: Map, forbidden: boolean, ignoresRange: boolean}>}
     */
    async _openStore(base) {
        const resp = await fetch(new URL('zarr.json', base));
        if (!resp.ok) {
            const v2 = await fetch(new URL('.zgroup', base)).then(r => r.ok, () => false);
            throw new Error(v2 ? 'OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)' : 'not an OME-Zarr image group');
        }
        const group = parseGroup(await resp.json());
        const arrays = await Promise.all(group.multiscale.datasets.map(async ({ path }) => {
            const r = await fetch(new URL(`${path}/zarr.json`, base));
            if (!r.ok) throw new Error(`the store's level ${path} answered ${r.status}`);
            return parseArray(await r.json(), `level ${path}`);
        }));
        const { levels, channelAxis, channelCount } = levelTable(group, arrays);
        const ranges = new Map();   // zoom -> the ranges array's meta
        if (group.rangesPath) {
            await Promise.all(levels.map(async (level, zoom) => {
                if (level.meta.dtype !== 'uint8' && level.meta.dtype !== 'uint16') return;   // ignored on other types
                const r = await fetch(new URL(`${group.rangesPath}/${level.path}/zarr.json`, base));
                if (r.status === 404) return;
                if (!r.ok) throw new Error(`the ranges of level ${level.path} answered ${r.status}`);
                const meta = parseArray(await r.json(), `the ranges of level ${level.path}`);
                // One chunk of the whole shape, one byte per value; anything else is not a ranges companion.
                if (meta.dtype === 'uint8' && !meta.shard && meta.chunk.every((c, a) => c === meta.shape[a])) ranges.set(zoom, meta);
            }));
        }
        return {
            base, group, levels, channelAxis, channelCount, dtype: arrays[0].dtype, rangesPath: group.rangesPath,
            ranges, indexes: new Map(), rangeBytes: new Map(), forbidden: false, ignoresRange: false,
        };
    }

    /**
     * Put a level's bytes in the channel's texture (the one it replaces is freed, and any level kept
     * for refills with it; the assembly keeps its own after) and log the level.
     */
    _setLevel(name, zoom, bytes) {
        const texture = this._makeTexture(bytes, this._levels[zoom].dims);
        this._loaded.delete(name);
        this._occupancy.delete(name);
        this._textures.get(name)?.dispose();
        this._textures.set(name, texture);
        this._zoomOf.set(name, zoom);
        console.info(`[VolumeLayer] ${name}: zoom ${zoom} of ${this.maxZoom}`);
        return texture;
    }

    _makeTexture(bytes, [nx, ny, nz]) {
        const texture = new THREE.Data3DTexture(bytes, nx, ny, nz);
        texture.format = THREE.RedFormat;
        texture.type = THREE.UnsignedByteType;
        texture.minFilter = THREE.LinearFilter;
        texture.magFilter = THREE.LinearFilter;
        texture.unpackAlignment = 1;
        texture.needsUpdate = true;
        return texture;
    }

    /** The full-resolution matrix (row-major, as Matrix4.set takes it) and the world box. */
    _place(matrix) {
        const [nx, ny, nz] = this._size;
        this._affine = new THREE.Matrix4().set(...matrix.flat());
        // Voxel-index space (see the header): the box spans -0.5 .. n - 0.5 on each axis.
        this._box3 = new THREE.Box3(
            new THREE.Vector3(-0.5, -0.5, -0.5),
            new THREE.Vector3(nx - 0.5, ny - 0.5, nz - 0.5),
        ).applyMatrix4(this._affine);
    }
}
