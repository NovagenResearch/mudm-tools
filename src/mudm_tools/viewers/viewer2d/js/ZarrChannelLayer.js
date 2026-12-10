/**
 * One channel of one slice of an OME-Zarr store as a Leaflet grid layer: 512-pixel canvases painted grey
 * through the channel's window (ZarrImage.js), from the chunks the store object fetches and keeps
 * (ZarrStore.js). Colour, blending and opacity are the channel pane's, as for a tile channel.
 *
 * A tile asks for its chunks with one AbortController, which `tileunload` aborts: a dropped tile's requests
 * stop, and nothing is painted into it. A chunk that fails is drawn as the fill value and the tile reports
 * the error. The layer fires Leaflet's `loading` and `load` as a tile layer does. Leaflet is the page's
 * global `L`.
 */
import { levelFor, makeShade, paintTile, pixelRef, tilePieces } from './ZarrImage.js';

/** Map pixels per tile side. */
const TILE = 512;

/** One RGBA buffer for every paint on the page: painting is synchronous, so one is enough. */
let scratch = null;

const ZarrChannelLayer = L.GridLayer.extend({
    initialize(store, channel, slice, window, options) {
        L.GridLayer.prototype.initialize.call(this, options);
        this._store = store;
        this._channel = channel;
        this._slice = slice;
        this._shade = makeShade(store.table.dtype, window);
        this._held = new WeakMap();   // tile canvas -> {controller, enlarge, pieces, painted}
        this.on('tileunload', function (e) {
            const held = this._held.get(e.tile);
            if (!held) return;
            held.controller.abort();
            this._held.delete(e.tile);
        }, this);
    },

    createTile(coords, done) {
        const tile = L.DomUtil.create('canvas');
        tile.width = TILE;
        tile.height = TILE;
        const store = this._store;
        const { level, enlarge } = levelFor(store.table, coords.z);
        const controller = new AbortController();
        const pieces = tilePieces(level, enlarge, coords.x, coords.y, TILE);
        const held = { controller, enlarge, pieces, painted: false };
        this._held.set(tile, held);
        const rank = level.meta.chunk.length;
        let failure;
        const asked = pieces.map((p) => {
            p.data = null;
            p.width = level.meta.chunk[rank - 1];
            p.fill = level.meta.fillValue;
            // A promise either way: a bad argument that throws is a failed chunk too.
            return new Promise((resolve) => {
                resolve(store.chunk(level, this._channel, this._slice, p.cy, p.cx, controller.signal));
            }).then(
                (data) => { p.data = data; },
                (error) => { if (!controller.signal.aborted && failure === undefined) failure = error; },
            );
        });
        Promise.all(asked).then(() => {
            if (controller.signal.aborted) return;   // dropped on the way: not painted, and done() is not called
            this._paint(tile, held);
            done(failure, tile);
        });
        return tile;
    },

    _paint(tile, held) {
        if (!scratch) scratch = new ImageData(TILE, TILE);
        paintTile(scratch.data, TILE, held.pieces, held.enlarge, this._shade);
        tile.getContext('2d').putImageData(scratch, 0, 0);
        held.painted = true;
    },

    /** A new window [lo, hi]: the tiles on show are painted again from the chunks they hold; nothing is fetched. */
    setWindow(window) {
        this._shade = makeShade(this._store.table.dtype, window);
        for (const key in this._tiles) {
            const tile = this._tiles[key].el;
            const held = this._held.get(tile);
            if (held && held.painted) this._paint(tile, held);
        }
        return this;
    },

    /**
     * The stored value at a full-resolution pixel, at the level that draws map zoom `zoom`, from memory only.
     * @returns {{value: number, exact: boolean}|null} exact is false below full resolution (the level's
     *   mean); null outside the image or when the chunk is not in memory
     */
    valueAt(col, row, zoom) {
        const table = this._store.table;
        const finest = table.levels[table.maxZoom];
        if (!(col >= 0 && row >= 0 && col < finest.width && row < finest.height)) return null;
        const { level } = levelFor(table, Math.round(zoom));
        const at = pixelRef(level, Math.floor(col), Math.floor(row));
        const data = this._store.peek(level, this._channel, this._slice, at.cy, at.cx);
        if (data === undefined) return null;
        return { value: data === null ? level.meta.fillValue : data[at.offset], exact: level.factor === 1 };
    },
});

/**
 * A layer for one channel and slice of an opened store.
 * @param {{url: string, table: object, chunk: Function, peek: Function}} store - from ZarrStore.js's openStore
 * @param {{channel: number, slice: number, window: number[], options: object}} spec - the index on the store's
 *   channel axis, the slice (0 without a slice axis), the window [lo, hi] in stored units, and the tile
 *   layers' options (bounds, noWrap, minZoom, maxZoom, pane, opacity, className)
 * @returns {L.GridLayer} with setWindow, valueAt and `_mudmUrl` (`<store url>#c<channel>z<slice>`), the
 *   identity the slice step compares
 */
export function createZarrChannelLayer(store, { channel, slice, window, options }) {
    const table = store.table;
    const layer = new ZarrChannelLayer(store, channel, slice, window, L.extend({}, options, {
        tileSize: TILE, minNativeZoom: table.minZoom, maxNativeZoom: table.maxZoom,
    }));
    layer._mudmUrl = store.url + '#c' + channel + 'z' + slice;
    return layer;
}
