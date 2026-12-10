// viewer2d/js/deck/zarrTiles.js
//
// One channel of one slice of an OME-Zarr store as tiles for deck.gl: 512-pixel grey images painted through
// the channel's window (ZarrImage.js) from the chunks the store object fetches and keeps (ZarrStore.js). The
// deck.gl counterpart of ZarrChannelLayer.js; colour, blending and opacity are the drawing layer's.
//
// A tile keeps the chunks it was painted from, so a new window paints it again without a request.

import { levelFor, makeShade, paintTile, pixelRef, tilePieces } from '../ZarrImage.js';

/** Screen pixels per tile side. */
export const STORE_TILE = 512;

/**
 * Fetch the chunks of a tile.
 * @param {{table: object, chunk: Function}} store - from ZarrStore.js's openStore
 * @param {number} channel - the index on the store's channel axis
 * @param {number} slice - 0 without a slice axis
 * @param {{x: number, y: number, z: number}} index
 * @param {AbortSignal} signal - aborting it stops the tile's requests
 * @returns {Promise<{pieces: object[], enlarge: number, failure: Error|undefined, images: WeakMap}|null>} null
 *   for a tile dropped on the way. A chunk that fails is painted as the fill value and reported in `failure`.
 */
export function loadStoreTile(store, channel, slice, index, signal) {
    const { level, enlarge } = levelFor(store.table, index.z);
    const pieces = tilePieces(level, enlarge, index.x, index.y, STORE_TILE);
    const rank = level.meta.chunk.length;
    let failure;
    const asked = pieces.map((p) => {
        p.data = null;
        p.width = level.meta.chunk[rank - 1];
        p.fill = level.meta.fillValue;
        // A promise either way: a bad argument that throws is a failed chunk too.
        return new Promise((resolve) => {
            resolve(store.chunk(level, channel, slice, p.cy, p.cx, signal));
        }).then(
            (data) => { p.data = data; },
            (error) => { if (!(signal && signal.aborted) && failure === undefined) failure = error; },
        );
    });
    return Promise.all(asked).then(() => {
        if (signal && signal.aborted) return null;
        return { pieces, enlarge, failure, images: new WeakMap() };
    });
}

/** The shading of a store's data type through a window [lo, hi]. Keep the object: a tile's image is kept per shade. */
export function storeShade(store, window) {
    return makeShade(store.table.dtype, window);
}

/** A loaded tile as an image through `shade`. Painted once per shade; a new shade paints from the kept chunks. */
export function tileImage(content, shade) {
    let image = content.images.get(shade);
    if (!image) {
        image = new ImageData(STORE_TILE, STORE_TILE);
        paintTile(image.data, STORE_TILE, content.pieces, content.enlarge, shade);
        content.images.set(shade, image);
    }
    return image;
}

/**
 * The stored value at a full-resolution pixel, at the level that draws view zoom `zoom`, from memory only.
 * @returns {{value: number, exact: boolean}|null} exact is false below full resolution (the level's mean);
 *   null outside the image or when the chunk is not in memory
 */
export function storeValueAt(store, channel, slice, col, row, zoom) {
    const table = store.table;
    const finest = table.levels[table.maxZoom];
    if (!(col >= 0 && row >= 0 && col < finest.width && row < finest.height)) return null;
    const { level } = levelFor(table, Math.round(zoom));
    const at = pixelRef(level, Math.floor(col), Math.floor(row));
    const data = store.peek(level, channel, slice, at.cy, at.cx);
    if (data === undefined) return null;
    return { value: data === null ? level.meta.fillValue : data[at.offset], exact: level.factor === 1 };
}
