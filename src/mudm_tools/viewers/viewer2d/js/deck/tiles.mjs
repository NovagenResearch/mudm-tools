// viewer2d/js/deck/tiles.mjs
//
// Which tiles a view needs, and where a tile lies. Pure functions, no DOM and no deck.gl.
//
// The deck.gl viewer keeps the Leaflet viewer's frame: one world unit is one screen pixel at zoom 0, y grows
// downwards, and the view zoom is the Leaflet zoom. A tile z/x/y of `tileSize` screen pixels then covers
// tileSize / 2^z world units a side, and an image of w x h pixels whose pyramid ends at zoom m spans
// w / 2^m by h / 2^m world units. Every zoom of a descriptor (min_zoom, max_zoom) is used as it is.

/** The world box [x0, y0, x1, y1] of an image of `size` [w, h] pixels whose finest level is zoom `maxZoom`. */
export function imageBox(size, maxZoom) {
    const s = 2 ** (maxZoom || 0);
    return [0, 0, size[0] / s, size[1] / s];
}

/**
 * The tile zoom that draws a view zoom: Leaflet's rule. The view zoom is rounded; below `minZoom` nothing is
 * drawn (null), so a heavy layer asks for no tiles while it is zoomed out. Between `minZoom` and
 * `minNativeZoom` the `minNativeZoom` tiles are drawn smaller, above `maxZoom` the `maxZoom` tiles larger.
 * @returns {number|null}
 */
export function tileZoom(viewZoom, { minZoom = 0, maxZoom = Infinity, minNativeZoom = null } = {}) {
    let z = Math.round(viewZoom);
    if (z < minZoom) return null;
    if (minNativeZoom != null && z < minNativeZoom) z = minNativeZoom;
    if (z > maxZoom) z = maxZoom;
    return z;
}

/** The world box of tile x, y at zoom z: {left, top, right, bottom}. */
export function tileBox(x, y, z, tileSize = 256) {
    const s = tileSize / 2 ** z;
    return { left: x * s, top: y * s, right: (x + 1) * s, bottom: (y + 1) * s };
}

/**
 * The tiles of a view.
 * @param {number[]} bounds - the view's world box [x0, y0, x1, y1]
 * @param {number} viewZoom
 * @param {{tileSize?: number, minZoom?: number, maxZoom?: number, minNativeZoom?: number|null,
 *   extent?: number[]|null}} opts - `extent` is the data's world box: no tile outside it is asked for
 * @returns {Array<{x: number, y: number, z: number}>}
 */
export function tileIndices(bounds, viewZoom, opts = {}) {
    const z = tileZoom(viewZoom, opts);
    if (z === null) return [];
    const tileSize = opts.tileSize || 256;
    const s = tileSize / 2 ** z;
    let [x0, y0, x1, y1] = bounds;
    if (opts.extent) {
        x0 = Math.max(x0, opts.extent[0]); y0 = Math.max(y0, opts.extent[1]);
        x1 = Math.min(x1, opts.extent[2]); y1 = Math.min(y1, opts.extent[3]);
    }
    if (!(x1 > x0) || !(y1 > y0)) return [];
    const out = [];
    // A box that ends exactly on a tile edge does not reach into the next tile.
    const lastX = Math.ceil(x1 / s) - 1, lastY = Math.ceil(y1 / s) - 1;
    for (let x = Math.floor(x0 / s); x <= lastX; x++) {
        for (let y = Math.floor(y0 / s); y <= lastY; y++) out.push({ x, y, z });
    }
    return out;
}

/** The world box grown by `ratio` of its size on every side (Leaflet's bounds.pad). */
export function padBox(box, ratio) {
    const dx = (box[2] - box[0]) * ratio, dy = (box[3] - box[1]) * ratio;
    return [box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy];
}

/**
 * The zoom at which `box` just fits a view of `width` x `height` screen pixels, kept inside [0, maxZoom].
 * Not rounded: the first view shows the whole data.
 */
export function fitZoom(width, height, box, maxZoom) {
    const w = box[2] - box[0], h = box[3] - box[1];
    if (!(w > 0) || !(h > 0) || !(width > 0) || !(height > 0)) return 0;
    const fit = Math.log2(Math.min(width / w, height / h));
    return Math.max(0, Math.min(maxZoom, fit));
}

function _limit(c, half, lo, hi) {
    if (2 * half >= hi - lo) return (lo + hi) / 2;
    return Math.min(Math.max(c, lo + half), hi - half);
}

/**
 * A view centre moved so that the view stays inside `box` (Leaflet's maxBounds). Where the view is larger
 * than the box, it is centred on it.
 */
export function limitCenter(center, zoom, width, height, box) {
    const k = 2 ** zoom;
    return [
        _limit(center[0], width / k / 2, box[0], box[2]),
        _limit(center[1], height / k / 2, box[1], box[3]),
    ];
}

/** A tile address from a `{z}/{x}/{y}` template. */
export function tileUrl(template, x, y, z) {
    return template.replace('{z}', z).replace('{x}', x).replace('{y}', y);
}

/** The micrometre scale bar: the round length nearest to 100 screen pixels, and its width in pixels. */
export function scaleBar(viewZoom, rasterMaxZoom, umPerPx) {
    const scale = 2 ** (rasterMaxZoom - viewZoom);   // image pixels per screen pixel
    const barUm = 100 * scale * umPerPx;
    const nice = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
    const um = nice.reduce((prev, n) => (Math.abs(n - barUm) < Math.abs(prev - barUm) ? n : prev));
    return { um, px: Math.round(um / (scale * umPerPx)) };
}
