// viewer2d/js/PointDensity.mjs
//
// Should a point layer start unticked? With every point of a very dense layer drawn, the dots form a
// solid sheet over the image, which is no useful first view; the layer is then one tick away.
//
// The estimate uses the descriptor alone. The tiler keeps one point in 2^(max_zoom - z) at zoom z, and
// at map zoom z the image is 1 / 2^(rasterMaxZoom - z) of its full size on screen, so the mean points
// per 256-px tile at the layer's lowest zoom is:
//
//   kept  = feature_count / 2^(layer.max_zoom - layer.min_zoom)
//   tiles = (width * height) / 4^(rasterMaxZoom - layer.min_zoom) / (256 * 256)     (at least one)
//   mean  = kept / tiles

export const DENSE_POINTS_PER_TILE = 10000;

// The mean points per tile at the layer's lowest zoom, or null when the descriptor lacks the numbers.
export function meanPointsPerTile(layer, raster) {
    const count = layer && layer.feature_count;
    const size = raster && raster.image_size_px;
    if (!(count > 0) || !size || !(size[0] > 0) || !(size[1] > 0)) return null;
    if (raster.max_zoom == null || layer.max_zoom == null) return null;
    const minZoom = layer.min_zoom || 0;
    const kept = count / Math.pow(2, layer.max_zoom - minZoom);
    const tiles = (size[0] * size[1]) / Math.pow(4, raster.max_zoom - minZoom) / 65536;
    return kept / Math.max(tiles, 1);
}

export function startsHidden(layer, raster) {
    if (!layer || layer.type !== "point") return false;
    const mean = meanPointsPerTile(layer, raster);
    return mean !== null && mean > DENSE_POINTS_PER_TILE;
}

// --- Point size ---------------------------------------------------------------------------------------
// One radius for every point layer, set by the layer panel's slider. The largest value is the size the
// viewer drew before the slider existed; the start value is smaller so that single points can be told apart.

export const POINT_RADIUS = { min: 1, max: 5, step: 0.5, initial: 2 };

// A chosen radius kept inside the range; anything that is no number gives the start value.
export function pointRadius(value) {
    const v = (value === null || value === "") ? NaN : Number(value);
    if (!Number.isFinite(v)) return POINT_RADIUS.initial;
    return Math.min(POINT_RADIUS.max, Math.max(POINT_RADIUS.min, v));
}

// The radius and outline width of a point whose style asks for an outline of `weight` px: under 3 px the
// outline is at most 1 px, or a small point would be mostly outline.
export function pointSize(radius, weight) {
    return { radius: radius, weight: radius < 3 ? Math.min(weight, 1) : weight };
}
