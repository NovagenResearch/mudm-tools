// viewer2d/js/FeatureGroup.js
//
// Pure helper (no DOM, importable in Node): which loaded vector features belong to one whole feature.
// The tiler splits a MultiLineString into parts that share a `feature_id`; VectorGrid keeps one entry per
// renderer id, so parts need unique ids and are grouped here by their properties instead.

// idToProps: {id: properties} over every loaded tile -> ids whose properties carry this layer_type and feature_id.
export function matchingIds(idToProps, layerType, featureId) {
    const ids = [];
    for (const id of Object.keys(idToProps || {})) {
        const p = idToProps[id];
        if (p && p.layer_type === layerType && p.feature_id != null && String(p.feature_id) === String(featureId)) {
            ids.push(id);
        }
    }
    return ids;
}
