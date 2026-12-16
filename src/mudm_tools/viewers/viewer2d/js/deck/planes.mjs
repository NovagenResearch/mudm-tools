// viewer2d/js/deck/planes.mjs
//
// A z-stack's per-plane vector source. A dataset with a slice axis (`depth`) has one plain vector source,
// `vectors`, whose features are the same on every plane. Beside it, `vectors_planes` may give some of its layers
// again, tiled plane by plane: its path has `{d}`, the plane token the rasters use, and each of its layers is the
// per-plane form of the layer of `vectors` with the same id. The page draws such a layer either from the plain
// source (all planes) or from the per-plane source at the slider's plane (this plane).
//
// `tag_scales` on a layer ({tag: scale}) says that the integer property `tag` of its features stands for
// tag x scale; the property card shows that value.
//
// Pure functions, no DOM and no deck.gl. `meta` is the metadata-shaped descriptor (descriptor.js gives it for
// both descriptor forms).

const _isObject = (v) => !!v && typeof v === 'object' && !Array.isArray(v);
const _real = (l) => !(l.min_zoom > l.max_zoom);   // a placeholder layer (min_zoom above max_zoom) never shows
const _shown = (v) => (typeof v === 'string' ? JSON.stringify(v) : String(v));

// A layer's own scales without the ones that are not a finite number above 0 (each said once).
function _validScales(layer, warn) {
    const s = layer.tag_scales;
    if (s === undefined) return {};
    if (!_isObject(s)) {
        warn(`tag_scales of layer "${layer.id}" is ignored: it is not an object`);
        return {};
    }
    const out = {};
    for (const [tag, v] of Object.entries(s)) {
        if (typeof v === 'number' && Number.isFinite(v) && v > 0) out[tag] = v;
        else warn(`tag_scales "${tag}" of layer "${layer.id}" is ignored: ${_shown(v)} is not a finite number above 0`);
    }
    return out;
}

// The per-plane layers kept, or null when the block as a whole is ignored (said once, with the reason).
function _planeEntries(meta, plainIds, warn) {
    const vp = meta.vectors_planes;
    if (vp === undefined || vp === null) return null;
    let reason = null;
    if (!_isObject(vp)) reason = 'it is not an object';
    else if (!meta.depth) reason = 'the dataset has no depth';
    else if (typeof vp.path !== 'string' || vp.path.indexOf('{d}') < 0) reason = 'its path has no {d}';
    else if (!Array.isArray(vp.layers) || !vp.layers.length) reason = 'it lists no layers';
    if (reason) {
        warn(`vectors_planes is ignored: ${reason}`);
        return null;
    }
    const kept = [];
    for (const entry of vp.layers) {
        if (!_isObject(entry)) {
            warn(`vectors_planes layer ${_shown(entry)} is ignored: it is not an object`);
        } else if (!plainIds.has(entry.id)) {
            warn(`vectors_planes layer "${entry.id}" is ignored: vectors has no layer "${entry.id}"`);
        } else if (kept.some((l) => l.id === entry.id)) {
            warn(`vectors_planes layer "${entry.id}" is ignored: it is listed twice`);
        } else {
            kept.push(entry);
        }
    }
    return kept.length ? { path: vp.path, layers: kept } : null;
}

/**
 * The page's reading of a dataset's per-plane source and of its layers' scales. What cannot be used is left
 * out, with one call of `warn(text)` saying what and why; the descriptor itself is not changed.
 * @returns {{ planes: { path: string, layers: object[] } | null, tagScales: Object<string, Object<string, number>> }}
 *   `planes.layers` are the per-plane layers kept, each with the scales of its layer id; `tagScales` holds, per
 *   layer id, the scales of its plain layer and of its per-plane form together (where both give one for a tag,
 *   the plain layer's), for the ids that have any.
 */
export function readPlanes(meta, warn = () => {}) {
    const said = new Set();
    const once = (text) => { if (!said.has(text)) { said.add(text); warn(text); } };
    const plain = (meta && meta.vectors && Array.isArray(meta.vectors.layers)) ? meta.vectors.layers.filter(_isObject) : [];
    const entries = meta ? _planeEntries(meta, new Set(plain.map((l) => l.id)), once) : null;
    const tagScales = {};
    // A per-plane form adds the tags its plain layer has no scale for.
    const add = (layer, fills) => {
        const s = _validScales(layer, once);
        if (!Object.keys(s).length) return;
        tagScales[layer.id] = fills ? Object.assign({}, s, tagScales[layer.id]) : Object.assign({}, tagScales[layer.id], s);
    };
    plain.forEach((l) => add(l, false));
    if (entries) entries.layers.forEach((l) => add(l, true));
    const planes = entries && {
        path: entries.path,
        layers: entries.layers.map((l) => {
            const out = Object.assign({}, l);
            delete out.tag_scales;
            if (tagScales[l.id]) out.tag_scales = Object.assign({}, tagScales[l.id]);
            return out;
        }),
    };
    return { planes, tagScales };
}

/** The layers that get the All planes / This plane choice: per-plane layers that can show, of plain layers that can. */
export function planeLayers(planes, plainLayers) {
    if (!planes) return [];
    const plain = new Set((plainLayers || []).filter(_real).map((l) => l.id));
    return planes.layers.filter((l) => _real(l) && plain.has(l.id));
}

/** The zoom range of a source from its layers: { minZoom, maxZoom }, or null without a layer. */
export function zoomRange(layers) {
    if (!layers || !layers.length) return null;
    return {
        minZoom: Math.min(...layers.map((l) => l.min_zoom || 0)),
        maxZoom: Math.max(...layers.map((l) => l.max_zoom || 0)),
    };
}

/** A plane's tile template: the per-plane path with `{d}` as the plane's token. */
export function planePath(path, token) {
    return path.replace('{d}', token);
}

/**
 * Is a feature of layer `layerId`, read from `source` ('plain' or 'plane'), drawn by the other source? A layer on
 * This plane (`thisPlane`, a Set of layer ids) is drawn from the per-plane source only; every other layer from
 * the plain one.
 */
export function fromOtherSource(layerId, source, thisPlane) {
    const onPlane = !!thisPlane && thisPlane.has(layerId);
    return source === 'plane' ? !onPlane : onPlane;
}

/**
 * Are the per-plane tiles wanted? Only while a layer on This plane (`thisPlane`, a Set of layer ids) is on show,
 * that is not in `hidden` (the ids unticked or hidden by the page).
 */
export function planeTilesWanted(thisPlane, hidden) {
    if (!thisPlane) return false;
    for (const id of thisPlane) if (!hidden || !hidden.has(id)) return true;
    return false;
}

/**
 * Does the card of a feature of layer `layerId` go after a change of mode or plane? It does when the layer is on
 * This plane before the change (`before`) or after it (`after`), both Sets of layer ids: one of the two sources
 * drew the feature and no longer does, or the plane it was read from has moved.
 */
export function cardGoes(layerId, before, after) {
    if (!layerId) return false;
    return !!((before && before.has(layerId)) || (after && after.has(layerId)));
}

/** The number of decimals a scale implies: 0.1 -> 1, 1 -> 0, 0.25 -> 2. */
export function decimalsOf(scale) {
    const m = /^\d+(?:\.(\d+))?(?:e([+-]\d+))?$/.exec(String(scale));
    if (!m) return 0;
    const decimals = (m[1] ? m[1].length : 0) - (m[2] ? Number(m[2]) : 0);
    return Math.min(100, Math.max(0, decimals));
}

/** An integer tag as the card shows it: value x scale with the decimals the scale implies; null for a value that is not a finite number. */
export function scaledText(value, scale) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return null;
    return (value * scale).toFixed(decimalsOf(scale));
}

/** A feature's properties for the card: each tag named in `tagScales` as its scaled text, under its own name. */
export function scaledProps(props, tagScales) {
    if (!props || !tagScales) return props;
    let out = props;
    for (const [tag, scale] of Object.entries(tagScales)) {
        const text = tag in props ? scaledText(props[tag], scale) : null;
        if (text === null) continue;
        if (out === props) out = Object.assign({}, props);
        out[tag] = text;
    }
    return out;
}
