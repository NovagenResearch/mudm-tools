// viewer2d/js/deck/numericProps.mjs
//
// A parsed tile's numeric properties, one value per feature instead of one per vertex.
//
// Why: deck.gl's binary tile format has, for each of points, lines and polygons, one column per numeric
// property with a value for every *vertex*. A cell boundary has some 60 vertices, so a tile of cells with 21
// expression values each spends 60 x 21 numbers per cell: 2.7 GB for one view of a MERSCOPE section. Only a
// few of the properties are read while drawing; the rest are read when the pointer rests on a feature. Those
// are moved here to one value per feature and handed back on demand.
//
// Pure (typed arrays in and out), so node can test it.

// Read while drawing (style.mjs, the highlight's `cell_id`): these stay per vertex, where deck.gl looks.
export const KEPT = new Set(['cell_id', 'feature_id', 'total_counts', 'gene_name', 'cell_type', 'cluster',
                             'class', 'category', 'expression']);

/**
 * Moves the group's numeric properties that are not in `kept` out of `group.numericProps`.
 * @param {object} group  `points`, `lines` or `polygons` of a binary tile: { featureIds, globalFeatureIds,
 *                        numericProps } with `{ value: TypedArray }` members, one entry per vertex
 * @returns {{ globalIds: TypedArray, values: Object<string, TypedArray> } | null} one entry per feature, in
 *          the order the features come; null when nothing was moved
 */
export function compactNumeric(group, kept = KEPT) {
    const props = group && group.numericProps;
    const ids = group && group.featureIds && group.featureIds.value;
    const globals = group && group.globalFeatureIds && group.globalFeatureIds.value;
    if (!props || !ids || !globals) return null;
    const names = Object.keys(props).filter((k) => !kept.has(k) && props[k] && props[k].value);
    if (!names.length) return null;
    // A feature's vertices follow each other: its first vertex is where the feature id changes.
    let count = 0;
    for (let i = 0; i < ids.length; i++) { if (i === 0 || ids[i] !== ids[i - 1]) count++; }
    const first = new Uint32Array(count);
    const globalIds = new globals.constructor(count);
    for (let i = 0, j = 0; i < ids.length; i++) {
        if (i === 0 || ids[i] !== ids[i - 1]) { first[j] = i; globalIds[j] = globals[i]; j++; }
    }
    const values = {};
    for (const name of names) {
        const from = props[name].value;
        const to = new from.constructor(count);
        for (let j = 0; j < count; j++) to[j] = from[first[j]];
        values[name] = to;
        delete props[name];
    }
    return { globalIds, values };
}

/** The moved properties of the feature with this global id: { name: value }, or null when it is not here. */
export function numericOf(compact, globalId) {
    if (!compact) return null;
    const ids = compact.globalIds;
    // Global ids rise along a tile's features; a tile where they do not is searched from the start.
    let lo = 0, hi = ids.length - 1, at = -1;
    while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (ids[mid] === globalId) { at = mid; break; }
        if (ids[mid] < globalId) lo = mid + 1; else hi = mid - 1;
    }
    if (at < 0) at = ids.indexOf(globalId);
    if (at < 0) return null;
    const out = {};
    for (const name of Object.keys(compact.values)) out[name] = compact.values[name][at];
    return out;
}

/** The bytes a binary tile holds in typed arrays, with what was moved out of it (`compactOf(group)`). */
export function tileBytes(content, compactOf = () => null) {
    const seen = new Set();
    let total = 0;
    const add = (array) => {
        if (!array || !array.buffer || seen.has(array.buffer)) return;
        seen.add(array.buffer);
        total += array.buffer.byteLength;
    };
    for (const kind of ['points', 'lines', 'polygons']) {
        const group = content && content[kind];
        if (!group) continue;
        for (const key of Object.keys(group)) { if (group[key] && group[key].value) add(group[key].value); }
        for (const key of Object.keys(group.numericProps || {})) add(group.numericProps[key].value);
        const compact = compactOf(group);
        if (compact) { add(compact.globalIds); for (const key of Object.keys(compact.values)) add(compact.values[key]); }
    }
    return total;
}
