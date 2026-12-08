// viewer2d/js/FacetStores.mjs
//
// The long facet stores of a dataset, as its descriptor describes them. A long store is a Parquet table with
// one row per (feature, name) that has a value: genes with counts, proteins with intensities, or whatever a
// producer adds next. Each store asset says what it is (`facet`, `value`, `name`, ...), so nothing here knows
// the word "protein": the gene store drives the gene dropdown, and every further store gets its own.
//
// Pure functions, no DOM and no fetch.

function _stem(href) {
    const file = String(href || "").split("/").pop();
    return file.replace(/\.[^.]*$/, "");
}

function _capital(s) {
    return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

// One entry per long Parquet store of the facets block (the metadata shape), in the block's order.
export function longStores(facets) {
    const assets = (facets && facets.assets) || [];
    const enums = (facets && facets.fieldenums) || {};
    const stores = [];
    for (const a of assets) {
        if (!a || !a.facet || !a.href) continue;
        if (String(a.media_type || "").indexOf("parquet") < 0) continue;
        const layout = a.layout || (facets && facets.layout);
        if (layout && layout !== "long") continue;
        const scale = Number(a.value_scale);
        stores.push({
            name: a.name || _stem(a.href),
            facet: a.facet,
            href: a.href,
            key: a.key || (facets && facets.key) || "cell_id",
            nameColumn: a.facet,
            valueColumn: a.value || "count",
            label: a.title || _capital(a.facet),
            names: Array.isArray(enums[a.facet]) ? enums[a.facet] : null,
            scale: scale > 0 ? scale : null,
            metric: a.value_metric || null,
            terms: a.terms || null,
        });
    }
    return stores;
}

// The store the gene dropdown drives, or null.
export function primaryStore(stores) {
    return stores.find((s) => s.facet === "gene") || null;
}

// Every other long store: each gets a dropdown of its own.
export function furtherStores(stores) {
    const primary = primaryStore(stores);
    return stores.filter((s) => s !== primary);
}

// Key of one name's values in the viewer's cache. A gene and a protein can share a name, and two datasets can
// share both, so the key holds all three.
export function cacheKey(datasetId, store, name) {
    return [datasetId, store.name, name].join("\u0000");
}

// The value at which the colour ramp reaches its top colour. Counts: the largest value, as before. Anything
// else (an intensity): the 99th percentile of the positive values, since one bright cell would otherwise
// flatten the ramp for all the others.
export function rampMax(values, store) {
    if (store.valueColumn === "count") {
        let mx = 1;
        for (const v of values) if (v > mx) mx = v;
        return mx;
    }
    const positive = [];
    for (const v of values) if (v > 0) positive.push(v);
    if (!positive.length) return 1;
    positive.sort((a, b) => a - b);
    return positive[Math.ceil(0.99 * positive.length) - 1];
}

// A stored value as shown to a person: divided by the store's scale when it has one; absent means zero.
export function shownValue(v, store) {
    if (v == null) return 0;
    return store.scale ? v / store.scale : v;
}

// The label of the hover row for the selected name.
export function hoverLabel(store, name) {
    if (store.facet === "gene") return name + " (facet)";
    return name + " (" + store.facet + (store.metric ? ", " + store.metric : "") + ")";
}

// Do the values loaded last belong to this selection? `loaded` is what the load recorded when its values became
// the shown ones ({ datasetId, store, name }, null before any). A store is known by its name, as cacheKey knows
// it, so the stores of a descriptor read again are the same stores.
export function sameSelection(loaded, datasetId, store, name) {
    const storeName = (s) => (s ? s.name : null);
    return !!loaded && loaded.datasetId === datasetId && storeName(loaded.store) === storeName(store)
        && loaded.name === name;
}

function _text(v) {
    if (v == null) return null;
    if (typeof v === "string") return v;
    if (v instanceof Uint8Array) return new TextDecoder().decode(v);
    return String(v);
}

// The rows [start, end) to read for one name from a table sorted by `column`: the row groups whose statistics
// include the name (a group without statistics is always read). null when no group can hold it.
export function rowSpan(rowGroups, column, name) {
    let cum = 0, start = -1, end = -1;
    for (const rg of rowGroups || []) {
        const n = Number(rg.num_rows);
        const col = (rg.columns || []).find((c) =>
            ((c.meta_data && c.meta_data.path_in_schema) || []).join(".") === column);
        const st = col && col.meta_data && col.meta_data.statistics;
        const lo = st ? _text(st.min_value != null ? st.min_value : st.min) : null;
        const hi = st ? _text(st.max_value != null ? st.max_value : st.max) : null;
        if (lo == null || hi == null || (name >= lo && name <= hi)) {
            if (start < 0) start = cum;
            end = cum + n;
        }
        cum += n;
    }
    return start < 0 ? null : [start, end];
}

/**
 * "The latest selection wins". Every load of a selection takes a number with `next()`; when its values
 * arrive, `isLatest(number)` says whether no other load has started since. A result that is no longer the
 * latest is dropped, so a slow answer cannot replace the values of a selection made after it.
 * @returns {{next: function(): number, isLatest: function(number): boolean}}
 */
export function latestOnly() {
    let last = 0;
    return {
        next() { last += 1; return last; },
        isLatest(number) { return number === last; },
    };
}
