// viewer2d/js/deck/facets.js
//
// Reading a dataset's facet stores (Parquet, by HTTP range) for the Cell Expression overlay and the hover
// panel. The same reads as the Leaflet viewer's main.js makes; they live in that file next to its map code and
// cannot be imported from it, so they are written out again here. What a store is and how its values are
// shown comes from FacetStores.mjs, which both viewers share.
//
// Every cache is kept per dataset: two datasets can list the same marker.

import { asyncBufferFromUrl, parquetMetadataAsync, parquetReadObjects } from '../vendor/hyparquet.min.js';
import { cacheKey, rowSpan, shownValue, hoverLabel, sameSelection } from '../FacetStores.mjs';

const BASE_URL = '';

const _long = new Map();   // cacheKey(dataset, store, name) -> Map(key -> value)
const _wide = new Map();   // dataset id -> {cellIds: string[]|null, markers: Map(marker -> Map), rows: Map|null, all: Promise|null}

function _wideOf(datasetId) {
    let w = _wide.get(datasetId);
    if (!w) { w = { cellIds: null, markers: new Map(), rows: null, all: null }; _wide.set(datasetId, w); }
    return w;
}

function _url(datasetId, href) {
    return `${BASE_URL}/tiles2d/${datasetId}/${href}`;
}

/**
 * One name's (key -> value) from a LONG store (genes with counts, proteins with intensities, ...). The table is
 * sorted by its name column, so only the row groups whose statistics include the name are read.
 */
export async function facetLongMap(datasetId, store, name) {
    const m = new Map();
    if (!store || !name) return m;
    const ck = cacheKey(datasetId, store, name);
    if (_long.has(ck)) return _long.get(ck);
    const file = await asyncBufferFromUrl({ url: _url(datasetId, store.href) });
    const md = await parquetMetadataAsync(file);
    const span = rowSpan(md.row_groups, store.nameColumn, name);
    if (span) {
        const rows = await parquetReadObjects({
            file, metadata: md, columns: [store.key, store.nameColumn, store.valueColumn],
            rowStart: span[0], rowEnd: span[1],
        });
        for (const r of rows) {
            if (r[store.nameColumn] === name) m.set(String(r[store.key]), Number(r[store.valueColumn]));
        }
    }
    _long.set(ck, m);
    return m;
}

/** The names of a store whose list is not in the descriptor: the key column of its per-name table. */
export async function facetStoreNames(datasetId, store) {
    if (store.names) return store.names;
    if (!store.terms || !store.terms.href) return [];
    const file = await asyncBufferFromUrl({ url: _url(datasetId, store.terms.href) });
    const col = store.terms.key || store.nameColumn;
    const rows = await parquetReadObjects({ file, columns: [col] });
    return rows.map((r) => String(r[col]));
}

/** The WIDE store's address (one float column per marker, keyed by cell_id), or null. */
export function facetWideHref(facets) {
    const a = ((facets && facets.assets) || []).find((x) => x.layout === 'wide');
    return a ? a.href : null;
}

// One marker column, joined to the cell_id column (read once per dataset).
async function _markerMap(datasetId, facets, marker) {
    const w = _wideOf(datasetId);
    if (w.markers.has(marker)) return w.markers.get(marker);
    const href = facetWideHref(facets);
    const m = new Map();
    if (!href || !marker) return m;
    const file = await asyncBufferFromUrl({ url: _url(datasetId, href) });
    const md = await parquetMetadataAsync(file);
    if (!w.cellIds) {
        const ids = await parquetReadObjects({ file, metadata: md, columns: ['cell_id'] });
        w.cellIds = ids.map((r) => String(r.cell_id));
    }
    const col = await parquetReadObjects({ file, metadata: md, columns: [marker] });
    for (let i = 0; i < col.length; i++) m.set(w.cellIds[i], Number(col[i][marker]));
    w.markers.set(marker, m);
    return m;
}

/** The whole wide store, once (small datasets only: `facets.prefetch`). The hover panel reads it. */
export function facetPrefetchAll(datasetId, facets) {
    const w = _wideOf(datasetId);
    if (w.all) return w.all;
    const href = facetWideHref(facets);
    if (!href) return Promise.resolve();
    w.all = (async () => {
        const file = await asyncBufferFromUrl({ url: _url(datasetId, href) });
        const md = await parquetMetadataAsync(file);
        const rows = await parquetReadObjects({ file, metadata: md });
        w.rows = new Map(rows.map((r) => [String(r.cell_id), r]));
    })();
    w.all.catch(() => { w.all = null; });   // a failed read is tried again
    return w.all;
}

/** A marker's (cell_id -> value): from the prefetched store when there is one, else its column alone. */
export async function facetWideMap(datasetId, facets, marker) {
    if (!marker) return new Map();
    if (facets && facets.prefetch) {
        await facetPrefetchAll(datasetId, facets);
        const m = new Map();
        const rows = _wideOf(datasetId).rows;
        if (rows) rows.forEach((row, cid) => { m.set(cid, Number(row[marker])); });
        return m;
    }
    return _markerMap(datasetId, facets, marker);
}

// The muDM Feature JSON of a hovered cell as it is defined (`?debug`): the inline properties, and the declared
// facets as references that are not resolved here.
function _featureJSON(metadata, datasetId, props) {
    const f = metadata.facets, cid = String(props.cell_id);
    const inline = {};
    for (const k in props) { if (k !== 'layer_type') inline[k] = props[k]; }
    const facets = {};
    (f.assets || []).forEach((a) => {
        const vocab = (f.fieldenums && f.fieldenums[a.facet]) || null;
        facets[a.facet] = {
            $ref: _url(datasetId, a.href), mediaType: a.media_type, storage: f.storage,
            key: a.key || f.key, keyValue: cid, layout: a.layout,
            vocabulary: vocab ? { field: a.facet, size: vocab.length, declaredIn: 'TileLayer.fieldenums' } : undefined,
        };
    });
    return {
        type: 'Feature', id: props.cell_id, featureClass: 'cell',
        geometry: { type: 'Polygon', $tiled: `${metadata.vectors.path} + features.parquet (muDM binary tile geometry)` },
        properties: inline, facets: facets,
    };
}

// Every marker of one cell from the prefetched wide store, highest first, as one row of the hover panel.
function _withMarkers(out, metadata, datasetId, cid) {
    const f = metadata.facets;
    const rows = _wideOf(datasetId).rows;
    if (!rows) return;
    const row = rows.get(cid);
    if (!row) return;
    const fmt = (v) => { v = Number(v); return Math.abs(v) >= 1 ? v.toFixed(2) : Number(v.toPrecision(2)); };
    const pairs = Object.keys(f.fields || {}).map((k) => [k, Number(row[k])])
        .filter((p) => isFinite(p[1])).sort((a, b) => b[1] - a[1]);
    if (pairs.length) out['markers (facet)'] = pairs.map((p) => p[0] + ' ' + fmt(p[1])).join('  ·  ');
}

/**
 * A hovered feature's properties with its facet data added, for the hover panel. Only a cell of the facet
 * layer gets anything; every other feature comes back unchanged.
 * @param {object} props
 * @param {{metadata: object, datasetId: string, gene: string, store: object|null, values: Map|null,
 *   valuesOf: object|null, debug: boolean}} sel - the overlay's selection and the values loaded for it
 */
export function withFacets(props, sel) {
    const f = sel.metadata.facets;
    if (!f || !props || props.cell_id == null || props.layer_type !== f.layer) return props;
    const cid = String(props.cell_id);
    const out = Object.assign({}, props);
    if (f.layout === 'wide') _withMarkers(out, sel.metadata, sel.datasetId, cid);
    // The chosen name's value: of a long store (a wide block can hold one too), or of the inline tags.
    if ((sel.store || f.layout !== 'wide') && sel.gene && sameSelection(sel.valuesOf, sel.datasetId, sel.store, sel.gene)) {
        // Only from values loaded for this very selection: none while it loads or after a switch.
        const v = sel.values.get(cid);
        if (sel.store) out[hoverLabel(sel.store, sel.gene)] = shownValue(v, sel.store);
        else out[sel.gene + ' (facet)'] = (v == null ? 0 : v);
    }
    if (sel.debug) out['muDM (debug)'] = JSON.stringify(_featureJSON(sel.metadata, sel.datasetId, props));
    return out;
}
