// viewer2d/js/deck/colorBy.mjs
//
// What the layer panel's sections offer for a dataset: which layer the Cells section draws, what "Color by"
// lists, which names "Filter by" lists, and what the legend shows. The wording and the behaviour are the 3D
// viewer's ("Color by": the uncoloured entry first, then one entry per thing to colour by; "Filter by": nothing ticked shows
// everything, ticked names show only themselves).
//
// Pure functions, no DOM and no fetch.

import { longStores, primaryStore, furtherStores } from '../FacetStores.mjs';
import { rampHex } from '../ValueRamp.js';

/** The title of a layer's section: what the layer holds. A layer not listed is titled by its id. */
export const SECTION_TITLES = { cells: 'Cells', nuclei: 'Nuclei', transcripts: 'Transcripts' };

const DIM_HEX = '#1a1a1a';   // style.mjs draws a cell without a value in it

function _layers(metadata) {
    const layers = (metadata && metadata.vectors && metadata.vectors.layers) || [];
    return layers.filter((l) => !(l.min_zoom > l.max_zoom));   // a placeholder layer can never show
}

/** The layer the Cells section draws, or null: the facets' layer, else `cells`, else the first polygon layer. */
export function sectionLayer(metadata) {
    const layers = _layers(metadata);
    const m = metadata || {};
    const named = (m.facets && m.facets.layer) || (m.expression_lod && m.expression_lod.enabled && m.expression_lod.layer);
    const polygons = layers.filter((l) => l.type === 'polygon');
    return layers.find((l) => l.id === named) || polygons.find((l) => l.id === 'cells') || polygons[0] || null;
}

/**
 * The layer the points section filters, or null: the first point layer that can show and is not the Cells
 * section's own. A layer has one section: cells drawn as points that carry the facets are the Cells section's.
 */
export function pointLayer(metadata) {
    const own = sectionLayer(metadata);
    return _layers(metadata).find((l) => l.type === 'point' && l !== own) || null;
}

/**
 * The colour map's categories as the two things they are. A category that lists itself among its names is a
 * category of features (a cell type) and belongs to the Cells section; any other is a group of names (genes)
 * and belongs to the points section, with "Other" for a name in no group. Without a Cells section every
 * category goes to the points section.
 */
export function splitCategories(colorMap, hasSection) {
    const features = [], groups = [];
    const categories = (colorMap && colorMap.categories) || {};
    for (const name of Object.keys(categories)) {
        const def = categories[name] || {};
        const own = Array.isArray(def.genes) && def.genes.includes(name);
        (own && hasSection ? features : groups).push({ name, color: def.color || '#888888' });
    }
    if (groups.length) groups.push({ name: 'Other', color: (colorMap && colorMap.default_color) || '#888888' });
    return { features, groups };
}

function _featureLabel(metadata) {
    return (metadata && metadata.vectors && metadata.vectors.feature_label) || '';
}

/** What a category of features is called: the dataset's own word when it has no point layer, else "Cell type". */
export function categoryLabel(metadata) {
    return (!pointLayer(metadata) && _featureLabel(metadata)) || 'Cell type';
}

/**
 * What the points section's list is called: groups of the dataset's names ("Gene group"), or the names themselves
 * where every category lists only itself (classes drawn as points).
 */
export function groupLabel(metadata, colorMap) {
    const label = _featureLabel(metadata) || 'Gene';
    const categories = (colorMap && colorMap.categories) || {};
    const names = Object.keys(categories);
    const own = names.length > 0 && names.every((n) => Array.isArray(categories[n].genes) && categories[n].genes.includes(n));
    return own ? label : label + ' group';
}

/**
 * The entries of "Color by" for the Cells section, in the order shown: None, the categories when the
 * dataset has them, then one per store. An entry is {key, label, mode} and, for a store, what names it and reads
 * it: `store` (a long store; `primary` for the one whose names are the dataset's name list), `wide` with
 * `names`, `total` (the inline total), `inline` (a name carried in the tiles); `nameLabel` is the word for one
 * of its names.
 */
export function colorByEntries(metadata, features, label = 'Cell type') {
    const m = metadata || {};
    // The first entry colours nothing: the layer as it is, its cells outlines in the layer's colour. (The 3D viewer
    // calls its first entry "Original": a 3D feature has a colour of its own to go back to.)
    const entries = [{ key: 'original', label: 'None', mode: 'original' }];
    if (features && features.length) {
        entries.push({ key: 'category', label: `${label} (${features.length})`, mode: 'category' });
    }
    const facets = m.facets;
    const nameWord = (_featureLabel(m) || 'Gene');
    if (facets && facets.storage !== 'inline') {
        // An asset says its own layout, so a wide block can hold long stores too: the gene store comes first,
        // then the wide store, then the other long stores.
        const stores = longStores(facets);
        const primary = primaryStore(stores);
        const storeEntry = (store) => ({
            key: 'store:' + store.name, label: store.label + ' (range)', mode: 'value', store,
            primary: store === primary, nameLabel: store.label.toLowerCase(),
        });
        if (primary) entries.push(storeEntry(primary));
        if (facets.layout === 'wide') {
            const names = Object.keys(facets.fields || {}).sort();
            const asset = (facets.assets || []).find((a) => a && a.layout === 'wide');   // the store facets.js reads
            const title = (asset && asset.title) || 'Marker';
            if (names.length) {
                entries.push({ key: 'wide', label: title + ' (range)', mode: 'value', wide: true, names, nameLabel: title.toLowerCase() });
            }
        }
        for (const store of furtherStores(stores)) entries.push(storeEntry(store));
    } else if (facets || (m.expression_lod && m.expression_lod.enabled)) {
        entries.push({ key: 'inline:total', label: 'Total counts (range)', mode: 'value', total: true });
        entries.push({ key: 'inline:name', label: nameWord + ' (range)', mode: 'value', inline: true, nameLabel: nameWord.toLowerCase() });
    }
    return entries;
}

/** The entry a dataset opens on: its categories when it has them (the first view is by cell type), else None. */
export function firstEntry(entries) {
    return entries.find((e) => e.mode === 'category') || entries[0];
}

/** A number as the panel shows it: whole from 100 up, three digits below. */
export function shownNumber(v) {
    const n = Number(v) || 0;
    return Math.abs(n) >= 100 ? String(Math.round(n)) : String(Number(n.toPrecision(3)));
}

/**
 * The legend of a store colouring: five stops of the ramp with the values drawn in them (a value sits at the
 * cube root of its share of `max`, style.mjs), in the units shown to a person (`scale`), and "out of range"
 * while a range input is set.
 */
export function valueLegend(max, { lo = null, hi = null, scale = null } = {}) {
    const items = [];
    for (let i = 0; i <= 4; i++) {
        const t = i / 4;
        const v = max * t * t * t;
        // the lowest stop is the colour just above zero: a cell with zero itself is not filled
        items.push({ label: i === 0 ? '> 0' : shownNumber(scale ? v / scale : v), color: rampHex(t) });
    }
    const ranged = lo != null || hi != null;
    items.push({ label: ranged ? '0, no value or out of range' : '0 or no value', color: DIM_HEX });
    return items;
}

/** The text of a range input as a number in the store's units, or null for an empty or unreadable input. */
export function rangeValue(text, scale) {
    const s = String(text == null ? '' : text).trim();
    if (!s) return null;
    const n = Number(s);
    if (!Number.isFinite(n)) return null;
    return scale ? n * scale : n;
}

/**
 * The names "Filter by" hides, over its lists ({names, ticked}): a list with nothing ticked hides nothing, a
 * list with ticked names hides all its others.
 */
export function hiddenNames(lists) {
    const hidden = new Set();
    for (const { names, ticked } of lists) {
        if (!ticked || !ticked.size) continue;
        for (const n of names) if (!ticked.has(n)) hidden.add(n);
    }
    return hidden;
}
