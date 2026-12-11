// "Color by" of the WebGPU viewer: main.js's colour-by code (the dropdown, categorical palettes, the numeric ramp with
// its range inputs, the legend and the feature list's swatches), copied with the tile manager replaced by the tile
// store (getStore()), whose feature table turns the palette into the colours the renderer reads. Three differences:
// hyparquet is imported statically (the same vendored file and functions; new modules version every dynamic
// import), the legend's text is escaped, so a value is never read as HTML, and a facet column that answers after a
// dataset switch is dropped.
import { fieldLabel } from './fieldLabels.js';
import { asyncBufferFromUrl, parquetMetadataAsync, parquetReadObjects } from './vendor/hyparquet.min.js';

// 20 visually distinct colors for categorical palettes
const PALETTE_COLORS = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
    '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4',
    '#469990', '#dcbeff', '#9a6324', '#fffac8', '#800000',
    '#aaffc3', '#808000', '#ffd8b1', '#000075', '#a9a9a9',
];

const COLOR_NO_MATCH = '#444444';

/**
 * Extract the filter schema + facet-store descriptor for the currently loaded pyramid, if any.
 * Both come from the muDM TileModel (the store's descriptor, set in init()): the per-feature filter-field schema
 * lives at vector_layers[0], and the columnar facet-store parquet is declared as a role="facets" asset. Either/both
 * can be null (older, un-migrated pyramids), in which case callers fall back to the features.json-derived path.
 */
export function facetContext(s) {
    const desc = s.descriptor;
    const schema = desc?.vector_layers?.[0] || null;
    const fa = (desc?.assets || []).find(a => a.role === 'facets');
    const facetStore = fa ? { baseUrl: s.baseUrl, href: fa.href, key: fa.key } : null;
    return { schema, facetStore };
}

/**
 * Discover colorable attributes from feature index.
 * Excludes structural keys and id_fields from features.json config.
 * Returns [{key, label, type: 'categorical'|'numeric', values: string[], numericRange: [min,max]|null}].
 */
function discoverAttributes(featureIndex, idFields) {
    const SKIP = new Set(['color', 'tiles', 'acronym']);
    if (idFields) for (const f of idFields) SKIP.add(f);

    const attrMeta = {};  // key → {values: Set, allNumeric: bool, min, max}
    for (const feat of Object.values(featureIndex)) {
        for (const [key, val] of Object.entries(feat)) {
            if (SKIP.has(key)) continue;
            if (val === null || val === undefined || typeof val === 'object') continue;
            if (!attrMeta[key]) attrMeta[key] = { values: new Set(), allNumeric: true, min: Infinity, max: -Infinity };
            const num = typeof val === 'number' ? val : Number(val);
            if (isNaN(num)) {
                attrMeta[key].allNumeric = false;
                attrMeta[key].values.add(String(val));
            } else {
                attrMeta[key].values.add(String(val));
                attrMeta[key].min = Math.min(attrMeta[key].min, num);
                attrMeta[key].max = Math.max(attrMeta[key].max, num);
            }
        }
    }

    const result = [];
    for (const [key, meta] of Object.entries(attrMeta)) {
        if (meta.values.size < 2) continue;
        const label = fieldLabel(key);
        const type = meta.allNumeric ? 'numeric' : 'categorical';
        const values = [...meta.values].sort((a, b) =>
            type === 'numeric' ? Number(a) - Number(b) : a.localeCompare(b));
        const numericRange = type === 'numeric' ? [meta.min, meta.max] : null;
        result.push({ key, label, type, values, numericRange });
    }
    return result.sort((a, b) => a.key.localeCompare(b.key));
}

/**
 * Colorable attributes straight from the muDM TileModel descriptor schema (vector_layers[0]
 * fields/fieldenums/fieldranges) — no per-feature scan, so it works even when features.json has been
 * slimmed to just the spatial index. Mirrors FeatureSelector._discoverFilterAttrs' schema branch.
 * Numeric attrs get `values: []` here (the distinct values aren't in the schema); the color-by
 * handler fills them from the facet-store column when the attribute is selected.
 */
function discoverAttributesFromSchema(schema) {
    const fields = schema.fields || {}, enums = schema.fieldenums || {}, ranges = schema.fieldranges || {};
    const out = [];
    for (const [key, type] of Object.entries(fields)) {
        const label = fieldLabel(key);
        if (type === 'number' && ranges[key]) {
            out.push({ key, label, type: 'numeric', values: [], numericRange: ranges[key] });
        } else if (enums[key]) {
            out.push({ key, label, type: 'categorical', values: enums[key], numericRange: null });
        }
    }
    return out.sort((a, b) => a.key.localeCompare(b.key));
}

/**
 * Build a color palette for a set of values.
 * Returns Map<string, string> (value → hex color).
 */
function buildPalette(values) {
    const palette = new Map();
    for (let i = 0; i < values.length; i++) {
        if (i < PALETTE_COLORS.length) {
            palette.set(values[i], PALETTE_COLORS[i]);
        } else {
            // Fall back to HSL for large palettes
            const hue = (i * 137.508) % 360;  // golden angle for max spread
            palette.set(values[i], `hsl(${hue.toFixed(0)}, 65%, 55%)`);
        }
    }
    return palette;
}

// Continuous value ramp for numeric color-by: blue (low) -> red (high). Replaces the old binary
// in-range/out-of-range highlight, which painted every mesh one flat color at full range so
// "color by a numeric feature" looked like it did nothing.
function _rampColor(t) { t = Math.max(0, Math.min(1, t)); return `hsl(${((1 - t) * 240).toFixed(0)}, 75%, 52%)`; }

/** `text` with the characters HTML gives a meaning to written as entities. */
function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
}

/**
 * Wire the page's "Color by" controls (#color-by-select, #color-by-range, #color-legend) to the tile store getStore()
 * returns. onRecolor(t0), when given, gets the performance.now() taken just before each colour change a user makes.
 * Returns { populate(featureIndex, idFields), reset(), clearCache() }: populate fills the dropdown for the loaded
 * dataset, reset goes back to the features' own colours, clearCache forgets the facet columns read so far.
 */
export function createColorBy({ getStore, featureSelector, requestRender = () => {}, onRecolor = null }) {
    const colorBySelect = document.getElementById('color-by-select');
    const colorLegend = document.getElementById('color-legend');
    const colorByRangeContainer = document.getElementById('color-by-range');

    let _cachedAttributes = [];
    let _colorByFromSchema = false;   // true when the dropdown was built from the descriptor schema + facet store

    /** A colour change a user asked for: the store recolours, the next frame uploads it. */
    function setColorBy(attr, palette) {
        const store = getStore();
        if (!store) return;
        const t0 = performance.now();
        store.setColorBy(attr, palette);
        if (onRecolor) onRecolor(t0);
        requestRender();
    }

    // Lazily read one column (keyed by the facet key) from the facet-store parquet via hyparquet and cache
    // it as a name -> value Map. Lets color-by resolve per-feature attribute values when they no longer live
    // in features.json (Phase 5 slim). Cache key includes the pyramid URL so a switch can't serve stale values.
    const _facetColCache = new Map();
    async function loadFacetColumn(facetStore, attr) {
        const ck = `${facetStore.baseUrl}${facetStore.href}|${attr}`;
        if (_facetColCache.has(ck)) return _facetColCache.get(ck);
        const file = await asyncBufferFromUrl({ url: facetStore.baseUrl + facetStore.href });
        const meta = await parquetMetadataAsync(file);
        const rows = await parquetReadObjects({ file, metadata: meta, columns: [facetStore.key, attr] });
        const m = new Map();
        for (const r of rows) m.set(String(r[facetStore.key]), r[attr]);
        _facetColCache.set(ck, m);
        return m;
    }

    /**
     * Populate the color-by dropdown from feature index.
     */
    function populateColorByDropdown(featureIndex, idFields) {
        // Clear existing options except "Original"
        while (colorBySelect.options.length > 1) {
            colorBySelect.remove(1);
        }
        // Prefer the muDM TileModel descriptor schema + facet store (values read by-column from the parquet)
        // when both are present — this survives a slimmed features.json. Else scan the (fat) feature index.
        const fc = facetContext(getStore());
        _colorByFromSchema = !!(fc.schema && fc.schema.fields && Object.keys(fc.schema.fields).length && fc.facetStore);
        const attrs = _colorByFromSchema ? discoverAttributesFromSchema(fc.schema)
                                         : discoverAttributes(featureIndex, idFields);
        for (const attr of attrs) {
            const opt = document.createElement('option');
            opt.value = attr.key;
            const suffix = attr.type === 'numeric' ? ' (range)' : ` (${attr.values.length})`;
            opt.textContent = attr.label + suffix;
            colorBySelect.appendChild(opt);
        }
        colorBySelect.value = '';
        _cachedAttributes = attrs;
    }

    function showColorByRange(attrInfo) {
        colorByRangeContainer.innerHTML = '';
        if (!attrInfo || attrInfo.type !== 'numeric') {
            colorByRangeContainer.style.display = 'none';
            return;
        }
        colorByRangeContainer.style.display = '';
        const [dataMin, dataMax] = attrInfo.numericRange;

        const row = document.createElement('div');
        row.className = 'filter-numeric-row';

        const makeInput = (placeholder) => {
            const inp = document.createElement('input');
            inp.type = 'number';
            inp.className = 'filter-numeric-input';
            inp.placeholder = placeholder;
            inp.step = 'any';
            return inp;
        };

        const minLabel = document.createElement('span');
        minLabel.textContent = '≥'; // ≥
        minLabel.className = 'filter-numeric-label';
        const minInput = makeInput(String(dataMin));

        const maxLabel = document.createElement('span');
        maxLabel.textContent = '≤'; // ≤
        maxLabel.className = 'filter-numeric-label';
        const maxInput = makeInput(String(dataMax));

        const update = () => {
            const rMin = minInput.value !== '' ? parseFloat(minInput.value) : null;
            const rMax = maxInput.value !== '' ? parseFloat(maxInput.value) : null;
            applyNumericColorBy(attrInfo, rMin, rMax);
        };
        minInput.addEventListener('input', update);
        maxInput.addEventListener('input', update);

        row.appendChild(minLabel);
        row.appendChild(minInput);
        row.appendChild(maxLabel);
        row.appendChild(maxInput);

        const hint = document.createElement('div');
        hint.className = 'filter-range-hint';
        hint.textContent = `Range: ${dataMin.toLocaleString()} – ${dataMax.toLocaleString()}`;

        colorByRangeContainer.appendChild(row);
        colorByRangeContainer.appendChild(hint);
    }

    function applyNumericColorBy(attrInfo, rangeMin, rangeMax) {
        const attr = attrInfo.key;
        // Build palette: each unique value → match or no-match color
        const palette = new Map();
        const [rMin, rMax] = attrInfo.numericRange || [0, 1];
        const span = (rMax - rMin) || 1;
        for (const val of attrInfo.values) {
            const num = Number(val);
            let matches = true;
            if (rangeMin !== null && num < rangeMin) matches = false;
            if (rangeMax !== null && num > rangeMax) matches = false;
            // in filter range -> position on the value ramp; outside -> dimmed
            palette.set(val, matches ? _rampColor((num - rMin) / span) : COLOR_NO_MATCH);
        }

        setColorBy(attr, palette);

        // Build name → color map for sidebar swatches
        const nameColorMap = new Map();
        for (const [name, feat] of Object.entries(getStore().featureIndex)) {
            const val = String(feat[attr] ?? '');
            nameColorMap.set(name, palette.get(val) || COLOR_NO_MATCH);
        }
        featureSelector.updateSwatchColors(nameColorMap);

        // Legend: a 5-stop gradient across the data range (matches the mesh ramp), plus a dimmed
        // "out of range" swatch only when a min/max filter is active.
        const items = new Map();
        for (let i = 0; i <= 4; i++) {
            const t = i / 4;
            items.set((rMin + t * span).toLocaleString(undefined, { maximumFractionDigits: 2 }), _rampColor(t));
        }
        if (rangeMin !== null || rangeMax !== null) items.set('out of range', COLOR_NO_MATCH);
        updateLegend(attr, items);
    }

    /**
     * Update the color legend overlay.
     */
    function updateLegend(attribute, palette) {
        if (!attribute || !palette || palette.size === 0) {
            colorLegend.style.display = 'none';
            return;
        }
        const attr = _cachedAttributes.find(a => a.key === attribute);
        const label = escapeHtml(attr?.label || attribute);

        let html = `<h4>${label}</h4>`;
        for (const [value, color] of palette) {
            const val = escapeHtml(value);
            html += `<div class="legend-item">` +
                `<span class="legend-swatch" style="background:${escapeHtml(color)}"></span>` +
                `<span class="legend-label" title="${val}">${val}</span></div>`;
        }
        colorLegend.innerHTML = html;
        colorLegend.style.display = '';
    }

    colorBySelect.addEventListener('change', async () => {
        const attr = colorBySelect.value;
        if (!attr) {
            setColorBy(null, null);
            featureSelector.updateSwatchColors(null);
            updateLegend(null, null);
            showColorByRange(null);
            return;
        }
        const attrInfo = _cachedAttributes.find(a => a.key === attr);
        if (!attrInfo) return;

        // When the color-by list came from the descriptor schema, the attribute values live in the facet
        // store (not the slimmed features.json). Load that column once and inject it into the feature index
        // so the palette build, the sidebar swatch map, and the feature table's colour rule (which reads
        // featureIndex[name][attr]) all work unchanged. Idempotent when the values are already present.
        const fc = facetContext(getStore());
        if (_colorByFromSchema && fc.facetStore) {
            // A dataset switch replaces the store's feature index: a column read for the previous dataset that answers
            // after the switch must not land in the next dataset's index, nor colour it.
            const index = getStore().featureIndex;
            try {
                const col = await loadFacetColumn(fc.facetStore, attr);
                if (getStore()?.featureIndex !== index) return;
                for (const [name, feat] of Object.entries(index)) feat[attr] = col.get(name);
                if (attrInfo.type === 'numeric') {
                    // Distinct values as STRINGS — applyNumericColorBy + the feature table key the palette by
                    // String(feat[attr]), so a number-keyed palette would never match (all no-match grey). The
                    // [min,max] range comes from the descriptor schema (fieldranges); do NOT Math.min(...col)/max
                    // spread the whole column — RangeError on the ~176k-arg giants.
                    attrInfo.values = [...new Set([...col.values()]
                        .filter(v => v != null && !Number.isNaN(Number(v))).map(v => String(v)))]
                        .sort((a, b) => Number(a) - Number(b));
                }
            } catch (err) {
                console.error(`color-by: failed to read "${attr}" from the facet store`, err);
            }
        }

        // A newer color-by selection may have arrived while we awaited the facet column; drop this stale
        // result so the applied coloring always matches the current dropdown value.
        if (colorBySelect.value !== attr) return;

        if (attrInfo.type === 'numeric') {
            // Numeric: show range controls, default to full range (all match)
            showColorByRange(attrInfo);
            applyNumericColorBy(attrInfo, null, null);
        } else {
            // Categorical: discrete palette
            showColorByRange(null);
            const palette = buildPalette(attrInfo.values);
            setColorBy(attr, palette);
            const nameColorMap = new Map();
            for (const [name, feat] of Object.entries(getStore().featureIndex)) {
                const val = String(feat[attr] ?? '');
                nameColorMap.set(name, palette.get(val) || '#555555');
            }
            featureSelector.updateSwatchColors(nameColorMap);
            updateLegend(attr, palette);
        }
    });

    return {
        populate: populateColorByDropdown,
        /** Back to the features' own colours: store, list swatches, legend and range controls (main.js's loadPyramid). */
        reset() {
            const store = getStore();
            if (store) store.setColorBy(null, null);
            featureSelector.updateSwatchColors(null);
            updateLegend(null, null);
            showColorByRange(null);
        },
        /** Forget the facet columns read so far (a dataset switch; they are keyed by URL and never read again). */
        clearCache() { _facetColCache.clear(); },
    };
}
