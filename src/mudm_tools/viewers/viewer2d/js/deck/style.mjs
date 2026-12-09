// viewer2d/js/deck/style.mjs
//
// How a vector feature is drawn: the Leaflet viewer's style rule (main.js, setupVectorLayer and the Cell
// Expression overlay), split into the parts deck.gl asks for one at a time. Whether a feature is drawn at all
// is one number per feature (`shown`, read by the data filter on the GPU), so a layer toggle or a filter
// change recomputes that number only; the colours are recomputed when a colour map or a selection changes.
//
// Pure functions, no DOM and no deck.gl. Colours are [r, g, b] or [r, g, b, a] on 0..255.
//
// `def` is a layer of the descriptor ({id, type, min_zoom, ...}) with its colour parsed into `def.rgb`.
// `env` is what the page has chosen:
//   hidden      Set of layer ids that are unticked
//   filterValue the feature filter's value ('' for none)
//   colors      Map(name -> [r, g, b]) from gene_colormap.json, or null
//   defaultRgb  the colour map's colour for a name it does not list
//   hiddenCats  Set of unticked legend categories, or null
//   catOf       {gene: category} from the colour map, or null
//   pointRadius the point size slider's value
//   expr        the Cell Expression overlay: {on, layer, floor, gene, store, values, max}, or null
//   hoverLine   the line feature under the pointer: {layer, featureId}, or null

/** Leaflet's path colour: what a layer without a colour of its own is drawn in. */
export const DEFAULT_RGB = [51, 136, 255];

/** total_counts at which the 'all genes' ramp reaches its top colour. */
export const CELL_EXPR_MAX = 300;

const NONE = [0, 0, 0, 0];
const DIM = [26, 26, 26, 31];   // a cell without the selected gene: #1a1a1a at 0.12

/** '#rgb', '#rrggbb' or 'rgb(r, g, b)' as [r, g, b]; null for anything else. */
export function rgb(v) {
    if (typeof v !== 'string') return null;
    const s = v.trim();
    let m = /^#?([0-9a-f]{6})$/i.exec(s);
    if (m) return [0, 2, 4].map((k) => parseInt(m[1].substr(k, 2), 16));
    m = /^#?([0-9a-f]{3})$/i.exec(s);
    if (m) return [0, 1, 2].map((k) => parseInt(m[1][k] + m[1][k], 16));
    m = /^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i.exec(s);
    if (m) return [1, 2, 3].map((k) => Math.min(255, Number(m[k])));
    return null;
}

/** The expression ramp (jet over the cube root of t): dark blue, blue, cyan, green, yellow, red, dark red. */
export function exprRamp(t) {
    t = Math.max(0, Math.min(1, Math.cbrt(t)));
    const s = [[0, 0, 143], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0], [128, 0, 0]];
    const f = t * (s.length - 1), i = Math.min(Math.floor(f), s.length - 2), g = f - i, a = s[i], b = s[i + 1];
    return [Math.round(a[0] + (b[0] - a[0]) * g), Math.round(a[1] + (b[1] - a[1]) * g), Math.round(a[2] + (b[2] - a[2]) * g)];
}

/** One gene's count from a sparse `{"GENE":n,...}` expression tag, without parsing all of it (the legacy inline layout). */
export function geneCountInline(exprStr, g) {
    if (!exprStr || !g) return 0;
    const key = '"' + g + '":';
    const i = exprStr.indexOf(key);
    if (i < 0) return 0;
    let j = i + key.length, n = '';
    while (j < exprStr.length) { const ch = exprStr[j]; if (ch >= '0' && ch <= '9') { n += ch; j++; } else break; }
    return n ? +n : 0;
}

function _category(p) {
    return p.cell_type || p.cluster || p.class || p.category;
}

/** Is the feature drawn by the layer's own style (not counting the expression overlay)? */
export function baseShown(p, def, z, env) {
    if (z < (def.min_zoom || 0)) return false;   // the layer's display floor
    if (env.hidden.has(def.id)) return false;
    const filter = env.filterValue;
    if (filter) {
        if (def.type === 'polygon') {
            // Only cells that carry a category are filtered: where the filter is a gene filter for the
            // transcripts, the cell boundaries stay.
            const c = _category(p);
            if (c != null && c !== filter) return false;
        } else if (def.type === 'point' && p.gene_name !== filter) {
            return false;
        }
    }
    if (env.colors) {
        const cats = env.hiddenCats;
        if (def.type === 'point' && p.gene_name) {
            if (cats && cats.size) {
                const cat = (env.catOf && env.catOf[p.gene_name]) || 'Other';
                if (cats.has(cat)) return false;
            }
            return true;
        }
        const c = _category(p) || p.gene_name;
        if (c && env.colors.has(c) && cats && cats.has(c)) return false;
    }
    return true;
}

/**
 * The Cell Expression overlay's colour of a feature, or null where the overlay does not draw it: another
 * layer, a tile below the overlay's floor, the overlay switched off.
 */
export function exprColor(p, def, z, env) {
    const e = env.expr;
    if (!e || !e.on || def.id !== e.layer || z < e.floor) return null;
    if (e.gene) {
        let v;
        if (e.store) v = (e.values && p.cell_id != null) ? e.values.get(String(p.cell_id)) : undefined;
        else v = p.expression != null ? geneCountInline(p.expression, e.gene) : undefined;
        if (v == null || v === 0) return DIM;
        const c = exprRamp(v / e.max);
        return [c[0], c[1], c[2], 230];
    }
    if (p.total_counts == null) return null;   // 'all genes' without the inline total: nothing to show
    const c = exprRamp((+p.total_counts) / CELL_EXPR_MAX);
    return [c[0], c[1], c[2], 217];
}

/** 1 when the feature is drawn, by its own style or by the overlay; 0 when it is not (and cannot be hovered). */
export function shown(p, def, z, env) {
    return (baseShown(p, def, z, env) || exprColor(p, def, z, env) !== null) ? 1 : 0;
}

// The colour a colour map gives the feature, or null: a point by its gene, anything else by its category.
function _mapped(p, def, env) {
    if (!env.colors) return null;
    if (def.type === 'point' && p.gene_name) return env.colors.get(p.gene_name) || env.defaultRgb;
    const c = _category(p) || p.gene_name;
    return (c && env.colors.get(c)) || null;
}

function _isMappedPoint(p, def, env) {
    return !!env.colors && def.type === 'point' && !!p.gene_name;
}

export function fillColor(p, def, z, env) {
    const ex = exprColor(p, def, z, env);
    if (ex) return ex;
    if (def.type === 'line') return NONE;
    const m = _mapped(p, def, env);
    if (m) return [m[0], m[1], m[2], _isMappedPoint(p, def, env) ? 179 : 115];   // 0.7, 0.45
    const c = def.rgb;
    return [c[0], c[1], c[2], def.type === 'point' ? 179 : 0];   // a polygon is an outline; it is still hovered inside
}

export function lineColor(p, def, z, env) {
    // The overlay draws a cell that its own layer does not: fill only.
    const e = env.expr;
    if (e && e.on && def.id === e.layer && !baseShown(p, def, z, env)) return NONE;
    const m = _mapped(p, def, env);
    if (m) return [m[0], m[1], m[2], 255];
    const c = def.rgb;
    if (def.type === 'line') return [c[0], c[1], c[2], _isHoverLine(p, def, env) ? 255 : 230];
    return [c[0], c[1], c[2], def.type === 'polygon' ? 204 : 255];
}

/** The outline width in screen pixels. */
export function lineWidth(p, def, env) {
    if (def.type === 'line' && _isHoverLine(p, def, env)) return 4;
    if (_mapped(p, def, env)) return 1;
    if (def.type === 'line') return 2;
    if (def.type === 'polygon') return 1;
    return env.pointRadius < 3 ? 1 : 2;   // under 3 px a point's outline is at most 1 px
}

function _isHoverLine(p, def, env) {
    const h = env.hoverLine;
    return !!h && h.layer === def.id && p.feature_id != null && String(p.feature_id) === String(h.featureId);
}
