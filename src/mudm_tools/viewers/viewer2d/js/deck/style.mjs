// viewer2d/js/deck/style.mjs
//
// How a vector feature is drawn, split into the parts deck.gl asks for one at a time. One layer (the Cells
// section's) is drawn as the section says: Original, by category, or by a store's values; every other layer
// by its own colour, or the colour map's where it has one. Whether a feature is drawn at all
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
//   cells       how the Cells section draws the features of its layer, or null (no section):
//               {layer, outlines, opacity, mode: 'original' | 'category' | 'value',
//                gene, store, total, values, max, lo, hi}  (the last seven: a store colouring)
//   hoverLine   the line feature under the pointer: {layer, featureId}, or null

import { rampRgb } from '../ValueRamp.js';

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

/**
 * The colour of a value at share t of the ramp's top (0..1): the common ramp (ValueRamp.js) at the cube root of
 * t, so that low counts keep apart.
 */
export function valueRgb(t) {
    return rampRgb(Math.cbrt(Math.max(0, Math.min(1, Number(t) || 0))));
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

/** Is the feature drawn? The layer's floor, its row, the name filter and the names Filter by hides, under every colouring. */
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

// The section that draws this layer, or null.
function _section(def, env) {
    const c = env.cells;
    return (c && c.layer === def.id) ? c : null;
}

/**
 * The store colouring's colour of a feature, or null where it gives none: another layer, another colouring, no
 * name chosen yet, a tile without the inline total. A feature without a value, with zero, or outside the range
 * inputs is dim.
 */
export function valueColor(p, def, env) {
    const c = _section(def, env);
    if (!c || c.mode !== 'value') return null;
    let v;
    if (c.gene) {
        if (c.store) v = (c.values && p.cell_id != null) ? c.values.get(String(p.cell_id)) : undefined;
        else v = p.expression != null ? geneCountInline(p.expression, c.gene) : undefined;
    } else if (c.total) {
        if (p.total_counts == null) return null;
        v = +p.total_counts;
    } else {
        return null;
    }
    if (v == null || v === 0) return DIM;
    if ((c.lo != null && v < c.lo) || (c.hi != null && v > c.hi)) return DIM;
    const rgbv = valueRgb(v / c.max);
    return [rgbv[0], rgbv[1], rgbv[2], 230];
}

/** 1 when the feature is drawn, 0 when it is not (and cannot be hovered). */
export function shown(p, def, z, env) {
    return baseShown(p, def, z, env) ? 1 : 0;
}

// The colour a colour map gives the feature, or null: a point by its gene, anything else by its category.
function _mapped(p, def, env) {
    if (!env.colors) return null;
    if (def.type === 'point' && p.gene_name) return env.colors.get(p.gene_name) || env.defaultRgb;
    const c = _category(p) || p.gene_name;
    return (c && env.colors.get(c)) || null;
}

// The colour map's colour as this layer is drawn: the section's layer takes it only under a category colouring.
function _drawnMap(p, def, env) {
    const c = _section(def, env);
    return (c && c.mode !== 'category') ? null : _mapped(p, def, env);
}

function _alpha(a, def, env) {
    const c = _section(def, env);
    return c ? Math.round(a * c.opacity) : a;
}

export function fillColor(p, def, z, env) {
    if (def.type === 'line') return NONE;
    const v = valueColor(p, def, env);
    if (v) return [v[0], v[1], v[2], _alpha(v[3], def, env)];
    const m = _drawnMap(p, def, env);
    const point = def.type === 'point';
    if (m) return [m[0], m[1], m[2], _alpha(point ? 179 : 115, def, env)];   // 0.7, 0.45
    const c = def.rgb;
    return [c[0], c[1], c[2], _alpha(point ? 179 : 0, def, env)];   // a polygon is an outline; it is still hovered inside
}

export function lineColor(p, def, z, env) {
    const section = _section(def, env);
    if (section && !section.outlines) return NONE;
    const m = _drawnMap(p, def, env);
    if (m) return [m[0], m[1], m[2], _alpha(255, def, env)];
    const c = def.rgb;
    if (def.type === 'line') return [c[0], c[1], c[2], _isHoverLine(p, def, env) ? 255 : 230];
    return [c[0], c[1], c[2], _alpha(def.type === 'polygon' ? 204 : 255, def, env)];
}

/** The outline width in screen pixels. */
export function lineWidth(p, def, env) {
    if (def.type === 'line' && _isHoverLine(p, def, env)) return 4;
    if (_drawnMap(p, def, env)) return 1;
    if (def.type === 'line') return 2;
    if (def.type === 'polygon') return 1;
    return env.pointRadius < 3 ? 1 : 2;   // under 3 px a point's outline is at most 1 px
}

function _isHoverLine(p, def, env) {
    const h = env.hoverLine;
    return !!h && h.layer === def.id && p.feature_id != null && String(p.feature_id) === String(h.featureId);
}
