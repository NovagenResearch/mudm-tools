// Run: node --test src/mudm_tools/viewers/viewer2d/js/deck/style.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rgb, valueRgb, geneCountInline, baseShown, valueColor, shown, fillColor, lineColor, lineWidth, DEFAULT_RGB } from './style.mjs';
import { rampRgb } from '../ValueRamp.js';

const cells = { id: 'cells', type: 'polygon', min_zoom: 3, rgb: [10, 20, 30] };
const nuclei = { id: 'nuclei', type: 'polygon', min_zoom: 3, rgb: [40, 50, 60] };
const transcripts = { id: 'transcripts', type: 'point', min_zoom: 7, rgb: [200, 100, 0] };
const fibres = { id: 'fibres', type: 'line', min_zoom: 0, rgb: [1, 2, 3] };

function env(over = {}) {
    return Object.assign({
        hidden: new Set(), filterValue: '', colors: null, defaultRgb: [136, 136, 136], hiddenCats: null,
        catOf: null, pointRadius: 2, cells: null, hoverLine: null,
    }, over);
}

test('colours are read from hex and rgb() text', () => {
    assert.deepEqual(rgb('#00ffff'), [0, 255, 255]);
    assert.deepEqual(rgb('00FFff'), [0, 255, 255]);
    assert.deepEqual(rgb('#0f8'), [0, 255, 136]);
    assert.deepEqual(rgb('rgb(1, 2, 3)'), [1, 2, 3]);
    assert.equal(rgb('tomato'), null);
    assert.equal(rgb(null), null);
    assert.deepEqual(DEFAULT_RGB, [51, 136, 255]);
});

test('a number is coloured on the common ramp, at the cube root of its share of the top', () => {
    assert.deepEqual(valueRgb(0), rampRgb(0));
    assert.deepEqual(valueRgb(1), rampRgb(1));
    assert.deepEqual(valueRgb(1 / 8), rampRgb(0.5));   // low counts keep apart
    assert.deepEqual(valueRgb(5), rampRgb(1));
    assert.deepEqual(valueRgb(-1), rampRgb(0));
});

test('one gene is read from an inline expression tag', () => {
    assert.equal(geneCountInline('{"ACTB":12,"CD3E":4}', 'CD3E'), 4);
    assert.equal(geneCountInline('{"ACTB":12}', 'CD3E'), 0);
    assert.equal(geneCountInline(null, 'CD3E'), 0);
});

test('a feature below its layer floor is not drawn', () => {
    assert.equal(baseShown({}, cells, 2, env()), false);
    assert.equal(baseShown({}, cells, 3, env()), true);
});

test('an unticked layer is not drawn', () => {
    assert.equal(baseShown({}, cells, 5, env({ hidden: new Set(['cells']) })), false);
    assert.equal(baseShown({}, nuclei, 5, env({ hidden: new Set(['cells']) })), true);
});

test('the filter hides cells of another category, and leaves cells without a category', () => {
    const e = env({ filterValue: 'B cell' });
    assert.equal(baseShown({ cell_type: 'T cell' }, cells, 5, e), false);
    assert.equal(baseShown({ cell_type: 'B cell' }, cells, 5, e), true);
    assert.equal(baseShown({ cell_id: 7 }, cells, 5, e), true);
});

test('the filter hides transcripts of another gene', () => {
    const e = env({ filterValue: 'CD3E' });
    assert.equal(baseShown({ gene_name: 'ACTB' }, transcripts, 8, e), false);
    assert.equal(baseShown({ gene_name: 'CD3E' }, transcripts, 8, e), true);
});

test('the filter leaves lines alone', () => {
    assert.equal(baseShown({ feature_id: 1 }, fibres, 1, env({ filterValue: 'x' })), true);
});

test('an unticked legend category hides its transcripts and its cells', () => {
    const colors = new Map([['CD3E', [255, 0, 0]], ['T cell', [0, 255, 0]]]);
    const e = env({ colors, hiddenCats: new Set(['Immune', 'T cell']), catOf: { CD3E: 'Immune' } });
    assert.equal(baseShown({ gene_name: 'CD3E' }, transcripts, 8, e), false);
    assert.equal(baseShown({ gene_name: 'ACTB' }, transcripts, 8, e), true);   // 'Other' is ticked
    assert.equal(baseShown({ cell_type: 'T cell' }, cells, 5, e), false);
    assert.equal(baseShown({ cell_type: 'B cell' }, cells, 5, e), true);
    const other = env({ colors, hiddenCats: new Set(['Other']), catOf: { CD3E: 'Immune' } });
    assert.equal(baseShown({ gene_name: 'ACTB' }, transcripts, 8, other), false);
});

test('a polygon is an outline in its layer colour, with a fill nobody sees', () => {
    assert.deepEqual(fillColor({}, cells, 5, env()), [10, 20, 30, 0]);
    assert.deepEqual(lineColor({}, cells, 5, env()), [10, 20, 30, 204]);
    assert.equal(lineWidth({}, cells, env()), 1);
});

test('a point is filled at 0.7 with a full outline, 1 px under a 3 px radius', () => {
    assert.deepEqual(fillColor({}, transcripts, 8, env()), [200, 100, 0, 179]);
    assert.deepEqual(lineColor({}, transcripts, 8, env()), [200, 100, 0, 255]);
    assert.equal(lineWidth({}, transcripts, env({ pointRadius: 2 })), 1);
    assert.equal(lineWidth({}, transcripts, env({ pointRadius: 3 })), 2);
});

test('a line is 2 px wide and has no fill', () => {
    assert.deepEqual(fillColor({}, fibres, 1, env()), [0, 0, 0, 0]);
    assert.deepEqual(lineColor({}, fibres, 1, env()), [1, 2, 3, 230]);
    assert.equal(lineWidth({}, fibres, env()), 2);
});

test('every part of the hovered line feature is 4 px wide', () => {
    const e = env({ hoverLine: { layer: 'fibres', featureId: 9 } });
    assert.equal(lineWidth({ feature_id: 9 }, fibres, e), 4);
    assert.equal(lineWidth({ feature_id: '9' }, fibres, e), 4);
    assert.equal(lineWidth({ feature_id: 8 }, fibres, e), 2);
    assert.deepEqual(lineColor({ feature_id: 9 }, fibres, 1, e), [1, 2, 3, 255]);
});

test('a colour map colours transcripts by gene and cells by category', () => {
    const colors = new Map([['CD3E', [255, 0, 0]], ['T cell', [0, 255, 0]]]);
    const e = env({ colors });
    assert.deepEqual(fillColor({ gene_name: 'CD3E' }, transcripts, 8, e), [255, 0, 0, 179]);
    assert.deepEqual(fillColor({ gene_name: 'ACTB' }, transcripts, 8, e), [136, 136, 136, 179]);
    assert.deepEqual(fillColor({ cell_type: 'T cell' }, cells, 5, e), [0, 255, 0, 115]);
    assert.deepEqual(lineColor({ cell_type: 'T cell' }, cells, 5, e), [0, 255, 0, 255]);
    assert.deepEqual(fillColor({ cell_type: 'B cell' }, cells, 5, e), [10, 20, 30, 0]);   // not in the map
    assert.equal(lineWidth({ gene_name: 'CD3E' }, transcripts, env({ colors, pointRadius: 5 })), 1);
});

// The Cells section: how the features of one layer are drawn (style.mjs, `env.cells`).
function section(over = {}) {
    return Object.assign({ layer: 'cells', outlines: true, opacity: 1, mode: 'original', gene: '', store: true,
                           total: false, values: null, max: 1, lo: null, hi: null }, over);
}
const typeColors = new Map([['T cell', [0, 255, 0]]]);
const TOP = [...rampRgb(1), 230], DIM = [26, 26, 26, 31];

test('Original draws the layer colour as an outline, also for a cell the colour map knows', () => {
    const e = env({ colors: typeColors, cells: section() });
    assert.deepEqual(fillColor({ cell_type: 'T cell' }, cells, 5, e), [10, 20, 30, 0]);
    assert.deepEqual(lineColor({ cell_type: 'T cell' }, cells, 5, e), [10, 20, 30, 204]);
});

test('a category colouring fills and outlines a cell in its category colour', () => {
    const e = env({ colors: typeColors, cells: section({ mode: 'category' }) });
    assert.deepEqual(fillColor({ cell_type: 'T cell' }, cells, 5, e), [0, 255, 0, 115]);
    assert.deepEqual(lineColor({ cell_type: 'T cell' }, cells, 5, e), [0, 255, 0, 255]);
    assert.deepEqual(fillColor({ cell_type: 'B cell' }, cells, 5, e), [10, 20, 30, 0]);   // not in the map
    assert.deepEqual(lineColor({ cell_type: 'B cell' }, cells, 5, e), [10, 20, 30, 204]);
});

test('a store colouring fills the cells of its layer from the chosen name, with the layer colour as outline', () => {
    const e = env({ colors: typeColors, cells: section({ mode: 'value', gene: 'CD3E', values: new Map([['7', 8]]), max: 8 }) });
    assert.deepEqual(valueColor({ cell_id: 7 }, cells, e), TOP);
    assert.deepEqual(valueColor({ cell_id: 8 }, cells, e), DIM);                  // no value: dim
    assert.equal(valueColor({ cell_id: 7 }, nuclei, e), null);                    // another layer
    assert.deepEqual(fillColor({ cell_id: 7, cell_type: 'T cell' }, cells, 5, e), TOP);
    assert.deepEqual(lineColor({ cell_id: 7, cell_type: 'T cell' }, cells, 5, e), [10, 20, 30, 204]);
    assert.deepEqual(fillColor({ cell_id: 7, cell_type: 'T cell' }, nuclei, 5, e), [0, 255, 0, 115]);   // as before
});

test('a store colouring without a chosen name draws the cells as Original', () => {
    const e = env({ colors: typeColors, cells: section({ mode: 'value' }) });
    assert.equal(valueColor({ cell_id: 7, total_counts: 300 }, cells, e), null);
    assert.deepEqual(fillColor({ cell_id: 7, cell_type: 'T cell' }, cells, 5, e), [10, 20, 30, 0]);
    assert.deepEqual(lineColor({ cell_id: 7, cell_type: 'T cell' }, cells, 5, e), [10, 20, 30, 204]);
});

test('the inline layout reads the count from the feature itself, and its total for Total counts', () => {
    const gene = env({ cells: section({ mode: 'value', gene: 'CD3E', store: false, max: 4 }) });
    assert.deepEqual(valueColor({ expression: '{"CD3E":4}' }, cells, gene), TOP);
    assert.deepEqual(valueColor({ expression: '{"ACTB":4}' }, cells, gene), DIM);
    const total = env({ cells: section({ mode: 'value', store: false, total: true, max: 300 }) });
    assert.deepEqual(valueColor({ total_counts: 300 }, cells, total), TOP);
    assert.deepEqual(valueColor({ total_counts: 0 }, cells, total), DIM);
    assert.equal(valueColor({ cell_id: 1 }, cells, total), null);                 // a tile without the total
});

test('a value outside the range inputs is dim', () => {
    const values = new Map([['1', 2], ['2', 5], ['3', 9]]);
    const e = env({ cells: section({ mode: 'value', gene: 'CD3E', values, max: 10, lo: 3, hi: 8 }) });
    assert.deepEqual(valueColor({ cell_id: 1 }, cells, e), DIM);
    assert.deepEqual(valueColor({ cell_id: 2 }, cells, e), [...valueRgb(0.5), 230]);
    assert.deepEqual(valueColor({ cell_id: 3 }, cells, e), DIM);
    const low = env({ cells: section({ mode: 'value', gene: 'CD3E', values, max: 10, lo: 3 }) });
    assert.deepEqual(valueColor({ cell_id: 3 }, cells, low), [...valueRgb(0.9), 230]);
});

test('the row hides the whole layer under every colouring', () => {
    const value = section({ mode: 'value', gene: 'CD3E', values: new Map([['7', 8]]), max: 8 });
    for (const c of [section(), section({ mode: 'category' }), value]) {
        assert.equal(shown({ cell_id: 7 }, cells, 5, env({ cells: c, hidden: new Set(['cells']) })), 0);
        assert.equal(shown({ cell_id: 7 }, cells, 5, env({ cells: c })), 1);
        assert.equal(shown({ cell_id: 7 }, cells, 2, env({ cells: c })), 0);   // below the layer's floor
    }
});

test('a category that Filter by hides is hidden under every colouring', () => {
    const value = section({ mode: 'value', gene: 'CD3E', values: new Map([['7', 8]]), max: 8 });
    for (const c of [section(), section({ mode: 'category' }), value]) {
        const e = env({ colors: typeColors, hiddenCats: new Set(['T cell']), cells: c });
        assert.equal(shown({ cell_id: 7, cell_type: 'T cell' }, cells, 5, e), 0);
        assert.equal(shown({ cell_id: 7, cell_type: 'B cell' }, cells, 5, e), 1);
    }
});

test('Outlines off draws no outline of the section layer, under every colouring', () => {
    const value = section({ mode: 'value', gene: 'CD3E', values: new Map([['7', 8]]), max: 8, outlines: false });
    for (const c of [section({ outlines: false }), section({ mode: 'category', outlines: false }), value]) {
        const e = env({ colors: typeColors, cells: c });
        assert.deepEqual(lineColor({ cell_id: 7, cell_type: 'T cell' }, cells, 5, e), [0, 0, 0, 0]);
        assert.deepEqual(lineColor({ cell_type: 'T cell' }, nuclei, 5, e), [0, 255, 0, 255]);   // another layer keeps its own
    }
    assert.deepEqual(fillColor({ cell_id: 7 }, cells, 5, env({ cells: value })), TOP);
});

test('Opacity scales the fill and the outline of the section layer only', () => {
    const e = env({ colors: typeColors, cells: section({ mode: 'category', opacity: 0.5 }) });
    assert.deepEqual(fillColor({ cell_type: 'T cell' }, cells, 5, e), [0, 255, 0, 58]);
    assert.deepEqual(lineColor({ cell_type: 'T cell' }, cells, 5, e), [0, 255, 0, 128]);
    assert.deepEqual(fillColor({ cell_type: 'T cell' }, nuclei, 5, e), [0, 255, 0, 115]);
    const value = env({ cells: section({ mode: 'value', gene: 'CD3E', values: new Map([['7', 8]]), max: 8, opacity: 0.5 }) });
    assert.deepEqual(fillColor({ cell_id: 7 }, cells, 5, value), [...rampRgb(1), 115]);
    assert.deepEqual(lineColor({ cell_id: 7 }, cells, 5, value), [10, 20, 30, 102]);
});

test('a point layer as the section layer keeps its filled points', () => {
    const spots = { id: 'cells', type: 'point', min_zoom: 0, rgb: [9, 9, 9] };
    assert.deepEqual(fillColor({ cell_id: 7 }, spots, 5, env({ cells: section() })), [9, 9, 9, 179]);
    const value = env({ cells: section({ mode: 'value', gene: 'CD3E', values: new Map([['7', 8]]), max: 8 }) });
    assert.deepEqual(fillColor({ cell_id: 7 }, spots, 5, value), TOP);
});
