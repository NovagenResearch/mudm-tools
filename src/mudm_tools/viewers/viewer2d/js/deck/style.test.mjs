// Run: node --test src/mudm_tools/viewers/viewer2d/js/deck/style.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rgb, exprRamp, geneCountInline, baseShown, exprColor, shown, fillColor, lineColor, lineWidth, DEFAULT_RGB } from './style.mjs';

const cells = { id: 'cells', type: 'polygon', min_zoom: 3, rgb: [10, 20, 30] };
const nuclei = { id: 'nuclei', type: 'polygon', min_zoom: 3, rgb: [40, 50, 60] };
const transcripts = { id: 'transcripts', type: 'point', min_zoom: 7, rgb: [200, 100, 0] };
const fibres = { id: 'fibres', type: 'line', min_zoom: 0, rgb: [1, 2, 3] };

function env(over = {}) {
    return Object.assign({
        hidden: new Set(), filterValue: '', colors: null, defaultRgb: [136, 136, 136], hiddenCats: null,
        catOf: null, pointRadius: 2, expr: null, hoverLine: null,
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

test('the expression ramp runs from dark blue to dark red', () => {
    assert.deepEqual(exprRamp(0), [0, 0, 143]);
    assert.deepEqual(exprRamp(1), [128, 0, 0]);
    assert.deepEqual(exprRamp(5), [128, 0, 0]);
    assert.deepEqual(exprRamp(-1), [0, 0, 143]);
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

test('the overlay colours cells of its layer from the selected values', () => {
    const expr = { on: true, layer: 'cells', floor: 3, gene: 'CD3E', store: true, values: new Map([['7', 8]]), max: 8 };
    const e = env({ expr });
    assert.deepEqual(exprColor({ cell_id: 7 }, cells, 5, e), [128, 0, 0, 230]);
    assert.deepEqual(exprColor({ cell_id: 8 }, cells, 5, e), [26, 26, 26, 31]);   // no count: dimmed
    assert.equal(exprColor({ cell_id: 7 }, nuclei, 5, e), null);                  // another layer
    assert.equal(exprColor({ cell_id: 7 }, cells, 2, e), null);                   // below the overlay floor
    assert.deepEqual(fillColor({ cell_id: 7 }, cells, 5, e), [128, 0, 0, 230]);
});

test('without a selection the overlay colours cells by their total count', () => {
    const e = env({ expr: { on: true, layer: 'cells', floor: 3, gene: '', store: true, values: null, max: 1 } });
    assert.deepEqual(exprColor({ total_counts: 300 }, cells, 5, e), [128, 0, 0, 217]);
    assert.equal(exprColor({ cell_id: 1 }, cells, 5, e), null);
});

test('the inline layout reads the count from the feature itself', () => {
    const e = env({ expr: { on: true, layer: 'cells', floor: 3, gene: 'CD3E', store: false, values: null, max: 4 } });
    assert.deepEqual(exprColor({ expression: '{"CD3E":4}' }, cells, 5, e), [128, 0, 0, 230]);
    assert.deepEqual(exprColor({ expression: '{"ACTB":4}' }, cells, 5, e), [26, 26, 26, 31]);
});

test('the overlay still draws a cell whose layer is unticked, as a fill without an outline', () => {
    const expr = { on: true, layer: 'cells', floor: 3, gene: 'CD3E', store: true, values: new Map([['7', 8]]), max: 8 };
    const e = env({ expr, hidden: new Set(['cells']) });
    assert.equal(shown({ cell_id: 7 }, cells, 5, e), 1);
    assert.deepEqual(lineColor({ cell_id: 7 }, cells, 5, e), [0, 0, 0, 0]);
    assert.equal(shown({ cell_id: 7 }, cells, 5, env({ hidden: new Set(['cells']) })), 0);
    assert.equal(shown({ cell_id: 7 }, cells, 5, env()), 1);
});
