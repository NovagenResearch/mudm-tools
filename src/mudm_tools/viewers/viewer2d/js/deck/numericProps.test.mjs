import { test } from 'node:test';
import assert from 'node:assert/strict';
import { KEPT, compactNumeric, numericOf, tileBytes } from './numericProps.mjs';

// Three features of 3, 1 and 2 vertices; global ids 10, 11 and 14 (other kinds of geometry took 12 and 13).
function group() {
    return {
        positions: { value: new Float32Array(12), size: 2 },
        featureIds: { value: new Uint32Array([0, 0, 0, 1, 2, 2]), size: 1 },
        globalFeatureIds: { value: new Uint32Array([10, 10, 10, 11, 14, 14]), size: 1 },
        numericProps: {
            cell_id: { value: new Float32Array([7, 7, 7, 8, 9, 9]), size: 1 },
            g_A: { value: new Float32Array([1.5, 1.5, 1.5, 0, 2.5, 2.5]), size: 1 },
            area: { value: new Float64Array([100, 100, 100, 200, 300, 300]), size: 1 },
        },
        properties: [{}, {}, {}],
    };
}

test('what drawing reads stays, the rest becomes one value per feature', () => {
    const g = group();
    const c = compactNumeric(g);
    assert.deepEqual(Object.keys(g.numericProps), ['cell_id']);
    assert.equal(g.numericProps.cell_id.value.length, 6);
    assert.deepEqual([...c.globalIds], [10, 11, 14]);
    assert.deepEqual([...c.values.g_A], [1.5, 0, 2.5]);
    assert.deepEqual([...c.values.area], [100, 200, 300]);
    assert.ok(c.values.area instanceof Float64Array && c.values.g_A instanceof Float32Array);
    assert.ok(c.globalIds instanceof Uint32Array);
});

test('a feature gets its values back by its global id', () => {
    const c = compactNumeric(group());
    assert.deepEqual(numericOf(c, 10), { g_A: 1.5, area: 100 });
    assert.deepEqual(numericOf(c, 11), { g_A: 0, area: 200 });
    assert.deepEqual(numericOf(c, 14), { g_A: 2.5, area: 300 });
    assert.equal(numericOf(c, 12), null);      // a feature of another kind of geometry
    assert.equal(numericOf(null, 10), null);
});

test('global ids out of order are still found', () => {
    const g = group();
    g.globalFeatureIds.value.set([30, 30, 30, 5, 20, 20]);
    const c = compactNumeric(g);
    assert.deepEqual(numericOf(c, 5), { g_A: 0, area: 200 });
    assert.deepEqual(numericOf(c, 30), { g_A: 1.5, area: 100 });
});

test('nothing to move: the group is left alone', () => {
    const g = group();
    delete g.numericProps.g_A; delete g.numericProps.area;
    assert.equal(compactNumeric(g), null);
    assert.equal(g.numericProps.cell_id.value.length, 6);
    assert.equal(compactNumeric({ numericProps: {}, featureIds: { value: new Uint32Array(0) }, globalFeatureIds: { value: new Uint32Array(0) } }), null);
    assert.equal(compactNumeric(undefined), null);
    assert.equal(compactNumeric({ numericProps: { g_A: { value: new Float32Array(2) } } }), null);   // no ids
});

test('an empty group with properties moves empty columns', () => {
    const g = { featureIds: { value: new Uint32Array(0) }, globalFeatureIds: { value: new Uint32Array(0) },
                numericProps: { g_A: { value: new Float32Array(0) } } };
    const c = compactNumeric(g);
    assert.equal(c.globalIds.length, 0);
    assert.equal(numericOf(c, 0), null);
});

test('a custom kept set', () => {
    const g = group();
    const c = compactNumeric(g, new Set(['g_A']));
    assert.deepEqual(Object.keys(g.numericProps), ['g_A']);
    assert.deepEqual(Object.keys(c.values).sort(), ['area', 'cell_id']);
    assert.ok(KEPT.has('cell_id') && KEPT.has('feature_id') && KEPT.has('total_counts'));
});

test('bytes: each buffer once, with what was moved', () => {
    const g = group();
    const before = tileBytes({ polygons: g });
    assert.equal(before, 48 + 24 + 24 + 24 + 24 + 48);
    const c = compactNumeric(g);
    const after = tileBytes({ polygons: g, points: undefined }, (x) => (x === g ? c : null));
    assert.equal(after, 48 + 24 + 24 + 24 + (12 + 12 + 24));
    const shared = new Float32Array(4);
    assert.equal(tileBytes({ points: { a: { value: shared }, b: { value: shared.subarray(1) } } }), 16);
    assert.equal(tileBytes(null), 0);
});
