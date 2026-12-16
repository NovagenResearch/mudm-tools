// Run: node --test src/mudm_tools/viewers/viewer2d/js/deck/planes.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
    cardGoes, decimalsOf, fromOtherSource, planeLayers, planePath, planeTilesWanted, readPlanes, scaledProps, scaledText,
    zoomRange,
} from './planes.mjs';

const cells = { id: 'cells', name: 'cells', type: 'polygon', color: '#44aaff', min_zoom: 0, max_zoom: 3, feature_count: 40 };
const points = { id: 'points', name: 'points', type: 'point', color: '#ff4444', min_zoom: 3, max_zoom: 3, feature_count: 1200 };
const perPlane = {
    id: 'points', name: 'points', type: 'point', color: '#ff4444', min_zoom: 2, max_zoom: 4, feature_count: 1200,
    tag_scales: { z: 0.1, qv: 0.1 },
};

// A z-stack with a plain source and a per-plane source, in the metadata.json shape.
function stack(planes = {}, extra = {}) {
    return Object.assign({
        name: 'demo', um_per_px: 0.5,
        depth: { slice_count: 3, z_index_format: 'z{:03d}', z_spacing_um: 1.5, z_origin_um: 10 },
        vectors: { path: 'vectors/{z}/{x}/{y}.pbf', layers: [cells, points] },
        vectors_planes: Object.assign({
            path: 'vectors_planes/{d}/{z}/{x}/{y}.pbf', per_plane_of: 'vectors', layers: [perPlane],
        }, planes),
    }, extra);
}

function read(meta) {
    const warned = [];
    const out = readPlanes(meta, (text) => { warned.push(text); });
    return Object.assign(out, { warned });
}

// --- reading vectors_planes --------------------------------------------------------------------------------

test('a per-plane source is read with its path and its layers, and says nothing', () => {
    const { planes, tagScales, warned } = read(stack());
    assert.deepEqual(warned, []);
    assert.deepEqual(planes, { path: 'vectors_planes/{d}/{z}/{x}/{y}.pbf', layers: [perPlane] });
    assert.deepEqual(tagScales, { points: { z: 0.1, qv: 0.1 } });
});

test('a dataset without vectors_planes has no per-plane source and says nothing', () => {
    const meta = stack();
    delete meta.vectors_planes;
    const { planes, tagScales, warned } = read(meta);
    assert.equal(planes, null);
    assert.deepEqual(tagScales, {});
    assert.deepEqual(warned, []);
});

test('the descriptor read is not changed', () => {
    const meta = stack({ layers: [perPlane, { id: 'nuclei' }] });
    const before = structuredClone(meta);
    read(meta);
    assert.deepEqual(meta, before);
});

test('a vectors_planes whose path has no {d} is ignored, with one line that says why', () => {
    const { planes, tagScales, warned } = read(stack({ path: 'vectors_planes/{z}/{x}/{y}.pbf' }));
    assert.equal(planes, null);
    assert.deepEqual(tagScales, {});   // its layers' scales go with it
    assert.deepEqual(warned, ['vectors_planes is ignored: its path has no {d}']);
});

test('a vectors_planes on a dataset without depth is ignored, with one line that says why', () => {
    const meta = stack();
    delete meta.depth;
    const { planes, tagScales, warned } = read(meta);
    assert.equal(planes, null);
    assert.deepEqual(tagScales, {});
    assert.deepEqual(warned, ['vectors_planes is ignored: the dataset has no depth']);
});

test('a vectors_planes that is not an object, or lists no layers, is ignored, with one line that says why', () => {
    assert.deepEqual(read(stack(undefined, { vectors_planes: 'vectors_planes/{d}/{z}/{x}/{y}.pbf' })).warned,
        ['vectors_planes is ignored: it is not an object']);
    for (const layers of [[], undefined, 'points']) {
        const { planes, warned } = read(stack({ layers }));
        assert.equal(planes, null);
        assert.deepEqual(warned, ['vectors_planes is ignored: it lists no layers']);
    }
});

test('a layer of vectors_planes that is not a layer of vectors is ignored; the others stay', () => {
    const nuclei = { id: 'nuclei', type: 'polygon', min_zoom: 2, max_zoom: 4 };
    const { planes, warned } = read(stack({ layers: [nuclei, perPlane, 'spots', { id: 'points' }] }));
    assert.deepEqual(planes.layers, [perPlane]);
    assert.deepEqual(warned, [
        'vectors_planes layer "nuclei" is ignored: vectors has no layer "nuclei"',
        'vectors_planes layer "spots" is ignored: it is not an object',
        'vectors_planes layer "points" is ignored: it is listed twice',
    ]);
});

test('when no layer of vectors_planes is left, there is no per-plane source', () => {
    const { planes, warned } = read(stack({ layers: [{ id: 'nuclei' }] }));
    assert.equal(planes, null);
    assert.deepEqual(warned, ['vectors_planes layer "nuclei" is ignored: vectors has no layer "nuclei"']);
});

test('a tag_scales value that is not a finite number above 0 is ignored, that tag only', () => {
    const scales = { z: 0.1, a: 0, b: -1, c: Infinity, d: NaN, e: '0.1', f: null, qv: 0.25 };
    const { planes, tagScales, warned } = read(stack({ layers: [Object.assign({}, perPlane, { tag_scales: scales })] }));
    assert.deepEqual(tagScales, { points: { z: 0.1, qv: 0.25 } });
    assert.deepEqual(planes.layers[0].tag_scales, { z: 0.1, qv: 0.25 });
    assert.deepEqual(warned, [
        'tag_scales "a" of layer "points" is ignored: 0 is not a finite number above 0',
        'tag_scales "b" of layer "points" is ignored: -1 is not a finite number above 0',
        'tag_scales "c" of layer "points" is ignored: Infinity is not a finite number above 0',
        'tag_scales "d" of layer "points" is ignored: NaN is not a finite number above 0',
        'tag_scales "e" of layer "points" is ignored: "0.1" is not a finite number above 0',
        'tag_scales "f" of layer "points" is ignored: null is not a finite number above 0',
    ]);
});

test('the same bad scale on a layer and on its per-plane form is said once', () => {
    const meta = stack({ layers: [Object.assign({}, perPlane, { tag_scales: { z: 0.1, qv: 0 } })] });
    meta.vectors = Object.assign({}, meta.vectors, { layers: [cells, Object.assign({}, points, { tag_scales: { qv: 0 } })] });
    const { tagScales, warned } = read(meta);
    assert.deepEqual(tagScales, { points: { z: 0.1 } });
    assert.deepEqual(warned, ['tag_scales "qv" of layer "points" is ignored: 0 is not a finite number above 0']);
});

test('a tag_scales that is not an object is ignored', () => {
    const { planes, tagScales, warned } = read(stack({ layers: [Object.assign({}, perPlane, { tag_scales: [0.1] })] }));
    assert.deepEqual(tagScales, {});
    assert.equal('tag_scales' in planes.layers[0], false);
    assert.deepEqual(warned, ['tag_scales of layer "points" is ignored: it is not an object']);
});

test('one set of scales per layer id: the plain layer\'s and its per-plane form\'s together', () => {
    const plain = Object.assign({}, points, { tag_scales: { z: 0.5, area: 1 } });
    const meta = stack();
    meta.vectors = Object.assign({}, meta.vectors, { layers: [cells, plain] });
    const { planes, tagScales, warned } = read(meta);
    assert.deepEqual(warned, []);
    // where both give one, the plain layer's counts
    assert.deepEqual(tagScales, { points: { z: 0.5, qv: 0.1, area: 1 } });
    assert.deepEqual(planes.layers[0].tag_scales, { z: 0.5, qv: 0.1, area: 1 });
});

test('the plain layers\' scales count without a per-plane source, and are checked too', () => {
    const meta = stack();
    delete meta.vectors_planes;
    meta.vectors = Object.assign({}, meta.vectors, {
        layers: [Object.assign({}, cells, { tag_scales: { area: 0.01, bad: -2 } }), points],
    });
    const { planes, tagScales, warned } = read(meta);
    assert.equal(planes, null);
    assert.deepEqual(tagScales, { cells: { area: 0.01 } });
    assert.deepEqual(warned, ['tag_scales "bad" of layer "cells" is ignored: -2 is not a finite number above 0']);
});

test('a dataset without vectors, or without anything, reads as nothing', () => {
    assert.deepEqual(read({}).planes, null);
    assert.deepEqual(read(null).planes, null);
    assert.deepEqual(read(null).tagScales, {});
    assert.deepEqual(read(null).warned, []);
});

// --- which layers have a per-plane form, and the per-plane source's zoom range ----------------------------

test('a layer has a per-plane form when its per-plane layer and its plain layer can both show', () => {
    const { planes } = read(stack({ layers: [perPlane, Object.assign({}, cells, { min_zoom: 2, max_zoom: 4 })] }));
    assert.deepEqual(planeLayers(planes, [cells, points]).map((l) => l.id), ['points', 'cells']);
    // a placeholder (min_zoom above max_zoom) on either side has no form to switch to
    assert.deepEqual(planeLayers(planes, [cells, Object.assign({}, points, { min_zoom: 5 })]).map((l) => l.id), ['cells']);
    const placeholder = read(stack({ layers: [Object.assign({}, perPlane, { min_zoom: 6 })] })).planes;
    assert.deepEqual(planeLayers(placeholder, [cells, points]), []);
    assert.deepEqual(planeLayers(null, [cells, points]), []);
});

test('a source\'s zoom range is its layers\' together', () => {
    assert.deepEqual(zoomRange([perPlane]), { minZoom: 2, maxZoom: 4 });
    assert.deepEqual(zoomRange([cells, points]), { minZoom: 0, maxZoom: 3 });
    assert.deepEqual(zoomRange([{ id: 'x' }]), { minZoom: 0, maxZoom: 0 });
    assert.equal(zoomRange([]), null);
});

test('a plane\'s address is the path with {d} as the plane\'s token', () => {
    assert.equal(planePath('vectors_planes/{d}/{z}/{x}/{y}.pbf', 'z002'), 'vectors_planes/z002/{z}/{x}/{y}.pbf');
    assert.equal(planePath('vectors_planes/{d}.pmtiles', 'z010'), 'vectors_planes/z010.pmtiles');
});

// --- which source draws a layer --------------------------------------------------------------------------

test('a layer on This plane is drawn from the per-plane source only; every other layer from the plain one', () => {
    const thisPlane = new Set(['points']);
    assert.equal(fromOtherSource('points', 'plain', thisPlane), true);
    assert.equal(fromOtherSource('points', 'plane', thisPlane), false);
    assert.equal(fromOtherSource('cells', 'plain', thisPlane), false);
    assert.equal(fromOtherSource('cells', 'plane', thisPlane), true);
    assert.equal(fromOtherSource('', 'plane', thisPlane), true);      // a layer the descriptor does not name
    for (const none of [new Set(), null, undefined]) {
        assert.equal(fromOtherSource('points', 'plain', none), false);
        assert.equal(fromOtherSource('points', 'plane', none), true);
    }
});

// --- the scaled value's text -------------------------------------------------------------------------------

test('a scale implies its number of decimals', () => {
    assert.equal(decimalsOf(0.1), 1);
    assert.equal(decimalsOf(1), 0);
    assert.equal(decimalsOf(0.25), 2);
    assert.equal(decimalsOf(0.05), 2);
    assert.equal(decimalsOf(0.3), 1);
    assert.equal(decimalsOf(2), 0);
    assert.equal(decimalsOf(1000), 0);
    assert.equal(decimalsOf(1e-7), 7);
    assert.equal(decimalsOf(2.5e-7), 8);
});

test('a tag is shown as value x scale, with the decimals the scale implies', () => {
    assert.equal(scaledText(123, 0.1), '12.3');
    assert.equal(scaledText(-4, 0.1), '-0.4');
    assert.equal(scaledText(0, 0.1), '0.0');
    assert.equal(scaledText(3, 0.1), '0.3');
    assert.equal(scaledText(7, 1), '7');
    assert.equal(scaledText(3, 0.25), '0.75');
    assert.equal(scaledText(2, 0.25), '0.50');
    assert.equal(scaledText(1005, 0.001), '1.005');
    assert.equal(scaledText(-12345678901, 0.1), '-1234567890.1');
    assert.equal(scaledText(4, 2), '8');
});

test('a value that is not a finite number has no scaled text', () => {
    for (const v of ['123', null, undefined, NaN, Infinity, true]) assert.equal(scaledText(v, 0.1), null);
});

test('the card\'s properties: the scaled tags under their own names, the others as they are', () => {
    const props = { layer_type: 'points', gene_name: 'GENE_A', z: 123, qv: -4, n: 7, note: 'x' };
    assert.deepEqual(scaledProps(props, { z: 0.1, qv: 0.1, absent: 0.5 }),
        { layer_type: 'points', gene_name: 'GENE_A', z: '12.3', qv: '-0.4', n: 7, note: 'x' });
    assert.deepEqual(Object.keys(scaledProps(props, { z: 0.1 })), Object.keys(props));   // the order stays
    assert.deepEqual(props.z, 123);                                                        // not changed in place
    assert.deepEqual(scaledProps({ z: 'n/a' }, { z: 0.1 }), { z: 'n/a' });
    assert.equal(scaledProps(props, null), props);
    assert.equal(scaledProps(props, {}), props);
    assert.equal(scaledProps(null, { z: 0.1 }), null);
});

test('the per-plane tiles are wanted while a layer on This plane is on show', () => {
    assert.equal(planeTilesWanted(new Set(), new Set()), false);
    assert.equal(planeTilesWanted(null, new Set()), false);
    assert.equal(planeTilesWanted(new Set(['points']), new Set()), true);
    assert.equal(planeTilesWanted(new Set(['points']), new Set(['points'])), false);   // unticked or hidden
    assert.equal(planeTilesWanted(new Set(['points']), new Set(['cells'])), true);     // another layer hidden
    assert.equal(planeTilesWanted(new Set(['points', 'spots']), new Set(['points'])), true);   // one still shows
    assert.equal(planeTilesWanted(new Set(['points', 'spots']), new Set(['points', 'spots'])), false);
    assert.equal(planeTilesWanted(new Set(['points']), null), true);
});

test('a card goes when its feature belongs to a layer that is on This plane, before or after the change', () => {
    const none = new Set(), points = new Set(['points']);
    assert.equal(cardGoes('points', none, points), true);      // switched to This plane: the plain feature is hidden
    assert.equal(cardGoes('points', points, none), true);      // switched back: the per-plane feature is hidden
    assert.equal(cardGoes('points', points, points), true);    // the plane moved
    assert.equal(cardGoes('points', none, none), false);       // a layer on All planes keeps its card
    assert.equal(cardGoes('cells', points, points), false);    // a cell card stays
    assert.equal(cardGoes('cells', none, points), false);
    assert.equal(cardGoes(null, points, points), false);       // no card
    assert.equal(cardGoes('', points, points), false);
    assert.equal(cardGoes('points', null, undefined), false);
});
