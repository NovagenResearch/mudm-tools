import { test } from 'node:test';
import assert from 'node:assert/strict';
import { layerKeys, ownProperties } from './mvtKeys.mjs';

// A minimal protobuf writer, enough for a tile's layers.
function varint(n) {
    const out = [];
    while (n >= 0x80) { out.push((n % 128) | 0x80); n = Math.floor(n / 128); }
    out.push(n);
    return out;
}
function delimited(field, bytes) { return [...varint(field * 8 + 2), ...varint(bytes.length), ...bytes]; }
function text(s) { return [...new TextEncoder().encode(s)]; }
function layer(name, keys, featureBytes = 3) {
    return delimited(3, [
        ...varint(15 * 8), ...varint(2),                         // version = 2 (varint)
        ...delimited(1, text(name)),
        ...delimited(2, new Array(featureBytes).fill(0x08)),     // a feature, skipped whole
        ...keys.flatMap((k) => delimited(3, text(k))),
        ...delimited(4, delimited(1, text('a value'))),          // a value, skipped whole
        ...varint(5 * 8), ...varint(4096),                       // extent
    ]);
}

test('each layer keeps its own keys', () => {
    const tile = new Uint8Array([...layer('cells', ['cell_id', 'cell_type']), ...layer('transcripts', ['gene_name'])]);
    const keys = layerKeys(tile);
    assert.deepEqual([...keys.keys()], ['cells', 'transcripts']);
    assert.deepEqual([...keys.get('cells')], ['cell_id', 'cell_type']);
    assert.deepEqual([...keys.get('transcripts')], ['gene_name']);
});

test('an ArrayBuffer is read as well, and a long feature is skipped by its length', () => {
    const tile = new Uint8Array(layer('regions', ['région', 'n'], 70000));
    const keys = layerKeys(tile.buffer);
    assert.deepEqual([...keys.get('regions')], ['région', 'n']);
});

test('a layer listed twice has the union of its keys', () => {
    const tile = new Uint8Array([...layer('a', ['x']), ...layer('a', ['y'])]);
    assert.deepEqual([...layerKeys(tile).get('a')], ['x', 'y']);
});

test('bytes that are not a tile give no layers', () => {
    assert.equal(layerKeys(new Uint8Array([0x1a, 0x7f, 0x01])).size, 0);   // a length past the end
    assert.equal(layerKeys(new Uint8Array([0x1b])).size, 0);              // a wire type tiles do not use
    assert.equal(layerKeys(new Uint8Array(0)).size, 0);
});

test('numeric properties of other layers are dropped, real zeros and text are kept', () => {
    const keys = new Set(['feature_id', 'count', 'name']);
    const got = ownProperties({ feature_id: 9, count: 0, cell_id: 0, area: 12.5, name: 'tract', layerName: 'tracts' }, keys);
    assert.deepEqual(got, { feature_id: 9, count: 0, name: 'tract', layerName: 'tracts' });
});

test('without a key set the properties are untouched, and kept names survive', () => {
    const p = { cell_id: 0 };
    assert.equal(ownProperties(p, undefined), p);
    assert.deepEqual(ownProperties({ cell_id: 0, other: 0 }, new Set(), ['cell_id']), { cell_id: 0 });
});
