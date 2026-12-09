import { test } from 'node:test';
import assert from 'node:assert/strict';
import { edgeIndices } from './edges.mjs';

test('a closed ring is walked once round', () => {
    // a square whose fifth vertex repeats the first
    const positions = [0, 0, 1, 0, 1, 1, 0, 1, 0, 0];
    assert.deepEqual([...edgeIndices([0, 5], positions, 2)], [0, 1, 1, 2, 2, 3, 3, 4]);
});

test('an open ring gets its closing segment', () => {
    const positions = [0, 0, 1, 0, 1, 1];
    assert.deepEqual([...edgeIndices([0, 3], positions, 2)], [0, 1, 1, 2, 2, 0]);
});

test('rings do not join each other', () => {
    // two closed triangles: an outer ring and a hole, or two polygons; the layout is the same
    const positions = [0, 0, 4, 0, 0, 4, 0, 0, 1, 1, 2, 1, 1, 2, 1, 1];
    const got = [...edgeIndices([0, 4, 8], positions, 2)];
    assert.deepEqual(got, [0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7]);
    assert.ok(!got.some((v, i) => i % 2 === 0 && v === 3));   // nothing starts at the first ring's last vertex
});

test('three coordinates per vertex', () => {
    const positions = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0];
    assert.deepEqual([...edgeIndices([0, 4], positions, 3)], [0, 1, 1, 2, 2, 3]);
    const lifted = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 5];     // same x and y, another z: not closed
    assert.deepEqual([...edgeIndices([0, 4], lifted, 3)], [0, 1, 1, 2, 2, 3, 3, 0]);
});

test('degenerate rings', () => {
    assert.equal(edgeIndices([0], [], 2).length, 0);
    assert.equal(edgeIndices([], [], 2).length, 0);
    assert.equal(edgeIndices([0, 1], [5, 5], 2).length, 0);                       // a single vertex
    assert.deepEqual([...edgeIndices([0, 2], [0, 0, 1, 1], 2)], [0, 1]);            // two vertices: one segment
    assert.deepEqual([...edgeIndices([0, 0, 3], [0, 0, 1, 0, 1, 1], 2)], [0, 1, 1, 2, 2, 0]);   // an empty ring first
});

test('typed arrays in, a Uint32Array out', () => {
    const out = edgeIndices(new Uint32Array([0, 5]), new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 0, 0]), 2);
    assert.ok(out instanceof Uint32Array);
    assert.equal(out.length, 8);
});
