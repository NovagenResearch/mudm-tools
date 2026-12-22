// Run: node --test src/mudm_tools/viewers/viewer2d/js/ValueRamp.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rampRgb, rampHex } from './ValueRamp.js';

test('the ramp runs from blue through green to red at one lightness', () => {
    assert.deepEqual(rampRgb(0), [41, 41, 224]);
    assert.deepEqual(rampRgb(0.25), [41, 224, 224]);
    assert.deepEqual(rampRgb(0.5), [41, 224, 41]);
    assert.deepEqual(rampRgb(0.75), [224, 224, 41]);
    assert.deepEqual(rampRgb(1), [224, 41, 41]);
});

test('a position outside 0..1, or not a number, is taken to the nearest end', () => {
    assert.deepEqual(rampRgb(-3), rampRgb(0));
    assert.deepEqual(rampRgb(7), rampRgb(1));
    assert.deepEqual(rampRgb(NaN), rampRgb(0));
    assert.deepEqual(rampRgb(undefined), rampRgb(0));
});

test('the same colour as text', () => {
    assert.equal(rampHex(0), '#2929e0');
    assert.equal(rampHex(1), '#e02929');
    assert.equal(rampHex(0.5), '#29e029');
});

test('neighbouring positions give neighbouring colours', () => {
    for (let i = 0; i < 100; i++) {
        const a = rampRgb(i / 100), b = rampRgb((i + 1) / 100);
        assert.ok(Math.max(...a.map((v, k) => Math.abs(v - b[k]))) <= 8, `step ${i}`);
    }
});
