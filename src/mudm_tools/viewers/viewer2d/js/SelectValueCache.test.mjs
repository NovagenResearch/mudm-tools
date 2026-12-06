import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SelectValueCache } from './SelectValueCache.mjs';

// A stand-in for a <select>: counts how often its value is asked for.
function fakeSelect(value) {
  return { reads: 0, current: value, get value() { this.reads++; return this.current; } };
}

test('many reads in one turn ask the element once', () => {
  const select = fakeSelect('GENE_Z');
  const cache = new SelectValueCache(select);
  for (let i = 0; i < 100000; i++) assert.equal(cache.value, 'GENE_Z');
  assert.equal(select.reads, 1);
});

test('the next turn sees a value that was set without an event', async () => {
  const select = fakeSelect('GENE_Z');
  const cache = new SelectValueCache(select);
  assert.equal(cache.value, 'GENE_Z');
  select.current = '';  // e.g. the options were rebuilt for another dataset
  await Promise.resolve();
  assert.equal(cache.value, '');
  assert.equal(select.reads, 2);
});

test('invalidate makes the same turn read again', () => {
  const select = fakeSelect('');
  const cache = new SelectValueCache(select);
  assert.equal(cache.value, '');
  select.current = 'GENE_A';
  cache.invalidate();  // what the change listener does
  assert.equal(cache.value, 'GENE_A');
  assert.equal(cache.value, 'GENE_A');
  assert.equal(select.reads, 2);
});

test('a change event on the element invalidates before other listeners run', () => {
  // The cache listens on the element's document in the capture phase, which precedes every
  // listener on the element itself, whatever the order they were added in.
  const listeners = [];
  const doc = { addEventListener: (type, fn, capture) => listeners.push({ type, fn, capture }) };
  const select = fakeSelect('');
  select.ownerDocument = doc;
  const cache = new SelectValueCache(select);
  assert.equal(cache.value, '');
  assert.deepEqual(listeners.map((l) => [l.type, l.capture]), [['change', true]]);
  select.current = 'GENE_B';
  listeners[0].fn({ target: {} });      // a change on some other element: not ours
  assert.equal(cache.value, '');
  listeners[0].fn({ target: select });
  assert.equal(cache.value, 'GENE_B');
});

test('no element reads as an empty value', () => {
  assert.equal(new SelectValueCache(null).value, '');
});
