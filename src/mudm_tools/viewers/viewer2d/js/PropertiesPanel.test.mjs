import { test } from 'node:test';
import assert from 'node:assert/strict';
import { propertyRows } from './PropertiesPanel.js';

test('a flat object gives rows without a section', () => {
  assert.deepEqual(propertyRows({ alpha: 1, beta: 'two' }), [
    { section: null, label: 'alpha', value: '1' },
    { section: null, label: 'beta', value: 'two' },
  ]);
});

test('an object of objects gives rows in section order', () => {
  const rows = propertyRows({ second: { b: 2, a: 1 }, first: { c: 'x' } });
  assert.deepEqual(rows, [
    { section: 'second', label: 'b', value: '2' },
    { section: 'second', label: 'a', value: '1' },
    { section: 'first', label: 'c', value: 'x' },
  ]);
});

test('absent, empty or non-object input gives no rows', () => {
  assert.deepEqual(propertyRows(undefined), []);
  assert.deepEqual(propertyRows(null), []);
  assert.deepEqual(propertyRows({}), []);
  assert.deepEqual(propertyRows([1, 2]), []);
  assert.deepEqual(propertyRows('text'), []);
});

test('a markup value stays a literal string', () => {
  const rows = propertyRows({ note: '<b>x</b>' });
  assert.equal(rows[0].value, '<b>x</b>');
  assert.equal(typeof rows[0].value, 'string');
});
