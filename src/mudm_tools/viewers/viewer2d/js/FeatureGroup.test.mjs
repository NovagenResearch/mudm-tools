import { test } from 'node:test';
import assert from 'node:assert/strict';
import { matchingIds } from './FeatureGroup.js';

const map = {
  _pt_0: { layer_type: 'trees', feature_id: 7 },
  _pt_1: { layer_type: 'trees', feature_id: 7 },
  _pt_2: { layer_type: 'trees', feature_id: 8 },
  _pt_3: { layer_type: 'other', feature_id: 7 },
  _pt_4: { layer_type: 'trees' },
  _pt_5: null,
};

test('all parts with the same layer and feature_id match, in order', () => {
  assert.deepEqual(matchingIds(map, 'trees', 7), ['_pt_0', '_pt_1']);
});

test('another layer or another feature_id does not match', () => {
  assert.deepEqual(matchingIds(map, 'other', 7), ['_pt_3']);
  assert.deepEqual(matchingIds(map, 'trees', 9), []);
});

test('string and number ids compare equal; empty or missing maps give nothing', () => {
  assert.deepEqual(matchingIds(map, 'trees', '8'), ['_pt_2']);
  assert.deepEqual(matchingIds({}, 'trees', 7), []);
  assert.deepEqual(matchingIds(undefined, 'trees', 7), []);
});
