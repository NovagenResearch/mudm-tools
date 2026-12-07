import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DENSE_POINTS_PER_TILE, POINT_RADIUS, meanPointsPerTile, pointRadius, pointSize, startsHidden } from './PointDensity.mjs';

// 1.19 billion points on a 56,644 x 33,139 px image whose raster tops out at zoom 8; points at zooms 8-9.
const denseLayer = { id: 'transcripts', type: 'point', feature_count: 1185931621, min_zoom: 8, max_zoom: 9 };
const bigImage = { image_size_px: [56644, 33139], max_zoom: 8 };

test('the mean is the points kept at the lowest zoom over the 256-px tiles of the image there', () => {
  // kept: half of the points; tiles: 56644 * 33139 / 65536 = 28,642.6
  const mean = meanPointsPerTile(denseLayer, bigImage);
  assert.ok(Math.abs(mean - 20702) < 1, String(mean));
});

test('a lowest zoom under the raster zoom shrinks the image, and so the tile count', () => {
  const layer = { ...denseLayer, min_zoom: 6 };   // kept 1/8; image area / 16
  const mean = meanPointsPerTile(layer, bigImage);
  assert.ok(Math.abs(mean - 20702 * 4) < 4, String(mean));
});

test('a dense point layer starts hidden', () => {
  assert.ok(DENSE_POINTS_PER_TILE === 10000);
  assert.equal(startsHidden(denseLayer, bigImage), true);
});

test('a point layer of ordinary density starts shown', () => {
  const layer = { id: 'transcripts', type: 'point', feature_count: 109000000, min_zoom: 7, max_zoom: 10 };
  const image = { image_size_px: [70000, 50000], max_zoom: 9 };
  assert.ok(meanPointsPerTile(layer, image) < 5000);
  assert.equal(startsHidden(layer, image), false);
});

test('polygon layers always start shown', () => {
  const layer = { ...denseLayer, type: 'polygon' };
  assert.equal(startsHidden(layer, bigImage), false);
});

test('without the numbers there is no estimate and the layer starts shown', () => {
  assert.equal(meanPointsPerTile({ type: 'point', min_zoom: 0, max_zoom: 3 }, bigImage), null);
  assert.equal(meanPointsPerTile(denseLayer, { image_size_px: [0, 0], max_zoom: 8 }), null);
  assert.equal(meanPointsPerTile(denseLayer, null), null);
  assert.equal(startsHidden({ type: 'point', min_zoom: 0, max_zoom: 3 }, bigImage), false);
  assert.equal(startsHidden(denseLayer, undefined), false);
});

test('an image smaller than one tile counts as one tile', () => {
  const layer = { type: 'point', feature_count: 500, min_zoom: 0, max_zoom: 0 };
  assert.equal(meanPointsPerTile(layer, { image_size_px: [100, 100], max_zoom: 0 }), 500);
});

// --- point size -----------------------------------------------------------------------------------------

test('the point radius runs from 1 to 5 px in half steps and starts at 2', () => {
  assert.deepEqual(POINT_RADIUS, { min: 1, max: 5, step: 0.5, initial: 2 });
});

test('a chosen radius is kept inside the range; anything that is no number gives the start value', () => {
  assert.equal(pointRadius(3), 3);
  assert.equal(pointRadius('3.5'), 3.5);
  assert.equal(pointRadius(0), 1);
  assert.equal(pointRadius(-4), 1);
  assert.equal(pointRadius(9), 5);
  for (const v of [undefined, null, '', 'big', NaN]) assert.equal(pointRadius(v), 2);
});

test('at the largest radius a point is drawn as before the control existed', () => {
  assert.deepEqual(pointSize(5, 2), { radius: 5, weight: 2 });
  assert.deepEqual(pointSize(5, 1), { radius: 5, weight: 1 });
});

test('under 3 px the outline is at most 1 px, so a small point is not mostly outline', () => {
  assert.deepEqual(pointSize(2, 2), { radius: 2, weight: 1 });
  assert.deepEqual(pointSize(2.5, 2), { radius: 2.5, weight: 1 });
  assert.deepEqual(pointSize(1, 1), { radius: 1, weight: 1 });
  assert.deepEqual(pointSize(3, 2), { radius: 3, weight: 2 });
});
