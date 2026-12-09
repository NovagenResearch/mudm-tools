// Run: node --test src/mudm_tools/viewers/viewer2d/js/deck/tiles.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { imageBox, tileZoom, tileBox, tileIndices, padBox, fitZoom, limitCenter, tileUrl, scaleBar } from './tiles.mjs';

test('an image spans its size over 2^max_zoom world units', () => {
    assert.deepEqual(imageBox([9972, 9490], 6), [0, 0, 9972 / 64, 9490 / 64]);
    assert.deepEqual(imageBox([256, 256], 0), [0, 0, 256, 256]);
});

test('the tile zoom is the rounded view zoom, as Leaflet picks it', () => {
    assert.equal(tileZoom(3.4, { minZoom: 0, maxZoom: 6 }), 3);
    assert.equal(tileZoom(3.5, { minZoom: 0, maxZoom: 6 }), 4);
    assert.equal(tileZoom(2.85, { minZoom: 0, maxZoom: 6 }), 3);
});

test('below the floor no tile is asked for; above the finest zoom the finest tiles are drawn larger', () => {
    assert.equal(tileZoom(2.4, { minZoom: 3, maxZoom: 9 }), null);
    assert.equal(tileZoom(2.5, { minZoom: 3, maxZoom: 9 }), 3);
    assert.equal(tileZoom(11, { minZoom: 3, maxZoom: 9 }), 9);
});

test('below the coarsest stored level its tiles are drawn smaller', () => {
    assert.equal(tileZoom(1, { minZoom: 0, maxZoom: 6, minNativeZoom: 3 }), 3);
    assert.equal(tileZoom(4, { minZoom: 0, maxZoom: 6, minNativeZoom: 3 }), 4);
});

test('a tile covers tileSize / 2^z world units', () => {
    assert.deepEqual(tileBox(0, 0, 0), { left: 0, top: 0, right: 256, bottom: 256 });
    assert.deepEqual(tileBox(3, 1, 2), { left: 192, top: 64, right: 256, bottom: 128 });
    assert.deepEqual(tileBox(1, 0, 1, 512), { left: 256, top: 0, right: 512, bottom: 256 });
});

test('the tiles of a view cover it and no more', () => {
    const t = tileIndices([10, 10, 100, 70], 1, {});
    assert.deepEqual(t, [{ x: 0, y: 0, z: 1 }]);   // tiles are 128 wide at zoom 1
    const u = tileIndices([10, 10, 200, 70], 1, {});
    assert.deepEqual(u, [{ x: 0, y: 0, z: 1 }, { x: 1, y: 0, z: 1 }]);
});

test('a view that ends on a tile edge does not ask for the next tile', () => {
    assert.equal(tileIndices([0, 0, 128, 128], 1, {}).length, 1);
    assert.equal(tileIndices([0, 0, 128.01, 128], 1, {}).length, 2);
});

test('no tile outside the data is asked for', () => {
    const extent = [0, 0, 155.8, 148.3];
    const t = tileIndices([-500, -500, 900, 900], 1, { extent });
    assert.deepEqual(t.map((i) => i.x + ',' + i.y).sort(), ['0,0', '0,1', '1,0', '1,1']);
    assert.deepEqual(tileIndices([300, 300, 400, 400], 1, { extent }), []);
});

test('a view below a layer floor asks for nothing', () => {
    assert.deepEqual(tileIndices([0, 0, 256, 256], 1, { minZoom: 3, maxZoom: 9 }), []);
    assert.equal(tileIndices([0, 0, 256, 256], 3, { minZoom: 3, maxZoom: 9 }).length, 64);
});

test('past the finest zoom the finest tiles are reused', () => {
    const t = tileIndices([0, 0, 10, 10], 8, { maxZoom: 2 });
    assert.deepEqual(t, [{ x: 0, y: 0, z: 2 }]);
});

test('a box is padded by a share of its size on every side', () => {
    assert.deepEqual(padBox([0, 0, 100, 50], 0.2), [-20, -10, 120, 60]);
});

test('the fit zoom shows the whole box, inside 0 and the deepest zoom', () => {
    assert.equal(fitZoom(1000, 1000, [0, 0, 250, 125], 9), 2);
    assert.equal(fitZoom(1000, 500, [0, 0, 250, 250], 9), 1);
    assert.equal(fitZoom(100, 100, [0, 0, 256, 256], 9), 0);        // never below zoom 0
    assert.equal(fitZoom(2000, 2000, [0, 0, 2, 2], 4), 4);          // never past the data
    assert.equal(fitZoom(0, 0, [0, 0, 2, 2], 4), 0);
});

test('the centre is held so that the view stays inside the box', () => {
    // zoom 1: a 200 px view is 100 world units wide
    assert.deepEqual(limitCenter([0, 0], 1, 200, 200, [0, 0, 400, 400]), [50, 50]);
    assert.deepEqual(limitCenter([390, 200], 1, 200, 200, [0, 0, 400, 400]), [350, 200]);
});

test('a view larger than the box is centred on it', () => {
    assert.deepEqual(limitCenter([5, 900], 0, 1000, 1000, [0, 0, 400, 200]), [200, 100]);
});

test('a tile address fills the template', () => {
    assert.equal(tileUrl('/tiles2d/a/raster/{z}/{x}/{y}.png', 3, 5, 4), '/tiles2d/a/raster/4/3/5.png');
});

test('the scale bar is the round length nearest to 100 screen pixels', () => {
    // image zoom 6, view zoom 6: one image pixel a screen pixel; 0.5 um a pixel: 100 px are 50 um
    assert.deepEqual(scaleBar(6, 6, 0.5), { um: 50, px: 100 });
    // two zooms out: 100 px are 200 um
    assert.deepEqual(scaleBar(4, 6, 0.5), { um: 200, px: 100 });
});
