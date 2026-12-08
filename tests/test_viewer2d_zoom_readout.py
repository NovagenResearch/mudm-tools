"""2D viewer: the zoom readout's second number is the deepest zoom of the dataset's data.

The number itself is ``dataMaxZoom`` in ``descriptor.js`` (tested in ``descriptor.test.mjs``); here the
readout's own routine runs in node with stand-ins for the map, the page and the dataset.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def _whole(source: str, name: str) -> str:
    """A top-level function of main.js from its keyword to its closing brace."""
    start = source.index(f"function {name}(")
    return source[start : source.index("\n}\n", start) + 2]


_READOUT_HARNESS = r"""
import assert from 'node:assert/strict';
const [, updateSource, rasterOfSource, realLayersSource, descriptorUrl] = process.argv;
const descriptor = await import(descriptorUrl);
// main.js's globals that the routines read, as stand-ins.
const readout = { textContent: '' };
Object.assign(globalThis, descriptor, {
  map: { zoom: 0, getZoom() { return this.zoom; } },
  metadata: null,
  _carrier: null,
  document: { getElementById: (id) => (id === 'zoom-readout' ? readout : null), querySelectorAll: () => [] },
});
const make = (source) => new Function('return ' + source)();
globalThis._rasterOf = make(rasterOfSource);
globalThis._realLayers = make(realLayersSource);
const updateZoomUI = make(updateSource);

function shown(carrier, meta, zoom) {
  globalThis._carrier = carrier;
  globalThis.metadata = meta;
  globalThis.map.zoom = zoom;
  readout.textContent = '';
  updateZoomUI();
  return readout.textContent;
}
const layers = (...zooms) => ({ layers: zooms.map((z, i) => ({ id: 'l' + i, min_zoom: 0, max_zoom: z })) });
const tiles = (z) => ({ raster: { max_zoom: z, image_size_px: [100, 100] }, raster_carriers: ['tiles'] });

// vector layers one zoom deeper than the raster: the deepest data, not the raster
assert.equal(shown('tiles', { ...tiles(8), vectors: layers(9, 6) }, 9), 'Zoom 9 / 9');
// a raster deeper than the vector layers
assert.equal(shown('tiles', { ...tiles(8), vectors: layers(5) }, 3), 'Zoom 3 / 8');
// a raster alone; a placeholder layer (min_zoom above max_zoom) is no data
const placeholder = { layers: [{ id: 'none', min_zoom: 12, max_zoom: 10 }] };
assert.equal(shown('tiles', { ...tiles(8), vectors: { layers: [] } }, 2), 'Zoom 2 / 8');
assert.equal(shown('tiles', { ...tiles(8), vectors: placeholder }, 2), 'Zoom 2 / 8');
// the store carrier on show: its default channel's max_zoom
const store = { store_rasters: [{ href: 'a.zarr', max_zoom: 6, is_default: true, image_size_px: [9, 9] }],
                raster_carriers: ['store'] };
assert.equal(shown('store', { ...store, vectors: layers(7) }, 7), 'Zoom 7 / 7');
assert.equal(shown('store', { ...store, vectors: layers(4) }, 7), 'Zoom 7 / 6');
// no raster: the real vector layers alone; with neither, 0 (never -Infinity)
assert.equal(shown(null, { bounds_um: [0, 0, 10, 10], vectors: layers(4) }, 1), 'Zoom 1 / 4');
assert.equal(shown(null, { bounds_um: [0, 0, 10, 10], vectors: { layers: [
  { id: 'cells', min_zoom: 0, max_zoom: 4 }, { id: 'none', min_zoom: 9, max_zoom: 7 }] } }, 1), 'Zoom 1 / 4');
assert.equal(shown(null, { vectors: { layers: [] } }, 0), 'Zoom 0 / 0');
console.log('ok');
"""


def test_the_readout_shows_the_deepest_zoom_of_the_data_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    main = (JS / "main.js").read_text(encoding="utf-8")
    r = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            _READOUT_HARNESS,
            _whole(main, "_updateZoomUI"),
            _whole(main, "_rasterOf"),
            _whole(main, "_realLayers"),
            (JS / "descriptor.js").as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ok"


def test_the_readout_takes_its_number_from_the_helper():
    main = (JS / "main.js").read_text(encoding="utf-8")
    update = _whole(main, "_updateZoomUI")
    assert "dataMaxZoom(" in update and "_realLayers(metadata)" in update
    assert "Math.max(" not in update  # the rule lives in the helper
