// The label of the layer panel's image toggle. Run: node --test LayerPanel.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { _rasterLabel } from "./LayerPanel.js";

const channel = (name) => ({ channel: name, path: `raster_${name}/{z}/{x}/{y}.png` });

test("several tile channels: the toggle names the group, not one stain", () => {
    const m = { platform: "xenium", rasters: [channel("DAPI"), channel("stain_a"), channel("stain_b")] };
    assert.equal(_rasterLabel(m), "Image channels");
});

test("several store channels: the toggle names the group", () => {
    const m = { platform: "merscope", store_rasters: [channel("DAPI"), channel("polyT")] };
    assert.equal(_rasterLabel(m), "Image channels");
});

test("several channels win over a label of the single-image form", () => {
    const m = { platform: "xenium", raster: { label: "Immunofluorescence" }, rasters: [channel("a"), channel("b")] };
    assert.equal(_rasterLabel(m), "Image channels");
});

test("one channel with a label: the label", () => {
    assert.equal(_rasterLabel({ platform: "visium", raster: { label: "Immunofluorescence" } }), "Immunofluorescence");
});

test("one channel without a label: the platform's usual image", () => {
    assert.equal(_rasterLabel({ platform: "xenium", raster: {} }), "DAPI");
    assert.equal(_rasterLabel({ platform: "visium", raster: {} }), "H&E");
    assert.equal(_rasterLabel({ platform: "xenium", rasters: [channel("DAPI")] }), "DAPI");
});

test("one channel of a z-stack: the platform's usual image", () => {
    const m = { platform: "merscope", depth: { slice_count: 3 }, rasters: [channel("DAPI")] };
    assert.equal(_rasterLabel(m), "DAPI");
});

test("an unknown platform or no descriptor: Image", () => {
    assert.equal(_rasterLabel({ platform: "other" }), "Image");
    assert.equal(_rasterLabel(null), "Image");
});
