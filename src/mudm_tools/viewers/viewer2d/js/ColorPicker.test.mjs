// The colour pop-over's contents. Run: node --test ColorPicker.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { hexColor, pickerEntries } from "./ColorPicker.js";

const TINTS = ["#ffffff", "#00ffff", "#ff00ff"];

test("a colour is read with or without #, in any case, and nothing else", () => {
    assert.equal(hexColor("#FF8000"), "#ff8000");
    assert.equal(hexColor("ff8000"), "#ff8000");
    assert.equal(hexColor(" #00ffff "), "#00ffff");
    for (const bad of ["#fff", "red", "#ff80000", "", null, undefined, 0xff8000, "#gg0000"]) assert.equal(hexColor(bad), null);
});

test("every palette colour is offered, in order, and the channel's own is marked", () => {
    const m = pickerEntries(TINTS, "#00FFFF");
    assert.deepEqual(m.swatches, [
        { color: "#ffffff", current: false }, { color: "#00ffff", current: true }, { color: "#ff00ff", current: false },
    ]);
    assert.equal(m.custom, "#00ffff");
    assert.equal(m.customIsCurrent, false);
});

test("a colour outside the palette marks no swatch and starts the custom input", () => {
    const m = pickerEntries(TINTS, "ff8000");
    assert.deepEqual(m.swatches.map((s) => s.current), [false, false, false]);
    assert.equal(m.custom, "#ff8000");
    assert.equal(m.customIsCurrent, true);
});

test("a channel colour that cannot be read marks nothing and the custom input starts white", () => {
    const m = pickerEntries(TINTS, "not a colour");
    assert.deepEqual(m.swatches.map((s) => s.current), [false, false, false]);
    assert.equal(m.custom, "#ffffff");
    assert.equal(m.customIsCurrent, false);
});

test("a palette entry that is not a colour is left out", () => {
    assert.deepEqual(pickerEntries(["#ffffff", "nope"], "#ffffff").swatches, [{ color: "#ffffff", current: true }]);
});
