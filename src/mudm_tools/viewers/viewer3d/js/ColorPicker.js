// ColorPicker.js (the 2D and the 3D viewer each carry a copy of this file; keep them the same)
// The colour pop-over of a channel's swatch: the palette's colours, one click each, and any other colour through
// the browser's own colour input. One pop-over is open at a time. It closes on a pick from the palette, a press
// outside it, Escape, a second click on its swatch, or a scroll of the page around it (its swatch may move); a
// colour from the custom input applies as it changes and leaves the pop-over open.

/** `#rrggbb` in lower case for a colour written `rrggbb` or `#rrggbb`; null for anything else. */
export function hexColor(v) {
    const m = /^#?([0-9a-f]{6})$/i.exec(typeof v === "string" ? v.trim() : "");
    return m ? "#" + m[1].toLowerCase() : null;
}

/**
 * What the pop-over offers for a channel whose colour is `current`.
 * @returns {{ swatches: { color: string, current: boolean }[], custom: string, customIsCurrent: boolean }}
 *   `swatches`: the palette's colours in order, the channel's own marked; `custom`: the colour the custom input
 *   starts on (the channel's, else white); `customIsCurrent`: the channel's colour is none of the palette's.
 */
export function pickerEntries(tints, current) {
    const cur = hexColor(current);
    const swatches = (tints || []).map(hexColor).filter(Boolean).map((color) => ({ color, current: color === cur }));
    return { swatches, custom: cur || "#ffffff", customIsCurrent: !!cur && !swatches.some((s) => s.current) };
}

let _open = null;   // the pop-over on show: { pop, anchor, close }

/** Closes the pop-over on show, if any (the rows it belongs to are about to go). */
export function closeColorPicker() {
    if (_open) _open.close();
}

const _MARK = "2px solid #63b3ed";

/**
 * Opens the pop-over under `anchor` (a channel's swatch), or closes it when it is this swatch's own.
 * `onPick(color)` is called with `#rrggbb` for each colour chosen.
 * @returns {HTMLElement|null} the pop-over, or null when the call closed it
 */
export function toggleColorPicker(anchor, tints, current, onPick) {
    if (_open && _open.anchor === anchor) { _open.close(); return null; }
    closeColorPicker();
    const doc = anchor.ownerDocument;
    const model = pickerEntries(tints, current);
    const pop = doc.createElement("div");
    pop.className = "color-pop";
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-label", "Channel colour");
    pop.style.cssText = "position:fixed;z-index:2000;display:flex;align-items:center;gap:4px;padding:6px;" +
        "background:#1a202c;border:1px solid #4a5568;border-radius:4px;box-shadow:0 2px 8px rgba(0,0,0,0.5);" +
        "font:12px sans-serif;color:#e2e8f0;";

    const label = doc.createElement("label");
    const input = doc.createElement("input");
    const buttons = [];
    const mark = (color) => {
        let palette = false;
        buttons.forEach((b) => {
            const on = b.dataset.color === color;
            if (on) palette = true;
            b.style.outline = on ? _MARK : "none";
            b.setAttribute("aria-pressed", on ? "true" : "false");
        });
        input.style.outline = palette ? "none" : _MARK;
    };
    const close = () => {
        if (!_open || _open.pop !== pop) return;
        doc.removeEventListener("pointerdown", outside, true);
        doc.removeEventListener("keydown", key, true);
        doc.removeEventListener("scroll", scrolled, true);
        pop.remove();
        _open = null;
    };
    const outside = (e) => { if (!pop.contains(e.target) && e.target !== anchor) close(); };
    const key = (e) => { if (e.key === "Escape") close(); };
    const scrolled = (e) => { if (!pop.contains(e.target)) close(); };

    model.swatches.forEach((s) => {
        const b = doc.createElement("button");
        b.type = "button";
        b.className = "color-pop-swatch";
        b.dataset.color = s.color;
        b.title = s.color;
        b.setAttribute("aria-label", "Colour " + s.color);
        b.style.cssText = "width:16px;height:16px;padding:0;border:1px solid rgba(255,255,255,0.6);" +
            "border-radius:2px;cursor:pointer;background:" + s.color;
        b.addEventListener("click", () => { onPick(s.color); close(); });
        buttons.push(b);
        pop.appendChild(b);
    });

    label.className = "color-pop-custom";
    label.style.cssText = "display:flex;align-items:center;gap:4px;margin-left:4px;cursor:pointer;";
    label.appendChild(doc.createTextNode("Custom"));
    input.type = "color";
    input.value = model.custom;
    input.title = "Any colour";
    input.style.cssText = "width:24px;height:18px;padding:0;border:1px solid rgba(255,255,255,0.6);" +
        "background:none;cursor:pointer;";
    input.addEventListener("input", () => {
        const color = hexColor(input.value);
        if (!color) return;
        mark(color);
        onPick(color);
    });
    label.appendChild(input);
    pop.appendChild(label);
    mark(model.customIsCurrent ? model.custom : (model.swatches.find((s) => s.current) || {}).color);
    if (!model.customIsCurrent && !model.swatches.some((s) => s.current)) input.style.outline = "none";

    doc.body.appendChild(pop);
    // Under the swatch; above it when there is no room below; always inside the window.
    const a = anchor.getBoundingClientRect();
    const vw = doc.documentElement.clientWidth, vh = doc.documentElement.clientHeight;
    const left = Math.max(4, Math.min(a.left, vw - pop.offsetWidth - 4));
    let top = a.bottom + 4;
    if (top + pop.offsetHeight > vh - 4) top = Math.max(4, a.top - pop.offsetHeight - 4);
    pop.style.left = left + "px";
    pop.style.top = top + "px";

    doc.addEventListener("pointerdown", outside, true);
    doc.addEventListener("keydown", key, true);
    doc.addEventListener("scroll", scrolled, true);
    _open = { pop, anchor, close };
    return pop;
}
