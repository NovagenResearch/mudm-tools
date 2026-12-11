// Draw lists: which draws a page issues for its visible slots. Pure logic, no imports.
//
// slotDraw holds 5 numbers per slot: mode (glTF: 0 points, 1 lines, 4 triangles), indexKind (0 none,
// 1 uint16, 2 uint32), first, count, baseVertex. A draw list groups the visible slots by 'mode:indexKind';
// each group is a Uint32Array of [count, first, baseVertex] per visible slot, in slot order. A group with
// no draws is absent, so a page with nothing visible gives an empty object.

/** { 'mode:indexKind': Uint32Array([count, first, baseVertex, …]) } for the slots with visible[s] set. */
export function buildDrawList(slotDraw, visible) {
    const n = visible.length;
    const sizes = new Map();
    for (let s = 0; s < n; s++) {
        if (!visible[s]) continue;
        const key = `${slotDraw[s * 5]}:${slotDraw[s * 5 + 1]}`;
        sizes.set(key, (sizes.get(key) || 0) + 1);
    }
    const out = {}, fill = {};
    for (const [key, count] of sizes) { out[key] = new Uint32Array(count * 3); fill[key] = 0; }
    for (let s = 0; s < n; s++) {
        if (!visible[s]) continue;
        const d = s * 5, key = `${slotDraw[d]}:${slotDraw[d + 1]}`;
        const arr = out[key], at = fill[key];
        arr[at] = slotDraw[d + 3];
        arr[at + 1] = slotDraw[d + 2];
        arr[at + 2] = slotDraw[d + 4];
        fill[key] = at + 3;
    }
    return out;
}

/** Number of triangles the visible triangle slots draw. */
export function visibleTriangles(slotDraw, visible) {
    let total = 0;
    for (let s = 0; s < visible.length; s++) {
        if (visible[s] && slotDraw[s * 5] === 4) total += Math.floor(slotDraw[s * 5 + 3] / 3);
    }
    return total;
}
