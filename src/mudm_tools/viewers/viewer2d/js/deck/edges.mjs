// viewer2d/js/deck/edges.mjs
//
// The outline of a tile's polygons as line segments: two vertex indices per segment, into the polygons' own
// vertices. Pure, so node can test it.

/**
 * @param {ArrayLike<number>} ringStarts  first vertex of each ring, then the vertex count (rings + 1 numbers)
 * @param {ArrayLike<number>} positions   the vertices' coordinates, `size` numbers each
 * @param {number} size                   coordinates per vertex (2 or 3)
 * @returns {Uint32Array} vertex index pairs. A ring whose last vertex repeats its first is closed already;
 *   any other ring gets the segment back to its first vertex. A ring of fewer than two vertices has none.
 */
export function edgeIndices(ringStarts, positions, size) {
    const rings = Math.max(0, ringStarts.length - 1);
    const closes = new Uint8Array(rings);
    let segments = 0;
    for (let r = 0; r < rings; r++) {
        const s = ringStarts[r], e = ringStarts[r + 1], n = e - s;
        if (n < 2) continue;
        let closed = true;
        for (let k = 0; k < size; k++) {
            if (positions[s * size + k] !== positions[(e - 1) * size + k]) { closed = false; break; }
        }
        // Two distinct vertices are one segment, not a segment and its way back.
        closes[r] = !closed && n > 2 ? 1 : 0;
        segments += n - 1 + closes[r];
    }
    const out = new Uint32Array(segments * 2);
    let o = 0;
    for (let r = 0; r < rings; r++) {
        const s = ringStarts[r], e = ringStarts[r + 1];
        if (e - s < 2) continue;
        for (let i = s; i < e - 1; i++) { out[o++] = i; out[o++] = i + 1; }
        if (closes[r]) { out[o++] = e - 1; out[o++] = s; }
    }
    return out;
}
