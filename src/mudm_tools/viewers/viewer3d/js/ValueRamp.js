// ValueRamp.js
//
// The colour of a number, the same in the 2D and the 3D viewer (this file stands in both, word for word): blue
// for the lowest value, through cyan, green and yellow, red for the highest. Every colour has the same
// saturation and lightness, so the ramp reads on a dark, a light and a white background alike.
//
// Pure functions, no DOM.

const SATURATION = 0.75, LIGHTNESS = 0.52;

/** The ramp at position t (0 lowest .. 1 highest; anything else goes to the nearest end) as [r, g, b] on 0..255. */
export function rampRgb(t) {
    t = Math.max(0, Math.min(1, Number(t) || 0));
    const h = (1 - t) * 240;   // hue: 240 blue .. 0 red
    const c = (1 - Math.abs(2 * LIGHTNESS - 1)) * SATURATION;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = LIGHTNESS - c / 2;
    const rgb = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] : [0, x, c];
    return rgb.map((v) => Math.round((v + m) * 255));
}

/** The same colour as '#rrggbb'. */
export function rampHex(t) {
    return '#' + rampRgb(t).map((v) => v.toString(16).padStart(2, '0')).join('');
}
