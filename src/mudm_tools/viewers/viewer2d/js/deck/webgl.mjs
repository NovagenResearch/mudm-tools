// viewer2d/js/deck/webgl.mjs
//
// deck.gl draws with WebGL2. A browser without it (a blocklisted GPU, hardware acceleration turned off, some
// virtual machines and remote desktops) gets no map: the page says so and points to the Leaflet page, which
// draws without WebGL.

/**
 * Does the browser give a canvas a WebGL2 context? False when it gives none and when asking throws. The probe's
 * context is not kept for the map: it is let go at once where the browser allows it, so that it does not count
 * against the browser's limit on live contexts.
 * @param {Document} doc
 * @returns {boolean}
 */
export function hasWebGL2(doc) {
    let gl = null;
    try {
        gl = doc.createElement('canvas').getContext('webgl2');
    } catch (e) {
        return false;
    }
    if (!gl) return false;
    try {
        const lose = gl.getExtension('WEBGL_lose_context');
        if (lose) lose.loseContext();
    } catch (e) { /* the probe's context goes when the canvas is collected */ }
    return true;
}

/**
 * What the map area shows without WebGL2: the reason, and a link to the Leaflet page with this page's query
 * (`?dataset=...` and the rest), so the same dataset opens there. Text only, never markup.
 * @param {Document} doc
 * @param {string} search - the page's `location.search`
 * @returns {HTMLElement}
 */
export function noWebGL2Note(doc, search) {
    const note = doc.createElement('div');
    note.className = 'no-webgl2';
    const reason = doc.createElement('p');
    reason.textContent = 'This viewer needs WebGL2, which this browser does not provide.';
    note.appendChild(reason);
    const link = doc.createElement('a');
    link.href = 'leaflet.html' + (search || '');
    link.textContent = 'Open the Leaflet viewer';
    note.appendChild(link);
    return note;
}
