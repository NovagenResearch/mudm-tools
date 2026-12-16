// Rules for the page's entry point (boot.js): which renderer starts, and how its URLs are built.
// Pure functions, no imports, no URL or URLSearchParams: query strings are parsed by hand.

export const DEFAULT_RENDERER = 'webgpu';
export const ON_DEMAND_MODULES = ['main.js', 'GpuMain.js', 'GpuTileWorker.js'];

const OME_ZARR_MEDIA_TYPE = 'application/vnd.ome.zarr';
const VOLUME_MEDIA_TYPES = [
    'application/vnd.mudm.volume-bricks',
    'application/vnd.mudm.volume-shard',
    OME_ZARR_MEDIA_TYPE,
];

/** The whole query string of a module URL, '?' included, or ''. */
export function versionSuffix(moduleUrl) {
    const noHash = String(moduleUrl).split('#')[0];
    const i = noHash.indexOf('?');
    return i < 0 ? '' : noHash.slice(i);
}

/** url + suffix; the suffix joins with '&' when the url already has a query. */
export function withVersion(url, suffix) {
    if (!suffix) return url;
    return url.includes('?') ? url + '&' + suffix.replace(/^\?/, '') : url + suffix;
}

/**
 * Promise of `promise`'s value, or of `fallbackValue` when it rejects or has not settled after `ms` (a value that
 * arrives later is ignored). `setTimer` is setTimeout unless a test gives its own.
 */
export function withTimeout(promise, ms, fallbackValue, setTimer = setTimeout) {
    return new Promise((resolve) => {
        setTimer(() => resolve(fallbackValue), ms);
        Promise.resolve(promise).then(resolve, () => resolve(fallbackValue));
    });
}

function decode(s) {
    try { return decodeURIComponent(s.replace(/\+/g, ' ')); } catch (_) { return s; }
}

/** The value of `key` in a query string ('?a=1&b=2'), or null. */
export function queryGet(search, key) {
    const q = String(search || '').replace(/^\?/, '');
    if (!q) return null;
    for (const part of q.split('&')) {
        if (!part) continue;
        const eq = part.indexOf('=');
        const name = decode(eq < 0 ? part : part.slice(0, eq));
        if (name === key) return eq < 0 ? '' : decode(part.slice(eq + 1));
    }
    return null;
}

/** The pyramid whose id is ?pyramid=, else the first, else null. */
export function pickPyramid(pyramids, search) {
    if (!pyramids || pyramids.length === 0) return null;
    const wanted = queryGet(search, 'pyramid');
    const hit = wanted ? pyramids.find(p => p.id === wanted) : null;
    return hit || pyramids[0];
}

/** Descriptor file names to try, in order. */
export function descriptorNames(pyramid) {
    const out = [];
    for (const n of [pyramid && pyramid.tilejson, 'tilejson.json', 'tilejson3d.json']) {
        if (n && !out.includes(n)) out.push(n);
    }
    return out;
}

/** 'draco' or 'volume' when the descriptor needs the old viewer, else null. */
export function needsOldViewer(descriptor) {
    if (!descriptor) return null;
    for (const e of descriptor.encodings || []) {
        if (String(e && e.compression || '').toLowerCase().includes('draco')) return 'draco';
    }
    for (const a of descriptor.assets || []) {
        if (!a) continue;
        if (a.role === 'volume') return 'volume';
        if (a.role === 'raster' && VOLUME_MEDIA_TYPES.includes(a.media_type)) return 'volume';
    }
    return null;
}

export function chooseRenderer({ search, hasGpu, hasAdapter, hasManifest, descriptor }) {
    const asked = queryGet(search, 'renderer');
    if (asked === 'webgl') return 'webgl';
    if (!hasGpu || !hasAdapter) return 'webgl';
    if (!hasManifest) return 'webgl';
    if (needsOldViewer(descriptor)) return 'webgl';
    if (asked === 'webgpu') return 'webgpu';
    return DEFAULT_RENDERER;
}

// Set (value string) or remove (null) one parameter of an href: an existing one keeps its place,
// a new one goes at the end of the query, the hash stays.
function setParam(href, key, value) {
    const h = String(href);
    const hi = h.indexOf('#');
    const hash = hi < 0 ? '' : h.slice(hi);
    const rest = hi < 0 ? h : h.slice(0, hi);
    const qi = rest.indexOf('?');
    const base = qi < 0 ? rest : rest.slice(0, qi);
    const parts = qi < 0 ? [] : rest.slice(qi + 1).split('&').filter(Boolean);
    const out = [];
    let done = false;
    for (const part of parts) {
        const eq = part.indexOf('=');
        const name = decode(eq < 0 ? part : part.slice(0, eq));
        if (name !== key) { out.push(part); continue; }
        if (value !== null && !done) { out.push(key + '=' + encodeURIComponent(value)); done = true; }
    }
    if (value !== null && !done) out.push(key + '=' + encodeURIComponent(value));
    return base + (out.length ? '?' + out.join('&') : '') + hash;
}

export function fallbackUrl(href) {
    return setParam(href, 'renderer', 'webgl');
}

export function datasetUrl(href, pyramidId) {
    return setParam(setParam(href, 'pyramid', pyramidId), 'renderer', null);
}

/** The old viewer on dataset `pyramidId`: renderer=webgl forced (boot.js then never chooses the new viewer again). */
export function oldViewerUrl(href, pyramidId) {
    return fallbackUrl(datasetUrl(href, pyramidId));
}
