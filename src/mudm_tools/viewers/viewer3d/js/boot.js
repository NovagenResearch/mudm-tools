// The page's entry point: chooses the renderer, then loads its module.
import { chooseRenderer, descriptorNames, fallbackUrl, pickPyramid, withTimeout, withVersion, versionSuffix } from './GpuBootRules.js';

/** Longest wait for a WebGPU adapter; after it (or on an error) the page goes on without one, in the WebGL viewer. */
const ADAPTER_TIMEOUT_MS = 3000;

async function fetchJson(url) {
    try {
        const resp = await fetch(url);
        if (!resp.ok) return null;
        return await resp.json();
    } catch (_) {
        return null;
    }
}

function showRenderer(name) {
    const fps = document.getElementById('stat-fps');
    if (!fps) return;
    const span = document.createElement('span');
    span.className = 'val';
    span.id = 'stat-renderer';
    span.appendChild(document.createTextNode(name === 'webgpu' ? 'WebGPU' : 'WebGL'));
    fps.after(document.createTextNode(' | '), span);
}

const suffix = versionSuffix(import.meta.url);

let adapter = null;
if (navigator.gpu) {
    try { adapter = await withTimeout(navigator.gpu.requestAdapter(), ADAPTER_TIMEOUT_MS, null); } catch (_) { adapter = null; }
}

const manifest = await fetchJson('/tiles/pyramids.json');
const pyramid = manifest ? pickPyramid(manifest.pyramids || [], location.search) : null;
let descriptor = null;
if (pyramid) {
    for (const name of descriptorNames(pyramid)) {
        descriptor = await fetchJson(`/tiles/${pyramid.id}/${name}`);
        if (descriptor) break;
    }
}

const renderer = chooseRenderer({
    search: location.search,
    hasGpu: !!navigator.gpu,
    hasAdapter: !!adapter,
    hasManifest: !!pyramid,
    descriptor,
});
window._viewerRenderer = renderer;
showRenderer(renderer);

if (renderer === 'webgpu') {
    try {
        const gpu = await import(withVersion('./GpuMain.js', suffix));
        await gpu.start({ adapter, versionSuffix: suffix });
    } catch (e) {
        console.error('WebGPU viewer failed, falling back to WebGL', e);
        location.replace(fallbackUrl(location.href));
    }
} else {
    await import(withVersion('./main.js', suffix));
}
