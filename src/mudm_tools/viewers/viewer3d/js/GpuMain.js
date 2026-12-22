// Entry of the WebGPU viewer, loaded on demand by boot.js: start() wires the page to GpuRenderer and
// GpuTileStore. The glue follows main.js (the WebGL viewer, which stays as it is) control for control; volumes are
// the one thing left out: a dataset with volumes opens in the WebGL viewer (boot.js, and the dataset dropdown here).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { datasetUrl, descriptorNames, fallbackUrl, needsOldViewer, oldViewerUrl } from './GpuBootRules.js';
import { GpuRenderer } from './GpuRenderer.js';
import { GpuTileLoader } from './GpuTileLoader.js';
import { GpuTileStore } from './GpuTileStore.js';
import { GpuInfoPanel } from './GpuInfoPanel.js';
import { GpuOverviewPanel } from './GpuOverviewPanel.js';
import { GpuAxisGizmo } from './GpuAxisGizmo.js';
import { createColorBy, facetContext } from './GpuColorBy.js';
import { saveScreenshot } from './GpuScreenshot.js';
import { createSwitchQueue } from './GpuSwitchQueue.js';
import { SlicePlanePanel } from './SlicePlanePanel.js';
import { FeatureSelector } from './FeatureSelector.js';
import { PyramidSelector } from './PyramidSelector.js';
import { ScaleBar } from './ScaleBar.js';
import { TileLoadCounter } from './TileLoadCounter.mjs';
import { LoadingIndicator } from './LoadingIndicator.js';

// --- URL view parameters (e.g. ?smooth=1, ?select=all) ---
const VIEW_PARAMS = new URLSearchParams(location.search);
const SMOOTH = VIEW_PARAMS.get('smooth') === '1';

const SIDEBAR_WIDTH = 300;
const OVERVIEW_WIDTH = 350;                                  // the overview column is always on
const BG_COLORS = { dark: 0x1a1a2e, light: 0x4a4a5e, white: 0xffffff };   // the background choice (sRGB), main.js's
const SLICE_GRID_COLOR = [0x6f / 255, 0xdf / 255, 0xaf / 255, 0.35];   // the panel's helper grid material
// Sidebar sections open without a saved state; the rest start closed (main.js).
const SECTION_DEFAULT_OPEN = new Set(['volume', 'slice']);

let canvas = null;
let renderer = null;
let view = null;
let camera = null;
let controls = null;
let scaleBar = null;
let store = null;
let featureSelector = null;
let pyramidSelector = null;
let tileCounter = null;
let tileIndicator = null;
let slicePanel = null;
let overviewPanel = null;
let axisGizmo = null;
let colorBy = null;
let switchQueue = null;                    // dataset loads (GpuSwitchQueue.js): only the newest one finishes
let background = srgbOf(BG_COLORS.dark);   // the frame's clear colour, [r, g, b] 0..1
let recolorStartedAt = null;               // performance.now() of a colour change not drawn yet (lastRecolorMs)
// The frame's slice plane and helper grid lines, both relative to `origin`; null when the panel changed since.
let sliceParts = null;
let versionSuffix = '';
const dom = {};

// The last frame drawn (what is on screen) and the canvas's device pixels per CSS pixel: a pick reads both.
let lastFrame = null;
let pixelScale = 1;

// Hover (as main.js): one pick per animation frame at most, none while the camera is dragged, one in flight.
let hoveredFeature = null;
let hoverPoint = null;        // last cursor position on the canvas { x, y } (client px); null once it left
let hoverQueued = false;      // a pick waits for the next animation frame
let hoverInFlight = false;
let dragging = false;         // orbit controls between 'start' and 'end'

// Render on demand (as main.js): a frame is drawn only when something asked for one.
let animating = false;
let needsRender = true;
let viewChanged = false;     // camera/zoom changed since the last frame (re-baselines the loading pill)
let leaving = false;         // the page is being left: a lost device is no reason to switch viewers
let fallbackOnShow = null;   // why a fallback was asked for while the page was being left (run on pageshow), or null

let lastTime = performance.now();
let frameCount = 0;
let fps = 0;

const _viewProj = new THREE.Matrix4();
const _originShift = new THREE.Matrix4();
const _viewProjF32 = new Float32Array(16);

/** Start the viewer. Rejects when WebGPU cannot be set up (boot.js then falls back to the WebGL viewer). */
export async function start({ adapter, versionSuffix: suffix = '' } = {}) {
    versionSuffix = suffix;
    createBench();
    switchQueue = createSwitchQueue();
    canvas = document.getElementById('canvas');
    renderer = await GpuRenderer.create({
        adapter,
        smooth: SMOOTH,
        onDeviceLost: (info) => fallBackToWebgl(`the WebGPU device was lost (${info && (info.message || info.reason) || 'no reason given'})`),
    });
    view = renderer.createView(canvas);
    createCamera();
    createOverlays();
    createSections();
    createOverview();
    createSelectors();
    createColorByControl();
    createPicking();
    createSlicePanel();
    createOpacityControl();
    createLevelControls();
    createBackgroundControl();
    createScreenshotControl();
    createKeyboard();
    watchForRedraws();
    window.addEventListener('resize', onResize);
    onResize();
    await init();
}

/**
 * Reload the page in the WebGL viewer (lost device, or tiles this renderer cannot draw), on the dataset of the dropdown.
 * While the page is being left (or sits in the back-forward cache) the reload waits for pageshow.
 */
function fallBackToWebgl(why) {
    if (leaving) {
        fallbackOnShow = why;
        return;
    }
    leaving = true;
    console.warn(`WebGPU viewer: ${why}; reloading with the WebGL viewer`);
    const id = pyramidSelector && pyramidSelector.currentId;
    location.replace(id ? oldViewerUrl(location.href, id) : fallbackUrl(location.href));
}

/** The page is shown again (back from the back-forward cache): a fallback asked for while it was away runs now. */
function onPageShow() {
    leaving = false;
    if (fallbackOnShow === null) return;
    const why = fallbackOnShow;
    fallbackOnShow = null;
    fallBackToWebgl(why);
}
window.addEventListener('pagehide', () => { leaving = true; });
window.addEventListener('pageshow', onPageShow);

// --- Measurements read by benchmarks and the browser checks: window._viewerBench ---
// tileLoads: one { uri, fetchMs, parseMs, decodeMs, uploadMs, gpuBytes, pages, slots } per tile that reached the GPU;
// lastPickMs / lastRecolorMs: the last pick, the last colour change until its frame was drawn; longTasks: durations
// (ms) of main-thread tasks over 50 ms where the browser reports them (empty otherwise); spin(): frame rate.
function createBench() {
    window._viewerBench = { renderer: 'webgpu', tileLoads: [], lastPickMs: null, lastRecolorMs: null, longTasks: [], spin };
    const types = (typeof PerformanceObserver !== 'undefined' && PerformanceObserver.supportedEntryTypes) || [];
    if (!types.includes('longtask')) return;
    new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) window._viewerBench.longTasks.push(entry.duration);
    }).observe({ type: 'longtask', buffered: true });
}

/**
 * Promise<{ fps, medianMs }>: dispatch `frames` synthetic wheel events at the canvas centre, one per animation frame and
 * alternating in direction (so the zoom ends where it started), all inside the page; fps over the run and the median
 * time between frames.
 */
function spin(frames = 240) {
    return new Promise((resolve) => {
        const stamps = [];
        let sent = 0;
        const step = (time) => {
            stamps.push(time);
            if (sent >= frames) {
                const gaps = stamps.slice(1).map((t, i) => t - stamps[i]).sort((a, b) => a - b);
                const mid = gaps.length >> 1;
                const medianMs = gaps.length === 0 ? 0 : gaps.length % 2 ? gaps[mid] : (gaps[mid - 1] + gaps[mid]) / 2;
                const span = stamps[stamps.length - 1] - stamps[0];
                resolve({ fps: span > 0 ? (gaps.length * 1000) / span : 0, medianMs });
                return;
            }
            const rect = canvas.getBoundingClientRect();
            canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: sent % 2 ? -100 : 100, clientX: rect.left + rect.width / 2,
                clientY: rect.top + rect.height / 2, bubbles: true, cancelable: true }));
            sent++;
            requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    });
}

// --- Camera (Z-up) and controls ---
function createCamera() {
    camera = new THREE.PerspectiveCamera(50, 1, 1, 2000000);
    camera.up.set(0, 0, 1);
    camera.coordinateSystem = THREE.WebGPUCoordinateSystem;   // clip depth 0..1
    camera.updateProjectionMatrix();

    controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.1;
    controls.minDistance = 10;
    controls.maxDistance = 1e9;
}

// --- Scale bar, tile-loading pill, stats ---
function createOverlays() {
    scaleBar = new ScaleBar(canvas);
    tileCounter = new TileLoadCounter();
    tileIndicator = new LoadingIndicator(document.getElementById('tile-loading'));
    window._tileLoadCounter = tileCounter;       // exposed for the Playwright gate
    window._tileLoadIndicator = tileIndicator;

    dom.statLoaded = document.getElementById('stat-loaded');
    dom.statVisible = document.getElementById('stat-visible');
    dom.statMemory = document.getElementById('stat-memory');
    dom.statFPS = document.getElementById('stat-fps');
    dom.loading = document.getElementById('loading');
    dom.gpuSlider = document.getElementById('gpu-budget-slider');
    dom.zoomSlider = document.getElementById('zoom-slider');
    dom.zoomLabel = document.getElementById('zoom-label');
    dom.zoomDist = document.getElementById('zoom-distribution');
    dom.ringSlider = document.getElementById('overview-ring-slider');
    dom.attribution = document.getElementById('attribution');
    dom.infoPanel = document.getElementById('info-panel');
}

// --- Sidebar sections ---
// Every details[data-section] remembers its open state in localStorage (as the background choice is); without a
// saved state Volume and Slice plane open, the rest start closed. showSectionsFor() hides the sections with nothing
// to control on the shown dataset after each load.
function createSections() {
    for (const section of document.querySelectorAll('details[data-section]')) {
        const key = `mudm-section-${section.dataset.section}`;
        const saved = localStorage.getItem(key);
        section.open = saved === null ? SECTION_DEFAULT_OPEN.has(section.dataset.section) : saved === 'open';
        section.addEventListener('toggle', () => localStorage.setItem(key, section.open ? 'open' : 'closed'));
    }
}

/** The mesh sections (features, colour, mesh opacity, zoom level) show only with mesh tiles. */
function showSectionsFor(hasMesh) {
    for (const id of ['feature-section', 'color-by-controls', 'opacity-controls', 'lod-controls']) {
        document.getElementById(id).hidden = !hasMesh;
    }
}

// --- Attribution label ---
/** Show the descriptor's `attribution` (if any) in the fixed label; hide it otherwise. */
function updateAttribution() {
    const raw = store?.descriptor?.attribution;
    const text = typeof raw === 'string' ? raw.trim() : '';
    dom.attribution.textContent = text;
    dom.attribution.hidden = !text;
}

// --- Overview panels, their controls, and the axis gizmo (main.js's overviewPanel and axisGizmo wiring) ---
// The panels draw with the main view's renderer and loaded tiles; the render loop draws them after each main frame.
function createOverview() {
    overviewPanel = new GpuOverviewPanel({
        renderer,
        getTiles: () => (store ? store.loadedTiles() : null),
        getOrigin: () => (store ? store.origin : [0, 0, 0]),
        onSelectionChange: (worldCenter, ring, box) => {
            if (!store) return;
            // Clicking the overview focuses the main view (spatial filter) on the clicked region and reframes the
            // camera so the selection box's midpoint lands at the centre of the view.
            store.setSpatialFilter(worldCenter, ring);
            if (box) {
                frameBox(box);
            } else {
                const offset = camera.position.clone().sub(controls.target);
                controls.target.copy(worldCenter);
                camera.position.copy(worldCenter).add(offset);
                controls.update();
            }
        },
    });
    overviewPanel.initDOM();
    overviewPanel.enabled = true;   // overview is always on (no toggle)

    // Axis-pair radio buttons and the ring slider (the selector above the panels)
    dom.ringLabel = document.getElementById('overview-ring-label');
    for (const radio of document.querySelectorAll('input[name="overview-axes"]')) {
        radio.addEventListener('change', () => {
            if (!radio.checked) return;
            overviewPanel.setAxisPair(radio.value);
        });
    }
    dom.ringSlider.addEventListener('input', () => {
        const r = parseInt(dom.ringSlider.value);
        dom.ringLabel.textContent = r;
        overviewPanel.setRing(r);
    });

    axisGizmo = new GpuAxisGizmo(canvas);
}

// --- Feature list and dataset selector ---
function createSelectors() {
    featureSelector = new FeatureSelector(document.getElementById('feature-selector'), (selected) => {
        if (store) store.setSelectedFeatures(selected);
        overviewPanel.setSelectedFeatures(selected);
        requestRender();
    });
    pyramidSelector = new PyramidSelector(document.getElementById('pyramid-selector'), (pyramid) => {
        loadDataset(pyramid).catch((err) => {
            dom.loading.textContent = `Error: ${err.message}`;
            console.error('Dataset switch failed:', err);
        });
    });
}

// --- Color by (GpuColorBy.js); a colour change's start is kept until the frame that shows it (lastRecolorMs) ---
function createColorByControl() {
    colorBy = createColorBy({
        getStore: () => store,
        featureSelector,
        requestRender,
        onRecolor: (t0) => { recolorStartedAt = t0; },
    });
}

// --- Picking: hover highlight and the property card ---
function createPicking() {
    new GpuInfoPanel(canvas, { pickAt, propsFor: (name) => (store ? store.propsFor(name) : null) });

    controls.addEventListener('start', () => { dragging = true; });
    controls.addEventListener('end', () => {
        dragging = false;
        // What is under the cursor now, not what was under the press point.
        if (hoverPoint) queueHoverPick();
    });

    canvas.addEventListener('mousemove', (e) => {
        hoverPoint = { x: e.clientX, y: e.clientY };
        queueHoverPick();
    });
    canvas.addEventListener('mouseleave', () => {
        hoverPoint = null;
        setHover(null);
    });
}

/** A hover pick on the next animation frame (at most one is queued). */
function queueHoverPick() {
    if (hoverQueued) return;
    hoverQueued = true;
    requestAnimationFrame(() => {
        hoverQueued = false;
        hoverPick();
    });
}

/**
 * Promise<string | null>: the feature name under client point (clientX, clientY) of the canvas, as drawn in
 * the last frame; null when the dataset (its feature table) changed while the pick was read back. Records the
 * pick's duration in _viewerBench.lastPickMs.
 */
async function pickAt(clientX, clientY) {
    if (!lastFrame || !store) return null;
    const table = store.featureTable;
    const rect = canvas.getBoundingClientRect();
    const t0 = performance.now();
    const id = await renderer.pick(view, lastFrame, (clientX - rect.left) * pixelScale, (clientY - rect.top) * pixelScale);
    window._viewerBench.lastPickMs = performance.now() - t0;
    if (store.featureTable !== table) return null;
    return table.nameOf(id);
}

// Pick under the cursor unless the camera is dragged or a pick is in flight; when the answer comes back with
// the cursor elsewhere, pick once more. A stale answer (the view changed meanwhile) is used as is.
function hoverPick() {
    if (dragging || hoverInFlight || !hoverPoint) return;
    const at = hoverPoint;
    hoverInFlight = true;
    pickAt(at.x, at.y).then((name) => {
        hoverInFlight = false;
        if (!hoverPoint) return;   // the cursor left the canvas meanwhile; mouseleave cleared the highlight
        setHover(name);
        if (hoverPoint !== at) hoverPick();
    }).catch((err) => {
        hoverInFlight = false;
        console.error('Hover pick failed:', err);
    });
}

// --- Slice plane (SlicePlanePanel unchanged, as main.js wires it) ---
// The panel writes its plane into the stand-in renderer and its helper grid into a three object that is
// never drawn by three: the frame reads both (sliceFrameParts).
function createSlicePanel() {
    slicePanel = new SlicePlanePanel(document.getElementById('slice-controls'), {
        renderer: {},
        scene: { add() {}, remove() {} },
        onChange: () => {
            sliceParts = null;
            requestRender();
        },
    });
}

/**
 * The frame's `slice` and `lines` from the panel, relative to `origin`: the plane (n, constant) of
 * panel.clipPlane keeps world points with dot(n, p) + constant >= 0, so relative to the origin
 * d = constant + dot(n, origin). Kept until the panel changes or the origin moves.
 */
function sliceFrameParts(origin) {
    if (sliceParts && sliceParts.origin === origin) return sliceParts;
    let slice = null;
    const lines = [];
    if (slicePanel.enabled && slicePanel.bounds) {
        const { normal: n, constant } = slicePanel.clipPlane;
        slice = { plane: [n.x, n.y, n.z, constant + n.x * origin[0] + n.y * origin[1] + n.z * origin[2]] };
    }
    const grid = slicePanel.helperMesh;
    if (grid.visible) {
        grid.updateMatrixWorld();
        lines.push({ positions: worldSegments(grid, origin), color: SLICE_GRID_COLOR });
    }
    sliceParts = { origin, slice, lines };
    return sliceParts;
}

/** Vertex pairs of a three line-segments object, in world coordinates minus origin (an index is expanded). */
function worldSegments(object, origin) {
    const src = object.geometry.attributes.position.array;
    const index = object.geometry.index;
    const count = index ? index.count : src.length / 3;
    const out = new Float32Array(count * 3);
    const p = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
        const k = (index ? index.array[i] : i) * 3;
        p.set(src[k], src[k + 1], src[k + 2]).applyMatrix4(object.matrixWorld);
        out[i * 3] = p.x - origin[0];
        out[i * 3 + 1] = p.y - origin[1];
        out[i * 3 + 2] = p.z - origin[2];
    }
    return out;
}

// --- Opacity (main-view transparency, main.js's slider wiring); the slider is the source of truth ---
function createOpacityControl() {
    dom.opacitySlider = document.getElementById('opacity-slider');
    dom.opacityLabel = document.getElementById('opacity-label');
    dom.opacitySlider.addEventListener('input', () => {
        const pct = parseInt(dom.opacitySlider.value);
        dom.opacityLabel.textContent = pct + '%';
        if (store) store.setOpacity(pct / 100);
        requestRender();
    });
}

// --- GPU budget and zoom level sliders (main.js); the budget slider is the source of truth for the store's budget ---
function createLevelControls() {
    dom.gpuLabel = document.getElementById('gpu-budget-label');
    dom.gpuSlider.addEventListener('input', () => {
        const mb = parseInt(dom.gpuSlider.value);
        dom.gpuLabel.textContent = mb;
        if (store) store.maxGpuMB = mb;
    });
    dom.zoomSlider.addEventListener('input', () => {
        const z = parseInt(dom.zoomSlider.value);
        dom.zoomLabel.textContent = z;
        if (!store) return;
        store.forcedZoom = z;
        // Zoom level = a centred spatial zoom into the orange box at the new zoom: sync the overview's zoom first, then
        // focus the main view and the spatial filter on that box (as the initial load and overview clicks do).
        overviewPanel.currentZoom = z;
        syncOverviewRingMax();
        overviewPanel._updateOverlays();
        focusOverviewBox();
        requestRender();
    });
}

// --- Background choice (main.js): the frame's clear colour, remembered in localStorage ---
function srgbOf(hex) {
    return [((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255];
}

function createBackgroundControl() {
    dom.bgRadios = document.querySelectorAll('input[name="bg-color"]');
    for (const radio of dom.bgRadios) {
        radio.addEventListener('change', () => {
            if (radio.checked) setBackground(radio.value);
        });
    }
    // Restore the saved preference
    const savedBg = localStorage.getItem('mudm-bg');
    if (savedBg && BG_COLORS[savedBg]) setBackground(savedBg);
}

function setBackground(value) {
    background = srgbOf(BG_COLORS[value] ?? BG_COLORS.dark);
    localStorage.setItem('mudm-bg', value);
    for (const r of dom.bgRadios) r.checked = (r.value === value);
    requestRender();
}

// --- Screenshot (main.js's takeScreenshot; the composition is GpuScreenshot.js) ---
function createScreenshotControl() {
    document.getElementById('screenshot-btn').addEventListener('click', takeScreenshot);
}

function takeScreenshot() {
    if (!store) return;
    // A WebGPU canvas keeps its picture only until the current task ends: draw a fresh frame and copy it in this task.
    renderer.setFeatureState(store.featureTable);
    lastFrame = buildFrame();
    view.render(lastFrame);
    saveScreenshot(canvas, { pixelRatio: pixelScale, attributionEl: dom.attribution });
}

// --- Keyboard shortcuts (main.js) ---
function createKeyboard() {
    window.addEventListener('keydown', (e) => {
        // Ignore when typing in input/select elements
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;

        switch (e.key.toLowerCase()) {
            case 'r':
                resetCamera();
                break;
            case 'a':
                featureSelector._selectAllVisible();
                break;
            case 'escape':
                featureSelector._clearAll();
                dom.infoPanel.style.display = 'none';
                break;
            case 's':
                takeScreenshot();
                break;
            case 'f':
                focusSelected();
                break;
        }
    });
}

/** Focus: zoom to fit the boxes of the tiles holding the selected features (main.js's 'f'). */
function focusSelected() {
    if (!store?.root?.box3 || store.selectedFeatures.size === 0) return;
    const fitBox = new THREE.Box3();
    for (const name of store.selectedFeatures) {
        const feat = store.featureIndex[name];
        if (!feat) continue;
        for (const uris of Object.values(feat.tiles)) {
            for (const uri of uris) {
                const node = store.nodeByUri.get(uri);
                if (node?.box3) fitBox.union(node.box3);
            }
        }
    }
    if (fitBox.isEmpty()) return;
    const center = new THREE.Vector3();
    fitBox.getCenter(center);
    const size = new THREE.Vector3();
    fitBox.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);
    camera.position.set(
        center.x + maxDim * 0.6,
        center.y - maxDim * 0.6,
        center.z + maxDim * 0.5,
    );
    controls.target.copy(center);
    controls.update();
}

function setHover(featureName) {
    if (featureName === hoveredFeature) return;
    if (hoveredFeature) store.setFeatureHighlight(hoveredFeature, false);
    hoveredFeature = featureName;
    if (hoveredFeature) {
        store.setFeatureHighlight(hoveredFeature, true);
        canvas.style.cursor = 'pointer';
    } else {
        canvas.style.cursor = '';
    }
    requestRender();   // hover highlight changed → repaint (render-on-demand)
}

function makeStore(baseUrl) {
    return new GpuTileStore(baseUrl, {
        smooth: SMOOTH,
        loader: new GpuTileLoader({ versionSuffix }),
        sink: renderer,
        onUnsupported: (reason) => fallBackToWebgl(`this dataset has tiles the WebGPU viewer cannot draw (${reason})`),
        onTileLoaded: (record) => window._viewerBench.tileLoads.push(record),
    });
}

// --- Redraw triggers (a resize redraws through onResize) ---
function requestRender() { needsRender = true; }
function onViewChange() { viewChanged = true; needsRender = true; }

function watchForRedraws() {
    controls.addEventListener('change', onViewChange);
    // Sidebar and keyboard interactions change what is shown without moving the camera.
    for (const type of ['input', 'change', 'click', 'wheel', 'keydown']) document.addEventListener(type, requestRender, true);
}

// --- Resize: device pixels set by hand ---
function onResize() {
    const w = window.innerWidth - SIDEBAR_WIDTH - OVERVIEW_WIDTH;
    const h = window.innerHeight;
    // Cap the effective DPR at 1.5, as the WebGL viewer does.
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    pixelScale = dpr;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();

    view.resize(w * dpr, h * dpr);
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    canvas.style.left = SIDEBAR_WIDTH + 'px';

    const infoEl = document.getElementById('info-panel');
    if (infoEl) infoEl.style.right = (OVERVIEW_WIDTH + 12) + 'px';
    const attrEl = document.getElementById('attribution');
    if (attrEl) attrEl.style.right = (OVERVIEW_WIDTH + 12) + 'px';
    for (const id of ['stats', 'scale-bar']) {   // the legend is in the sidebar's Color by section
        const el = document.getElementById(id);
        if (el) el.style.left = (SIDEBAR_WIDTH + 12) + 'px';
    }
    overviewPanel.resize();
    requestRender();
}

// --- Render loop (render on demand) ---
function startLoop() {
    if (animating) return;
    animating = true;
    animate();
}

function animate() {
    requestAnimationFrame(animate);
    const moved = controls.update();   // true while inertial damping is settling
    const busy = store._pendingLoads > 0 || store._dirty;
    if (!(needsRender || moved || busy)) return;   // idle: skip the whole frame

    needsRender = false;
    store._dirty = false;

    store.update(camera);

    // Loading pill: outstanding = in-flight + queued tiles, after update() rebuilt this frame's wanted set;
    // a camera change re-baselines the burst.
    tileIndicator.update(tileCounter.setOutstanding(store._pendingLoads + store._loadQueue.length, viewChanged));
    viewChanged = false;

    renderer.setFeatureState(store.featureTable);
    lastFrame = buildFrame();
    view.render(lastFrame);
    const mainDraws = renderer.drawCalls;   // the panels' frames below set it again
    if (recolorStartedAt !== null) {
        // a colour change is on screen: from the store's recolour to the end of this frame's render (with its upload)
        window._viewerBench.lastRecolorMs = performance.now() - recolorStartedAt;
        recolorStartedAt = null;
    }

    // The overview panels follow the main view: the same tiles, visible slots and feature colours.
    if (overviewPanel.enabled) overviewPanel.render();

    // Scale bar and axis gizmo
    scaleBar.update(camera, controls);
    axisGizmo.render(camera);
    updateStats(mainDraws);
}

/** viewProj = projection × view × translation(origin), in double precision, then as float32. */
function buildFrame() {
    camera.updateMatrixWorld();
    const [ox, oy, oz] = store.origin;
    _viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
        .multiply(_originShift.makeTranslation(ox, oy, oz));
    _viewProjF32.set(_viewProj.elements);
    const { slice, lines } = sliceFrameParts(store.origin);
    return {
        viewProj: _viewProjF32,
        background,
        tiles: store.loadedTiles(),
        opacity: store.opacity,
        origin: store.origin,
        slice,
        lines,
    };
}

function updateStats(draws) {
    // FPS counted over rendered frames only, once a second; the draw count is this frame's main view's.
    frameCount++;
    const now = performance.now();
    if (now - lastTime >= 1000) {
        fps = Math.round(frameCount * 1000 / (now - lastTime));
        frameCount = 0;
        lastTime = now;
    }
    dom.statFPS.textContent = `${fps} · ${draws} draws`;
    dom.statLoaded.textContent = store.loadedCount;
    dom.statVisible.textContent = store.visibleCount;
    dom.statMemory.textContent = store.gpuMB;
    dom.zoomDist.textContent = store.zoomDistribution ? `LOD: ${store.zoomDistribution}` : '';
}

// --- Camera framing (from main.js) ---

/**
 * Frame the main camera so an arbitrary world-space box fills the view, centered, at the fixed oblique
 * angle of frameZoomRegion.
 */
function frameBox(box) {
    if (!box) return;
    const center = new THREE.Vector3(); box.getCenter(center);
    const size = new THREE.Vector3(); box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    camera.position.set(
        center.x + maxDim * 0.6,
        center.y - maxDim * 0.6,
        center.z + maxDim * 0.5,
    );
    camera.lookAt(center);
    controls.target.copy(center);
    controls.update();
}

/**
 * Frame the main camera on a centered region sized to a zoom level: the full volume scaled by
 * (2 * ring + 1) / 2^z.
 */
function frameZoomRegion(z) {
    const box = store.root?.box3;
    if (!box) return;
    const center = new THREE.Vector3(); box.getCenter(center);
    const size = new THREE.Vector3(); box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);
    const ring = parseInt(dom.ringSlider.value) || 0;
    const f = (2 * ring + 1) / Math.pow(2, Math.max(0, z));
    camera.position.set(
        center.x + maxDim * 0.6 * f,
        center.y - maxDim * 0.6 * f,
        center.z + maxDim * 0.5 * f,
    );
    camera.lookAt(center);
    controls.target.copy(center);
    controls.update();
}

/**
 * Focus the main view and the spatial filter on the overview's current selection box (the orange box), so the
 * loaded tiles land at the centre of the view: the one source of truth for the initial load and overview clicks.
 * Without a box (no overview bounds yet, or a flat root box): main.js's fallback, the centre of the tiles' root box
 * framed for the current zoom.
 */
function focusOverviewBox() {
    const ring = parseInt(dom.ringSlider.value) || 0;
    const box = overviewPanel.bounds ? overviewPanel._computeSelectionBox() : null;
    if (box) {
        store.setSpatialFilter(box.getCenter(new THREE.Vector3()), ring);
        frameBox(box);
    } else if (store.root?.box3) {
        const c = new THREE.Vector3();
        store.root.box3.getCenter(c);
        store.setSpatialFilter(c, ring);
        frameZoomRegion(store.forcedZoom);
    }
}

/** World box of what the dataset shows (the tiles' root box), or null (also before a dataset loaded). */
function sceneBounds() {
    const box = new THREE.Box3();
    if (store?.root?.box3) box.union(store.root.box3);
    return box.isEmpty() ? null : box;
}

function resetCamera() {
    const box = sceneBounds();
    if (!box) return;
    const size = new THREE.Vector3();
    box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);

    // Adapt clipping planes and zoom limits to the dataset's scale (nanometres to metres).
    camera.near = maxDim * 0.0001;
    camera.far = maxDim * 10;
    camera.updateProjectionMatrix();
    controls.minDistance = maxDim * 0.0005;

    // Scale bar reads real-world units from the descriptor (meters_per_unit); defaults to nm (EM).
    scaleBar.setMetersPerUnit(store.metersPerUnit ?? 1e-9);
    overviewPanel.metersPerUnit = store.metersPerUnit ?? 1e-9;  // overview scale bars too

    // Constrain loading to exactly the region the overview's orange box shows and frame the camera on it, from the
    // first frame (overviewPanel.setBounds runs before this).
    focusOverviewBox();

    slicePanel.updateBounds(box);
}

/** Open on a mid zoom level (for example z2 of a 0-4 pyramid), as the WebGL viewer does. */
function syncZoomSlider() {
    dom.zoomSlider.max = store.maxZoom;
    const mid = Math.round(store.maxZoom / 2);
    dom.zoomSlider.value = mid;
    dom.zoomLabel.textContent = mid;
    store.forcedZoom = mid;
    overviewPanel.currentZoom = mid;   // keep the overview selection box in sync
}

/** The ring slider's maximum: at most 2, and no more neighbours than the finest zoom has tiles. */
function syncOverviewRingMax() {
    const maxRing = Math.min(2, Math.pow(2, store.maxZoom) - 1);
    dom.ringSlider.max = maxRing;
    if (parseInt(dom.ringSlider.value) > maxRing) {
        dom.ringSlider.value = maxRing;
        dom.ringLabel.textContent = maxRing;
        overviewPanel.setRing(maxRing);
    }
}

/**
 * Fill the overview: its posters when the dataset has them (otherwise the panels draw the main view's tiles). A dataset
 * without tiles has nothing to place there in this viewer (the WebGL viewer grids the overview on its volumes, and
 * datasets with volumes open there): the overview forgets the previous dataset's bounds, crosshair, box and posters.
 */
function loadOverview() {
    if (store.root) return overviewPanel.loadTiles().then(requestRender);
    overviewPanel.clearDataset();
    requestRender();
    return Promise.resolve();
}

// --- Dataset loading (main.js init() and loadPyramid()) ---

/** The pyramid's descriptor, tried under the names boot.js tries; null when none loads. */
async function fetchDescriptor(pyramid) {
    for (const name of descriptorNames(pyramid)) {
        try {
            const resp = await fetch(`/tiles/${pyramid.id}/${name}`);
            if (resp.ok) return await resp.json();
        } catch (_) {
            // unreadable: try the next name
        }
    }
    return null;
}

/** features.json of a dataset, parsed once and shared; a dataset without one is an empty collection. */
async function fetchFeatures(baseUrl) {
    const resp = await fetch(`${baseUrl}features.json`);
    return resp.ok ? await resp.json() : { type: 'FeatureCollection', features: [] };
}

/** What follows the store's (re)initialisation; the load's `step` stops it after the feature list if a newer one began. */
async function showDataset(featuresData, baseUrl, step) {
    showSectionsFor(!!store.root);
    const idFieldsArr = store.idFields ? [...store.idFields] : [];
    const { schema, facetStore } = facetContext(store);
    await step(featureSelector.init(featuresData, idFieldsArr, schema, facetStore));
    syncZoomSlider();
    // Set up the overview (bounds + crosshair snapped to the mid-zoom tile centre) before framing, so resetCamera
    // centres the main view on the overview's selection box.
    overviewPanel.setFeatureIndex(store.featureIndex);
    const overviewBounds = store.root?.box3;
    if (overviewBounds) overviewPanel.setBounds(overviewBounds, store.maxZoom, baseUrl);
    syncOverviewRingMax();
    resetCamera();
    // Opt-in (?select=all): after resetCamera so the spatial filter exists first.
    if (VIEW_PARAMS.get('select') === 'all') featureSelector.selectAllVisible();
    updateAttribution();
    loadOverview();   // repaints once the overview content arrives (render on demand)
    overviewPanel.setSelectedFeatures(featureSelector.selected);
    // Color by: this dataset's attributes in the dropdown, the features in their own colours
    colorBy.populate(store.featureIndex, store.idFields);
    colorBy.reset();
    requestRender();
}

/**
 * Show a dataset: the first at start (probe false: boot.js chose this viewer), then each dropdown choice. Loads overlap
 * (the dropdown is not blocked), so each is a switchQueue request: only the newest navigates or shows, its store change
 * runs alone, and its loading text stays until it is shown. Draco tiles or volumes (needsOldViewer) open the WebGL viewer.
 */
function loadDataset(pyramid, probe = true) {
    dom.loading.style.display = '';
    dom.loading.textContent = `Loading ${pyramid.label}...`;
    return switchQueue.request(async ({ step, exclusive }) => {
        if (probe && needsOldViewer(await step(fetchDescriptor(pyramid))) !== null) {
            leaving = true;   // the page is being left: a lost device is no reason to switch viewers
            location.assign(datasetUrl(location.href, pyramid.id));
            return;
        }
        const baseUrl = `/tiles/${pyramid.id}/`;
        const featuresData = await step(fetchFeatures(baseUrl));
        const shown = await exclusive(async () => {
            // The facet columns (keyed by URL), the hovered name and the property card belong to the dataset being left.
            colorBy.clearCache();
            setHover(null);
            dom.infoPanel.style.display = 'none';
            if (store) {
                await step(store.switchPyramid(baseUrl, featuresData, pyramid.tilejson));
            } else {
                store = makeStore(baseUrl);
                store.setOpacity(parseInt(dom.opacitySlider.value) / 100);   // the slider may have moved before the store existed
                await step(store.init(featuresData, pyramid.tilejson));
            }
            store.maxGpuMB = parseInt(dom.gpuSlider.value);   // the GPU-budget slider is the single source of truth
            // The descriptor the store loaded decides too (the first load has no probe; a probe that could not read the
            // descriptor lets the dataset through): if it needs the old viewer, open that dataset there, renderer forced.
            // The first load replaces this page (Back would only come here again); a dropdown choice adds a page.
            if (needsOldViewer(store.descriptor) !== null) {
                leaving = true;
                const url = oldViewerUrl(location.href, pyramid.id);
                if (probe) location.assign(url);
                else location.replace(url);
                return false;
            }
            await showDataset(featuresData, baseUrl, step);
            return true;
        });
        if (!shown) return;
        dom.loading.style.display = 'none';
        startLoop();
        console.log(`Showing "${pyramid.id}": ${Object.keys(store.featureIndex).length} features`);
    });
}

async function init() {
    try {
        // boot.js chooses this viewer only when the manifest names a dataset.
        const defaultPyramid = await pyramidSelector.init('/tiles/pyramids.json');
        if (!defaultPyramid) throw new Error('/tiles/pyramids.json lists no dataset');
        // The first dataset loads like a dropdown choice: a choice made meanwhile wins.
        await loadDataset(defaultPyramid, false);
    } catch (err) {
        dom.loading.textContent = `Error: ${err.message}`;
        console.error('Init failed:', err);
    }
}
