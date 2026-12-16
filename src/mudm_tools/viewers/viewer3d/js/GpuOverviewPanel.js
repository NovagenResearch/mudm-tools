// Overview panels of the WebGPU viewer: two orthographic views of the dataset beside the main view, with the
// crosshair-based tile selection of OverviewPanel.js (the WebGL viewer's panels, which stay as they are). The
// selection maths, crosshair, ring, click-to-move, wheel zoom, labels, scale bars and axis indicators are that
// module's, unchanged.
//
// Each panel canvas is a GpuView of the shared renderer: no device or context of its own, no copy of the data.
// What a panel draws:
// - with posters (<baseUrl>overview/overview.json, as OverviewPanel.loadPosters): its plane's image as one frame
//   quad spanning the bounds, and no tiles;
// - without: the main view's loaded tiles (getTiles(); their visible slots are the main view's), opaque and not
//   cut by the slice plane, as the old panels draw their own geometry;
// - and always the crosshair and the selection box, as frame lines on top of everything.
// Panels are drawn by render(), which the page's render loop calls after each main-view frame; there is no
// picking in the panels.
//
// Z-up coordinate system (matching MicroJSON world coords).
import * as THREE from 'three';

// "Nice" lengths in METERS, 1 nm … 50 m (decade × {1,2,5}) — matches ScaleBar.js.
const NICE_M = [];
for (let e = -9; e <= 1; e++) for (const m of [1, 2, 5]) NICE_M.push(m * Math.pow(10, e));

function _nn(v) {
    const r = Math.round(v * 10) / 10;
    return (r % 1 === 0) ? r.toFixed(0) : r.toFixed(1);
}

// Format a length in METERS to a human-readable string (nm/µm/mm/cm/m).
function formatDistance(m) {
    if (m >= 1) return _nn(m) + ' m';
    if (m >= 1e-2) return _nn(m * 1e2) + ' cm';
    if (m >= 1e-3) return _nn(m * 1e3) + ' mm';
    if (m >= 1e-6) return _nn(m * 1e6) + ' µm';
    return _nn(m * 1e9) + ' nm';
}

/** Axis configuration per projection plane. */
const AXIS_CFG = {
    xy: { hAxis: 'x', vAxis: 'y', camDir: [0, 0,  1], up: [0, 1, 0], label: 'XY' },
    xz: { hAxis: 'x', vAxis: 'z', camDir: [0, -1, 0], up: [0, 0, 1], label: 'XZ' },
    yz: { hAxis: 'y', vAxis: 'z', camDir: [1, 0,  0], up: [0, 0, 1], label: 'YZ' },
};

/** Supported axis pair presets. */
const AXIS_PAIRS = {
    'xy-xz': ['xy', 'xz'],
    'xy-yz': ['xy', 'yz'],
    'xz-yz': ['xz', 'yz'],
};

const BACKGROUND = [0x12 / 255, 0x12 / 255, 0x1f / 255];          // the old panels' scene background, sRGB
const CROSSHAIR_COLOR = [0x6f / 255, 0xdf / 255, 0xaf / 255, 1];
const BOX_COLOR = [0xff / 255, 0xaa / 255, 0x44 / 255, 1];

/** xyz of each point, one flat list. */
const flat = (points) => points.flatMap((p) => [p.x, p.y, p.z]);

export class GpuOverviewPanel {
    /**
     * @param {Object} opts
     * @param {function(THREE.Vector3, number, THREE.Box3|null): void} opts.onSelectionChange
     *   Fired when the crosshair moves or the ring changes, with the selection box's centre, the ring and the box.
     * @param {GpuRenderer} opts.renderer  the main view's renderer (the panels' views share its device and tiles)
     * @param {function(): Array|null} opts.getTiles  the main view's loaded tiles (store nodes)
     * @param {function(): number[]} opts.getOrigin  the dataset origin the tiles are placed against
     */
    constructor({ onSelectionChange, renderer, getTiles, getOrigin }) {
        this.onSelectionChange = onSelectionChange || (() => {});
        this.renderer = renderer;
        this.getTiles = getTiles || (() => null);
        this.getOrigin = getOrigin || (() => [0, 0, 0]);

        // World bounds + zoom metadata
        this.bounds = null;       // THREE.Box3
        this.maxZoom = 3;
        this.baseUrl = '';
        // World-unit → meters (from tilejson3d meters_per_unit; set by the page). nm default.
        this.metersPerUnit = 1e-9;

        // Crosshair world position (center of selection)
        this.crosshairPos = new THREE.Vector3();

        // Zoom factor for orthographic cameras (world-units visible)
        this.zoomFactor = 1.0;

        // Current zoom level (set by the page from the tile store's zoom)
        this.currentZoom = 0;

        // Ring (0, 1, or 2 neighbor tiles around center)
        this._ring = 0;

        // Axis pair
        this._axisPair = 'xy-xz';

        // Feature visibility (kept for the old interface; the panels draw the main view's visible slots)
        this._selectedFeatures = new Set();
        this._featureIndex = {};

        // DOM and per-panel objects (made in initDOM)
        this._views = [null, null];
        this._cameras = [null, null];
        this._canvases = [null, null];
        this._labels = [null, null];
        this._scaleBars = [null, null];
        this._axisCanvases = [null, null];

        // Per panel: the overlays in world coordinates, [{ points: number[] (xyz pairs), color }], crosshair lines
        // first, then the selection box (made by _updateOverlays).
        this._overlays = [[], []];

        // Static projection posters: plane ('xy'|'xz'|'yz') → GPUTexture; per panel the quad { texture, corners
        // (world xyz of the four corners) } of its plane, or null.
        this._postersAvailable = false;
        this._postersLoading = false;   // a poster load is under way: the panels draw no tiles meanwhile
        this._posterTex = {};
        this._posterQuads = [null, null];
        this._posterGeneration = 0;     // bumped by _clearTiles: a load from before it throws its textures away

        // Overlays and quads relative to the frame origin, remade when either changes (frame arrays stay the same
        // objects otherwise, so the views do not rewrite their buffers).
        this._version = 0;
        this._relative = null;
        this._viewProj = [new Float32Array(16), new Float32Array(16)];
        this._m = new THREE.Matrix4();
        this._shift = new THREE.Matrix4();
    }

    // ---------------------------------------------------------------
    // Public API
    // ---------------------------------------------------------------

    /**
     * Bind to the DOM canvas/label elements; one renderer view and one orthographic camera per panel.
     */
    initDOM() {
        this._canvases[0] = document.getElementById('overview-canvas-0');
        this._canvases[1] = document.getElementById('overview-canvas-1');
        this._labels[0] = document.getElementById('overview-label-0');
        this._labels[1] = document.getElementById('overview-label-1');

        for (let i = 0; i < 2; i++) {
            // Device pixels are set by hand in resize(), as the old panels do.
            this._views[i] = this.renderer.createView(this._canvases[i]);
        }

        // Cameras (placeholder frustum — updated in _updateCameras), WebGPU clip space (depth 0..1)
        for (let i = 0; i < 2; i++) {
            const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, -1e7, 1e7);
            cam.coordinateSystem = THREE.WebGPUCoordinateSystem;
            cam.updateProjectionMatrix();
            this._cameras[i] = cam;
        }

        // Scale bar elements
        for (let i = 0; i < 2; i++) {
            this._scaleBars[i] = document.getElementById(`overview-scale-${i}`);
        }

        // Axis indicator canvases
        for (let i = 0; i < 2; i++) {
            const container = document.getElementById(`overview-axis-${i}`);
            if (container) {
                this._axisCanvases[i] = container.querySelector('canvas');
            }
        }
        this._drawAxisIndicators();

        // Event listeners
        for (let i = 0; i < 2; i++) {
            this._canvases[i].addEventListener('click', (e) => this._onClick(i, e));
            this._canvases[i].addEventListener('wheel', (e) => this._onWheel(e), { passive: false });
        }
    }

    /**
     * Set world bounds, max zoom, and base URL. Reset crosshair to center.
     * @param {THREE.Box3} box3
     * @param {number} maxZoom
     * @param {string} baseUrl - e.g. '/tiles/2020-11-26/'
     */
    setBounds(box3, maxZoom, baseUrl) {
        this.bounds = box3.clone();
        this.maxZoom = maxZoom;
        this.baseUrl = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';

        // Center crosshair and snap to tile center
        this.bounds.getCenter(this.crosshairPos);
        this._snapToTileCenter();

        // Default zoom factor: show entire bounds
        const size = new THREE.Vector3();
        this.bounds.getSize(size);
        this.zoomFactor = Math.max(size.x, size.y, size.z) * 0.6;

        this._updateCameras();
        this._updateOverlays();
    }

    /**
     * Set the axis pair preset.
     * @param {'xy-xz' | 'xy-yz' | 'xz-yz'} pair
     */
    setAxisPair(pair) {
        if (!AXIS_PAIRS[pair]) return;
        this._axisPair = pair;
        this._updateLabels();
        this._updateCameras();
        this._updateOverlays();
        this._buildPosterQuads();   // no-op unless posters are loaded
    }

    /**
     * Set the neighbor ring (0, 1, or 2).
     * @param {number} ring
     */
    setRing(ring) {
        this._ring = Math.max(0, Math.min(2, ring));
        this._updateOverlays();
        this._fireSelectionChange();
    }

    /**
     * Set visible features (kept for the old interface: the panels show the main view's visible slots).
     * @param {Set<string>} names
     */
    setSelectedFeatures(names) {
        this._selectedFeatures = new Set(names);
    }

    /**
     * Set feature index metadata.
     * @param {Object} featureIndex - name -> {color, acronym, ...}
     */
    setFeatureIndex(featureIndex) {
        this._featureIndex = featureIndex || {};
    }

    /**
     * Populate the overview: the static projection posters when the dataset has them. Without posters there is
     * nothing to load: the panels draw the main view's loaded tiles.
     */
    async loadTiles() {
        if (!this.baseUrl) return;

        // Clear the previous posters
        this._clearTiles();

        const ok = await this.loadPosters();
        if (ok) console.log('[GpuOverviewPanel] Using static projection posters');
    }

    /**
     * Try to load static projection posters from <baseUrl>overview/overview.json.
     * Returns true if at least one plane poster loaded (then quads are built).
     */
    async loadPosters() {
        const generation = this._posterGeneration;
        this._postersLoading = true;
        try {
            const res = await fetch(this.baseUrl + 'overview/overview.json');
            if (!res.ok) return false;
            const meta = await res.json();
            const planes = meta.planes || {};
            const made = {};
            await Promise.all(Object.entries(planes).map(async ([plane, fname]) => {
                try {
                    made[plane] = await this._loadPoster(this.baseUrl + 'overview/' + fname);
                } catch (_) {
                    // missing/failed plane -> skip
                }
            }));
            if (generation !== this._posterGeneration) {
                // The dataset changed while these loaded: they are not shown.
                for (const tex of Object.values(made)) tex.destroy();
                return false;
            }
            for (const tex of Object.values(this._posterTex)) tex.destroy();
            this._posterTex = made;
            this._postersAvailable = Object.keys(this._posterTex).length > 0;
            // The quads drew the textures just destroyed: none until the new ones are built (no poster, no quad).
            this._posterQuads = [null, null];
            this._version++;
            if (this._postersAvailable) this._buildPosterQuads();
            return this._postersAvailable;
        } catch (e) {
            return false;
        } finally {
            if (generation === this._posterGeneration) this._postersLoading = false;
        }
    }

    // One poster image as a texture of the renderer (fetch + createImageBitmap, decoded as three's TextureLoader
    // uploads it: not premultiplied, browser colour conversion); scaled down only if the device cannot hold it.
    async _loadPoster(url) {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
        let bitmap = await createImageBitmap(await res.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'default' });
        const max = this.renderer.maxTextureSize;
        if (bitmap.width > max || bitmap.height > max) {
            const k = max / Math.max(bitmap.width, bitmap.height);
            const big = bitmap;
            bitmap = await createImageBitmap(big, { resizeWidth: Math.max(1, Math.floor(big.width * k)),
                resizeHeight: Math.max(1, Math.floor(big.height * k)), resizeQuality: 'high', premultiplyAlpha: 'none' });
            big.close();
        }
        try {
            return this.renderer.createTexture(bitmap);
        } finally {
            bitmap.close();
        }
    }

    /**
     * (Re)build the two poster quads for the current axis pair: each panel shows its plane's poster, if any.
     */
    _buildPosterQuads() {
        if (!this._postersAvailable || !this.bounds) return;
        const axes = AXIS_PAIRS[this._axisPair];
        if (!axes) return;
        for (let i = 0; i < 2; i++) {
            const tex = this._posterTex[axes[i]];
            this._posterQuads[i] = tex ? this._planeQuad(axes[i], tex) : null;
        }
        this._version++;
    }

    /**
     * The world-space quad spanning the bounds in `plane`, textured with `texture`: { texture, corners } with the
     * corners (h0,v0), (h1,v0), (h1,v1), (h0,v1) at the middle of the third axis. Drawn with the image's bottom-left
     * at (hMin, vMin) and its top row along vMax, which aligns the poster (rendered top=vMax, left=hMin) to each panel
     * camera (right=+hAxis, up=+vAxis).
     */
    _planeQuad(plane, texture) {
        const cfg = AXIS_CFG[plane];
        const lim = {
            x: [this.bounds.min.x, this.bounds.max.x],
            y: [this.bounds.min.y, this.bounds.max.y],
            z: [this.bounds.min.z, this.bounds.max.z],
        };
        const h = cfg.hAxis, v = cfg.vAxis;
        const third = ['x', 'y', 'z'].find(a => a !== h && a !== v);
        const mid = (lim[third][0] + lim[third][1]) / 2;
        const corner = (hv, vv) => {
            const p = { x: 0, y: 0, z: 0 };
            p[h] = hv; p[v] = vv; p[third] = mid;
            return [p.x, p.y, p.z];
        };
        const [h0, h1] = lim[h], [v0, v1] = lim[v];
        return { texture, corners: [...corner(h0, v0), ...corner(h1, v0), ...corner(h1, v1), ...corner(h0, v1)] };
    }

    /**
     * Render both panels. Called by the page after each main-view frame.
     */
    render() {
        const origin = this.getOrigin() || [0, 0, 0];
        const rel = this._relativeTo(origin);
        // Tiles only once the dataset is known to have no posters (none while they load).
        const tiles = this.bounds && !this._postersAvailable && !this._postersLoading ? this.getTiles() : null;
        for (let i = 0; i < 2; i++) {
            const view = this._views[i];
            const cam = this._cameras[i];
            if (!view || !cam) continue;
            view.render({
                viewProj: this._viewProjOf(i, origin),
                background: BACKGROUND,
                tiles,
                opacity: 1,
                origin,
                slice: null,
                lines: rel.lines[i],
                quads: rel.quads[i],
            });
            this._updateScaleBar(i);
        }
    }

    // projection × view × translation(origin) of panel i's camera, in double precision, then as float32.
    _viewProjOf(i, origin) {
        const cam = this._cameras[i];
        cam.updateMatrixWorld();
        this._m.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)
            .multiply(this._shift.makeTranslation(origin[0], origin[1], origin[2]));
        this._viewProj[i].set(this._m.elements);
        return this._viewProj[i];
    }

    // The frame's lines and quads of both panels relative to `origin`, kept until the overlays, the quads or the
    // origin change.
    _relativeTo(origin) {
        const r = this._relative;
        if (r && r.version === this._version && r.origin.every((v, k) => v === origin[k])) return r;
        const shift = (points) => {
            const out = new Float32Array(points.length);
            for (let k = 0; k < points.length; k++) out[k] = points[k] - origin[k % 3];
            return out;
        };
        this._relative = {
            version: this._version,
            origin: [origin[0], origin[1], origin[2]],
            lines: this._overlays.map(list => list.map(e => ({ positions: shift(e.points), color: e.color, depthTest: false }))),
            quads: this._posterQuads.map(q => (q ? [{ texture: q.texture, corners: shift(q.corners) }] : [])),
        };
        return this._relative;
    }

    /**
     * Size each panel's view to its canvas's CSS size × devicePixelRatio (a zero-sized panel is left as it is) and
     * update the cameras.
     */
    resize() {
        const dpr = window.devicePixelRatio || 1;
        for (let i = 0; i < 2; i++) {
            const canvas = this._canvases[i];
            if (!canvas || !this._views[i]) continue;
            const rect = canvas.getBoundingClientRect();
            const w = Math.floor(rect.width);
            const h = Math.floor(rect.height);
            if (w === 0 || h === 0) continue;
            this._views[i].resize(w * dpr, h * dpr);
        }
        this._updateCameras();
    }

    /**
     * Fire the selection change callback with the selection box's true 3D center + ring + the box itself (the box
     * centre, not the raw crosshair: at the volume edge the box is clamped).
     */
    _fireSelectionChange() {
        const box = this._computeSelectionBox();
        const center = box ? box.getCenter(new THREE.Vector3()) : this.crosshairPos.clone();
        this.onSelectionChange(center, this._ring, box);
    }

    // ---------------------------------------------------------------
    // Camera + overlay updates
    // ---------------------------------------------------------------

    /**
     * Reconfigure both orthographic cameras based on axis pair, crosshair
     * position, and zoom factor.
     */
    _updateCameras() {
        if (!this.bounds) return;
        const axes = AXIS_PAIRS[this._axisPair];
        if (!axes) return;

        for (let i = 0; i < 2; i++) {
            const cfg = AXIS_CFG[axes[i]];
            const cam = this._cameras[i];
            const canvas = this._canvases[i];
            if (!cam || !canvas) continue;

            const rect = canvas.getBoundingClientRect();
            const aspect = rect.width / (rect.height || 1);

            const halfH = this.zoomFactor;
            const halfW = halfH * aspect;

            cam.left = -halfW;
            cam.right = halfW;
            cam.top = halfH;
            cam.bottom = -halfH;
            cam.updateProjectionMatrix();

            // Position camera along projection direction, centered on crosshair
            const cp = this.crosshairPos;
            cam.position.set(
                cp.x + cfg.camDir[0] * 1e6,
                cp.y + cfg.camDir[1] * 1e6,
                cp.z + cfg.camDir[2] * 1e6,
            );
            cam.up.set(cfg.up[0], cfg.up[1], cfg.up[2]);
            cam.lookAt(cp.x, cp.y, cp.z);
            cam.updateMatrixWorld();   // a click maps through it before the next frame
        }
    }

    /**
     * Rebuild crosshair + selection box lines for both panels.
     */
    _updateOverlays() {
        if (!this.bounds) return;
        const axes = AXIS_PAIRS[this._axisPair];
        if (!axes) return;

        const size = new THREE.Vector3();
        this.bounds.getSize(size);
        const extent = Math.max(size.x, size.y, size.z) * 2;
        const selBox = this._computeSelectionBox();

        for (let i = 0; i < 2; i++) {
            const cfg = AXIS_CFG[axes[i]];
            const cp = this.crosshairPos;
            const list = [
                // Crosshair lines: horizontal (along hAxis), vertical (along vAxis)
                { points: flat(this._crosshairLine(cfg, cp, cfg.hAxis, extent)), color: CROSSHAIR_COLOR },
                { points: flat(this._crosshairLine(cfg, cp, cfg.vAxis, extent)), color: CROSSHAIR_COLOR },
            ];
            // Selection box, over the crosshair
            if (selBox) list.push({ points: flat(this._selectionBoxPoints(cfg, selBox)), color: BOX_COLOR });
            this._overlays[i] = list;
        }
        this._version++;
    }

    /**
     * Create two points for a crosshair line through the crosshair position
     * along the specified axis.
     */
    _crosshairLine(cfg, center, axis, extent) {
        const p1 = center.clone();
        const p2 = center.clone();
        p1[axis] -= extent;
        p2[axis] += extent;
        return [p1, p2];
    }

    /**
     * Compute the 3D selection box in world coordinates based on
     * currentZoom, ring, and crosshairPos.
     * @returns {THREE.Box3|null}
     */
    _computeSelectionBox() {
        if (!this.bounds) return null;
        const z = this.currentZoom;
        const ring = this._ring;
        const n = Math.pow(2, z);

        const min = this.bounds.min;
        const max = this.bounds.max;
        const rangeX = max.x - min.x;
        const rangeY = max.y - min.y;
        const rangeZ = max.z - min.z;

        if (rangeX <= 0 || rangeY <= 0 || rangeZ <= 0) return null;

        // Center tile indices
        const tx = Math.min(Math.max(Math.floor((this.crosshairPos.x - min.x) / rangeX * n), 0), n - 1);
        const ty = Math.min(Math.max(Math.floor((this.crosshairPos.y - min.y) / rangeY * n), 0), n - 1);
        const td = Math.min(Math.max(Math.floor((this.crosshairPos.z - min.z) / rangeZ * n), 0), n - 1);

        // Selection tile range (clamped)
        const x0 = Math.max(tx - ring, 0);
        const x1 = Math.min(tx + ring + 1, n);
        const y0 = Math.max(ty - ring, 0);
        const y1 = Math.min(ty + ring + 1, n);
        const d0 = Math.max(td - ring, 0);
        const d1 = Math.min(td + ring + 1, n);

        // Convert tile range back to world coordinates
        const selBox = new THREE.Box3(
            new THREE.Vector3(
                min.x + (x0 / n) * rangeX,
                min.y + (y0 / n) * rangeY,
                min.z + (d0 / n) * rangeZ,
            ),
            new THREE.Vector3(
                min.x + (x1 / n) * rangeX,
                min.y + (y1 / n) * rangeY,
                min.z + (d1 / n) * rangeZ,
            ),
        );
        return selBox;
    }

    /**
     * Points (pairs) of the 2D footprint of the selection box as seen from the panel's projection axis.
     */
    _selectionBoxPoints(cfg, box) {
        const h = cfg.hAxis;
        const v = cfg.vAxis;

        // Get the 2D rectangle extents
        const hMin = box.min[h];
        const hMax = box.max[h];
        const vMin = box.min[v];
        const vMax = box.max[v];

        // 4 edges as segments, placed at the crosshair's depth on the third axis (the one not visible in this panel).
        const makePoint = (hVal, vVal) => {
            const p = this.crosshairPos.clone();
            p[h] = hVal;
            p[v] = vVal;
            return p;
        };

        const tl = makePoint(hMin, vMax);
        const tr = makePoint(hMax, vMax);
        const br = makePoint(hMax, vMin);
        const bl = makePoint(hMin, vMin);

        return [
            tl, tr,  // top
            tr, br,  // right
            br, bl,  // bottom
            bl, tl,  // left
        ];
    }

    // ---------------------------------------------------------------
    // Labels
    // ---------------------------------------------------------------

    /**
     * Update the scale bar for an overview panel based on its orthographic camera.
     */
    _updateScaleBar(panelIdx) {
        const el = this._scaleBars[panelIdx];
        if (!el) return;
        const cam = this._cameras[panelIdx];
        const canvas = this._canvases[panelIdx];
        if (!cam || !canvas) return;

        const rect = canvas.getBoundingClientRect();
        const widthPx = rect.width;
        if (widthPx === 0) return;

        // World units visible across the canvas width → real meters per pixel.
        const worldWidth = cam.right - cam.left;
        const metersPerPx = (worldWidth / widthPx) * this.metersPerUnit;
        const targetMeters = metersPerPx * 100;  // ~100 px target bar

        // Largest "nice" length (meters) that fits the target pixel width.
        let best = NICE_M[0];
        for (const n of NICE_M) {
            if (n <= targetMeters) best = n;
            else break;
        }

        const barPx = best / metersPerPx;
        el.querySelector('.scale-bar-line').style.width = barPx + 'px';
        el.querySelector('.scale-bar-label').textContent = formatDistance(best);
    }

    _updateLabels() {
        const axes = AXIS_PAIRS[this._axisPair];
        if (!axes) return;
        for (let i = 0; i < 2; i++) {
            if (this._labels[i]) {
                this._labels[i].textContent = AXIS_CFG[axes[i]].label;
            }
        }
        this._drawAxisIndicators();
    }

    /**
     * Draw small axis direction indicators on each overview panel.
     * Shows colored arrows for the horizontal and vertical axes.
     */
    _drawAxisIndicators() {
        const axes = AXIS_PAIRS[this._axisPair];
        if (!axes) return;

        const COLORS = { x: '#e74c3c', y: '#2ecc71', z: '#3498db' };

        for (let i = 0; i < 2; i++) {
            const canvas = this._axisCanvases[i];
            if (!canvas) continue;

            const ctx = canvas.getContext('2d');
            const w = canvas.width;
            const h = canvas.height;
            ctx.clearRect(0, 0, w, h);

            const cfg = AXIS_CFG[axes[i]];
            const cx = 30;
            const cy = 30;
            const len = 20;

            // Horizontal axis arrow (right)
            const hColor = COLORS[cfg.hAxis];
            ctx.strokeStyle = hColor;
            ctx.fillStyle = hColor;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(cx + len, cy);
            ctx.stroke();
            // Arrowhead
            ctx.beginPath();
            ctx.moveTo(cx + len + 4, cy);
            ctx.lineTo(cx + len - 2, cy - 3);
            ctx.lineTo(cx + len - 2, cy + 3);
            ctx.fill();
            // Label
            ctx.font = 'bold 10px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(cfg.hAxis.toUpperCase(), cx + len + 2, cy - 6);

            // Vertical axis arrow (up)
            const vColor = COLORS[cfg.vAxis];
            ctx.strokeStyle = vColor;
            ctx.fillStyle = vColor;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(cx, cy - len);
            ctx.stroke();
            // Arrowhead
            ctx.beginPath();
            ctx.moveTo(cx, cy - len - 4);
            ctx.lineTo(cx - 3, cy - len + 2);
            ctx.lineTo(cx + 3, cy - len + 2);
            ctx.fill();
            // Label
            ctx.textAlign = 'center';
            ctx.fillText(cfg.vAxis.toUpperCase(), cx + 8, cy - len - 2);

            // Origin dot
            ctx.fillStyle = '#aaa';
            ctx.beginPath();
            ctx.arc(cx, cy, 2, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    // ---------------------------------------------------------------
    // Event handlers
    // ---------------------------------------------------------------

    /**
     * Click in a panel: map pixel -> NDC -> world coords, snap to tile
     * center, and update the two visible axes of crosshairPos.
     */
    _onClick(panelIdx, event) {
        const canvas = this._canvases[panelIdx];
        const rect = canvas.getBoundingClientRect();
        const cam = this._cameras[panelIdx];

        // Pixel to NDC [-1, 1]
        const ndcX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        const ndcY = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        // NDC to world using the orthographic camera's inverse projection
        const worldPos = new THREE.Vector3(ndcX, ndcY, 0).unproject(cam);

        // Determine which axes this panel controls
        const axes = AXIS_PAIRS[this._axisPair];
        const cfg = AXIS_CFG[axes[panelIdx]];

        // Update only the two visible axes
        this.crosshairPos[cfg.hAxis] = worldPos[cfg.hAxis];
        this.crosshairPos[cfg.vAxis] = worldPos[cfg.vAxis];

        // Snap crosshair to tile center so camera targets the tile middle
        this._snapToTileCenter();

        this._updateCameras();
        this._updateOverlays();
        this._fireSelectionChange();
    }

    /**
     * Snap crosshairPos to the center of the tile cell it falls in.
     */
    _snapToTileCenter() {
        if (!this.bounds) return;
        const n = Math.pow(2, this.currentZoom);
        const min = this.bounds.min;
        const max = this.bounds.max;

        for (const axis of ['x', 'y', 'z']) {
            const range = max[axis] - min[axis];
            if (range <= 0) continue;
            const t = Math.min(Math.max(
                Math.floor((this.crosshairPos[axis] - min[axis]) / range * n),
                0), n - 1);
            this.crosshairPos[axis] = min[axis] + (t + 0.5) / n * range;
        }
    }

    /**
     * Mouse wheel on either canvas: adjust shared zoom factor.
     */
    _onWheel(event) {
        event.preventDefault();
        const delta = event.deltaY > 0 ? 1.1 : 0.9;
        this.zoomFactor = Math.max(0.5, Math.min(50 * this._getMaxExtent(), this.zoomFactor * delta));
        this._updateCameras();
    }

    _getMaxExtent() {
        if (!this.bounds) return 1;
        const size = new THREE.Vector3();
        this.bounds.getSize(size);
        return Math.max(size.x, size.y, size.z);
    }

    // ---------------------------------------------------------------
    // Posters
    // ---------------------------------------------------------------

    /**
     * Forget the dataset (one this viewer shows no tiles of): no bounds, base URL, crosshair, selection box or posters,
     * so the panels draw their background only and loadTiles() loads nothing until the next setBounds().
     */
    clearDataset() {
        this._clearTiles();
        this.bounds = null;
        this.baseUrl = '';
        this.crosshairPos.set(0, 0, 0);
        this._overlays = [[], []];
        this._version++;
    }

    /**
     * Drop the dataset's posters: their textures are destroyed, a poster load still under way will throw its own away.
     */
    _clearTiles() {
        this._posterGeneration++;
        this._postersLoading = false;
        for (const tex of Object.values(this._posterTex)) tex.destroy();
        this._posterTex = {};
        this._postersAvailable = false;
        this._posterQuads = [null, null];
        this._version++;
    }
}
