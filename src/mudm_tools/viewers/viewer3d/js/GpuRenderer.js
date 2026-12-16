// WebGPU renderer of the new viewer. It owns the device, the tile pages on the GPU (it is the tile store's
// sink: addTile / removeTile), the feature-state buffer, the pipelines and the render bundles of each page.
// A GpuView draws one canvas; every view shares the bundles, so all views use the same colour format, depth
// format and sample count, and the per-view values live in one uniform buffer rewritten before each submit.
//
// A page handle (one per payload page, see GpuTileWorker.js for the payload) holds GPU objects and its bundle
// cache only, never the payload's ArrayBuffers. The cache sits on the handle itself and keeps one bundle per
// pass (PASSES): 'opaque' (opacity 1), 'lines-points', 'blend-back' and 'blend-front' (opacity below 1) and
// 'pick'. Each is built when a frame or a pick first needs it and again when the store's `visibleVersion` of
// that page (or the shared bind group) changed since, so moving the opacity slider between values below 1
// reuses the bundles. A bundle draws the page's visible slots of its pass's glTF modes (triangles 4, lines 1,
// points 0), each through a pipeline of that topology.
//
// Opacity below 1 applies to triangles only, as in the old viewer (its opacity touches meshes, not lines or
// points). Three draws opaque objects first, then transparent ones, so: first the lines and points of every
// tile, opaque and writing depth ('lines-points'); then the triangles as the old viewer's transparent
// double-sided material draws them: blended, no depth write, and per tile in two passes, the back faces of all
// its pages ('blend-back') and then their front faces ('blend-front'). The tiles go farthest first by the
// clip-space depth of their bounding-box centre, as three sorts transparent objects (each of its tiles is one
// object there); the slots inside a tile are not sorted, as in the old viewer.
//
// Besides tiles a frame can carry its own lines (depth tested, or on top of everything) and poster quads
// (an image on a world-space quad, drawn first; the overview panels). Poster textures come from createTexture().
//
// Pipelines: the opaque triangle pipelines (flat, and smooth when the renderer was made with `smooth`), their
// pick counterparts, the two frame-lines pipelines and the quad pipeline are made at startup; the others
// (blended triangles, lines, points, and their pick ones) are made the first time a bundle needs them, the
// blended triangle ones compiled ahead in the background by create().
//
// Picking (pick()) draws the same pages and visible slots into a single-sample r32uint target, feature id + 1
// per pixel, scissored to the one pixel asked for, and reads that pixel back. The slice plane lives in the
// per-view uniform shared with the colour pass, so both discard the same fragments.
import { buildDrawList } from './GpuDrawList.js';
import { NO_FEATURE } from './GpuFeatureTable.js';
import { MESH_WGSL, SLICE_OFF, VIEW_UNIFORM_BYTES } from './GpuShaders.js';

export const SAMPLE_COUNT = 4;
export const UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024;       // largest queue write per task; tuned against the 100 ms target
export const PICK_FORMAT = 'r32uint';

const DEPTH_FORMAT = 'depth24plus';
const TRIANGLES = 4, LINES = 1, POINTS = 0;                // glTF primitive modes
const MODES = [TRIANGLES, LINES, POINTS];                  // drawing order inside a page's bundle
const TOPOLOGY = { [TRIANGLES]: 'triangle-list', [LINES]: 'line-list', [POINTS]: 'point-list' };
const INDEX_KINDS = [1, 2, 0];                             // uint16, uint32, not indexed
const INDEX_FORMATS = { 1: 'uint16', 2: 'uint32' };
const VERTEX_LAYOUTS = {
    q16: { entryPoint: 'vsQ16', smoothEntryPoint: 'vsQ16Smooth', pickEntryPoint: 'vsPickQ16', arrayStride: 8,
        attributes: [{ format: 'uint16x4', offset: 0, shaderLocation: 0 }] },
    f32: { entryPoint: 'vsF32', smoothEntryPoint: 'vsF32Smooth', pickEntryPoint: 'vsPickF32', arrayStride: 16, attributes: [
        { format: 'float32x3', offset: 0, shaderLocation: 0 },
        { format: 'uint32', offset: 12, shaderLocation: 1 },
    ] },
};
const NORMALS_BUFFER = { arrayStride: 4, attributes: [{ format: 'snorm8x4', offset: 0, shaderLocation: 2 }] };
const LINE_FLOATS = 7;    // frame-line vertex: x, y, z, r, g, b, a
const FRAME_LINE_BUFFER = { arrayStride: LINE_FLOATS * 4, attributes: [
    { format: 'float32x3', offset: 0, shaderLocation: 0 },
    { format: 'float32x4', offset: 12, shaderLocation: 1 },
] };
// three's normal blending: colour src-alpha / one-minus-src-alpha, alpha one / one-minus-src-alpha.
const BLEND = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};
const QUAD_FLOATS = 5;    // poster-quad vertex: x, y, z, s, t
const QUAD_BUFFER = { arrayStride: QUAD_FLOATS * 4, attributes: [
    { format: 'float32x3', offset: 0, shaderLocation: 0 },
    { format: 'float32x2', offset: 12, shaderLocation: 1 },
] };
// A quad's corners come as (h0,v0), (h1,v0), (h1,v1), (h0,v1) with three's texture coordinates (0,0), (1,0), (1,1),
// (0,1) and three's default flipY (the image's top row at v = 1); a WebGPU texture's first row is the image's top
// row, so each corner's (s, t) is (u, 1 - v). Two triangles per quad.
const QUAD_ST = [[0, 1], [1, 1], [1, 0], [0, 0]];
const QUAD_CORNERS = [0, 1, 2, 0, 2, 3];
const POSTER_FORMAT = 'rgba8unorm-srgb';   // sampled as linear, like three's sRGB textures
const DEPTH_WRITE = { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' };
const DEPTH_TEST_ONLY = { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'less' };   // blended draws
const DEPTH_IGNORED = { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'always' };   // quads, lines on top
const VIEW_FLOATS = 24;   // View struct: viewProj (16 floats), opacity, 3 floats padding, slice (4 floats)

const pad4 = (n) => Math.max(4, Math.ceil(n / 4) * 4);

/** Cache key of a pipeline variant; a pick pipeline neither blends, culls nor reads normals. */
function variantId({ layout, mode, pick = false, blended = false, cull = 'none', smooth = false }) {
    return `${layout}:${mode}:${pick ? 'pick' : blended ? `blend-${cull}` : 'opaque'}:${!pick && smooth ? 'smooth' : 'flat'}`;
}

// Pass of a page bundle → the glTF modes it draws, and what its pipelines do: blend (triangles only), and
// which faces they cull (three: back faces of a transparent double-sided material first, then its front
// faces; front faces are counter-clockwise).
const PASSES = {
    'opaque': { modes: MODES, blended: false, cull: 'none' },
    'lines-points': { modes: [LINES, POINTS], blended: false, cull: 'none' },
    'blend-back': { modes: [TRIANGLES], blended: true, cull: 'front' },
    'blend-front': { modes: [TRIANGLES], blended: true, cull: 'back' },
    'pick': { modes: MODES, blended: false, cull: 'none' },
};

/** Give the event loop a turn (input and painting can run) before the next upload piece. */
function yieldToEventLoop() {
    const s = globalThis.scheduler;
    if (s && typeof s.yield === 'function') return s.yield();
    if (typeof MessageChannel === 'function') {
        return new Promise((resolve) => {
            const ch = new MessageChannel();
            ch.port1.onmessage = () => { ch.port1.close(); resolve(); };
            ch.port2.postMessage(null);
        });
    }
    return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * `tiles` (store nodes) farthest first: by the clip-space depth (z before the divide, as three's sort of transparent
 * objects) of each tile's bounding-box centre under `viewProj` (column-major, relative to `origin`). Equal depths keep
 * their order; a tile without a box counts as sitting at the origin.
 */
function farthestFirst(tiles, viewProj, origin) {
    const m = viewProj, [ox, oy, oz] = origin || [0, 0, 0];
    return tiles.map((node, i) => {
        const b = node.box3;
        const x = b ? (b.min.x + b.max.x) / 2 - ox : 0;
        const y = b ? (b.min.y + b.max.y) / 2 - oy : 0;
        const z = b ? (b.min.z + b.max.z) / 2 - oz : 0;
        return { node, i, depth: m[2] * x + m[6] * y + m[10] * z + m[14] };
    }).sort((a, b) => (b.depth - a.depth) || (a.i - b.i)).map((e) => e.node);
}

export class GpuRenderer {
    /** Use GpuRenderer.create(); the constructor takes a ready device (tests pass a stand-in). */
    constructor(device, { format, smooth = false } = {}) {
        this.device = device;
        this.format = format;
        this.smooth = !!smooth;
        /** Draws in the bundles executed by the last render. */
        this.drawCalls = 0;
        this.uploadChunkBytes = UPLOAD_CHUNK_BYTES;
        this._disposed = false;
        this._module = null;          // the shader module and pipeline layouts, made by _createPipelines()
        this._meshLayout = null;
        this._pipelines = null;       // { q16, f32 }: opaque flat triangle pipelines, made by _createPipelines()
        this._pickPipelines = null;   // { q16, f32 }: their pick-pass counterparts, made with them
        this._smoothPipelines = null; // { q16, f32 }: opaque triangles lit with vertex normals (smooth renderer only)
        this._linePipeline = null;    // the frame's own lines (GpuView), made with them: depth tested
        this._linesOnTopPipeline = null;   // and drawn on top (an entry's depthTest: false)
        this._quadPipeline = null;    // the frame's poster quads, made with them
        this._variants = new Map();   // variantId → every other pipeline, made on first use
        this._readbacks = [];         // idle 4-byte pick readback buffers (one is taken per pick in flight)
        this._sampler = null;         // the posters' linear sampler, made with the first poster bind group
        this._posterGroups = new WeakMap();   // poster texture → its bind group (group 1 of the quad pipeline)

        const S = GPUShaderStage;
        this._frameLayout = device.createBindGroupLayout({ label: 'frame', entries: [
            { binding: 0, visibility: S.VERTEX | S.FRAGMENT, buffer: { type: 'uniform' } },
            { binding: 1, visibility: S.VERTEX, buffer: { type: 'read-only-storage' } },
        ] });
        this._pageLayout = device.createBindGroupLayout({ label: 'page', entries: [
            { binding: 0, visibility: S.VERTEX, buffer: { type: 'read-only-storage' } },
        ] });
        this._posterLayout = device.createBindGroupLayout({ label: 'poster', entries: [
            { binding: 1, visibility: S.FRAGMENT, sampler: { type: 'filtering' } },
            { binding: 2, visibility: S.FRAGMENT, texture: { sampleType: 'float' } },
        ] });
        this._viewUniform = device.createBuffer({ label: 'view', size: VIEW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this._viewData = new Float32Array(VIEW_FLOATS);

        // Feature state: one u32 per feature id. The frame bind group refers to the buffer, so a new buffer
        // means a new bind group and a new generation, which every bundle is rebuilt against.
        this._stateBuffer = null;
        this._stateCount = -1;
        this._stateTable = null;
        this._stateVersion = -1;
        this._frameBindGroup = null;
        this._bindGeneration = 0;
        this._resizeState(0);
    }

    /** Promise<GpuRenderer>. Requests a device with the default limits and no optional features. */
    static async create({ adapter, smooth = false, onDeviceLost } = {}) {
        const gpu = navigator.gpu;
        const chosen = adapter || await gpu.requestAdapter();
        if (!chosen) throw new Error('WebGPU: no adapter');
        const device = await chosen.requestDevice();
        const renderer = new GpuRenderer(device, { format: gpu.getPreferredCanvasFormat(), smooth });
        device.addEventListener('uncapturederror', (ev) => console.error('WebGPU error:', ev.error && ev.error.message || ev.error));
        device.lost.then((info) => { if (!renderer._disposed && onDeviceLost) onDeviceLost(info); });
        try {
            await renderer._createPipelines();
        } catch (e) {
            renderer.dispose();   // the caller falls back; this device is not used
            throw e;
        }
        renderer._prewarm();
        return renderer;
    }

    async _createPipelines() {
        const device = this.device;
        device.pushErrorScope('validation');
        const module = device.createShaderModule({ label: 'mesh', code: MESH_WGSL });
        const meshLayout = device.createPipelineLayout({ bindGroupLayouts: [this._frameLayout, this._pageLayout] });
        const lineLayout = device.createPipelineLayout({ bindGroupLayouts: [this._frameLayout] });
        const quadLayout = device.createPipelineLayout({ bindGroupLayouts: [this._frameLayout, this._posterLayout] });
        const scopeError = await device.popErrorScope();
        const info = typeof module.getCompilationInfo === 'function' ? await module.getCompilationInfo() : { messages: [] };
        const messages = info.messages.filter((m) => m.type === 'error');
        if (messages.length) throw new Error(`WebGPU mesh shader: ${messages.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
        if (scopeError) throw new Error(`WebGPU setup: ${scopeError.message}`);
        this._module = module;
        this._meshLayout = meshLayout;
        const make = (key) => device.createRenderPipelineAsync(this._pipelineDesc(key));
        const layouts = Object.keys(VERTEX_LAYOUTS);
        const opaque = layouts.map((layout) => make({ layout, mode: TRIANGLES }));
        const pick = layouts.map((layout) => make({ layout, mode: TRIANGLES, pick: true }));
        const smooth = this.smooth ? layouts.map((layout) => make({ layout, mode: TRIANGLES, smooth: true })) : [];
        const line = device.createRenderPipelineAsync({
            label: 'frame-lines',
            layout: lineLayout,
            vertex: { module, entryPoint: 'vsFrameLine', buffers: [FRAME_LINE_BUFFER] },
            fragment: { module, entryPoint: 'fsFrameLine', targets: [{ format: this.format, blend: BLEND }] },
            primitive: { topology: 'line-list' },
            depthStencil: DEPTH_TEST_ONLY,
            multisample: { count: SAMPLE_COUNT },
        });
        // Lines on top: three's opaque line material with depthTest off (the overview's crosshair and selection box).
        const lineOnTop = device.createRenderPipelineAsync({
            label: 'frame-lines-on-top',
            layout: lineLayout,
            vertex: { module, entryPoint: 'vsFrameLine', buffers: [FRAME_LINE_BUFFER] },
            fragment: { module, entryPoint: 'fsFrameLine', targets: [{ format: this.format }] },
            primitive: { topology: 'line-list' },
            depthStencil: DEPTH_IGNORED,
            multisample: { count: SAMPLE_COUNT },
        });
        // Poster quads: drawn before everything else, double-sided, no depth write (three's basic material behind the overlays).
        const quad = device.createRenderPipelineAsync({
            label: 'poster-quads',
            layout: quadLayout,
            vertex: { module, entryPoint: 'vsQuad', buffers: [QUAD_BUFFER] },
            fragment: { module, entryPoint: 'fsQuad', targets: [{ format: this.format }] },
            primitive: { topology: 'triangle-list', cullMode: 'none' },
            depthStencil: DEPTH_IGNORED,
            multisample: { count: SAMPLE_COUNT },
        });
        const [all, smoothMade, own] = await Promise.all([Promise.all([...opaque, ...pick]), Promise.all(smooth), Promise.all([line, lineOnTop, quad])]);
        const byLayout = (list) => Object.fromEntries(layouts.map((layout, i) => [layout, list[i]]));
        this._pipelines = byLayout(all.slice(0, layouts.length));
        this._pickPipelines = byLayout(all.slice(layouts.length));
        this._smoothPipelines = this.smooth ? byLayout(smoothMade) : null;
        [this._linePipeline, this._linesOnTopPipeline, this._quadPipeline] = own;
    }

    // Descriptor of a tile pipeline: `mode` picks the topology; a pick pipeline draws ids into the r32uint target
    // with one sample; a blended one (triangles only) blends, tests depth without writing it and culls `cull`
    // faces; a smooth one reads the normals.
    _pipelineDesc({ layout, mode, pick = false, blended = false, cull = 'none', smooth = false }) {
        const v = VERTEX_LAYOUTS[layout];
        const lit = mode === TRIANGLES;
        const normals = !pick && lit && smooth;
        const blend = !pick && lit && blended;
        const buffers = [{ arrayStride: v.arrayStride, attributes: v.attributes }];
        if (normals) buffers.push(NORMALS_BUFFER);
        const target = pick ? { format: PICK_FORMAT } : blend ? { format: this.format, blend: BLEND } : { format: this.format };
        return {
            label: `${pick ? 'pick' : 'mesh'}-${layout}-${TOPOLOGY[mode]}${normals ? '-smooth' : ''}${blend ? `-blend-cull-${cull}` : ''}`,
            layout: this._meshLayout,
            vertex: { module: this._module, entryPoint: pick ? v.pickEntryPoint : normals ? v.smoothEntryPoint : v.entryPoint, buffers },
            fragment: { module: this._module, entryPoint: pick ? 'fsPick' : !lit ? 'fsUnlit' : normals ? 'fsMeshSmooth' : 'fsMesh', targets: [target] },
            primitive: { topology: TOPOLOGY[mode], cullMode: blend ? cull : 'none' },
            depthStencil: blend ? DEPTH_TEST_ONLY : DEPTH_WRITE,
            multisample: { count: pick ? 1 : SAMPLE_COUNT },
        };
    }

    // The pipeline drawing `mode` slots of a `layout` page in `pass` (a PASSES key), with vertex normals when
    // `smooth`. The startup ones come from their tables, any other is made (once) here. Lines and points have
    // one colour pipeline each (opaque), whatever the pass.
    _pipelineFor(layout, mode, pass, smooth) {
        if (mode === TRIANGLES && pass === 'pick') return this._pickPipelines[layout];
        if (mode === TRIANGLES && pass === 'opaque') return smooth ? this._smoothPipelines[layout] : this._pipelines[layout];
        const lit = mode === TRIANGLES;
        const { blended, cull } = PASSES[pass];
        const key = { layout, mode, pick: pass === 'pick', blended: lit && blended, cull: lit ? cull : 'none', smooth };
        const id = variantId(key);
        let pipeline = this._variants.get(id);
        if (!pipeline) {
            pipeline = this.device.createRenderPipeline(this._pipelineDesc(key));
            this._variants.set(id, pipeline);
        }
        return pipeline;
    }

    // Compile the blended triangle pipelines in the background, so the opacity slider's first move does not
    // wait for them; a bundle that needs one before it is ready makes it at once (_pipelineFor).
    _prewarm() {
        for (const layout of Object.keys(VERTEX_LAYOUTS)) {
            for (const cull of ['front', 'back']) {
                const key = { layout, mode: TRIANGLES, blended: true, cull, smooth: this.smooth };
                const id = variantId(key);
                this.device.createRenderPipelineAsync(this._pipelineDesc(key)).then((pipeline) => {
                    if (!this._variants.has(id)) this._variants.set(id, pipeline);
                }, (e) => console.warn(`WebGPU: pipeline ${id} not compiled ahead: ${e && e.message || e}`));
            }
        }
    }

    /** A view drawing into `canvas` with this device. */
    createView(canvas) {
        return new GpuView(this, canvas);
    }

    // ----- Poster textures (the frame's quads) ---------------------------------------------------------

    /** Largest width or height createTexture() accepts (the device's default limit). */
    get maxTextureSize() {
        return (this.device.limits && this.device.limits.maxTextureDimension2D) || 8192;
    }

    /**
     * A GPUTexture holding `image` (an ImageBitmap, at most maxTextureSize on a side) as stored, its first row the
     * image's top row; sampled as linear colour (an sRGB texture). The caller destroys it when done.
     */
    createTexture(image) {
        const size = [image.width, image.height];
        const texture = this.device.createTexture({ label: 'poster', size, format: POSTER_FORMAT,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
        this.device.queue.copyExternalImageToTexture({ source: image }, { texture }, size);
        return texture;
    }

    // The quad pipeline's group 1 for a poster texture: the shared linear sampler and the texture, made once per texture.
    _posterGroup(texture) {
        let group = this._posterGroups.get(texture);
        if (!group) {
            if (!this._sampler) this._sampler = this.device.createSampler({ label: 'poster', magFilter: 'linear', minFilter: 'linear' });
            group = this.device.createBindGroup({ layout: this._posterLayout, entries: [
                { binding: 1, resource: this._sampler },
                { binding: 2, resource: texture.createView() },
            ] });
            this._posterGroups.set(texture, group);
        }
        return group;
    }

    // ----- Tiles (the store's sink) -----------------------------------------------------------------

    /**
     * Upload a tile payload. Resolves to { pages: [one handle per payload page, same order], gpuBytes } once
     * every buffer is on the GPU; the handles keep GPU objects only.
     */
    async addTile(payload) {
        const pages = [];
        let gpuBytes = 0;
        const budget = { since: 0 };   // bytes queued since the event loop last had a turn
        try {
            for (const p of payload.pages) {
                const page = await this._createPage(p);
                pages.push(page);
                gpuBytes += page.bytes;
                for (const [buffer, data] of [[page.vertex, p.vertexData], [page.index16, p.index16],
                    [page.index32, p.index32], [page.normals, p.normals], [page.slots, p.slotTable]]) {
                    if (buffer) await this._upload(buffer, data, budget);
                }
            }
        } catch (e) {
            for (const page of pages) this._destroyPage(page);
            throw e;
        }
        return { pages, gpuBytes };
    }

    removeTile(handle) {
        if (!handle) return;
        for (const page of handle.pages) this._destroyPage(page);
    }

    // The GPU buffers and bind group of one payload page; fails (and frees what it made) when the device refuses.
    async _createPage(p) {
        const device = this.device, U = GPUBufferUsage;
        const page = {
            layout: p.layout, slotCount: p.slotCount,
            vertex: null, index16: null, index32: null, normals: null, slots: null, bindGroup: null, bytes: 0,
            destroyed: false,
            bundles: {},   // pass → { bundle, draws, version, generation }
        };
        const make = (data, usage, label) => {
            if (!data) return null;
            const buffer = device.createBuffer({ label, size: pad4(data.byteLength), usage: usage | U.COPY_DST });
            page.bytes += buffer.size;
            return buffer;
        };
        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');
        page.vertex = make(p.vertexData, U.VERTEX, 'vertices');
        page.index16 = make(p.index16, U.INDEX, 'index16');
        page.index32 = make(p.index32, U.INDEX, 'index32');
        page.normals = make(p.normals, U.VERTEX, 'normals');
        page.slots = make(p.slotTable, U.STORAGE, 'slots');
        page.bindGroup = device.createBindGroup({ layout: this._pageLayout, entries: [{ binding: 0, resource: { buffer: page.slots } }] });
        const invalid = device.popErrorScope();
        const oom = device.popErrorScope();
        const error = (await invalid) || (await oom);
        if (error) {
            this._destroyPage(page);
            const e = new Error(`GPU buffers for a ${p.layout} page: ${error.message}`);
            e.reason = 'other';
            throw e;
        }
        return page;
    }

    // Write `data` (an ArrayBuffer whose length is a multiple of 4) into `buffer` in pieces of at most
    // uploadChunkBytes; the event loop gets a turn whenever the next piece would take the bytes queued
    // since the last turn past one chunk.
    async _upload(buffer, data, budget) {
        const total = data.byteLength, chunk = this.uploadChunkBytes;
        if (total % 4) throw new Error(`upload of ${total} bytes: not a multiple of 4`);
        for (let at = 0; at < total; at += chunk) {
            const size = Math.min(chunk, total - at);
            if (budget.since > 0 && budget.since + size > chunk) {
                await yieldToEventLoop();
                budget.since = 0;
            }
            if (this._disposed) throw new Error('renderer disposed during upload');
            this.device.queue.writeBuffer(buffer, at, data, at, size);
            budget.since += size;
        }
    }

    _destroyPage(page) {
        if (page.destroyed) return;
        page.destroyed = true;
        for (const b of [page.vertex, page.index16, page.index32, page.normals, page.slots]) if (b) b.destroy();
        page.vertex = page.index16 = page.index32 = page.normals = page.slots = null;
        page.bindGroup = null;
        page.bundles = {};
    }

    // ----- Feature state -----------------------------------------------------------------------------

    /** Upload table.state when the table, its version or its count changed. */
    setFeatureState(table) {
        if (!table) return;
        if (table.count !== this._stateCount) this._resizeState(table.count);
        else if (table === this._stateTable && table.version === this._stateVersion) return;
        this._stateTable = table;
        this._stateVersion = table.version;
        if (table.count > 0) {
            this.device.queue.writeBuffer(this._stateBuffer, 0, table.state.buffer, table.state.byteOffset, table.count * 4);
        }
    }

    _resizeState(count) {
        const old = this._stateBuffer;
        this._stateBuffer = this.device.createBuffer({ label: 'feature state', size: pad4(count * 4),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this._stateCount = count;
        this._frameBindGroup = this.device.createBindGroup({ layout: this._frameLayout, entries: [
            { binding: 0, resource: { buffer: this._viewUniform } },
            { binding: 1, resource: { buffer: this._stateBuffer } },
        ] });
        this._bindGeneration++;
        if (old) old.destroy();
    }

    // ----- Frame -------------------------------------------------------------------------------------

    // The per-view uniform, shared by the colour and the pick pass: viewProj, opacity and the slice plane
    // (SLICE_OFF when the frame has none).
    _writeView(frame) {
        const d = this._viewData;
        d.set(frame.viewProj, 0);
        d[16] = frame.opacity ?? 1;
        d.set(frame.slice ? frame.slice.plane : SLICE_OFF, 20);
        this.device.queue.writeBuffer(this._viewUniform, 0, d.buffer, 0, d.byteLength);
    }

    /** Call fn(gpu, page) for every page of `tiles` (store nodes) whose GPU handle is alive. */
    _eachLivePage(tiles, fn) {
        for (const node of tiles || []) {
            const pages = node.tile && node.tile.pages;
            if (!pages) continue;
            for (const page of pages) {
                const gpu = page.gpu;
                if (gpu && !gpu.destroyed) fn(gpu, page);
            }
        }
    }

    // The cache entry { bundle, draws } of `pass` for a page, (re)built when missing or made against another
    // visible set or bind group.
    _bundleOf(gpu, page, pass) {
        let entry = gpu.bundles[pass];
        if (!entry || entry.version !== page.visibleVersion || entry.generation !== this._bindGeneration) {
            const made = this._encodePage(gpu, page, pass);
            entry = { bundle: made ? made.bundle : null, draws: made ? made.draws : 0,
                version: page.visibleVersion, generation: this._bindGeneration };
            gpu.bundles[pass] = entry;
        }
        return entry;
    }

    /**
     * The colour bundles of every page of `tiles` with a visible slot, in tile order; sets drawCalls. Blended
     * (opacity below 1): the opaque line and point bundles of every page first, then per tile, farthest first under
     * `frame` (its viewProj and origin; tile order without a frame), the back-face triangle bundles of its pages,
     * then their front-face ones.
     */
    _collectBundles(tiles, blended = false, frame = null) {
        const out = [];
        let draws = 0;
        const take = (gpu, page, pass) => {
            const entry = this._bundleOf(gpu, page, pass);
            if (entry.bundle) {
                out.push(entry.bundle);
                draws += entry.draws;
            }
        };
        if (!blended) {
            this._eachLivePage(tiles, (gpu, page) => take(gpu, page, 'opaque'));
        } else {
            this._eachLivePage(tiles, (gpu, page) => take(gpu, page, 'lines-points'));
            const ordered = frame && tiles ? farthestFirst(tiles, frame.viewProj, frame.origin) : tiles || [];
            for (const node of ordered) {
                this._eachLivePage([node], (gpu, page) => take(gpu, page, 'blend-back'));
                this._eachLivePage([node], (gpu, page) => take(gpu, page, 'blend-front'));
            }
        }
        this.drawCalls = draws;
        return out;
    }

    /** The pick bundles of every page of `tiles` with a visible slot (drawCalls is left alone). */
    _collectPickBundles(tiles) {
        const out = [];
        this._eachLivePage(tiles, (gpu, page) => {
            const entry = this._bundleOf(gpu, page, 'pick');
            if (entry.bundle) out.push(entry.bundle);
        });
        return out;
    }

    // A bundle for `pass` (a PASSES key) with one draw per visible slot of the page in the pass's modes:
    // triangles, then lines, then points, each after its own setPipeline (the index buffer is set once per index
    // kind), as { bundle, draws }; null when no slot is drawn.
    _encodePage(gpu, page, pass) {
        const list = buildDrawList(page.slotDraw, page.visible);
        const pick = pass === 'pick';
        let enc = null, draws = 0;
        for (const mode of PASSES[pass].modes) {
            const groups = INDEX_KINDS.map((kind) => [kind, list[`${mode}:${kind}`]]).filter(([, arr]) => arr);
            if (groups.length === 0) continue;
            const smooth = !pick && mode === TRIANGLES && this.smooth && !!gpu.normals;
            const pipeline = this._pipelineFor(gpu.layout, mode, pass, smooth);
            if (!enc) {
                enc = this.device.createRenderBundleEncoder({ colorFormats: [pick ? PICK_FORMAT : this.format],
                    depthStencilFormat: DEPTH_FORMAT, sampleCount: pick ? 1 : SAMPLE_COUNT });
                enc.setPipeline(pipeline);
                enc.setBindGroup(0, this._frameBindGroup);
                enc.setBindGroup(1, gpu.bindGroup);
                enc.setVertexBuffer(0, gpu.vertex);
            } else {
                enc.setPipeline(pipeline);
            }
            if (smooth) enc.setVertexBuffer(1, gpu.normals);
            for (const [kind, arr] of groups) {
                if (kind) {
                    enc.setIndexBuffer(kind === 1 ? gpu.index16 : gpu.index32, INDEX_FORMATS[kind]);
                    for (let i = 0; i < arr.length; i += 3) enc.drawIndexed(arr[i], 1, arr[i + 1], arr[i + 2]);
                } else {
                    for (let i = 0; i < arr.length; i += 3) enc.draw(arr[i], 1, arr[i + 2] + arr[i + 1]);
                }
                draws += arr.length / 3;
            }
        }
        return enc ? { bundle: enc.finish(), draws } : null;
    }

    // ----- Picking -----------------------------------------------------------------------------------

    /**
     * Promise<number>: the feature id under device pixel (xPx, yPx) of `view` as drawn with `frame` (the object
     * given to view.render), or NO_FEATURE. The pass is encoded and submitted at once, so the answer is for this
     * frame even if the camera or the visible set change while it is read back. The frame's slice plane cuts as
     * in the colour pass; its `lines` are not pickable.
     */
    async pick(view, frame, xPx, yPx) {
        const x = Math.floor(xPx), y = Math.floor(yPx);
        if (this._disposed || !this._pickPipelines) return NO_FEATURE;
        if (!(x >= 0 && y >= 0 && x < view.canvas.width && y < view.canvas.height)) return NO_FEATURE;
        view._pickTargets();
        this._writeView(frame);
        const bundles = this._collectPickBundles(frame.tiles);
        const readback = this._readbacks.pop() || this.device.createBuffer({ label: 'pick readback', size: 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const encoder = this.device.createCommandEncoder({ label: 'pick' });
        const pass = encoder.beginRenderPass({
            colorAttachments: [{ view: view._pickView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: view._pickDepthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        });
        pass.setScissorRect(x, y, 1, 1);
        if (bundles.length) pass.executeBundles(bundles);
        pass.end();
        encoder.copyTextureToBuffer({ texture: view._pick, origin: { x, y } }, { buffer: readback }, { width: 1, height: 1 });
        this.device.queue.submit([encoder.finish()]);
        try {
            await readback.mapAsync(GPUMapMode.READ);
        } catch (e) {
            readback.destroy();
            if (this._disposed) return NO_FEATURE;
            throw e;
        }
        const value = new Uint32Array(readback.getMappedRange(0, 4))[0];
        readback.unmap();
        this._readbacks.push(readback);
        return value === 0 ? NO_FEATURE : value - 1;
    }

    /** Stop using the device on purpose (no onDeviceLost call). */
    dispose() {
        this._disposed = true;
        this.device.destroy();
    }
}

class GpuView {
    constructor(renderer, canvas) {
        this.renderer = renderer;
        this.canvas = canvas;
        this.context = canvas.getContext('webgpu');
        this.context.configure({ device: renderer.device, format: renderer.format, alphaMode: 'opaque' });
        this._color = null;   // multisampled colour target, resolved into the canvas
        this._depth = null;
        this._colorView = null;
        this._depthView = null;
        this._pick = null;    // pick pass: r32uint target of the canvas size, single sample, and its own depth
        this._pickDepth = null;
        this._pickView = null;
        this._pickDepthView = null;
        this._lines = null;         // frame lines: vertex buffer (LINE_FLOATS floats per vertex), grown when needed
        this._lineVertices = 0;     // vertices written into it for the depth-tested lines (first)
        this._topVertices = 0;      // and for the lines on top (after them)
        this._lineEntries = [];     // what was written: [{ positions, color, onTop }]
        this._quads = null;         // poster quads: vertex buffer (6 vertices of QUAD_FLOATS floats per quad), grown when needed
        this._quadCorners = [];     // the corners arrays written into it
        this._quadTextures = [];    // the texture of each quad of the current frame
    }

    /** Canvas size in device pixels, each at least 1. */
    resize(widthPx, heightPx) {
        const w = Math.max(1, Math.floor(widthPx)), h = Math.max(1, Math.floor(heightPx));
        if (this.canvas.width !== w) this.canvas.width = w;
        if (this.canvas.height !== h) this.canvas.height = h;
    }

    _targets() {
        const w = this.canvas.width, h = this.canvas.height;
        if (this._color && this._color.width === w && this._color.height === h) return;
        if (this._color) this._color.destroy();
        if (this._depth) this._depth.destroy();
        const device = this.renderer.device, size = [w, h];
        this._color = device.createTexture({ label: 'view colour', size, format: this.renderer.format, sampleCount: SAMPLE_COUNT,
            usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this._depth = device.createTexture({ label: 'view depth', size, format: DEPTH_FORMAT, sampleCount: SAMPLE_COUNT,
            usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this._colorView = this._color.createView();
        this._depthView = this._depth.createView();
    }

    // The pick targets, made on the first pick and again after a resize.
    _pickTargets() {
        const w = this.canvas.width, h = this.canvas.height;
        if (this._pick && this._pick.width === w && this._pick.height === h) return;
        if (this._pick) this._pick.destroy();
        if (this._pickDepth) this._pickDepth.destroy();
        const device = this.renderer.device, size = [w, h];
        this._pick = device.createTexture({ label: 'pick ids', size, format: PICK_FORMAT, sampleCount: 1,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        this._pickDepth = device.createTexture({ label: 'pick depth', size, format: DEPTH_FORMAT, sampleCount: 1,
            usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this._pickView = this._pick.createView();
        this._pickDepthView = this._pickDepth.createView();
    }

    // Write the frame's lines into this view's line buffer unless they are the entries written last time (same
    // positions arrays, same colours, same depthTest). Each entry gives whole segments: an odd last vertex is left
    // out. The depth-tested entries go first, then those with depthTest: false, each group in the frame's order.
    _writeLines(lines) {
        const given = lines || [];
        const onTop = (e) => e.depthTest === false;
        const last = this._lineEntries;
        if (given.length === last.length && given.every((e, i) => e.positions === last[i].positions && onTop(e) === last[i].onTop
            && e.color.length === last[i].color.length && e.color.every((c, k) => c === last[i].color[k]))) return;
        const entries = [...given.filter((e) => !onTop(e)), ...given.filter(onTop)];
        const count = (list) => list.reduce((n, e) => n + 2 * Math.floor(e.positions.length / 6), 0);
        const tested = count(entries.filter((e) => !onTop(e))), vertices = count(entries);
        const data = new Float32Array(vertices * LINE_FLOATS);
        let at = 0;
        for (const e of entries) {
            const p = e.positions, n = 6 * Math.floor(p.length / 6);
            const [r, g, b, a] = e.color;
            for (let i = 0; i < n; i += 3, at += LINE_FLOATS) {
                data[at] = p[i]; data[at + 1] = p[i + 1]; data[at + 2] = p[i + 2];
                data[at + 3] = r; data[at + 4] = g; data[at + 5] = b; data[at + 6] = a;
            }
        }
        const device = this.renderer.device;
        if (data.byteLength > (this._lines ? this._lines.size : 0)) {
            const size = Math.max(data.byteLength, 2 * (this._lines ? this._lines.size : 0));
            if (this._lines) this._lines.destroy();
            this._lines = device.createBuffer({ label: 'frame lines', size, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        }
        if (data.byteLength) device.queue.writeBuffer(this._lines, 0, data.buffer, 0, data.byteLength);
        this._lineVertices = tested;
        this._topVertices = vertices - tested;
        this._lineEntries = given.map((e) => ({ positions: e.positions, color: Array.from(e.color), onTop: onTop(e) }));
    }

    // Write the frame's quads into this view's quad buffer unless their corners arrays are the ones written last time
    // (a texture change needs no write: each quad binds its texture when drawn).
    _writeQuads(quads) {
        const entries = quads || [];
        this._quadTextures = entries.map((q) => q.texture);
        const last = this._quadCorners;
        if (entries.length === last.length && entries.every((q, i) => q.corners === last[i])) return;
        const data = new Float32Array(entries.length * QUAD_CORNERS.length * QUAD_FLOATS);
        let at = 0;
        for (const q of entries) {
            const c = q.corners;
            for (const k of QUAD_CORNERS) {
                data[at] = c[3 * k]; data[at + 1] = c[3 * k + 1]; data[at + 2] = c[3 * k + 2];
                data[at + 3] = QUAD_ST[k][0]; data[at + 4] = QUAD_ST[k][1];
                at += QUAD_FLOATS;
            }
        }
        const device = this.renderer.device;
        if (data.byteLength > (this._quads ? this._quads.size : 0)) {
            if (this._quads) this._quads.destroy();
            this._quads = device.createBuffer({ label: 'frame quads', size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        }
        if (data.byteLength) device.queue.writeBuffer(this._quads, 0, data.buffer, 0, data.byteLength);
        this._quadCorners = entries.map((q) => q.corners);
    }

    /**
     * frame = { viewProj: Float32Array(16), background: [r, g, b] (sRGB 0..1), tiles: node[] | null, opacity,
     * origin, slice: null | { plane: [nx, ny, nz, d] } (kept where dot(n, p) + d >= 0, p relative to origin),
     * lines: [{ positions: Float32Array (xyz pairs relative to origin), color: [r, g, b, a] (sRGB 0..1), depthTest }],
     * quads: [{ texture (from createTexture), corners: Float32Array(12) (4 xyz corners relative to origin, in the
     * order (h0,v0), (h1,v0), (h1,v1), (h0,v1); the image's bottom-left at the first, its top row along v1) }] }.
     * The quads come first, unlit and opaque, without depth test or write. Tiles are cut by the slice plane; below
     * opacity 1 their triangles blend (no depth write, tiles farthest first) after their lines and points, which
     * stay opaque. The frame's lines come after them, never cut: blended, depth tested and not written to depth,
     * and then those with depthTest: false, opaque, over everything. A `positions` or `corners` array is read when
     * it is not the one drawn last: give a new array to change the lines or the quads.
     */
    render(frame) {
        const r = this.renderer;
        if (r._disposed) return;
        this._targets();
        r._writeView(frame);
        const bundles = r._collectBundles(frame.tiles, (frame.opacity ?? 1) < 1, frame);
        this._writeLines(frame.lines);
        this._writeQuads(frame.quads);
        const [br, bg, bb] = frame.background || [0, 0, 0];
        const encoder = r.device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: this._colorView, resolveTarget: this.context.getCurrentTexture().createView(),
                clearValue: { r: br, g: bg, b: bb, a: 1 }, loadOp: 'clear', storeOp: 'discard',
            }],
            depthStencilAttachment: { view: this._depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        });
        if (this._quadTextures.length && r._quadPipeline) {
            pass.setPipeline(r._quadPipeline);
            pass.setBindGroup(0, r._frameBindGroup);
            pass.setVertexBuffer(0, this._quads);
            this._quadTextures.forEach((texture, i) => {
                pass.setBindGroup(1, r._posterGroup(texture));
                pass.draw(QUAD_CORNERS.length, 1, i * QUAD_CORNERS.length);
            });
        }
        if (bundles.length) pass.executeBundles(bundles);
        let bound = false;
        const linesThrough = (pipeline) => {
            pass.setPipeline(pipeline);
            if (bound) return;
            pass.setBindGroup(0, r._frameBindGroup);
            pass.setVertexBuffer(0, this._lines);
            bound = true;
        };
        if (this._lineVertices && r._linePipeline) {
            linesThrough(r._linePipeline);
            pass.draw(this._lineVertices);
        }
        if (this._topVertices && r._linesOnTopPipeline) {
            linesThrough(r._linesOnTopPipeline);
            pass.draw(this._topVertices, 1, this._lineVertices);
        }
        pass.end();
        r.device.queue.submit([encoder.finish()]);
    }
}
