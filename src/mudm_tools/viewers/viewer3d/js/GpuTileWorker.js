// Tile worker: fetches one GLB tile and turns it into GPU-ready pages (vertex, index and slot
// buffers already in their final layout), returned as transferable ArrayBuffers.
//
// A slot is one primitive of one node with a mesh. A page holds the slots of one vertex layout:
//   q16: 8 B/vertex  = u16 x, y, z, slot      (quantized positions, decoded as stored)
//   f32: 16 B/vertex = f32 x, y, z, u32 slot
// World position of a vertex = position * scale + offset + origin, with scale and offset read from
// the slot table and offset = node translation - origin (subtracted in double precision).
//
// The pure functions are exported for tests; the message handler is installed only in a worker.
// In:  { id, url, origin: [x, y, z], smooth }
// Out: { id, ok: true, tile }  or  { id, ok: false, error, reason, status }
import { MeshoptDecoder } from './vendor/three/examples/jsm/libs/meshopt_decoder.module.js';

export const PAGE_MAX_BYTES = 268435456;
export const PAGE_MAX_SLOTS = 65535;

const GLB_MAGIC = 0x46546c67;   // 'glTF'
const CHUNK_JSON = 0x4e4f534a;  // 'JSON'
const CHUNK_BIN = 0x004e4942;   // 'BIN\0'
const U16 = 5123, U32 = 5125, F32 = 5126;
const NO_FEATURE = 0xFFFFFFFF;
const VERTEX_BYTES = { q16: 8, f32: 16 };

/** The glTF extensions this worker reads; a tile that requires any other one is refused ('extension'). */
const READ_EXTENSIONS = new Set(['EXT_meshopt_compression', 'KHR_mesh_quantization']);

/** reason: 'draco' | 'transform' | 'accessor' | 'mode' | 'extension' */
export class UnsupportedTileError extends Error {
    constructor(reason, message) {
        super(message || `unsupported tile: ${reason}`);
        this.name = 'UnsupportedTileError';
        this.reason = reason;
    }
}

const now = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
const pad4 = (n) => Math.ceil(n / 4) * 4;

// Mirrors resolveFeatureName in GpuFeatureTable.js (a worker imports vendored files only); a test
// holds the two copies to the same answers.
function slotFeatureName(props) {
    if (!props) return '';
    const rawName = props.name;
    return (rawName && !/^feature_\d+$/.test(rawName) ? rawName : null)
        || props.acronym || props.instance
        || (props.body_id != null ? String(props.body_id) : '');
}

/** Split a GLB into its JSON and binary chunk. `buffer`: ArrayBuffer or Uint8Array. */
export function parseGlb(buffer) {
    const u8 = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (u8.byteLength < 20) throw new Error(`GLB: ${u8.byteLength} bytes is too short`);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (dv.getUint32(0, true) !== GLB_MAGIC) throw new Error('GLB: bad magic');
    const version = dv.getUint32(4, true);
    if (version !== 2) throw new Error(`GLB: unsupported version ${version}`);
    const total = dv.getUint32(8, true);
    if (total > u8.byteLength) throw new Error(`GLB: header says ${total} bytes, got ${u8.byteLength}`);
    let json = null, bin = new Uint8Array(0);
    for (let off = 12; off + 8 <= total;) {
        const len = dv.getUint32(off, true), type = dv.getUint32(off + 4, true), start = off + 8;
        if (start + len > total) throw new Error('GLB: chunk runs past the end');
        if (json === null) {
            if (type !== CHUNK_JSON) throw new Error('GLB: first chunk is not JSON');
            json = JSON.parse(new TextDecoder().decode(u8.subarray(start, start + len)));
        } else if (type === CHUNK_BIN) {
            bin = u8.subarray(start, start + len);
            break;
        }
        off = start + len;
    }
    if (json === null) throw new Error('GLB: no JSON chunk');
    return { json, bin };
}

// Modes and filters the vendored meshopt decoder knows. It skips an unknown filter without a word
// (wrong data) and throws on an unknown mode after reserving wasm heap, so both are refused here.
const MESHOPT_MODES = new Set(['ATTRIBUTES', 'TRIANGLES', 'INDICES']);
const MESHOPT_FILTERS = new Set([undefined, 'NONE', 'OCTAHEDRAL', 'QUATERNION', 'EXPONENTIAL']);

function accessorOf(json, index, what) {
    const acc = index == null ? null : json.accessors?.[index];
    if (!acc || acc.bufferView == null || acc.sparse || !json.bufferViews?.[acc.bufferView]) {
        throw new UnsupportedTileError('accessor', `${what} accessor ${index} is missing, sparse or has no bufferView`);
    }
    const ext = json.bufferViews[acc.bufferView].extensions?.EXT_meshopt_compression;
    if (ext && (!MESHOPT_MODES.has(ext.mode) || !MESHOPT_FILTERS.has(ext.filter))) {
        throw new UnsupportedTileError('accessor', `${what}: meshopt mode ${ext.mode}, filter ${ext.filter}`);
    }
    return acc;
}

function planSlot(json, n, p, prim, name) {
    const mode = prim.mode == null ? 4 : prim.mode;
    if (mode !== 0 && mode !== 1 && mode !== 4) throw new UnsupportedTileError('mode', `node ${n}: primitive mode ${mode}`);
    if (prim.extensions?.KHR_draco_mesh_compression) throw new UnsupportedTileError('draco');
    const pos = accessorOf(json, prim.attributes?.POSITION, `node ${n} POSITION`);
    if (pos.type !== 'VEC3' || pos.normalized || (pos.componentType !== U16 && pos.componentType !== F32)) {
        throw new UnsupportedTileError('accessor', `node ${n}: POSITION ${pos.type} of component type ${pos.componentType}${pos.normalized ? ', normalized' : ''}`);
    }
    let indexKind = 0, indexCount = 0;
    if (prim.indices != null) {
        const idx = accessorOf(json, prim.indices, `node ${n} index`);
        if (idx.type !== 'SCALAR' || (idx.componentType !== U16 && idx.componentType !== U32)) {
            throw new UnsupportedTileError('accessor', `node ${n}: indices of component type ${idx.componentType}`);
        }
        indexKind = idx.componentType === U16 ? 1 : 2;
        indexCount = idx.count;
    }
    return {
        node: n, primitive: p, name, layout: pos.componentType === U16 ? 'q16' : 'f32',
        mode, vertexCount: pos.count, indexCount, indexKind, baseVertex: 0, firstIndex: 0,
    };
}

const hasTransform = (node) => !!node && (node.scale !== undefined || node.translation !== undefined
    || node.rotation !== undefined || node.matrix !== undefined);

// Index of the nearest ancestor of node n that carries a transform, or -1. No hierarchy maths: a tile
// that needs it is refused. The walk is bounded so a malformed cycle cannot loop forever.
function transformedAncestor(nodes, parents, n) {
    for (let p = parents.get(n), steps = 0; p !== undefined && steps < nodes.length; p = parents.get(p), steps++) {
        if (hasTransform(nodes[p])) return p;
    }
    return -1;
}

// Bytes a page would need in its vertex buffer and each index buffer with `slot` added (page may be empty).
function pageBytes(layout, page, slot) {
    const i16 = (page ? page.index16Count : 0) + (slot.indexKind === 1 ? slot.indexCount : 0);
    const i32 = (page ? page.index32Count : 0) + (slot.indexKind === 2 ? slot.indexCount : 0);
    return Math.max(((page ? page.vertexCount : 0) + slot.vertexCount) * VERTEX_BYTES[layout], pad4(i16 * 2), i32 * 4);
}

/**
 * Plan the pages of a tile from its JSON alone: greedy in node order, one layout per page, a new
 * page when the slot would pass `maxBytes` in any buffer or `maxSlots`. A slot that alone passes
 * `maxBytes` is skipped and listed by feature name.
 * Returns { pages: [{ layout, vertexCount, index16Count, index32Count, slots }], skipped: string[] };
 * a slot is { node, primitive, name, layout, mode, vertexCount, indexCount, indexKind, baseVertex, firstIndex }.
 */
export function planTile(json, { maxBytes = PAGE_MAX_BYTES, maxSlots = PAGE_MAX_SLOTS } = {}) {
    const extensions = [...(json.extensionsUsed || []), ...(json.extensionsRequired || [])];
    if (extensions.includes('KHR_draco_mesh_compression')) throw new UnsupportedTileError('draco');
    const unread = (json.extensionsRequired || []).filter((e) => !READ_EXTENSIONS.has(e));
    if (unread.length) throw new UnsupportedTileError('extension', `required extension(s) not read here: ${unread.join(', ')}`);
    const pages = [], skipped = [], open = { q16: null, f32: null };
    const nodes = json.nodes || [];
    const parents = new Map();
    nodes.forEach((node, i) => (node.children || []).forEach((child) => parents.set(child, i)));
    for (let n = 0; n < nodes.length; n++) {
        const node = nodes[n];
        if (node.mesh == null) continue;
        if (node.rotation !== undefined || node.matrix !== undefined) {
            throw new UnsupportedTileError('transform', `node ${n} has a rotation or matrix`);
        }
        const ancestor = transformedAncestor(nodes, parents, n);
        if (ancestor >= 0) throw new UnsupportedTileError('transform', `node ${n} is below node ${ancestor}, which has a transform`);
        const mesh = json.meshes?.[node.mesh];
        if (!mesh) throw new Error(`node ${n}: mesh ${node.mesh} is missing`);
        const name = slotFeatureName(node.extras);
        const prims = mesh.primitives || [];
        for (let p = 0; p < prims.length; p++) {
            const slot = planSlot(json, n, p, prims[p], name);
            if (pageBytes(slot.layout, null, slot) > maxBytes) { skipped.push(name); continue; }
            let page = open[slot.layout];
            if (!page || page.slots.length >= maxSlots || pageBytes(slot.layout, page, slot) > maxBytes) {
                page = { layout: slot.layout, vertexCount: 0, index16Count: 0, index32Count: 0, slots: [] };
                open[slot.layout] = page;
                pages.push(page);
            }
            slot.baseVertex = page.vertexCount;
            page.vertexCount += slot.vertexCount;
            if (slot.indexKind === 1) { slot.firstIndex = page.index16Count; page.index16Count += slot.indexCount; }
            if (slot.indexKind === 2) { slot.firstIndex = page.index32Count; page.index32Count += slot.indexCount; }
            page.slots.push(slot);
        }
    }
    return { pages, skipped };
}

// ---- reading the binary chunk --------------------------------------------------------------

function binRange(bin, offset, length, what) {
    if (offset + length > bin.byteLength) throw new Error(`${what} runs past the binary chunk`);
    return bin.subarray(offset, offset + length);
}

function meshoptOf(json, bufferView) {
    const ext = json.bufferViews[bufferView].extensions?.EXT_meshopt_compression;
    if (ext && (ext.buffer || 0) !== 0) throw new Error(`bufferView ${bufferView}: compressed data outside the binary chunk`);
    return ext || null;
}

// The bytes of a bufferView (decoded once per tile when meshopt-compressed).
function viewBytes(ctx, index) {
    let bytes = ctx.views.get(index);
    if (!bytes) {
        const bv = ctx.json.bufferViews[index];
        const ext = meshoptOf(ctx.json, index);
        if (ext) {
            bytes = new Uint8Array(ext.count * ext.byteStride);
            const source = binRange(ctx.bin, ext.byteOffset || 0, ext.byteLength, `bufferView ${index}`);
            ctx.decoder.decodeGltfBuffer(bytes, ext.count, ext.byteStride, source, ext.mode, ext.filter);
        } else {
            if ((bv.buffer || 0) !== 0) throw new Error(`bufferView ${index} is outside the binary chunk`);
            bytes = binRange(ctx.bin, bv.byteOffset || 0, bv.byteLength, `bufferView ${index}`);
        }
        ctx.views.set(index, bytes);
    }
    return bytes;
}

// A typed array over an accessor's data whose element i, component c is at [i * step + c].
function accessorArray(ctx, acc, Ctor, components) {
    const bytes = viewBytes(ctx, acc.bufferView);
    const size = Ctor.BYTES_PER_ELEMENT;
    const stride = ctx.json.bufferViews[acc.bufferView].byteStride || size * components;
    const start = acc.byteOffset || 0;
    if (stride % size) throw new UnsupportedTileError('accessor', `byteStride ${stride} is not a multiple of ${size}`);
    if (acc.count && start + (acc.count - 1) * stride + size * components > bytes.byteLength) {
        throw new UnsupportedTileError('accessor', `accessor runs past bufferView ${acc.bufferView}`);
    }
    let u8 = bytes.subarray(start);
    if (u8.byteOffset % size) u8 = u8.slice();   // misaligned: copy (glTF requires alignment)
    return { array: new Ctor(u8.buffer, u8.byteOffset, Math.floor(u8.byteLength / size)), step: stride / size };
}

// Meshopt stream that can be decoded straight into the page: whole view, element stride as wanted.
function directStream(ctx, acc, count, stride) {
    const ext = meshoptOf(ctx.json, acc.bufferView);
    if (!ext || (acc.byteOffset || 0) !== 0 || ext.count !== count || ext.byteStride !== stride) return null;
    return { ext, source: binRange(ctx.bin, ext.byteOffset || 0, ext.byteLength, `bufferView ${acc.bufferView}`) };
}

function writePositions(ctx, slot, s, acc, vertexData, q16) {
    const count = slot.vertexCount, base = slot.baseVertex;
    if (q16) {
        const out = new Uint16Array(vertexData, base * 8, count * 4);
        const direct = directStream(ctx, acc, count, 8);
        if (direct) {
            ctx.decoder.decodeGltfBuffer(new Uint8Array(vertexData, base * 8, count * 8), count, 8, direct.source, direct.ext.mode, direct.ext.filter);
        } else {
            const { array, step } = accessorArray(ctx, acc, Uint16Array, 3);
            for (let i = 0, k = 0; i < count; i++, k += step) {
                out[4 * i] = array[k]; out[4 * i + 1] = array[k + 1]; out[4 * i + 2] = array[k + 2];
            }
        }
        for (let i = 0; i < count; i++) out[4 * i + 3] = s;
        return;
    }
    const f = new Float32Array(vertexData, base * 16, count * 4);
    const u = new Uint32Array(vertexData, base * 16, count * 4);
    const direct = directStream(ctx, acc, count, 12);
    if (direct) {
        // Decode the 12-byte vertices into the tail of this slot's range, then widen them to 16 bytes
        // front to back: vertex i is written at 4i before the source of vertex i + 1 (at count + 3i + 3).
        ctx.decoder.decodeGltfBuffer(new Uint8Array(vertexData, base * 16 + count * 4, count * 12), count, 12, direct.source, direct.ext.mode, direct.ext.filter);
        for (let i = 0; i < count; i++) {
            const k = count + 3 * i, x = f[k], y = f[k + 1], z = f[k + 2];
            f[4 * i] = x; f[4 * i + 1] = y; f[4 * i + 2] = z; u[4 * i + 3] = s;
        }
        return;
    }
    const { array, step } = accessorArray(ctx, acc, Float32Array, 3);
    for (let i = 0, k = 0; i < count; i++, k += step) {
        f[4 * i] = array[k]; f[4 * i + 1] = array[k + 1]; f[4 * i + 2] = array[k + 2]; u[4 * i + 3] = s;
    }
}

function writeIndices(ctx, slot, acc, index16, index32) {
    const size = slot.indexKind === 1 ? 2 : 4, Ctor = size === 2 ? Uint16Array : Uint32Array;
    const target = size === 2 ? index16 : index32, count = slot.indexCount;
    const direct = directStream(ctx, acc, count, size);
    if (direct) {
        ctx.decoder.decodeGltfBuffer(new Uint8Array(target, slot.firstIndex * size, count * size), count, size, direct.source, direct.ext.mode, direct.ext.filter);
        return;
    }
    const out = new Ctor(target, slot.firstIndex * size, count);
    const { array, step } = accessorArray(ctx, acc, Ctor, 1);
    if (step === 1) out.set(array.subarray(0, count));
    else for (let i = 0; i < count; i++) out[i] = array[i * step];
}

// Area-weighted vertex normals per triangle slot, from positions scaled to world size; snorm8 x, y, z, 0.
function smoothNormals(page, vertexData, index16, index32, scales) {
    const normals = new ArrayBuffer(page.vertexCount * 4);
    const out = new Int8Array(normals);
    const pos = page.layout === 'q16' ? new Uint16Array(vertexData) : new Float32Array(vertexData);
    page.slots.forEach((slot, s) => {
        if (slot.mode !== 4) return;
        const nv = slot.vertexCount, base = slot.baseVertex;
        const [sx, sy, sz] = scales[s];
        const idx = slot.indexKind === 1 ? new Uint16Array(index16, slot.firstIndex * 2, slot.indexCount)
            : slot.indexKind === 2 ? new Uint32Array(index32, slot.firstIndex * 4, slot.indexCount) : null;
        const corners = idx ? idx.length : nv;
        const sum = new Float32Array(nv * 3);
        for (let t = 0; t + 2 < corners; t += 3) {
            const a = idx ? idx[t] : t, b = idx ? idx[t + 1] : t + 1, c = idx ? idx[t + 2] : t + 2;
            if (a >= nv || b >= nv || c >= nv) continue;
            const pa = (base + a) * 4, pb = (base + b) * 4, pc = (base + c) * 4;
            const ax = pos[pa] * sx, ay = pos[pa + 1] * sy, az = pos[pa + 2] * sz;
            const ux = pos[pb] * sx - ax, uy = pos[pb + 1] * sy - ay, uz = pos[pb + 2] * sz - az;
            const vx = pos[pc] * sx - ax, vy = pos[pc + 1] * sy - ay, vz = pos[pc + 2] * sz - az;
            const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;   // |n| = 2 * area
            sum[a * 3] += nx; sum[a * 3 + 1] += ny; sum[a * 3 + 2] += nz;
            sum[b * 3] += nx; sum[b * 3 + 1] += ny; sum[b * 3 + 2] += nz;
            sum[c * 3] += nx; sum[c * 3 + 1] += ny; sum[c * 3 + 2] += nz;
        }
        const snorm = (x) => Math.max(-127, Math.min(127, Math.round(x * 127)));
        for (let v = 0; v < nv; v++) {
            const x = sum[v * 3], y = sum[v * 3 + 1], z = sum[v * 3 + 2], len = Math.hypot(x, y, z);
            if (len > 0) {
                const o = (base + v) * 4;
                out[o] = snorm(x / len); out[o + 1] = snorm(y / len); out[o + 2] = snorm(z / len);
            }
        }
    });
    return normals;
}

function decodePage(ctx, page, origin, smooth) {
    const { json } = ctx;
    const q16 = page.layout === 'q16';
    const n = page.slots.length;
    const vertexData = new ArrayBuffer(page.vertexCount * VERTEX_BYTES[page.layout]);
    const index16 = page.index16Count ? new ArrayBuffer(pad4(page.index16Count * 2)) : null;
    const index32 = page.index32Count ? new ArrayBuffer(page.index32Count * 4) : null;
    const slotTable = new ArrayBuffer(n * 32);
    const tf = new Float32Array(slotTable), tu = new Uint32Array(slotTable);
    const slotDraw = new Uint32Array(n * 5);
    const slotNames = new Array(n), extras = new Array(n), scales = new Array(n);
    for (let s = 0; s < n; s++) {
        const slot = page.slots[s];
        const node = json.nodes[slot.node];
        const prim = json.meshes[node.mesh].primitives[slot.primitive];
        writePositions(ctx, slot, s, json.accessors[prim.attributes.POSITION], vertexData, q16);
        if (slot.indexKind) writeIndices(ctx, slot, json.accessors[prim.indices], index16, index32);
        const scale = node.scale || [1, 1, 1], translation = node.translation || [0, 0, 0];
        scales[s] = scale;
        for (let c = 0; c < 3; c++) {
            tf[s * 8 + c] = scale[c];
            tf[s * 8 + 4 + c] = translation[c] - origin[c];
        }
        tu[s * 8 + 3] = NO_FEATURE;
        tu[s * 8 + 7] = 0;
        const d = s * 5;
        slotDraw[d] = slot.mode;
        slotDraw[d + 1] = slot.indexKind;
        if (slot.indexKind) {
            slotDraw[d + 2] = slot.firstIndex; slotDraw[d + 3] = slot.indexCount; slotDraw[d + 4] = slot.baseVertex;
        } else {
            slotDraw[d + 2] = 0; slotDraw[d + 3] = slot.vertexCount; slotDraw[d + 4] = slot.baseVertex;
        }
        slotNames[s] = slotFeatureName(node.extras);
        extras[s] = JSON.stringify(node.extras ?? {});
    }
    const encoder = new TextEncoder();
    const parts = extras.map((text) => encoder.encode(text));
    const extrasOffsets = new Uint32Array(n + 1);
    for (let s = 0; s < n; s++) extrasOffsets[s + 1] = extrasOffsets[s] + parts[s].length;
    const extrasBytes = new Uint8Array(extrasOffsets[n]);
    parts.forEach((bytes, s) => extrasBytes.set(bytes, extrasOffsets[s]));
    return {
        layout: page.layout, vertexCount: page.vertexCount, slotCount: n,
        vertexData, index16, index32,
        normals: smooth ? smoothNormals(page, vertexData, index16, index32, scales) : null,
        slotTable, slotDraw, slotNames, extrasBytes, extrasOffsets,
    };
}

/**
 * Decode a planned tile into page payloads. `decoder` is a ready MeshoptDecoder.
 * Returns { pages, skipped, timing: { fetchMs: 0, parseMs: 0, decodeMs } }.
 */
export function decodeTile(json, bin, plan, { origin = [0, 0, 0], smooth = false } = {}, decoder) {
    const t0 = now();
    const ctx = { json, bin, decoder, views: new Map() };
    const pages = plan.pages.map((page) => decodePage(ctx, page, origin, smooth));
    return { pages, skipped: plan.skipped.slice(), timing: { fetchMs: 0, parseMs: 0, decodeMs: now() - t0 } };
}

function transferList(tile) {
    const list = [];
    for (const p of tile.pages) {
        for (const b of [p.vertexData, p.index16, p.index32, p.normals, p.slotTable,
            p.slotDraw.buffer, p.extrasBytes.buffer, p.extrasOffsets.buffer]) {
            if (b && !list.includes(b)) list.push(b);
        }
    }
    return list;
}

async function handleMessage(event) {
    const { id, url, origin, smooth } = event.data;
    try {
        await MeshoptDecoder.ready;
        const t0 = now();
        const response = await fetch(url);
        if (!response.ok) {
            self.postMessage({ id, ok: false, error: `HTTP ${response.status} for ${url}`, reason: 'http', status: response.status });
            return;
        }
        const buffer = await response.arrayBuffer();
        const t1 = now();
        const { json, bin } = parseGlb(buffer);
        const t2 = now();
        const tile = decodeTile(json, bin, planTile(json), { origin, smooth }, MeshoptDecoder);
        tile.timing.fetchMs = t1 - t0;
        tile.timing.parseMs = t2 - t1;
        self.postMessage({ id, ok: true, tile }, transferList(tile));
    } catch (e) {
        const reason = e instanceof UnsupportedTileError ? e.reason : 'other';
        self.postMessage({ id, ok: false, error: String((e && e.message) || e), reason, status: 0 });
    }
}

if (typeof WorkerGlobalScope !== 'undefined') {
    self.onmessage = handleMessage;
}
