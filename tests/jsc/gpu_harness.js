// JavaScriptCore harness for the WebGPU viewer's pure logic.
//
// Usage: jsc gpu_harness.js -- <viewer js folder> <fixture folder>
//
// Tests run inside one async function; check(name, ok, detail) records one `PASS <name>` or
// `FAIL <name> :: <detail>` line. An exception inside a test fails that test only.

const [jsDir, fx] = arguments;
const results = [];
const check = (name, ok, detail = '') => results.push(ok ? `PASS ${name}` : `FAIL ${name}${detail ? ' :: ' + detail : ''}`);

// Load a viewer module by file name: strip imports and `export` keywords, evaluate, return its exports
// (plus any `internals` named, undefined when the module does not define them).
function loadModule(file, internals = []) {
    let src = readFile(`${jsDir}/${file}`);
    src = src.replace(/^import\s[^;]*;\s*$/gm, '').replace(/import\.meta\.url/g, JSON.stringify(`http://h/js/${file}`));
    const names = [...src.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+(\w+)/gm)].map(m => m[1]);
    src = src.replace(/^export\s+/gm, '');
    const extra = internals.map(n => `${n}: typeof ${n} === 'undefined' ? undefined : ${n}`);
    return new Function(`${src}\nreturn { ${[...names, ...extra].join(', ')} };`)();
}

// Run one test; an exception becomes that test's FAIL line.
async function test(name, fn) {
    try { await fn(); } catch (e) { check(name, false, `threw ${e && e.stack || e}`); }
}

async function main() {
    const { DEFAULT_RENDERER, chooseRenderer, needsOldViewer, versionSuffix, withVersion, fallbackUrl, datasetUrl, pickPyramid, descriptorNames } = loadModule('GpuBootRules.js');
    const Q14 = { encodings: [{ format: 'glb', compression: 'meshopt-q14' }] };

    await test('boot', async () => {
        check('boot-forced-webgl', chooseRenderer({ search: '?renderer=webgl', hasGpu: true, hasAdapter: true, hasManifest: true, descriptor: Q14 }) === 'webgl');
        check('boot-no-gpu', chooseRenderer({ search: '?renderer=webgpu', hasGpu: false, hasAdapter: false, hasManifest: true, descriptor: Q14 }) === 'webgl');
        check('boot-no-adapter', chooseRenderer({ search: '?renderer=webgpu', hasGpu: true, hasAdapter: false, hasManifest: true, descriptor: Q14 }) === 'webgl');
        check('boot-no-manifest', chooseRenderer({ search: '?renderer=webgpu', hasGpu: true, hasAdapter: true, hasManifest: false, descriptor: null }) === 'webgl');
        check('boot-draco', chooseRenderer({ search: '?renderer=webgpu', hasGpu: true, hasAdapter: true, hasManifest: true, descriptor: { encodings: [{ format: 'glb', compression: 'draco' }] } }) === 'webgl');
        check('boot-volume', needsOldViewer({ assets: [{ role: 'raster', media_type: 'application/vnd.mudm.volume-bricks' }] }) === 'volume'
            && needsOldViewer({ assets: [{ role: 'volume' }] }) === 'volume'
            && needsOldViewer({ assets: [{ role: 'raster', media_type: 'image/png' }] }) === null);
        check('boot-optin', chooseRenderer({ search: '?pyramid=x&renderer=webgpu', hasGpu: true, hasAdapter: true, hasManifest: true, descriptor: Q14 }) === 'webgpu');
        check('boot-default', chooseRenderer({ search: '', hasGpu: true, hasAdapter: true, hasManifest: true, descriptor: Q14 }) === DEFAULT_RENDERER);
        check('boot-no-descriptor', chooseRenderer({ search: '?renderer=webgpu', hasGpu: true, hasAdapter: true, hasManifest: true, descriptor: null }) === 'webgpu');
        check('boot-version', versionSuffix('http://h/v/js/boot.js?v=1783633612') === '?v=1783633612' && versionSuffix('http://h/v/js/boot.js') === '');
        check('boot-with-version', withVersion('./GpuTileWorker.js', '?v=1') === './GpuTileWorker.js?v=1' && withVersion('./a.js', '') === './a.js');
        check('boot-fallback-url', fallbackUrl('http://h/v/?pyramid=flywire&select=all#x') === 'http://h/v/?pyramid=flywire&select=all&renderer=webgl#x'
            && fallbackUrl('http://h/v/?renderer=webgpu') === 'http://h/v/?renderer=webgl' && fallbackUrl('http://h/v/') === 'http://h/v/?renderer=webgl');
        check('boot-dataset-url', datasetUrl('http://h/v/?pyramid=a&renderer=webgpu&smooth=1', 'b') === 'http://h/v/?pyramid=b&smooth=1');
        check('boot-pick-pyramid', pickPyramid([{ id: 'a' }, { id: 'b' }], '?pyramid=b').id === 'b' && pickPyramid([{ id: 'a' }], '?pyramid=zz').id === 'a' && pickPyramid([], '') === null);
        check('boot-descriptor-names', JSON.stringify(descriptorNames({ tilejson: 'tilejson3d.json' })) === '["tilejson3d.json","tilejson.json"]');
    });

    let FT = {};
    try { FT = loadModule('GpuFeatureTable.js'); } catch (e) { check('ft-load', false, `threw ${e && e.stack || e}`); }
    const { NO_FEATURE, HIGHLIGHT_BIT, parseColor, resolveFeatureName, GpuFeatureTable } = FT;
    const FI = { a: { color: '#ff0000', kind: 'x' }, b: { kind: 'y' }, c: { color: 'not-a-colour', kind: 'x' } };
    let t = null;
    await test('ft-construct', async () => { t = new GpuFeatureTable(FI); });
    let v0 = 0;
    await test('ft-ids', async () => check('ft-ids', t.count === 3 && t.idOf('a') === 0 && t.idOf('c') === 2 && t.idOf('zz') === NO_FEATURE && t.nameOf(1) === 'b' && t.nameOf(9) === null));
    await test('ft-base-colours', async () => check('ft-base-colours', t.state[0] === 0x0000ff && t.state[1] === 0xcccccc && t.state[2] === 0xcccccc));
    await test('ft-highlight', async () => {
        v0 = t.version; t.setHighlight('a', true);
        check('ft-highlight', t.state[0] === (0x0000ff | HIGHLIGHT_BIT) && t.version === v0 + 1);
    });
    await test('ft-colour-by', async () => {
        t.setColorBy('kind', new Map([['x', '#00ff00']]));
        check('ft-colour-by', (t.state[0] & 0xffffff) === 0x00ff00 && (t.state[0] & HIGHLIGHT_BIT) !== 0 && (t.state[1] & 0xffffff) === 0x555555);
    });
    await test('ft-colour-reset', async () => {
        t.setHighlight('a', false); t.setColorBy(null, null);
        check('ft-colour-reset', t.state[0] === 0x0000ff);
    });
    await test('ft-highlight-unknown', async () => check('ft-highlight-unknown', (t.setHighlight('zz', true), true)));
    await test('ft-parse-hsl', async () => check('ft-parse-hsl', String(parseColor('hsl(240, 75%, 52%)')) === '41,41,224' && String(parseColor('hsl(0, 75%, 52%)')) === '224,41,41'));
    await test('ft-parse-forms', async () => check('ft-parse-forms', String(parseColor('#abc')) === '170,187,204' && String(parseColor('rgb(1, 2, 3)')) === '1,2,3' && parseColor('wat') === null && parseColor(undefined) === null));
    await test('ft-name-rule', async () => check('ft-name-rule', resolveFeatureName({ name: 'n1' }) === 'n1' && resolveFeatureName({ name: 'feature_7', acronym: 'ACR' }) === 'ACR'
        && resolveFeatureName({ instance: 'i' }) === 'i' && resolveFeatureName({ body_id: 42 }) === '42' && resolveFeatureName(null) === '' && resolveFeatureName({ name: 'feature_7' }) === ''));

    await workerChecks(FT);
    await loaderChecks();
    await storeChecks(FT);
    await drawListChecks();
    await rendererChecks(FT);
    await pickChecks(FT);
    await cardChecks();
    await drawChecks();
    await sliceChecks();
    await overviewChecks();
    await colourByChecks();
    await screenshotChecks();
    await switchQueueChecks();
    await switchMainChecks();
    await staleColumnChecks();
    await recolourParseChecks(FT);
    await storeFrustumMemoChecks(FT);
    await storeFixChecks(FT);
    await bootFixChecks();
    await mainFixChecks();
}

// ---------------------------------------------------------------------------------------------
// Tile worker (GpuTileWorker.js)
// ---------------------------------------------------------------------------------------------

// jsc has no TextEncoder/TextDecoder: UTF-8 stand-ins.
function installUtf8() {
    if (typeof globalThis.TextEncoder === 'undefined') {
        globalThis.TextEncoder = class {
            encode(str = '') {
                const out = [];
                for (let i = 0; i < str.length; i++) {
                    const c = str.codePointAt(i);
                    if (c > 0xffff) i++;
                    if (c < 0x80) out.push(c);
                    else if (c < 0x800) out.push(0xc0 | c >> 6, 0x80 | c & 63);
                    else if (c < 0x10000) out.push(0xe0 | c >> 12, 0x80 | c >> 6 & 63, 0x80 | c & 63);
                    else out.push(0xf0 | c >> 18, 0x80 | c >> 12 & 63, 0x80 | c >> 6 & 63, 0x80 | c & 63);
                }
                return new Uint8Array(out);
            }
        };
    }
    if (typeof globalThis.TextDecoder === 'undefined') {
        globalThis.TextDecoder = class {
            decode(input) {
                const b = input instanceof ArrayBuffer ? new Uint8Array(input)
                    : new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
                let s = '', codes = [];
                for (let i = 0; i < b.length;) {
                    const x = b[i++];
                    let c;
                    if (x < 0x80) c = x;
                    else if (x < 0xe0) c = (x & 31) << 6 | b[i++] & 63;
                    else if (x < 0xf0) c = (x & 15) << 12 | (b[i++] & 63) << 6 | b[i++] & 63;
                    else c = (x & 7) << 18 | (b[i++] & 63) << 12 | (b[i++] & 63) << 6 | b[i++] & 63;
                    codes.push(c);
                    if (codes.length >= 8192) { s += String.fromCodePoint(...codes); codes = []; }
                }
                return s + String.fromCodePoint(...codes);
            }
        };
    }
}

// The vendored decoder ends with `export { MeshoptDecoder };`: cut it and evaluate the rest.
function loadMeshoptDecoder() {
    const src = readFile(`${jsDir}/vendor/three/examples/jsm/libs/meshopt_decoder.module.js`)
        .replace(/^export\s*\{[^}]*\};?\s*$/m, '');
    return new Function(`${src}\nreturn MeshoptDecoder;`)();
}

let W = {};          // GpuTileWorker.js exports
let DEC = null;      // MeshoptDecoder, ready
const loadErrors = {};

// A GLB from a JSON object and a binary chunk (omitted when empty).
function makeGlb(json, bin = new Uint8Array(0)) {
    const text = new TextEncoder().encode(JSON.stringify(json));
    const jsonLen = (text.length + 3) & ~3, binLen = (bin.length + 3) & ~3;
    const total = 20 + jsonLen + (bin.length ? 8 + binLen : 0);
    const out = new Uint8Array(total), dv = new DataView(out.buffer);
    dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jsonLen, true); dv.setUint32(16, 0x4e4f534a, true);
    out.fill(0x20, 20, 20 + jsonLen); out.set(text, 20);
    if (bin.length) {
        dv.setUint32(20 + jsonLen, binLen, true); dv.setUint32(24 + jsonLen, 0x004e4942, true);
        out.set(bin, 28 + jsonLen);
    }
    return out.buffer;
}

// glTF JSON + binary from mesh specs. Spec: { extras, node, positions, stride, indices, mode } or
// { extras, node, primitives: [{ positions, stride, indices, mode }, …] }; a spec without either is a node without a mesh.
const componentTypeOf = a => a instanceof Float32Array ? 5126 : a instanceof Uint32Array ? 5125
    : a instanceof Uint16Array ? 5123 : a instanceof Int8Array ? 5120 : 5121;
function synth(specs) {
    const json = { asset: { version: '2.0' }, buffers: [{ byteLength: 0 }], bufferViews: [], accessors: [], meshes: [], nodes: [] };
    const parts = [];
    let len = 0;
    const accessor = (arr, type, count, stride) => {
        const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
        json.bufferViews.push(Object.assign({ buffer: 0, byteOffset: len, byteLength: bytes.length }, stride ? { byteStride: stride } : {}));
        json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: componentTypeOf(arr), count, type });
        parts.push([len, bytes]);
        len = (len + bytes.length + 3) & ~3;
        return json.accessors.length - 1;
    };
    for (const s of specs) {
        const extras = s.extras ? { extras: s.extras } : {};
        if (!s.positions && !s.primitives) { json.nodes.push(Object.assign({}, extras, s.node)); continue; }
        const primitives = (s.primitives || [s]).map(p => {
            const perVertex = p.stride ? p.stride / p.positions.BYTES_PER_ELEMENT : 3;
            const prim = { attributes: { POSITION: accessor(p.positions, 'VEC3', p.positions.length / perVertex, p.stride) } };
            if (p.indices) prim.indices = accessor(p.indices, 'SCALAR', p.indices.length);
            if (p.mode !== undefined) prim.mode = p.mode;
            return prim;
        });
        json.meshes.push({ primitives });
        json.nodes.push(Object.assign({ mesh: json.meshes.length - 1 }, extras, s.node));
    }
    const bin = new Uint8Array(len);
    for (const [at, bytes] of parts) bin.set(bytes, at);
    json.buffers[0].byteLength = len;
    return { json, bin };
}

// parseGlb + planTile + decodeTile with the real decoder; a string is a GLB file path.
function decodeAll(src, opts) {
    const buffer = typeof src === 'string' ? readFile(src, 'binary').buffer : src;
    const { json, bin } = W.parseGlb(buffer);
    return W.decodeTile(json, bin, W.planTile(json), opts, DEC);
}

// The helpers below read the payload only through its documented byte layout.
const drawOf = (p, s) => { const d = p.slotDraw; return { mode: d[s * 5], kind: d[s * 5 + 1], first: d[s * 5 + 2], count: d[s * 5 + 3], base: d[s * 5 + 4] }; };

// Vertex range [start, end) of each slot: slots own consecutive vertex runs starting at their base vertex.
function slotRanges(p) {
    const order = [...Array(p.slotCount).keys()].sort((a, b) => drawOf(p, a).base - drawOf(p, b).base);
    const ranges = new Array(p.slotCount);
    order.forEach((s, k) => { ranges[s] = [drawOf(p, s).base, k + 1 < order.length ? drawOf(p, order[k + 1]).base : p.vertexCount]; });
    return ranges;
}

// Per feature name: { triangles, box: [minX, minY, minZ, maxX, maxY, maxZ], area } in world coordinates.
function geom(payload, origin) {
    const out = {};
    for (const p of payload.pages) {
        const pos = p.layout === 'q16' ? new Uint16Array(p.vertexData) : new Float32Array(p.vertexData);
        const st = new Float32Array(p.slotTable);
        const i16 = p.index16 ? new Uint16Array(p.index16) : null, i32 = p.index32 ? new Uint32Array(p.index32) : null;
        const t = new Float64Array(9);
        for (let s = 0; s < p.slotCount; s++) {
            const { mode, kind, first, count, base } = drawOf(p, s);
            const g = out[p.slotNames[s]] || (out[p.slotNames[s]] = { triangles: 0, box: [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], area: 0 });
            const sc = [st[s * 8], st[s * 8 + 1], st[s * 8 + 2]];
            const off = [st[s * 8 + 4] + origin[0], st[s * 8 + 5] + origin[1], st[s * 8 + 6] + origin[2]];
            for (let k = 0; k < count; k++) {
                const v = base + (kind === 1 ? i16[first + k] : kind === 2 ? i32[first + k] : first + k);
                const r = (k % 3) * 3;
                for (let c = 0; c < 3; c++) {
                    const w = pos[v * 4 + c] * sc[c] + off[c];
                    t[r + c] = w;
                    if (w < g.box[c]) g.box[c] = w;
                    if (w > g.box[c + 3]) g.box[c + 3] = w;
                }
                if (mode === 4 && r === 6) {
                    const ax = t[3] - t[0], ay = t[4] - t[1], az = t[5] - t[2], bx = t[6] - t[0], by = t[7] - t[1], bz = t[8] - t[2];
                    g.area += 0.5 * Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
                    g.triangles++;
                }
            }
        }
    }
    return out;
}

function findSlot(payload, name) {
    for (let pi = 0; pi < payload.pages.length; pi++) {
        const s = payload.pages[pi].slotNames.indexOf(name);
        if (s >= 0) return [pi, s];
    }
    throw new Error(`no slot named ${name}`);
}
function propsOfSlot(payload, pageIndex, slot) {
    const p = payload.pages[pageIndex], o = p.extrasOffsets;
    return JSON.parse(new TextDecoder().decode(p.extrasBytes.subarray(o[slot], o[slot + 1])));
}
const propsOf = (payload, name) => propsOfSlot(payload, ...findSlot(payload, name));
const indexKindOf = (payload, name) => { const [pi, s] = findSlot(payload, name); return drawOf(payload.pages[pi], s).kind; };

function everyVertexCarriesItsSlot(payload) {
    return payload.pages.every(p => {
        const field = p.layout === 'q16' ? new Uint16Array(p.vertexData) : new Uint32Array(p.vertexData);
        const ranges = slotRanges(p);
        if (p.slotCount && Math.min(...ranges.map(r => r[0])) !== 0) return false;
        return ranges.every(([a, b], s) => { for (let v = a; v < b; v++) if (field[v * 4 + 3] !== s) return false; return true; });
    });
}

function everyIndexBelowVertexCount(payload) {
    return payload.pages.every(p => {
        const i16 = p.index16 ? new Uint16Array(p.index16) : null, i32 = p.index32 ? new Uint32Array(p.index32) : null;
        return slotRanges(p).every(([a, b], s) => {
            const { kind, first, count } = drawOf(p, s);
            if (kind === 0) return first + count <= b - a;
            const idx = kind === 1 ? i16 : i32;
            if (first + count > idx.length) return false;
            for (let k = first; k < first + count; k++) if (idx[k] >= b - a) return false;
            return true;
        });
    });
}

// Every vertex of the named feature has the snorm8 normal (x, y, z, 0) within `tol` of `want`.
function normalsAre(payload, name, want, tol) {
    let seen = 0;
    for (const p of payload.pages) {
        const n = new Int8Array(p.normals);
        const ranges = slotRanges(p);
        for (let s = 0; s < p.slotCount; s++) {
            if (p.slotNames[s] !== name) continue;
            for (let v = ranges[s][0]; v < ranges[s][1]; v++) {
                if (n[v * 4 + 3] !== 0 || want.some((c, i) => Math.abs(n[v * 4 + i] - c) > tol)) return false;
                seen++;
            }
        }
    }
    return seen > 0;
}
// The fixture grids are counter-clockwise seen from +z, so every vertex normal is (0, 0, 127).
const flatGridNormalsAreZ = (payload, name) => normalsAre(payload, name, [0, 0, 127], 1);

const maxAbsDiff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const throws = fn => { try { fn(); return false; } catch (e) { return true; } };
const reasonOf = fn => { try { fn(); return null; } catch (e) { return e instanceof W.UnsupportedTileError ? e.reason : `not an UnsupportedTileError: ${e}`; } };

// One worker check: fails (with the load errors) when the module or decoder is missing.
async function wtest(name, fn) {
    try {
        if (!W.decodeTile) throw new Error('GpuTileWorker.js did not load');
        if (!DEC) throw new Error('meshopt decoder did not load');
        await fn();
    } catch (e) {
        const errs = Object.entries(loadErrors).map(([k, v]) => `${k}: ${v}`).join('; ');
        check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n')[0]}${errs ? ` [load errors: ${errs}]` : ''}`);
    }
}

// Synthetic tiles. q16 positions use stride 8 (x, y, z, pad), as the pipeline writes them.
const q16Tri = () => new Uint16Array([0, 0, 0, 0, 100, 0, 0, 0, 0, 100, 0, 0]);
const f32Tri = () => new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
const q16Five = () => ({ positions: new Uint16Array(5 * 4), stride: 8, indices: new Uint16Array([0, 1, 2, 2, 3, 4]) });
const TWO_MESHES_JSON = synth([{ extras: { name: 'a' }, ...q16Five() }, { extras: { name: 'b' }, ...q16Five() }]).json;
const THREE_MESHES_JSON = synth(['a', 'b', 'c'].map(name => ({ extras: { name }, positions: q16Tri(), stride: 8 }))).json;
const MIXED_JSON = synth([{ extras: { name: 'q' }, positions: q16Tri(), stride: 8 }, { extras: { name: 'f' }, positions: f32Tri() }]).json;
const BIG_AND_SMALL_JSON = synth([{ extras: { name: 'big' }, positions: new Uint16Array(100 * 4), stride: 8 },
    { extras: { name: 'small' }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) }]).json;
const LINES_POINTS = synth([{ extras: { name: 'l' }, positions: new Float32Array([0, 0, 0, 1, 1, 1]), indices: new Uint16Array([0, 1]), mode: 1 },
    { extras: { name: 'p' }, positions: f32Tri(), mode: 0 }]);
const LINES_POINTS_JSON = LINES_POINTS.json, LINES_POINTS_BIN = LINES_POINTS.bin;
const ROTATED_NODE_JSON = synth([{ extras: { name: 'r' }, positions: q16Tri(), stride: 8, node: { rotation: [0, 0, 0.7071068, 0.7071068] } }]).json;
const INT8_POSITION_JSON = synth([{ extras: { name: 'i8' }, positions: new Int8Array(12), stride: 4 }]).json;
const MODE5_JSON = synth([{ extras: { name: 's' }, positions: q16Tri(), stride: 8, mode: 5 }]).json;
const ACRONYM = synth([{ extras: { name: 'feature_7', acronym: 'ACR' }, node: { name: 'feature_7' }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) }]);
const ACRONYM_JSON = ACRONYM.json, ACRONYM_BIN = ACRONYM.bin;
const NO_EXTRAS = synth([{ positions: f32Tri() }]);
const NO_EXTRAS_JSON = NO_EXTRAS.json, NO_EXTRAS_BIN = NO_EXTRAS.bin;
// Quantized triangle (0,0,0), (100,0,0), (0,100,100) under node scale (1, 1, 0.01): in world size it is
// nearly flat, normal ≈ (0, -0.01, 1) → snorm (0, -1, 127); unscaled it would be (0, -90, 90).
const SCALED = synth([{ extras: { name: 'tilted' }, node: { scale: [1, 1, 0.01] }, positions: new Uint16Array([0, 0, 0, 0, 100, 0, 0, 0, 0, 100, 100, 0]), stride: 8 }]);
// Mesh node 'kid' under a parent with a translation, under a grandparent with a scale (via a plain
// parent), and under a parent without any transform.
const PARENT_MOVED_JSON = synth([{ node: { translation: [5, 0, 0], children: [1] } }, { extras: { name: 'kid' }, positions: q16Tri(), stride: 8 }]).json;
const GRANDPARENT_SCALED_JSON = synth([{ node: { scale: [2, 2, 2], children: [1] } }, { node: { name: 'group', children: [2] } },
    { extras: { name: 'kid' }, positions: q16Tri(), stride: 8 }]).json;
const PARENT_PLAIN_JSON = synth([{ node: { name: 'group', children: [1] } }, { extras: { name: 'kid' }, positions: q16Tri(), stride: 8 }]).json;
// A node without a mesh, then one mesh with three primitives (two quantized, one float).
const MULTI = synth([{ extras: { name: 'group' } },
    { extras: { name: 'm' }, primitives: [{ positions: q16Tri(), stride: 8 }, { positions: f32Tri() }, { positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) }] }]);

// A one-triangle tile whose bufferView `view` (0: positions, 1: indices) is a meshopt stream with this mode
// and filter (the filter key is left out when undefined). Plan-only: no binary is needed.
function meshoptJson(view, mode, filter) {
    const json = synth([{ extras: { name: 'mo' }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) }]).json;
    const bv = json.bufferViews[view];
    bv.extensions = { EXT_meshopt_compression: Object.assign({ buffer: 0, byteOffset: bv.byteOffset, byteLength: bv.byteLength,
        byteStride: view === 0 ? 8 : 2, count: 3, mode }, filter === undefined ? {} : { filter }) };
    return json;
}

async function workerChecks(FT) {
    installUtf8();
    try { DEC = loadMeshoptDecoder(); await DEC.ready; } catch (e) { DEC = null; loadErrors.decoder = String(e); }
    try { W = loadModule('GpuTileWorker.js', ['slotFeatureName']); } catch (e) { W = {}; loadErrors.module = String(e); }
    const { parseGlb, planTile } = W;

    const tilePath = ds => `${fx}/tiles/${ds}/3dtiles/0/0/0/0.glb`;
    const Q14_TILE = tilePath('q14');
    const O = { origin: [0, 0, 0], smooth: false };
    let EXPECTED = null;
    try { EXPECTED = JSON.parse(readFile(`${fx}/tiles/expected.json`)); } catch (e) { loadErrors.expected = String(e); }
    const P = {}, G = {};
    for (const ds of ['raw', 'mo', 'q14']) {
        if (!W.decodeTile || !DEC) break;
        try { P[ds] = decodeAll(tilePath(ds), { origin: [50, 50, 50], smooth: false }); G[ds] = geom(P[ds], [50, 50, 50]); }
        catch (e) { loadErrors[ds] = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    }

    // real tiles
    for (const ds of ['raw', 'mo', 'q14']) {
        await wtest(`worker-${ds}-features`, () => { const g = G[ds]; check(`worker-${ds}-features`, g.grid_a.triangles === 3200 && g.grid_b.triangles === 180000 && g.tri_c.triangles === 1, JSON.stringify(g)); });
        await wtest(`worker-${ds}-box`, () => { const g = G[ds]; check(`worker-${ds}-box`, ['grid_a', 'grid_b'].every(n => maxAbsDiff(g[n].box, EXPECTED[n].box) < 0.05), JSON.stringify(g)); });
        await wtest(`worker-${ds}-area`, () => { const g = G[ds]; check(`worker-${ds}-area`, ['grid_a', 'grid_b'].every(n => Math.abs(g[n].area / EXPECTED[n].area - 1) < 0.02), JSON.stringify(g)); });
    }
    await wtest('worker-layouts', () => check('worker-layouts', P.raw.pages.every(p => p.layout === 'f32') && P.mo.pages.every(p => p.layout === 'f32') && P.q14.pages.every(p => p.layout === 'q16')));
    await wtest('worker-index-kinds', () => check('worker-index-kinds', indexKindOf(P.q14, 'grid_a') === 1 && indexKindOf(P.q14, 'grid_b') === 2 && indexKindOf(P.raw, 'grid_a') === 2));
    await wtest('worker-slot-in-vertex', () => check('worker-slot-in-vertex', everyVertexCarriesItsSlot(P.q14) && everyVertexCarriesItsSlot(P.raw)));
    await wtest('worker-indices-in-range', () => check('worker-indices-in-range', everyIndexBelowVertexCount(P.q14) && everyIndexBelowVertexCount(P.raw)));
    await wtest('worker-padding', () => check('worker-padding', P.q14.pages.every(p => (!p.index16 || p.index16.byteLength % 4 === 0) && p.slotTable.byteLength === p.slotCount * 32 && p.slotDraw.length === p.slotCount * 5)));
    await wtest('worker-feature-id-unset', () => check('worker-feature-id-unset', new Uint32Array(P.q14.pages[0].slotTable)[3] === 0xFFFFFFFF));
    await wtest('worker-extras', () => check('worker-extras', P.q14.pages.every(p => p.extrasOffsets.length === p.slotCount + 1)
        && propsOf(P.q14, 'grid_a').kind === 'x' && propsOf(P.q14, 'grid_a').name === 'grid_a'));
    await wtest('worker-origin', () => check('worker-origin', maxAbsDiff(geom(decodeAll(Q14_TILE, { origin: [0, 0, 0], smooth: false }), [0, 0, 0]).grid_a.box, EXPECTED.grid_a.box) < 0.05));
    await wtest('worker-smooth-normals', () => {
        const S = decodeAll(Q14_TILE, { origin: [50, 50, 50], smooth: true });
        check('worker-smooth-normals', S.pages.every(p => p.normals && p.normals.byteLength === p.vertexCount * 4) && flatGridNormalsAreZ(S, 'grid_a'));
    });
    await wtest('worker-no-normals-by-default', () => check('worker-no-normals-by-default', P.q14.pages.every(p => p.normals === null)));
    // payload buffers are separate, whole ArrayBuffers (each can be transferred on its own)
    await wtest('worker-own-buffers', () => {
        const S = decodeAll(Q14_TILE, { origin: [50, 50, 50], smooth: true });
        const bufs = [...P.q14.pages, ...P.raw.pages, ...S.pages].flatMap(p => [p.vertexData, p.index16, p.index32, p.normals, p.slotTable,
            p.slotDraw.buffer, p.extrasBytes.buffer, p.extrasOffsets.buffer].filter(Boolean));
        const whole = [...P.q14.pages, ...S.pages].every(p => [p.slotDraw, p.extrasBytes, p.extrasOffsets].every(a => a.byteOffset === 0 && a.byteLength === a.buffer.byteLength));
        check('worker-own-buffers', bufs.every(b => b instanceof ArrayBuffer) && new Set(bufs).size === bufs.length && whole);
    });
    await wtest('worker-timing', () => { const t = P.q14.timing; check('worker-timing', t.fetchMs === 0 && t.parseMs === 0 && typeof t.decodeMs === 'number' && t.decodeMs >= 0, JSON.stringify(t)); });

    // synthetic GLBs built in the harness with makeGlb(json, bin)
    await wtest('worker-split-bytes', () => check('worker-split-bytes', planTile(TWO_MESHES_JSON, { maxBytes: 64 }).pages.length === 2));
    await wtest('worker-split-slots', () => check('worker-split-slots', planTile(THREE_MESHES_JSON, { maxSlots: 2 }).pages.map(p => p.slots.length).join() === '2,1'));
    await wtest('worker-layout-pages', () => check('worker-layout-pages', planTile(MIXED_JSON).pages.map(p => p.layout).sort().join() === 'f32,q16'));
    await wtest('worker-base-offsets', () => check('worker-base-offsets', (() => { const s = planTile(TWO_MESHES_JSON).pages[0].slots; return s[0].baseVertex === 0 && s[1].baseVertex === s[0].vertexCount && s[1].firstIndex === s[0].indexCount; })()));
    await wtest('worker-oversize-skipped', () => check('worker-oversize-skipped', (() => { const r = planTile(BIG_AND_SMALL_JSON, { maxBytes: 64 }); return r.skipped.join() === 'big' && r.pages.length === 1 && r.pages[0].slots.length === 1; })()));
    await wtest('worker-lines-points', () => check('worker-lines-points', (() => { const d = decodeAll(makeGlb(LINES_POINTS_JSON, LINES_POINTS_BIN), O).pages[0].slotDraw; return d[0] === 1 && d[5] === 0 && d[6] === 0; })()));   // slot 0: lines; slot 1: points, not indexed
    await wtest('worker-empty', () => check('worker-empty', decodeAll(makeGlb({ asset: { version: '2.0' }, nodes: [] }, new Uint8Array(0)), O).pages.length === 0));
    await wtest('worker-not-glb', () => check('worker-not-glb', throws(() => parseGlb(new ArrayBuffer(8)))));
    await wtest('worker-draco', () => check('worker-draco', reasonOf(() => planTile({ extensionsUsed: ['KHR_draco_mesh_compression'], nodes: [] })) === 'draco'));
    await wtest('worker-rotation', () => check('worker-rotation', reasonOf(() => planTile(ROTATED_NODE_JSON)) === 'transform'));
    await wtest('worker-byte-positions', () => check('worker-byte-positions', reasonOf(() => planTile(INT8_POSITION_JSON)) === 'accessor'));
    await wtest('worker-strip-mode', () => check('worker-strip-mode', reasonOf(() => planTile(MODE5_JSON)) === 'mode'));
    await wtest('worker-name-rule', () => check('worker-name-rule', decodeAll(makeGlb(ACRONYM_JSON, ACRONYM_BIN), O).pages[0].slotNames[0] === 'ACR'));
    await wtest('worker-no-extras', () => check('worker-no-extras', JSON.stringify(propsOfSlot(decodeAll(makeGlb(NO_EXTRAS_JSON, NO_EXTRAS_BIN), O), 0, 0)) === '{}'));
    // a node without a mesh is skipped; each primitive of a mesh is its own slot with the node's name
    await wtest('worker-multi-primitive', () => {
        const plan = planTile(MULTI.json), slots = plan.pages.flatMap(p => p.slots);
        const d = decodeAll(makeGlb(MULTI.json, MULTI.bin), O), g = geom(d, [0, 0, 0]);
        check('worker-multi-primitive', slots.length === 3 && slots.every(s => s.node === 1)
            && d.pages.flatMap(p => p.slotNames).join() === 'm,m,m' && g.m.triangles === 3, JSON.stringify(g));
    });
    // a mesh node below any ancestor with a transform is refused; below a plain parent it is planned as usual
    await wtest('worker-parent-transform', () => {
        const plan = planTile(PARENT_PLAIN_JSON);
        check('worker-parent-transform', reasonOf(() => planTile(PARENT_MOVED_JSON)) === 'transform'
            && reasonOf(() => planTile(GRANDPARENT_SCALED_JSON)) === 'transform'
            && plan.skipped.length === 0 && plan.pages.length === 1 && plan.pages[0].slots.length === 1 && plan.pages[0].slots[0].node === 1,
            JSON.stringify({ moved: reasonOf(() => planTile(PARENT_MOVED_JSON)), grand: reasonOf(() => planTile(GRANDPARENT_SCALED_JSON)), plain: plan }));
    });
    // drift guard: the worker's copy of the name rule (slotFeatureName) gives ft-name-rule's answers and
    // agrees with GpuFeatureTable's resolveFeatureName on those cases and a few more
    await wtest('worker-name-rule-matches-table', () => {
        const workerRule = W.slotFeatureName, tableRule = FT.resolveFeatureName;
        if (typeof workerRule !== 'function') throw new Error('the worker copy of the name rule (slotFeatureName) is not reachable');
        if (typeof tableRule !== 'function') throw new Error('GpuFeatureTable.js resolveFeatureName is not reachable');
        const cases = [[{ name: 'n1' }, 'n1'], [{ name: 'feature_7', acronym: 'ACR' }, 'ACR'], [{ instance: 'i' }, 'i'],
            [{ body_id: 42 }, '42'], [null, ''], [{ name: 'feature_7' }, '']];
        const more = [undefined, {}, { name: '', acronym: 'A' }, { name: 'feature_x' }, { body_id: 0 },
            { instance: 'i', body_id: 5 }, { name: 'feature_12', instance: 'in' }, { name: 'feature_3', body_id: 9 },
            { name: 'feature_', acronym: 'A' }, { name: 'my_feature_3', acronym: 'A' }, { name: 'feature_3a', acronym: 'A' }];
        const wrong = cases.filter(([p, want]) => workerRule(p) !== want).map(([p, want]) => ({ props: p, want, got: workerRule(p) }));
        const differ = [...cases.map(c => c[0]), ...more].filter(p => workerRule(p) !== tableRule(p))
            .map(p => ({ props: p, worker: workerRule(p), table: tableRule(p) }));
        check('worker-name-rule-matches-table', wrong.length === 0 && differ.length === 0, JSON.stringify({ wrong, differ }));
    });
    // a meshopt stream with an unknown filter or mode is refused while planning, before any decode
    await wtest('worker-meshopt-unknown-filter', () => {
        const r = {
            positionFilter: reasonOf(() => planTile(meshoptJson(0, 'ATTRIBUTES', 'BOGUS'))),
            positionMode: reasonOf(() => planTile(meshoptJson(0, 'BOGUS', 'NONE'))),
            indexFilter: reasonOf(() => planTile(meshoptJson(1, 'TRIANGLES', 'BOGUS'))),
            indexMode: reasonOf(() => planTile(meshoptJson(1, 'BOGUS', undefined))),
            knownNone: reasonOf(() => planTile(meshoptJson(0, 'ATTRIBUTES', 'NONE'))),
            knownAbsent: reasonOf(() => planTile(meshoptJson(0, 'ATTRIBUTES', undefined))),
            knownIndices: reasonOf(() => planTile(meshoptJson(1, 'INDICES', undefined))),
            knownExp: reasonOf(() => planTile(meshoptJson(0, 'ATTRIBUTES', 'EXPONENTIAL'))),
        };
        check('worker-meshopt-unknown-filter', r.positionFilter === 'accessor' && r.positionMode === 'accessor' && r.indexFilter === 'accessor'
            && r.indexMode === 'accessor' && r.knownNone === null && r.knownAbsent === null && r.knownIndices === null && r.knownExp === null, JSON.stringify(r));
    });
    // slotDraw of an unindexed slot: first 0, count = its vertex count, baseVertex = its first vertex
    await wtest('worker-unindexed-draw', () => {
        const d = decodeAll(makeGlb(LINES_POINTS_JSON, LINES_POINTS_BIN), O).pages[0].slotDraw;
        check('worker-unindexed-draw', [...d].join() === '1,1,0,2,0,0,0,0,3,2', [...d].join());
    });
    // smooth normals take the node scale into account before the cross product
    await wtest('worker-normals-world-scale', () => {
        const d = decodeAll(makeGlb(SCALED.json, SCALED.bin), { origin: [0, 0, 0], smooth: true });
        check('worker-normals-world-scale', normalsAre(d, 'tilted', [0, -1, 127], 1), [...new Int8Array(d.pages[0].normals)].join());
    });
    // tri_c sits in a plain bufferView in every tile (q14: u16 with byteStride 8; raw and mo: tight f32)
    await wtest('worker-plain-views', () => check('worker-plain-views', ['raw', 'mo', 'q14'].every(ds =>
        maxAbsDiff(G[ds].tri_c.box, EXPECTED.tri_c.box) < 0.05 && Math.abs(G[ds].tri_c.area / EXPECTED.tri_c.area - 1) < 0.02),
        JSON.stringify(['raw', 'mo', 'q14'].map(ds => G[ds] && G[ds].tri_c))));
    // extensionsRequired, read from a synthetic GLB: anything but EXT_meshopt_compression and KHR_mesh_quantization is
    // refused with reason 'extension' (Draco keeps 'draco'); those two, and an unknown extension that is only used, plan
    await wtest('worker-required-extension', () => {
        const planOf = (used, required) => () => planTile(parseGlb(makeGlb(Object.assign({}, ONE_TRI.json,
            { extensionsUsed: used, extensionsRequired: required }), ONE_TRI.bin)).json);
        const r = {
            unknownRequired: reasonOf(planOf(['KHR_materials_variants'], ['KHR_materials_variants'])),
            oneUnknownOfThree: reasonOf(planOf(['EXT_meshopt_compression', 'KHR_mesh_quantization', 'EXT_mesh_gpu_instancing'],
                ['EXT_meshopt_compression', 'KHR_mesh_quantization', 'EXT_mesh_gpu_instancing'])),
            dracoRequired: reasonOf(planOf(['KHR_draco_mesh_compression'], ['KHR_draco_mesh_compression'])),
            knownRequired: reasonOf(planOf(['EXT_meshopt_compression', 'KHR_mesh_quantization'], ['EXT_meshopt_compression', 'KHR_mesh_quantization'])),
            unknownUsedOnly: reasonOf(planOf(['KHR_materials_variants'], undefined)),
        };
        check('worker-required-extension', r.unknownRequired === 'extension' && r.oneUnknownOfThree === 'extension' && r.dracoRequired === 'draco'
            && r.knownRequired === null && r.unknownUsedOnly === null, JSON.stringify(r));
    });
}
const ONE_TRI = synth([{ extras: { name: 'one' }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) }]);

// ---------------------------------------------------------------------------------------------
// Tile loader (GpuTileLoader.js)
async function loaderChecks() {
    let L = null, loadError = null;
    try {
        globalThis.withVersion = loadModule('GpuBootRules.js').withVersion;
        globalThis.URL = function (rel, base) { this.href = String(base).replace(/[^/]*$/, '') + String(rel).replace(/^\.\//, ''); };
        globalThis.URL.prototype.toString = function () { return this.href; };
        L = loadModule('GpuTileLoader.js');
    } catch (e) { loadError = String(e); }
    // a test cannot pass without running the loader: every check goes through ltest
    const ltest = async (name, fn) => {
        try {
            if (!L || !L.GpuTileLoader) throw new Error(`GpuTileLoader.js did not load${loadError ? ': ' + loadError : ''}`);
            await fn();
        } catch (e) { check(name, false, `threw ${e && e.stack || e}`); }
    };
    // fake Worker: records constructor args, posted messages and terminate(); replies are delivered by the test
    const makeFake = () => {
        const FAKE = { instances: [] };
        FAKE.Ctor = class {
            constructor(url, options) { this.url = url; this.options = options; this.posted = []; this.terminated = false; this.listeners = {}; FAKE.instances.push(this); }
            postMessage(m) { this.posted.push(m); }
            terminate() { this.terminated = true; }
            addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
            removeEventListener() {}
            reply(data) { if (this.onmessage) this.onmessage({ data }); for (const f of this.listeners.message || []) f({ data }); }
            crash() { const ev = { message: 'boom' }; if (this.onerror) this.onerror(ev); for (const f of this.listeners.error || []) f(ev); }
        };
        return FAKE;
    };
    const settle = async p => { try { return { value: await p }; } catch (e) { return { error: e }; } };
    const O = { origin: [0, 0, 0], smooth: false };

    await ltest('loader-pool-size', async () => check('loader-pool-size',
        L.defaultPoolSize(8) === 4 && L.defaultPoolSize(2) === 1 && L.defaultPoolSize(undefined) === 1 && L.defaultPoolSize(3) === 2));
    await ltest('loader-spreads-jobs', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 2, WorkerCtor: F.Ctor });
        l.load('a', O); l.load('b', O); l.load('c', O);
        check('loader-spreads-jobs', F.instances.length === 2 && F.instances.map(w => w.posted.length).sort().join() === '1,2'
            && F.instances[0].posted[0].url === 'a' && F.instances[1].posted[0].url === 'b' && F.instances[0].posted[1].url === 'c',
            F.instances.map(w => w.posted.length).join());
    });
    await ltest('loader-resolves', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 2, WorkerCtor: F.Ctor }), T = { pages: [] };
        const p = l.load('a', { origin: [1, 2, 3], smooth: true });
        const m = F.instances[0].posted[0];
        F.instances[0].reply({ id: m.id + 1000, ok: false, error: 'stray', reason: 'http' });   // unknown id: ignored
        F.instances[0].reply({ id: m.id, ok: true, tile: T });
        const r = await settle(p);
        check('loader-resolves', r.value === T && m.url === 'a' && m.origin.join() === '1,2,3' && m.smooth === true, JSON.stringify(m));
    });
    await ltest('loader-rejects-with-reason', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 1, WorkerCtor: F.Ctor });
        const p = l.load('a', O), q = l.load('b', O);
        const [m1, m2] = F.instances[0].posted;
        F.instances[0].reply({ id: m1.id, ok: false, error: 'x', reason: 'http', status: 404 });
        F.instances[0].reply({ id: m2.id, ok: false, error: 'y', reason: 'draco' });
        const r = (await settle(p)).error, r2 = (await settle(q)).error;
        check('loader-rejects-with-reason', r instanceof Error && r.message === 'x' && r.reason === 'http' && r.status === 404
            && r2 instanceof Error && r2.message === 'y' && r2.reason === 'draco' && r2.status === undefined);
    });
    await ltest('loader-worker-crash', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 1, WorkerCtor: F.Ctor });
        const p = l.load('a', O);
        F.instances[0].crash();
        const r = (await settle(p)).error;
        const next = l.load('b', O);
        check('loader-worker-crash', r instanceof Error && r.reason === 'other' && F.instances[0].terminated
            && F.instances.length === 2 && F.instances[1].posted.length === 1 && !F.instances[1].terminated);
        F.instances[1].reply({ id: F.instances[1].posted[0].id, ok: true, tile: 1 });
        await next;
    });
    await ltest('loader-versioned-url', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ versionSuffix: '?v=9', size: 1, WorkerCtor: F.Ctor });
        l.load('a', O);
        check('loader-versioned-url', String(F.instances[0].url).endsWith('GpuTileWorker.js?v=9') && F.instances[0].options.type === 'module', String(F.instances[0].url));
    });
    await ltest('loader-dispose', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 2, WorkerCtor: F.Ctor });
        const p = l.load('a', O), q = l.load('b', O);
        l.dispose();
        const r = (await settle(p)).error, r2 = (await settle(q)).error;
        const late = (await settle(l.load('c', O))).error;
        check('loader-dispose', r && r.reason === 'other' && r2 && r2.reason === 'other' && F.instances.length === 2
            && F.instances.every(w => w.terminated) && late && late.reason === 'other');
    });
    // The error a browser fires at a worker whose script it cannot fetch or parse: a plain Event, no message.
    const failToStart = (w) => { const ev = { type: 'error' }; if (w.onerror) w.onerror(ev); for (const f of w.listeners.error || []) f(ev); };
    // A worker that fails to start (that error, before it answered any job) rejects its jobs with reason 'worker'; the
    // other worker's job still resolves
    await ltest('loader-worker-startup-failure', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 2, WorkerCtor: F.Ctor });
        const p = l.load('a', O), q = l.load('b', O);
        const [w0, w1] = F.instances;
        failToStart(w0);
        const r = (await settle(p)).error;
        w1.reply({ id: w1.posted[0].id, ok: true, tile: 'B' });
        const r2 = await settle(q);
        check('loader-worker-startup-failure', F.instances.length === 2 && r instanceof Error && r.reason === 'worker' && w0.terminated
            && r2.value === 'B' && !w1.terminated, JSON.stringify({ reason: r && r.reason, other: r2.value, instances: F.instances.length }));
    });
    // A worker that answered a job and then fails (with or without a message) keeps reason 'other' for the jobs it held;
    // the next job goes to a new worker and resolves
    await ltest('loader-worker-crash-after-answer', async () => {
        const F = makeFake(), l = new L.GpuTileLoader({ size: 1, WorkerCtor: F.Ctor });
        const a = l.load('a', O);
        F.instances[0].reply({ id: F.instances[0].posted[0].id, ok: true, tile: 'A' });
        const ra = await settle(a);
        const b = l.load('b', O), c = l.load('c', O);
        failToStart(F.instances[0]);
        const rb = (await settle(b)).error, rc = (await settle(c)).error;
        const d = l.load('d', O);
        F.instances[1].reply({ id: F.instances[1].posted[0].id, ok: true, tile: 'D' });
        const rd = await settle(d);
        const e = l.load('e', O);
        F.instances[1].crash();   // answered once, then a crash with a message
        const re = (await settle(e)).error;
        check('loader-worker-crash-after-answer', ra.value === 'A' && rb && rb.reason === 'other' && rc && rc.reason === 'other' && F.instances[0].terminated
            && rd.value === 'D' && re && re.reason === 'other' && F.instances[1].terminated && F.instances.length === 2,
            JSON.stringify({ a: ra.value, b: rb && rb.reason, c: rc && rc.reason, d: rd.value, e: re && re.reason, instances: F.instances.length }));
    });
}

// ---------------------------------------------------------------------------------------------
// Tile store (GpuTileStore.js)
// ---------------------------------------------------------------------------------------------

// jsc's `console` has no methods: keep what the store logs (the last lines go into failure details).
const storeLogs = [];
function installConsole() {
    if (typeof console !== 'undefined' && typeof console.warn === 'function') return;
    const log = prefix => (...a) => storeLogs.push(prefix + a.map(String).join(' '));
    globalThis.console = { log: log(''), info: log(''), warn: log('WARN '), error: log('ERROR ') };
}

// three.js maths: three.core.js without its trailing export list.
function loadThree() {
    const src = readFile(`${jsDir}/vendor/three/build/three.core.js`).replace(/^export\s*\{[^}]*\};?\s*$/m, '');
    return new Function(`${src}\nreturn { Frustum, Matrix4, Box3, Vector3, PerspectiveCamera, WebGPUCoordinateSystem };`)();
}

// fetch stand-in with the two-step lookup of mudm-serve: /tiles/<id>/X is <fixture>/tiles/<id>/X, else
// <fixture>/tiles/<id>/3dtiles/X, else status 404. Synthetic JSON responses (by URL) are served first.
const FETCH_EXTRA = new Map();
function fixtureBytes(url) {
    const m = /^\/tiles\/([^/]+)\/(.+)$/.exec(String(url));
    if (!m) return null;
    for (const path of [`${fx}/tiles/${m[1]}/${m[2]}`, `${fx}/tiles/${m[1]}/3dtiles/${m[2]}`]) {
        try { return readFile(path, 'binary'); } catch (_) { /* try the next place */ }
    }
    return null;
}
const httpResponse = (status, bytes) => ({
    ok: status >= 200 && status < 300, status,
    json: async () => { if (!bytes) throw new SyntaxError(`HTTP ${status}: no JSON`); return JSON.parse(new TextDecoder().decode(bytes)); },
    arrayBuffer: async () => (bytes ? bytes.slice().buffer : new ArrayBuffer(0)),
});
function installFetch() {
    globalThis.fetch = async (url) => {
        const key = String(url);
        if (FETCH_EXTRA.has(key)) return httpResponse(200, new TextEncoder().encode(JSON.stringify(FETCH_EXTRA.get(key))));
        const bytes = fixtureBytes(key);
        return bytes ? httpResponse(200, bytes) : httpResponse(404, null);
    };
}

// Let every pending promise chain run (a timer fires only after all microtasks).
const settle = () => new Promise(resolve => setTimeout(resolve, 0));

// Fake loader: records each load; the test settles it by tile id ('z/x/y/d'). By default a load resolves to
// the real fixture tile decoded with the worker's functions and the origin and smooth flag the store passed.
function makeLoader(payloadOf = job => {
    const bytes = fixtureBytes(job.url);
    if (!bytes) throw new Error(`no fixture tile for ${job.url}`);
    return decodeAll(bytes, job.opts);
}) {
    const FL = { requested: [], calls: [], jobs: [] };
    FL.load = (url, opts) => new Promise((resolve, reject) => {
        FL.requested.push(url);
        FL.calls.push({ url, origin: opts && opts.origin ? [...opts.origin] : undefined, smooth: opts && opts.smooth });
        FL.jobs.push({ url, opts, resolve, reject });
    });
    const take = (uri) => {
        const i = FL.jobs.findIndex(j => j.url.endsWith(`/${uri}.glb`));
        if (i < 0) throw new Error(`no pending load of ${uri} (pending: ${FL.jobs.map(j => j.url).join(', ') || 'none'})`);
        return FL.jobs.splice(i, 1)[0];
    };
    FL.resolve = async (uri) => { const job = take(uri); job.resolve(payloadOf(job)); await settle(); };
    FL.reject = async (uri, reason, status = 0) => {
        const job = take(uri), e = new Error(`fake load error: ${reason}`);
        e.reason = reason; e.status = status;
        job.reject(e);
        await settle();
    };
    FL.resolveAll = async () => { for (const job of FL.jobs.splice(0)) job.resolve(payloadOf(job)); await settle(); };
    return FL;
}

// Fake sink: records addTile/removeTile; gpuBytes = sum of the page buffers' sizes; keeps a copy of the slot
// table's feature ids (what a GPU upload would carry). With `hold`, addTile resolves only on release().
function makeSink({ hold = false } = {}) {
    const SINK = { added: [], removed: [], big: [], waiting: [] };
    SINK.addTile = (payload) => {
        let gpuBytes = 0;
        const pages = payload.pages.map((p, i) => {
            const bufs = [p.vertexData, p.index16, p.index32, p.normals, p.slotTable].filter(Boolean);
            for (const b of bufs) { gpuBytes += b.byteLength; SINK.big.push(b); }
            const table = new Uint32Array(p.slotTable);
            return { page: i, slotIds: Array.from({ length: p.slotCount }, (_, s) => table[s * 8 + 3]) };
        });
        const handle = { pages, gpuBytes };
        SINK.added.push(handle);
        if (!hold) return Promise.resolve(handle);
        return new Promise(resolve => SINK.waiting.push(() => resolve(handle)));
    };
    SINK.release = () => { for (const f of SINK.waiting.splice(0)) f(); };
    SINK.removeTile = (handle) => { SINK.removed.push(handle); };
    return SINK;
}

function makeCamera(position, target, near = 1, far = 2000000) {
    const cam = new THREE.PerspectiveCamera(50, 1, near, far);
    cam.coordinateSystem = THREE.WebGPUCoordinateSystem;
    cam.updateProjectionMatrix();
    cam.position.set(...position);
    cam.lookAt(...target);
    cam.updateMatrixWorld(true);
    return cam;
}

// Read the store's decisions the way the renderer does: loaded tiles, their pages' visible slots.
function eachVisibleSlot(S, fn) {
    for (const node of S.loadedTiles()) {
        for (const p of node.tile.pages) for (let s = 0; s < p.slotCount; s++) if (p.visible[s]) fn(node, p, s);
    }
}
function visibleNames(S) {
    const names = new Set();
    eachVisibleSlot(S, (node, p, s) => names.add(S.featureTable.nameOf(p.slotGid[s])));
    return [...names].sort();
}
function zoomsShown(S, name) {
    const id = S.featureTable.idOf(name), zooms = new Set();
    eachVisibleSlot(S, (node, p, s) => { if (p.slotGid[s] === id) zooms.add(+/(\d+)\/\d+\/\d+\/\d+\.glb$/.exec(node.uri)[1]); });
    return [...zooms].sort((a, b) => a - b);
}
function visibleSlotCount(S, name) {
    const id = S.featureTable.idOf(name);
    let n = 0;
    eachVisibleSlot(S, (node, p, s) => { if (p.slotGid[s] === id) n++; });
    return n;
}
let FT_NO_FEATURE = 0xFFFFFFFF;   // set from GpuFeatureTable.js in storeChecks
// The one slot whose name is not in the feature index has no feature id and is not visible.
function ghostNeverVisible(S) {
    let ghosts = 0, shown = 0;
    for (const node of S.loadedTiles()) {
        for (const p of node.tile.pages) for (let s = 0; s < p.slotCount; s++) if (p.slotGid[s] === FT_NO_FEATURE) { ghosts++; shown += p.visible[s]; }
    }
    return ghosts === 1 && shown === 0;
}
const stateOf = (S, FL) => JSON.stringify({ loaded: S.loadedCount, visible: S.visibleCount, pending: S._pendingLoads, queue: S._loadQueue.length,
    names: visibleNames(S), requested: FL ? FL.requested : undefined, logs: storeLogs.slice(-3) });

// Every ArrayBuffer reachable from `root` through own properties, Map and Set entries, skipping the named keys.
function reachableBuffers(root, skipKeys) {
    const seen = new Set(), bufs = new Set(), stack = [root];
    while (stack.length) {
        const v = stack.pop();
        if (!v || typeof v !== 'object' || seen.has(v)) continue;
        seen.add(v);
        if (v instanceof ArrayBuffer) { bufs.add(v); continue; }
        if (ArrayBuffer.isView(v)) { bufs.add(v.buffer); continue; }
        if (v instanceof Map) { for (const [k, x] of v) stack.push(k, x); continue; }
        if (v instanceof Set) { for (const x of v) stack.push(x); continue; }
        for (const k of Object.keys(v)) if (!skipKeys.includes(k)) stack.push(v[k]);
    }
    return bufs;
}

// Synthetic dataset 'syn': one tile with two nodes named 'twin' (one feature) and one node named 'ghost',
// which the feature index does not list.
const SYN_TILE = synth([{ extras: { name: 'twin', part: 1 }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) },
    { extras: { name: 'twin', part: 2 }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) },
    { extras: { name: 'ghost' }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) }]);
FETCH_EXTRA.set('/tiles/syn/tileset.json', { asset: { version: '1.1' }, geometricError: 1,
    root: { boundingVolume: { box: [50, 50, 50, 50, 0, 0, 0, 50, 0, 0, 0, 50] }, geometricError: 1, content: { uri: '0/0/0/0.glb' } } });
FETCH_EXTRA.set('/tiles/syn/features.json', { type: 'FeatureCollection',
    features: [{ type: 'Feature', id: 'twin', geometry: { type: 'TIN', coordinates: [], tiles: ['0/0/0/0'] }, properties: { kind: 'z' } }] });
// Synthetic dataset 'many': eight zoom-1 tiles, all wanted by one feature 'many'.
const MANY_IDS = [0, 1].flatMap(x => [0, 1].flatMap(y => [0, 1].map(d => `1/${x}/${y}/${d}`)));
FETCH_EXTRA.set('/tiles/many/tileset.json', { asset: { version: '1.1' }, geometricError: 1,
    root: { boundingVolume: { box: [50, 50, 50, 50, 0, 0, 0, 50, 0, 0, 0, 50] }, geometricError: 1, content: { uri: '0/0/0/0.glb' },
        children: MANY_IDS.map(id => { const [, x, y, d] = id.split('/').map(Number);
            return { boundingVolume: { box: [25 + 50 * x, 25 + 50 * y, 25 + 50 * d, 25, 0, 0, 0, 25, 0, 0, 0, 25] }, geometricError: 0, content: { uri: `${id}.glb` } }; }) } });
FETCH_EXTRA.set('/tiles/many/features.json', { type: 'FeatureCollection',
    features: [{ type: 'Feature', id: 'many', geometry: { type: 'TIN', coordinates: [], tiles: MANY_IDS }, properties: {} }] });

async function storeChecks(FT) {
    let ST = null, loadError = null, CAM = null, CAM_LOOKING_AWAY = null;
    try {
        installConsole();
        globalThis.THREE = loadThree();
        globalThis.ogcBoxToBox3 = loadModule('BoundingVolume.js').ogcBoxToBox3;
        globalThis.OME_ZARR_MEDIA_TYPE = loadModule('ZarrVolume.js').OME_ZARR_MEDIA_TYPE;
        globalThis.GpuFeatureTable = FT.GpuFeatureTable;
        globalThis.NO_FEATURE = FT.NO_FEATURE;
        FT_NO_FEATURE = FT.NO_FEATURE;
        installFetch();
        CAM = makeCamera([50, 50, 400], [50, 50, 50]);
        CAM_LOOKING_AWAY = makeCamera([50, 50, 400], [50, 50, 800]);
        ST = loadModule('GpuTileStore.js');
    } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    // a check cannot pass without running the store: every check goes through stest
    const stest = async (name, fn) => {
        try {
            if (!ST || !ST.GpuTileStore) throw new Error(`GpuTileStore.js did not load${loadError ? ': ' + loadError : ''}`);
            if (!W.decodeTile || !DEC) throw new Error('the tile worker functions or the meshopt decoder did not load');
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    const base = '/tiles';
    const newStore = async (id, opts) => { const s = new ST.GpuTileStore(`${base}/${id}/`, opts); await s.init(); return s; };

    // One store S over 'pyr' runs through the checks below in order; each builds on the state the one before left.
    let S = null, FL = null, SINK = null;
    await stest('store-init', async () => {
        FL = makeLoader(); SINK = makeSink();
        S = await newStore('pyr', { loader: FL, sink: SINK });
        check('store-init', S.root && S.maxZoom === 1 && Object.keys(S.featureIndex).length === 3 && S.featureTable.count === 3 && String(S.origin) === '50,50,50',
            JSON.stringify({ maxZoom: S.maxZoom, features: Object.keys(S.featureIndex), count: S.featureTable && S.featureTable.count, origin: S.origin }));
    });
    await stest('store-nothing-selected', async () => check('store-nothing-selected', (S.update(CAM), FL.requested.length === 0 && S.visibleCount === 0), stateOf(S, FL)));
    await stest('store-requests-forced-zoom', async () => check('store-requests-forced-zoom',
        (S.forcedZoom = 0, S.setSelectedFeatures(['grid_a']), S.update(CAM), FL.requested.length === 1 && FL.requested[0].endsWith('/0/0/0/0.glb') && S._pendingLoads === 1),
        stateOf(S, FL)));
    // every load carries the dataset origin (root box centre) and the smooth flag of the store
    await stest('store-load-origin', async () => {
        const FLs = makeLoader(), Ss = await newStore('pyr', { smooth: true, loader: FLs, sink: makeSink() });
        Ss.forcedZoom = 0; Ss.setSelectedFeatures(['grid_a']); Ss.update(CAM);
        check('store-load-origin', FL.calls.length === 1 && String(FL.calls[0].origin) === '50,50,50' && FL.calls[0].smooth === false
            && FLs.calls.length === 1 && String(FLs.calls[0].origin) === '50,50,50' && FLs.calls[0].smooth === true, JSON.stringify([FL.calls, FLs.calls]));
    });
    await stest('store-shows-after-load', async () => check('store-shows-after-load',
        (await FL.resolve('0/0/0/0'), S.update(CAM), S.loadedCount === 1 && S.visibleCount === 1 && visibleNames(S).join() === 'grid_a'), stateOf(S, FL)));
    await stest('store-visible-version', async () => check('store-visible-version', (() => {
        const p = S.loadedTiles()[0].tile.pages[0]; const v = p.visibleVersion; S.update(CAM); const same = p.visibleVersion === v;
        S.setSelectedFeatures(['grid_a', 'tri_c']); S.update(CAM); return same && p.visibleVersion === v + 1;
    })(), stateOf(S, FL)));
    // zoom 0 stays on screen while zoom 1 loads
    await stest('store-fallback-zoom', async () => check('store-fallback-zoom',
        (S.forcedZoom = 1, S.update(CAM), visibleNames(S).includes('grid_a') && FL.requested.some(u => u.includes('/1/'))), stateOf(S, FL)));
    await stest('store-load-cap', async () => check('store-load-cap', S._pendingLoads <= 6, stateOf(S, FL)));
    // eight wanted tiles: six in flight, two queued; when one finishes the next one starts
    await stest('store-load-cap-queue', async () => {
        const FLm = makeLoader(job => decodeAll(makeGlb(SYN_TILE.json, SYN_TILE.bin), job.opts));
        const Sm = await newStore('many', { loader: FLm, sink: makeSink() });
        Sm.forcedZoom = 1; Sm.setSelectedFeatures(['many']); Sm.update(CAM);
        const first = { requested: FLm.requested.length, pending: Sm._pendingLoads, queue: Sm._loadQueue.length };
        await FLm.resolve('1/0/0/0'); Sm.update(CAM);
        const next = { requested: FLm.requested.length, pending: Sm._pendingLoads, queue: Sm._loadQueue.length, loaded: Sm.loadedCount };
        check('store-load-cap-queue', JSON.stringify(first) === '{"requested":6,"pending":6,"queue":2}'
            && JSON.stringify(next) === '{"requested":7,"pending":6,"queue":1,"loaded":1}', JSON.stringify({ first, next }));
    });
    await stest('store-switches-zoom', async () => check('store-switches-zoom',
        (await FL.resolveAll(), S.update(CAM), zoomsShown(S, 'grid_a').join() === '1'), JSON.stringify(zoomsShown(S, 'grid_a')) + stateOf(S, FL)));
    // without the filter grid_b shows; a ring-0 box around (25, 25, 25) holds grid_a's zoom-1 tile only
    await stest('store-spatial-filter', async () => {
        S.setSelectedFeatures(['grid_a', 'grid_b', 'tri_c']); S.update(CAM); await FL.resolveAll(); S.update(CAM);
        const before = visibleNames(S);
        S.setSpatialFilter(new THREE.Vector3(25, 25, 25), 0); S.update(CAM);
        const after = visibleNames(S);
        check('store-spatial-filter', before.join() === 'grid_a,grid_b,tri_c' && !after.includes('grid_b') && !after.includes('tri_c') && after.join() === 'grid_a',
            JSON.stringify({ before, after }) + stateOf(S, FL));
    });
    await stest('store-behind-camera', async () => check('store-behind-camera',
        (S.setSpatialFilter(null), S.update(CAM_LOOKING_AWAY), S.visibleCount === 0 && visibleNames(S).length === 0), stateOf(S, FL)));
    await stest('store-budget-evicts', async () => {
        const loadedBefore = S.loadedCount, removedBefore = SINK.removed.length;
        check('store-budget-evicts', (S.maxGpuMB = 0.001, S.setSelectedFeatures([]), S.update(CAM), SINK.removed.length > removedBefore && S.loadedCount < loadedBefore),
            JSON.stringify({ loadedBefore, removedBefore, removed: SINK.removed.length }) + stateOf(S, FL));
    });

    let S2 = null, FL2 = null, SINK2 = null;
    await stest('store-gpu-bytes', async () => {
        FL2 = makeLoader(); SINK2 = makeSink();
        S2 = await newStore('pyr', { loader: FL2, sink: SINK2 });
        S2.forcedZoom = 0; S2.setSelectedFeatures(['grid_a']); S2.update(CAM); await FL2.resolve('0/0/0/0'); S2.update(CAM);
        check('store-gpu-bytes', Number(S2.gpuMB) > 0 && S2.loadedTiles()[0].gpuBytes === SINK2.added[0].gpuBytes,
            JSON.stringify({ gpuMB: S2.gpuMB, node: S2.loadedTiles()[0] && S2.loadedTiles()[0].gpuBytes, sink: SINK2.added[0] && SINK2.added[0].gpuBytes }));
    });
    // once the sink has the tile, the store holds none of the payload's vertex, index, normal or slot-table buffers
    await stest('store-drops-big-buffers', async () => {
        const reach = reachableBuffers(S2, ['loader', 'sink', 'onUnsupported', 'handle', 'gpu']);
        const page = S2.loadedTiles()[0].tile.pages[0];
        const kept = SINK2.big.filter(b => reach.has(b)).map(b => b.byteLength);
        check('store-drops-big-buffers', SINK2.big.length > 0 && kept.length === 0 && reach.has(page.extrasBytes.buffer) && reach.has(page.slotGid.buffer),
            JSON.stringify({ big: SINK2.big.length, kept }));
    });
    // FAILED is not retried
    await stest('store-failed-load', async () => {
        const FL3 = makeLoader(), S3 = await newStore('pyr', { loader: FL3, sink: makeSink() });
        S3.forcedZoom = 0; S3.setSelectedFeatures(['grid_a']); S3.update(CAM);
        check('store-failed-load', (await FL3.reject('0/0/0/0', 'http', 404), S3.update(CAM), S3.update(CAM), S3._pendingLoads === 0 && S3.loadedCount === 0 && FL3.requested.length === 1),
            stateOf(S3, FL3));
    });
    // reported once per dataset: a second unsupported tile does not call again
    await stest('store-unsupported', async () => {
        const unsupportedCalls = [];
        const FL4 = makeLoader(), S4 = await newStore('pyr', { loader: FL4, sink: makeSink(), onUnsupported: r => unsupportedCalls.push(r) });
        S4.forcedZoom = 0; S4.setSelectedFeatures(['grid_a']); S4.update(CAM);
        const first = (await FL4.reject('0/0/0/0', 'draco'), unsupportedCalls.join());
        S4.forcedZoom = 1; S4.update(CAM); await FL4.reject('1/0/0/0', 'mode');
        check('store-unsupported', first === 'draco' && unsupportedCalls.join() === 'draco', JSON.stringify({ first, calls: unsupportedCalls }) + stateOf(S4, FL4));
    });
    // a load that finishes after a switch touches nothing of the new dataset
    await stest('store-switch-in-flight', async () => {
        const FL5 = makeLoader(), SINK5 = makeSink(), S5 = await newStore('pyr', { loader: FL5, sink: SINK5 });
        S5.forcedZoom = 0;
        check('store-switch-in-flight', (await (async () => {
            S5.setSelectedFeatures(['grid_a']); S5.update(CAM); const p = S5.switchPyramid(`${base}/q14/`); await FL5.resolve('0/0/0/0'); await p;
            return S5._pendingLoads === 0 && S5.loadedCount === 0 && SINK5.removed.length === SINK5.added.length;
        })()), stateOf(S5, FL5) + JSON.stringify({ added: SINK5.added.length, removed: SINK5.removed.length }));
    });
    // a switch while the sink is still uploading: the late handle goes back to the sink
    await stest('store-switch-during-upload', async () => {
        const FL7 = makeLoader(), SINK7 = makeSink({ hold: true }), S7 = await newStore('pyr', { loader: FL7, sink: SINK7 });
        S7.forcedZoom = 0; S7.setSelectedFeatures(['grid_a']); S7.update(CAM);
        await FL7.resolve('0/0/0/0');
        const uploading = SINK7.added.length === 1 && SINK7.removed.length === 0;
        const p = S7.switchPyramid(`${base}/q14/`);
        SINK7.release(); await settle(); await p;
        check('store-switch-during-upload', uploading && SINK7.removed.length === 1 && SINK7.removed[0] === SINK7.added[0]
            && S7._pendingLoads === 0 && S7.loadedCount === 0 && S7.loadedTiles().length === 0,
            JSON.stringify({ uploading, added: SINK7.added.length, removed: SINK7.removed.length }) + stateOf(S7, FL7));
    });

    // synthetic tile: two nodes named 'twin', one node named 'ghost' not in the index
    let S6 = null, SINK6 = null;
    await stest('store-multi-node-feature', async () => {
        const FL6 = makeLoader(job => decodeAll(makeGlb(SYN_TILE.json, SYN_TILE.bin), job.opts));
        SINK6 = makeSink();
        S6 = await newStore('syn', { loader: FL6, sink: SINK6 });
        S6.forcedZoom = 0; S6.setSelectedFeatures(['twin', 'ghost']); S6.update(CAM); await FL6.resolve('0/0/0/0'); S6.update(CAM);
        check('store-multi-node-feature', visibleSlotCount(S6, 'twin') === 2 && S6.visibleCount === 2 && ghostNeverVisible(S6), stateOf(S6, FL6));
    });
    // the feature ids the store writes into the slot table (what the GPU gets) match its own slotGid
    await stest('store-slot-table-ids', async () => {
        const page = S6.loadedTiles()[0].tile.pages[0], want = [0, 0, FT_NO_FEATURE].join();
        check('store-slot-table-ids', SINK6.added[0].pages[0].slotIds.join() === want && [...page.slotGid].join() === want
            && S6.loadedTiles()[0].tile.slotsByGid.get(0).join() === '0,1' && !S6.loadedTiles()[0].tile.slotsByGid.has(FT_NO_FEATURE),
            JSON.stringify({ sink: SINK6.added[0].pages[0].slotIds, gid: [...page.slotGid] }));
    });

    await stest('store-catalog-layout', async () => {
        const FLC = makeLoader(), SC = await newStore('cat', { loader: FLC, sink: makeSink() });
        check('store-catalog-layout', (SC.forcedZoom = 0, SC.setSelectedFeatures(['grid_a']), SC.update(CAM), FLC.requested[0].endsWith('cat/3dtiles/0/0/0/0.glb'))
            && (await FLC.resolve('0/0/0/0'), SC.update(CAM), visibleNames(SC).join() === 'grid_a'), stateOf(SC, FLC));
    });
    await stest('store-highlight-and-colour', async () => {
        S._dirty = false;
        const highlight = (S.setFeatureHighlight('grid_a', true), S.featureTable.state[S.featureTable.idOf('grid_a')] >>> 24 === 1 && S._dirty === true);
        S._dirty = false;
        S.setColorBy('kind', new Map([['x', '#00ff00']]));
        const colour = (S.featureTable.state[S.featureTable.idOf('tri_c')] & 0xffffff) === 0x00ff00 && (S.featureTable.state[S.featureTable.idOf('grid_b')] & 0xffffff) === 0x555555
            && S._dirty === true;
        check('store-highlight-and-colour', highlight && colour, JSON.stringify({ highlight, colour, state: [...S.featureTable.state].map(v => v.toString(16)) }));
    });
    await stest('store-opacity', async () => {
        const start = S2.opacity;
        S2._dirty = false; S2.setOpacity(0.4);
        check('store-opacity', start === 1 && S2.opacity === 0.4 && S2._dirty === true, JSON.stringify({ start, now: S2.opacity }));
    });
    await stest('store-props', async () => check('store-props', S2.propsFor('grid_a').kind === 'x' && S2.propsFor('nope') === null && S2.propsFor('grid_b') === null,
        JSON.stringify(S2.propsFor('grid_a'))));
    await stest('store-no-dom', async () => {
        const SRC_STORE = readFile(`${jsDir}/GpuTileStore.js`);
        check('store-no-dom', !/\b(window|document)\./.test(SRC_STORE));
    });
    // The camera's coordinate system decides the near plane: with WebGPU depth (0..1) a near plane at 200 cuts
    // grid_a's zoom-1 tile (120..170 in front of this camera); read as WebGL depth it would sit at about 100.
    await stest('store-frustum-webgpu-near', async () => {
        const FL8 = makeLoader(), S8 = await newStore('pyr', { loader: FL8, sink: makeSink() });
        S8.forcedZoom = 1; S8.setSelectedFeatures(['grid_a']);
        S8.update(makeCamera([25, 25, -120], [25, 25, 50], 200, 10000));
        const near = FL8.requested.length;
        S8.update(CAM);
        check('store-frustum-webgpu-near', near === 0 && FL8.requested.length === 1 && FL8.requested[0].endsWith('/1/0/0/0.glb'), JSON.stringify({ near, requested: FL8.requested }));
    });
    // a tile on the GPU is reported once to onTileLoaded as { uri, fetchMs, parseMs, decodeMs, uploadMs, gpuBytes, pages,
    // slots }: the worker's timings, the time addTile took (here held 40 ms), the sink's bytes and the payload's page and
    // slot counts; a failed load and a load overtaken by a dataset switch report nothing
    await stest('store-tile-loaded-record', async () => {
        const records = [], payloads = [];
        const FLr = makeLoader(job => { const p = decodeAll(fixtureBytes(job.url), job.opts); payloads.push(p); return p; });
        const SINKr = makeSink({ hold: true });
        const Sr = await newStore('pyr', { loader: FLr, sink: SINKr, onTileLoaded: (r) => records.push(r) });
        Sr.forcedZoom = 0; Sr.setSelectedFeatures(['grid_a']); Sr.update(CAM);
        await FLr.resolve('0/0/0/0');
        await new Promise(resolve => setTimeout(resolve, 40));
        const beforeUpload = records.length;
        SINKr.release(); await settle();
        const r = records[0] || {}, p = payloads[0];
        const want = p ? { uri: '0/0/0/0.glb', fetchMs: p.timing.fetchMs, parseMs: p.timing.parseMs, decodeMs: p.timing.decodeMs,
            gpuBytes: SINKr.added[0].gpuBytes, pages: p.pages.length, slots: p.pages.reduce((n, page) => n + page.slotCount, 0) } : null;
        const first = { beforeUpload, count: records.length, keys: Object.keys(r).sort().join(),
            same: !!want && Object.keys(want).every(k => r[k] === want[k]), uploadMs: r.uploadMs, slots: r.slots };
        // a failed load (zoom 1) and a load finished after a switch add nothing
        Sr.forcedZoom = 1; Sr.update(CAM);
        await FLr.reject('1/0/0/0', 'http', 404);
        const Sw = await newStore('pyr', { loader: FLr, sink: makeSink(), onTileLoaded: (x) => records.push(x) });
        Sw.forcedZoom = 0; Sw.setSelectedFeatures(['grid_a']); Sw.update(CAM);
        const switching = Sw.switchPyramid(`${base}/q14/`);
        await FLr.resolve('0/0/0/0'); await switching; await settle();
        check('store-tile-loaded-record', first.beforeUpload === 0 && first.count === 1 && first.keys === 'decodeMs,fetchMs,gpuBytes,pages,parseMs,slots,uploadMs,uri'
            && first.same && first.uploadMs >= 30 && first.slots > 0 && records.length === 1, JSON.stringify({ first, want, records: records.length }) + stateOf(Sr, FLr));
    });
}

// ---------------------------------------------------------------------------------------------
// Draw lists (GpuDrawList.js)
// ---------------------------------------------------------------------------------------------

async function drawListChecks() {
    let D = null, loadError = null;
    try { D = loadModule('GpuDrawList.js'); } catch (e) { loadError = String(e); }
    // a check cannot pass without running the module: every check goes through dtest
    const dtest = async (name, fn) => {
        try {
            if (!D || !D.buildDrawList || !D.visibleTriangles) throw new Error(`GpuDrawList.js did not load${loadError ? ': ' + loadError : ''}`);
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n')[0]}`); }
    };
    // slots: [mode, indexKind, first, count, baseVertex]
    const SD = Uint32Array.from([4, 1, 0, 30, 0,   4, 2, 0, 60, 10,   1, 0, 0, 8, 50,   4, 1, 30, 9, 20]);
    await dtest('draw-groups', async () => {
        const { buildDrawList } = D;
        const dl = buildDrawList(SD, Uint8Array.from([1, 1, 1, 1]));
        check('draw-groups', String(dl['4:1']) === '30,0,0,9,30,20' && String(dl['4:2']) === '60,0,10' && String(dl['1:0']) === '8,0,50',
            JSON.stringify(Object.fromEntries(Object.entries(dl).map(([k, v]) => [k, [...v]]))));
    });
    await dtest('draw-hidden', async () => {
        const { buildDrawList } = D;
        check('draw-hidden', (() => { const d = buildDrawList(SD, Uint8Array.from([0, 1, 0, 0])); return Object.keys(d).join() === '4:2'; })());
    });
    await dtest('draw-none', async () => {
        const { buildDrawList } = D;
        check('draw-none', Object.keys(buildDrawList(SD, new Uint8Array(4))).length === 0);
    });
    await dtest('draw-triangles', async () => {
        const { visibleTriangles } = D;
        check('draw-triangles', visibleTriangles(SD, Uint8Array.from([1, 1, 1, 0])) === 30);
    });
}

// ---------------------------------------------------------------------------------------------
// Renderer tile upload and draw bookkeeping (GpuRenderer.js) against a fake GPU device
// ---------------------------------------------------------------------------------------------

// Fake device: records created buffers, queue writes (with a copy of the written bytes), bundle encoders.
function makeFakeDevice() {
    const F = { buffers: [], writes: [], encoders: [] };
    F.device = {
        createBuffer(desc) {
            const b = { size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
            F.buffers.push(b);
            return b;
        },
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createBindGroup: (desc) => ({ entries: desc.entries.map(e => e.resource) }),
        createRenderBundleEncoder(desc) {
            const enc = { desc, calls: [] };
            for (const m of ['setPipeline', 'setBindGroup', 'setVertexBuffer', 'setIndexBuffer', 'draw', 'drawIndexed']) {
                enc[m] = (...a) => enc.calls.push([m, ...a]);
            }
            enc.finish = () => ({ calls: enc.calls });
            F.encoders.push(enc);
            return enc;
        },
        pushErrorScope() {},
        popErrorScope: async () => null,
        queue: {
            writeBuffer(buffer, offset, data, dataOffset = 0, size) {
                const src = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
                const n = size === undefined ? src.byteLength - dataOffset : size;
                F.writes.push({ buffer, offset, size: n, bytes: src.slice(dataOffset, dataOffset + n) });
            },
        },
    };
    return F;
}

// The bytes the recorded writes put into one fake buffer.
function writtenBytes(F, buffer) {
    const out = new Uint8Array(buffer.size);
    for (const w of F.writes) if (w.buffer === buffer) out.set(w.bytes, w.offset);
    return out;
}
const sameBytes = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const bigBuffersOf = payload => payload.pages.flatMap(p => [p.vertexData, p.index16, p.index32, p.normals, p.slotTable].filter(Boolean));

async function rendererChecks(FT) {
    let R = null, loadError = null;
    try {
        globalThis.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
        globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
        globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
        Object.assign(globalThis, loadModule('GpuDrawList.js'), loadModule('GpuShaders.js'));
        R = loadModule('GpuRenderer.js');
    } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    const Q14_BYTES = fixtureBytes('/tiles/q14/0/0/0/0.glb');
    const payloadOf = (opts = { origin: [50, 50, 50], smooth: false }) => decodeAll(Q14_BYTES, opts);
    // a check cannot pass without running the renderer: every check goes through rtest
    const rtest = async (name, fn) => {
        try {
            if (!R || !R.GpuRenderer) throw new Error(`GpuRenderer.js did not load${loadError ? ': ' + loadError : ''}`);
            if (!W.decodeTile || !DEC || !Q14_BYTES) throw new Error('the tile worker functions, the meshopt decoder or the q14 fixture did not load');
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    const newRenderer = () => { const F = makeFakeDevice(); return { F, r: new R.GpuRenderer(F.device, { format: 'bgra8unorm' }) }; };

    // every page buffer reaches the GPU whole, in writes whose sizes are multiples of 4; gpuBytes = the sizes of the tile's buffers
    await rtest('renderer-upload', async () => {
        const { F, r } = newRenderer(), payload = payloadOf();
        const before = F.buffers.length;
        const handle = await r.addTile(payload);
        const mine = F.buffers.slice(before);
        const missing = bigBuffersOf(payload).filter(b => !mine.some(g => g.size === b.byteLength && sameBytes(writtenBytes(F, g), new Uint8Array(b))));
        const sizes = mine.reduce((s, g) => s + g.size, 0);
        check('renderer-upload', handle.pages.length === payload.pages.length && missing.length === 0 && handle.gpuBytes === sizes
            && F.writes.every(w => w.size % 4 === 0 && w.offset % 4 === 0 && w.size <= R.UPLOAD_CHUNK_BYTES) && R.SAMPLE_COUNT === 4,
            JSON.stringify({ pages: handle.pages.length, missing: missing.map(b => b.byteLength), gpuBytes: handle.gpuBytes, sizes }));
    });
    // a buffer larger than the chunk goes up in consecutive pieces with a turn of the event loop between them;
    // the promise resolves only after the last piece
    await rtest('renderer-upload-chunks', async () => {
        const { F, r } = newRenderer(), payload = payloadOf();
        r.uploadChunkBytes = 4096;
        const vertexBytes = payload.pages[0].vertexData.byteLength;
        let atTimer = -1, atResolve = -1;
        const done = r.addTile(payload).then(h => { atResolve = F.writes.length; return h; });
        setTimeout(() => { atTimer = F.writes.length; }, 0);
        await done;
        const vbuf = F.buffers.find(g => g.size === vertexBytes);
        const pieces = F.writes.filter(w => w.buffer === vbuf);
        const contiguous = pieces.every((w, i) => w.offset === i * 4096 && w.size === Math.min(4096, vertexBytes - w.offset));
        check('renderer-upload-chunks', vertexBytes > 4096 && pieces.length === Math.ceil(vertexBytes / 4096) && contiguous
            && atTimer > 0 && atTimer < F.writes.length && atResolve === F.writes.length,
            JSON.stringify({ vertexBytes, pieces: pieces.length, contiguous, atTimer, atResolve, writes: F.writes.length }));
    });
    // nothing reachable from the handle or the renderer keeps the payload's vertex, index, normal or slot-table buffers
    await rtest('renderer-drops-payload', async () => {
        const { r } = newRenderer(), payload = payloadOf({ origin: [50, 50, 50], smooth: true });
        const handle = await r.addTile(payload);
        const big = bigBuffersOf(payload);
        const fromHandle = reachableBuffers(handle, []), fromRenderer = reachableBuffers(r, []);
        const kept = big.filter(b => fromHandle.has(b) || fromRenderer.has(b)).map(b => b.byteLength);
        check('renderer-drops-payload', big.length >= 4 && payload.pages.every(p => p.normals) && kept.length === 0, JSON.stringify({ big: big.length, kept }));
    });
    // removeTile destroys the tile's buffers and nothing else
    await rtest('renderer-remove-destroys', async () => {
        const { F, r } = newRenderer();
        const before = F.buffers.length;
        const handle = await r.addTile(payloadOf());
        const mine = F.buffers.slice(before);
        r.removeTile(handle);
        check('renderer-remove-destroys', mine.length > 0 && mine.every(g => g.destroyed) && F.buffers.slice(0, before).every(g => !g.destroyed),
            JSON.stringify({ mine: mine.map(g => g.destroyed), own: F.buffers.slice(0, before).map(g => g.destroyed) }));
    });
    // a page's bundle is built only when its visible set changed (visibleVersion), is keyed on the page's own handle
    // (a reloaded tile restarts at version 0), holds one draw per visible slot, and a page with nothing visible has none
    await rtest('renderer-bundle-cache', async () => {
        const { F, r } = newRenderer();
        const payload = payloadOf();
        r._pipelines = { q16: { layout: 'q16' }, f32: { layout: 'f32' } };
        const nodeOf = (handle) => ({ tile: { pages: payload.pages.map((p, i) => ({ gpu: handle.pages[i], slotCount: p.slotCount, slotDraw: p.slotDraw,
            visible: new Uint8Array(p.slotCount), visibleVersion: 0 })) } });
        const a = nodeOf(await r.addTile(payload));
        const empty = { bundles: r._collectBundles([a]).length, draws: r.drawCalls, encoders: F.encoders.length };
        const page = a.tile.pages[0];
        page.visible[0] = 1; page.visibleVersion = 1;
        const first = r._collectBundles([a]);
        const one = { bundles: first.length, draws: r.drawCalls, encoders: F.encoders.length };
        const again = r._collectBundles([a]);
        const same = again.length === 1 && again[0] === first[0] && F.encoders.length === 1;
        page.visible.fill(1); page.visibleVersion = 2;
        r._collectBundles([a]);
        const all = { draws: r.drawCalls, encoders: F.encoders.length };
        const b = nodeOf(await r.addTile(payload));   // the same tile loaded again: its page starts over at version 0
        b.tile.pages[0].visible[0] = 1; b.tile.pages[0].visibleVersion = 1;
        const both = r._collectBundles([a, b]);
        const drawsIn = (bundle) => bundle.calls.filter(c => c[0] === 'draw' || c[0] === 'drawIndexed').length;
        check('renderer-bundle-cache', empty.bundles === 0 && empty.draws === 0 && empty.encoders === 0
            && one.bundles === 1 && one.draws === 1 && same && all.draws === payload.pages[0].slotCount && all.encoders === 2
            && both.length === 2 && F.encoders.length === 3 && drawsIn(both[1]) === 1 && r.drawCalls === payload.pages[0].slotCount + 1,
            JSON.stringify({ empty, one, same, all, both: both.length, encoders: F.encoders.length, draws: r.drawCalls }));
    });
    // the feature state goes up when the table, its version or its count changed (a dataset switch can bring a new table
    // with the same count and version); a new count makes a new buffer, and every bundle is built again against it
    await rtest('renderer-feature-state', async () => {
        const { F, r } = newRenderer();
        r._pipelines = { q16: { layout: 'q16' }, f32: { layout: 'f32' } };
        const statesWritten = () => F.writes.length;   // after the upload, only setFeatureState writes
        const t1 = new FT.GpuFeatureTable({ a: { color: '#ff0000' }, b: {}, c: {} });
        const payload = payloadOf();
        const handle = await r.addTile(payload);
        const node = { tile: { pages: payload.pages.map((p, i) => ({ gpu: handle.pages[i], slotCount: p.slotCount, slotDraw: p.slotDraw,
            visible: new Uint8Array(p.slotCount).fill(1), visibleVersion: 1 })) } };
        const w0 = F.writes.length;
        r.setFeatureState(t1);
        const stateWrites = F.writes.slice(w0);
        const firstOk = stateWrites.length === 1 && stateWrites[0].size === 12 && sameBytes(stateWrites[0].bytes, new Uint8Array(t1.state.buffer));
        const s1 = statesWritten();
        r._collectBundles([node]);
        const enc1 = F.encoders.length;
        r.setFeatureState(t1);
        const unchanged = statesWritten() === s1;
        t1.setHighlight('a', true); r.setFeatureState(t1);
        const afterVersion = statesWritten() === s1 + 1;
        const t2 = new FT.GpuFeatureTable({ x: {}, y: {}, z: {} });
        t2.setHighlight('x', true);   // same count and same version as t1 now
        r.setFeatureState(t2);
        const afterNewTable = t2.version === t1.version && statesWritten() === s1 + 2;
        r._collectBundles([node]);
        const sameCountKeepsBundles = F.encoders.length === enc1;
        const buffersBefore = F.buffers.length;
        r.setFeatureState(new FT.GpuFeatureTable({ p: {}, q: {}, r: {}, s: {}, t: {} }));
        const grown = F.buffers.slice(buffersBefore).some(g => g.size === 20);
        r._collectBundles([node]);
        const rebuilt = F.encoders.length === enc1 + 1;
        check('renderer-feature-state', firstOk && unchanged && afterVersion && afterNewTable && sameCountKeepsBundles && grown && rebuilt,
            JSON.stringify({ firstOk, unchanged, afterVersion, afterNewTable, sameCountKeepsBundles, grown, rebuilt }));
    });
}

// ---------------------------------------------------------------------------------------------
// Picking (GpuRenderer.pick) against the fake device, extended with what a pick pass uses
// ---------------------------------------------------------------------------------------------

// makeFakeDevice plus shader modules, pipelines, textures, command encoders whose render passes record their
// calls, texture-to-buffer copies, submits (with the number of queue writes made before each) and buffer
// mapping. A copy stores `F.pixel` in its destination buffer (what that buffer maps to); copying into a
// buffer that is mapped or being mapped throws, as WebGPU validation would refuse it.
function makePickDevice() {
    const F = makeFakeDevice();
    Object.assign(F, { modules: [], pipelines: [], textures: [], passes: [], copies: [], submits: [], pixel: 0 });
    const d = F.device, plainBuffer = d.createBuffer;
    d.createBuffer = (desc) => {
        const b = plainBuffer(desc);
        Object.assign(b, { label: desc.label, mapState: 'unmapped', value: 0 });
        b.mapAsync = async (mode) => {
            if (!(b.usage & GPUBufferUsage.MAP_READ) || mode !== GPUMapMode.READ || b.mapState !== 'unmapped') throw new Error('mapAsync refused');
            b.mapState = 'pending';
            await null;
            b.mapState = 'mapped';
        };
        b.getMappedRange = (offset = 0, size = b.size - offset) => {
            if (b.mapState !== 'mapped') throw new Error('getMappedRange of a buffer that is not mapped');
            const out = new Uint32Array(Math.max(1, Math.ceil(size / 4)));
            out[0] = b.value;
            return out.buffer;
        };
        b.unmap = () => { b.mapState = 'unmapped'; };
        return b;
    };
    d.createShaderModule = (desc) => { const m = { code: desc.code, getCompilationInfo: async () => ({ messages: [] }) }; F.modules.push(m); return m; };
    d.createRenderPipelineAsync = async (desc) => { const p = { desc }; F.pipelines.push(p); return p; };
    d.createTexture = (desc) => {
        const s = desc.size, [width, height] = Array.isArray(s) ? s : [s.width, s.height];
        const t = { desc, width, height, format: desc.format, sampleCount: desc.sampleCount || 1, destroyed: false };
        t.createView = () => ({ texture: t });
        t.destroy = () => { t.destroyed = true; };
        F.textures.push(t);
        return t;
    };
    d.createCommandEncoder = () => {
        const cmd = { passes: [], copies: [] };
        return {
            beginRenderPass(desc) {
                const pass = { desc, calls: [] };
                for (const m of ['setScissorRect', 'setViewport', 'executeBundles', 'setPipeline', 'setBindGroup', 'draw', 'drawIndexed', 'end']) {
                    pass[m] = (...a) => pass.calls.push([m, ...a]);
                }
                cmd.passes.push(pass);
                F.passes.push(pass);
                return pass;
            },
            copyTextureToBuffer(src, dst, size) {
                if (dst.buffer.mapState !== 'unmapped') throw new Error('copy into a buffer that is mapped or being mapped');
                dst.buffer.value = F.pixel;
                const c = { src, dst, size };
                cmd.copies.push(c);
                F.copies.push(c);
            },
            finish: () => cmd,
        };
    };
    d.queue.submit = (cmds) => { F.submits.push({ cmds, writes: F.writes.length }); };
    d.destroy = () => {};
    return F;
}

const fakeCanvas = (width, height) => ({ width, height,
    getContext: () => ({ configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) }) });
const xyOf = (o) => Array.isArray(o) ? [o[0], o[1] || 0] : [o.x || 0, o.y || 0];
const sizeOf = (s) => Array.isArray(s) ? [s[0], s[1] ?? 1] : [s.width, s.height ?? 1];
const drawCount = (enc) => enc.calls.filter(c => c[0] === 'draw' || c[0] === 'drawIndexed').length;
const executed = (pass) => (pass.calls.find(c => c[0] === 'executeBundles') || [null, []])[1];

async function pickChecks(FT) {
    let R = null, loadError = null;
    try {
        globalThis.GPUMapMode = { READ: 1, WRITE: 2 };
        globalThis.NO_FEATURE = FT.NO_FEATURE;
        R = loadModule('GpuRenderer.js');
    } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    const Q14_BYTES = fixtureBytes('/tiles/q14/0/0/0/0.glb');
    // a check cannot pass without running pick: every check goes through ptest
    const ptest = async (name, fn) => {
        try {
            if (!R || !R.GpuRenderer) throw new Error(`GpuRenderer.js did not load${loadError ? ': ' + loadError : ''}`);
            if (typeof R.GpuRenderer.prototype.pick !== 'function') throw new Error('GpuRenderer has no pick()');
            if (!W.decodeTile || !DEC || !Q14_BYTES) throw new Error('the tile worker functions, the meshopt decoder or the q14 fixture did not load');
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    // A renderer on the pick device with its pipelines made, the q14 tile on the GPU with every slot visible,
    // an 800 × 600 view and a frame drawing that tile.
    const setup = async () => {
        const F = makePickDevice();
        const r = new R.GpuRenderer(F.device, { format: 'bgra8unorm' });
        await r._createPipelines();
        const payload = decodeAll(Q14_BYTES, { origin: [50, 50, 50], smooth: false });
        const handle = await r.addTile(payload);
        const node = { tile: { pages: payload.pages.map((p, i) => ({ gpu: handle.pages[i], slotCount: p.slotCount, slotDraw: p.slotDraw,
            visible: new Uint8Array(p.slotCount).fill(1), visibleVersion: 1 })) } };
        const view = r.createView(fakeCanvas(800, 600));
        const frame = { viewProj: Float32Array.from({ length: 16 }, (_, i) => i + 0.5), background: [0, 0, 0], tiles: [node], opacity: 1, origin: [50, 50, 50] };
        return { F, r, payload, node, view, frame };
    };
    const isPick = (enc) => enc.desc.colorFormats[0] === 'r32uint';

    // the pick pipelines: one per vertex layout, same vertex buffers as the colour ones, r32uint target, one sample,
    // depth tested and written; the colour pipelines stay as they were
    await ptest('pick-pipelines', async () => {
        const { F, r } = await setup();
        const byEntry = (e) => F.pipelines.find(p => p.desc.vertex.entryPoint === e);
        const pick = F.pipelines.filter(p => p.desc.fragment.entryPoint === 'fsPick');
        const mesh = F.pipelines.filter(p => p.desc.fragment.entryPoint === 'fsMesh');
        const pairs = [['vsQ16', 'vsPickQ16'], ['vsF32', 'vsPickF32']];
        const facts = {
            pick: pick.map(p => [p.desc.vertex.entryPoint, p.desc.fragment.targets.map(t => t.format + (t.blend ? '+blend' : '')).join(), p.desc.multisample ? p.desc.multisample.count : 1,
                p.desc.depthStencil.format, p.desc.depthStencil.depthWriteEnabled, p.desc.depthStencil.depthCompare, p.desc.primitive.topology]),
            mesh: mesh.map(p => [p.desc.fragment.targets[0].format, p.desc.multisample.count]),
            sameBuffers: pairs.map(([c, k]) => byEntry(c) && byEntry(k) && JSON.stringify(byEntry(c).desc.vertex.buffers) === JSON.stringify(byEntry(k).desc.vertex.buffers)),
            inModule: pick.map(p => ['vsPickQ16', 'vsPickF32', 'fsPick'].every(fn => p.desc.vertex.module.code.includes(`fn ${fn}(`))),
            kept: r._pickPipelines && r._pickPipelines.q16 === byEntry('vsPickQ16') && r._pickPipelines.f32 === byEntry('vsPickF32'),
        };
        check('pick-pipelines', pick.length === 2 && pick.map(p => p.desc.vertex.entryPoint).sort().join() === 'vsPickF32,vsPickQ16'
            && facts.pick.every(f => f.slice(1).join() === 'r32uint,1,depth24plus,true,less,triangle-list')
            && mesh.length === 2 && facts.mesh.every(([fmt, n]) => fmt === 'bgra8unorm' && n === R.SAMPLE_COUNT)
            && facts.sameBuffers.every(Boolean) && facts.inModule.every(Boolean) && facts.kept, JSON.stringify(facts));
    });
    // one pick = one submitted pass into a canvas-sized r32uint target (cleared to 0) with its own single-sample depth,
    // scissored to the one pixel before the bundles run; that pixel is copied into a 4-byte mappable buffer; the view
    // uniform written last before the submit holds the frame's viewProj
    await ptest('pick-pass', async () => {
        const { F, r, view, frame } = await setup();
        F.pixel = 3;
        const pending = r.pick(view, frame, 123.7, 45.2);
        const pass = F.passes[0], copy = F.copies[0], submit = F.submits[0];
        const color = pass && pass.desc.colorAttachments[0], depth = pass && pass.desc.depthStencilAttachment;
        const ct = color && color.view.texture, dt = depth && depth.view.texture;
        const scissorAt = pass ? pass.calls.findIndex(c => c[0] === 'setScissorRect') : -1;
        const execAt = pass ? pass.calls.findIndex(c => c[0] === 'executeBundles') : -1;
        const lastUniform = submit && F.writes.slice(0, submit.writes).filter(w => w.buffer === r._viewUniform).pop();
        const bundles = pass ? executed(pass) : [];
        const facts = {
            passes: F.passes.length, submits: F.submits.length, copies: F.copies.length,
            target: ct && [ct.format, ct.sampleCount, ct.width, ct.height, !!(ct.desc.usage & GPUTextureUsage.COPY_SRC), !!(ct.desc.usage & GPUTextureUsage.RENDER_ATTACHMENT)].join(),
            depth: dt && [dt.format, dt.sampleCount, dt.width, dt.height].join(),
            clear: color && [color.loadOp, color.storeOp, JSON.stringify(color.clearValue || null), !!color.resolveTarget].join(),
            depthClear: depth && [depth.depthLoadOp, depth.depthClearValue].join(),
            scissor: pass && pass.calls[scissorAt] && pass.calls[scissorAt].slice(1).join(), scissorFirst: scissorAt >= 0 && scissorAt < execAt,
            bundles: bundles.length, pickBundles: F.encoders.filter(isPick).map(e => [e.desc.sampleCount, e.desc.depthStencilFormat].join()),
            copy: copy && [copy.src.texture === ct, ...xyOf(copy.src.origin), ...sizeOf(copy.size), copy.dst.buffer.size,
                copy.dst.buffer.usage === (GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)].join(),
            viewProj: !!lastUniform && sameBytes(lastUniform.bytes.slice(0, 64), new Uint8Array(frame.viewProj.buffer)),
        };
        facts.value = await pending;
        check('pick-pass', facts.passes === 1 && facts.submits === 1 && facts.copies === 1
            && facts.target === 'r32uint,1,800,600,true,true' && facts.depth === 'depth24plus,1,800,600'
            && facts.clear === 'clear,store,{"r":0,"g":0,"b":0,"a":0},false' && facts.depthClear === 'clear,1'
            && facts.scissor === '123,45,1,1' && facts.scissorFirst && facts.bundles === 1 && facts.pickBundles.join(';') === '1,depth24plus'
            && facts.copy === 'true,123,45,1,1,4,true' && facts.viewProj && facts.value === 2, JSON.stringify(facts));
    });
    // the read value v is feature id v - 1, 0 is NO_FEATURE; a pixel outside the canvas, or a disposed renderer,
    // answers NO_FEATURE without a pass
    await ptest('pick-value', async () => {
        const { F, r, view, frame } = await setup();
        const at = (pixel, x = 10, y = 10) => { F.pixel = pixel; return r.pick(view, frame, x, y); };
        const got = { zero: await at(0), one: await at(1), seven: await at(7), top: await at(0xFFFFFFFF) };
        const before = F.submits.length;
        const outside = [await at(5, -1, 10), await at(5, 800, 10), await at(5, 10, 600), await at(5, 10, -0.5)];
        r.dispose();
        const disposed = await at(5);
        check('pick-value', got.zero === FT.NO_FEATURE && got.one === 0 && got.seven === 6 && got.top === 0xFFFFFFFE
            && outside.every(v => v === FT.NO_FEATURE) && disposed === FT.NO_FEATURE && F.submits.length === before,
            JSON.stringify({ got, outside, disposed, submits: F.submits.length - before }));
    });
    // pick bundles are built on the first pick that needs them, kept while the page's visible set and the bind group stay,
    // rebuilt when either changes, use the pick pipeline and draw the visible slots only; colour frames and picks never
    // rebuild each other's bundles; a page with nothing visible runs no bundle
    await ptest('pick-bundle-cache', async () => {
        const { F, r, node, view, frame, payload } = await setup();
        const page = node.tile.pages[0];
        const pickEnc = () => F.encoders.filter(isPick).length, colourEnc = () => F.encoders.filter(e => !isPick(e)).length;
        const lastPass = () => F.passes[F.passes.length - 1];
        await r.pick(view, frame, 1, 1);
        const firstEnc = F.encoders.filter(isPick)[0];
        const first = { pick: pickEnc(), colour: colourEnc(), draws: firstEnc && drawCount(firstEnc),
            pipeline: !!firstEnc && firstEnc.calls[0][0] === 'setPipeline' && firstEnc.calls[0][1] === r._pickPipelines.q16, bundle: executed(lastPass())[0] };
        await r.pick(view, frame, 2, 2);
        const again = { pick: pickEnc(), same: !!first.bundle && executed(lastPass())[0] === first.bundle };
        r._collectBundles([node]);
        await r.pick(view, frame, 3, 3);
        r._collectBundles([node]);
        const apart = { pick: pickEnc(), colour: colourEnc() };
        page.visible.fill(0); page.visible[0] = 1; page.visibleVersion++;
        await r.pick(view, frame, 4, 4);
        const changed = { pick: pickEnc(), draws: drawCount(F.encoders.filter(isPick).pop()) };
        r.setFeatureState(new FT.GpuFeatureTable({ p: {}, q: {}, r: {}, s: {}, t: {} }));   // a new count: a new bind group
        await r.pick(view, frame, 5, 5);
        const rebound = pickEnc();
        page.visible.fill(0); page.visibleVersion++;
        await r.pick(view, frame, 6, 6);
        const none = { pick: pickEnc(), executed: executed(lastPass()).length };
        const facts = { first: { ...first, bundle: !!first.bundle }, again, apart, changed, rebound, none };
        check('pick-bundle-cache', first.pick === 1 && first.colour === 0 && first.draws === payload.pages[0].slotCount && first.pipeline && !!first.bundle
            && again.pick === 1 && again.same && apart.pick === 1 && apart.colour === 1
            && changed.pick === 2 && changed.draws === 1 && rebound === 3 && none.pick === 3 && none.executed === 0, JSON.stringify(facts));
    });
    // two picks in flight read back through two buffers and each gets its own pixel; a later pick reuses a returned buffer
    await ptest('pick-concurrent', async () => {
        const { F, r, view, frame } = await setup();
        F.pixel = 5; const a = r.pick(view, frame, 1, 1);
        F.pixel = 9; const b = r.pick(view, frame, 2, 2);
        const readbacks = F.copies.map(c => c.dst.buffer);
        const [va, vb] = await Promise.all([a, b]);
        const made = F.buffers.length;
        F.pixel = 2; const vc = await r.pick(view, frame, 3, 3);
        const facts = { readbacks: readbacks.length, distinct: readbacks[0] !== readbacks[1], va, vb, vc, newBuffers: F.buffers.length - made,
            reused: !!F.copies[2] && readbacks.includes(F.copies[2].dst.buffer), idle: readbacks.every(x => x.mapState === 'unmapped' && !x.destroyed) };
        check('pick-concurrent', facts.readbacks === 2 && facts.distinct && va === 4 && vb === 8 && vc === 1 && facts.newBuffers === 0 && facts.reused && facts.idle,
            JSON.stringify(facts));
    });
    // the pick targets are made once per canvas size and replaced (the old ones destroyed) when the canvas is resized
    await ptest('pick-targets', async () => {
        const { F, r, view, frame } = await setup();
        await r.pick(view, frame, 1, 1);
        await r.pick(view, frame, 2, 2);
        const once = F.textures.slice();
        view.resize(400, 300);
        F.pixel = 1;
        const v = await r.pick(view, frame, 399, 299);
        const fresh = F.textures.slice(once.length);
        const last = F.copies[F.copies.length - 1];
        const facts = { once: once.map(t => [t.format, t.width, t.height].join()), fresh: fresh.map(t => [t.format, t.width, t.height, t.sampleCount].join()),
            oldDestroyed: once.every(t => t.destroyed), copyAt: last && xyOf(last.src.origin).join(), v };
        check('pick-targets', facts.once.sort().join(';') === 'depth24plus,800,600;r32uint,800,600'
            && facts.fresh.slice().sort().join(';') === 'depth24plus,400,300,1;r32uint,400,300,1'
            && facts.oldDestroyed && facts.copyAt === '399,299' && v === 0, JSON.stringify(facts));
    });
}

// ---------------------------------------------------------------------------------------------
// Property card (GpuInfoPanel.js) on a stand-in InfoPanel base
// ---------------------------------------------------------------------------------------------

async function cardChecks() {
    // Stand-in for InfoPanel (it needs three and the page): records the constructor's arguments and the cards shown.
    // The card element counts 'card' and 'card-cell' as inside it.
    globalThis.InfoPanel = class {
        constructor(camera, scene, canvas) {
            this.args = [camera, scene, canvas];
            this.canvas = canvas;
            this.panel = { style: { display: 'none' }, contains: (t) => t === 'card' || t === 'card-cell' };
            this._downX = null;
            this._downY = null;
            this.shown = [];
        }
        _showPanel(props) { this.shown.push(props); this.panel.style.display = 'block'; }
    };
    let C = null, loadError = null;
    try { C = loadModule('GpuInfoPanel.js'); } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    const ctest = async (name, fn) => {
        try {
            if (!C || !C.GpuInfoPanel) throw new Error(`GpuInfoPanel.js did not load${loadError ? ': ' + loadError : ''}`);
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    const canvas = { id: 'canvas' };
    const PROPS = { a: { name: 'a', kind: 'x' }, b: { name: 'b', kind: 'y' } };
    const click = (x, y, target = 'canvas') => ({ clientX: x, clientY: y, target });

    // a click that moved more than 4 px since the press (a drag) or that lands on the card picks nothing; a click
    // within 4 px picks at the click's own position; the base gets (null, null, canvas)
    await ctest('pick-card-guards', async () => {
        const picks = [];
        const p = new C.GpuInfoPanel(canvas, { pickAt: async (x, y) => { picks.push([x, y].join()); return 'a'; }, propsFor: (n) => PROPS[n] || null });
        p._downX = 10; p._downY = 10;
        p._onClick(click(20, 10));
        p._onClick(click(12, 12, 'card-cell'));
        await settle();
        const guarded = picks.length === 0 && p.shown.length === 0;
        p._onClick(click(13, 12));
        await settle();
        check('pick-card-guards', guarded && picks.join(';') === '13,12' && p.shown.length === 1 && p.shown[0] === PROPS.a
            && p.args[0] === null && p.args[1] === null && p.args[2] === canvas, JSON.stringify({ guarded, picks, shown: p.shown, args: p.args.map(String) }));
    });
    // a picked feature with properties opens the card with them; no feature, or a feature without properties, hides it
    await ctest('pick-card-show-hide', async () => {
        let answer = 'a';
        const asked = [];
        const p = new C.GpuInfoPanel(canvas, { pickAt: async () => answer, propsFor: (n) => { asked.push(n); return PROPS[n] || null; } });
        p._onClick(click(5, 5)); await settle();
        const opened = p.panel.style.display === 'block' && p.shown.length === 1 && p.shown[0] === PROPS.a;
        answer = null; p._onClick(click(5, 5)); await settle();
        const closedOnNothing = p.panel.style.display === 'none' && p.shown.length === 1;
        p.panel.style.display = 'block';
        answer = 'zz'; p._onClick(click(5, 5)); await settle();
        const closedOnNoProps = p.panel.style.display === 'none' && p.shown.length === 1;
        check('pick-card-show-hide', opened && closedOnNothing && closedOnNoProps && asked.join() === 'a,zz',
            JSON.stringify({ opened, closedOnNothing, closedOnNoProps, asked }));
    });
    // when an earlier click's pick returns after a later click's, the card shows the later click's feature
    await ctest('pick-card-latest-click', async () => {
        const waiting = [];
        const p = new C.GpuInfoPanel(canvas, { pickAt: () => new Promise(resolve => waiting.push(resolve)), propsFor: (n) => PROPS[n] || null });
        p._onClick(click(1, 1));
        p._onClick(click(2, 2));
        waiting[1]('b'); await settle();
        waiting[0]('a'); await settle();
        check('pick-card-latest-click', waiting.length === 2 && p.shown.map(x => x.name).join() === 'b' && p.panel.style.display === 'block',
            JSON.stringify({ picks: waiting.length, shown: p.shown.map(x => x.name), display: p.panel.style.display }));
    });
}

// ---------------------------------------------------------------------------------------------
// Opacity, lines, points and the frame's own lines (GpuRenderer, GpuView.render) against the fake device
// ---------------------------------------------------------------------------------------------

// makePickDevice plus pipelines made on first use (createRenderPipeline, marked `sync`) and render passes that
// record setVertexBuffer.
function makeDrawDevice() {
    const F = makePickDevice();
    const d = F.device;
    d.createRenderPipeline = (desc) => { const p = { desc, sync: true }; F.pipelines.push(p); return p; };
    const plainCommandEncoder = d.createCommandEncoder;
    d.createCommandEncoder = (desc) => {
        const cmd = plainCommandEncoder(desc);
        const begin = cmd.beginRenderPass;
        cmd.beginRenderPass = (passDesc) => {
            const pass = begin(passDesc);
            pass.setVertexBuffer = (...a) => pass.calls.push(['setVertexBuffer', ...a]);
            return pass;
        };
        return cmd;
    };
    return F;
}

const pipelineOf = (bundle) => (bundle.calls.find(c => c[0] === 'setPipeline') || [null, null])[1];
const bindGroup1Of = (bundle) => (bundle.calls.find(c => c[0] === 'setBindGroup' && c[1] === 1) || [])[2];
// what a bundle does, one entry per call that matters: '<topology>:<fragment>[:blend][:cull <mode>]' per pipeline,
// 'index <format>', 'draw <args>' / 'drawIndexed <args>'
function bundleSteps(bundle) {
    return bundle.calls.filter(c => ['setPipeline', 'setIndexBuffer', 'draw', 'drawIndexed'].includes(c[0])).map(c => {
        if (c[0] === 'setPipeline') {
            const p = c[1].desc, t = p.fragment.targets[0];
            return `${p.primitive.topology}:${p.fragment.entryPoint}${t.blend ? ':blend' : ''}${p.primitive.cullMode && p.primitive.cullMode !== 'none' ? `:cull ${p.primitive.cullMode}` : ''}`;
        }
        if (c[0] === 'setIndexBuffer') return `index ${c[2]}`;
        return `${c[0]} ${c.slice(1).join(',')}`;
    });
}
// the floats of the last view-uniform write before submit i
function viewFloatsAt(F, r, i) {
    const w = F.writes.slice(0, F.submits[i].writes).filter(x => x.buffer === r._viewUniform).pop();
    return w ? Array.from(new Float32Array(w.bytes.slice().buffer)) : null;
}

async function drawChecks() {
    let R = null, loadError = null;
    try { R = loadModule('GpuRenderer.js'); } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    const Q14_BYTES = fixtureBytes('/tiles/q14/0/0/0/0.glb');
    // a check cannot pass without running the renderer: every check goes through dtest
    const dtest = async (name, fn) => {
        try {
            if (!R || !R.GpuRenderer) throw new Error(`GpuRenderer.js did not load${loadError ? ': ' + loadError : ''}`);
            if (!W.decodeTile || !DEC || !Q14_BYTES) throw new Error('the tile worker functions, the meshopt decoder or the q14 fixture did not load');
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    // A renderer on the draw device with its startup pipelines, `count` copies of `payload` on the GPU (one store node
    // each, every slot visible), an 800 × 600 view and a frame drawing those nodes.
    const setup = async (payload = decodeAll(Q14_BYTES, { origin: [50, 50, 50], smooth: false }), count = 1) => {
        const F = makeDrawDevice();
        const r = new R.GpuRenderer(F.device, { format: 'bgra8unorm' });
        await r._createPipelines();
        const nodes = [];
        for (let i = 0; i < count; i++) {
            const handle = await r.addTile(payload);
            nodes.push({ tile: { pages: payload.pages.map((p, k) => ({ gpu: handle.pages[k], slotCount: p.slotCount, slotDraw: p.slotDraw,
                visible: new Uint8Array(p.slotCount).fill(1), visibleVersion: 1 })) } });
        }
        const view = r.createView(fakeCanvas(800, 600));
        const frame = { viewProj: Float32Array.from({ length: 16 }, (_, i) => i + 0.5), background: [0, 0, 0], tiles: nodes, opacity: 1,
            origin: [50, 50, 50], slice: null, lines: [] };
        return { F, r, nodes, view, frame, payload };
    };
    const lastPass = (F) => F.passes[F.passes.length - 1];

    // opacity 1 draws through the opaque pipeline; below 1 through blended ones (src-alpha / one-minus-src-alpha, depth
    // tested, not written), back faces first then front faces, as two bundles per page made once: other values below 1
    // and the way back to 1 reuse the bundles already made, and the pipelines are made once
    await dtest('draw-blend-pipelines', async () => {
        const { F, r, view, frame, payload } = await setup();
        const n = payload.pages[0].slotCount;
        const run = (opacity) => {
            view.render({ ...frame, opacity });
            return { enc: F.encoders.length, bundles: executed(lastPass(F)).slice(), draws: r.drawCalls, pipelines: F.pipelines.length,
                opacity: viewFloatsAt(F, r, F.submits.length - 1)[16] };
        };
        const one = run(1), half = run(0.5), third = run(0.3), again = run(1);
        const desc = (b) => pipelineOf(b).desc;
        const blendOf = (b) => JSON.stringify(desc(b).fragment.targets[0].blend || null);
        const THREE_BLEND = JSON.stringify({ color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } });
        const facts = {
            one: [one.enc, one.bundles.length, pipelineOf(one.bundles[0]) === r._pipelines.q16, one.draws === n, one.opacity].join(),
            half: [half.enc, half.bundles.length, half.draws === 2 * n, Math.abs(half.opacity - 0.5) < 1e-6].join(),
            passes: half.bundles.map(b => [desc(b).primitive.cullMode, blendOf(b) === THREE_BLEND, desc(b).depthStencil.depthWriteEnabled,
                desc(b).depthStencil.depthCompare, desc(b).fragment.entryPoint, desc(b).multisample.count, drawCount({ calls: b.calls }) === n].join()),
            third: [third.enc, third.bundles[0] === half.bundles[0], third.bundles[1] === half.bundles[1], Math.abs(third.opacity - 0.3) < 1e-6, third.pipelines === half.pipelines].join(),
            again: [again.enc, again.bundles.length, again.bundles[0] === one.bundles[0]].join(),
            made: F.pipelines.filter(p => p.sync).length,
        };
        check('draw-blend-pipelines', facts.one === '1,1,true,true,1' && facts.half === '3,2,true,true'
            && facts.passes.join(';') === 'front,true,false,less,fsMesh,4,true;back,true,false,less,fsMesh,4,true'
            && facts.third === '3,true,true,true,true' && facts.again === '3,1,true' && facts.made === 2, JSON.stringify(facts));
    });
    // blended, each tile draws the back faces of all its pages, then their front faces, and then the next tile follows
    // (a tile with a quantized and a float page, loaded twice)
    await dtest('draw-blend-tile-order', async () => {
        const MIXED = synth([{ extras: { name: 'q' }, positions: q16Tri(), stride: 8 }, { extras: { name: 'f' }, positions: f32Tri() }]);
        const { F, nodes, view, frame } = await setup(decodeAll(makeGlb(MIXED.json, MIXED.bin), { origin: [0, 0, 0], smooth: false }), 2);
        const names = new Map();
        nodes.forEach((node, i) => node.tile.pages.forEach((page, k) => names.set(page.gpu.bindGroup, `${'AB'[i]}${k}`)));
        view.render({ ...frame, opacity: 0.5 });
        const order = executed(lastPass(F)).map(b => `${names.get(bindGroup1Of(b))}:${pipelineOf(b).desc.primitive.cullMode}`).join(',');
        check('draw-blend-tile-order', nodes[0].tile.pages.length === 2
            && order === 'A0:front,A1:front,A0:back,A1:back,B0:front,B1:front,B0:back,B1:back', order);
    });
    // a page with a triangle, a line and a point slot (loaded as two tiles, A and B): one bundle sets the triangle,
    // line-list and point-list pipelines in turn (same vertex buffers; lines and points unlit) and draws each slot with
    // its own range. Blended, only triangles blend, as in the old viewer (its opacity touches meshes only): the lines and
    // points of every tile come first, through the same opaque depth-writing pipelines as at opacity 1, then each tile's
    // back-face and front-face triangles; no blended line or point pipeline is ever made. The pick bundle draws all three
    // through pick pipelines of the same topologies
    await dtest('draw-lines-points', async () => {
        const LP = synth([{ extras: { name: 't' }, positions: f32Tri() },
            { extras: { name: 'l' }, positions: new Float32Array([0, 0, 0, 1, 1, 1]), indices: new Uint16Array([0, 1]), mode: 1 },
            { extras: { name: 'p' }, positions: f32Tri(), mode: 0 }]);
        const { F, r, nodes, view, frame } = await setup(decodeAll(makeGlb(LP.json, LP.bin), { origin: [0, 0, 0], smooth: false }), 2);
        const names = new Map();
        nodes.forEach((node, i) => node.tile.pages.forEach(page => names.set(page.gpu.bindGroup, 'AB'[i])));
        const steps = (bundles) => bundles.map(b => `${names.get(bindGroup1Of(b))}: ${bundleSteps(b).join(' | ')}`);
        const linePointPipelines = (bundles) => bundles.flatMap(b => b.calls.filter(c => c[0] === 'setPipeline' && c[1].desc.primitive.topology !== 'triangle-list').map(c => c[1]));
        view.render(frame);
        const opaque = executed(lastPass(F)), opaqueDraws = r.drawCalls;
        const lazy = F.pipelines.filter(p => p.sync);
        view.render({ ...frame, opacity: 0.5 });
        const blended = executed(lastPass(F)), blendedDraws = r.drawCalls;
        await r.pick(view, frame, 1, 1);
        const pick = executed(lastPass(F));
        const vertexOf = (p) => JSON.stringify([p.desc.vertex.entryPoint, p.desc.vertex.buffers]);
        const sameBuffers = lazy.every(p => vertexOf(p) === vertexOf(r._pipelines.f32) || p.desc.fragment.entryPoint === 'fsPick');
        const opaqueLP = linePointPipelines(opaque), blendedLP = linePointPipelines(blended);
        const ALL = 'triangle-list:fsMesh | draw 3,1,0 | line-list:fsUnlit | index uint16 | drawIndexed 2,1,0,3 | point-list:fsUnlit | draw 3,1,5';
        const LINES_POINTS = 'line-list:fsUnlit | index uint16 | drawIndexed 2,1,0,3 | point-list:fsUnlit | draw 3,1,5';
        const facts = {
            opaque: steps(opaque), opaqueDraws,
            lazy: lazy.map(p => [p.desc.primitive.topology, p.desc.depthStencil.depthWriteEnabled, p.desc.multisample.count].join()).join(';'),
            sameBuffers,
            blended: steps(blended), blendedDraws,
            blendedLinePointsOpaque: blendedLP.length === 4 && blendedLP.every(p => opaqueLP.includes(p) && p.desc.depthStencil.depthWriteEnabled && !p.desc.fragment.targets[0].blend),
            blendedLinePointPipelines: F.pipelines.filter(p => p !== r._linePipeline && p.desc.primitive.topology !== 'triangle-list' && p.desc.fragment.targets[0].blend).length,
            pick: steps(pick),
            pickTargets: pick.length ? pick[0].calls.filter(c => c[0] === 'setPipeline')
                .map(c => [c[1].desc.fragment.targets[0].format, c[1].desc.multisample.count, c[1].desc.depthStencil.depthWriteEnabled].join()).join(';') : '',
        };
        const PICK = 'triangle-list:fsPick | draw 3,1,0 | line-list:fsPick | index uint16 | drawIndexed 2,1,0,3 | point-list:fsPick | draw 3,1,5';
        check('draw-lines-points', facts.opaque.join(' || ') === [`A: ${ALL}`, `B: ${ALL}`].join(' || ') && facts.opaqueDraws === 6
            && facts.lazy === 'line-list,true,4;point-list,true,4' && facts.sameBuffers
            && facts.blended.join(' || ') === [`A: ${LINES_POINTS}`, `B: ${LINES_POINTS}`,
                'A: triangle-list:fsMesh:blend:cull front | draw 3,1,0', 'A: triangle-list:fsMesh:blend:cull back | draw 3,1,0',
                'B: triangle-list:fsMesh:blend:cull front | draw 3,1,0', 'B: triangle-list:fsMesh:blend:cull back | draw 3,1,0'].join(' || ')
            && facts.blendedDraws === 8 && facts.blendedLinePointsOpaque && facts.blendedLinePointPipelines === 0
            && facts.pick.join(' || ') === [`A: ${PICK}`, `B: ${PICK}`].join(' || ')
            && facts.pickTargets === 'r32uint,1,true;r32uint,1,true;r32uint,1,true', JSON.stringify(facts));
    });
    // the frame's lines: drawn after the tiles' bundles in the same pass through the frame-lines pipeline (blended, depth
    // tested, not written), xyz + rgba per vertex, whole segments only; the buffer is written only when the entries change
    // and replaced (the old one destroyed) when they outgrow it; no entries, no draw; the pick pass draws no lines
    await dtest('draw-frame-lines', async () => {
        const { F, r, view, frame } = await setup();
        const A = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 9, 9, 9]);   // two segments and a lone vertex
        const color = [0.1, 0.2, 0.3, 0.35];
        const lineCalls = (pass) => { const at = pass.calls.findIndex(c => c[0] === 'executeBundles'); return pass.calls.slice(at + 1).filter(c => c[0] !== 'end'); };
        view.render({ ...frame, lines: [{ positions: A, color }] });
        const first = lineCalls(lastPass(F));
        const buf = view._lines;
        const written = F.writes.filter(w => w.buffer === buf);
        const data = written.length ? Array.from(new Float32Array(written[written.length - 1].bytes.slice().buffer)) : [];
        const want = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1].flatMap((v, i, a) => (i % 3 === 2 ? [a[i - 2], a[i - 1], v, ...color] : [])).map(Math.fround);
        view.render({ ...frame, lines: [{ positions: A, color: [...color] }] });
        const rewrites = F.writes.filter(w => w.buffer === buf).length - written.length;
        const B = new Float32Array(60);   // ten segments: more than the buffer holds
        view.render({ ...frame, lines: [{ positions: A, color }, { positions: B, color: [1, 1, 1, 1] }] });
        const grown = { replaced: view._lines !== buf && buf.destroyed, draw: lineCalls(lastPass(F)).find(c => c[0] === 'draw') };
        view.render({ ...frame, lines: [] });
        const none = lineCalls(lastPass(F)).length;
        await r.pick(view, { ...frame, lines: [{ positions: A, color }] }, 1, 1);
        const pickDraws = lastPass(F).calls.filter(c => c[0] === 'draw').length;
        const p = r._linePipeline && r._linePipeline.desc;
        const facts = {
            first: first.map(c => c[0] === 'setPipeline' ? `pipeline ${c[1] === r._linePipeline}` : c[0] === 'setBindGroup' ? `group ${c[1]} ${c[2] === r._frameBindGroup}`
                : c[0] === 'setVertexBuffer' ? `vertex ${c[1]} ${c[2] === buf}` : `${c[0]} ${c.slice(1).join(',')}`).join(' | '),
            data: data.length === want.length && data.every((v, i) => v === want[i]),
            pipeline: p ? [p.vertex.entryPoint, p.fragment.entryPoint, p.primitive.topology, !!p.fragment.targets[0].blend,
                p.depthStencil.depthWriteEnabled, p.depthStencil.depthCompare, p.multisample.count].join() : null,
            rewrites, grown: [grown.replaced, grown.draw && grown.draw[1]].join(), none, pickDraws,
        };
        check('draw-frame-lines', facts.first === 'pipeline true | group 0 true | vertex 0 true | draw 4' && facts.data
            && facts.pipeline === 'vsFrameLine,fsFrameLine,line-list,true,false,less,4' && facts.rewrites === 0
            && facts.grown === 'true,24' && facts.none === 0 && facts.pickDraws === 0, JSON.stringify(facts));
    });
}

// ---------------------------------------------------------------------------------------------
// Slice plane: the shared view uniform, the shaders' discard, and the frame built from SlicePlanePanel (GpuMain.js)
// ---------------------------------------------------------------------------------------------

// three.core.js with the names SlicePlanePanel and GpuMain use.
function loadThreeForPanel() {
    const src = readFile(`${jsDir}/vendor/three/build/three.core.js`).replace(/^export\s*\{[^}]*\};?\s*$/m, '');
    return new Function(`${src}\nreturn { Matrix4, Vector3, Box3, Plane, Euler, BufferGeometry, Float32BufferAttribute, LineBasicMaterial, LineSegments,
        PerspectiveCamera, WebGPUCoordinateSystem };`)();
}

// Just enough DOM for SlicePlanePanel's controls: elements record children and listeners; fire(type) runs them.
function makePanelDom() {
    const all = [];
    const element = (tag) => {
        const el = { tagName: tag, style: {}, children: [], listeners: {},
            appendChild(c) { this.children.push(c); return c; },
            addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
            fire(type) { for (const fn of this.listeners[type] || []) fn({ type, target: this }); } };
        all.push(el);
        return el;
    };
    const container = element('div');
    return { all, container, document: { createElement: element, createTextNode: (text) => ({ text }),
        getElementById: (id) => (id === 'slice-controls' ? container : all.find(e => e.id === id) || null) } };
}

async function sliceChecks() {
    let R = null, loadError = null;
    try { R = loadModule('GpuRenderer.js'); } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    const Q14_BYTES = fixtureBytes('/tiles/q14/0/0/0/0.glb');
    const ctest = async (name, fn) => {
        try {
            if (!R || !R.GpuRenderer) throw new Error(`GpuRenderer.js did not load${loadError ? ': ' + loadError : ''}`);
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };

    // the frame's slice plane lands in the per-view uniform (floats 20-23, after viewProj and opacity) written before both
    // the colour and the pick submit; no plane (null or absent) writes (0, 0, 0, 1), which keeps every fragment
    await ctest('slice-view-uniform', async () => {
        if (!W.decodeTile || !DEC || !Q14_BYTES) throw new Error('the tile worker functions, the meshopt decoder or the q14 fixture did not load');
        const F = makeDrawDevice();
        const r = new R.GpuRenderer(F.device, { format: 'bgra8unorm' });
        await r._createPipelines();
        const payload = decodeAll(Q14_BYTES, { origin: [50, 50, 50], smooth: false });
        const handle = await r.addTile(payload);
        const node = { tile: { pages: payload.pages.map((p, k) => ({ gpu: handle.pages[k], slotCount: p.slotCount, slotDraw: p.slotDraw,
            visible: new Uint8Array(p.slotCount).fill(1), visibleVersion: 1 })) } };
        const view = r.createView(fakeCanvas(800, 600));
        const base = { viewProj: Float32Array.from({ length: 16 }, (_, i) => i + 0.5), background: [0, 0, 0], tiles: [node], opacity: 0.75, origin: [50, 50, 50] };
        const plane = [0.6, 0, -0.8, 12.5];
        const tail = () => viewFloatsAt(F, r, F.submits.length - 1).slice(16, 24);
        view.render({ ...base, slice: { plane } });
        const colour = tail();
        await r.pick(view, { ...base, slice: { plane } }, 2, 2);
        const pick = tail();
        view.render({ ...base, slice: null });
        const colourOff = tail();
        await r.pick(view, base, 2, 2);
        const pickOff = tail();
        const want = [0.75, 0, 0, 0, ...plane].map(Math.fround), off = [0.75, 0, 0, 0, 0, 0, 0, 1].map(Math.fround);
        const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
        check('slice-view-uniform', same(colour, want) && same(pick, want) && same(colourOff, off) && same(pickOff, off)
            && F.submits.length === 4, JSON.stringify({ colour, pick, colourOff, pickOff, submits: F.submits.length }));
    });
    // every tile fragment shader (fsMesh, fsMeshSmooth, fsUnlit, fsPick) discards on the cut-away side through sliced(),
    // which reads the View's slice (declared right after opacity: a vec4 at byte 80, float 20); the flat normal's
    // derivatives come before the discard; the frame lines' fragment shader never discards
    await ctest('slice-shader-discards', async () => {
        const S = loadModule('GpuShaders.js');
        const wgsl = S.MESH_WGSL;
        const body = (name) => { const at = wgsl.indexOf(`fn ${name}(`); if (at < 0) return ''; const end = wgsl.indexOf('\n}\n', at); return wgsl.slice(at, end); };
        const guarded = (name) => /if \(sliced\(\w+\.rel\)\) \{\s*discard;\s*\}/.test(body(name));
        const facts = {
            guarded: ['fsMesh', 'fsMeshSmooth', 'fsUnlit', 'fsPick'].map(guarded),
            derivativesFirst: ['fsMesh', 'fsMeshSmooth'].map(n => body(n).indexOf('flatNormal(') >= 0 && body(n).indexOf('flatNormal(') < body(n).indexOf('discard')),
            frameLines: body('fsFrameLine').length > 0 && !body('fsFrameLine').includes('discard'),
            test: /return dot\(view\.slice\.xyz, rel\) \+ view\.slice\.w < 0\.0;/.test(body('sliced')),
            layout: /viewProj: mat4x4f,\s*opacity: f32,\s*(\/\/[^\n]*\n\s*)*slice: vec4f,\s*\}/.test(wgsl),
            off: String(S.SLICE_OFF) === '0,0,0,1',
        };
        check('slice-shader-discards', facts.guarded.every(Boolean) && facts.derivativesFirst.every(Boolean) && facts.frameLines && facts.test
            && facts.layout && facts.off, JSON.stringify(facts));
    });
    // GpuMain turns the unchanged SlicePlanePanel into the frame: no plane and no lines until the panel has bounds and is
    // enabled; then a plane that keeps exactly the world points three's clipPlane keeps (relative to the origin), on every
    // axis and flipped, and the helper grid as one lines entry (its 100 vertices placed by the panel's helper, minus the
    // origin, in the grid colour); both kept until the panel changes or the origin moves
    const saved = { THREE: globalThis.THREE, SlicePlanePanel: globalThis.SlicePlanePanel };
    const added = ['document', 'window', 'location', 'URLSearchParams'].filter(k => !(k in globalThis));
    try {
        await ctest('slice-frame-from-panel', async () => {
            const THREE = loadThreeForPanel();
            globalThis.THREE = THREE;
            const dom = makePanelDom();
            globalThis.document = dom.document;
            globalThis.window = { addEventListener() {} };
            globalThis.location = { search: '' };
            globalThis.URLSearchParams = class { constructor() {} get() { return null; } };
            const panels = [];
            const Panel = loadModule('SlicePlanePanel.js').SlicePlanePanel;
            globalThis.SlicePlanePanel = class extends Panel { constructor(...a) { super(...a); panels.push(this); } };
            const M = loadModule('GpuMain.js', ['createSlicePanel', 'sliceFrameParts', 'SLICE_GRID_COLOR']);
            if (!M.createSlicePanel || !M.sliceFrameParts) throw new Error('GpuMain.js has no createSlicePanel / sliceFrameParts');
            M.createSlicePanel();
            const panel = panels[0];
            const byId = (id) => dom.all.find(e => e.id === id);
            const axisRadios = () => dom.all.filter(e => e.name === 'slice-axis');
            const radio = (ax) => axisRadios().find(e => e.value === ax);
            // choosing an axis unchecks the others, as a radio group does, and fires 'change' on the chosen one
            const chooseAxis = (ax) => { for (const r of axisRadios()) r.checked = r.value === ax; radio(ax).fire('change'); };
            const flip = dom.all.find(e => e.tagName === 'button');
            const origin = [50, 50, 50];
            const empty = (parts) => parts.slice === null && parts.lines.length === 0;
            const before = empty(M.sliceFrameParts(origin));
            panel.updateBounds(new THREE.Box3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(100, 100, 100)));
            const boundsOnly = empty(M.sliceFrameParts(origin));
            const toggle = byId('slice-toggle');
            toggle.checked = true; toggle.fire('change');
            // the frame's plane keeps p exactly when three's plane keeps origin + p
            const points = Array.from({ length: 200 }, (_, i) => [(i * 37) % 101, (i * 53) % 103, (i * 71) % 107]);
            const agrees = (parts) => points.every(([x, y, z]) => {
                const [nx, ny, nz, d] = parts.slice.plane;
                const ours = nx * (x - origin[0]) + ny * (y - origin[1]) + nz * (z - origin[2]) + d >= 0;
                return ours === (panel.clipPlane.distanceToPoint(new THREE.Vector3(x, y, z)) >= 0);
            });
            const cases = [];
            for (const [ax, pos, flipped] of [['z', 40, false], ['x', 30, false], ['y', 70, false], ['y', 70, true], ['z', 10, true]]) {
                if (!radio(ax).checked) chooseAxis(ax);
                panel._slider.value = String(pos); panel._slider.fire('input');
                if (panel.flipped !== flipped) flip.fire('click');
                const parts = M.sliceFrameParts(origin);
                cases.push([ax, pos, flipped, !!parts.slice && agrees(parts), parts.slice && parts.slice.plane.map(v => +v.toFixed(3)).join(' ')].join(':'));
            }
            // z at 40 %, not flipped: the grid lies on z = 40 - 0.2 (moved into the kept half), 105 units wide
            chooseAxis('z');
            panel._slider.value = '40'; panel._slider.fire('input');
            if (panel.flipped) flip.fire('click');
            const parts = M.sliceFrameParts(origin);
            const pos = parts.lines.length === 1 ? parts.lines[0].positions : new Float32Array(0);
            const zs = [], xs = [];
            for (let i = 0; i < pos.length; i += 3) { xs.push(pos[i]); zs.push(pos[i + 2]); }
            const grid = { entries: parts.lines.length, vertices: pos.length / 3, color: parts.lines.length && parts.lines[0].color.map(v => +v.toFixed(4)).join(),
                z: zs.every(z => Math.abs(z - (39.8 - 50)) < 1e-4), x: [Math.min(...xs), Math.max(...xs)].map(v => +v.toFixed(3)).join() };
            const cached = M.sliceFrameParts(origin) === parts && M.sliceFrameParts([50, 50, 50]) !== parts;
            toggle.checked = false; toggle.fire('change');
            const off = empty(M.sliceFrameParts(origin));
            const facts = { before, boundsOnly, cases, grid, cached, off };
            check('slice-frame-from-panel', before && boundsOnly && cases.every(c => c.split(':')[3] === 'true')
                && cases[0].endsWith(':0 0 -1 -10') && grid.entries === 1 && grid.vertices === 100 && grid.z && grid.x === '-52.5,52.5'
                && grid.color === [0x6f / 255, 0xdf / 255, 0xaf / 255, 0.35].map(v => +v.toFixed(4)).join() && cached && off, JSON.stringify(facts));
        });
    } finally {
        globalThis.THREE = saved.THREE;
        globalThis.SlicePlanePanel = saved.SlicePlanePanel;
        for (const k of added) delete globalThis[k];
    }
}

// ---------------------------------------------------------------------------------------------
// Overview panels (GpuOverviewPanel.js next to the old OverviewPanel.js), the renderer's poster quads, lines drawn on
// top and blended tile order, and the axis gizmo (GpuAxisGizmo.js)
// ---------------------------------------------------------------------------------------------

// three.core.js with the names the overview panels (old and new) and the gizmo use.
function loadThreeForOverview() {
    const src = readFile(`${jsDir}/vendor/three/build/three.core.js`).replace(/^export\s*\{[^}]*\};?\s*$/m, '');
    return new Function(`${src}\nreturn { Matrix4, Vector3, Box3, Quaternion, OrthographicCamera, PerspectiveCamera, WebGPUCoordinateSystem,
        Group, BufferGeometry, BufferAttribute, Float32BufferAttribute, LineBasicMaterial, LineSegments, MeshBasicMaterial, Mesh, Color };`)();
}

// A 2D context that records its drawing calls; stroke, fill and fillText carry the style in force.
function make2dContext() {
    const ctx = { calls: [], strokeStyle: '#000000', fillStyle: '#000000', lineWidth: 1, font: '', textAlign: 'start', textBaseline: 'alphabetic' };
    for (const m of ['clearRect', 'beginPath', 'closePath', 'moveTo', 'lineTo', 'arc', 'ellipse', 'setTransform']) ctx[m] = (...a) => ctx.calls.push([m, ...a]);
    ctx.stroke = () => ctx.calls.push(['stroke', ctx.strokeStyle, ctx.lineWidth]);
    ctx.fill = () => ctx.calls.push(['fill', ctx.fillStyle]);
    ctx.fillRect = (x, y, w, h) => ctx.calls.push(['fillRect', x, y, w, h, ctx.fillStyle]);
    ctx.fillText = (text, x, y) => ctx.calls.push(['fillText', text, x, y, ctx.fillStyle, ctx.font]);
    return ctx;
}

// A canvas element laid out at (left, top) with a CSS size; it records listeners; getContext('2d') gives one recording context.
function makeCanvasEl(width, height, left = 0, top = 0) {
    return { tagName: 'canvas', width: 300, height: 150, style: {}, listeners: {}, offsetLeft: left, offsetTop: top, rect: { left, top, width, height }, ctx: null,
        getBoundingClientRect() { const r = this.rect; return { left: r.left, top: r.top, width: r.width, height: r.height, right: r.left + r.width, bottom: r.top + r.height }; },
        addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
        getContext(kind) { return kind === '2d' ? (this.ctx || (this.ctx = make2dContext())) : null; } };
}

// The overview column's elements (ids of index.html); the panel canvases are 349 × 380 and 349 × 381 CSS px.
function makeOverviewDom() {
    const els = {};
    for (const i of [0, 1]) {
        els[`overview-canvas-${i}`] = makeCanvasEl(349, 380 + i, 1051, 51 + 400 * i);
        els[`overview-label-${i}`] = { textContent: i ? 'XZ' : 'XY' };
        const line = { style: {} }, label = { textContent: '' };
        els[`overview-scale-${i}`] = { line, label, querySelector: (s) => (s === '.scale-bar-line' ? line : s === '.scale-bar-label' ? label : null) };
        const axis = makeCanvasEl(60, 60);
        axis.width = 60; axis.height = 60;
        els[`overview-axis-${i}`] = { canvas: axis, querySelector: (s) => (s === 'canvas' ? axis : null) };
    }
    return { els, document: { getElementById: (id) => els[id] || null } };
}

// Stand-in renderer for the panels: views record their frames and sizes; textures record their image and destroy().
function makePanelRenderer() {
    const PR = { views: [], textures: [], maxTextureSize: 8192 };
    PR.createView = (canvas) => {
        const v = { canvas, frames: [], sizes: [],
            resize(w, h) { this.sizes.push([w, h]); canvas.width = Math.max(1, Math.floor(w)); canvas.height = Math.max(1, Math.floor(h)); },
            render(frame) { this.frames.push(frame); } };
        PR.views.push(v);
        return v;
    };
    PR.createTexture = (image) => { const t = { image, destroyed: false, destroy() { this.destroyed = true; } }; PR.textures.push(t); return t; };
    return PR;
}

async function overviewChecks() {
    const KEYS = ['THREE', 'document', 'window', 'fetch', 'createImageBitmap'];
    const saved = KEYS.map(k => [k, k in globalThis, globalThis[k]]);
    let T3 = null, OLD = null, NEW = null, GIZ = null, R = null, loadError = null;
    try {
        T3 = loadThreeForOverview();
        globalThis.THREE = T3;
        OLD = loadModule('OverviewPanel.js');
        NEW = loadModule('GpuOverviewPanel.js');
        GIZ = loadModule('GpuAxisGizmo.js');
        R = loadModule('GpuRenderer.js');
    } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    const Q14_BYTES = fixtureBytes('/tiles/q14/0/0/0/0.glb');
    // a check cannot pass without running the modules: every check goes through otest
    const otest = async (name, fn) => {
        try {
            if (loadError) throw new Error(`a module did not load: ${loadError}`);
            if (!OLD.OverviewPanel || !NEW.GpuOverviewPanel || !GIZ.GpuAxisGizmo || !R.GpuRenderer) throw new Error('a module lacks its export');
            if (!W.decodeTile || !DEC || !Q14_BYTES) throw new Error('the tile worker functions, the meshopt decoder or the q14 fixture did not load');
            globalThis.THREE = T3;
            globalThis.window = { devicePixelRatio: 2, addEventListener() {} };
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    const V = (x, y, z) => new T3.Vector3(x, y, z);
    const box = ([a, b, c], [d, e, f]) => new T3.Box3(V(a, b, c), V(d, e, f));
    const vec = (v) => [v.x, v.y, v.z];
    const boxArr = (b) => (b ? [...vec(b.min), ...vec(b.max)] : null);
    const near = (a, b, tol = 1e-3) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= tol);
    const hexOf = (c) => (Math.round(c[0] * 255) << 16) | (Math.round(c[1] * 255) << 8) | Math.round(c[2] * 255);
    const lastPass = (F) => F.passes[F.passes.length - 1];
    const ORIGIN = [450, 200, 1150];
    const B2 = [[-37.5, 12, 1000], [912.25, 410, 1333]];

    // An old panel (OverviewPanel with the parts initDOM makes for it set by hand, its WebGL renderers left out) and a new
    // one (GpuOverviewPanel through its own initDOM), each on its own copy of the overview DOM; each records its
    // selection callbacks as JSON [center, ring, box].
    const pair = () => {
        const oldDom = makeOverviewDom(), newDom = makeOverviewDom();
        const oldCalls = [], newCalls = [];
        const rec = (calls) => (center, ring, b) => calls.push(JSON.stringify([vec(center), ring, boxArr(b)]));
        const oldP = new OLD.OverviewPanel({ onSelectionChange: rec(oldCalls) });
        oldP._canvases = [0, 1].map(i => oldDom.els[`overview-canvas-${i}`]);
        oldP._labels = [0, 1].map(i => oldDom.els[`overview-label-${i}`]);
        oldP._scaleBars = [0, 1].map(i => oldDom.els[`overview-scale-${i}`]);
        oldP._axisCanvases = [0, 1].map(i => oldDom.els[`overview-axis-${i}`].canvas);
        oldP._cameras = [0, 1].map(() => new T3.OrthographicCamera(-1, 1, 1, -1, -1e7, 1e7));
        oldP._overlayGroups = [new T3.Group(), new T3.Group()];
        oldP._drawAxisIndicators();
        const PR = makePanelRenderer();
        const tileList = [];
        globalThis.document = newDom.document;
        const newP = new NEW.GpuOverviewPanel({ onSelectionChange: rec(newCalls), renderer: PR, getTiles: () => tileList, getOrigin: () => ORIGIN });
        newP.initDOM();
        return { oldP, newP, oldCalls, newCalls, PR, oldDom, newDom, tileList };
    };

    try {
        // crosshair (centred, snapped to its tile at the current zoom), selection box and the selection callback after
        // setBounds and setRing are the old panel's numbers, for 4 boxes (one flat: no selection box) × zooms 0-3 × rings 0-2
        await otest('ov-selection-maths', async () => {
            const BOUNDS = [[[0, 0, 0], [100, 100, 100]], B2, [[5, 5, 5], [6, 9, 300]], [[0, 0, 7], [10, 10, 7]]];
            const diffs = [];
            let n = 0, nullBoxes = 0;
            const state = (p) => JSON.stringify({ cross: vec(p.crosshairPos), sel: boxArr(p._computeSelectionBox()), zoomFactor: p.zoomFactor,
                base: p.baseUrl, maxZoom: p.maxZoom, bounds: boxArr(p.bounds) });
            for (const [lo, hi] of BOUNDS) for (const zoom of [0, 1, 2, 3]) for (const ring of [0, 1, 2]) {
                const { oldP, newP, oldCalls, newCalls } = pair();
                for (const p of [oldP, newP]) { p.currentZoom = zoom; p.setBounds(box(lo, hi), 4, '/tiles/x'); }
                const a0 = state(oldP), b0 = state(newP);
                for (const p of [oldP, newP]) p.setRing(ring);
                const a1 = state(oldP), b1 = state(newP);
                n++;
                if (newP._computeSelectionBox() === null) nullBoxes++;
                if (a0 !== b0 || a1 !== b1 || oldCalls.join('|') !== newCalls.join('|') || newCalls.length !== 1) diffs.push({ lo, hi, zoom, ring, a1, b1, oldCalls, newCalls });
            }
            check('ov-selection-maths', n === 48 && nullBoxes === 12 && diffs.length === 0, JSON.stringify({ n, nullBoxes, diffs: diffs.slice(0, 2) }));
        });

        // clicks in either panel (through the listener initDOM added) under each axis pair move the crosshair, the cameras
        // and the selection exactly as the old panel's _onClick; wheel zoom (through the listener, default prevented) keeps
        // the old zoom factor and its clamps; scale bars, labels and axis indicators come out the same
        await otest('ov-click-and-wheel', async () => {
            const { oldP, newP, oldCalls, newCalls, oldDom, newDom } = pair();
            const camState = (p) => JSON.stringify(p._cameras.map(c => [c.left, c.right, c.top, c.bottom, ...vec(c.position), ...vec(c.up),
                c.quaternion.x, c.quaternion.y, c.quaternion.z, c.quaternion.w]));
            const frame = () => { for (const c of oldP._cameras) c.updateMatrixWorld(); newP.render(); };   // a frame between inputs, as on the page
            for (const p of [oldP, newP]) { p.metersPerUnit = 8e-9; p.currentZoom = 2; p.setBounds(box(...B2), 3, '/tiles/x/'); p.setRing(1); }
            newP.resize();
            frame();
            const same = () => vec(oldP.crosshairPos).join() === vec(newP.crosshairPos).join() && camState(oldP) === camState(newP) && oldCalls.join('|') === newCalls.join('|');
            const steps = [['start', same()]];
            const crossings = new Set();
            for (const [axes, i, x, y] of [['xy-xz', 0, 1100, 200], ['xy-xz', 1, 1300, 700], ['xz-yz', 0, 1060, 60], ['xz-yz', 1, 1390, 770],
                ['xy-yz', 1, 1200, 600], ['xy-yz', 0, 1052, 430]]) {
                if (oldP._axisPair !== axes) { for (const p of [oldP, newP]) p.setAxisPair(axes); frame(); }
                const ev = { clientX: x, clientY: y };
                oldP._onClick(i, ev);
                for (const fn of newDom.els[`overview-canvas-${i}`].listeners.click || []) fn(ev);
                frame();
                crossings.add(vec(newP.crosshairPos).join());
                steps.push([axes, i, same()]);
            }
            let wheelOk = true, prevented = true;
            for (const d of [120, 120, -120, ...Array(60).fill(120), ...Array(200).fill(-120)]) {
                const ev = { deltaY: d, preventDefault() {} }, ev2 = { deltaY: d, prevented: false, preventDefault() { this.prevented = true; } };
                oldP._onWheel(ev);
                for (const fn of newDom.els['overview-canvas-0'].listeners.wheel || []) fn(ev2);
                wheelOk = wheelOk && oldP.zoomFactor === newP.zoomFactor;
                prevented = prevented && ev2.prevented;
            }
            frame();
            for (const i of [0, 1]) oldP._updateScaleBar(i);
            const bars = (dom) => [0, 1].map(i => `${dom.els[`overview-scale-${i}`].line.style.width} ${dom.els[`overview-scale-${i}`].label.textContent}`).join(' / ');
            const labels = (dom) => [0, 1].map(i => dom.els[`overview-label-${i}`].textContent).join();
            const indicators = (dom) => JSON.stringify([0, 1].map(i => dom.els[`overview-axis-${i}`].canvas.ctx.calls));
            const facts = { steps, moved: crossings.size, wheelOk, prevented, zoom: [oldP.zoomFactor, newP.zoomFactor], cams: camState(oldP) === camState(newP),
                bars: [bars(oldDom), bars(newDom)], labels: [labels(oldDom), labels(newDom)], indicators: indicators(oldDom) === indicators(newDom) };
            check('ov-click-and-wheel', steps.every(s => s[s.length - 1] === true) && facts.moved >= 4 && wheelOk && prevented && facts.cams
                && facts.bars[0] === facts.bars[1] && /px .*m/.test(facts.bars[1]) && facts.labels[0] === facts.labels[1] && facts.labels[1] === 'XY,YZ'
                && facts.indicators, JSON.stringify(facts));
        });

        // each panel's frame lines are the old overlays: the two crosshair lines (0x6fdfaf) then the selection box outline
        // (0xffaa44), world points minus the origin, drawn on top (depthTest false, as the old materials), opaque; the
        // arrays stay the same objects while nothing changes (no buffer rewrite)
        await otest('ov-overlay-lines', async () => {
            const { oldP, newP, oldDom, newDom, PR } = pair();
            const results = [];
            const compare = (what) => {
                newP.render();
                for (const i of [0, 1]) {
                    const lines = PR.views[i].frames[PR.views[i].frames.length - 1].lines;
                    const olds = oldP._overlayGroups[i].children;
                    const ok = lines.length === olds.length && olds.every((c, k) => {
                        const e = lines[k];
                        const pts = Array.from(e.positions, (v, j) => v + ORIGIN[j % 3]);
                        return near(pts, Array.from(c.geometry.attributes.position.array)) && hexOf(e.color) === c.material.color.getHex()
                            && e.color[3] === 1 && e.depthTest === false && c.material.depthTest === false;
                    });
                    results.push(`${what}:${i}:${lines.length}:${ok}`);
                }
            };
            for (const p of [oldP, newP]) { p.currentZoom = 3; p.setBounds(box(...B2), 4, '/tiles/x/'); p.setRing(2); }
            compare('ring 2');
            newP.render();
            const kept = PR.views.every(v => { const f = v.frames; return f[f.length - 1].lines.every((e, k) => e.positions === f[f.length - 2].lines[k].positions); });
            for (const p of [oldP, newP]) p.setAxisPair('xz-yz');
            compare('xz-yz');
            for (const c of oldP._cameras) c.updateMatrixWorld();
            oldP._onClick(1, { clientX: 1200, clientY: 600 });
            for (const fn of newDom.els['overview-canvas-1'].listeners.click || []) fn({ clientX: 1200, clientY: 600 });
            compare('click');
            for (const p of [oldP, newP]) p.setRing(0);
            compare('ring 0');
            const colours = PR.views[0].frames[PR.views[0].frames.length - 1].lines.map(e => hexOf(e.color).toString(16)).join();
            check('ov-overlay-lines', results.length === 8 && results.every(r => r.endsWith(':3:true')) && kept && colours === '6fdfaf,6fdfaf,ffaa44',
                JSON.stringify({ results, kept, colours }));
        });

        // the panel frames: nothing to draw before setBounds; then the main view's loaded tiles (getTiles(), no copy), opacity
        // 1, no slice plane, background 0x12121f, no quads, the frame origin, and viewProj = the panel's orthographic camera
        // (WebGPU clip space) × translation(origin) in float32, the crosshair at the panel centre; views sized to the CSS size
        // × devicePixelRatio; a collapsed (zero-sized) panel keeps its view size and still renders without error
        await otest('ov-panel-frames', async () => {
            const { newP, PR, tileList, newDom } = pair();
            newP.render();
            const before = PR.views.map(v => { const f = v.frames[0]; return !!f && f.tiles === null && f.quads.length === 0; });
            newP.currentZoom = 1;
            newP.setBounds(box([0, 0, 0], [100, 100, 100]), 2, '/tiles/x/');
            newP.resize();
            newP.render();
            const f = PR.views.map(v => v.frames[v.frames.length - 1]);
            const expect = (i) => {
                const cam = newP._cameras[i];
                cam.updateMatrixWorld();
                return Float32Array.from(new T3.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).multiply(new T3.Matrix4().makeTranslation(...ORIGIN)).elements);
            };
            const clip = (m, p) => [0, 1, 2, 3].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
            const cross = vec(newP.crosshairPos).map((v, k) => v - ORIGIN[k]);
            const facts = {
                before,
                tiles: f.map(fr => fr.tiles === tileList),
                fixed: f.map(fr => fr.opacity === 1 && fr.slice === null && fr.origin === ORIGIN && fr.quads.length === 0
                    && near(fr.background, [0x12 / 255, 0x12 / 255, 0x1f / 255], 1e-9)),
                viewProj: [0, 1].map(i => near(Array.from(f[i].viewProj), Array.from(expect(i)), 0) && f[i].viewProj instanceof Float32Array),
                webgpu: newP._cameras.every(c => c.coordinateSystem === T3.WebGPUCoordinateSystem),
                centre: [0, 1].map(i => { const c = clip(f[i].viewProj, cross); return Math.abs(c[0] / c[3]) < 1e-4 && Math.abs(c[1] / c[3]) < 1e-4 && c[2] / c[3] > 0 && c[2] / c[3] < 1; }),
                sizes: PR.views.map(v => v.sizes.map(s => s.join('x')).join()).join(' / '),
            };
            newDom.els['overview-canvas-1'].rect.height = 0;
            newP.resize();
            newP.render();
            facts.collapsed = PR.views.map(v => v.sizes.length).join() + ' ' + PR.views[1].frames.length;
            check('ov-panel-frames', facts.before.every(Boolean) && facts.tiles.every(Boolean) && facts.fixed.every(Boolean) && facts.viewProj.every(Boolean)
                && facts.webgpu && facts.centre.every(Boolean) && facts.sizes === '698,760 / 698,762'.replace(/,/g, 'x') && facts.collapsed === '2,1 3',
                JSON.stringify(facts));
        });

        // posters (<baseUrl>overview/overview.json): each plane image fetched, decoded with createImageBitmap (no premultiply,
        // browser colour conversion), made a texture by the renderer, the bitmap closed; while they load and once they are
        // there the panels draw no tiles; each panel draws its plane's texture on the corners of the old _planeQuad (minus the
        // origin); a plane without an image leaves its panel empty; the next dataset's posters destroy the previous textures;
        // a load overtaken by a dataset switch destroys what it made; without posters the panels draw the main view's tiles
        await otest('ov-posters', async () => {
            const served = new Map(), pending = new Map(), bitmaps = [];
            globalThis.fetch = async (url) => {
                const key = String(url);
                if (!served.has(key)) return { ok: false, status: 404, json: async () => { throw new Error('404'); }, blob: async () => { throw new Error('404'); } };
                return { ok: true, status: 200, json: async () => served.get(key), blob: async () => ({ blobOf: key }) };
            };
            globalThis.createImageBitmap = async (blob, opts) => {
                if (pending.has(blob.blobOf)) await pending.get(blob.blobOf);
                const b = { width: 64, height: 32, src: blob.blobOf, opts, closed: false, close() { this.closed = true; } };
                bitmaps.push(b);
                return b;
            };
            served.set('/tiles/p/overview/overview.json', { planes: { xy: 'xy.png', xz: 'xz.png', yz: 'yz.png' } });
            served.set('/tiles/p/overview/xy.png', 1);
            served.set('/tiles/p/overview/xz.png', 1);   // yz.png is missing
            const { oldP, newP, PR, tileList } = pair();
            for (const p of [oldP, newP]) { p.currentZoom = 1; p.setBounds(box(...B2), 2, '/tiles/p/'); }
            const last = () => PR.views.map(v => v.frames[v.frames.length - 1]);
            const loading = newP.loadTiles();
            newP.render();
            const whileLoading = last().every(fr => fr.tiles === null);
            await loading;
            newP.render();
            const tex = (name) => PR.textures.find(t => t.image.src === `/tiles/p/overview/${name}`);
            const cornersOf = (plane) => Array.from(oldP._planeQuad(plane, {}, 1).geometry.attributes.position.array);
            const quadIs = (fr, name, plane) => fr.quads.length === 1 && fr.quads[0].texture === tex(name) && fr.quads[0].corners instanceof Float32Array
                && near(Array.from(fr.quads[0].corners, (v, j) => v + ORIGIN[j % 3]), cornersOf(plane));
            let f = last();
            const first = { made: PR.textures.map(t => t.image.src.split('/').pop()).sort().join(), closed: bitmaps.every(b => b.closed),
                opts: JSON.stringify(bitmaps[0] && bitmaps[0].opts), noTiles: f.every(fr => fr.tiles === null), q0: quadIs(f[0], 'xy.png', 'xy'), q1: quadIs(f[1], 'xz.png', 'xz') };
            for (const p of [oldP, newP]) p.setAxisPair('xz-yz');
            newP.render();
            f = last();
            const swapped = { q0: quadIs(f[0], 'xz.png', 'xz'), empty1: f[1].quads.length === 0 && f[1].tiles === null };
            // the next dataset (one poster) replaces these textures
            const firstTextures = PR.textures.slice();
            served.set('/tiles/q/overview/overview.json', { planes: { xy: 'xy.png' } });
            served.set('/tiles/q/overview/xy.png', 1);
            newP.setBounds(box(...B2), 2, '/tiles/q/');
            await newP.loadTiles();
            const replaced = firstTextures.every(t => t.destroyed) && PR.textures.length === 3 && !PR.textures[2].destroyed;
            // a load overtaken by a switch to a dataset without posters
            let release = null;
            pending.set('/tiles/p/overview/xy.png', new Promise(res => { release = res; }));
            newP.setBounds(box(...B2), 2, '/tiles/p/');
            const slow = newP.loadTiles();
            await settle();
            const made = PR.textures.length;
            newP.setBounds(box(...B2), 2, '/tiles/none/');
            await newP.loadTiles();
            release();
            await slow;
            await settle();
            newP.render();
            f = last();
            const overtaken = { qDestroyed: PR.textures[2].destroyed, slowDestroyed: PR.textures.slice(3).every(t => t.destroyed), slowMade: PR.textures.length - 3,
                madeBeforeSwitch: made,
                tiles: f.every(fr => fr.tiles === tileList && fr.quads.length === 0) };
            // main.js's path for a dataset without tiles: _clearTiles, then loadPosters
            newP.setBounds(box(...B2), 2, '/tiles/q/');
            newP._clearTiles();
            const shown = await newP.loadPosters();
            const keep = PR.textures[PR.textures.length - 1];
            await newP.loadPosters();   // loaded again without a clear: the new textures replace (and destroy) the shown ones
            const again = PR.textures[PR.textures.length - 1];
            const replacedAgain = keep !== again && keep.destroyed && !again.destroyed;
            newP._clearTiles();
            const cleared = shown === true && replacedAgain && again.destroyed;
            // a re-run whose overview.json loads but none of whose planes does: the shown posters are destroyed and no
            // panel keeps a quad bound to them (the panels draw the main view's tiles again); the panels show XZ and YZ here
            served.set('/tiles/r/overview/overview.json', { planes: { xz: 'xz.png', yz: 'yz.png' } });
            served.set('/tiles/r/overview/xz.png', 1);
            served.set('/tiles/r/overview/yz.png', 1);
            newP.setBounds(box(...B2), 2, '/tiles/r/');
            await newP.loadTiles();
            newP.render();
            const shownR = last().map(fr => fr.quads.length === 1 && !fr.quads[0].texture.destroyed);
            const texturesR = PR.textures.slice(-2);
            served.delete('/tiles/r/overview/xz.png');
            served.delete('/tiles/r/overview/yz.png');
            const rerun = await newP.loadPosters();
            newP.render();
            f = last();
            const emptied = { shownR, rerun, destroyed: texturesR.every(t => t.destroyed), held: newP._posterQuads.every(q => q === null),
                frames: f.map(fr => fr.quads.length === 0 && fr.tiles === tileList) };
            const facts = { whileLoading, first, swapped, replaced, overtaken, cleared, emptied };
            check('ov-posters', whileLoading && first.made === 'xy.png,xz.png' && first.closed && first.opts === '{"premultiplyAlpha":"none","colorSpaceConversion":"default"}'
                && first.noTiles && first.q0 && first.q1 && swapped.q0 && swapped.empty1 && replaced && overtaken.qDestroyed && overtaken.slowDestroyed
                && overtaken.slowMade === 2 && overtaken.tiles && cleared && emptied.shownR.every(Boolean) && emptied.rerun === false && emptied.destroyed
                && emptied.held && emptied.frames.every(Boolean), JSON.stringify(facts));
        });

        // a dataset this viewer shows no tiles of: clearDataset() forgets the bounds, the base URL, the crosshair and box and
        // the posters (destroyed); the panels then draw their background only; a poster load still under way throws its
        // textures away; loadTiles() afterwards fetches nothing (no previous dataset's posters)
        await otest('ov-clear-dataset', async () => {
            const served = new Map(), fetched = [];
            let release = null;
            const gate = new Promise(res => { release = res; });
            globalThis.fetch = async (url) => {
                const key = String(url);
                fetched.push(key);
                if (!served.has(key)) return { ok: false, status: 404, json: async () => { throw new Error('404'); }, blob: async () => { throw new Error('404'); } };
                return { ok: true, status: 200, json: async () => served.get(key), blob: async () => ({ blobOf: key }) };
            };
            let slowStarted = false;
            globalThis.createImageBitmap = async (blob) => {
                if (blob.blobOf === '/tiles/s/overview/xy.png') { slowStarted = true; await gate; }
                return { width: 8, height: 8, src: blob.blobOf, close() {} };
            };
            served.set('/tiles/p/overview/overview.json', { planes: { xy: 'xy.png', xz: 'xz.png' } });
            served.set('/tiles/p/overview/xy.png', 1);
            served.set('/tiles/p/overview/xz.png', 1);
            served.set('/tiles/s/overview/overview.json', { planes: { xy: 'xy.png' } });
            served.set('/tiles/s/overview/xy.png', 1);
            const { newP, PR } = pair();
            const last = () => PR.views.map(v => v.frames[v.frames.length - 1]);
            newP.currentZoom = 1;
            newP.setBounds(box(...B2), 2, '/tiles/p/');
            await newP.loadTiles();
            newP.render();
            const before = last().map(fr => fr.quads.length === 1 && fr.lines.length === 3);
            // the next dataset's posters are still loading when it turns out to have no tiles
            newP.setBounds(box(...B2), 2, '/tiles/s/');
            const slow = newP.loadTiles();
            await settle();
            newP.clearDataset();
            release();
            await slow;
            await settle();
            newP.render();
            const after = last().map(fr => fr.tiles === null && fr.lines.length === 0 && fr.quads.length === 0);
            const state = { bounds: newP.bounds, baseUrl: newP.baseUrl, box: newP._computeSelectionBox(), destroyed: PR.textures.map(t => t.destroyed) };
            const fetchedBefore = fetched.length;
            await newP.loadTiles();
            newP.render();
            const facts = { before, slowStarted, after, state, refetched: fetched.slice(fetchedBefore), still: last().map(fr => fr.lines.length === 0 && fr.quads.length === 0) };
            check('ov-clear-dataset', before.every(Boolean) && slowStarted && after.every(Boolean) && state.bounds === null && state.baseUrl === '' && state.box === null
                && state.destroyed.length === 3 && state.destroyed.every(Boolean) && facts.refetched.length === 0 && facts.still.every(Boolean), JSON.stringify(facts));
        });

        // A renderer on the draw device (plus samplers and external-image copies), the q14 tile as one node, an 800 × 600 view.
        const nodeOf = async (r, payload, box3) => {
            const handle = await r.addTile(payload);
            return { box3, tile: { pages: payload.pages.map((p, k) => ({ gpu: handle.pages[k], slotCount: p.slotCount, slotDraw: p.slotDraw,
                visible: new Uint8Array(p.slotCount).fill(1), visibleVersion: 1 })) } };
        };
        const rsetup = async () => {
            const F = makeDrawDevice();
            F.samplers = []; F.external = [];
            F.device.createSampler = (desc) => { const s = { desc: desc || {} }; F.samplers.push(s); return s; };
            F.device.queue.copyExternalImageToTexture = (source, destination, size) => F.external.push({ source, destination, size });
            const r = new R.GpuRenderer(F.device, { format: 'bgra8unorm' });
            await r._createPipelines();
            const payload = decodeAll(Q14_BYTES, { origin: [50, 50, 50], smooth: false });
            const node = await nodeOf(r, payload);
            const view = r.createView(fakeCanvas(800, 600));
            const frame = { viewProj: Float32Array.from({ length: 16 }, (_, i) => i + 0.5), background: [0, 0, 0], tiles: [node], opacity: 1,
                origin: [50, 50, 50], slice: null, lines: [] };
            return { F, r, view, frame, node, payload };
        };

        // quads: createTexture copies the image into an rgba8unorm-srgb texture (sampled, copy destination, render attachment;
        // no flip); a frame's quads are drawn before the tiles' bundles, one draw of 6 vertices per quad through the quad
        // pipeline (no blending, depth neither tested nor written, 4 samples), each with its texture's bind group (one linear
        // sampler); the vertex data is the corners in two triangles with texture coordinates (u, 1 - v) of three's
        // (0,0) (1,0) (1,1) (0,1); the same quads again rewrite nothing and reuse the bind groups; no quads, no quad draw;
        // the pick pass draws no quads; the shader samples and re-encodes to sRGB, opaque
        await otest('ov-quads-draw', async () => {
            const { F, r, view, frame } = await rsetup();
            const imageA = { width: 64, height: 32 }, imageB = { width: 16, height: 16 };
            const ta = r.createTexture(imageA), tb = r.createTexture(imageB);
            const A = Float32Array.from([0, 0, 0, 10, 0, 0, 10, 5, 0, 0, 5, 0]), B = Float32Array.from([0, 0, 1, 0, 8, 1, 0, 8, 9, 0, 0, 9]);
            const quads = [{ texture: ta, corners: A }, { texture: tb, corners: B }];
            const beforeBundles = (pass) => { const at = pass.calls.findIndex(c => c[0] === 'executeBundles'); return pass.calls.slice(0, at < 0 ? pass.calls.length : at); };
            const texName = (bg) => (bg && bg.entries && bg.entries[1] && bg.entries[1].texture === ta ? 'A' : bg && bg.entries && bg.entries[1] && bg.entries[1].texture === tb ? 'B' : '?');
            view.render({ ...frame, quads });
            const pass = lastPass(F);
            const calls = beforeBundles(pass);
            const qp = calls.length && calls[0][0] === 'setPipeline' ? calls[0][1] : null;
            const vb = (calls.find(c => c[0] === 'setVertexBuffer') || [])[2];
            const steps = calls.map(c => c[0] === 'setPipeline' ? 'pipeline' : c[0] === 'setBindGroup' ? (c[1] === 0 ? `group 0 ${c[2] === r._frameBindGroup}` : `group 1 ${texName(c[2])}`)
                : c[0] === 'setVertexBuffer' ? `vertex ${c[1]}` : `${c[0]} ${c.slice(1).join(',')}`).join(' | ');
            const writes = F.writes.filter(w => w.buffer === vb);
            const data = writes.length ? Array.from(new Float32Array(writes[writes.length - 1].bytes.slice().buffer)) : [];
            const ST = [[0, 1], [1, 1], [1, 0], [0, 0]], ORDER = [0, 1, 2, 0, 2, 3];
            const want = [A, B].flatMap(c => ORDER.flatMap(k => [c[3 * k], c[3 * k + 1], c[3 * k + 2], ...ST[k]])).map(Math.fround);
            const bg1 = calls.filter(c => c[0] === 'setBindGroup' && c[1] === 1).map(c => c[2]);
            const d = qp && qp.desc;
            const pipeline = d ? [d.vertex.entryPoint, d.fragment.entryPoint, d.fragment.targets[0].format, !!d.fragment.targets[0].blend, d.depthStencil.depthWriteEnabled,
                d.depthStencil.depthCompare, d.multisample.count, d.primitive.topology, d.primitive.cullMode || 'none', JSON.stringify(d.vertex.buffers)].join() : null;
            const U = GPUTextureUsage;
            const texture = [ta.desc.format, sizeOf(ta.desc.size).join('x'), (ta.desc.usage & (U.TEXTURE_BINDING | U.COPY_DST | U.RENDER_ATTACHMENT)) === (U.TEXTURE_BINDING | U.COPY_DST | U.RENDER_ATTACHMENT)].join();
            const ext = F.external.map(e => [e.source.source === imageA ? 'A' : e.source.source === imageB ? 'B' : '?', e.destination.texture === ta ? 'A' : e.destination.texture === tb ? 'B' : '?',
                !!e.destination.flipY || !!e.source.flipY, sizeOf(e.size).join('x')].join(' ')).join(';');
            const writesBefore = writes.length;
            view.render({ ...frame, quads: [{ texture: ta, corners: A }, { texture: tb, corners: B }] });
            const again = beforeBundles(lastPass(F)).filter(c => c[0] === 'setBindGroup' && c[1] === 1).map(c => c[2]);
            const reuse = F.writes.filter(w => w.buffer === vb).length === writesBefore && again.length === 2 && again[0] === bg1[0] && again[1] === bg1[1];
            view.render({ ...frame, quads: [] });
            const none = beforeBundles(lastPass(F)).length;
            view.render(frame);
            const absent = beforeBundles(lastPass(F)).length;
            await r.pick(view, { ...frame, quads }, 1, 1);
            const pickDraws = lastPass(F).calls.filter(c => c[0] === 'draw' || c[0] === 'setPipeline').length;
            const wgsl = typeof MESH_WGSL === 'string' ? MESH_WGSL : '';
            const body = (name) => { const at = wgsl.indexOf(`fn ${name}(`); return at < 0 ? '' : wgsl.slice(at, wgsl.indexOf('\n}\n', at)); };
            const shader = /textureSample\(/.test(body('fsQuad')) && /linearToSrgb\(/.test(body('fsQuad')) && /1\.0\)/.test(body('fsQuad')) && body('vsQuad').includes('viewProj');
            const sampler = F.samplers.length === 1 && F.samplers[0].desc.magFilter === 'linear' && F.samplers[0].desc.minFilter === 'linear' && bg1.every(bg => bg.entries[0] === F.samplers[0]);
            const facts = { steps, data: data.length === want.length && data.every((v, i) => v === want[i]), pipeline, texture, ext, reuse, none, absent, pickDraws, shader, sampler };
            check('ov-quads-draw', steps === 'pipeline | group 0 true | vertex 0 | group 1 A | draw 6,1,0 | group 1 B | draw 6,1,6' && facts.data
                && pipeline === 'vsQuad,fsQuad,bgra8unorm,false,false,always,4,triangle-list,none,[{"arrayStride":20,"attributes":[{"format":"float32x3","offset":0,"shaderLocation":0},{"format":"float32x2","offset":12,"shaderLocation":1}]}]'
                && texture === 'rgba8unorm-srgb,64x32,true' && ext === 'A A false 64x32;B B false 16x16' && reuse && none === 0 && absent === 0 && pickDraws === 0
                && shader && sampler, JSON.stringify(facts));
        });

        // frame lines with depthTest: false are drawn after the depth-tested ones, from the same buffer (their vertices last),
        // through a pipeline that neither tests nor writes depth and does not blend; only such lines: one bind, one draw;
        // switching an entry's depthTest rewrites the buffer
        await otest('ov-lines-on-top', async () => {
            const { F, r, view, frame } = await rsetup();
            const A = new Float32Array([0, 0, 0, 1, 0, 0]), B = new Float32Array([0, 1, 0, 1, 1, 0, 2, 2, 2, 3, 3, 3]);
            const cA = [1, 0.5, 0, 1], cB = [0, 0, 1, 0.5];
            const after = (pass) => { const at = pass.calls.findIndex(c => c[0] === 'executeBundles'); return pass.calls.slice(at + 1).filter(c => c[0] !== 'end'); };
            const describe = (calls) => calls.map(c => c[0] === 'setPipeline' ? `pipeline ${c[1].desc.depthStencil.depthCompare}` : c[0] === 'setBindGroup' ? `group ${c[1]}`
                : c[0] === 'setVertexBuffer' ? `vertex ${c[1]}` : `${c[0]} ${c.slice(1).join(',')}`).join(' | ');
            view.render({ ...frame, lines: [{ positions: A, color: cA, depthTest: false }, { positions: B, color: cB }] });
            const mixedCalls = after(lastPass(F));
            const mixed = describe(mixedCalls);
            const buf = view._lines;
            const writes = () => F.writes.filter(w => w.buffer === buf);
            const w0 = writes();
            const data = w0.length ? Array.from(new Float32Array(w0[w0.length - 1].bytes.slice().buffer)) : [];
            const want = [...[0, 1, 0, 1, 1, 0, 2, 2, 2, 3, 3, 3].flatMap((v, i, a) => (i % 3 === 2 ? [a[i - 2], a[i - 1], v, ...cB] : [])),
                ...[0, 0, 0, 1, 0, 0].flatMap((v, i, a) => (i % 3 === 2 ? [a[i - 2], a[i - 1], v, ...cA] : []))].map(Math.fround);
            const top = mixedCalls.filter(c => c[0] === 'setPipeline').map(c => c[1])[1];
            const p = top && top.desc;
            const topDesc = p ? [p.vertex.entryPoint, p.fragment.entryPoint, p.primitive.topology, !!p.fragment.targets[0].blend, p.depthStencil.depthWriteEnabled,
                p.depthStencil.depthCompare, p.multisample.count].join() : null;
            const count = () => F.writes.filter(w => w.buffer === view._lines).length;
            view.render({ ...frame, lines: [{ positions: A, color: cA, depthTest: false }] });
            const only = describe(after(lastPass(F)));
            const n1 = count();
            view.render({ ...frame, lines: [{ positions: A, color: cA, depthTest: false }] });
            const n2 = count();
            view.render({ ...frame, lines: [{ positions: A, color: cA }] });
            const flipped = count() - n2;
            const facts = { mixed, data: data.length === want.length && data.every((v, i) => v === want[i]), topDesc, only, rewrittenSame: n2 - n1, flipped };
            check('ov-lines-on-top', mixed === 'pipeline less | group 0 | vertex 0 | draw 4 | pipeline always | draw 2,1,4' && facts.data
                && topDesc === 'vsFrameLine,fsFrameLine,line-list,false,false,always,4' && only === 'pipeline always | group 0 | vertex 0 | draw 2,1,0'
                && facts.rewrittenSame === 0 && flipped === 1, JSON.stringify(facts));
        });

        // blended (opacity below 1) tiles are drawn farthest first by the clip-space depth of their bounding-box centre, as
        // three sorts transparent objects, with each tile's back-face bundles before its front-face ones; seen from the
        // other side the order turns round; at opacity 1 the tiles keep the frame's order
        await otest('draw-blend-tile-sort', async () => {
            const F = makeDrawDevice();
            const r = new R.GpuRenderer(F.device, { format: 'bgra8unorm' });
            await r._createPipelines();
            const payload = decodeAll(Q14_BYTES, { origin: [50, 50, 50], smooth: false });
            const A = await nodeOf(r, payload, box([0, 0, 0], [100, 100, 20]));     // centre z = 10
            const B = await nodeOf(r, payload, box([0, 0, 80], [100, 100, 100]));   // centre z = 90
            const names = new Map();
            for (const [n, s] of [[A, 'A'], [B, 'B']]) for (const page of n.tile.pages) names.set(page.gpu.bindGroup, s);
            const view = r.createView(fakeCanvas(800, 600));
            const viewProjFrom = (pos) => {
                const cam = new T3.PerspectiveCamera(50, 4 / 3, 1, 1000);
                cam.coordinateSystem = T3.WebGPUCoordinateSystem;
                cam.updateProjectionMatrix();
                cam.position.set(...pos);
                cam.lookAt(50, 50, 50);
                cam.updateMatrixWorld();
                return Float32Array.from(new T3.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).multiply(new T3.Matrix4().makeTranslation(50, 50, 50)).elements);
            };
            const order = (tiles, opacity, pos) => {
                view.render({ viewProj: viewProjFrom(pos), background: [0, 0, 0], tiles, opacity, origin: [50, 50, 50], slice: null, lines: [] });
                return executed(lastPass(F)).map(b => `${names.get(bindGroup1Of(b))}${pipelineOf(b).desc.primitive.cullMode === 'front' ? 'b' : pipelineOf(b).desc.primitive.cullMode === 'back' ? 'f' : ''}`).join(' ');
            };
            const above = [50, 40, 300], below = [50, 40, -200];
            const per = (s, k) => payload.pages.map(() => `${s}${k}`).join(' ');
            const AB = `${per('A', 'b')} ${per('A', 'f')} ${per('B', 'b')} ${per('B', 'f')}`, BA = `${per('B', 'b')} ${per('B', 'f')} ${per('A', 'b')} ${per('A', 'f')}`;
            const facts = { aboveAB: order([A, B], 0.5, above), aboveBA: order([B, A], 0.5, above), belowAB: order([A, B], 0.5, below), belowBA: order([B, A], 0.5, below),
                opaqueAB: order([A, B], 1, above), opaqueBA: order([B, A], 1, below) };
            check('draw-blend-tile-sort', facts.aboveAB === AB && facts.aboveBA === AB && facts.belowAB === BA && facts.belowBA === BA
                && facts.opaqueAB === `${per('A', '')} ${per('B', '')}` && facts.opaqueBA === `${per('B', '')} ${per('A', '')}`, JSON.stringify({ facts, AB, BA }));
        });

        // the gizmo: its own canvas right after the host canvas, absolutely placed over the host's top-left corner (following
        // the host when it moves), 120 CSS px, device-pixel backing store, no pointer events; each render clears it and draws
        // the three axes back to front by their depth in the main camera's view (X red, Y green, Z blue), then the labels in
        // the same order; the axis ends and labels land where the old gizmo's orthographic camera put them
        await otest('ov-gizmo-order', async () => {
            const created = [];
            globalThis.document = { createElement: (tag) => { const el = makeCanvasEl(0, 0); el.tagName = tag; created.push(el); return el; } };
            const parent = { inserted: [], insertBefore(el, ref) { this.inserted.push([el, ref]); return el; } };
            const host = makeCanvasEl(1050, 850, 300, 0);
            host.parentNode = parent;
            host.nextSibling = { id: 'next' };
            const g = new GIZ.GpuAxisGizmo(host, 120);
            const el = created[0];
            const camFrom = (dir) => {
                const c = new T3.PerspectiveCamera(50, 1, 1, 1000);
                c.up.set(0, 0, 1);
                c.position.set(10 + dir[0] * 100, 20 + dir[1] * 100, 30 + dir[2] * 100);
                c.lookAt(10, 20, 30);
                c.updateMatrixWorld();
                return c;
            };
            const NAME = { '#e74c3c': 'X', '#2ecc71': 'Y', '#3498db': 'Z' };
            // the old inset's label pixels: each axis colour sRGB-encoded once more (its sprite texture is read as linear)
            const LABEL_NAME = { '#f49485': 'X', '#76e7b2': 'Y', '#7dcbee': 'Z' };
            const DIRS = { X: V(1, 0, 0), Y: V(0, 1, 0), Z: V(0, 0, 1) };
            // where the old AxisGizmo's camera (render(): offset (0, 0, 5) by the main quaternion, lookAt the origin) puts a point
            const oldAt = (c, d, len) => {
                const o = new T3.OrthographicCamera(-2.5, 2.5, 2.5, -2.5, 0.1, 100);
                o.up.set(0, 0, 1);
                o.position.copy(V(0, 0, 5).applyQuaternion(c.quaternion));
                o.quaternion.copy(c.quaternion);
                o.up.copy(c.up);
                o.lookAt(0, 0, 0);
                o.updateMatrixWorld();
                const p = d.clone().multiplyScalar(len).project(o);
                return [(p.x + 1) / 2 * 120, (1 - p.y) / 2 * 120];
            };
            const run = (c) => {
                el.ctx.calls.length = 0;
                g.render(c);
                const calls = el.ctx.calls;
                const strokes = [], tips = {};
                calls.forEach((k, i) => {
                    if (k[0] !== 'stroke') return;
                    const name = NAME[k[1]];
                    strokes.push(name);
                    const lt = calls.slice(0, i).reverse().find(x => x[0] === 'lineTo');
                    tips[name] = lt ? [lt[1], lt[2]] : null;
                });
                const labels = calls.filter(k => k[0] === 'fillText');
                const where = (name, len) => near(tips[name] || [], oldAt(c, DIRS[name], len), 1e-6);
                const labelsAt = labels.every(k => near([k[2], k[3]], oldAt(c, DIRS[k[1]], 1.55), 1e-6) && LABEL_NAME[k[4]] === k[1]);
                const widths = [...new Set(calls.filter(k => k[0] === 'stroke').map(k => k[2]))].join();
                return { strokes: strokes.join(''), labels: labels.map(k => k[1]).join(''), tipsAt: ['X', 'Y', 'Z'].every(n => where(n, 1.2)), labelsAt,
                    widths, first: JSON.stringify(calls.slice(0, 2)), clears: calls.filter(k => k[0] === 'clearRect' || k[0] === 'fillRect').length };
            };
            const def = run(camFrom([0.6, -0.6, 0.5]));
            const other = run(camFrom([-1, 2, -3]));
            host.offsetLeft = 250;
            g.render(camFrom([0.6, -0.6, 0.5]));
            const facts = { placed: parent.inserted.length === 1 && parent.inserted[0][0] === el && parent.inserted[0][1] === host.nextSibling,
                style: [el.style.position, el.style.pointerEvents, el.style.width, el.style.height, el.style.top].join(), left: el.style.left,
                backing: `${el.width}x${el.height}`, def, other };
            check('ov-gizmo-order', facts.placed && facts.style === 'absolute,none,120px,120px,0px' && facts.left === '250px' && facts.backing === '240x240'
                && def.strokes === 'YZX' && def.labels === 'YZX' && other.strokes === 'ZXY' && other.labels === 'ZXY' && def.tipsAt && other.tipsAt
                && def.labelsAt && other.labelsAt && def.widths === '1' && other.widths === '1' && def.clears === 1
                && def.first === '[["setTransform",2,0,0,2,0,0],["fillRect",0,0,120,120,"#1a1a2e"]]', JSON.stringify(facts));
        });
    } finally {
        for (const [k, had, v] of saved) { if (had) globalThis[k] = v; else delete globalThis[k]; }
    }
}

// ---------------------------------------------------------------------------------------------
// Colour by (GpuColorBy.js) and the screenshot (GpuScreenshot.js) next to main.js's own code, run from main.js's text
// ---------------------------------------------------------------------------------------------

// The text of main.js from the marker `from` up to the marker `to`.
function mainJsBetween(from, to) {
    const src = readFile(`${jsDir}/main.js`);
    const a = src.indexOf(from), b = src.indexOf(to, a + 1);
    if (a < 0 || b < 0) throw new Error(`main.js has no section "${from}" … "${to}"`);
    return src.slice(a, b);
}

// The source of main.js's `function name(…) { … }`, braces matched (the functions read this way have no unbalanced
// brace in a string or comment).
function mainJsFunction(name) {
    const src = readFile(`${jsDir}/main.js`);
    const at = src.indexOf(`function ${name}(`);
    if (at < 0) throw new Error(`main.js has no function ${name}`);
    let depth = 0;
    for (let i = src.indexOf('{', at); i < src.length; i++) {
        if (src[i] === '{') depth++;
        else if (src[i] === '}' && --depth === 0) return src.slice(at, i + 1);
    }
    throw new Error(`main.js: function ${name} does not end`);
}

// Just enough DOM for the colour-by controls (one copy per viewer under test). Elements keep children and listeners; the
// select keeps its options; innerHTML is a plain string, and setting it drops the children. fire(type) resolves once
// every (async) listener is done.
function makeColorDom() {
    const all = [];
    const element = (tag) => {
        const el = { tagName: tag.toUpperCase(), id: '', style: {}, children: [], listeners: {}, className: '', textContent: '', title: '',
            type: '', placeholder: '', step: '', value: '', _html: '',
            appendChild(c) { this.children.push(c); if (this.options) this.options.push(c); return c; },
            addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
            fire(type) { return Promise.all((this.listeners[type] || []).map(fn => fn({ type, target: this }))); } };
        Object.defineProperty(el, 'innerHTML', { get() { return this._html; }, set(v) { this._html = String(v); this.children = []; } });
        all.push(el);
        return el;
    };
    const byId = (tag, id) => { const el = element(tag); el.id = id; return el; };
    const select = byId('select', 'color-by-select');
    select.options = [];
    select.remove = function (i) { const [o] = this.options.splice(i, 1); this.children = this.children.filter(c => c !== o); };
    const original = element('option');
    original.value = '';
    original.textContent = 'Original';
    select.appendChild(original);
    const legend = byId('div', 'color-legend'), range = byId('div', 'color-by-range');
    range.style.display = 'none';
    return { select, legend, range, document: { createElement: element, getElementById: (id) => all.find(e => e.id === id) || null } };
}

// A stand-in tile manager (old) or tile store (new) and feature list, recording the calls colour-by makes.
function makeColorTargets(featureIndex, descriptor = null) {
    const store = { descriptor, baseUrl: '/tiles/f/', featureIndex, idFields: new Set(['id']), calls: [],
        setColorBy(attr, palette) { this.calls.push([attr, palette ? [...palette] : null]); } };
    const selector = { calls: [], updateSwatchColors(map) { this.calls.push(map ? [...map] : null); } };
    return { store, selector };
}

// hyparquet stand-in serving one table by column; it records the files opened and the columns read.
function makeHyparquet(rows) {
    const H = { opened: [], reads: [] };
    H.asyncBufferFromUrl = async ({ url }) => { H.opened.push(url); return { url }; };
    H.parquetMetadataAsync = async (file) => ({ file });
    H.parquetReadObjects = async ({ columns }) => { H.reads.push(columns.join()); return rows.map(r => Object.fromEntries(columns.map(c => [c, r[c]]))); };
    return H;
}

async function colourByChecks() {
    const KEYS = ['document', 'fieldLabel', 'rampHex', 'asyncBufferFromUrl', 'parquetMetadataAsync', 'parquetReadObjects'];
    const saved = KEYS.map(k => [k, k in globalThis, globalThis[k]]);
    let NEW = null, fieldLabel = null, parseColor = null, SECTION = '', loadError = null;
    try {
        fieldLabel = loadModule('fieldLabels.js').fieldLabel;
        globalThis.fieldLabel = fieldLabel;
        globalThis.rampHex = loadModule('ValueRamp.js').rampHex;   // both colour-by codes import the two viewers' common ramp
        parseColor = loadModule('GpuFeatureTable.js').parseColor;
        SECTION = mainJsBetween('// --- Color By ---', '// --- Attribution label ---');
        NEW = loadModule('GpuColorBy.js', ['facetContext', 'discoverAttributes', 'discoverAttributesFromSchema', 'buildPalette', '_rampColor']);
    } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    // main.js's colour-by code ("--- Color By ---" up to "--- Attribution label ---") run against its own DOM, tile manager,
    // feature list and hyparquet stand-in: the dynamic hyparquet import is the one piece of text replaced
    const IMPORT = "await import('./vendor/hyparquet.min.js')";
    const oldColorBy = (dom, T, H) => {
        if (!SECTION.includes(IMPORT)) throw new Error('main.js no longer imports hyparquet as this check expects');
        return new Function('document', 'tileManager', 'featureSelector', 'fieldLabel', 'HYPARQUET',
            `${SECTION.replace(IMPORT, 'HYPARQUET')}\nreturn { discoverAttributes, discoverAttributesFromSchema, buildPalette, _rampColor, populateColorByDropdown };`)(
            dom.document, T.store, T.selector, fieldLabel, H);
    };
    const ctest = async (name, fn) => {
        try {
            if (loadError) throw new Error(`a module did not load: ${loadError}`);
            if (!NEW.createColorBy || !NEW.buildPalette || !NEW._rampColor || !NEW.discoverAttributes || !NEW.discoverAttributesFromSchema) {
                throw new Error('GpuColorBy.js lacks createColorBy or one of the copied functions');
            }
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    const pureOld = () => oldColorBy(makeColorDom(), makeColorTargets({}), makeHyparquet([]));
    // a new colour-by on its own DOM and targets; the module reads `document` and hyparquet's functions as globals
    const newColorBy = (dom, T, H, extra = {}) => {
        globalThis.document = dom.document;
        Object.assign(globalThis, { asyncBufferFromUrl: H.asyncBufferFromUrl, parquetMetadataAsync: H.parquetMetadataAsync, parquetReadObjects: H.parquetReadObjects });
        return NEW.createColorBy({ getStore: () => T.store, featureSelector: T.selector, requestRender: () => {}, ...extra });
    };
    // what a step left behind: store and feature-list calls (taken), legend, range controls, dropdown
    const summary = (el) => ({ tag: el.tagName, cls: el.className, text: el.textContent, ph: el.placeholder, type: el.type, step: el.step, kids: el.children.map(summary) });
    const snap = (dom, T) => JSON.stringify({ setColorBy: T.store.calls.splice(0), swatches: T.selector.calls.splice(0),
        legend: [dom.legend.style.display, dom.legend.innerHTML], range: [dom.range.style.display, dom.range.children.map(summary)],
        options: dom.select.options.map(o => [o.value, o.textContent]), value: dom.select.value });
    const choose = async (dom, value) => { dom.select.value = value; await dom.select.fire('change'); };
    const typeMin = async (dom, value) => { const input = dom.range.children[0].children[1]; input.value = value; await input.fire('input'); };

    try {
        // buildPalette: the same value → colour pairs as main.js for 0 to 400 values (the 20 fixed colours, then golden-angle
        // hsl), every colour readable by the feature table
        await ctest('colour-by-palette', async () => {
            const O = pureOld();
            const diffs = [], unread = [];
            for (const n of [0, 1, 5, 20, 21, 40, 400]) {
                const values = Array.from({ length: n }, (_, i) => `v${i}`);
                if (JSON.stringify([...O.buildPalette(values)]) !== JSON.stringify([...NEW.buildPalette(values)])) diffs.push(n);
                for (const c of NEW.buildPalette(values).values()) if (!parseColor(c)) unread.push(c);
            }
            check('colour-by-palette', diffs.length === 0 && unread.length === 0 && [...NEW.buildPalette(['a', 'b'])].join() === 'a,#e6194b,b,#3cb44b',
                JSON.stringify({ diffs, unread: unread.slice(0, 3) }));
        });
        // _rampColor: the numeric ramp of both viewers (ValueRamp.js), blue at the low end to red at the high end, clamped
        await ctest('colour-by-ramp', async () => {
            const O = pureOld();
            const ts = [-1, 0, 0.1, 0.25, 1 / 3, 0.5, 0.75, 0.9, 1, 2];
            const a = ts.map(O._rampColor), b = ts.map(NEW._rampColor);
            check('colour-by-ramp', a.join('|') === b.join('|') && b[0] === '#2929e0' && b[1] === '#2929e0' && b[5] === '#29e029' && b[8] === '#e02929' && b[9] === '#e02929' && b.every(c => !!parseColor(c)),
                JSON.stringify({ a, b }));
        });
        // attribute discovery: from the feature index (id fields, colour, tiles, acronym, objects, nulls and single-valued
        // keys left out; numeric vs categorical; sorted values) and from the descriptor schema, as main.js finds them
        await ctest('colour-by-discovery', async () => {
            const O = pureOld();
            const indexes = [
                [{ n1: { color: '#f00', kind: 'x', size: 3, id: 'a', tiles: {}, acronym: 'A', obj: {}, one: 'same', mixed: 'q' },
                    n2: { kind: 'y', size: 10, id: 'b', tiles: {}, acronym: 'B', one: 'same', mixed: 2 },
                    n3: { kind: 'x', size: '7.5', id: 'c', one: 'same', cell_type: 'KC' }, n4: { kind: 'z', size: null, cell_type: 'PN' } }, new Set(['id'])],
                [{ a: { body_id: 1, pre: 5 }, b: { body_id: 2, pre: 50 }, c: { body_id: 3, pre: 5 } }, ['body_id']],
                [{}, null],
            ];
            const schemas = [
                { fields: { cell_type: 'string', soma: 'number', note: 'string', size: 'number' }, fieldenums: { cell_type: ['b', 'a', 'c'] }, fieldranges: { soma: [1, 9] } },
                { fields: {} },
            ];
            const a = JSON.stringify([...indexes.map(([fi, ids]) => O.discoverAttributes(fi, ids)), ...schemas.map(O.discoverAttributesFromSchema)]);
            const b = JSON.stringify([...indexes.map(([fi, ids]) => NEW.discoverAttributes(fi, ids)), ...schemas.map(NEW.discoverAttributesFromSchema)]);
            const keys = NEW.discoverAttributes(indexes[0][0], indexes[0][1]).map(x => `${x.key}:${x.type}`).join();
            check('colour-by-discovery', a === b && keys === 'cell_type:categorical,kind:categorical,mixed:categorical,size:numeric', JSON.stringify({ keys, same: a === b, a, b }));
        });

        // the whole "Color by" flow on a fat feature index, main.js and GpuColorBy side by side: the dropdown, then a
        // categorical attribute, a numeric one (range inputs, ramp legend), a minimum typed into the range, then "Original":
        // the same store and feature-list calls, legend, range controls and dropdown after every step; each user recolour
        // reports its start to onRecolor; legend text is escaped (no HTML from values)
        await ctest('colour-by-flow', async () => {
            const FI = () => ({ n1: { color: '#ff0000', kind: 'x', size: 3, id: 'a1', tiles: {} }, n2: { color: '#00ff00', kind: 'y', size: 10, id: 'a2', tiles: {} },
                n3: { kind: 'x', size: 7.5, id: 'a3', tiles: {}, mixed: 'q' }, n4: { kind: 'z', size: null, id: 'a4', tiles: {}, mixed: 2 } });
            const domO = makeColorDom(), domN = makeColorDom(), TO = makeColorTargets(FI()), TN = makeColorTargets(FI());
            const O = oldColorBy(domO, TO, makeHyparquet([]));
            const recolors = [];
            const N = newColorBy(domN, TN, makeHyparquet([]), { onRecolor: (t0) => recolors.push(t0) });
            const steps = [];
            const both = async (what, fo, fn) => { await fo(); await fn(); const a = snap(domO, TO), b = snap(domN, TN); steps.push({ what, same: a === b, a: a === b ? undefined : a, b: a === b ? undefined : b }); };
            await both('populate', () => O.populateColorByDropdown(TO.store.featureIndex, TO.store.idFields), () => N.populate(TN.store.featureIndex, TN.store.idFields));
            await both('kind', () => choose(domO, 'kind'), () => choose(domN, 'kind'));
            await both('size', () => choose(domO, 'size'), () => choose(domN, 'size'));
            await both('size >= 5', () => typeMin(domO, '5'), () => typeMin(domN, '5'));
            await both('original', () => choose(domO, ''), () => choose(domN, ''));
            const recolored = recolors.length === 4 && recolors.every(t => typeof t === 'number' && t <= performance.now());
            // reset(): the store back to its own colours, swatches restored, legend and range hidden; no recolour reported
            await choose(domN, 'kind');
            TN.store.calls.length = 0; TN.selector.calls.length = 0;
            N.reset();
            const reset = JSON.stringify(TN.store.calls) === '[[null,null]]' && JSON.stringify(TN.selector.calls) === '[null]' && domN.legend.style.display === 'none'
                && domN.range.style.display === 'none' && recolors.length === 5;
            // a value with markup shows as text in the legend
            const TX = makeColorTargets({ a: { kind: '<b>bold</b>' }, b: { kind: 'plain & "q"' } }), domX = makeColorDom();
            const X = newColorBy(domX, TX, makeHyparquet([]));
            X.populate(TX.store.featureIndex, TX.store.idFields);
            await choose(domX, 'kind');
            const escaped = domX.legend.innerHTML.includes('&lt;b&gt;bold&lt;/b&gt;') && !domX.legend.innerHTML.includes('<b>') && domX.legend.innerHTML.includes('plain &amp; &quot;q&quot;');
            check('colour-by-flow', steps.length === 5 && steps.every(s => s.same) && recolored && reset && escaped,
                JSON.stringify({ steps: steps.filter(s => !s.same), recolors: recolors.length, reset, escaped, legend: domX.legend.innerHTML }));
        });

        // the facet-store flow (descriptor schema + role "facets" parquet): the dropdown from the schema, each attribute's
        // column read once (by name key) from <baseUrl><href> and written into the feature index, numeric values as sorted
        // strings, the same calls and legend as main.js; clearCache() makes the next choice read again
        await ctest('colour-by-facets', async () => {
            const descriptor = { vector_layers: [{ fields: { cell_type: 'string', soma: 'number', note: 'string' }, fieldenums: { cell_type: ['b', 'a', 'c'] },
                fieldranges: { soma: [1, 9] } }], assets: [{ role: 'facets', href: 'facets.parquet', key: 'name' }] };
            const ROWS = [{ name: 'n1', cell_type: 'a', soma: 4 }, { name: 'n2', cell_type: 'b', soma: 9 }, { name: 'n3', cell_type: 'a', soma: 1 }, { name: 'n4', cell_type: null, soma: null }];
            const FI = () => ({ n1: { tiles: {} }, n2: { tiles: {} }, n3: { tiles: {} }, n4: { tiles: {} } });
            const domO = makeColorDom(), domN = makeColorDom(), TO = makeColorTargets(FI(), descriptor), TN = makeColorTargets(FI(), descriptor);
            const HO = makeHyparquet(ROWS), HN = makeHyparquet(ROWS);
            const O = oldColorBy(domO, TO, HO);
            const N = newColorBy(domN, TN, HN);
            const steps = [];
            const both = async (what, fo, fn) => { await fo(); await fn(); const a = snap(domO, TO), b = snap(domN, TN); steps.push({ what, same: a === b, a: a === b ? undefined : a, b: a === b ? undefined : b }); };
            await both('populate', () => O.populateColorByDropdown(TO.store.featureIndex, TO.store.idFields), () => N.populate(TN.store.featureIndex, TN.store.idFields));
            await both('cell_type', () => choose(domO, 'cell_type'), () => choose(domN, 'cell_type'));
            await both('soma', () => choose(domO, 'soma'), () => choose(domN, 'soma'));
            await both('cell_type again', () => choose(domO, 'cell_type'), () => choose(domN, 'cell_type'));
            const index = JSON.stringify(TO.store.featureIndex) === JSON.stringify(TN.store.featureIndex) && TN.store.featureIndex.n2.soma === 9 && TN.store.featureIndex.n1.cell_type === 'a';
            const reads = { old: HO.reads.join('|'), new: HN.reads.join('|'), opened: HN.opened.join() };
            N.clearCache();
            await choose(domN, 'soma');
            const reread = HN.reads.length === 3;
            check('colour-by-facets', steps.every(s => s.same) && index && reads.old === reads.new && reads.new === 'name,cell_type|name,soma'
                && reads.opened === '/tiles/f/facets.parquet,/tiles/f/facets.parquet' && reread, JSON.stringify({ steps: steps.filter(s => !s.same), index, reads, reread }));
        });
    } finally {
        for (const [k, had, v] of saved) { if (had) globalThis[k] = v; else delete globalThis[k]; }
    }
}

async function screenshotChecks() {
    const KEYS = ['document', 'window'];
    const saved = KEYS.map(k => [k, k in globalThis, globalThis[k]]);
    let NEW = null, OLD_SRC = '', loadError = null;
    try {
        OLD_SRC = `${mainJsFunction('wrapText')}\n${mainJsFunction('takeScreenshot')}`;
        NEW = loadModule('GpuScreenshot.js');
    } catch (e) { loadError = `${e} @ ${String(e && e.stack || '').split('\n')[0]}`; }
    // A page for one screenshot: the scale bar's line and label, a 2D context recording what is drawn (with the style in
    // force), canvas.toDataURL and the download link's click.
    const makeShotPage = () => {
        const made = [];
        const context = () => ({ calls: [], font: '10px sans-serif', fillStyle: '#000000', textAlign: 'start', textBaseline: 'alphabetic', shadowColor: 'rgba(0, 0, 0, 0)', shadowBlur: 0,
            drawImage(src, x, y) { this.calls.push(['drawImage', src.id, x, y]); },
            fillRect(x, y, w, h) { this.calls.push(['fillRect', x, y, w, h, this.fillStyle, this.shadowBlur]); },
            fillText(t, x, y) { this.calls.push(['fillText', t, x, y, this.fillStyle, this.font, this.textAlign, this.textBaseline, this.shadowColor, this.shadowBlur]); },
            measureText(t) { return { width: t.length * 7 * parseFloat(this.font) / 12 }; } });
        const document = {
            querySelector: (s) => (s === '#scale-bar .scale-bar-line' ? { offsetWidth: 96 } : s === '#scale-bar .scale-bar-label' ? { textContent: '50 µm' } : null),
            createElement: (tag) => {
                const el = tag === 'canvas'
                    ? { tag, width: 0, height: 0, ctx: null, getContext(kind) { return kind === '2d' ? (this.ctx || (this.ctx = context())) : null; }, toDataURL(type) { return `data:${type};${this.width}x${this.height}`; } }
                    : { tag, download: '', href: '', clicks: 0, click() { this.clicks++; } };
                made.push(el);
                return el;
            },
        };
        return { made, document, window: { innerWidth: 1700, devicePixelRatio: 1 } };
    };
    const src = { id: 'canvas', width: 1575, height: 1275 };
    const shown = { hidden: false, textContent: 'Data: The FlyWire Consortium, Dorkenwald et al. 2024, Nature; Schlegel et al. 2024, Nature (CC BY 4.0)' };
    const none = { hidden: true, textContent: '' };
    const result = (page) => {
        const canvas = page.made.find(e => e.tag === 'canvas'), link = page.made.find(e => e.tag === 'a');
        return { size: canvas && `${canvas.width}x${canvas.height}`, calls: JSON.stringify(canvas && canvas.ctx && canvas.ctx.calls), href: link && link.href,
            clicks: link && link.clicks, name: link && link.download };
    };
    // main.js's wrapText + takeScreenshot with a stand-in three renderer whose pixel ratio is given
    const runOld = (pixelRatio, attributionEl) => {
        const page = makeShotPage(), renders = [];
        const renderer = { render: (scene, camera) => renders.push([scene, camera]), domElement: src, getPixelRatio: () => pixelRatio };
        new Function('renderer', 'scene', 'camera', 'document', 'window', 'attributionEl', `${OLD_SRC}\ntakeScreenshot();`)(renderer, 'scene', 'camera', page.document, page.window, attributionEl);
        return { ...result(page), renders: renders.length };
    };
    const runNew = (pixelRatio, attributionEl) => {
        const page = makeShotPage();
        globalThis.document = page.document;
        globalThis.window = page.window;
        NEW.saveScreenshot(src, { pixelRatio, attributionEl });
        return result(page);
    };
    try {
        // the composition is main.js's: the canvas drawn first at (0, 0) on a 2D canvas of its size, then the scale bar
        // (bar, end caps, shadowed label) and the word-wrapped attribution box, scaled by the pixel ratio given; saved as
        // mudm-<timestamp>.png through one link click
        await (async () => {
            try {
                if (loadError) throw new Error(`a module did not load: ${loadError}`);
                if (!NEW.saveScreenshot) throw new Error('GpuScreenshot.js has no saveScreenshot');
                const cases = [[1, shown], [1, none], [1.5, shown]].map(([ratio, attr]) => {
                    const a = runOld(ratio, attr), b = runNew(ratio, attr);
                    const named = /^mudm-\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d\.png$/;
                    return { ratio, hidden: attr.hidden, same: a.calls === b.calls && a.size === b.size && a.href === b.href, renders: a.renders, clicks: [a.clicks, b.clicks],
                        named: named.test(a.name) && named.test(b.name), first: JSON.parse(b.calls)[0], fills: JSON.parse(b.calls).length, a: a.calls === b.calls ? undefined : a.calls, b: a.calls === b.calls ? undefined : b.calls };
                });
                check('screenshot-compose', cases.every(c => c.same && c.renders === 1 && c.clicks.join() === '1,1' && c.named && JSON.stringify(c.first) === '["drawImage","canvas",0,0]')
                    && cases[0].fills > cases[1].fills, JSON.stringify(cases));
            } catch (e) { check('screenshot-compose', false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
        })();
    } finally {
        for (const [k, had, v] of saved) { if (had) globalThis[k] = v; else delete globalThis[k]; }
    }
}

// ---------------------------------------------------------------------------------------------
// Dataset switches (GpuSwitchQueue.js and GpuMain's loadDataset): only the newest choice ever finishes, whatever order
// the earlier choices' fetches answer in; and a facet column read for the previous dataset changes nothing after a switch
// ---------------------------------------------------------------------------------------------

// A promise the test settles by hand.
function deferred() {
    let resolve, reject;
    const promise = new Promise((a, b) => { resolve = a; reject = b; });
    return { promise, resolve, reject };
}

// The source of `function name(…) { … }` (or `async function`) in a viewer module: the parameter list and then the body
// matched by bracket depth (the functions read this way have no unbalanced bracket in a string or comment).
function sourceFunction(file, name) {
    const src = readFile(`${jsDir}/${file}`);
    const at = src.search(new RegExp(`(?:async\\s+)?function ${name}\\(`));
    if (at < 0) throw new Error(`${file} has no function ${name}`);
    let i = src.indexOf('(', at);
    for (let depth = 0; i < src.length; i++) {
        if (src[i] === '(') depth++;
        else if (src[i] === ')' && --depth === 0) break;
    }
    for (let j = src.indexOf('{', i), depth = 0; j >= 0 && j < src.length; j++) {
        if (src[j] === '{') depth++;
        else if (src[j] === '}' && --depth === 0) return src.slice(at, j + 1);
    }
    throw new Error(`${file}: function ${name} does not end`);
}

async function switchQueueChecks() {
    let Q = null, loadError = null;
    try { Q = loadModule('GpuSwitchQueue.js'); } catch (e) { loadError = `${e}`; }
    const qtest = async (name, fn) => {
        try {
            if (loadError) throw new Error(`GpuSwitchQueue.js did not load: ${loadError}`);
            if (!Q.createSwitchQueue) throw new Error('GpuSwitchQueue.js has no createSwitchQueue');
            await fn();
        } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    // One switch made the way GpuMain makes it: the descriptor probe and the features through step(), the store change
    // through exclusive(), then the show step. held[name] gives the test that request's three promises; the log records
    // what ran and how each request ended (done / stopped / error).
    const makeSwitch = (queue, log, name, held) => {
        const h = held[name] = { desc: deferred(), features: deferred(), store: deferred() };
        return queue.request(async ({ step, exclusive }) => {
            const desc = await step(h.desc.promise);
            if (desc === 'old') { log.push(`navigate ${name}`); return 'navigated'; }
            await step(h.features.promise);
            await exclusive(async () => {
                log.push(`store+ ${name}`);
                try { await h.store.promise; } finally { log.push(`store- ${name}`); }
            });
            log.push(`show ${name}`);
            return name;
        }).then((r) => { log.push(`end ${name} ${r.done ? 'done' : 'stopped'}`); return r; },
            (e) => { log.push(`end ${name} error ${e && e.message}`); return { error: e && e.message }; });
    };
    const shown = (log) => log.filter(x => x.startsWith('show ') || x.startsWith('store+ ') || x.startsWith('navigate ')).join();
    // no store change starts while another one runs
    const oneAtATime = (log) => {
        let open = null;
        for (const x of log) {
            if (x.startsWith('store+ ')) { if (open) return false; open = x.slice(7); }
            if (x.startsWith('store- ')) open = null;
        }
        return true;
    };

    // A, B, C chosen in a row; their fetches answer in the orders A-B-C, C-B-A and B-A-C, a step at a time for all three
    // or one whole request after the other: only C changes the store and shows, A and B end stopped (not done, no error)
    await qtest('switch-queue-latest-wins', async () => {
        const runs = [];
        for (const order of [['A', 'B', 'C'], ['C', 'B', 'A'], ['B', 'A', 'C']]) {
            for (const mode of ['by-step', 'by-request']) {
                const queue = Q.createSwitchQueue(), log = [], held = {};
                const ends = ['A', 'B', 'C'].map(n => makeSwitch(queue, log, n, held));
                if (mode === 'by-step') {
                    for (const what of ['desc', 'features', 'store']) {
                        for (const n of order) { held[n][what].resolve(what === 'desc' ? 'in-place' : {}); await settle(); }
                    }
                } else {
                    for (const n of order) {
                        for (const what of ['desc', 'features', 'store']) { held[n][what].resolve(what === 'desc' ? 'in-place' : {}); await settle(); }
                    }
                }
                const results = await Promise.all(ends);
                runs.push({ order: order.join(''), mode, shown: shown(log), done: results.map(r => r.done).join(), log: log.join() });
            }
        }
        check('switch-queue-latest-wins', runs.every(r => r.shown === 'store+ C,show C' && r.done === 'false,false,true'), JSON.stringify(runs));
    });

    // A's store change is running when B and then C reach theirs: both wait; when A's settles, A ends without showing, B's
    // change never runs (C is newer by then) and C's runs alone, after A's
    await qtest('switch-queue-store-one-at-a-time', async () => {
        const queue = Q.createSwitchQueue(), log = [], held = {};
        const a = makeSwitch(queue, log, 'A', held);
        held.A.desc.resolve('in-place'); held.A.features.resolve({}); await settle();
        const b = makeSwitch(queue, log, 'B', held);
        held.B.desc.resolve('in-place'); held.B.features.resolve({}); await settle();
        const c = makeSwitch(queue, log, 'C', held);
        held.C.desc.resolve('in-place'); held.C.features.resolve({}); await settle();
        const whileA = shown(log);
        held.A.store.resolve(); await settle();
        held.B.store.resolve(); await settle();   // B's own store promise: settling it runs nothing
        const beforeC = shown(log);
        held.C.store.resolve(); await settle();
        const results = await Promise.all([a, b, c]);
        const at = (x) => log.indexOf(x);
        check('switch-queue-store-one-at-a-time', whileA === 'store+ A' && beforeC === 'store+ A,store+ C' && shown(log) === 'store+ A,store+ C,show C'
            && at('store- A') < at('store+ C') && oneAtATime(log) && results.map(r => r.done).join() === 'false,false,true',
            JSON.stringify({ whileA, beforeC, log }));
    });

    // B needs the old viewer but C was chosen before B's probe answered: no navigation, C shows. The newest choice that
    // needs the old viewer navigates once; an older one answering later does not navigate again
    await qtest('switch-queue-no-stale-navigation', async () => {
        const queue = Q.createSwitchQueue(), log = [], held = {};
        const b = makeSwitch(queue, log, 'B', held), c = makeSwitch(queue, log, 'C', held);
        held.C.desc.resolve('in-place'); held.C.features.resolve({}); held.C.store.resolve(); await settle();
        held.B.desc.resolve('old'); await settle();
        const first = { shown: shown(log), done: (await Promise.all([b, c])).map(r => r.done).join() };
        const q2 = Q.createSwitchQueue(), log2 = [], held2 = {};
        const d = makeSwitch(q2, log2, 'D', held2), e = makeSwitch(q2, log2, 'E', held2);
        held2.E.desc.resolve('old'); await settle();
        held2.D.desc.resolve('old'); await settle();
        const second = { shown: shown(log2), done: (await Promise.all([d, e])).map(r => r.done).join() };
        check('switch-queue-no-stale-navigation', first.shown === 'store+ C,show C' && first.done === 'false,true' && second.shown === 'navigate E' && second.done === 'false,true',
            JSON.stringify({ first, second, log, log2 }));
    });

    // Errors: A's features fail after B was chosen, and X's store change fails after Y was chosen: A and X end stopped (no
    // rejection), B and Y show. The newest request's own failure does reject, with its error
    await qtest('switch-queue-superseded-error', async () => {
        const queue = Q.createSwitchQueue(), log = [], held = {};
        const a = makeSwitch(queue, log, 'A', held);
        held.A.desc.resolve('in-place'); await settle();
        const b = makeSwitch(queue, log, 'B', held);
        held.A.features.reject(new Error('A failed')); await settle();
        held.B.desc.resolve('in-place'); held.B.features.resolve({}); held.B.store.resolve(); await settle();
        const ab = (await Promise.all([a, b])).map(r => r.error || r.done).join();
        const q2 = Q.createSwitchQueue(), log2 = [], held2 = {};
        const x = makeSwitch(q2, log2, 'X', held2);
        held2.X.desc.resolve('in-place'); held2.X.features.resolve({}); await settle();
        const y = makeSwitch(q2, log2, 'Y', held2);
        held2.Y.desc.resolve('in-place'); held2.Y.features.resolve({}); await settle();
        held2.X.store.reject(new Error('X store failed')); await settle();
        held2.Y.store.resolve(); await settle();
        const xy = (await Promise.all([x, y])).map(r => r.error || r.done).join();
        const q3 = Q.createSwitchQueue(), log3 = [], held3 = {};
        const z = makeSwitch(q3, log3, 'Z', held3);
        held3.Z.desc.resolve('in-place'); held3.Z.features.reject(new Error('Z failed')); await settle();
        const zr = await z;
        check('switch-queue-superseded-error', ab === 'false,true' && shown(log) === 'store+ B,show B' && xy === 'false,true' && shown(log2) === 'store+ X,store+ Y,show Y'
            && oneAtATime(log2) && zr.error === 'Z failed', JSON.stringify({ ab, xy, zr, log, log2, log3 }));
    });
}

// GpuMain's own loadDataset, run from its source text against stand-ins (the queue and the boot rules are the real
// modules): the first load is a switch like the others; B (needs the old viewer) and C (in place) are chosen while the
// first dataset's store is still initialising. B's probe answers late and does not navigate; C's store switch waits for
// the first init and runs alone; only C is shown; the loading text stays up until C is shown and names C. A later choice
// that needs the old viewer navigates to its own URL without the renderer parameter.
async function switchMainChecks() {
    try {
        const Q = loadModule('GpuSwitchQueue.js');
        const BR = loadModule('GpuBootRules.js');
        const src = sourceFunction('GpuMain.js', 'loadDataset');
        const log = [], held = {};
        const pyr = (id) => { held[id] = { desc: deferred(), features: deferred(), store: deferred() }; return { id, label: `Set ${id}`, tilejson: null }; };
        const idOf = (baseUrl) => baseUrl.split('/')[2];
        const makeFakeStore = (baseUrl) => ({ baseUrl, maxGpuMB: 0, featureIndex: {},
            setOpacity(v) { log.push(`opacity ${v}`); },
            async init() { log.push(`init ${idOf(this.baseUrl)}`); await held[idOf(this.baseUrl)].store.promise; log.push(`init- ${idOf(this.baseUrl)}`); },
            async switchPyramid(url) { this.baseUrl = url; log.push(`switch ${idOf(url)}`); await held[idOf(url)].store.promise; log.push(`switch- ${idOf(url)}`); } });
        const deps = {
            dom: { loading: { style: { display: 'none' }, textContent: '' }, infoPanel: { style: { display: 'block' } }, opacitySlider: { value: '80' }, gpuSlider: { value: '512' } },
            switchQueue: Q.createSwitchQueue(),
            needsOldViewer: BR.needsOldViewer,
            datasetUrl: BR.datasetUrl,
            fetchDescriptor: (p) => held[p.id].desc.promise,
            fetchFeatures: (baseUrl) => held[idOf(baseUrl)].features.promise,
            location: { href: 'http://h/v/?renderer=webgpu&select=all', assign(u) { log.push(`assign ${u}`); } },
            colorBy: { clearCache() { log.push('clearCache'); } },
            setHover: () => {},
            makeStore: (baseUrl) => { log.push(`makeStore ${idOf(baseUrl)}`); return makeFakeStore(baseUrl); },
            showDataset: async (featuresData, baseUrl) => { log.push(`show ${idOf(baseUrl)}`); },
            startLoop: () => log.push('startLoop'),
        };
        const M = new Function('deps', `let { dom, switchQueue, needsOldViewer, datasetUrl, fetchDescriptor, fetchFeatures, location, colorBy, setHover, makeStore, showDataset, startLoop } = deps;
            let store = null, leaving = false;\n${src}\nreturn { loadDataset, get store() { return store; }, get leaving() { return leaving; } };`)(deps);
        const loading = () => `${deps.dom.loading.style.display || 'shown'}:${deps.dom.loading.textContent}`;
        const ends = [];
        const go = (p, ...rest) => { const r = M.loadDataset(p, ...rest); ends.push(Promise.resolve(r).then(v => 'ok', e => `error ${e && e.message}`)); };
        // the first load (no probe: boot.js already chose this viewer for it); its store starts initialising
        const A = pyr('A');
        go(A, false);
        held.A.features.resolve({}); await settle();
        const duringInit = log.join();
        // B then C chosen meanwhile; C answers first, B's probe (old viewer) answers last
        const B = pyr('B'), C = pyr('C');
        go(B); go(C);
        held.C.desc.resolve({}); held.C.features.resolve({}); await settle();
        held.B.desc.resolve({ assets: [{ role: 'volume' }] }); await settle();
        const waiting = { log: log.join(), loading: loading() };
        held.A.store.resolve(); await settle();
        const afterInit = { log: log.join(), loading: loading() };
        held.C.store.resolve(); await settle();
        const done = { log: log.join(), loading: loading(), store: M.store && idOf(M.store.baseUrl), leaving: M.leaving, card: deps.dom.infoPanel.style.display };
        // a later choice that needs the old viewer navigates, once, to its own URL
        const D = pyr('D');
        go(D);
        held.D.desc.resolve({ assets: [{ role: 'volume' }] }); await settle();
        const nav = { assigns: log.filter(x => x.startsWith('assign')), leaving: M.leaving };
        const endStates = await Promise.all(ends);
        const ok = duringInit === 'clearCache,makeStore A,opacity 0.8,init A'
            && !waiting.log.includes('assign') && !waiting.log.includes('switch') && !waiting.log.includes('show') && waiting.loading === 'shown:Loading Set C...'
            && afterInit.log.endsWith('init- A,clearCache,switch C') && !afterInit.log.includes('show') && afterInit.loading === 'shown:Loading Set C...'
            && done.log.endsWith('switch C,switch- C,show C,startLoop') && done.log.split('show ').length === 2 && done.loading.startsWith('none:')
            && done.store === 'C' && done.leaving === false && done.card === 'none'
            && JSON.stringify(nav.assigns) === '["assign http://h/v/?select=all&pyramid=D"]' && nav.leaving === true
            && endStates.every(s => s === 'ok');
        check('switch-main-wiring', ok, JSON.stringify({ duringInit, waiting, afterInit, done, nav, endStates }));
    } catch (e) { check('switch-main-wiring', false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
}

// GpuColorBy: a facet column asked for on one dataset answers after a switch replaced the store's feature index (the new
// dataset has the same attribute, still chosen): nothing is written into the new index, no palette, swatch, legend or
// recolour. The same read answering before any switch does write the column and colour (so the check is not vacuous).
async function staleColumnChecks() {
    const KEYS = ['document', 'fieldLabel', 'asyncBufferFromUrl', 'parquetMetadataAsync', 'parquetReadObjects'];
    const saved = KEYS.map(k => [k, k in globalThis, globalThis[k]]);
    try {
        globalThis.fieldLabel = loadModule('fieldLabels.js').fieldLabel;
        const NEW = loadModule('GpuColorBy.js');
        const descriptor = { vector_layers: [{ fields: { cell_type: 'string' }, fieldenums: { cell_type: ['a', 'b'] } }], assets: [{ role: 'facets', href: 'facets.parquet', key: 'name' }] };
        const ROWS = [{ name: 'n1', cell_type: 'a' }, { name: 'n2', cell_type: 'b' }, { name: 'm1', cell_type: 'a' }];
        const run = async (switchFirst) => {
            const dom = makeColorDom(), T = makeColorTargets({ n1: { tiles: {} }, n2: { tiles: {} } }, descriptor);
            const read = deferred(), H = makeHyparquet([]);
            H.parquetReadObjects = ({ columns }) => { H.reads.push(columns.join()); return read.promise.then(() => ROWS.map(r => Object.fromEntries(columns.map(c => [c, r[c]])))); };
            globalThis.document = dom.document;
            Object.assign(globalThis, { asyncBufferFromUrl: H.asyncBufferFromUrl, parquetMetadataAsync: H.parquetMetadataAsync, parquetReadObjects: H.parquetReadObjects });
            let recolors = 0;
            const N = NEW.createColorBy({ getStore: () => T.store, featureSelector: T.selector, requestRender: () => {}, onRecolor: () => { recolors++; } });
            N.populate(T.store.featureIndex, T.store.idFields);
            dom.select.value = 'cell_type';
            const change = dom.select.fire('change');
            await settle();
            const firstIndex = T.store.featureIndex;
            if (switchFirst) T.store.featureIndex = { m1: { tiles: {} }, m2: { tiles: {} } };   // the next dataset's index
            const legendBefore = `${dom.legend.style.display}|${dom.legend.innerHTML}`;
            read.resolve(); await change; await settle();
            return { reads: H.reads.length, index: JSON.stringify(T.store.featureIndex), first: JSON.stringify(firstIndex), setColorBy: T.store.calls.length,
                keyed: Object.values(T.store.featureIndex).filter(f => 'cell_type' in f).length,
                swatches: T.selector.calls.length, legendSame: `${dom.legend.style.display}|${dom.legend.innerHTML}` === legendBefore, recolors };
        };
        const stale = await run(true), fresh = await run(false);
        check('colour-by-stale-facet-column', stale.reads === 1 && stale.index === '{"m1":{"tiles":{}},"m2":{"tiles":{}}}' && stale.keyed === 0 && fresh.keyed === 2
            && stale.setColorBy === 0 && stale.swatches === 0
            && stale.legendSame && stale.recolors === 0
            && fresh.index === '{"n1":{"tiles":{},"cell_type":"a"},"n2":{"tiles":{},"cell_type":"b"}}' && fresh.setColorBy === 1 && fresh.swatches === 1 && fresh.recolors === 1,
            JSON.stringify({ stale, fresh }));
    } catch (e) {
        check('colour-by-stale-facet-column', false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`);
    } finally {
        for (const [k, had, v] of saved) { if (had) globalThis[k] = v; else delete globalThis[k]; }
    }
}

// ---------------------------------------------------------------------------------------------
// Feature table recolour: each distinct colour string is parsed once per recolour, with the colours that
// parsing it for every feature gives (parseColor trims its argument once per parse: the count of trim calls)
// ---------------------------------------------------------------------------------------------
async function recolourParseChecks(FT) {
    const trim = String.prototype.trim;
    try {
        const { GpuFeatureTable, parseColor, HIGHLIGHT_BIT, DEFAULT_COLOR, NO_VALUE_COLOR } = FT;
        const kinds = ['x', 'y', 'z', 'w'];
        const colours = ['#ff0000', 'rgb(1, 2, 3)', 'hsl(240, 75%, 52%)', 'nope', undefined];
        const index = {};
        for (let i = 0; i < 400; i++) {
            const f = { kind: kinds[i % 4] };
            if (colours[i % 5] !== undefined) f.color = colours[i % 5];
            index[`n${i}`] = f;
        }
        index.bare = {};   // no colour, no kind
        // 'w' has no palette entry, 'z' an unreadable one
        const palette = new Map([['x', '#00ff00'], ['y', 'hsl(0, 75%, 52%)'], ['z', 'wat']]);
        const pack = (rgb) => (rgb[0] | (rgb[1] << 8) | (rgb[2] << 16)) >>> 0;
        const own = (f) => pack(parseColor(f.color) || parseColor(DEFAULT_COLOR));
        const by = (f) => pack(parseColor(palette.get(String(f.kind ?? ''))) || parseColor(NO_VALUE_COLOR));
        const names = Object.keys(index);

        let parses = 0;
        String.prototype.trim = function () { parses++; return trim.call(this); };
        const t = new GpuFeatureTable(index);
        const ownParses = parses;
        const ownState = Array.from(t.state);
        t.setHighlight('n1', true);
        parses = 0;
        t.setColorBy('kind', palette);
        const byParses = parses;
        String.prototype.trim = trim;

        const ownOk = names.every((n, i) => ownState[i] === own(index[n]));
        const byOk = names.every((n, i) => (t.state[i] & 0xffffff) === by(index[n]));
        const flagOk = (t.state[1] & HIGHLIGHT_BIT) !== 0 && names.every((n, i) => i === 1 || (t.state[i] & HIGHLIGHT_BIT) === 0);
        check('ft-parse-once', ownOk && byOk && flagOk && ownParses <= 5 && byParses <= 4,
            JSON.stringify({ ownOk, byOk, flagOk, ownParses, byParses }));
    } catch (e) {
        check('ft-parse-once', false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`);
    } finally {
        String.prototype.trim = trim;
    }
}

// ---------------------------------------------------------------------------------------------
// Tile store: one frustum + selection verdict per tile uri per update(). Dataset 'memo': the eight zoom-1 tiles of
// 'many', listed by four features m0..m3 (every tile holds one slot of each). Each update() tests a tile's box at
// most once, however many features list it (also on the first update, where the show-any-loaded-zoom fallback runs
// too); a camera change re-tests: with the far plane at z = 75 only the four d = 1 tiles stay, and back at the first
// camera all eight show again.
// ---------------------------------------------------------------------------------------------
const MEMO_NAMES = ['m0', 'm1', 'm2', 'm3'];
const MEMO_TILE = synth(MEMO_NAMES.map(name => ({ extras: { name }, positions: q16Tri(), stride: 8, indices: new Uint16Array([0, 1, 2]) })));
FETCH_EXTRA.set('/tiles/memo/tileset.json', FETCH_EXTRA.get('/tiles/many/tileset.json'));
FETCH_EXTRA.set('/tiles/memo/features.json', { type: 'FeatureCollection',
    features: MEMO_NAMES.map(id => ({ type: 'Feature', id, geometry: { type: 'TIN', coordinates: [], tiles: MANY_IDS }, properties: {} })) });

async function storeFrustumMemoChecks(FT) {
    try {
        installConsole();
        globalThis.THREE = loadThree();
        globalThis.ogcBoxToBox3 = loadModule('BoundingVolume.js').ogcBoxToBox3;
        globalThis.OME_ZARR_MEDIA_TYPE = loadModule('ZarrVolume.js').OME_ZARR_MEDIA_TYPE;
        globalThis.GpuFeatureTable = FT.GpuFeatureTable;
        globalThis.NO_FEATURE = FT.NO_FEATURE;
        installFetch();
        if (!W.decodeTile || !DEC) throw new Error('the tile worker functions or the meshopt decoder did not load');
        const ST = loadModule('GpuTileStore.js');
        const CAM = makeCamera([50, 50, 400], [50, 50, 50]);
        const CAM_FAR_75 = makeCamera([50, 50, 400], [50, 50, 50], 1, 325);   // far plane at z = 75: the d = 0 tiles leave
        const FL = makeLoader(job => decodeAll(makeGlb(MEMO_TILE.json, MEMO_TILE.bin), job.opts));
        const S = new ST.GpuTileStore('/tiles/memo/', { loader: FL, sink: makeSink() });
        await S.init();
        S.forcedZoom = 1;
        S.setSelectedFeatures(MEMO_NAMES);
        // count the frustum's box tests and the distinct boxes tested, per update()
        const intersectsBox = S._frustum.intersectsBox.bind(S._frustum);
        let calls = 0, boxes = new Set();
        S._frustum.intersectsBox = (box) => { calls++; boxes.add(box); return intersectsBox(box); };
        const counted = (camera) => { calls = 0; boxes = new Set(); S.update(camera); return { calls, distinct: boxes.size }; };
        const first = counted(CAM);   // nothing loaded yet: the per-feature path and the any-loaded-zoom fallback
        for (let i = 0; i < 4 && S.loadedCount < 8; i++) { await FL.resolveAll(); S.update(CAM); }
        const tilesShown = () => S.loadedTiles().filter(n => n.tile.pages.some(p => p.visible.some(v => v))).map(n => /(\d+\/\d+\/\d+\/\d+)\.glb$/.exec(n.uri)[1]).sort();
        const all = counted(CAM), allVisible = S.visibleCount, allTiles = tilesShown();
        const moved = counted(CAM_FAR_75), movedVisible = S.visibleCount, movedTiles = tilesShown();
        const back = counted(CAM), backVisible = S.visibleCount;
        const ok = S.loadedCount === 8
            && first.calls > 0 && first.calls <= 8 && first.calls === first.distinct
            && all.calls > 0 && all.calls <= 8 && all.calls === all.distinct && allVisible === 32 && allTiles.length === 8
            && moved.calls > 0 && moved.calls <= 8 && moved.calls === moved.distinct
            && movedVisible === 16 && movedTiles.length === 4 && movedTiles.every(t => t.endsWith('/1'))
            && back.calls > 0 && back.calls <= 8 && backVisible === 32;
        check('store-frustum-memo', ok, JSON.stringify({ loaded: S.loadedCount, first, all, allVisible, allTiles, moved, movedVisible, movedTiles, back, backVisible }));
    } catch (e) {
        check('store-frustum-memo', false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`);
    }
}

// ---------------------------------------------------------------------------------------------
// Tile store eviction: wanted tiles stay, an over-budget selection settles. Datasets 'heavy-*' (content uris bare,
// '1/0/0/0.glb') and 'heavycat-*' (catalog layout, '3dtiles/1/0/0/0.glb'): the root 0/0/0/0 and the eight zoom-1 tiles
// of 'many'. Payloads are synthetic (one slot per feature the tile holds); the sink bills each tile the size the test
// gives it. Feature sets:
//   'many':  40 features h0..h39, each in the root and in two or three zoom-1 tiles (all tiles 1100 MB, budget 4096 MB).
//   'zoom':  one feature 'z' in the root and in 1/0/0/0 (600 MB each, budget 1000 MB).
//   'giant': s0..s6, each alone in one zoom-1 tile of 10 MB, and g alone in 1/1/1/1 of 950 MB (budget 1000 MB).
//   'ring':  one feature 'r' in every zoom-1 tile (spatial-filter checks).
// ---------------------------------------------------------------------------------------------
const HEAVY_LAYOUTS = [['heavy', ''], ['heavycat', '3dtiles/']];
const HEAVY_MANY = Array.from({ length: 40 }, (_, i) => ({ id: `h${i}`,
    tiles: ['0/0/0/0', ...new Set([0, 1, 2].map(k => MANY_IDS[(i * 3 + k * 5 + (i >> 2)) % 8]))] }));
const HEAVY_SETS = {
    many: HEAVY_MANY,
    zoom: [{ id: 'z', tiles: ['0/0/0/0', '1/0/0/0'] }],
    giant: [...MANY_IDS.slice(0, 7).map((t, i) => ({ id: `s${i}`, tiles: [t] })), { id: 'g', tiles: [MANY_IDS[7]] }],
    ring: [{ id: 'r', tiles: MANY_IDS }],
};
for (const [layout, prefix] of HEAVY_LAYOUTS) {
    const tileset = { asset: { version: '1.1' }, geometricError: 1,
        root: { boundingVolume: { box: [50, 50, 50, 50, 0, 0, 0, 50, 0, 0, 0, 50] }, geometricError: 1, content: { uri: `${prefix}0/0/0/0.glb` },
            children: MANY_IDS.map(id => { const [, x, y, d] = id.split('/').map(Number);
                return { boundingVolume: { box: [25 + 50 * x, 25 + 50 * y, 25 + 50 * d, 25, 0, 0, 0, 25, 0, 0, 0, 25] }, geometricError: 0, content: { uri: `${prefix}${id}.glb` } }; }) } };
    for (const [set, feats] of Object.entries(HEAVY_SETS)) {
        FETCH_EXTRA.set(`/tiles/${layout}-${set}/tileset.json`, tileset);
        FETCH_EXTRA.set(`/tiles/${layout}-${set}/features.json`, { type: 'FeatureCollection',
            features: feats.map(f => ({ type: 'Feature', id: f.id, geometry: { type: 'TIN', coordinates: [], tiles: f.tiles }, properties: {} })) });
    }
}

// A store over '<layout>-<set>' with a fake loader and sink. bytesOf(tile id) gives a tile's GPU bytes. Records every
// removeTile with the tile id and whether the store protected that tile at that moment.
async function heavyStore(ST, layout, set, bytesOf) {
    const feats = HEAVY_SETS[set];
    const tileIdOf = url => /(\d+\/\d+\/\d+\/\d+)\.glb$/.exec(url)[1];
    const FL = makeLoader(job => {
        const id = tileIdOf(job.url), names = feats.filter(f => f.tiles.includes(id)).map(f => f.id), n = names.length;
        return { _id: id, _bytes: bytesOf(id), skipped: [], timing: {}, pages: [{ layout: 'q16', slotCount: n, slotTable: new ArrayBuffer(32 * n),
            slotDraw: new Uint32Array(5 * n), slotNames: names, extrasBytes: new Uint8Array(0), extrasOffsets: new Uint32Array(n + 1) }] };
    });
    const H = { FL, removed: [], S: null };
    const sink = {
        addTile: (payload) => Promise.resolve({ id: payload._id, pages: payload.pages.map(() => ({})), gpuBytes: payload._bytes }),
        removeTile: (handle) => H.removed.push({ id: handle.id, protectedNow: H.S._protectedUris.has(handle.id) }),
    };
    H.S = new ST.GpuTileStore(`/tiles/${layout}-${set}/`, { loader: FL, sink });
    await H.S.init();
    H.requestsOf = id => FL.requested.filter(u => tileIdOf(u) === id).length;
    H.maxRequests = () => Math.max(0, ...MANY_IDS.concat('0/0/0/0').map(H.requestsOf));
    H.loadedIds = () => H.S.loadedTiles().map(n => tileIdOf(n.uri)).sort();
    return H;
}

async function storeFixChecks(FT) {
    const MB = 1024 * 1024;
    let ST = null, CAM = null;
    const setup = () => {
        if (ST) return;
        installConsole();
        globalThis.THREE = loadThree();
        globalThis.ogcBoxToBox3 = loadModule('BoundingVolume.js').ogcBoxToBox3;
        globalThis.OME_ZARR_MEDIA_TYPE = loadModule('ZarrVolume.js').OME_ZARR_MEDIA_TYPE;
        globalThis.GpuFeatureTable = FT.GpuFeatureTable;
        globalThis.NO_FEATURE = FT.NO_FEATURE;
        installFetch();
        ST = loadModule('GpuTileStore.js');
        CAM = makeCamera([50, 50, 400], [50, 50, 50]);
    };
    const etest = async (name, fn) => {
        try { setup(); await fn(); } catch (e) { check(name, false, `threw ${e} @ ${String(e && e.stack || '').split('\n').slice(0, 3).join(' | ')}`); }
    };
    // `rounds` frames with a still camera; every load requested in a frame finishes before the next one.
    const run = async (H, rounds, perRound = null) => {
        for (let r = 0; r < rounds; r++) {
            H.S.update(CAM);
            await H.FL.resolveAll();
            if (perRound) perRound.push(H.FL.requested.length);
        }
    };

    // F1. Over budget, in both layouts:
    //  - 'many': select all inside a ring-1 box (all eight zoom-1 tiles, 8 x 1100 MB against 4096 MB): the loads stop
    //    (none in the last 200 of 300 frames), no tile is loaded twice, no tile is removed while the store protects it,
    //    and what stays fits the budget and shows.
    //  - 'zoom': everything wanted is protected and still over budget for one frame (zoom 0's tile is protected as the
    //    feature's shown zoom while zoom 1's tile, admitted on its estimate, arrives: 1200 MB against 1000 MB): that
    //    frame removes nothing; the next one removes zoom 0's tile, now unwanted; no load after that.
    //  - 'giant': the 950 MB tile was admitted on the running average and does not fit once its size is known: it is
    //    removed once and not requested again (no load/evict cycle); the small tiles stay.
    await etest('store-evict-protects-wanted', async () => {
        const out = {};
        let ok = true;
        for (const [layout] of HEAVY_LAYOUTS) {
            const M = await heavyStore(ST, layout, 'many', () => 1100 * MB);
            M.S.maxGpuMB = 4096; M.S.forcedZoom = 1;
            M.S.setSpatialFilter(new THREE.Vector3(25, 25, 25), 1);
            M.S.setSelectedFeatures(HEAVY_MANY.map(f => f.id));
            const per = [];
            await run(M, 300, per);
            const many = { loadsAt100: per[99], loadsAt300: per[299], maxPerTile: M.maxRequests(), removed: M.removed.length,
                protectedRemoved: M.removed.filter(x => x.protectedNow).length, gpuMB: Number(M.S.gpuMB), visible: M.S.visibleCount };
            const manyOk = many.loadsAt100 === many.loadsAt300 && many.maxPerTile === 1 && many.protectedRemoved === 0
                && many.gpuMB <= 4096 && many.visible > 0;

            const Z = await heavyStore(ST, layout, 'zoom', () => 600 * MB);
            Z.S.maxGpuMB = 1000; Z.S.forcedZoom = 0; Z.S.setSelectedFeatures(['z']);
            await run(Z, 3);
            Z.S.forcedZoom = 1;
            Z.S.update(CAM); await Z.FL.resolveAll();         // zoom 1's tile admitted, then loaded
            const removedBefore = Z.removed.length;
            Z.S.update(CAM);                                   // both protected, 1200 MB
            const overFrame = { removed: Z.removed.length - removedBefore, loaded: Z.loadedIds().join(), gpuMB: Number(Z.S.gpuMB) };
            Z.S.update(CAM);
            const nextFrame = { loaded: Z.loadedIds().join(), gpuMB: Number(Z.S.gpuMB) };
            await run(Z, 100);
            const zoom = { overFrame, nextFrame, loads: Z.FL.requested.length, removed: Z.removed, end: Z.loadedIds().join() };
            const zoomOk = overFrame.removed === 0 && overFrame.loaded === '0/0/0/0,1/0/0/0' && overFrame.gpuMB === 1200
                && nextFrame.loaded === '1/0/0/0' && nextFrame.gpuMB === 600 && zoom.loads === 2
                && zoom.removed.length === 1 && zoom.removed[0].id === '0/0/0/0' && !zoom.removed[0].protectedNow && zoom.end === '1/0/0/0';

            const G = await heavyStore(ST, layout, 'giant', id => (id === MANY_IDS[7] ? 950 : 10) * MB);
            G.S.maxGpuMB = 1000; G.S.forcedZoom = 1;
            G.S.setSelectedFeatures(HEAVY_SETS.giant.map(f => f.id));
            const gper = [];
            await run(G, 300, gper);
            const removedIds = G.removed.map(x => x.id);
            const giant = { loadsAt50: gper[49], loadsAt300: gper[299], giantLoads: G.requestsOf(MANY_IDS[7]),
                removed: `${removedIds.length}: ${removedIds.slice(0, 4).join(' ')}${removedIds.length > 4 ? ' ...' : ''}`,
                protectedRemoved: G.removed.filter(x => x.protectedNow).length, loaded: G.loadedIds().length, gpuMB: Number(G.S.gpuMB) };
            const giantOk = giant.loadsAt50 === 8 && giant.loadsAt300 === 8 && giant.giantLoads === 1 && removedIds.join() === MANY_IDS[7]
                && giant.protectedRemoved === 0 && giant.loaded === 7 && giant.gpuMB === 70;

            out[layout] = { many, zoom, giant };
            ok = ok && manyOk && zoomOk && giantOk;
        }
        check('store-evict-protects-wanted', ok, JSON.stringify(out));
    });

    // F1, the "unload outside the selection" pass, in both layouts: a ring-0 box on 1/0/0/0 loads that tile; moving the box
    // to 1/1/1/1 unloads it in the same frame (the catalog layout's '3dtiles/' uris included) and loads 1/1/1/1.
    await etest('store-unload-outside-selection', async () => {
        const out = {};
        let ok = true;
        for (const [layout] of HEAVY_LAYOUTS) {
            const R = await heavyStore(ST, layout, 'ring', () => 1 * MB);
            R.S.forcedZoom = 1; R.S.setSelectedFeatures(['r']);
            R.S.setSpatialFilter(new THREE.Vector3(25, 25, 25), 0);
            await run(R, 2);
            const before = R.loadedIds().join();
            R.S.setSpatialFilter(new THREE.Vector3(75, 75, 75), 0);
            R.S.update(CAM);
            const after = { loaded: R.loadedIds().join(), removed: R.removed.map(x => x.id).join() };
            await R.FL.resolveAll(); R.S.update(CAM);
            out[layout] = { before, after, end: R.loadedIds().join() };
            ok = ok && before === '1/0/0/0' && after.loaded === '' && after.removed === '1/0/0/0' && out[layout].end === '1/1/1/1';
        }
        check('store-unload-outside-selection', ok, JSON.stringify(out));
    });

    // F2, F6: a load failing with reason 'worker' (the tile workers cannot start) or 'extension' (a required glTF extension
    // this renderer does not read) calls onUnsupported with that reason, which reloads into the old viewer; 'other' and
    // 'http' do not
    await etest('store-unsupported-worker-extension', async () => {
        const calls = {};
        for (const reason of ['worker', 'extension', 'other', 'http']) {
            calls[reason] = [];
            const FL = makeLoader(), S = new ST.GpuTileStore('/tiles/pyr/', { loader: FL, sink: makeSink(), onUnsupported: r => calls[reason].push(r) });
            await S.init();
            S.forcedZoom = 0; S.setSelectedFeatures(['grid_a']); S.update(CAM);
            await FL.reject('0/0/0/0', reason, reason === 'http' ? 404 : 0);
        }
        check('store-unsupported-worker-extension', calls.worker.join() === 'worker' && calls.extension.join() === 'extension'
            && calls.other.length === 0 && calls.http.length === 0, JSON.stringify(calls));
    });

    // F7: init() leaves every feature with tiles holding its _zoomKeys cache (numeric zooms, ascending), and _zoomKeysOf
    // returns that same array; in both features.json formats ('pyr' and 'zkmicro': MicroJSON; 'zklegacy': the legacy
    // dict, with one feature without tiles, which init() leaves alone)
    await etest('store-zoom-keys-at-init', async () => {
        const out = {};
        let ok = true;
        for (const id of ['pyr', 'zkmicro', 'zklegacy']) {
            const S = new ST.GpuTileStore(`/tiles/${id}/`, { loader: makeLoader(), sink: makeSink() });
            await S.init();
            const all = Object.entries(S.featureIndex), feats = all.filter(([, f]) => f && f.tiles);
            const want = f => Object.keys(f.tiles).map(Number).sort((a, b) => a - b);
            const filled = feats.filter(([, f]) => Array.isArray(f._zoomKeys)).length;
            const same = feats.every(([, f]) => { const before = f._zoomKeys, got = S._zoomKeysOf(f);
                return got === before && JSON.stringify(got) === JSON.stringify(want(f)) && got.every(z => typeof z === 'number'); });
            out[id] = { features: all.length, withTiles: feats.length, filled, same, zooms: feats.map(([n, f]) => `${n}:${JSON.stringify(f._zoomKeys)}`) };
            ok = ok && feats.length > 0 && filled === feats.length && same;
        }
        ok = ok && out.zkmicro.zooms.includes('a:[0,2,10]') && out.zklegacy.zooms.includes('a:[0,2,10]') && out.zklegacy.features === 3;
        check('store-zoom-keys-at-init', ok, JSON.stringify(out));
    });
}
FETCH_EXTRA.set('/tiles/zkmicro/tileset.json', FETCH_EXTRA.get('/tiles/many/tileset.json'));
FETCH_EXTRA.set('/tiles/zkmicro/features.json', { type: 'FeatureCollection', features: [
    { type: 'Feature', id: 'a', geometry: { type: 'TIN', coordinates: [], tiles: ['10/0/0/0', '2/1/1/1', '0/0/0/0', '2/0/0/0'] }, properties: { kind: 'x' } },
    { type: 'Feature', id: 'b', geometry: { type: 'TIN', coordinates: [], tiles: ['1/0/0/0'] }, properties: {} }] });
FETCH_EXTRA.set('/tiles/zklegacy/tileset.json', FETCH_EXTRA.get('/tiles/many/tileset.json'));
FETCH_EXTRA.set('/tiles/zklegacy/features.json', { features: {
    a: { color: '#ff0000', tiles: { 10: ['10/0/0/0'], 2: ['2/1/1/1', '2/0/0/0'], 0: ['0/0/0/0'] } },
    b: { tiles: { 1: ['1/0/0/0'] } },
    c: { color: '#00ff00' } } });

// ---------------------------------------------------------------------------------------------
// Boot rules added by the final fixes (GpuBootRules.js)
// ---------------------------------------------------------------------------------------------
async function bootFixChecks() {
    // withTimeout(promise, ms, fallbackValue, setTimer): the promise's value when it settles first; fallbackValue on a
    // rejection or when the timer fires first, and a value arriving after that is ignored. The timer is injected (jsc
    // has no real timers to wait 3 s on): it records each (callback, ms) and the test fires it.
    await test('boot-with-timeout', async () => {
        const BR = loadModule('GpuBootRules.js');
        if (typeof BR.withTimeout !== 'function') throw new Error('GpuBootRules.js has no withTimeout');
        const timers = [];
        const timer = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
        const fast = BR.withTimeout(Promise.resolve('adapter'), 3000, null, timer);
        const fastValue = await fast;
        timers[0].fn();   // the timer still fires later: changes nothing
        const never = BR.withTimeout(new Promise(() => {}), 3000, null, timer);
        timers[1].fn();
        const timedOut = await never;
        const rejected = await BR.withTimeout(Promise.reject(new Error('no')), 3000, null, timer);
        const late = deferred();
        const lateRace = BR.withTimeout(late.promise, 3000, null, timer);
        timers[timers.length - 1].fn();
        late.resolve('adapter');
        await settle();
        const lateValue = await lateRace;
        check('boot-with-timeout', fastValue === 'adapter' && await fast === 'adapter' && timedOut === null && rejected === null && lateValue === null
            && timers.length === 4 && timers.every(t => t.ms === 3000), JSON.stringify({ fastValue, timedOut, rejected, lateValue, timers: timers.map(t => t.ms) }));
    });
    // oldViewerUrl(href, id): the old viewer on dataset id — pyramid=<id>, renderer=webgl (forced, so boot.js cannot
    // choose this viewer again), the other parameters and the hash kept
    await test('boot-old-viewer-url', async () => {
        const BR = loadModule('GpuBootRules.js');
        if (typeof BR.oldViewerUrl !== 'function') throw new Error('GpuBootRules.js has no oldViewerUrl');
        const urls = [
            BR.oldViewerUrl('http://h/v/?pyramid=a&renderer=webgpu&select=all#x', 'b'),
            BR.oldViewerUrl('http://h/v/', 'b'),
            BR.oldViewerUrl('http://h/v/?renderer=webgl&pyramid=b', 'b'),
        ];
        const search = (u) => u.slice(u.indexOf('?')).split('#')[0];
        const chosen = urls.map(u => BR.chooseRenderer({ search: search(u), hasGpu: true, hasAdapter: true, hasManifest: true, descriptor: null }));
        check('boot-old-viewer-url', urls[0] === 'http://h/v/?pyramid=b&select=all&renderer=webgl#x' && urls[1] === 'http://h/v/?pyramid=b&renderer=webgl'
            && urls[2] === 'http://h/v/?pyramid=b&renderer=webgl' && chosen.every(r => r === 'webgl'), JSON.stringify({ urls, chosen }));
    });
}

// ---------------------------------------------------------------------------------------------
// GpuMain wiring added by the final fixes, run from its source text against stand-ins (as switch-main-wiring)
// ---------------------------------------------------------------------------------------------
async function mainFixChecks() {
    // The descriptor the store loaded decides as well as the probe: (1) the first load (no probe) of a dataset whose
    // descriptor lists a volume replaces the page with the old viewer on that dataset, renderer forced, and shows nothing;
    // (2) a dataset this viewer draws is shown; then a dropdown choice whose probe could not read the descriptor but whose
    // store reads a volume descriptor goes (assign) to the old viewer on that dataset and is not shown
    await test('switch-main-store-descriptor', async () => {
        const Q = loadModule('GpuSwitchQueue.js');
        const BR = loadModule('GpuBootRules.js');
        const src = sourceFunction('GpuMain.js', 'loadDataset');
        const DESCRIPTORS = { A: { assets: [{ role: 'raster', media_type: 'application/vnd.mudm.volume-bricks' }] },
            B: { assets: [{ role: 'raster', media_type: 'image/png' }] }, C: { assets: [{ role: 'volume' }] } };
        const idOf = (baseUrl) => baseUrl.split('/')[2];
        const build = () => {
            const log = [];
            const makeFakeStore = (baseUrl) => ({ baseUrl, maxGpuMB: 0, featureIndex: {}, descriptor: null, setOpacity() {},
                async init() { this.descriptor = DESCRIPTORS[idOf(this.baseUrl)]; log.push(`init ${idOf(this.baseUrl)}`); },
                async switchPyramid(url) { this.baseUrl = url; this.descriptor = DESCRIPTORS[idOf(url)]; log.push(`switch ${idOf(url)}`); } });
            const deps = {
                dom: { loading: { style: { display: 'none' }, textContent: '' }, infoPanel: { style: { display: 'block' } }, opacitySlider: { value: '80' }, gpuSlider: { value: '512' } },
                switchQueue: Q.createSwitchQueue(),
                needsOldViewer: BR.needsOldViewer, datasetUrl: BR.datasetUrl, oldViewerUrl: BR.oldViewerUrl,
                fetchDescriptor: async () => null,   // the probe cannot read the descriptor
                fetchFeatures: async () => ({}),
                location: { href: 'http://h/v/?renderer=webgpu&select=all', assign(u) { log.push(`assign ${u}`); }, replace(u) { log.push(`replace ${u}`); } },
                colorBy: { clearCache() {} },
                setHover: () => {},
                makeStore: (baseUrl) => makeFakeStore(baseUrl),
                showDataset: async (featuresData, baseUrl) => { log.push(`show ${idOf(baseUrl)}`); },
                startLoop: () => log.push('startLoop'),
            };
            const M = new Function('deps', `let { dom, switchQueue, needsOldViewer, datasetUrl, oldViewerUrl, fetchDescriptor, fetchFeatures, location, colorBy, setHover, makeStore, showDataset, startLoop } = deps;
                let store = null, leaving = false;\n${src}\nreturn { loadDataset, get leaving() { return leaving; } };`)(deps);
            return { M, log };
        };
        const pyr = (id) => ({ id, label: `Set ${id}`, tilejson: null });
        const one = build();
        await one.M.loadDataset(pyr('A'), false);
        const first = { log: one.log.join(), leaving: one.M.leaving };
        const two = build();
        await two.M.loadDataset(pyr('B'), false);
        const shown = { log: two.log.join(), leaving: two.M.leaving };
        await two.M.loadDataset(pyr('C'));
        const switched = { log: two.log.join(), leaving: two.M.leaving };
        check('switch-main-store-descriptor', first.log === 'init A,replace http://h/v/?select=all&pyramid=A&renderer=webgl' && first.leaving === true
            && shown.log === 'init B,show B,startLoop' && shown.leaving === false
            && switched.log === 'init B,show B,startLoop,switch C,assign http://h/v/?select=all&pyramid=C&renderer=webgl' && switched.leaving === true,
            JSON.stringify({ first, shown, switched }));
    });

    // fallBackToWebgl (lost device, unsupported tile) opens the old viewer on the dataset of the dropdown (pyramid=<id>,
    // renderer forced), once; without a dataset yet it keeps the page's URL. A fallback asked for while the page is
    // being left (pagehide; the back-forward cache) runs on pageshow, once.
    await test('main-fallback-keeps-dataset', async () => {
        const BR = loadModule('GpuBootRules.js');
        const fns = `${sourceFunction('GpuMain.js', 'fallBackToWebgl')}\n${sourceFunction('GpuMain.js', 'onPageShow')}`;
        const make = (currentId) => {
            const log = [];
            const deps = { pyramidSelector: { currentId }, location: { href: 'http://h/v/?pyramid=a&renderer=webgpu&select=all', replace(u) { log.push(u); } },
                console: { warn() {} }, oldViewerUrl: BR.oldViewerUrl, fallbackUrl: BR.fallbackUrl };
            const M = new Function('deps', `let { pyramidSelector, location, console, oldViewerUrl, fallbackUrl } = deps;
                let leaving = false, fallbackOnShow = null;\n${fns}\nreturn { fallBackToWebgl, onPageShow, pagehide() { leaving = true; } };`)(deps);
            return { M, log };
        };
        const a = make('b');
        a.M.fallBackToWebgl('device lost'); a.M.fallBackToWebgl('device lost again');
        const b = make('b');
        b.M.onPageShow();
        b.M.pagehide(); b.M.fallBackToWebgl('device lost');
        const whileAway = b.log.length;
        b.M.onPageShow(); b.M.onPageShow();
        const c = make(null);
        c.M.fallBackToWebgl('unsupported');
        const want = 'http://h/v/?pyramid=b&select=all&renderer=webgl';
        check('main-fallback-keeps-dataset', a.log.join() === want && whileAway === 0 && b.log.join() === want
            && c.log.join() === 'http://h/v/?pyramid=a&renderer=webgl&select=all', JSON.stringify({ a: a.log, whileAway, b: b.log, c: c.log }));
    });
}

main().catch(e => results.push(`FAIL HARNESS ERROR :: ${e && e.stack || e}`)).then(() => {
    for (const line of results) print(line);
});
