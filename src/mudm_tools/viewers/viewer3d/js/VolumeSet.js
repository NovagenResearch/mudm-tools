/**
 * Volume set — every volume of a dataset, one VolumeLayer each, drawn by one ray march.
 *
 * The volumes are the descriptor's bricks assets (`role: "raster"`, media type
 * `application/vnd.mudm.volume-bricks` or `application/vnd.mudm.volume-shard`, one per channel; see VolumeLayer.js). Assets that share a
 * `mudm:volume` key are the channels of one volume; assets without one are the descriptor's own
 * volume. So a series' channels share a layer, and the stacks of one series (relative hrefs such as
 * `volume/<stack>/{z}/{x}/{y}/{d}.bin.gz`, one channel named after its stack) or volumes kept in other dataset folders
 * (hrefs starting with '/', such as `/tiles/<dataset>/volume/<channel>/{z}/{x}/{y}/{d}.bin.gz`)
 * get one each. A volume's matrix is its first asset's own `multiscale.transformationMatrix`, else
 * the descriptor's. Each volume has its own box, matrix, level, channels and textures. The set
 * loads them together; a volume that fails is logged and left out, and the others still show. A
 * descriptor that lists only the flat volume sidecar (`role: "volume"`) is refused with a message
 * naming the fix.
 *
 * Levels: each layer loads one level per channel, the finest that fits the GPU's largest 3D texture
 * (max3DTextureSize) and a byte budget per channel (levelBudgetBytes), after showing zoom 0 first.
 * When a finer level lands the layer calls back; the set repacks its slots and calls its own
 * onChange (main.js: a repaint). The bricks that cannot show under the set's ramp (both modes apply
 * it) are not fetched: the set hands every layer its threshold (_floor, VolumeLayer.setSkipBelow) at
 * load and whenever the ramp changes, and a lowered threshold refills the bricks now needed.
 *
 * One mesh, one shader: the set draws every volume with a single box mesh over the union of the
 * loaded volumes' world boxes and a single GLSL3 ray march. Each step of a ray samples every
 * visible (volume, channel) pair, a "slot", through that volume's own inverse affine, so where
 * volumes overlap their samples are composited in true depth order. There is one transparent
 * mesh for the renderer to sort, so the picture cannot flip as the camera moves (several
 * per-volume meshes, sorted by their centres every frame, did).
 *
 * Slots: at most maxSlots visible channels across the scene, in the order they were switched
 * on; maxSlots is the renderer's texture-unit count less three (the occupancy atlas and the two
 * pre-pass depth textures take one each),
 * given at construction, default eight.
 * setChannelVisible(layer, name, on) refuses one more. A channel counts against the cap while
 * its zoom 0 loads and is drawn once that texture is in. Tint and opacity stay with the layer,
 * which calls back (onChange) so the set repacks the shader's slots.
 *
 * Coordinate spaces: the mesh's matrix is the identity, so its vertices are world positions; the
 * box over the union of the loaded volumes is only the raster proxy (it changes when a volume
 * loads, not when a channel is switched). A ray starts at the camera and passes through the
 * fragment's world position. At a point p (world), slot i reads q = toIndex[i] * p, its volume's
 * voxel index in the level that slot's texture holds (toIndex is the inverse of that level's
 * matrix, dims its size); voxel centres sit at integers, so p is inside that volume when every
 * component of q lies in -0.5 .. dims - 0.5, and the texture coordinate is (q + 0.5) / dims. A
 * mirrored or oblique affine needs nothing extra.
 *
 * Sampling: each slot has its own span on the ray (the slab test in its index space; an affine
 * map keeps the ray parameter, so the span is in world t) and its own sample step, sampleLen:
 * SAMPLE_VOXELS times the smallest voxel extent of the level in its texture (so a finer level
 * that replaces zoom 0 is stepped finer, and nothing one or two voxels thick is skipped between
 * samples, which drew bands along the sampling shells). The march runs from the first entry to
 * the last exit, jumps the gaps between spans, and steps at the finest sample step among the
 * volumes the ray crosses; only when the stretch of ray they cover is longer than CAP such steps
 * is the step made coarser (a ray is never cut short). While the camera moves (setCoarse(true),
 * main.js's render loop) the march steps at the reference steps instead, a few voxels, so
 * orbiting stays fluid; the frame after the motion ends is drawn fine again. In ramp mode each
 * slot's alpha is corrected from the step taken to its reference step, stepLen: its volume's
 * world diagonal at full resolution / STEPS, the same for every level, so a volume's look does
 * not depend on the level shown, on the other volumes, or on the step taken.
 *
 * Empty-space skipping: much of a medical volume holds nothing above the ramp low. The set keeps
 * one small occupancy atlas (occ): each shown slot's occupancy grid at the level its texture holds
 * (VolumeLayer.occupancyOf: a texel per cell of a few voxels with the cell's max), dilated by one
 * cell (a cell next to one that shows is kept, so a trilinear read at its edge is never skipped),
 * stacked along z with per-slot offsets. The march checks the atlas once per cell it enters: where
 * every slot's cell is at or below the ramp low (in maximum-intensity mode: at or below the ray's
 * running maximum for that slot, which the cell could not raise), nothing is read and the ray
 * jumps to the nearest exit of those cells. In ramp mode the check is only worth its cost when a
 * fair share of the cells are empty, so there it is on only while at least SKIP_SHARE of the
 * shown cells lie at or below the ramp low (a histogram of the cell maxima, kept per pack, answers
 * that for any low). setEmptySkipping(false) turns it off, for checks.
 *
 * Shared display state: mode, ramp, opacity and the clip plane are the shader's and are kept
 * across datasets. After a load only the first volume's first channel is on: only the first
 * volume loads eagerly; the others fetch nothing until one of their channels is switched on.
 *
 * The material has no clipping chunks, so the renderer's global clipping planes (the slice plane)
 * do not cut the box; setClipPlane() hands the plane to the shader, which skips the samples
 * behind it.
 *
 * Meshes in the volume: the box is drawn after the opaque meshes with its own depth test off, and
 * learns where they are from a depth pre-pass. While a mesh that writes depth is visible, the box's
 * onBeforeRender renders the scene once more without the box into a render target with a depth
 * texture (_renderDepth; transparent meshes write no depth), and the shader ends each ray at the
 * depth it finds at its own pixel (the view depth from the projection's near and far, one depth step
 * short so the ray stops before the surface, never inside it), so the tissue in front of a mesh
 * covers it and the mesh covers what lies behind it; a ray that meets a surface before any volume
 * draws nothing. (With the box's own depth test, an opaque mesh in front of a far face dropped the
 * whole ray, the tissue in front of the mesh included.) Meshes made half-transparent
 * (TileManager.setOpacity: transparent, no depth writes, drawn after the box at renderOrder 20) split
 * the march: a second pre-pass takes the nearest surface of any mesh, the box marches from that surface
 * back to the opaque stop, the half-transparent meshes blend over that, and a second box mesh
 * (renderOrder 30, the SEGMENT 1 material over the same uniforms) marches from the camera to the
 * surface over everything, so such a mesh is covered by the tissue in front of it and shows the tissue
 * behind it through itself. Three things stay approximate: half-transparent meshes that overlap each
 * other blend in draw order; a closed half-transparent mesh blends both its walls over the tissue inside
 * it, which therefore shows dimmer than its opacity suggests; and in maximum-intensity mode the two
 * segments' maxima are blended over the mesh rather than taken together, so the mesh's outline shows
 * even at a low opacity. Both pre-passes draw the scene with one MeshDepthMaterial as its override
 * material (no colour writes, no lit material set up); objects that write no depth of their own, such as
 * the slice plane's grid, are hidden for them, since the override would write theirs. They have one
 * sample per pixel, so a mesh's outline against the volume is not antialiased. setDepthOcclusion(false)
 * skips them, for checks.
 */
import * as THREE from 'three';
import { VolumeLayer } from './VolumeLayer.js';

const DEFAULT_MAX_SLOTS = 8;   // when the renderer's texture-unit count is not given

/** The ramp's reference step (stepLen) is a volume's full-resolution world diagonal / STEPS. */
const STEPS = 256;
/** The sample step of a slot (sampleLen) is this many of the smallest voxel extent of the level it shows. */
const SAMPLE_VOXELS = 0.5;
/** In ramp mode, empty-space skipping runs only while at least this share of the shown cells is at or below the ramp low. */
const SKIP_SHARE = 0.2;
/** The most samples one ray takes; spans adding up to more are stepped coarser, never cut short. */
const CAP = 1024;
const MODES = { mip: 0, ramp: 1 };

const _size = new THREE.Vector2();   // scratch: the drawing buffer's size (_renderDepth)
/** The second box mesh's render order: after the half-transparent meshes (TileManager's 20), which come after the first box (10). */
const FRONT_RENDER_ORDER = 30;

const VERTEX_SHADER = /* glsl */ `
out vec3 vWorld;   // this vertex in world space (the mesh's matrix is the identity)
out vec4 vClip;    // its clip position: the fragment finds its own pixel of the depth pre-pass from it

void main() {
    vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    vClip = gl_Position;
}
`;

// The fragment shader for n slots: the per-slot arrays have n entries, and the sampling chain has
// one line per slot.
function fragmentShader(n) {
    const samples = Array.from({ length: n }, (_, i) =>
        `        if (slotCount > ${i} && tp >= spans[${i}].x && tp <= spans[${i}].y) v[${i}] = sampleSlot(volumes[${i}], toIndex[${i}], dims[${i}], p, hit);`,
    ).join('\n');
    return /* glsl */ `
uniform sampler3D volumes[${n}];   // the slots' textures, 0 .. slotCount - 1; unused slots repeat slot 0's
uniform mat4 toIndex[${n}];        // per slot: world -> voxel index (its volume's inverse affine)
uniform vec3 dims[${n}];           // per slot: nx, ny, nz; the volume spans -0.5 .. dims - 0.5 in index space
uniform float stepLen[${n}];       // per slot: the ramp's reference step, the volume's world diagonal / STEPS
uniform float sampleLen[${n}];     // per slot: its sample step, SAMPLE_VOXELS of the shown level's smallest voxel extent
uniform vec3 tints[${n}];          // each slot's colour, 0..1
uniform float opacities[${n}];     // each slot's opacity, 0..1
uniform int slotCount;          // visible slots, 0 .. ${n}
uniform int mode;               // 0 = maximum intensity, 1 = ramp (front-to-back compositing)
uniform float lo;               // ramp low and high, 0..1 of the stored range
uniform float hi;
uniform float opacity;          // global: scales every slot's alpha
uniform vec4 clip;              // world-space plane (normal xyz, constant w); keeps dot(p, n) + w >= 0
uniform bool clipEnabled;
uniform bool coarse;            // while the camera moves: step at the reference steps, not the sample steps
uniform sampler3D occ;          // the occupancy atlas: the slots' cell grids stacked along z, a texel per cell with its max (dilated), 0..1
uniform int occOffset[${n}];      // per slot: the z offset of its grid in the atlas
uniform vec3 occCell[${n}];       // per slot: the cell in that level's index units
uniform bool skipEmpty;         // empty-space skipping on
uniform sampler2D sceneDepth;   // the depth pre-pass: the opaque meshes' depth at every pixel, 1 where none was drawn
uniform float depthNear;        // the perspective camera's near and far: the view depth behind a stored depth
uniform float depthFar;         // (the renderer's usual depth buffer; a reversed or logarithmic one would need another formula)
uniform vec3 viewDir;           // the camera's forward direction (world, unit)
uniform bool occlude;           // the pre-pass is in: rays end at its depth
uniform sampler2D meshDepth;    // the second pre-pass: the nearest surface of any mesh, 1 where none
uniform bool split;             // the second pre-pass is in (a half-transparent mesh shows): the march is split at that surface

in vec3 vWorld;
in vec4 vClip;
out vec4 outColor;

const int CAP = ${CAP};                          // the most samples one ray takes
const int ITERATIONS = ${CAP + 2 * n};   // CAP samples, plus a jump and a part step per slot

#ifndef SEGMENT
#define SEGMENT 0   // 0: the first box mesh (the whole march, or the part behind the nearest mesh surface); 1: the part in front
#endif
const float DEPTH_STEP = 1.0 / 16777215.0;   // one step of a 24-bit depth

float ramp(float v) {
    return clamp((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
}

// The ray parameter along rd of a stored depth d (0..1, the pre-passes' 24-bit depth): the view depth
// from the projection's near and far (1 - d is exact for a 24-bit depth, so nothing cancels as d nears
// 1), divided by the ray's slope along the camera's forward direction.
float rayParam(float d, vec3 rd) {
    float zv = depthNear * depthFar / (depthNear + (1.0 - d) * (depthFar - depthNear));
    return zv / dot(rd, viewDir);
}

// Entry and exit t of the ray ro + t * rd (world) through one slot's volume: the slab test in the
// volume's index space, where the same ray is o + t * d (an affine map keeps t).
vec2 slotSpan(mat4 toIdx, vec3 dim, vec3 ro, vec3 rd) {
    vec3 o = (toIdx * vec4(ro, 1.0)).xyz;
    vec3 inv = 1.0 / (mat3(toIdx) * rd);
    vec3 t0 = (vec3(-0.5) - o) * inv;
    vec3 t1 = (dim - 0.5 - o) * inv;
    vec3 tMin = min(t0, t1);
    vec3 tMax = max(t0, t1);
    return vec2(max(max(tMin.x, tMin.y), tMin.z), min(min(tMax.x, tMax.y), tMax.z));
}

// One slot's value at world point p, 0 outside its volume; hit turns true when p is inside.
float sampleSlot(sampler3D tex, mat4 toIdx, vec3 dim, vec3 p, inout bool hit) {
    vec4 q = toIdx * vec4(p, 1.0);
    if (any(lessThan(q.xyz, vec3(-0.5))) || any(greaterThan(q.xyz, dim - 0.5))) return 0.0;
    hit = true;
    return texture(tex, (q.xyz + 0.5) / dim).r;
}

void main() {
    vec2 uv = vClip.xy / vClip.w * 0.5 + 0.5;   // this fragment's pixel of the pre-passes
#if SEGMENT == 1
    // The front segment exists only with a split and a mesh at this pixel: otherwise nothing, before any work.
    if (!split) discard;
    float dm = texture(meshDepth, uv).r;
    if (dm >= 1.0) discard;
#endif
    vec3 ro = cameraPosition;
    vec3 rd = normalize(vWorld - ro);

    // Each slot's span on the ray, its entry clamped at 0 (the camera may be inside). The march
    // runs from the first entry to the last exit and jumps the gaps; its step is the finest sample
    // step of the volumes the ray crosses, coarser only when the stretch they cover is longer than
    // CAP steps (the spans' sum, capped by tEnd - tStart: a volume with several channels on counts once).
    vec2 spans[${n}];
    float tStart = 1e30;
    float tEnd = 0.0;
    float total = 0.0;
    float finest = 1e30;
    for (int s = 0; s < ${n}; s++) {
        if (s >= slotCount) break;
        vec2 sp = slotSpan(toIndex[s], dims[s], ro, rd);
        sp.x = max(sp.x, 0.0);
        spans[s] = sp;
        if (sp.x >= sp.y) continue;                     // the ray misses this volume
        tStart = min(tStart, sp.x);
        tEnd = max(tEnd, sp.y);
        total += sp.y - sp.x;
        finest = min(finest, coarse ? stepLen[s] : sampleLen[s]);
    }
    // The opaque surface in front at this pixel (the first pre-pass; 1 where none was drawn): the march
    // ends one depth step short of it, so a mesh covers what lies behind it and is covered by what lies
    // in front. The pixel comes from the clip position, so any viewport agrees with the passes.
    if (occlude) {
        float d = texture(sceneDepth, uv).r;
        if (d < 1.0) tEnd = min(tEnd, rayParam(max(d - DEPTH_STEP, 0.0), rd));
    }
    // The nearest surface of any mesh (the second pre-pass, in while a half-transparent mesh shows)
    // splits the march: SEGMENT 0, the first box mesh, drawn before the half-transparent meshes, runs
    // from one step beyond that surface to the end; SEGMENT 1, the second box mesh, drawn after them,
    // from the start to one step short of it. Without a split SEGMENT 0 is the whole march and SEGMENT 1
    // draws nothing; where no mesh is at the pixel, SEGMENT 0 took the whole ray.
#if SEGMENT == 1
    tEnd = min(tEnd, rayParam(max(dm - DEPTH_STEP, 0.0), rd));
#else
    if (split) {
        float dm = texture(meshDepth, uv).r;
        if (dm < 1.0) tStart = max(tStart, rayParam(min(dm + DEPTH_STEP, 1.0), rd));
    }
#endif
    if (tStart >= tEnd) discard;
    float delta = max(finest, min(total, tEnd - tStart) / float(CAP));

    float maxV[${n}];   // per slot, the brightest sample
    for (int s = 0; s < ${n}; s++) maxV[s] = 0.0;
    bool sampled = false;                               // some step was inside some slot's volume
    vec3 color = vec3(0.0);                             // front-to-back accumulation, premultiplied
    float alpha = 0.0;

    float t = tStart + 0.5 * delta;
    float tCheck = -1.0;                                // the occupancy is checked again from here on
    for (int i = 0; i < ITERATIONS; i++) {
        if (t > tEnd) break;
        // In a gap between spans: jump to the next entry.
        bool within = false;
        float next = 1e30;
        for (int s = 0; s < ${n}; s++) {
            if (s >= slotCount) break;
            vec2 sp = spans[s];
            if (sp.x >= sp.y) continue;
            if (t >= sp.x && t <= sp.y) within = true;
            else if (sp.x > t) next = min(next, sp.x);
        }
        if (!within) {
            t = next + 0.5 * delta;
            continue;
        }
        vec3 p = ro + rd * t;
        float tp = t;
        t += delta;
        if (clipEnabled && dot(p, clip.xyz) + clip.w < 0.0) continue;
        if (skipEmpty && tp >= tCheck) {
            // Empty-space skipping, checked once per occupancy cell: a slot whose cell at p (with its
            // neighbours) holds nothing above the ramp low draws nothing here; when no slot does, the
            // ray jumps to the nearest exit of those cells instead of sampling its way through them;
            // otherwise it samples on and checks again where it enters a new cell of any slot.
            bool need = false;
            float exit = 1e30;
            for (int s = 0; s < ${n}; s++) {
                if (s >= slotCount) break;
                if (tp < spans[s].x || tp > spans[s].y) continue;        // the ray is not in this volume here
                vec3 q = (toIndex[s] * vec4(p, 1.0)).xyz;
                if (any(lessThan(q, vec3(-0.5))) || any(greaterThan(q, dims[s] - 0.5))) continue;
                vec3 cell = floor((q + 0.5) / occCell[s]);
                float m = texelFetch(occ, ivec3(int(cell.x), int(cell.y), occOffset[s] + int(cell.z)), 0).r;
                // A cell matters when it may show: above the ramp low and, in maximum-intensity
                // mode, above what this ray has already seen in that slot.
                if (m > (mode == 0 ? max(lo, maxV[s]) : lo)) need = true;
                vec3 d = mat3(toIndex[s]) * rd;                       // index units per unit of world t
                bvec3 moving = greaterThan(abs(d), vec3(1e-9));
                vec3 bound = cell * occCell[s] - 0.5 + mix(vec3(0.0), occCell[s], vec3(greaterThan(d, vec3(0.0))));
                vec3 tx = mix(vec3(1e30), (bound - q) / mix(vec3(1.0), d, moving), moving);
                exit = min(exit, min(min(tx.x, tx.y), tx.z));
            }
            if (!need && exit < 1e29) {
                // The next sample on the ray's own lattice past the exit, so the sampling phase
                // is the one the march would have had without the jump (the picture is unchanged).
                t = max(t, tp + delta * ceil((exit + 1e-3 * delta) / delta));
                continue;
            }
            tCheck = tp + exit;
        }

        // Every slot's value at p, for the slots whose span holds this t (the others are 0 here).
        // GLSL ES 3.00 indexes a sampler array only with a constant expression, so each slot is
        // read by its literal index.
        bool hit = false;
        float v[${n}];
        for (int s = 0; s < ${n}; s++) v[s] = 0.0;
${samples}
        if (!hit) continue;
        sampled = true;
        if (mode == 0) {
            for (int c = 0; c < ${n}; c++) {
                if (c >= slotCount) break;
                maxV[c] = max(maxV[c], v[c]);
            }
        } else {
            // One step: each slot's ramped grey g, in its tint, weighted by its alpha a; the
            // alphas add up (clamped to 1). One white slot alone: colour g, alpha g * opacity.
            vec3 stepColor = vec3(0.0);                 // premultiplied
            float stepAlpha = 0.0;
            for (int c = 0; c < ${n}; c++) {
                if (c >= slotCount) break;
                float g = ramp(v[c]);
                if (g <= 0.0) continue;                      // nothing here (0 in a slot the ray is not in)
                float a = g * opacities[c] * opacity;
                // Corrected from the step taken to the slot's reference step.
                if (delta != stepLen[c]) a = 1.0 - pow(max(1.0 - a, 0.0), delta / stepLen[c]);
                stepColor += a * g * tints[c];
                stepAlpha += a;
            }
            color += (1.0 - alpha) * stepColor;
            alpha += (1.0 - alpha) * min(stepAlpha, 1.0);
            if (alpha > 0.95) break;
        }
    }

    if (!sampled) discard;                              // the ray met no visible volume
    if (mode == 0) {
        // Each slot's brightest sample through the ramp, in its tint, weighted by its own alpha
        // (as a ramp step), so no slot's look depends on the others'. One white slot: colour g,
        // alpha g * opacity.
        vec3 rgb = vec3(0.0); float a = 0.0;            // rgb premultiplied
        for (int c = 0; c < ${n}; c++) {
            if (c >= slotCount) break;
            float g = ramp(maxV[c]);
            float ac = g * opacities[c];
            rgb += tints[c] * g * ac;
            a += ac;
        }
        a = min(a, 1.0);
        outColor = vec4(min(rgb / max(a, 1e-6), 1.0), a * opacity);
    } else {
        if (alpha <= 0.0) discard;
        outColor = vec4(color / alpha, alpha);
    }
}
`;
}

/**
 * The URL of an asset's template (its `href` or its `mudm:range`). A template starting with '/' is a
 * server path and is used as it is; any other is relative to the dataset folder.
 */
function assetUrl(baseUrl, href) {
    return href.startsWith('/') ? href : baseUrl + href;
}

/** A copy of a bricks or shard asset with its templates, `href` and (when present) `mudm:range`, resolved by assetUrl. */
function resolveAsset(baseUrl, asset) {
    const out = { ...asset, href: assetUrl(baseUrl, asset.href) };
    if (typeof asset['mudm:range'] === 'string') out['mudm:range'] = assetUrl(baseUrl, asset['mudm:range']);
    return out;
}

/** A volume's title when its asset has none: the dataset folder, the one that holds `volume/`. */
function folderTitle(url) {
    const parts = url.split('/').filter(Boolean);
    const i = parts.indexOf('volume');
    if (i > 0) return parts[i - 1];
    return parts.length > 1 ? parts[parts.length - 2] : url;
}

/**
 * A volume's reference step in world units (the ramp's): its full-resolution index box's diagonal
 * carried to world, / STEPS. The diagonal is hypot(nx |a0|, ny |a1|, nz |a2|), with a0..a2 the
 * full-resolution affine's columns (one voxel step along each index axis); for the usual orthogonal
 * columns this is the box's true diagonal, also when the volume is oblique. Every level gives the
 * same step.
 */
function stepLength(layer) {
    const [nx, ny, nz] = layer.size;
    const affine = layer.affine;
    const column = i => new THREE.Vector3().setFromMatrixColumn(affine, i).length();
    return Math.hypot(nx * column(0), ny * column(1), nz * column(2)) / STEPS;
}

/**
 * A channel's sample step in world units: SAMPLE_VOXELS times the smallest voxel extent of the
 * level in its texture (the shortest column of affineOf(name)), so the march never skips a voxel
 * of what it draws; a finer level that lands makes the step finer.
 */
function sampleLength(layer, name) {
    const affine = layer.affineOf(name);
    const column = i => new THREE.Vector3().setFromMatrixColumn(affine, i).length();
    return SAMPLE_VOXELS * Math.min(column(0), column(1), column(2));
}

/**
 * The 3x3x3 maximum of a cell grid's maxima (x fastest, then y, then d): a cell next to one that
 * shows is kept, so a trilinear read at a kept cell's edge is never skipped.
 */
function dilate(max, [gx, gy, gd]) {
    const out = new Uint8Array(max.length);
    for (let d = 0; d < gd; d++) {
        for (let y = 0; y < gy; y++) {
            for (let x = 0; x < gx; x++) {
                let m = 0;
                for (let dz = Math.max(0, d - 1); dz <= Math.min(gd - 1, d + 1); dz++) {
                    for (let dy = Math.max(0, y - 1); dy <= Math.min(gy - 1, y + 1); dy++) {
                        for (let dx = Math.max(0, x - 1); dx <= Math.min(gx - 1, x + 1); dx++) {
                            m = Math.max(m, max[(dz * gy + dy) * gx + dx]);
                        }
                    }
                }
                out[(d * gy + y) * gx + x] = m;
            }
        }
    }
    return out;
}

/** A nearest-filtered R8 3D texture of `data` (x fastest, then y, then z), the occupancy atlas. */
function atlasTexture(data, width, height, depth) {
    const texture = new THREE.Data3DTexture(data, width, height, depth);
    texture.format = THREE.RedFormat;
    texture.type = THREE.UnsignedByteType;
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.unpackAlignment = 1;
    texture.needsUpdate = true;
    return texture;
}

/** A render target of width x height with a 24-bit depth texture (nearest-filtered): `existing` resized when its size differs, else a new one. */
function depthTarget(existing, width, height) {
    if (!existing) {
        return new THREE.WebGLRenderTarget(width, height, {
            depthTexture: new THREE.DepthTexture(width, height),   // 24-bit, the drawing buffer's own precision
            depthBuffer: true,
            stencilBuffer: false,
            generateMipmaps: false,
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
        });
    }
    if (existing.width !== width || existing.height !== height) existing.setSize(width, height);   // the depth texture takes the target's size when next set up
    return existing;
}

export class VolumeSet {
    /**
     * @param {THREE.Scene} scene
     * @param {{maxSlots?: number, levelBudgetBytes?: number, max3DTextureSize?: number}} [options] -
     *   maxSlots: the most visible (volume, channel) slots, the renderer's fragment texture-unit count
     *   (renderer.capabilities.maxTextures) less the three the atlas and the two pre-pass depth textures
     *   take, default eight; levelBudgetBytes: the most voxels (bytes)
     *   one channel's level may hold, default 128 MiB; max3DTextureSize: the GPU's largest 3D texture
     *   axis (the context's MAX_3D_TEXTURE_SIZE), default 2048
     */
    constructor(scene, { maxSlots = DEFAULT_MAX_SLOTS, levelBudgetBytes = 134217728, max3DTextureSize = 2048 } = {}) {
        this.scene = scene;
        /** The most visible slots; read-only: the shader and its uniform arrays are built from it once. */
        this.maxSlots = Math.max(1, Math.floor(maxSlots));
        /** The level choice's limits, handed to every layer at load (VolumeLayer's chooseZoom). */
        this.levelBudgetBytes = levelBudgetBytes;
        this.max3DTextureSize = max3DTextureSize;
        /** Called after the set repacks for a layer's change (a finer level landed, bricks were refilled, a tint or opacity); main.js repaints. */
        this.onChange = null;
        this._entries = [];   // the loaded volumes, in asset order: [{title, layer}]
        this._layers = [];    // every layer of the latest load, loaded or still loading
        this._slots = [];     // the visible (layer, channel name) pairs, in the order switched on: [{layer, name}]
        this._token = 0;      // bumped by dispose(): a load that finds it changed drops its result
        this._mesh = null;    // the one box over the union of the loaded volumes; null when none is loaded
        this._front = null;   // the second box mesh, the front segment of a split march (same geometry); null with _mesh

        // Display state, the shader's; kept across datasets.
        this.mode = 'mip';
        this.ramp = [0.1, 1.0];
        this.opacity = 1.0;

        /** The occupancy atlas (see the header), rebuilt by _packOccupancy; one empty texel until a slot shows. */
        this._occ = atlasTexture(new Uint8Array([0]), 1, 1, 1);
        /** Empty-space skipping on (setEmptySkipping); _applySkip decides what the shader gets. */
        this.skipEmpty = true;
        this._occHist = new Uint32Array(256);   // the shown cells' maxima (_packOccupancy), for _applySkip
        this._occCells = 0;
        /** The depth pre-pass on (setDepthOcclusion): rays end at the opaque meshes' surfaces. */
        this.depthOcclusion = true;
        this._depthTarget = null;   // the first pre-pass's render target (the opaque depth), the drawing buffer's size; made on first use, freed with the mesh
        this._meshTarget = null;    // the second's (the nearest mesh surface), the same
        this._depthMaterial = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide, colorWrite: false });   // the pre-passes' override material: depth only
        this._uniforms = {
            volumes: { value: new Array(this.maxSlots).fill(null) },
            toIndex: { value: Array.from({ length: this.maxSlots }, () => new THREE.Matrix4()) },
            dims: { value: Array.from({ length: this.maxSlots }, () => new THREE.Vector3(1, 1, 1)) },
            stepLen: { value: new Array(this.maxSlots).fill(1) },
            sampleLen: { value: new Array(this.maxSlots).fill(1) },
            tints: { value: Array.from({ length: this.maxSlots }, () => new THREE.Vector3()) },
            opacities: { value: new Array(this.maxSlots).fill(0) },
            slotCount: { value: 0 },
            mode: { value: MODES[this.mode] },
            lo: { value: this.ramp[0] },
            hi: { value: this.ramp[1] },
            opacity: { value: this.opacity },
            clip: { value: new THREE.Vector4() },
            clipEnabled: { value: false },
            coarse: { value: false },
            occ: { value: this._occ },
            occOffset: { value: new Array(this.maxSlots).fill(0) },
            occCell: { value: Array.from({ length: this.maxSlots }, () => new THREE.Vector3(1, 1, 1)) },
            skipEmpty: { value: true },
            sceneDepth: { value: null },
            depthNear: { value: 1 },
            depthFar: { value: 1 },
            viewDir: { value: new THREE.Vector3(0, 0, -1) },
            occlude: { value: false },
            meshDepth: { value: null },
            split: { value: false },
        };
        // Two materials over the same uniforms, one per segment of a split march (the SEGMENT define; see
        // the header), kept for the set's lifetime: they hold the display state across datasets.
        const material = segment => {
            const m = new THREE.ShaderMaterial({
                glslVersion: THREE.GLSL3,
                uniforms: this._uniforms,
                defines: { SEGMENT: segment },
                vertexShader: VERTEX_SHADER,
                fragmentShader: fragmentShader(this.maxSlots),
                side: THREE.BackSide,
                transparent: true,
            });
            m.depthWrite = false;
            // The box's own depth test is off: the pre-pass (_renderDepth) is the only occlusion. With it on, an
            // opaque mesh in front of a far face dropped the whole ray, the tissue in front of the mesh included.
            m.depthTest = false;
            return m;
        };
        this._material = material(0);
        this._materialFront = material(1);
    }

    /**
     * Hand the slots whose texture is in to the shader, in slot order (called whenever a slot, a
     * texture, a tint or an opacity changes): the texture, the world -> index matrix and dims of the
     * level in that texture (the inverse of affineOf, dimsOf), the volume's reference step and the
     * channel's sample step, the channel's tint and opacity. Unused entries get the first slot's
     * texture (every sampler stays bound), the identity, dims 1, steps 1 and opacity 0; the shader
     * reads only slots below slotCount. Nothing to draw hides the mesh.
     */
    _pack() {
        const u = this._uniforms;
        const shown = this._slots.filter(s => s.layer.texture(s.name));
        const first = shown.length ? shown[0].layer.texture(shown[0].name) : null;
        for (let i = 0; i < this.maxSlots; i++) {
            const s = shown[i];
            const ch = s ? s.layer.channels.find(c => c.name === s.name) : null;
            if (ch) {
                u.volumes.value[i] = s.layer.texture(s.name);
                u.toIndex.value[i].copy(s.layer.affineOf(s.name)).invert();
                u.dims.value[i].fromArray(s.layer.dimsOf(s.name));
                u.stepLen.value[i] = stepLength(s.layer);
                u.sampleLen.value[i] = sampleLength(s.layer, s.name);
                u.tints.value[i].fromArray(ch.tint);
                u.opacities.value[i] = ch.opacity;
            } else {
                u.volumes.value[i] = first;
                u.toIndex.value[i].identity();
                u.dims.value[i].set(1, 1, 1);
                u.stepLen.value[i] = 1;
                u.sampleLen.value[i] = 1;
                u.tints.value[i].set(0, 0, 0);
                u.opacities.value[i] = 0;
            }
        }
        u.slotCount.value = Math.min(shown.length, this.maxSlots);
        if (this._mesh) this._mesh.visible = u.slotCount.value > 0;
        if (this._front) this._front.visible = u.slotCount.value > 0;
        this._packOccupancy(shown.slice(0, u.slotCount.value));
    }

    /**
     * Rebuild the occupancy atlas for the shown slots: each one's cell grid (occupancyOf, dilated; a
     * one-cell grid of 255, never skipped, for a slot without one), stacked along z, and the per-slot
     * offset and cell uniforms. The atlas is small (a texel per cell) and is rebuilt whenever the
     * slots repack; the layers cache their grids.
     */
    _packOccupancy(shown) {
        const u = this._uniforms;
        const grids = shown.map(s => {
            const occ = s.layer.occupancyOf(s.name);
            return occ
                ? { grid: occ.grid, cell: occ.cell, max: dilate(occ.max, occ.grid) }
                : { grid: [1, 1, 1], cell: s.layer.dimsOf(s.name) ?? [1, 1, 1], max: new Uint8Array([255]) };
        });
        const width = Math.max(1, ...grids.map(g => g.grid[0]));
        const height = Math.max(1, ...grids.map(g => g.grid[1]));
        const depth = Math.max(1, grids.reduce((n, g) => n + g.grid[2], 0));
        const data = new Uint8Array(width * height * depth);
        let offset = 0;
        for (let i = 0; i < this.maxSlots; i++) {
            const g = grids[i];
            if (g) {
                const [gx, gy, gd] = g.grid;
                for (let d = 0; d < gd; d++) {
                    for (let y = 0; y < gy; y++) {
                        for (let x = 0; x < gx; x++) data[((offset + d) * height + y) * width + x] = g.max[(d * gy + y) * gx + x];
                    }
                }
                u.occOffset.value[i] = offset;
                u.occCell.value[i].fromArray(g.cell);
                offset += gd;
            } else {
                u.occOffset.value[i] = 0;
                u.occCell.value[i].set(1, 1, 1);
            }
        }
        this._occ?.dispose();
        this._occ = atlasTexture(data, width, height, depth);
        u.occ.value = this._occ;
        // The histogram of the shown cells' maxima (padding left out), for _applySkip.
        const hist = new Uint32Array(256);
        let cells = 0;
        for (const g of grids) {
            for (let i = 0; i < g.max.length; i++) hist[g.max[i]]++;
            cells += g.max.length;
        }
        this._occHist = hist;
        this._occCells = cells;
        this._applySkip();
    }

    /**
     * Hand the shader its skipping flag: the setting, and in ramp mode only while at least SKIP_SHARE
     * of the shown cells lie at or below the ramp low (their maxima, as bytes, at most floor(low * 255)).
     */
    _applySkip() {
        let on = this.skipEmpty;
        if (on && this.mode === 'ramp' && this._occCells > 0) {
            const top = Math.min(255, Math.floor(this.ramp[0] * 255));
            let empty = 0;
            for (let v = 0; v <= top; v++) empty += this._occHist[v];
            on = empty / this._occCells >= SKIP_SHARE;
        }
        this._uniforms.skipEmpty.value = on;
    }

    /**
     * Load every volume concurrently, replacing the volumes shown before: the bricks assets grouped
     * by `mudm:volume` in first-seen order (no key: the descriptor's own volume), one layer per
     * group. A volume's title is the descriptor's `name` for its own volume and the group's first
     * asset's `title` otherwise, else the dataset folder of that asset. Resolves once each volume
     * has loaded or failed (a failed volume is logged and left out); rejects only for a dataset that
     * lists the flat volume sidecar and no bricks (`legacy`), with a message naming the fix.
     * @param {string} baseUrl - the dataset folder URL, e.g. '/tiles/<id>/'
     * @param {Array<object>} assets - the descriptor's bricks assets, in order (TileManager.volumeAssets)
     * @param {object|null} [descriptor] - the descriptor: its `multiscale` and `name`
     * @param {{legacy?: boolean}} [flags] - legacy: the descriptor lists a `role: "volume"` asset (TileManager.volumeLegacy)
     */
    async load(baseUrl, assets, descriptor = null, { legacy = false } = {}) {
        this.dispose();
        const token = this._token;
        if (legacy && !(assets?.length > 0)) {
            throw new Error('the dataset uses the flat volume sidecar; re-import it with the tiled writer');
        }
        const groups = new Map();   // mudm:volume key (null: the descriptor's own) -> its assets, in order
        for (const asset of assets ?? []) {
            const key = asset['mudm:volume'] ?? null;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(asset);
        }
        const limits = { levelBudgetBytes: this.levelBudgetBytes, max3DTextureSize: this.max3DTextureSize };
        const loaded = await Promise.all([...groups].map(async ([key, members], index) => {
            const layer = new VolumeLayer();
            layer.setSkipBelow(this._floor());   // before any fetch: the bricks that cannot show are skipped
            layer.onChange = () => {   // a tint or opacity changed, a finer level landed or bricks were refilled
                this._pack();
                this.onChange?.();
            };
            this._layers.push(layer);   // before the first await: a dispose() meanwhile reaches it
            try {
                const first = members[0];
                const url = assetUrl(baseUrl, first.href);
                const matrix = first.multiscale?.transformationMatrix ?? descriptor?.multiscale?.transformationMatrix;
                if (!matrix) throw new Error('the volume has no transformationMatrix, neither its own nor the descriptor\'s');
                // The layer resolves its templates against its base: with the page's URL as the base, a
                // server path or baseUrl + template stays as it is. Only the first volume fetches a
                // channel now (on, in white); the others start with every channel off.
                const options = { eager: index === 0, paletteOffset: index };
                await layer.load(location.href, members.map(a => resolveAsset(baseUrl, a)), matrix, { ...options, ...limits });
                if (token !== this._token || !layer.size) return null;   // disposed or replaced meanwhile
                this._rebuild();     // the union box grew
                this._adopt(layer);  // its channel that starts on takes a slot
                const title = key === null ? descriptor?.name : first.title;
                return { title: title || folderTitle(url), layer };
            } catch (err) {
                layer.dispose();
                if (token === this._token) console.error('[VolumeSet] a volume failed to load and is left out:', err);
                return null;
            }
        }));
        if (token !== this._token) return;   // disposed or replaced meanwhile; dispose() freed the layers
        this._entries = loaded.filter(Boolean);
        this._layers = this._entries.map(e => e.layer);
        // The first asset failed: the first volume that did load shows its first channel instead
        // (fetched now; awaited, so the caller's render comes after it).
        const first = this._entries[0]?.layer;
        if (first && !first.channels.some(c => c.visible)) {
            try {
                await this.setChannelVisible(first, first.channels[0].name, true);
            } catch (err) {
                console.error('[VolumeSet] the first channel failed to load:', err);
            }
        }
    }

    /** The loaded volumes in group order: [{title, layer}]. */
    get layers() {
        return this._entries.map(({ title, layer }) => ({ title, layer }));
    }

    /** The visible (layer, channel name) pairs, in slot order (copies): [{layer, name}]. */
    get slots() {
        return this._slots.map(({ layer, name }) => ({ layer, name }));
    }

    /** World-space union of the loaded volumes' boxes, or null when none is loaded. */
    get box3() {
        let box = null;
        for (const { layer } of this._entries) {
            const b = layer.box3;   // a copy
            if (b) box = box ? box.union(b) : b;
        }
        return box;
    }

    /**
     * Show or hide one channel (by its asset's `channel`) of one loaded volume. The first enable
     * fetches the channel's zoom 0 (its chosen level follows in the background); later ones reuse
     * its texture. A channel switched on takes
     * the next slot. Resolves true when done, false when refused: a layer or name not in the set,
     * one more than maxSlots visible channels in the scene, a channel switched off again while it
     * loaded, or a dataset replaced meanwhile. A failed fetch rejects and leaves the channel off.
     * @param {VolumeLayer} layer
     * @param {string} name
     * @param {boolean} on
     * @returns {Promise<boolean>}
     */
    async setChannelVisible(layer, name, on) {
        if (!this._layers.includes(layer) || !layer.channels.some(c => c.name === name)) return false;
        if (!on) {
            this._drop(layer, name);
            return true;
        }
        if (this._slotOf(layer, name) < 0) {
            if (this._slots.length >= this.maxSlots) return false;
            this._slots.push({ layer, name });   // counts against maxSlots while it loads; drawn once its texture is in
            layer.markVisible(name, true);
        }
        const token = this._token;
        try {
            await layer.loadTexture(name);
        } catch (err) {
            if (token === this._token) this._drop(layer, name);
            throw err;
        }
        if (token !== this._token) return false;   // disposed or replaced meanwhile
        this._pack();
        return this._slotOf(layer, name) >= 0;     // false: switched off again while it loaded
    }

    /** @param {THREE.Plane|null} plane - world space; samples with dot(p, normal) + constant < 0 are skipped. null draws whole volumes. */
    setClipPlane(plane) {
        this._uniforms.clipEnabled.value = !!plane;
        if (plane) this._uniforms.clip.value.set(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant);
    }

    /**
     * Coarse stepping while the camera moves (the reference steps, a few voxels, instead of the sample
     * steps), for a fluid orbit; main.js switches it on at the controls' start and off, with one more
     * render, once the motion and its damping have settled. The ramp look is unchanged either way.
     * @param {boolean} on
     */
    setCoarse(on) {
        this.coarse = !!on;
        this._uniforms.coarse.value = this.coarse;
    }

    /**
     * Empty-space skipping (on by default): samples whose every slot's cell holds nothing above the ramp
     * low are not taken and the ray jumps past those cells. Off, the march samples every step; the
     * picture is the same up to the sampling phase (such cells draw nothing), only the cost differs.
     * @param {boolean} on
     */
    setEmptySkipping(on) {
        this.skipEmpty = !!on;
        this._applySkip();
    }

    /**
     * The depth pre-pass (on by default): each ray ends at the opaque mesh in front of it, so meshes sit
     * in the volume. Off, the box is drawn over everything as if the scene held no meshes, for checks.
     * @param {boolean} on
     */
    setDepthOcclusion(on) {
        this.depthOcclusion = !!on;
        if (!this.depthOcclusion) this._uniforms.occlude.value = this._uniforms.split.value = false;
    }

    /** The finest zoom among the loaded volumes (their assets' max_zoom); 0 with none. */
    get maxZoom() {
        return this._layers.reduce((m, layer) => Math.max(m, layer.maxZoom), 0);
    }

    /** The zoom the volumes show (the largest among them; each is clamped to its own max_zoom); 0 with none. */
    get zoom() {
        return this._layers.reduce((m, layer) => Math.max(m, layer.zoom), 0);
    }

    /**
     * Show another level of every loaded volume (VolumeLayer.setZoom, each clamped to its own
     * max_zoom): a check control, the panel's "Raster zoom". The textures land in the background
     * and repack the slots as a finer level does.
     * @param {number} zoom
     */
    setZoom(zoom) {
        for (const layer of this._layers) layer.setZoom(zoom);
    }

    /** @param {'mip'|'ramp'} mode - maximum intensity, or front-to-back compositing through the ramp */
    setMode(mode) {
        if (!Object.hasOwn(MODES, mode)) return;
        this.mode = mode;
        this._uniforms.mode.value = MODES[mode];
        this._applySkip();
    }

    /** Ramp low and high, 0..1 of the stored range: values up to low are transparent, values from high on are the channel's colour at its opacity. */
    setRamp(lo, hi) {
        this.ramp = [lo, hi];
        this._uniforms.lo.value = lo;
        this._uniforms.hi.value = hi;
        this._applyFloor();
        this._applySkip();
    }

    /** @param {number} o - 0..1, a multiplier on every channel's opacity */
    setOpacity(o) {
        this.opacity = o;
        this._uniforms.opacity.value = o;
    }

    /** Remove every volume (loaded or still loading), its textures and the mesh. The set can load again. */
    dispose() {
        this._token++;
        for (const layer of this._layers) layer.dispose();
        this._layers = [];
        this._entries = [];
        this._slots = [];
        this._pack();          // the shader lets go of the freed textures
        this._removeMesh();
    }

    // --- Internals ---

    _slotOf(layer, name) {
        return this._slots.findIndex(s => s.layer === layer && s.name === name);
    }

    /**
     * The layers' fetch threshold (VolumeLayer.skipBelow, uint8) for the current ramp: the least value
     * above the ramp's low, since values at or below it draw nothing in either mode (both pass a
     * sample, or a ray's brightest sample, through ramp()); 256 when the low is 1.
     */
    _floor() {
        return Math.floor(this.ramp[0] * 255) + 1;
    }

    /** Hand the threshold to every layer of the latest load, loaded or still loading (a lowered one refills). */
    _applyFloor() {
        for (const layer of this._layers) layer.setSkipBelow(this._floor());
    }

    /** A newly loaded layer's channels that start on (an eager load's first) take slots while there is room. */
    _adopt(layer) {
        for (const c of layer.channels) {
            if (!c.visible) continue;
            if (this._slots.length < this.maxSlots) this._slots.push({ layer, name: c.name });
            else layer.markVisible(c.name, false);
        }
        this._pack();
    }

    /** Switch a channel off: free its slot (the later ones move up) and clear the layer's flag. */
    _drop(layer, name) {
        const i = this._slotOf(layer, name);
        if (i >= 0) this._slots.splice(i, 1);
        layer.markVisible(name, false);
        this._pack();
    }

    /**
     * The pre-passes, run by the first box mesh's onBeforeRender: the scene drawn once more without the
     * boxes, with one MeshDepthMaterial as its override material (no lit material is set up), into
     * render targets of the drawing buffer's size (made on first use, resized with the buffer) whose
     * depth textures the shader reads at each fragment's pixel. The first takes the opaque meshes' depth
     * (the half-transparent ones hidden for it), while some visible object writes depth; the second the
     * nearest surface of any mesh, while a half-transparent mesh (transparent, no depth writes) is
     * visible. Any other visible object that writes no depth of its own (the slice plane's grid) is
     * hidden for both, since the override material would write its depth. With neither pass needed (a
     * volume alone, every mesh hidden) there is no pass and no framebuffer switch in the middle of the
     * frame. The camera's near, far and forward direction carry a depth back
     * to a ray parameter. The renderer's state the nested renders touch is saved and put back (the
     * override material, the render target and autoClear; three's own clear forces the depth mask),
     * the way three's Reflector renders inside onBeforeRender.
     */
    _renderDepth(renderer, scene, camera) {
        const u = this._uniforms;
        const mesh = this._mesh;
        const front = this._front;
        let occluders = false;
        const transparents = [];   // the visible half-transparent meshes: hidden for the first pass, drawn in the second
        const silent = [];         // other visible objects that write no depth of their own: hidden for both passes
        if (this.depthOcclusion) {
            scene.traverseVisible(o => {
                if (o === mesh || o === front || !o.material) return;
                if (o.material.depthWrite !== false) occluders = true;   // an array of materials counts as one
                else if (o.material.transparent && o.isMesh) transparents.push(o);
                else silent.push(o);
            });
        }
        const split = transparents.length > 0;
        if (!occluders && !split) {
            u.occlude.value = false;
            u.split.value = false;
            return;
        }
        const size = renderer.getDrawingBufferSize(_size);
        const width = Math.max(1, size.x);
        const height = Math.max(1, size.y);
        if (occluders) this._depthTarget = depthTarget(this._depthTarget, width, height);
        if (split) this._meshTarget = depthTarget(this._meshTarget, width, height);
        const override = scene.overrideMaterial;
        const target = renderer.getRenderTarget();
        const autoClear = renderer.autoClear;
        const visible = mesh.visible;
        const visibleFront = front.visible;
        mesh.visible = false;
        front.visible = false;
        for (const o of silent) o.visible = false;
        try {
            scene.overrideMaterial = this._depthMaterial;
            renderer.autoClear = true;
            if (occluders) {
                for (const o of transparents) o.visible = false;
                renderer.setRenderTarget(this._depthTarget);
                renderer.render(scene, camera);
                for (const o of transparents) o.visible = true;
            }
            if (split) {
                renderer.setRenderTarget(this._meshTarget);
                renderer.render(scene, camera);
            }
        } finally {
            scene.overrideMaterial = override;
            renderer.autoClear = autoClear;
            renderer.setRenderTarget(target);
            mesh.visible = visible;
            front.visible = visibleFront;
            for (const o of transparents) o.visible = true;
            for (const o of silent) o.visible = true;
        }
        u.sceneDepth.value = occluders ? this._depthTarget.depthTexture : null;
        u.meshDepth.value = split ? this._meshTarget.depthTexture : null;
        u.depthNear.value = camera.near;
        u.depthFar.value = camera.far;
        camera.getWorldDirection(u.viewDir.value);
        u.occlude.value = occluders;
        u.split.value = split;
    }

    /**
     * Fit the raster proxy to the union of the loaded volumes' world boxes: a new box geometry in
     * world coordinates (the old one disposed). No loaded volume removes the mesh.
     */
    _rebuild() {
        let box = null;
        for (const layer of this._layers) {
            const b = layer.box3;   // a copy; null while loading
            if (b) box = box ? box.union(b) : b;
        }
        if (!box) {
            this._removeMesh();
            return;
        }
        const size = box.getSize(new THREE.Vector3());
        const centre = box.getCenter(new THREE.Vector3());
        const geometry = new THREE.BoxGeometry(size.x, size.y, size.z);
        geometry.translate(centre.x, centre.y, centre.z);
        if (this._mesh) {
            this._mesh.geometry.dispose();   // shared with the front mesh
            this._mesh.geometry = geometry;
            this._front.geometry = geometry;
        } else {
            const mesh = new THREE.Mesh(geometry, this._material);
            mesh.matrixAutoUpdate = false;   // the identity: the vertices are world positions
            mesh.raycast = () => {};         // invisible to picking (InfoPanel, hover)
            mesh.renderOrder = 10;           // after the opaque meshes; the half-transparent ones come later (TileManager, 20)
            mesh.onBeforeRender = (renderer, scene, camera) => this._renderDepth(renderer, scene, camera);
            mesh.visible = this._uniforms.slotCount.value > 0;
            // The front segment of a split march, drawn after the half-transparent meshes; its shader draws
            // nothing without a split. Same geometry; the pre-passes are the first mesh's.
            const front = new THREE.Mesh(geometry, this._materialFront);
            front.matrixAutoUpdate = false;
            front.raycast = () => {};
            front.renderOrder = FRONT_RENDER_ORDER;
            front.visible = mesh.visible;
            this._mesh = mesh;
            this._front = front;
            this.scene.add(mesh);
            this.scene.add(front);
        }
    }

    _removeMesh() {
        if (!this._mesh) return;
        this.scene.remove(this._mesh);
        this.scene.remove(this._front);
        this._mesh.geometry.dispose();   // shared with the front mesh
        this._mesh = null;
        this._front = null;
        this._depthTarget?.dispose();    // the depth textures go with them
        this._depthTarget = null;
        this._meshTarget?.dispose();
        this._meshTarget = null;
        this._uniforms.sceneDepth.value = null;
        this._uniforms.meshDepth.value = null;
        this._uniforms.occlude.value = false;
        this._uniforms.split.value = false;
    }
}
