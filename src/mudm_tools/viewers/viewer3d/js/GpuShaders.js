// WGSL sources of the WebGPU renderer (GpuRenderer.js). No imports.
//
// Bindings shared by every tile pipeline:
//   group 0: binding 0 = View uniform (rewritten before each view's submit), binding 1 = feature state
//            (one u32 per feature id: r | g << 8 | b << 16 | flags << 24, sRGB bytes; see GpuFeatureTable.js)
//   group 1: binding 0 = the page's slot table (32 bytes per slot, layout of GpuTileWorker.js)
// Vertex inputs: q16 pages read uint16x4 (xyz quantized position, w = slot); f32 pages read float32x3 plus a
// uint32 slot. Smooth shading adds the page's normals as a second vertex buffer (snorm8x4, location 2). A
// vertex sits at position * scale + offset, relative to the dataset origin; viewProj includes the origin shift.
//
// Entry points:
//   vsQ16 / vsF32 + fsMesh       triangles, flat shading (normal from screen-space derivatives)
//   vsQ16Smooth / vsF32Smooth + fsMeshSmooth   triangles lit with the interpolated vertex normal
//   vsQ16 / vsF32 + fsUnlit      lines and points of the tiles: the feature colour, no lighting
//   vsPickQ16 / vsPickF32 + fsPick   the pick pass: feature id + 1 into an r32uint target (0 = no feature; an
//                                unset id, 0xFFFFFFFF, wraps to 0)
//   vsFrameLine + fsFrameLine    the frame's own lines (xyz relative to the origin, rgba per vertex); group 0 only
//   vsQuad + fsQuad              the frame's poster quads (xyz relative to the origin, texture coordinates); group 1
//                                holds the poster's sampler (binding 1) and texture (binding 2), apart from binding 0,
//                                the tile pages' slot table, which the quad pipeline never binds
// Every tile fragment shader (colour and pick) discards the fragments on the cut-away side of the slice plane,
// read from the same View uniform at the same position relative to the origin, so colour and pick agree.
// The frame's own lines and quads are never clipped.

/** Byte size of the View uniform buffer (the struct uses the first 96 bytes). */
export const VIEW_UNIFORM_BYTES = 256;

/** View.slice when no plane cuts: dot(0, p) + 1 >= 0 keeps every fragment. */
export const SLICE_OFF = [0, 0, 0, 1];

export const MESH_WGSL = /* wgsl */ `
struct View {
    viewProj: mat4x4f,
    opacity: f32,
    // Slice plane (nx, ny, nz, d): a fragment at p (relative to the origin) is kept when dot(n, p) + d >= 0.
    // (0, 0, 0, 1) when no plane cuts.
    slice: vec4f,
};

struct Slot {
    scale: vec3f,
    gid: u32,
    offset: vec3f,
    pad: u32,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> featureState: array<u32>;
@group(1) @binding(0) var<storage, read> slots: array<Slot>;

const HIGHLIGHT_BIT: u32 = 0x01000000u;
// The old viewer's lights, world space: ambient 0.6, directional 0.8 from normalize(1, -0.5, 1),
// directional 0.3 from normalize(-1, 0.5, -0.5).
const L1 = vec3f(0.6666667, -0.3333333, 0.6666667);
const L2 = vec3f(-0.8164966, 0.4082483, -0.4082483);
// Diffuse factor of the old viewer's material: (1 - metalness 0.1) / pi (three's Lambert term divides by pi).
const DIFFUSE = 0.2864789;

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) rel: vec3f,                          // position relative to the dataset origin
    @location(1) @interpolate(flat) albedo: vec3f,    // linear colour of the feature
};

struct VsOutSmooth {
    @builtin(position) clip: vec4f,
    @location(0) rel: vec3f,
    @location(1) @interpolate(flat) albedo: vec3f,
    @location(2) normal: vec3f,                       // world-space vertex normal, interpolated
};

fn srgbToLinear(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}

fn linearToSrgb(c: vec3f) -> vec3f {
    let x = clamp(c, vec3f(0.0), vec3f(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3f(0.0031308));
}

// True on the cut-away side of the slice plane.
fn sliced(rel: vec3f) -> bool {
    return dot(view.slice.xyz, rel) + view.slice.w < 0.0;
}

// Linear colour of a feature; a highlighted feature is mixed half-way to white.
fn albedoOf(gid: u32) -> vec3f {
    let s = featureState[gid];
    let srgb = vec3f(f32(s & 0xffu), f32((s >> 8u) & 0xffu), f32((s >> 16u) & 0xffu)) / 255.0;
    var c = srgbToLinear(srgb);
    if ((s & HIGHLIGHT_BIT) != 0u) {
        c = mix(c, vec3f(1.0), 0.5);
    }
    return c;
}

fn place(local: vec3f, slotIndex: u32) -> VsOut {
    let slot = slots[slotIndex];
    let p = local * slot.scale + slot.offset;
    var out: VsOut;
    out.clip = view.viewProj * vec4f(p, 1.0);
    out.rel = p;
    out.albedo = albedoOf(slot.gid);
    return out;
}

fn withNormal(o: VsOut, normal: vec4f) -> VsOutSmooth {
    var out: VsOutSmooth;
    out.clip = o.clip;
    out.rel = o.rel;
    out.albedo = o.albedo;
    out.normal = normal.xyz;
    return out;
}

// Flat normal from screen-space derivatives. Framebuffer y points down, so cross(dpdy, dpdx) always points
// towards the camera, whatever the triangle's winding (the material is double-sided).
fn flatNormal(rel: vec3f) -> vec3f {
    let c = cross(dpdy(rel), dpdx(rel));
    let len = length(c);
    return select(vec3f(0.0, 0.0, 1.0), c / len, len > 0.0);
}

fn shade(albedo: vec3f, n: vec3f) -> vec4f {
    let light = DIFFUSE * (0.6 + 0.8 * max(dot(n, L1), 0.0) + 0.3 * max(dot(n, L2), 0.0));
    return vec4f(linearToSrgb(albedo * light), view.opacity);
}

@vertex
fn vsQ16(@location(0) pos: vec4u) -> VsOut {
    return place(vec3f(pos.xyz), pos.w);
}

@vertex
fn vsF32(@location(0) pos: vec3f, @location(1) slot: u32) -> VsOut {
    return place(pos, slot);
}

@vertex
fn vsQ16Smooth(@location(0) pos: vec4u, @location(2) normal: vec4f) -> VsOutSmooth {
    return withNormal(place(vec3f(pos.xyz), pos.w), normal);
}

@vertex
fn vsF32Smooth(@location(0) pos: vec3f, @location(1) slot: u32, @location(2) normal: vec4f) -> VsOutSmooth {
    return withNormal(place(pos, slot), normal);
}

@fragment
fn fsMesh(in: VsOut) -> @location(0) vec4f {
    let n = flatNormal(in.rel);   // derivatives before the discard: they need every fragment of the quad
    if (sliced(in.rel)) {
        discard;
    }
    return shade(in.albedo, n);
}

// Interpolated normal, turned towards the viewer on back faces (as the old viewer's double-sided material
// does); a vertex without a normal (only degenerate triangles around it) falls back to the flat normal.
@fragment
fn fsMeshSmooth(frag: VsOutSmooth, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let fallback = flatNormal(frag.rel);
    if (sliced(frag.rel)) {
        discard;
    }
    let len = length(frag.normal);
    var n = select(fallback, frag.normal / len, len > 1e-3);
    if (len > 1e-3 && !front) {
        n = -n;
    }
    return shade(frag.albedo, n);
}

@fragment
fn fsUnlit(frag: VsOut) -> @location(0) vec4f {
    if (sliced(frag.rel)) {
        discard;
    }
    return vec4f(linearToSrgb(frag.albedo), 1.0);   // lines and points stay opaque whatever the opacity
}

// ----- Pick pass: feature id + 1 per fragment, no lighting -----

struct PickOut {
    @builtin(position) clip: vec4f,
    @location(0) rel: vec3f,                          // position relative to the dataset origin
    @location(1) @interpolate(flat) pickId: u32,      // feature id + 1; 0 = no feature
};

fn placePick(pos: vec3f, slotIndex: u32) -> PickOut {
    let slot = slots[slotIndex];
    let p = pos * slot.scale + slot.offset;
    var out: PickOut;
    out.clip = view.viewProj * vec4f(p, 1.0);
    out.rel = p;
    out.pickId = slot.gid + 1u;
    return out;
}

@vertex
fn vsPickQ16(@location(0) pos: vec4u) -> PickOut {
    return placePick(vec3f(pos.xyz), pos.w);
}

@vertex
fn vsPickF32(@location(0) pos: vec3f, @location(1) slot: u32) -> PickOut {
    return placePick(pos, slot);
}

@fragment
fn fsPick(frag: PickOut) -> @location(0) u32 {
    if (sliced(frag.rel)) {
        discard;
    }
    return frag.pickId;
}

// ----- The frame's own lines (helper grid): colour per vertex, never clipped -----

struct FrameLineOut {
    @builtin(position) clip: vec4f,
    @location(0) color: vec4f,                        // sRGB and alpha, as given
};

@vertex
fn vsFrameLine(@location(0) pos: vec3f, @location(1) color: vec4f) -> FrameLineOut {
    var out: FrameLineOut;
    out.clip = view.viewProj * vec4f(pos, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fsFrameLine(frag: FrameLineOut) -> @location(0) vec4f {
    return frag.color;
}

// ----- The frame's poster quads (overview panels): an image on a world-space quad, unlit, opaque, never clipped -----

@group(1) @binding(1) var posterSampler: sampler;
@group(1) @binding(2) var posterTexture: texture_2d<f32>;   // rgba8unorm-srgb: sampled (and filtered) as linear

struct QuadOut {
    @builtin(position) clip: vec4f,
    @location(0) st: vec2f,                           // texture coordinates, t = 0 at the image's top row
};

@vertex
fn vsQuad(@location(0) pos: vec3f, @location(1) st: vec2f) -> QuadOut {
    var out: QuadOut;
    out.clip = view.viewProj * vec4f(pos, 1.0);
    out.st = st;
    return out;
}

// The image's own sRGB values on screen (three's basic material with an sRGB map, opaque: alpha is not used).
@fragment
fn fsQuad(frag: QuadOut) -> @location(0) vec4f {
    let c = textureSample(posterTexture, posterSampler, frag.st);
    return vec4f(linearToSrgb(c.rgb), 1.0);
}
`;
