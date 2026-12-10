/// Streaming 3D tile generator — processes features one at a time.
///
/// Memory model:
/// - During ingestion (add_feature): O(1 feature) — clip through octree, write fragments
/// - During encoding (generate_pbf3): O(all fragments) — read from disk, transform, encode
///
/// Architecture:
///   For each feature: clip through octree → write binary fragments to temp file
///   For each tile (rayon parallel): read fragments → transform → encode → write .pbf3
///
/// # API differences from StreamingTileGenerator2D (streaming2d.rs)
///
/// **Constructor**: 3D has additional params: `extent`, `extent_z`, `base_cells`, `num_buckets`.
/// Both share: `min_zoom`, `max_zoom`, `buffer`, `temp_dir`.
///
/// **generate_pbf3 vs generate_mvt**: 3D encodes PBF3/GLB/Neuroglancer formats with Z
/// coordinates and 3D geometry types (TIN, PolyhedralSurface). 2D encodes MVT (Mapbox
/// Vector Tiles) with XY-only geometry. Unifying signatures would require breaking changes.
///
/// **Precision**: 3D uses `extent` (default 4096) and `extent_z` for quantization.
/// 2D uses `extent` only. A future `precision` parameter could unify these.
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use rayon::prelude::*;
use ahash::AHashMap;

use crate::types::BBox3D;
use crate::feature_id::{checked_next_fid, FeatureId, MAX_FEATURE_ID};
use crate::fragment::{Fragment3D, Fragment3DWriter, Fragment3DReader};
use crate::encoder_pbf3;
use crate::encoder_glb::{self, GlbFeature};
use crate::tileset_json;
use crate::tile_transform;
use crate::obj_parser;
use crate::simplify;
use crate::error_log::{ErrorCollector, Severity};
use crate::streaming2d::{ClosedBy, ADD_AFTER_GENERATE};

// Geometry type constants matching protobuf GeomType.
const POINT3D: u8 = 1;
const LINESTRING3D: u8 = 2;
const POLYGON3D: u8 = 3;
const POLYHEDRALSURFACE: u8 = 4;
const TIN: u8 = 5;

/// Small epsilon for boundary points (matches Python octree._EPS).
const EPS: f64 = 1e-10;

/// Check if a triangle (given as indices into a positions array) is non-degenerate.
/// Returns false if indices are duplicate, altitude < 1% of longest edge
/// (sliver artifact), or longest edge exceeds `max_edge_sq` (oversized artifact
/// from QEM simplification at coarse zoom levels).
#[inline]
fn is_valid_triangle(positions: &[f32], tri: &[u32; 3], max_edge_sq: f32) -> bool {
    if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
        return false;
    }
    let p0 = &positions[(tri[0] as usize * 3)..][..3];
    let p1 = &positions[(tri[1] as usize * 3)..][..3];
    let p2 = &positions[(tri[2] as usize * 3)..][..3];
    let e0 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e1 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cx = e0[1] * e1[2] - e0[2] * e1[1];
    let cy = e0[2] * e1[0] - e0[0] * e1[2];
    let cz = e0[0] * e1[1] - e0[1] * e1[0];
    let area_sq = (cx * cx + cy * cy + cz * cz) as f64;
    let e2 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let longest_edge_sq = ((e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2]) as f64)
        .max((e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]) as f64)
        .max((e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]) as f64);
    // Reject oversized triangles (edge > threshold)
    if longest_edge_sq > max_edge_sq as f64 {
        return false;
    }
    // Reject slivers (altitude < 1% of longest edge)
    longest_edge_sq <= 0.0 || area_sq >= 1e-4 * longest_edge_sq * longest_edge_sq
}

/// Remove oversized triangles from an index buffer after QEM simplification.
/// Triangles with longest edge exceeding `max_edge_sq` are dropped in-place.
fn filter_oversized_triangles(positions: &[f32], indices: &mut Vec<u32>, max_edge_sq: f32) {
    let n_tris = indices.len() / 3;
    let mut write = 0usize;
    for t in 0..n_tris {
        let tri = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
        if is_valid_triangle(positions, &tri, max_edge_sq) {
            if write != t * 3 {
                indices[write] = tri[0];
                indices[write + 1] = tri[1];
                indices[write + 2] = tri[2];
            }
            write += 3;
        }
    }
    indices.truncate(write);
}

/// Compute max allowed edge² for a tile at a given zoom level (normalized [0,1]³ coords).
/// Threshold = (3 × tile diagonal)².
#[inline]
fn tile_max_edge_sq_normalized(base_cells: u32, zoom: u32) -> f32 {
    let cells = base_cells as f64 * (1u64 << zoom) as f64;
    let cell_size = 1.0 / cells;
    // 3× tile diagonal: 9 × 3 × cell_size²
    (27.0 * cell_size * cell_size) as f32
}

/// Compute max allowed edge² for a tile at a given zoom level (world coords).
/// Threshold = (3 × tile diagonal)².
#[inline]
fn tile_max_edge_sq_world(base_cells: u32, zoom: u32, dx: f64, dy: f64, dz: f64) -> f32 {
    let cells = base_cells as f64 * (1u64 << zoom) as f64;
    let cx = dx / cells;
    let cy = dy / cells;
    let cz = dz / cells;
    (9.0 * (cx * cx + cy * cy + cz * cz)) as f32
}

/// Unique generator ID counter for temp file naming.
static GENERATOR_ID: AtomicU32 = AtomicU32::new(0);

// ---------------------------------------------------------------------------
// Tag value type for dictionary-encoded properties
// ---------------------------------------------------------------------------

/// Tag value matching protobuf Value variants.
#[derive(Debug, Clone)]
pub(crate) enum TagValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

// ---------------------------------------------------------------------------
// Intermediate feature for pure-Rust octree clipping
// ---------------------------------------------------------------------------

/// Feature in normalized [0,1]³ space with bounding box for clip acceleration.
#[derive(Debug, Clone)]
struct ClipFeature {
    xy: Vec<f64>,
    z: Vec<f64>,
    ring_lengths: Vec<u32>,
    geom_type: u8,
    bbox: BBox3D,
}

fn compute_bbox_rs(xy: &[f64], z: &[f64]) -> BBox3D {
    let mut bb = BBox3D::empty();
    let n = z.len();
    for j in 0..n {
        bb.expand(xy[j * 2], xy[j * 2 + 1], z[j]);
    }
    bb
}

// ---------------------------------------------------------------------------
// Pre-simplify helpers: build indexed mesh, convert back to ClipFeature,
// and simplify-then-clip per zoom level
// ---------------------------------------------------------------------------

/// Convert OBJ vertices + faces to an indexed f32 mesh in [0,1]³ normalized coords.
///
/// Returns (positions, indices, bbox) where:
/// - positions: flat f32 [x,y,z, x,y,z, ...] in [0,1]³
/// - indices: flat u32 triangle indices [i0,i1,i2, ...]
/// - bbox: bounding box of the normalized positions
fn build_indexed_mesh(
    vertices: &[[f64; 3]],
    faces: &[[u32; 3]],
    xmin: f64, ymin: f64, zmin: f64,
    dx: f64, dy: f64, dz: f64,
) -> (Vec<f32>, Vec<u32>, BBox3D) {
    let mut positions = Vec::with_capacity(vertices.len() * 3);
    let mut bb = BBox3D::empty();

    for v in vertices {
        let px = ((v[0] - xmin) / dx) as f32;
        let py = ((v[1] - ymin) / dy) as f32;
        let pz = ((v[2] - zmin) / dz) as f32;
        positions.push(px);
        positions.push(py);
        positions.push(pz);
        bb.expand(px as f64, py as f64, pz as f64);
    }

    let mut indices = Vec::with_capacity(faces.len() * 3);
    for face in faces {
        indices.push(face[0]);
        indices.push(face[1]);
        indices.push(face[2]);
    }

    (positions, indices, bb)
}

/// Convert an indexed f32 mesh back to ring-based ClipFeature format.
///
/// Each triangle becomes a 4-vertex ring (v0, v1, v2, v0) with f64 coords,
/// matching the format expected by `octree_clip()`.
fn indexed_mesh_to_clip_feature(
    positions: &[f32],
    indices: &[u32],
    bbox: BBox3D,
) -> ClipFeature {
    let n_tris = indices.len() / 3;
    let n_verts_total = n_tris * 4; // 4 verts per ring (closed triangle)
    let mut xy = Vec::with_capacity(n_verts_total * 2);
    let mut z = Vec::with_capacity(n_verts_total);
    let ring_lengths = vec![4u32; n_tris];

    for tri in 0..n_tris {
        let i0 = indices[tri * 3] as usize;
        let i1 = indices[tri * 3 + 1] as usize;
        let i2 = indices[tri * 3 + 2] as usize;
        // 4 vertices: v0, v1, v2, v0 (closed ring)
        for &vi in &[i0, i1, i2, i0] {
            xy.push(positions[vi * 3] as f64);
            xy.push(positions[vi * 3 + 1] as f64);
            z.push(positions[vi * 3 + 2] as f64);
        }
    }

    ClipFeature { xy, z, ring_lengths, geom_type: TIN, bbox }
}

/// Pre-simplify a mesh and clip per zoom level using cascaded simplification.
///
/// Cascading: simplify full mesh → zoom max-1, then that result → zoom max-2, etc.
/// Each step starts from the previous (smaller) mesh, so QEM runs on progressively
/// fewer triangles. For a 10M-tri mesh with max_zoom=4:
///   zoom 4: 10M tris (full)
///   zoom 3: simplify 10M → 150K (expensive, but only once)
///   zoom 2: simplify 150K → 20K (fast)
///   zoom 1: simplify 20K → 2K (instant)
///   zoom 0: simplify 2K → 600 (instant)
fn simplify_and_clip_per_zoom(
    positions: &[f32],
    indices: &[u32],
    bbox: BBox3D,
    min_zoom: u32,
    max_zoom: u32,
    base_cells: u32,
    buffer: f64,
    do_simplify: bool,
) -> Vec<((u32, u32, u32, u32), ClipFeature)> {
    let mut result = Vec::new();
    let full_index_count = indices.len();

    // Start with full mesh, cascade downward
    let mut cur_pos = positions.to_vec();
    let mut cur_idx = indices.to_vec();

    for zoom in (min_zoom..=max_zoom).rev() {
        // do_simplify=false → full-detail mesh at EVERY zoom (just clipped), no LOD decimation.
        // Used for small datasets (e.g. HRA anatomy) where QEM facets smooth surfaces and the
        // size savings aren't needed; large sets (hemibrain) keep simplify=true for browsability.
        if do_simplify && zoom < max_zoom {
            // Cascade: simplify from current (already reduced) mesh
            let target_idx = simplify::compute_target_index_count(
                base_cells, zoom, max_zoom, full_index_count,
            );
            let target_tris = target_idx / 3;
            if target_tris == 0 {
                continue;
            }
            let (sp, mut si) = simplify::simplify_mesh(&cur_pos, &cur_idx, target_tris);
            if si.is_empty() {
                continue;
            }
            filter_oversized_triangles(&sp, &mut si, tile_max_edge_sq_normalized(base_cells, zoom));
            if si.is_empty() {
                continue;
            }
            cur_pos = sp;
            cur_idx = si;
        }

        let clip_feat = indexed_mesh_to_clip_feature(&cur_pos, &cur_idx, bbox);
        let mut clipped = octree_clip(&clip_feat, zoom, zoom, buffer);
        result.append(&mut clipped);
    }

    result
}

// ---------------------------------------------------------------------------
// Pure-Rust clip functions (matching clip3d.py / clip.rs logic)
// ---------------------------------------------------------------------------

/// Clip a list of features to [k1, k2) along axis (0=X, 1=Y, 2=Z).
fn clip_features(features: &[ClipFeature], k1: f64, k2: f64, axis: u8) -> Vec<ClipFeature> {
    let mut result = Vec::new();
    for feat in features {
        let (a_min, a_max) = match axis {
            0 => (feat.bbox.min_x, feat.bbox.max_x),
            1 => (feat.bbox.min_y, feat.bbox.max_y),
            _ => (feat.bbox.min_z, feat.bbox.max_z),
        };

        // Trivial reject — half-open interval [k1, k2)
        if a_min >= k2 || a_max < k1 {
            continue;
        }

        // Trivial accept — fully within [k1, k2)
        if a_min >= k1 && a_max < k2 {
            result.push(feat.clone());
            continue;
        }

        // Type-specific clipping
        match feat.geom_type {
            TIN | POLYHEDRALSURFACE => {
                if let Some(clipped) = clip_surface_rs(feat, k1, k2, axis) {
                    result.push(clipped);
                }
            }
            POINT3D => {
                result.extend(clip_points_rs(feat, k1, k2, axis));
            }
            LINESTRING3D => {
                result.extend(clip_line_rs(feat, k1, k2, axis));
            }
            POLYGON3D => {
                // Trivial accept (same as Python _clip_polygon)
                result.push(feat.clone());
            }
            _ => {}
        }
    }
    result
}

/// Clip TIN/PolyhedralSurface per-face — keep faces overlapping [k1, k2).
fn clip_surface_rs(feat: &ClipFeature, k1: f64, k2: f64, axis: u8) -> Option<ClipFeature> {
    let ring_lengths = if feat.ring_lengths.is_empty() {
        vec![feat.z.len() as u32]
    } else {
        feat.ring_lengths.clone()
    };

    let mut out_xy = Vec::new();
    let mut out_z = Vec::new();
    let mut out_rl = Vec::new();

    let mut offset = 0usize;
    for &rl in &ring_lengths {
        let rl = rl as usize;
        let mut f_min = f64::INFINITY;
        let mut f_max = f64::NEG_INFINITY;

        for j in 0..rl {
            let val = match axis {
                0 => feat.xy[(offset + j) * 2],
                1 => feat.xy[(offset + j) * 2 + 1],
                _ => feat.z[offset + j],
            };
            if val < f_min { f_min = val; }
            if val > f_max { f_max = val; }
        }

        if f_min >= k2 || f_max < k1 {
            offset += rl;
            continue;
        }

        out_xy.extend_from_slice(&feat.xy[offset * 2..(offset + rl) * 2]);
        out_z.extend_from_slice(&feat.z[offset..offset + rl]);
        out_rl.push(rl as u32);
        offset += rl;
    }

    if out_rl.is_empty() {
        return None;
    }

    let bbox = compute_bbox_rs(&out_xy, &out_z);
    Some(ClipFeature {
        xy: out_xy,
        z: out_z,
        ring_lengths: out_rl,
        geom_type: feat.geom_type,
        bbox,
    })
}

/// Clip LineString3D to [k1, k2) — returns zero or more line segments.
fn clip_line_rs(feat: &ClipFeature, k1: f64, k2: f64, axis: u8) -> Vec<ClipFeature> {
    let xy = &feat.xy;
    let z = &feat.z;
    let n = z.len();

    if n < 2 {
        return vec![];
    }

    let axis_val = |idx: usize| -> f64 {
        match axis {
            0 => xy[idx * 2],
            1 => xy[idx * 2 + 1],
            _ => z[idx],
        }
    };

    let intersect_at = |i: usize, j: usize, k: f64| -> (f64, f64, f64) {
        let ax = xy[i * 2]; let ay = xy[i * 2 + 1]; let az = z[i];
        let bx = xy[j * 2]; let by = xy[j * 2 + 1]; let bz = z[j];
        let t = match axis {
            0 => { let d = bx - ax; if d != 0.0 { (k - ax) / d } else { 0.0 } }
            1 => { let d = by - ay; if d != 0.0 { (k - ay) / d } else { 0.0 } }
            _ => { let d = bz - az; if d != 0.0 { (k - az) / d } else { 0.0 } }
        };
        (ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t)
    };

    let mut segments: Vec<ClipFeature> = Vec::new();
    let mut out_xy: Vec<f64> = Vec::new();
    let mut out_z: Vec<f64> = Vec::new();

    let flush = |out_xy: &mut Vec<f64>, out_z: &mut Vec<f64>, segments: &mut Vec<ClipFeature>| {
        if out_z.len() >= 2 {
            let bbox = compute_bbox_rs(out_xy, out_z);
            segments.push(ClipFeature {
                xy: std::mem::take(out_xy),
                z: std::mem::take(out_z),
                ring_lengths: vec![],
                geom_type: LINESTRING3D,
                bbox,
            });
        } else {
            out_xy.clear();
            out_z.clear();
        }
    };

    for i in 0..n - 1 {
        let a_val = axis_val(i);
        let b_val = axis_val(i + 1);
        let a_in = k1 <= a_val && a_val < k2;

        if a_in {
            out_xy.push(xy[i * 2]);
            out_xy.push(xy[i * 2 + 1]);
            out_z.push(z[i]);
        }

        let cross_k1 = (a_val < k1 && b_val > k1) || (b_val < k1 && a_val > k1);
        let cross_k2 = (a_val < k2 && b_val >= k2) || (b_val < k2 && a_val >= k2);

        let mut crossings: Vec<(f64, f64, f64, f64, bool)> = Vec::new();
        if cross_k1 {
            let (ix, iy, iz) = intersect_at(i, i + 1, k1);
            let d = b_val - a_val;
            let t = if d != 0.0 { (k1 - a_val) / d } else { 0.0 };
            let entering = b_val > a_val;
            crossings.push((t, ix, iy, iz, entering));
        }
        if cross_k2 {
            let (ix, iy, iz) = intersect_at(i, i + 1, k2);
            let d = b_val - a_val;
            let t = if d != 0.0 { (k2 - a_val) / d } else { 0.0 };
            let entering = b_val < a_val;
            crossings.push((t, ix, iy, iz, entering));
        }

        crossings.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        for (_, ix, iy, iz, entering) in crossings {
            if entering {
                flush(&mut out_xy, &mut out_z, &mut segments);
                out_xy.push(ix);
                out_xy.push(iy);
                out_z.push(iz);
            } else {
                out_xy.push(ix);
                out_xy.push(iy);
                out_z.push(iz);
                flush(&mut out_xy, &mut out_z, &mut segments);
            }
        }
    }

    // Last point
    if n > 0 {
        let last_val = axis_val(n - 1);
        if k1 <= last_val && last_val < k2 {
            out_xy.push(xy[(n - 1) * 2]);
            out_xy.push(xy[(n - 1) * 2 + 1]);
            out_z.push(z[n - 1]);
        }
    }

    flush(&mut out_xy, &mut out_z, &mut segments);
    segments
}

/// Clip points to [k1, k2) — filter by axis value.
fn clip_points_rs(feat: &ClipFeature, k1: f64, k2: f64, axis: u8) -> Vec<ClipFeature> {
    let mut results = Vec::new();
    let n = feat.z.len();

    for i in 0..n {
        let val = match axis {
            0 => feat.xy[i * 2],
            1 => feat.xy[i * 2 + 1],
            _ => feat.z[i],
        };
        if k1 <= val && val < k2 {
            let px = feat.xy[i * 2];
            let py = feat.xy[i * 2 + 1];
            let pz = feat.z[i];
            results.push(ClipFeature {
                xy: vec![px, py],
                z: vec![pz],
                ring_lengths: vec![],
                geom_type: POINT3D,
                bbox: BBox3D {
                    min_x: px, min_y: py, min_z: pz,
                    max_x: px, max_y: py, max_z: pz,
                },
            });
        }
    }
    results
}

// ---------------------------------------------------------------------------
// Octree traversal — clip one feature across all zoom levels
// ---------------------------------------------------------------------------

/// Clip a feature through the octree, producing (tile_key, clipped_feature) pairs.
///
/// Matches the stack-based octree in `octree.py`:
/// - Split X → Y → Z at each level
/// - Store tile at each zoom in [min_zoom, max_zoom]
/// - Pad upper boundaries with EPS for boundary inclusion
fn octree_clip(
    feat: &ClipFeature,
    min_zoom: u32,
    max_zoom: u32,
    buffer: f64,
) -> Vec<((u32, u32, u32, u32), ClipFeature)> {
    let mut result = Vec::new();

    // Stack: (zoom, x, y, d, features_at_this_node)
    let mut stack: Vec<(u32, u32, u32, u32, Vec<ClipFeature>)> = vec![
        (0, 0, 0, 0, vec![feat.clone()])
    ];

    while let Some((z, x, y, d, feats)) = stack.pop() {
        if feats.is_empty() {
            continue;
        }

        // Store at this level if within zoom range
        if z >= min_zoom {
            for f in &feats {
                result.push(((z, x, y, d), f.clone()));
            }
        }

        if z >= max_zoom {
            continue;
        }

        // Split into 8 octants
        let nz = z + 1;
        let n = 1u32 << nz;

        let x0 = (x * 2) as f64 / n as f64;
        let x1 = (x * 2 + 1) as f64 / n as f64;
        let x2 = (x * 2 + 2) as f64 / n as f64;
        let y0 = (y * 2) as f64 / n as f64;
        let y1 = (y * 2 + 1) as f64 / n as f64;
        let y2 = (y * 2 + 2) as f64 / n as f64;
        let d0 = (d * 2) as f64 / n as f64;
        let d1 = (d * 2 + 1) as f64 / n as f64;
        let d2 = (d * 2 + 2) as f64 / n as f64;

        let buf = if buffer > 0.0 { buffer / n as f64 } else { 0.0 };

        let x2_pad = if x * 2 + 2 == n { x2 + EPS } else { x2 };
        let y2_pad = if y * 2 + 2 == n { y2 + EPS } else { y2 };
        let d2_pad = if d * 2 + 2 == n { d2 + EPS } else { d2 };

        // Clip X → two halves
        let left = clip_features(&feats, x0 - buf, x1 + buf, 0);
        let right = clip_features(&feats, x1 - buf, x2_pad + buf, 0);

        // Clip Y → four quadrants
        for (x_feats, nx) in [(left, x * 2), (right, x * 2 + 1)] {
            if x_feats.is_empty() {
                continue;
            }
            let bottom = clip_features(&x_feats, y0 - buf, y1 + buf, 1);
            let top = clip_features(&x_feats, y1 - buf, y2_pad + buf, 1);

            // Clip Z → eight octants
            for (y_feats, ny) in [(bottom, y * 2), (top, y * 2 + 1)] {
                if y_feats.is_empty() {
                    continue;
                }
                let front = clip_features(&y_feats, d0 - buf, d1 + buf, 2);
                let back = clip_features(&y_feats, d1 - buf, d2_pad + buf, 2);

                for (z_feats, nd) in [(front, d * 2), (back, d * 2 + 1)] {
                    if !z_feats.is_empty() {
                        stack.push((nz, nx, ny, nd, z_feats));
                    }
                }
            }
        }
    }

    result
}

// ---------------------------------------------------------------------------
// Tile encoding from fragments (pure Rust, no GIL)
// ---------------------------------------------------------------------------

/// Encode a single tag value to protobuf bytes.
fn encode_tag_value(val: &TagValue) -> Vec<u8> {
    let mut buf = Vec::new();
    match val {
        TagValue::Bool(b) => {
            encoder_pbf3::write_varint_field(&mut buf, encoder_pbf3::VALUE_BOOL, if *b { 1 } else { 0 });
        }
        TagValue::Str(s) => {
            encoder_pbf3::write_bytes_field(&mut buf, encoder_pbf3::VALUE_STRING, s.as_bytes());
        }
        TagValue::Float(d) => {
            encoder_pbf3::write_tag(&mut buf, encoder_pbf3::VALUE_DOUBLE, 1); // wire type 1 = 64-bit
            buf.extend_from_slice(&d.to_le_bytes());
        }
        TagValue::Int(i) => {
            if *i < 0 {
                encoder_pbf3::write_tag(&mut buf, encoder_pbf3::VALUE_SINT, 0);
                encoder_pbf3::encode_varint(&mut buf, encoder_pbf3::zigzag(*i));
            } else {
                encoder_pbf3::write_varint_field(&mut buf, encoder_pbf3::VALUE_UINT, *i as u64);
            }
        }
    }
    buf
}

/// Transform fragment geometry to tile-local integers and encode as protobuf tile.
fn encode_tile_from_fragments(
    frags: &[Fragment3D],
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    tz: u32, tx: u32, ty: u32, td: u32,
    extent: u32, extent_z: u32,
    layer_name: &str,
) -> Vec<u8> {
    let n = 1u32 << tz;
    let x0 = tx as f64 / n as f64;
    let y0 = ty as f64 / n as f64;
    let z0 = td as f64 / n as f64;
    let scale_x = n as f64;
    let scale_y = n as f64;
    let scale_z = n as f64;

    // Dictionary-encoded tags (shared across features in this tile)
    let mut key_indices: AHashMap<String, u32> = AHashMap::new();
    let mut value_indices: AHashMap<String, u32> = AHashMap::new();
    let mut keys_list: Vec<String> = Vec::new();
    let mut values_encoded: Vec<Vec<u8>> = Vec::new();

    let mut features_encoded: Vec<Vec<u8>> = Vec::new();

    for (feat_idx, frag) in frags.iter().enumerate() {
        let mut feat_buf = Vec::new();

        // id
        encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_ID, feat_idx as u64);

        // type
        encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_TYPE, frag.geom_type as u64);

        // tags (dictionary-encoded from registry)
        if let Some(tags) = tags_registry.get(&frag.feature_id) {
            let mut tag_indices: Vec<u32> = Vec::new();
            for (key, val) in tags {
                // Key index
                let ki = match key_indices.get(key) {
                    Some(&idx) => idx,
                    None => {
                        let idx = key_indices.len() as u32;
                        key_indices.insert(key.clone(), idx);
                        keys_list.push(key.clone());
                        idx
                    }
                };
                tag_indices.push(ki);

                // Value index (use repr for dedup)
                let v_repr = match val {
                    TagValue::Str(s) => format!("'{}'", s),
                    TagValue::Int(i) => i.to_string(),
                    TagValue::Float(f) => format!("{:?}", f),
                    TagValue::Bool(b) => b.to_string(),
                };
                let vi = match value_indices.get(&v_repr) {
                    Some(&idx) => idx,
                    None => {
                        let idx = value_indices.len() as u32;
                        value_indices.insert(v_repr, idx);
                        values_encoded.push(encode_tag_value(val));
                        idx
                    }
                };
                tag_indices.push(vi);
            }
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_TAGS, &tag_indices);
        }

        // Transform geometry to tile-local integers
        let nv = frag.z.len();
        let mut new_xy: Vec<i64> = Vec::with_capacity(nv * 2);
        let mut new_z: Vec<i64> = Vec::with_capacity(nv);

        for i in 0..nv {
            let lx = (frag.xy[i * 2] as f64 - x0) * scale_x;
            let ly = (frag.xy[i * 2 + 1] as f64 - y0) * scale_y;
            let lz = (frag.z[i] as f64 - z0) * scale_z;
            new_xy.push(tile_transform::round_half_to_even(lx * extent as f64));
            new_xy.push(tile_transform::round_half_to_even(ly * extent as f64));
            new_z.push(tile_transform::round_half_to_even(lz * extent_z as f64));
        }

        // Encode geometry by type
        let gt = frag.geom_type;
        if gt == 1 {
            // POINT3D
            let geom = encoder_pbf3::encode_point_geometry(&new_xy);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        } else if gt == 2 {
            // LINESTRING3D
            let geom = encoder_pbf3::encode_line_geometry(&new_xy);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        } else if gt == 4 || gt == 5 {
            // TIN / POLYHEDRALSURFACE — indexed mesh
            let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
                vec![new_xy.len() / 2]
            } else {
                frag.ring_lengths.iter().map(|&r| r as usize).collect()
            };

            let mut vertex_map: AHashMap<(i64, i64, i64), u32> = AHashMap::new();
            let mut positions: Vec<f32> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            let mut offset = 0usize;

            for &rl in &rls {
                let nv = if rl >= 4 { 3 } else { rl };
                if nv == 3 {
                    let mut tri = [0u32; 3];
                    for vi_off in 0..3 {
                        let vi = offset + vi_off;
                        let x = new_xy[vi * 2];
                        let y = new_xy[vi * 2 + 1];
                        let zc = if vi < new_z.len() { new_z[vi] } else { 0 };
                        let key = (x, y, zc);
                        let idx = match vertex_map.get(&key) {
                            Some(&idx) => idx,
                            None => {
                                let idx = vertex_map.len() as u32;
                                vertex_map.insert(key, idx);
                                positions.push(x as f32);
                                positions.push(y as f32);
                                positions.push(zc as f32);
                                idx
                            }
                        };
                        tri[vi_off] = idx;
                    }
                    indices.extend_from_slice(&tri);
                }
                offset += rl;
            }

            let pos_bytes: Vec<u8> = positions.iter().flat_map(|f| f.to_le_bytes()).collect();
            let idx_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            encoder_pbf3::write_bytes_field(&mut feat_buf, encoder_pbf3::FEAT_MESH_POSITIONS, &pos_bytes);
            encoder_pbf3::write_bytes_field(&mut feat_buf, encoder_pbf3::FEAT_MESH_INDICES, &idx_bytes);
        } else if gt == 3 {
            // POLYGON3D
            let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
                vec![new_xy.len() / 2]
            } else {
                frag.ring_lengths.iter().map(|&r| r as usize).collect()
            };
            let geom = encoder_pbf3::encode_polygon_geometry(&new_xy, &rls);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        } else {
            // Default: line encoding
            let geom = encoder_pbf3::encode_line_geometry(&new_xy);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        }

        features_encoded.push(feat_buf);
    }

    // --- Encode layer ---
    let mut layer_buf = Vec::new();
    encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_VERSION, 3);
    encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_NAME, layer_name.as_bytes());
    for feat_buf in &features_encoded {
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_FEATURES, feat_buf);
    }
    for key in &keys_list {
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_KEYS, key.as_bytes());
    }
    for val_buf in &values_encoded {
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_VALUES, val_buf);
    }
    encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_EXTENT, extent as u64);
    encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_EXTENT_Z, extent_z as u64);

    // --- Encode tile ---
    let mut tile_buf = Vec::new();
    encoder_pbf3::write_bytes_field(&mut tile_buf, encoder_pbf3::TILE_LAYERS, &layer_buf);
    tile_buf
}

// ---------------------------------------------------------------------------
// Per-feature PBF3 encoding (world coordinates, single feature per tile)
// ---------------------------------------------------------------------------

/// Encode a single feature's max-zoom fragments as one PBF3 tile in world coordinates.
///
/// Unlike tile-centric PBF3 (which uses tile-local integer coordinates), this
/// produces a feature-centric PBF3 where mesh positions are float32 world
/// coordinates. Non-mesh geometry (point, line, polygon) is encoded with
/// MVT commands in a bbox-local integer space.
///
/// Returns `(pbf3_bytes, feature_bbox)` where feature_bbox is [xmin,ymin,zmin,xmax,ymax,zmax].
fn encode_feature_pbf3(
    frags: &[&Fragment3D],
    tags: Option<&Vec<(String, TagValue)>>,
    world_bounds: &(f64, f64, f64, f64, f64, f64),
    layer_name: &str,
    extent: u32,
    extent_z: u32,
) -> (Vec<u8>, [f64; 6]) {
    let (xmin, ymin, zmin, xmax, ymax, zmax) = *world_bounds;
    let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
    let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
    let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

    // Track feature bounding box in world coords
    let mut bb_min = [f64::INFINITY; 3];
    let mut bb_max = [f64::NEG_INFINITY; 3];

    // Dictionary-encoded tags
    let mut key_indices: AHashMap<String, u32> = AHashMap::new();
    let mut value_indices: AHashMap<String, u32> = AHashMap::new();
    let mut keys_list: Vec<String> = Vec::new();
    let mut values_encoded: Vec<Vec<u8>> = Vec::new();

    // Separate fragments by geometry type
    let mut mesh_frags: Vec<&Fragment3D> = Vec::new();
    let mut other_frags: Vec<&Fragment3D> = Vec::new();

    for frag in frags {
        match frag.geom_type {
            4 | 5 => mesh_frags.push(frag),
            _ => other_frags.push(frag),
        }
    }

    let mut features_encoded: Vec<Vec<u8>> = Vec::new();
    let mut feat_idx = 0u64;

    // --- Encode TIN/PolyhedralSurface as a single merged indexed mesh ---
    if !mesh_frags.is_empty() {
        let mut feat_buf = Vec::new();
        encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_ID, feat_idx);
        feat_idx += 1;

        // Use geom_type from first mesh fragment
        let geom_type = mesh_frags[0].geom_type;
        encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_TYPE, geom_type as u64);

        // Tags
        if let Some(tag_list) = tags {
            let mut tag_indices_vec: Vec<u32> = Vec::new();
            for (key, val) in tag_list {
                let ki = match key_indices.get(key) {
                    Some(&idx) => idx,
                    None => {
                        let idx = key_indices.len() as u32;
                        key_indices.insert(key.clone(), idx);
                        keys_list.push(key.clone());
                        idx
                    }
                };
                tag_indices_vec.push(ki);

                let v_repr = match val {
                    TagValue::Str(s) => format!("'{}'", s),
                    TagValue::Int(i) => i.to_string(),
                    TagValue::Float(f) => format!("{:?}", f),
                    TagValue::Bool(b) => b.to_string(),
                };
                let vi = match value_indices.get(&v_repr) {
                    Some(&idx) => idx,
                    None => {
                        let idx = value_indices.len() as u32;
                        value_indices.insert(v_repr, idx);
                        values_encoded.push(encode_tag_value(val));
                        idx
                    }
                };
                tag_indices_vec.push(vi);
            }
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_TAGS, &tag_indices_vec);
        }

        // Merge geometry with vertex dedup (float32 bit-level, like Neuroglancer)
        let mut vertex_map: AHashMap<(i64, i64, i64), u32> = AHashMap::new();
        let mut positions: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        for frag in &mesh_frags {
            let n_verts = frag.z.len();
            let ring_lengths: Vec<usize> = if frag.ring_lengths.is_empty() {
                vec![n_verts]
            } else {
                frag.ring_lengths.iter().map(|&r| r as usize).collect()
            };

            let mut offset = 0usize;
            for &rl in &ring_lengths {
                let nv = if rl >= 4 { 3 } else { rl };
                if nv < 3 || offset + 2 >= n_verts {
                    offset += rl;
                    continue;
                }

                let mut tri = [0u32; 3];
                for vi_off in 0..3 {
                    let vi = offset + vi_off;
                    let wx = xmin + frag.xy[vi * 2] as f64 * dx;
                    let wy = ymin + frag.xy[vi * 2 + 1] as f64 * dy;
                    let wz = zmin + frag.z[vi] as f64 * dz;

                    // Update bbox
                    if wx < bb_min[0] { bb_min[0] = wx; }
                    if wy < bb_min[1] { bb_min[1] = wy; }
                    if wz < bb_min[2] { bb_min[2] = wz; }
                    if wx > bb_max[0] { bb_max[0] = wx; }
                    if wy > bb_max[1] { bb_max[1] = wy; }
                    if wz > bb_max[2] { bb_max[2] = wz; }

                    let wx_f32 = wx as f32;
                    let wy_f32 = wy as f32;
                    let wz_f32 = wz as f32;

                    let key = (
                        wx_f32.to_bits() as i64,
                        wy_f32.to_bits() as i64,
                        wz_f32.to_bits() as i64,
                    );

                    let idx = match vertex_map.get(&key) {
                        Some(&idx) => idx,
                        None => {
                            let idx = vertex_map.len() as u32;
                            vertex_map.insert(key, idx);
                            positions.push(wx_f32);
                            positions.push(wy_f32);
                            positions.push(wz_f32);
                            idx
                        }
                    };
                    tri[vi_off] = idx;
                }

                // Skip degenerate triangles
                if is_valid_triangle(&positions, &tri, f32::MAX) {
                    indices.extend_from_slice(&tri);
                }

                offset += rl;
            }
        }

        if !positions.is_empty() && !indices.is_empty() {
            let pos_bytes: Vec<u8> = positions.iter().flat_map(|f| f.to_le_bytes()).collect();
            let idx_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            encoder_pbf3::write_bytes_field(&mut feat_buf, encoder_pbf3::FEAT_MESH_POSITIONS, &pos_bytes);
            encoder_pbf3::write_bytes_field(&mut feat_buf, encoder_pbf3::FEAT_MESH_INDICES, &idx_bytes);
        }

        features_encoded.push(feat_buf);
    }

    // --- Encode non-mesh geometry (point, line, polygon) ---
    for frag in &other_frags {
        let n_verts = frag.z.len();
        if n_verts == 0 {
            continue;
        }

        // Compute world coordinates and update bbox
        for i in 0..n_verts {
            let wx = xmin + frag.xy[i * 2] as f64 * dx;
            let wy = ymin + frag.xy[i * 2 + 1] as f64 * dy;
            let wz = zmin + frag.z[i] as f64 * dz;
            if wx < bb_min[0] { bb_min[0] = wx; }
            if wy < bb_min[1] { bb_min[1] = wy; }
            if wz < bb_min[2] { bb_min[2] = wz; }
            if wx > bb_max[0] { bb_max[0] = wx; }
            if wy > bb_max[1] { bb_max[1] = wy; }
            if wz > bb_max[2] { bb_max[2] = wz; }
        }

        // Encode in bbox-local integer space using extent
        let feat_xmin = bb_min[0];
        let feat_ymin = bb_min[1];
        let feat_zmin = bb_min[2];
        let feat_dx = if bb_max[0] != bb_min[0] { bb_max[0] - bb_min[0] } else { 1.0 };
        let feat_dy = if bb_max[1] != bb_min[1] { bb_max[1] - bb_min[1] } else { 1.0 };
        let feat_dz = if bb_max[2] != bb_min[2] { bb_max[2] - bb_min[2] } else { 1.0 };

        let mut new_xy: Vec<i64> = Vec::with_capacity(n_verts * 2);
        let mut new_z: Vec<i64> = Vec::with_capacity(n_verts);

        for i in 0..n_verts {
            let wx = xmin + frag.xy[i * 2] as f64 * dx;
            let wy = ymin + frag.xy[i * 2 + 1] as f64 * dy;
            let wz = zmin + frag.z[i] as f64 * dz;
            let lx = (wx - feat_xmin) / feat_dx;
            let ly = (wy - feat_ymin) / feat_dy;
            let lz = (wz - feat_zmin) / feat_dz;
            new_xy.push(tile_transform::round_half_to_even(lx * extent as f64));
            new_xy.push(tile_transform::round_half_to_even(ly * extent as f64));
            new_z.push(tile_transform::round_half_to_even(lz * extent_z as f64));
        }

        let mut feat_buf = Vec::new();
        encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_ID, feat_idx);
        feat_idx += 1;
        encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_TYPE, frag.geom_type as u64);

        // Tags (only on first non-mesh feature to avoid duplication)
        if features_encoded.is_empty() {
            if let Some(tag_list) = tags {
                let mut tag_indices_vec: Vec<u32> = Vec::new();
                for (key, val) in tag_list {
                    let ki = match key_indices.get(key) {
                        Some(&idx) => idx,
                        None => {
                            let idx = key_indices.len() as u32;
                            key_indices.insert(key.clone(), idx);
                            keys_list.push(key.clone());
                            idx
                        }
                    };
                    tag_indices_vec.push(ki);

                    let v_repr = match val {
                        TagValue::Str(s) => format!("'{}'", s),
                        TagValue::Int(i) => i.to_string(),
                        TagValue::Float(f) => format!("{:?}", f),
                        TagValue::Bool(b) => b.to_string(),
                    };
                    let vi = match value_indices.get(&v_repr) {
                        Some(&idx) => idx,
                        None => {
                            let idx = value_indices.len() as u32;
                            value_indices.insert(v_repr, idx);
                            values_encoded.push(encode_tag_value(val));
                            idx
                        }
                    };
                    tag_indices_vec.push(vi);
                }
                encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_TAGS, &tag_indices_vec);
            }
        }

        // Encode geometry by type
        let gt = frag.geom_type;
        if gt == 1 {
            let geom = encoder_pbf3::encode_point_geometry(&new_xy);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        } else if gt == 2 {
            let geom = encoder_pbf3::encode_line_geometry(&new_xy);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        } else if gt == 3 {
            let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
                vec![new_xy.len() / 2]
            } else {
                frag.ring_lengths.iter().map(|&r| r as usize).collect()
            };
            let geom = encoder_pbf3::encode_polygon_geometry(&new_xy, &rls);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        } else {
            let geom = encoder_pbf3::encode_line_geometry(&new_xy);
            encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
            let z_enc = encoder_pbf3::encode_z(&new_z);
            encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
        }

        features_encoded.push(feat_buf);
    }

    // --- Encode layer ---
    let mut layer_buf = Vec::new();
    encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_VERSION, 3);
    encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_NAME, layer_name.as_bytes());
    for feat_buf in &features_encoded {
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_FEATURES, feat_buf);
    }
    for key in &keys_list {
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_KEYS, key.as_bytes());
    }
    for val_buf in &values_encoded {
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_VALUES, val_buf);
    }
    encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_EXTENT, extent as u64);
    encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_EXTENT_Z, extent_z as u64);

    // --- Encode tile ---
    let mut tile_buf = Vec::new();
    encoder_pbf3::write_bytes_field(&mut tile_buf, encoder_pbf3::TILE_LAYERS, &layer_buf);

    let bbox = [bb_min[0], bb_min[1], bb_min[2], bb_max[0], bb_max[1], bb_max[2]];
    (tile_buf, bbox)
}

// ---------------------------------------------------------------------------
// Multi-LOD per-feature PBF3 encoder
// ---------------------------------------------------------------------------

/// Encode a feature's fragments across all zoom levels into a multi-LOD PBF3 tile.
///
/// Each zoom level becomes a separate Layer named "lod_0" (finest) through "lod_N" (coarsest).
/// - At max_zoom: exact float32 vertex dedup (same as single-LOD encode_feature_pbf3)
/// - At coarser levels: grid-based vertex clustering (cell_size = world_extent / (base_cells * 2^zoom))
///
/// Returns (pbf3_bytes, finest_lod_bbox).
fn encode_feature_pbf3_multilod(
    all_frags: &[&Fragment3D],
    tags: Option<&Vec<(String, TagValue)>>,
    world_bounds: &(f64, f64, f64, f64, f64, f64),
    max_zoom: u32,
    extent: u32,
    extent_z: u32,
    base_cells: u32,
) -> (Vec<u8>, [f64; 6]) {
    let (xmin, ymin, zmin, xmax, ymax, zmax) = *world_bounds;
    let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
    let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
    let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

    // Group fragments by tile_z (zoom level)
    let mut by_zoom: std::collections::BTreeMap<u32, Vec<&Fragment3D>> = std::collections::BTreeMap::new();
    for frag in all_frags {
        by_zoom.entry(frag.tile_z).or_default().push(frag);
    }

    // Track finest-LOD bounding box (from max_zoom fragments)
    let mut bb_min = [f64::INFINITY; 3];
    let mut bb_max = [f64::NEG_INFINITY; 3];

    let mut layer_bufs: Vec<Vec<u8>> = Vec::new();

    // Process each zoom level: max_zoom → 0 produces lod_0 → lod_N
    for (&zoom, zoom_frags) in by_zoom.iter().rev() {
        let lod_index = max_zoom.saturating_sub(zoom);
        let layer_name = format!("lod_{}", lod_index);
        let is_finest = zoom == max_zoom;
        let do_simplify = zoom < max_zoom;

        // Separate mesh vs non-mesh fragments
        let mut mesh_frags: Vec<&Fragment3D> = Vec::new();
        let mut other_frags: Vec<&Fragment3D> = Vec::new();
        for frag in zoom_frags {
            match frag.geom_type {
                4 | 5 => mesh_frags.push(frag),
                _ => other_frags.push(frag),
            }
        }

        // Dictionary-encoded tags (per-layer)
        let mut key_indices: AHashMap<String, u32> = AHashMap::new();
        let mut value_indices: AHashMap<String, u32> = AHashMap::new();
        let mut keys_list: Vec<String> = Vec::new();
        let mut values_encoded: Vec<Vec<u8>> = Vec::new();
        let mut features_encoded: Vec<Vec<u8>> = Vec::new();
        let mut feat_idx = 0u64;

        // --- Encode TIN/PolyhedralSurface ---
        if !mesh_frags.is_empty() {
            let mut feat_buf = Vec::new();
            encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_ID, feat_idx);
            feat_idx += 1;
            let geom_type = mesh_frags[0].geom_type;
            encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_TYPE, geom_type as u64);

            // Tags (only on first feature)
            if let Some(tag_list) = tags {
                let mut tag_indices_vec: Vec<u32> = Vec::new();
                for (key, val) in tag_list {
                    let ki = *key_indices.entry(key.clone()).or_insert_with(|| {
                        let idx = keys_list.len() as u32;
                        keys_list.push(key.clone());
                        idx
                    });
                    tag_indices_vec.push(ki);

                    let v_repr = match val {
                        TagValue::Str(s) => format!("'{}'", s),
                        TagValue::Int(i) => i.to_string(),
                        TagValue::Float(f) => format!("{:?}", f),
                        TagValue::Bool(b) => b.to_string(),
                    };
                    let vi = *value_indices.entry(v_repr).or_insert_with(|| {
                        let idx = values_encoded.len() as u32;
                        values_encoded.push(encode_tag_value(val));
                        idx
                    });
                    tag_indices_vec.push(vi);
                }
                encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_TAGS, &tag_indices_vec);
            }

            // Build indexed mesh with exact f32 vertex dedup (all zoom levels)
            let mut positions: Vec<f32> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            {
                let mut vertex_map: AHashMap<(i64, i64, i64), u32> = AHashMap::new();

                for frag in &mesh_frags {
                    let n_verts = frag.z.len();
                    let ring_lengths: Vec<usize> = if frag.ring_lengths.is_empty() {
                        vec![n_verts]
                    } else {
                        frag.ring_lengths.iter().map(|&r| r as usize).collect()
                    };

                    let mut offset = 0usize;
                    for &rl in &ring_lengths {
                        let nv = if rl >= 4 { 3 } else { rl };
                        if nv < 3 || offset + 2 >= n_verts {
                            offset += rl;
                            continue;
                        }

                        let mut tri = [0u32; 3];
                        for vi_off in 0..3 {
                            let vi = offset + vi_off;
                            let wx_f32 = (xmin + frag.xy[vi * 2] as f64 * dx) as f32;
                            let wy_f32 = (ymin + frag.xy[vi * 2 + 1] as f64 * dy) as f32;
                            let wz_f32 = (zmin + frag.z[vi] as f64 * dz) as f32;

                            let key = (
                                wx_f32.to_bits() as i64,
                                wy_f32.to_bits() as i64,
                                wz_f32.to_bits() as i64,
                            );

                            let idx = match vertex_map.get(&key) {
                                Some(&idx) => idx,
                                None => {
                                    let idx = vertex_map.len() as u32;
                                    vertex_map.insert(key, idx);
                                    positions.push(wx_f32);
                                    positions.push(wy_f32);
                                    positions.push(wz_f32);
                                    idx
                                }
                            };
                            tri[vi_off] = idx;
                        }

                        if is_valid_triangle(&positions, &tri, f32::MAX) {
                            indices.extend_from_slice(&tri);
                        }
                        offset += rl;
                    }
                }
            }

            // QEM simplification for coarser LODs
            if do_simplify && indices.len() > 12 {
                let target_idx = simplify::compute_target_index_count(
                    base_cells, zoom, max_zoom, indices.len(),
                );
                let target_tris = target_idx / 3;
                let (sp, mut si) = simplify::simplify_mesh(&positions, &indices, target_tris);
                filter_oversized_triangles(&sp, &mut si, tile_max_edge_sq_world(base_cells, zoom, dx, dy, dz));
                positions = sp;
                indices = si;
            }

            // Update finest-LOD bbox from positions
            if is_finest {
                let n_verts = positions.len() / 3;
                for i in 0..n_verts {
                    let wx = positions[i * 3] as f64;
                    let wy = positions[i * 3 + 1] as f64;
                    let wz = positions[i * 3 + 2] as f64;
                    if wx < bb_min[0] { bb_min[0] = wx; }
                    if wy < bb_min[1] { bb_min[1] = wy; }
                    if wz < bb_min[2] { bb_min[2] = wz; }
                    if wx > bb_max[0] { bb_max[0] = wx; }
                    if wy > bb_max[1] { bb_max[1] = wy; }
                    if wz > bb_max[2] { bb_max[2] = wz; }
                }
            }

            if !positions.is_empty() && !indices.is_empty() {
                let pos_bytes: Vec<u8> = positions.iter().flat_map(|f| f.to_le_bytes()).collect();
                let idx_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
                encoder_pbf3::write_bytes_field(&mut feat_buf, encoder_pbf3::FEAT_MESH_POSITIONS, &pos_bytes);
                encoder_pbf3::write_bytes_field(&mut feat_buf, encoder_pbf3::FEAT_MESH_INDICES, &idx_bytes);
            }

            features_encoded.push(feat_buf);
        }

        // --- Encode non-mesh geometry (point, line, polygon) ---
        for frag in &other_frags {
            let n_verts = frag.z.len();
            if n_verts == 0 { continue; }

            // Compute world coordinates for bbox
            let mut local_bb_min = [f64::INFINITY; 3];
            let mut local_bb_max = [f64::NEG_INFINITY; 3];
            for i in 0..n_verts {
                let wx = xmin + frag.xy[i * 2] as f64 * dx;
                let wy = ymin + frag.xy[i * 2 + 1] as f64 * dy;
                let wz = zmin + frag.z[i] as f64 * dz;
                if wx < local_bb_min[0] { local_bb_min[0] = wx; }
                if wy < local_bb_min[1] { local_bb_min[1] = wy; }
                if wz < local_bb_min[2] { local_bb_min[2] = wz; }
                if wx > local_bb_max[0] { local_bb_max[0] = wx; }
                if wy > local_bb_max[1] { local_bb_max[1] = wy; }
                if wz > local_bb_max[2] { local_bb_max[2] = wz; }
            }

            if is_finest {
                for d in 0..3 {
                    if local_bb_min[d] < bb_min[d] { bb_min[d] = local_bb_min[d]; }
                    if local_bb_max[d] > bb_max[d] { bb_max[d] = local_bb_max[d]; }
                }
            }

            // Encode in bbox-local integer space
            let feat_dx = if local_bb_max[0] != local_bb_min[0] { local_bb_max[0] - local_bb_min[0] } else { 1.0 };
            let feat_dy = if local_bb_max[1] != local_bb_min[1] { local_bb_max[1] - local_bb_min[1] } else { 1.0 };
            let feat_dz = if local_bb_max[2] != local_bb_min[2] { local_bb_max[2] - local_bb_min[2] } else { 1.0 };

            let mut new_xy: Vec<i64> = Vec::with_capacity(n_verts * 2);
            let mut new_z: Vec<i64> = Vec::with_capacity(n_verts);
            for i in 0..n_verts {
                let wx = xmin + frag.xy[i * 2] as f64 * dx;
                let wy = ymin + frag.xy[i * 2 + 1] as f64 * dy;
                let wz = zmin + frag.z[i] as f64 * dz;
                let lx = (wx - local_bb_min[0]) / feat_dx;
                let ly = (wy - local_bb_min[1]) / feat_dy;
                let lz = (wz - local_bb_min[2]) / feat_dz;
                new_xy.push(tile_transform::round_half_to_even(lx * extent as f64));
                new_xy.push(tile_transform::round_half_to_even(ly * extent as f64));
                new_z.push(tile_transform::round_half_to_even(lz * extent_z as f64));
            }

            let mut feat_buf = Vec::new();
            encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_ID, feat_idx);
            feat_idx += 1;
            encoder_pbf3::write_varint_field(&mut feat_buf, encoder_pbf3::FEAT_TYPE, frag.geom_type as u64);

            // Tags only on first non-mesh feature if no mesh features exist
            if features_encoded.is_empty() {
                if let Some(tag_list) = tags {
                    let mut tag_indices_vec: Vec<u32> = Vec::new();
                    for (key, val) in tag_list {
                        let ki = *key_indices.entry(key.clone()).or_insert_with(|| {
                            let idx = keys_list.len() as u32;
                            keys_list.push(key.clone());
                            idx
                        });
                        tag_indices_vec.push(ki);

                        let v_repr = match val {
                            TagValue::Str(s) => format!("'{}'", s),
                            TagValue::Int(i) => i.to_string(),
                            TagValue::Float(f) => format!("{:?}", f),
                            TagValue::Bool(b) => b.to_string(),
                        };
                        let vi = *value_indices.entry(v_repr).or_insert_with(|| {
                            let idx = values_encoded.len() as u32;
                            values_encoded.push(encode_tag_value(val));
                            idx
                        });
                        tag_indices_vec.push(vi);
                    }
                    encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_TAGS, &tag_indices_vec);
                }
            }

            let gt = frag.geom_type;
            if gt == 1 {
                let geom = encoder_pbf3::encode_point_geometry(&new_xy);
                encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
                let z_enc = encoder_pbf3::encode_z(&new_z);
                encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
            } else if gt == 2 {
                let geom = encoder_pbf3::encode_line_geometry(&new_xy);
                encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
                let z_enc = encoder_pbf3::encode_z(&new_z);
                encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
            } else if gt == 3 {
                let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
                    vec![new_xy.len() / 2]
                } else {
                    frag.ring_lengths.iter().map(|&r| r as usize).collect()
                };
                let geom = encoder_pbf3::encode_polygon_geometry(&new_xy, &rls);
                encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
                let z_enc = encoder_pbf3::encode_z(&new_z);
                encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
            } else {
                let geom = encoder_pbf3::encode_line_geometry(&new_xy);
                encoder_pbf3::encode_packed_uint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY, &geom);
                let z_enc = encoder_pbf3::encode_z(&new_z);
                encoder_pbf3::encode_packed_sint32(&mut feat_buf, encoder_pbf3::FEAT_GEOMETRY_Z, &z_enc);
            }

            features_encoded.push(feat_buf);
        }

        // --- Encode layer ---
        let mut layer_buf = Vec::new();
        encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_VERSION, 3);
        encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_NAME, layer_name.as_bytes());
        for feat_buf in &features_encoded {
            encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_FEATURES, feat_buf);
        }
        for key in &keys_list {
            encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_KEYS, key.as_bytes());
        }
        for val_buf in &values_encoded {
            encoder_pbf3::write_bytes_field(&mut layer_buf, encoder_pbf3::LAYER_VALUES, val_buf);
        }
        encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_EXTENT, extent as u64);
        encoder_pbf3::write_varint_field(&mut layer_buf, encoder_pbf3::LAYER_EXTENT_Z, extent_z as u64);

        layer_bufs.push(layer_buf);
    }

    // --- Assemble tile with all layers ---
    let mut tile_buf = Vec::new();
    for layer_buf in &layer_bufs {
        encoder_pbf3::write_bytes_field(&mut tile_buf, encoder_pbf3::TILE_LAYERS, layer_buf);
    }

    let bbox = [bb_min[0], bb_min[1], bb_min[2], bb_max[0], bb_max[1], bb_max[2]];
    (tile_buf, bbox)
}

// ---------------------------------------------------------------------------
// GLB tile encoding from fragments (pure Rust, no GIL)
// ---------------------------------------------------------------------------

/// Default base grid resolution at zoom 0 (matches simplify.rs).
const DEFAULT_BASE_CELLS: u32 = 10;

/// Encode a single tile's fragments as GLB binary with vertex-clustering simplification.
///
/// For TIN/PolyhedralSurface at non-leaf zoom levels, vertices are snapped to a
/// world-aligned grid (BASE_CELLS * 2^zoom cells per axis) to produce LOD.
/// At max_zoom, exact vertex dedup is used instead.
/// Convert a single fragment into a GlbFeature (vertex dedup + QEM simplification).
///
/// Pure function with no shared state — safe to call from `par_iter`.
fn fragment_to_glb_feature(
    frag: &Fragment3D,
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    xmin: f64, ymin: f64, zmin: f64,
    dx: f64, dy: f64, dz: f64,
    do_simplify: bool,
    max_zoom: u32,
    base_cells: u32,
    tz: u32,
) -> Option<GlbFeature> {
    let n_verts = frag.z.len();
    if n_verts == 0 {
        return None;
    }

    // Build tags as JSON extras
    let extras = tags_registry.get(&frag.feature_id).map(|tags| {
        let obj: serde_json::Map<String, serde_json::Value> = tags
            .iter()
            .map(|(k, v)| {
                let jv = match v {
                    TagValue::Str(s) => serde_json::json!(s),
                    TagValue::Int(i) => serde_json::json!(i),
                    TagValue::Float(f) => serde_json::json!(f),
                    TagValue::Bool(b) => serde_json::json!(b),
                };
                (k.clone(), jv)
            })
            .collect();
        serde_json::Value::Object(obj)
    });

    match frag.geom_type {
        5 | 4 => {
            // TIN or PolyhedralSurface — build indexed mesh with f32 dedup
            let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
                vec![n_verts]
            } else {
                frag.ring_lengths.iter().map(|&r| r as usize).collect()
            };
            let n_faces = rls.len();
            let do_simplify_this = do_simplify && n_faces > 4;

            // Build indexed mesh with exact f32 vertex dedup
            let mut positions: Vec<f32> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            {
                let mut vertex_map: AHashMap<(u32, u32, u32), u32> = AHashMap::new();
                let mut offset = 0usize;
                for &rl in &rls {
                    let nv = if rl >= 4 { 3 } else { rl };
                    if nv == 3 && offset + 2 < n_verts {
                        let mut tri = [0u32; 3];
                        for vi_off in 0..3 {
                            let vi = offset + vi_off;
                            let wx = (xmin + frag.xy[vi * 2] as f64 * dx) as f32;
                            let wy = (ymin + frag.xy[vi * 2 + 1] as f64 * dy) as f32;
                            let wz = (zmin + frag.z[vi] as f64 * dz) as f32;
                            let key = (wx.to_bits(), wy.to_bits(), wz.to_bits());
                            let idx = match vertex_map.get(&key) {
                                Some(&idx) => idx,
                                None => {
                                    let idx = (positions.len() / 3) as u32;
                                    vertex_map.insert(key, idx);
                                    positions.push(wx);
                                    positions.push(wy);
                                    positions.push(wz);
                                    idx
                                }
                            };
                            tri[vi_off] = idx;
                        }
                        if is_valid_triangle(&positions, &tri, f32::MAX) {
                            indices.extend_from_slice(&tri);
                        }
                    }
                    offset += rl;
                }
            }

            // QEM simplification for coarser LODs
            if do_simplify_this && indices.len() > 12 {
                let target_idx = simplify::compute_target_index_count(
                    base_cells, tz, max_zoom, indices.len(),
                );
                let target_tris = target_idx / 3;
                let (sp, mut si) = simplify::simplify_mesh(&positions, &indices, target_tris);
                filter_oversized_triangles(&sp, &mut si, tile_max_edge_sq_world(base_cells, tz, dx, dy, dz));
                positions = sp;
                indices = si;
            }

            if !positions.is_empty() && !indices.is_empty() {
                Some(GlbFeature {
                    positions,
                    indices,
                    mode: encoder_glb::MODE_TRIANGLES,
                    extras,
                })
            } else {
                None
            }
        }
        2 => {
            // LineString — line segments
            let mut positions: Vec<f32> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();

            for i in 0..n_verts {
                let wx = (xmin + frag.xy[i * 2] as f64 * dx) as f32;
                let wy = (ymin + frag.xy[i * 2 + 1] as f64 * dy) as f32;
                let wz = (zmin + frag.z[i] as f64 * dz) as f32;
                positions.push(wx);
                positions.push(wy);
                positions.push(wz);
            }

            for i in 0..n_verts.saturating_sub(1) {
                indices.push(i as u32);
                indices.push((i + 1) as u32);
            }

            if !positions.is_empty() && !indices.is_empty() {
                Some(GlbFeature {
                    positions,
                    indices,
                    mode: encoder_glb::MODE_LINES,
                    extras,
                })
            } else {
                None
            }
        }
        1 => {
            // Point
            let mut positions: Vec<f32> = Vec::new();
            for i in 0..n_verts {
                let wx = (xmin + frag.xy[i * 2] as f64 * dx) as f32;
                let wy = (ymin + frag.xy[i * 2 + 1] as f64 * dy) as f32;
                let wz = (zmin + frag.z[i] as f64 * dz) as f32;
                positions.push(wx);
                positions.push(wy);
                positions.push(wz);
            }

            if !positions.is_empty() {
                Some(GlbFeature {
                    positions,
                    indices: vec![],
                    mode: encoder_glb::MODE_POINTS,
                    extras,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Bucketed redistribution for streaming tile generation
// ---------------------------------------------------------------------------

/// Redistribute fragments from ingestion shards into bucket files keyed by
/// tile hash. This allows processing one bucket at a time instead of loading
/// all fragments into memory.
///
/// Parallelized: each ingestion shard is read on a separate rayon thread,
/// writing to per-shard bucket files. The final bucket for each index is
/// the collection of per-shard files for that bucket.
///
/// Returns the paths of the merged bucket files (one per bucket).
/// Simplify a TIN/PolyhedralSurface fragment via QEM for coarse zoom levels.
/// Builds indexed mesh, runs QEM, converts back to ring format.
fn simplify_fragment(frag: Fragment3D, base_cells: u32, max_zoom: u32) -> Fragment3D {
    let n_verts = frag.z.len();
    if n_verts == 0 || (frag.geom_type != 4 && frag.geom_type != 5) {
        return frag;
    }

    let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
        vec![n_verts]
    } else {
        frag.ring_lengths.iter().map(|&r| r as usize).collect()
    };
    let n_faces = rls.len();
    if n_faces <= 4 {
        return frag;
    }

    // Build indexed mesh with f32 vertex dedup (same logic as fragment_to_glb_feature)
    let mut positions: Vec<f32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    {
        let mut vertex_map: AHashMap<(u32, u32, u32), u32> = AHashMap::new();
        let mut offset = 0usize;
        for &rl in &rls {
            let nv = if rl >= 4 { 3 } else { rl };
            if nv == 3 && offset + 2 < n_verts {
                let mut tri = [0u32; 3];
                for vi_off in 0..3 {
                    let vi = offset + vi_off;
                    // Keep in [0,1] normalized coords (not world coords)
                    let px = frag.xy[vi * 2];
                    let py = frag.xy[vi * 2 + 1];
                    let pz = frag.z[vi];
                    let key = (px.to_bits(), py.to_bits(), pz.to_bits());
                    let idx = match vertex_map.get(&key) {
                        Some(&idx) => idx,
                        None => {
                            let idx = (positions.len() / 3) as u32;
                            vertex_map.insert(key, idx);
                            positions.push(px);
                            positions.push(py);
                            positions.push(pz);
                            idx
                        }
                    };
                    tri[vi_off] = idx;
                }
                if is_valid_triangle(&positions, &tri, f32::MAX) {
                    indices.extend_from_slice(&tri);
                }
            }
            offset += rl;
        }
    }

    if indices.len() <= 12 {
        return frag;
    }

    // QEM simplification
    let target_idx = simplify::compute_target_index_count(
        base_cells, frag.tile_z, max_zoom, indices.len(),
    );
    let target_tris = target_idx / 3;
    let (sp, mut si) = simplify::simplify_mesh(&positions, &indices, target_tris);
    filter_oversized_triangles(&sp, &mut si, tile_max_edge_sq_normalized(base_cells, frag.tile_z));

    if si.is_empty() {
        return frag;
    }

    // Convert back to ring format (4 vertices per triangle: v0, v1, v2, v0)
    let n_tris = si.len() / 3;
    let mut new_xy: Vec<f32> = Vec::with_capacity(n_tris * 4 * 2);
    let mut new_z: Vec<f32> = Vec::with_capacity(n_tris * 4);
    let new_ring_lengths: Vec<u32> = vec![4; n_tris];

    for tri_idx in 0..n_tris {
        let i0 = si[tri_idx * 3] as usize;
        let i1 = si[tri_idx * 3 + 1] as usize;
        let i2 = si[tri_idx * 3 + 2] as usize;
        for &vi in &[i0, i1, i2, i0] {
            new_xy.push(sp[vi * 3]);
            new_xy.push(sp[vi * 3 + 1]);
            new_z.push(sp[vi * 3 + 2]);
        }
    }

    Fragment3D {
        feature_id: frag.feature_id,
        tile_z: frag.tile_z,
        tile_x: frag.tile_x,
        tile_y: frag.tile_y,
        tile_d: frag.tile_d,
        geom_type: frag.geom_type,
        xy: new_xy,
        z: new_z,
        ring_lengths: new_ring_lengths,
    }
}

/// Single-pass tile-key hash-partition spill (GRACE-style external grouping).
///
/// Reads every ingest shard in `frag_dir` ONCE and routes each fragment by
/// `hash(tile_z, tile_x, tile_y, tile_d) % num_buckets` into one of
/// `num_buckets` on-disk partitions, returning the per-partition file lists.
/// Shards are processed in `n_groups` parallel chunks, each owning its OWN set
/// of K writers — so there is no cross-thread lock contention on the hot path,
/// and only `n_groups × num_buckets` spill files are created regardless of the
/// input shard count (a large `max_zoom` run emits 100k+ tiny chunk shards, so
/// a per-shard scheme would explode the file/inode count). Resident RAM is
/// O(n_groups × K × 1 MB writer buffers), independent of corpus size.
///
/// `simplify`: when true, coarse-zoom mesh fragments (geom_type 4/5,
/// `tile_z < max_zoom`) are simplified during the spill. The 3D-tiles encode
/// path passes `false` (its `_encode_grouped_fragments` runs `do_simplify=false`),
/// so the spilled fragments are byte-for-byte the inputs — only routing differs.
fn redistribute_fragments_to_buckets(
    frag_dir: &Path,
    num_buckets: usize,
    max_zoom: u32,
    base_cells: u32,
    simplify: bool,
) -> io::Result<Vec<Vec<PathBuf>>> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let bucket_dir = frag_dir.join("buckets");
    std::fs::create_dir_all(&bucket_dir)?;

    // Discover ingestion shard files (the buckets subdir is a directory, so the
    // .mjf extension filter excludes it).
    let mut shard_paths: Vec<PathBuf> = std::fs::read_dir(frag_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |ext| ext == "mjf"))
        .collect();
    shard_paths.sort();

    // Bound the writer-buffer footprint: each group holds up to `num_buckets`
    // lazy 1 MB-buffered writers, so cap `n_groups × num_buckets` (here ≲ 512 ⇒
    // ≲ ~0.5–1.5 GB of spill buffers) regardless of core count / K. Spill is
    // I/O-bound, so fewer groups at large K costs little throughput.
    let n_groups = rayon::current_num_threads()
        .max(1)
        .min((512 / num_buckets.max(1)).max(1));

    if !shard_paths.is_empty() {
        let chunk_size = shard_paths.len().div_ceil(n_groups).max(1);
        let group_chunks: Vec<&[PathBuf]> = shard_paths.chunks(chunk_size).collect();
        let errors: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

        // Each chunk owns its own K writers — no shared state, no locks on the
        // hot path. Writers are lazy, so empty buckets create no file.
        group_chunks.par_iter().enumerate().for_each(|(g, chunk)| {
            let mut writers: Vec<Option<Fragment3DWriter>> =
                (0..num_buckets).map(|_| None).collect();

            for shard_path in chunk.iter() {
                let mut reader = match Fragment3DReader::new(shard_path) {
                    Ok(r) => r,
                    Err(e) => {
                        errors.lock().unwrap().push(format!("group {} open: {}", g, e));
                        return;
                    }
                };
                loop {
                    match reader.read_next() {
                        Ok(Some(frag)) => {
                            let frag = if simplify
                                && (frag.geom_type == 4 || frag.geom_type == 5)
                                && frag.tile_z < max_zoom
                            {
                                simplify_fragment(frag, base_cells, max_zoom)
                            } else {
                                frag
                            };

                            let mut hasher = DefaultHasher::new();
                            (frag.tile_z, frag.tile_x, frag.tile_y, frag.tile_d)
                                .hash(&mut hasher);
                            let bucket = (hasher.finish() as usize) % num_buckets;

                            if writers[bucket].is_none() {
                                let path =
                                    bucket_dir.join(format!("g{:04}_b{:04}.mjf", g, bucket));
                                match Fragment3DWriter::new(&path) {
                                    Ok(w) => writers[bucket] = Some(w),
                                    Err(e) => {
                                        errors.lock().unwrap().push(format!(
                                            "group {} bucket {} create: {}", g, bucket, e
                                        ));
                                        return;
                                    }
                                }
                            }
                            if let Some(ref mut w) = writers[bucket] {
                                if let Err(e) = w.write(&frag) {
                                    errors.lock().unwrap().push(format!(
                                        "group {} bucket {} write: {}", g, bucket, e
                                    ));
                                    return;
                                }
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            errors.lock().unwrap().push(format!("group {} read: {}", g, e));
                            return;
                        }
                    }
                }
            }

            // Finalize this chunk's ZSTD frames, surfacing flush errors (Drop
            // would swallow them).
            for mut w in writers.into_iter().flatten() {
                if let Err(e) = w.flush() {
                    errors.lock().unwrap().push(format!("group {} flush: {}", g, e));
                }
            }
        });

        let errs = errors.into_inner().unwrap();
        if !errs.is_empty() {
            return Err(io::Error::new(io::ErrorKind::Other, errs.join("; ")));
        }
    }

    // Gather each bucket's per-group files (n_groups × num_buckets existence
    // checks — trivial vs the corpus). A bucket with no fragments has no files.
    let mut buckets: Vec<Vec<PathBuf>> = Vec::with_capacity(num_buckets);
    for b in 0..num_buckets {
        let mut files = Vec::new();
        for g in 0..n_groups {
            let p = bucket_dir.join(format!("g{:04}_b{:04}.mjf", g, b));
            if p.exists() {
                files.push(p);
            }
        }
        buckets.push(files);
    }

    Ok(buckets)
}

/// WS-C C.2 test probe: the maximum *actual* resident decoded-fragment bytes
/// observed in any single batch's DashMap during `read_group_simplify_encode`
/// (after re-split). Updated with a `fetch_max` per batch; read/reset from
/// Python via `_get_peak_resident_bytes` / `_reset_peak_resident_bytes` so the
/// peak-RSS / back-pressure tests can assert the batch stayed within budget
/// without a full RSS measurement. Process-global and cheap (one atomic store
/// per batch, NOT per fragment), so it has no effect on output bytes.
static PEAK_RESIDENT_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// WS-B test probe: the bucket count `k` used by the last
/// `generate_neuroglancer_multilod` feature-bucketed read. `k == 1` means the
/// whole corpus fit one bucket (whole-corpus-equivalent path); `k > 1` proves
/// the bounded bucketing actually split the corpus. Process-global, one store
/// per generate call — no effect on output bytes.
static NG_LAST_BUCKET_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// WS-C test probe: the partition count `k` used by the last
/// `read_group_simplify_encode` (3D-tiles encode). `k == 1` means the corpus fit
/// one partition (no spill); `k > 1` proves the hash-partition spill split the
/// corpus under the memory ceiling. Read from Python via
/// `_get_tiles_partition_count`; one store per call, no effect on output bytes.
static TILES_LAST_PARTITION_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// WS-B test probe (mirrors the WS-C `PEAK_RESIDENT_BYTES` pattern for the NG
/// path): the maximum *actual* resident decoded-fragment bytes held in any
/// single bucket's RETAINED feature map during `generate_neuroglancer_multilod`
/// — i.e. the Σ `Fragment3D::estimate_bytes` over the features kept for that
/// bucket (`hash(fid) % k == b`), taken as a `fetch_max` across the `k`
/// buckets. With the bounded filter-during-decode fix this scales ≈ corpus / k,
/// so a tiny ceiling (large k) yields a substantially smaller peak than a huge
/// ceiling (k == 1). Read/reset from Python via `_get_ng_peak_resident_bytes` /
/// `_reset_ng_peak_resident_bytes`. Process-global; one `fetch_max` per bucket,
/// NOT per fragment — no effect on output bytes.
static NG_PEAK_RESIDENT_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn observe_resident_bytes(n: usize) {
    PEAK_RESIDENT_BYTES.fetch_max(n, Ordering::Relaxed);
}

fn observe_ng_resident_bytes(n: usize) {
    NG_PEAK_RESIDENT_BYTES.fetch_max(n, Ordering::Relaxed);
}

/// Bucket-count planner for `generate_neuroglancer_multilod`. Returns the
/// UNCAPPED ideal number of feature-buckets `k` for a corpus whose decoded
/// resident bytes are estimated at `est_resident_bytes`, under the resolved
/// memory ceiling `max_memory_bytes`; the caller applies the `.min(256)` cap
/// (+ a warning when the ideal exceeds it).
///
/// This MIRRORS the 3D-tiles encode planner's budget headroom (see
/// `read_group_simplify_encode`: `effective_budget = 0.8 × ceiling`, then
/// `partition_target = 0.4 × effective_budget` = **0.32 × ceiling**). That
/// reserves headroom for ZSTD decode beyond the 3× estimate AND for the
/// per-feature Draco-encode buffers (`all_draco_data` / `vertex_map`) that
/// `Fragment3D::estimate_bytes` does not count. The NG path previously divided
/// the estimate by the *bare* ceiling (no headroom), targeting 1.0×ceiling per
/// bucket — 3.125× too few buckets — which OOM'd the 139k-feature FlyWire-full
/// run (~715 GB on a 754 GB host). `partition_target` floors at 1 so a zero/tiny
/// ceiling can never divide by zero.
fn ng_bucket_count(est_resident_bytes: usize, max_memory_bytes: usize) -> usize {
    let effective_budget = ((max_memory_bytes as f64 * 0.8) as usize).max(1);
    let partition_target = ((effective_budget as f64 * 0.4) as usize).max(1);
    est_resident_bytes.div_ceil(partition_target).max(1)
}

/// WS-C Step 2b (hard-cap floor): a tile whose resident fragment bytes exceed
/// the full ceiling cannot be split (it is written whole via one `fs::write`),
/// so record a Fatal `3dtiles`/`ceiling_floor` failure and return a typed
/// `OutOfMemory` error — fail fast rather than silently OOM. The message wording
/// is preserved verbatim (tests assert the `ceiling`/`floor` substrings).
fn floor_check(
    largest_tile: usize,
    max_memory_bytes: usize,
    largest_tile_key: (u32, u32, u32, u32),
    collector: &ErrorCollector,
) -> io::Result<()> {
    if largest_tile > max_memory_bytes {
        let (tz, tx, ty, td) = largest_tile_key;
        let tile_id = format!("{}/{}/{}/{}", tz, tx, ty, td);
        collector.record_failure(
            "3dtiles",
            Severity::Fatal,
            &tile_id,
            "ceiling_floor",
            &format!(
                "tile resident {} bytes exceeds memory ceiling {} bytes \
                 (irreducible: a tile is written whole)",
                largest_tile, max_memory_bytes,
            ),
        );
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "ceiling_floor: tile {} resident {} bytes exceeds memory \
                 ceiling {} bytes",
                tile_id, largest_tile, max_memory_bytes,
            ),
        ));
    }
    Ok(())
}

/// Memory-bounded 3D-tiles encode via single-pass tile-key hash-partition spill
/// (GRACE-style external grouping).
///
/// Pass 1: read every ingest shard ONCE and route each fragment by
/// `hash(tile_z, tile_x, tile_y, tile_d)` into one of K on-disk partitions
/// (`redistribute_fragments_to_buckets`, `simplify=false`). Pass 2: encode each
/// partition in isolation (read once, group by tile key, encode). Peak resident
/// is bounded BEFORE materialization — K is sized from the on-disk estimate so
/// one partition targets ~0.4×budget — rather than measured AFTER an over-read,
/// which is what let the former reactive per-zoom resplit loop OOM on its first
/// coarse-estimate batch. I/O is read+write+read (≈3×), K-independent, vs the
/// old K× full re-reads.
///
/// K is corpus-wide: the hash includes `tile_z`, so all zooms are partitioned in
/// one pass (no per-zoom re-reads). `k == 1` (the corpus fits one partition)
/// skips the spill and reads/encodes `frag_dir` directly.
///
/// The irreducible-single-tile floor (`ceiling_floor`) is detected per partition
/// (it is data-dependent — detectable, not preventable). Output GLB bytes are
/// byte-identical to a single-batch encode: same tile grouping, same `frag_cmp`
/// within-tile sort in `_encode_grouped_fragments`, `simplify=false`.
///
/// Returns (tile_count, tile_keys).
fn read_group_simplify_encode(
    frag_dir: &Path,
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    out_dir: &Path,
    xmin: f64, ymin: f64, zmin: f64,
    dx: f64, dy: f64, dz: f64,
    max_zoom: u32,
    base_cells: u32,
    effective_compression: &str,
    max_memory_bytes: usize,
    io_threads: usize,
    collector: &ErrorCollector,
) -> io::Result<(u32, Vec<(u32, u32, u32, u32)>)> {
    // Discover fragment files
    let mut all_paths: Vec<PathBuf> = std::fs::read_dir(frag_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |ext| ext == "mjf"))
        .collect();
    all_paths.sort();

    if all_paths.is_empty() {
        return Ok((0, Vec::new()));
    }

    // Clear any stale spill scratch from a prior (possibly errored) K>1 call on a
    // REUSED generator (EMIT-ALL reuses one generator across generate_3dtiles +
    // generate_parquet), so the gather step never picks up orphaned partitions.
    let _ = std::fs::remove_dir_all(frag_dir.join("buckets"));

    // Single-pass tile-key hash-partition spill (GRACE-style external grouping).
    // K is sized PREVENTIVELY from the on-disk estimate so each partition's
    // resident set fits well under the budget BEFORE it is materialized — unlike
    // the former reactive read-then-measure-then-reread loop, which could OOM on
    // the first over-read of a coarse estimate. Hashing on the full tile key
    // (incl. tile_z) partitions all zooms in one pass, so there are no per-zoom
    // re-reads. (This mirrors the disk×3 / capped-K convention of the NG
    // `generate_neuroglancer_multilod` path; see the resident WARNING below for
    // the rare case where the 3× estimate under-counts.)
    let total_disk: u64 = all_paths
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .sum();
    let effective_budget = ((max_memory_bytes as f64 * 0.8) as usize).max(1);
    // Target each partition at 0.4×budget: leaves headroom for ZSTD expansion
    // beyond the ~3× estimate AND for the encode stage's GLB buffers (which
    // `estimate_bytes` does not count).
    let partition_target = ((effective_budget as f64 * 0.4) as usize).max(1);
    let est_resident = (total_disk as f64 * 3.0) as usize; // ZSTD ~3×
    let k_ideal = est_resident.div_ceil(partition_target).max(1);
    let k = k_ideal.min(256);
    if k_ideal > 256 {
        // NOT silently capped: the corpus is so large vs the budget that even 256
        // partitions each exceed the per-partition target, so peak per partition
        // (~est_resident/256) will run higher than planned. Raise the ceiling
        // (MUDM_MAX_MEMORY_GB) if this approaches physical RAM.
        eprintln!(
            "[encode] WARNING: corpus needs {} partitions for the {}-byte target \
             but K is capped at 256; per-partition peak (~{} bytes) may exceed it.",
            k_ideal, partition_target, est_resident / 256,
        );
    }
    TILES_LAST_PARTITION_COUNT.store(k, Ordering::Relaxed);
    eprintln!(
        "[encode] {} shard files, {:.1} GB on disk → {} partition(s)",
        all_paths.len(),
        total_disk as f64 / (1024.0 * 1024.0 * 1024.0),
        k,
    );

    // Measure → floor-check → record peak → encode one partition's tile groups.
    // Shared by the K==1 fast path and the per-partition loop.
    let encode_groups =
        |groups: ahash::AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>>|
         -> io::Result<(u32, Vec<(u32, u32, u32, u32)>)> {
            if groups.is_empty() {
                return Ok((0, Vec::new()));
            }
            let mut resident: usize = 0;
            let mut largest_tile: usize = 0;
            let mut largest_tile_key = (0u32, 0u32, 0u32, 0u32);
            for (key, frags) in &groups {
                let tile_bytes: usize = frags.iter().map(|f| f.estimate_bytes()).sum();
                resident += tile_bytes;
                if tile_bytes > largest_tile {
                    largest_tile = tile_bytes;
                    largest_tile_key = *key;
                }
            }
            floor_check(largest_tile, max_memory_bytes, largest_tile_key, collector)?;
            if resident > effective_budget {
                // The 3× disk estimate under-counted (data more compressible than
                // assumed, or tile-key hash skew concentrated this partition):
                // peak for this partition runs above plan. Visible, not fatal — it
                // still fits the full ceiling unless floor_check above fired.
                eprintln!(
                    "[encode] WARNING: partition resident {} bytes exceeds the \
                     {}-byte soft budget (compression worse than the 3× estimate \
                     or skewed tile keys); peak this partition is higher than planned.",
                    resident, effective_budget,
                );
            }
            observe_resident_bytes(resident);
            _encode_grouped_fragments(
                groups, tags_registry, out_dir,
                xmin, ymin, zmin, dx, dy, dz,
                max_zoom, base_cells, effective_compression, collector,
            )
        };

    // K==1 fast path: the whole corpus fits one partition — read + group +
    // encode directly, with NO spill write/read pass. Reads in PARALLEL (L1,
    // streaming_review.md — this most-common path was the only serial read):
    // same multiset as the serial read, and `_encode_grouped_fragments`
    // canonicalizes within-tile order, so the GLB bytes are unchanged.
    if k == 1 {
        let groups = Fragment3DReader::from_paths(all_paths)
            .read_all_grouped_parallel(io_threads, true)?;
        let (count, keys) = encode_groups(groups)?;
        eprintln!("[encode] done: {} tiles (single partition, no spill)", count);
        return Ok((count, keys));
    }

    // K>1: spill once into K tile-key partitions (`simplify=false` — the encode
    // stage runs `do_simplify=false`, so fragments pass through verbatim and the
    // output stays byte-identical), then encode each partition in isolation. One
    // partition is resident at a time, so peak ≈ corpus/K, bounded before read.
    let buckets =
        redistribute_fragments_to_buckets(frag_dir, k, max_zoom, base_cells, false)?;

    let mut total_count = 0u32;
    let mut all_tile_keys = Vec::new();
    for (bi, files) in buckets.into_iter().enumerate() {
        if files.is_empty() {
            continue;
        }
        // Bounded to one partition (~corpus/K); read in parallel, group by tile.
        let groups = Fragment3DReader::from_paths(files)
            .read_all_grouped_parallel(io_threads, true)?;
        let (count, keys) = encode_groups(groups)?;
        eprintln!("[encode] partition {}/{}: {} tiles", bi + 1, k, count);
        total_count += count;
        all_tile_keys.extend(keys);
    }

    // Best-effort spill-scratch cleanup (the caller's temp-dir teardown would
    // otherwise reclaim it).
    let _ = std::fs::remove_dir_all(frag_dir.join("buckets"));
    eprintln!("[encode] done: {} tiles across {} partition(s)", total_count, k);

    Ok((total_count, all_tile_keys))
}

/// Shared encoding logic for grouped fragments.
///
/// WS-D D.3: collects per-tile write results in the encode `par_iter` instead of
/// swallowing failures with `.ok()`. On a failed `create_dir_all`/`fs::write`,
/// records a non-fatal `"3dtiles"`/`"write"` failure in the `ErrorCollector` and
/// excludes the tile from the count; the GLB bytes of SUCCESSFUL tiles are
/// unchanged (the encode path is untouched). The returned `tile_keys` is pruned
/// to only the tiles that actually wrote, so `tileset.json` (built from these
/// keys) never references a missing `.glb` (GLB-4).
fn _encode_grouped_fragments(
    groups: AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>>,
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    out_dir: &Path,
    xmin: f64, ymin: f64, zmin: f64,
    dx: f64, dy: f64, dz: f64,
    max_zoom: u32,
    base_cells: u32,
    effective_compression: &str,
    collector: &ErrorCollector,
) -> io::Result<(u32, Vec<(u32, u32, u32, u32)>)> {

    let mut tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = groups.into_iter().collect();

    // WS-C C.4: canonicalize within-tile fragment order by feature_id before
    // encoding. GLB tiles are order-loose (each fragment → one GLB node; the
    // geometry is identical regardless of node order), but the source `groups`
    // come from a DashMap merge of many shards in non-deterministic order, so
    // node order — and therefore the GLB bytes — varied run-to-run and between
    // serial/parallel reads. Sorting by feature_id (mirroring the Parquet
    // read-side sort at `read_chunk_sorted`) makes node order deterministic, so
    // a serial run and a parallel run emit byte-identical .glb files. This
    // changes ONLY node ordering, never geometry/accessors/encode logic.
    for (_k, frags) in tiles.iter_mut() {
        // frag_cmp leads with feature_id (strict refinement of the old key), so
        // this cannot reorder distinct features (no synthetic re-bake) but also
        // breaks ties between a feature's own multiple fragments in a tile —
        // making GLB node order deterministic on real data.
        frags.sort_by(crate::fragment::frag_cmp);
    }

    // Encode the fattest tiles first (load balancing). The outer ordering of
    // `tiles` does not affect any single tile's bytes — only the within-tile
    // `frags` order (canonicalized above) does.
    tiles.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

    const INNER_PAR_THRESHOLD: usize = 16;

    // Collect (tile_key, ok) so failed tiles can be pruned from tile_keys.
    let written: Vec<((u32, u32, u32, u32), bool)> = tiles.par_iter()
        .map(|((tz, tx, ty, td), frags)| {
            let (tz, tx, ty, td) = (*tz, *tx, *ty, *td);
            // Simplification already done during redistribution — skip here
            let do_simplify = false;

            let features: Vec<GlbFeature> = if frags.len() >= INNER_PAR_THRESHOLD {
                frags.par_iter().filter_map(|frag| {
                    fragment_to_glb_feature(
                        frag, tags_registry, xmin, ymin, zmin, dx, dy, dz,
                        do_simplify, max_zoom, base_cells, tz,
                    )
                }).collect()
            } else {
                frags.iter().filter_map(|frag| {
                    fragment_to_glb_feature(
                        frag, tags_registry, xmin, ymin, zmin, dx, dy, dz,
                        do_simplify, max_zoom, base_cells, tz,
                    )
                }).collect()
            };

            let data = match effective_compression {
                "draco" => encoder_glb::encode_glb_draco(&features, 50),
                "meshopt" => encoder_glb::encode_glb_meshopt(&features, 50),
                // meshopt-u16 quick win (doc §7.5): KHR_mesh_quantization positions.
                // "meshopt-q" defaults to q14 (gltfpack/Draco-GLB convention,
                // visually lossless for these surfaces); suffix selects precision.
                "meshopt-q" | "meshopt-q14" => encoder_glb::encode_glb_meshopt_quantized(&features, 50, 14),
                "meshopt-q16" => encoder_glb::encode_glb_meshopt_quantized(&features, 50, 16),
                "meshopt-q10" => encoder_glb::encode_glb_meshopt_quantized(&features, 50, 10),
                _ => encoder_glb::encode_glb(&features),
            };
            let tile_path = out_dir
                .join(tz.to_string())
                .join(tx.to_string())
                .join(ty.to_string())
                .join(format!("{}.glb", td));
            let tile_id = format!("{}/{}/{}/{}.glb", tz, tx, ty, td);

            // Checked dir-create + write. A failure is non-fatal (skip the tile,
            // continue the rest); recorded as data + a flag inside the rayon
            // pool — NO PyErr here (collect-then-raise discipline; this path is
            // non-fatal so the outer frame just prunes).
            if let Some(parent) = tile_path.parent() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    collector.record_failure(
                        "3dtiles", Severity::NonFatal, &tile_id, "write", &e.to_string(),
                    );
                    return ((tz, tx, ty, td), false);
                }
            }
            if let Err(e) = std::fs::write(&tile_path, &data) {
                collector.record_failure(
                    "3dtiles", Severity::NonFatal, &tile_id, "write", &e.to_string(),
                );
                return ((tz, tx, ty, td), false);
            }
            collector.inc_ok();
            ((tz, tx, ty, td), true)
        })
        .collect();

    // Count only successful writes; prune failed tile keys so tileset.json
    // never references a missing .glb.
    let mut tile_keys: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(written.len());
    let mut count = 0u32;
    for (key, ok) in &written {
        if *ok {
            count += 1;
            tile_keys.push(*key);
        }
    }

    Ok((count, tile_keys))
}

// ---------------------------------------------------------------------------
// Parquet data collection (pure Rust, no GIL)
// ---------------------------------------------------------------------------

/// One row in the Parquet output — one fragment (feature × tile).
struct ParquetRow {
    zoom: u8,
    tile_x: u16,
    tile_y: u16,
    tile_d: u16,
    feature_id: FeatureId,
    geom_type: u8,
    positions: Vec<u8>,  // raw LE float32 bytes [x,y,z,...]
    indices: Vec<u8>,    // raw LE uint32 bytes
}

/// Process all tile groups into ParquetRow structs.
///
/// For TIN/PolyhedralSurface at non-max zoom, applies vertex clustering
/// (same algorithm as `encode_glb_tile_from_fragments`). At max_zoom,
/// writes per-face vertices directly. Lines and points are transformed
/// to world coords without clustering.
// --- transform profiling (CPU-time sums across threads; gated by MUDM_NATIVE_PROFILE) ---
static PROF_GEOM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_QEM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_SERIALIZE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn collect_parquet_rows(
    tiles: &[((u32, u32, u32, u32), Vec<Fragment3D>)],
    world_bounds: &(f64, f64, f64, f64, f64, f64),
    max_zoom: u32,
    base_cells: u32,
) -> Vec<ParquetRow> {
    let (xmin, ymin, zmin, xmax, ymax, zmax) = *world_bounds;
    let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
    let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
    let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

    // Flatten to FRAGMENT-level work items so the heavy QEM fragments that
    // concentrate in fat coarse-zoom tiles get work-stolen across all cores
    // (tile-level par_iter only reached ~20x/80 from load imbalance). Row order
    // is free: run_native_partitioned partitions by zoom and the equivalence
    // tests canonical-sort, so per-fragment scheduling order does not matter.
    let work: Vec<((u32, u32, u32, u32), &Fragment3D)> = tiles
        .iter()
        .flat_map(|(k, frags)| frags.iter().map(move |f| (*k, f)))
        .collect();

    work.par_iter()
        .filter_map(|&((tz, tx, ty, td), frag)| {
            let do_simplify = tz < max_zoom;
            let n_verts = frag.z.len();
            if n_verts == 0 {
                return None;
            }

            let _tg = std::time::Instant::now();
            let (pos_f32, idx_u32) = match frag.geom_type {
                5 | 4 => {
                    // TIN / PolyhedralSurface
                    let rls: Vec<usize> = if frag.ring_lengths.is_empty() {
                        vec![n_verts]
                    } else {
                        frag.ring_lengths.iter().map(|&r| r as usize).collect()
                    };
                    let n_faces = rls.len();
                    let do_simplify_this = do_simplify && n_faces > 4;

                    if do_simplify_this {
                        parquet_tin_simplified(
                            frag, &rls, n_verts,
                            xmin, ymin, zmin, dx, dy, dz,
                            base_cells, tz, max_zoom,
                        )
                    } else {
                        parquet_tin_direct(
                            frag, &rls, n_verts,
                            xmin, ymin, zmin, dx, dy, dz,
                        )
                    }
                }
                2 => {
                    // LineString
                    let mut positions: Vec<f32> = Vec::with_capacity(n_verts * 3);
                    let mut indices: Vec<u32> = Vec::with_capacity(n_verts.saturating_sub(1) * 2);
                    for i in 0..n_verts {
                        positions.push((xmin + frag.xy[i * 2] as f64 * dx) as f32);
                        positions.push((ymin + frag.xy[i * 2 + 1] as f64 * dy) as f32);
                        positions.push((zmin + frag.z[i] as f64 * dz) as f32);
                    }
                    for i in 0..n_verts.saturating_sub(1) {
                        indices.push(i as u32);
                        indices.push((i + 1) as u32);
                    }
                    (positions, indices)
                }
                1 => {
                    // Point
                    let mut positions: Vec<f32> = Vec::with_capacity(n_verts * 3);
                    for i in 0..n_verts {
                        positions.push((xmin + frag.xy[i * 2] as f64 * dx) as f32);
                        positions.push((ymin + frag.xy[i * 2 + 1] as f64 * dy) as f32);
                        positions.push((zmin + frag.z[i] as f64 * dz) as f32);
                    }
                    (positions, Vec::new())
                }
                _ => return None,
            };
            PROF_GEOM_NS.fetch_add(
                _tg.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            if pos_f32.is_empty() {
                return None;
            }

            // Convert to LE bytes
            let _ts = std::time::Instant::now();
            let pos_bytes: Vec<u8> = pos_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
            let idx_bytes: Vec<u8> = idx_u32.iter().flat_map(|i| i.to_le_bytes()).collect();
            PROF_SERIALIZE_NS.fetch_add(
                _ts.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            Some(ParquetRow {
                zoom: tz as u8,
                tile_x: tx as u16,
                tile_y: ty as u16,
                tile_d: td as u16,
                feature_id: frag.feature_id,
                geom_type: frag.geom_type,
                positions: pos_bytes,
                indices: idx_bytes,
            })
        })
        .collect()
}

/// TIN mesh processing with QEM simplification (coarse zoom levels).
/// Builds an indexed mesh via `parquet_tin_direct`, then applies QEM.
fn parquet_tin_simplified(
    frag: &Fragment3D,
    rls: &[usize],
    n_verts: usize,
    xmin: f64, ymin: f64, zmin: f64,
    dx: f64, dy: f64, dz: f64,
    base_cells: u32, zoom: u32, max_zoom: u32,
) -> (Vec<f32>, Vec<u32>) {
    let (positions, indices) = parquet_tin_direct(
        frag, rls, n_verts,
        xmin, ymin, zmin, dx, dy, dz,
    );

    if indices.len() <= 12 {
        return (positions, indices);
    }

    let target_idx = simplify::compute_target_index_count(
        base_cells, zoom, max_zoom, indices.len(),
    );
    let target_tris = target_idx / 3;
    let _tq = std::time::Instant::now();
    let (sp, mut si) = simplify::simplify_mesh(&positions, &indices, target_tris);
    PROF_QEM_NS.fetch_add(
        _tq.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    filter_oversized_triangles(&sp, &mut si, tile_max_edge_sq_world(base_cells, zoom, dx, dy, dz));
    (sp, si)
}

/// TIN mesh processing without simplification (max_zoom level).
/// Deduplicates shared vertices via position hash map for indexed mesh output.
fn parquet_tin_direct(
    frag: &Fragment3D,
    rls: &[usize],
    n_verts: usize,
    xmin: f64, ymin: f64, zmin: f64,
    dx: f64, dy: f64, dz: f64,
) -> (Vec<f32>, Vec<u32>) {
    let mut vertex_map: AHashMap<(u32, u32, u32), u32> = AHashMap::new();
    let mut positions: Vec<f32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut offset = 0usize;

    for &rl in rls {
        let nv = if rl >= 4 { 3 } else { rl };
        if nv == 3 && offset + 2 < n_verts {
            for vi_off in 0..3 {
                let vi = offset + vi_off;
                let wx = (xmin + frag.xy[vi * 2] as f64 * dx) as f32;
                let wy = (ymin + frag.xy[vi * 2 + 1] as f64 * dy) as f32;
                let wz = (zmin + frag.z[vi] as f64 * dz) as f32;
                let key = (wx.to_bits(), wy.to_bits(), wz.to_bits());
                let idx = match vertex_map.get(&key) {
                    Some(&idx) => idx,
                    None => {
                        let idx = (positions.len() / 3) as u32;
                        vertex_map.insert(key, idx);
                        positions.push(wx);
                        positions.push(wy);
                        positions.push(wz);
                        idx
                    }
                };
                indices.push(idx);
            }
        }
        offset += rl;
    }

    (positions, indices)
}

/// Build the 9-column (+`row_count`) Python dict for one Parquet batch.
///
/// Factored out of `_next_parquet_batch` so the serial and parallel batch
/// methods emit a byte-identical column layout. Callers run `collect_parquet_rows`
/// (GIL-released) first, then call this with the GIL held to materialise the dict.
fn build_batch_dict(
    py: Python<'_>,
    rows: &[ParquetRow],
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
) -> PyResult<PyObject> {
    let n = rows.len();

    let zoom_list = pyo3::types::PyList::empty(py);
    let tx_list = pyo3::types::PyList::empty(py);
    let ty_list = pyo3::types::PyList::empty(py);
    let td_list = pyo3::types::PyList::empty(py);
    let fid_list = pyo3::types::PyList::empty(py);
    let gt_list = pyo3::types::PyList::empty(py);
    let pos_list = pyo3::types::PyList::empty(py);
    let idx_list = pyo3::types::PyList::empty(py);
    let tags_list = pyo3::types::PyList::empty(py);

    for row in rows {
        zoom_list.append(row.zoom)?;
        tx_list.append(row.tile_x)?;
        ty_list.append(row.tile_y)?;
        td_list.append(row.tile_d)?;
        fid_list.append(row.feature_id)?;
        gt_list.append(row.geom_type)?;
        pos_list.append(pyo3::types::PyBytes::new(py, &row.positions))?;
        idx_list.append(pyo3::types::PyBytes::new(py, &row.indices))?;

        let tag_pairs = pyo3::types::PyList::empty(py);
        if let Some(tags) = tags_registry.get(&row.feature_id) {
            for (k, v) in tags {
                let vs = match v {
                    TagValue::Str(s) => s.clone(),
                    TagValue::Int(i) => i.to_string(),
                    TagValue::Float(f) => f.to_string(),
                    TagValue::Bool(b) => b.to_string(),
                };
                tag_pairs.append((k.as_str(), vs.as_str()))?;
            }
        }
        tags_list.append(tag_pairs)?;
    }

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("zoom", zoom_list)?;
    dict.set_item("tile_x", tx_list)?;
    dict.set_item("tile_y", ty_list)?;
    dict.set_item("tile_d", td_list)?;
    dict.set_item("feature_id", fid_list)?;
    dict.set_item("geom_type", gt_list)?;
    dict.set_item("positions", pos_list)?;
    dict.set_item("indices", idx_list)?;
    dict.set_item("tags", tags_list)?;
    dict.set_item("row_count", n)?;

    Ok(dict.into())
}

/// Build an Arrow `RecordBatch` for one Parquet batch ENTIRELY in Rust — no GIL,
/// no per-row Python calls, and `positions`/`indices` written straight into Arrow
/// `LargeBinary` buffers (eliminating the `PyBytes` + `pa.array(list)` copies of
/// the dict bridge). Schema matches the Python `_parquet_schema()`: zoom u8,
/// tile_x/y/d u16, feature_id u64, geom_type u8, positions/indices LargeBinary,
/// tags Map(entries{key:utf8, value:utf8}). Map child field names are
/// `entries/key/value` to match pyarrow's `pa.map_(utf8,utf8)` default (NOT
/// arrow-rs's `entries/keys/values`). Tag stringification is identical to
/// `build_batch_dict`, so output is byte-identical modulo row order.
fn build_batch_recordbatch(
    rows: &[ParquetRow],
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
) -> Result<arrow::record_batch::RecordBatch, String> {
    use arrow::array::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    let zoom: UInt8Array = rows.iter().map(|r| Some(r.zoom)).collect();
    let tile_x: UInt16Array = rows.iter().map(|r| Some(r.tile_x)).collect();
    let tile_y: UInt16Array = rows.iter().map(|r| Some(r.tile_y)).collect();
    let tile_d: UInt16Array = rows.iter().map(|r| Some(r.tile_d)).collect();
    let feature_id: UInt64Array = rows.iter().map(|r| Some(r.feature_id)).collect();
    let geom_type: UInt8Array = rows.iter().map(|r| Some(r.geom_type)).collect();
    let positions: LargeBinaryArray = rows.iter().map(|r| Some(r.positions.as_slice())).collect();
    let indices: LargeBinaryArray = rows.iter().map(|r| Some(r.indices.as_slice())).collect();

    // Map child field names matching pyarrow's default (entries/key/value).
    let field_names = MapFieldNames {
        entry: "entries".to_string(),
        key: "key".to_string(),
        value: "value".to_string(),
    };
    let mut map_builder =
        MapBuilder::new(Some(field_names), StringBuilder::new(), StringBuilder::new());
    for row in rows {
        if let Some(tags) = tags_registry.get(&row.feature_id) {
            for (k, v) in tags {
                map_builder.keys().append_value(k);
                match v {
                    TagValue::Str(s) => map_builder.values().append_value(s),
                    TagValue::Int(i) => map_builder.values().append_value(i.to_string()),
                    TagValue::Float(f) => map_builder.values().append_value(f.to_string()),
                    TagValue::Bool(b) => map_builder.values().append_value(b.to_string()),
                }
            }
        }
        map_builder.append(true).map_err(|e| format!("map build: {}", e))?;
    }
    let tags_arr = map_builder.finish();

    // Fields nullable=true to match pyarrow `pa.field` defaults; arrays are
    // non-null which is valid under nullable fields. tags DataType is taken
    // from the built array so schema and array always agree.
    let schema = Schema::new(vec![
        Field::new("zoom", DataType::UInt8, true),
        Field::new("tile_x", DataType::UInt16, true),
        Field::new("tile_y", DataType::UInt16, true),
        Field::new("tile_d", DataType::UInt16, true),
        Field::new("feature_id", DataType::UInt64, true),
        Field::new("geom_type", DataType::UInt8, true),
        Field::new("positions", DataType::LargeBinary, true),
        Field::new("indices", DataType::LargeBinary, true),
        Field::new("tags", tags_arr.data_type().clone(), true),
    ]);

    let columns: Vec<ArrayRef> = vec![
        Arc::new(zoom),
        Arc::new(tile_x),
        Arc::new(tile_y),
        Arc::new(tile_d),
        Arc::new(feature_id),
        Arc::new(geom_type),
        Arc::new(positions),
        Arc::new(indices),
        Arc::new(tags_arr),
    ];
    arrow::record_batch::RecordBatch::try_new(Arc::new(schema), columns)
        .map_err(|e| format!("RecordBatch: {}", e))
}

/// Like `build_batch_recordbatch` but WITHOUT the `zoom` column — for the
/// partitioned writer where zoom is encoded in the `zoom=N/` directory name
/// (matches Python `_parquet_schema_no_zoom()`). 8 columns; Map child names
/// `entries/key/value`; nullable=true; identical tag stringification.
fn build_batch_no_zoom(
    rows: &[ParquetRow],
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
) -> Result<arrow::record_batch::RecordBatch, String> {
    use arrow::array::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    let tile_x: UInt16Array = rows.iter().map(|r| Some(r.tile_x)).collect();
    let tile_y: UInt16Array = rows.iter().map(|r| Some(r.tile_y)).collect();
    let tile_d: UInt16Array = rows.iter().map(|r| Some(r.tile_d)).collect();
    let feature_id: UInt64Array = rows.iter().map(|r| Some(r.feature_id)).collect();
    let geom_type: UInt8Array = rows.iter().map(|r| Some(r.geom_type)).collect();
    let positions: LargeBinaryArray = rows.iter().map(|r| Some(r.positions.as_slice())).collect();
    let indices: LargeBinaryArray = rows.iter().map(|r| Some(r.indices.as_slice())).collect();

    let field_names = MapFieldNames {
        entry: "entries".to_string(),
        key: "key".to_string(),
        value: "value".to_string(),
    };
    let mut map_builder =
        MapBuilder::new(Some(field_names), StringBuilder::new(), StringBuilder::new());
    for row in rows {
        if let Some(tags) = tags_registry.get(&row.feature_id) {
            for (k, v) in tags {
                map_builder.keys().append_value(k);
                match v {
                    TagValue::Str(s) => map_builder.values().append_value(s),
                    TagValue::Int(i) => map_builder.values().append_value(i.to_string()),
                    TagValue::Float(f) => map_builder.values().append_value(f.to_string()),
                    TagValue::Bool(b) => map_builder.values().append_value(b.to_string()),
                }
            }
        }
        map_builder.append(true).map_err(|e| format!("map build: {}", e))?;
    }
    let tags_arr = map_builder.finish();

    let schema = Schema::new(vec![
        Field::new("tile_x", DataType::UInt16, true),
        Field::new("tile_y", DataType::UInt16, true),
        Field::new("tile_d", DataType::UInt16, true),
        Field::new("feature_id", DataType::UInt64, true),
        Field::new("geom_type", DataType::UInt8, true),
        Field::new("positions", DataType::LargeBinary, true),
        Field::new("indices", DataType::LargeBinary, true),
        Field::new("tags", tags_arr.data_type().clone(), true),
    ]);

    let columns: Vec<ArrayRef> = vec![
        Arc::new(tile_x),
        Arc::new(tile_y),
        Arc::new(tile_d),
        Arc::new(feature_id),
        Arc::new(geom_type),
        Arc::new(positions),
        Arc::new(indices),
        Arc::new(tags_arr),
    ];
    arrow::record_batch::RecordBatch::try_new(Arc::new(schema), columns)
        .map_err(|e| format!("RecordBatch: {}", e))
}

/// `WriterProperties` for the native partitioned writer. CRITICAL: parquet-rs
/// `Compression::ZSTD(Default)` is level 1; the Python path uses level 3, so we
/// set `ZstdLevel(3)` explicitly. Dictionary encoding is disabled on the raw
/// geometry blobs (positions/indices) to bound writer memory and speed encode;
/// it stays on (default) for the small int/tag columns.
fn native_writer_props(
    compression: &str,
    compression_level: i32,
) -> Result<parquet::file::properties::WriterProperties, String> {
    use parquet::basic::{Compression, ZstdLevel};
    use parquet::file::properties::WriterProperties;
    use parquet::schema::types::ColumnPath;

    let comp = match compression {
        "zstd" => Compression::ZSTD(
            ZstdLevel::try_new(compression_level).map_err(|e| format!("zstd level: {}", e))?,
        ),
        "lz4" => Compression::LZ4_RAW,
        "snappy" => Compression::SNAPPY,
        _ => Compression::UNCOMPRESSED,
    };
    Ok(WriterProperties::builder()
        .set_compression(comp)
        .set_column_dictionary_enabled(ColumnPath::from("positions"), false)
        .set_column_dictionary_enabled(ColumnPath::from("indices"), false)
        .build())
}

/// Rust analogue of Python `_RotatingWriter`: appends row batches to
/// `{dir}/part_{idx:03}.mu.parquet`, rotating to a new part when the current part's
/// cumulative uncompressed-binary bytes would exceed `max_file_bytes`. State
/// persists across shard chunks, so one part file may span multiple chunks.
///
/// Wired into `run_native_partitioned` as the per-zoom CROSS-CHUNK accumulator:
/// one open writer per zoom, so part files span byte-chunks and rotate only when
/// cumulative bytes exceed `max_file_bytes`. This is the de-fragmentation fix —
/// it replaces the old per-chunk grain-64 split (`consume_chunk`) that emitted a
/// fresh part set for every chunk (yielding tens of thousands of tiny parts).
struct RotatingWriterRs {
    dir: std::path::PathBuf,
    schema: std::sync::Arc<arrow::datatypes::Schema>,
    props: std::sync::Arc<parquet::file::properties::WriterProperties>,
    max_file_bytes: u64,
    /// Byte target for the IN-MEMORY row group; the writer flushes the current
    /// row group once it reaches this, bounding resident RAM (the parquet
    /// ArrowWriter otherwise only auto-flushes by ROW COUNT, default ~1M).
    row_group_target: u64,
    idx: u32,
    cum_bytes: u64,
    /// Uncompressed-binary bytes buffered in the CURRENT (un-flushed) row group,
    /// persisted across chunk writes so cross-chunk accumulation stays bounded.
    rg_bytes: u64,
    writer: Option<parquet::arrow::ArrowWriter<std::fs::File>>,
}

impl RotatingWriterRs {
    fn new(
        dir: std::path::PathBuf,
        schema: std::sync::Arc<arrow::datatypes::Schema>,
        props: std::sync::Arc<parquet::file::properties::WriterProperties>,
        max_file_bytes: u64,
    ) -> Self {
        // Row-group byte target: bounds in-memory buffering (128 MB default;
        // env-overridable for tuning/tests).
        let row_group_target = std::env::var("MUDM_PARQUET_ROW_GROUP_BYTES")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(128 * 1024 * 1024);
        Self {
            dir, schema, props, max_file_bytes, row_group_target,
            idx: 0, cum_bytes: 0, rg_bytes: 0, writer: None,
        }
    }

    /// Write one zoom's rows for one chunk, rotating first if the current part
    /// would exceed `max_file_bytes` (never rotates on the first write).
    fn write(
        &mut self,
        rows: &[ParquetRow],
        tags: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    ) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        // Uncompressed binary size (mirrors Python `_estimate_binary_bytes`).
        let batch_bytes: u64 = rows
            .iter()
            .map(|r| (r.positions.len() + r.indices.len()) as u64)
            .sum();

        if self.writer.is_some()
            && self.cum_bytes > 0
            && self.cum_bytes + batch_bytes > self.max_file_bytes
        {
            if let Some(w) = self.writer.take() {
                w.close().map_err(|e| format!("close part: {}", e))?;
            }
            self.idx += 1;
            self.cum_bytes = 0;
            self.rg_bytes = 0; // new file -> fresh row group
        }
        if self.writer.is_none() {
            std::fs::create_dir_all(&self.dir)
                .map_err(|e| format!("mkdir {}: {}", self.dir.display(), e))?;
            // muDM tile-geometry parquet (custom schema, NOT GeoParquet) — see mudm-data .mu.parquet convention
            let path = self.dir.join(format!("part_{:03}.mu.parquet", self.idx));
            let file = std::fs::File::create(&path)
                .map_err(|e| format!("create {}: {}", path.display(), e))?;
            let w = parquet::arrow::ArrowWriter::try_new(
                file,
                self.schema.clone(),
                Some((*self.props).clone()),
            )
            .map_err(|e| format!("ArrowWriter: {}", e))?;
            self.writer = Some(w);
        }

        // Bound the IN-MEMORY row group by BYTES. The parquet ArrowWriter only
        // auto-flushes a row group by ROW COUNT (default ~1,048,576); for large-
        // binary mesh rows that buffers GBs before any flush, and file rotation
        // only fires BETWEEN write() calls — so without this a single chunk's
        // zoom rows could buffer multi-GB per open writer (the finest-zoom OOM
        // class). `rg_bytes` persists across chunk writes, so we flush the row
        // group once cumulative bytes reach `target` (also keeping each
        // RecordBatch under the 1.5 GB LargeBinary offset guard). Deterministic:
        // the single ordered consumer feeds a fixed row sequence -> fixed flush
        // boundaries -> thread-count-independent part bytes.
        const SUB_LIMIT: u64 = 1_500_000_000;
        let target = self.row_group_target.min(SUB_LIMIT).max(1);
        let mut rg = self.rg_bytes;
        {
            let w = self.writer.as_mut().unwrap();
            let mut start = 0usize;
            for i in 0..rows.len() {
                let rb = (rows[i].positions.len() + rows[i].indices.len()) as u64;
                if rg > 0 && rg + rb > target {
                    if start < i {
                        let batch = build_batch_no_zoom(&rows[start..i], tags)?;
                        w.write(&batch).map_err(|e| format!("write: {}", e))?;
                        start = i;
                    }
                    w.flush().map_err(|e| format!("flush row group: {}", e))?;
                    rg = 0;
                }
                rg += rb;
            }
            if start < rows.len() {
                let batch = build_batch_no_zoom(&rows[start..], tags)?;
                w.write(&batch).map_err(|e| format!("write: {}", e))?;
            }
        }
        self.rg_bytes = rg;
        self.cum_bytes += batch_bytes;
        Ok(())
    }

    fn close(&mut self) -> Result<(), String> {
        if let Some(w) = self.writer.take() {
            w.close().map_err(|e| format!("close: {}", e))?;
        }
        Ok(())
    }
}

impl Drop for RotatingWriterRs {
    /// Best-effort finalize so a mid-run error (which skips the explicit close
    /// loop in `run_native_partitioned`) cannot leave a footerless / unreadable
    /// part file on disk. The parquet footer is written ONLY by ArrowWriter::close
    /// — without this, a dropped-while-open writer yields a corrupt file. Errors
    /// during unwind are unrecoverable, so they're swallowed; the normal path
    /// still calls close() explicitly to surface real write errors.
    fn drop(&mut self) {
        if let Some(w) = self.writer.take() {
            let _ = w.close();
        }
    }
}

/// Drive the WHOLE partitioned consolidation in Rust (sequential chunks; Step 5
/// adds internal read/write overlap). For each byte-budgeted shard chunk:
/// parallel-read (`read_all_grouped_parallel`) → transform (`collect_parquet_rows`)
/// → partition rows by zoom → write each zoom's rows to its persistent
/// `RotatingWriterRs` in PARALLEL (lever-A: one ArrowWriter per zoom, moved onto
/// a rayon task). Writers persist across chunks so part files span chunks.
/// Returns total rows. Output: `{output_dir}/zoom=N/part_NNN.parquet`.
/// Read one shard chunk in parallel and group+sort its fragments per tile.
/// The per-tile sort_by_key(feature_id) is part of READ output (groups come
/// unordered from the DashMap) and is done here while cache-hot.
fn read_chunk_sorted(
    chunk: Vec<PathBuf>,
    io_threads: usize,
) -> Result<Vec<((u32, u32, u32, u32), Vec<Fragment3D>)>, String> {
    let reader = Fragment3DReader::from_paths(chunk);
    let mut tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = reader
        .read_all_grouped_parallel(io_threads, true)
        .map_err(|e| e.to_string())?
        .into_iter()
        .collect();
    // H1a (streaming_review.md): canonicalize the TILE order too. The map
    // iterates in ahash order, which is seeded per-instance — random per run —
    // and parquet row order is tile order × within-tile order, so sorting only
    // within tiles left the emitted row order nondeterministic run-to-run.
    tiles.sort_by_key(|(k, _)| *k);
    for (_k, v) in tiles.iter_mut() {
        v.sort_by(crate::fragment::frag_cmp);
    }
    Ok(tiles)
}

/// Transform one chunk's tiles -> rows, partition by zoom, and write each zoom's
/// rows as parallel part files (parallel ZSTD). Mutates `part_counter`
/// (deterministic, single-caller) and returns the chunk's row count. The
/// `into_par_iter()` write uses the CURRENT rayon pool (the dedicated consumer
/// pool when overlapping). Byte-identical to the sequential write path: the
/// part SPLITTING uses a fixed grain (H1b) and the input `tiles` arrive fully
/// canonicalized (H1a), so neither thread count nor branch affects the bytes.
///
/// SUPERSEDED by `consume_chunk_rotating` (cross-chunk de-fragmentation): this
/// per-chunk split emitted a fresh part set for every byte-chunk (the tens-of-
/// thousands-of-tiny-parts root cause). Retained for reference / the grain logic.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn consume_chunk(
    tiles: &[((u32, u32, u32, u32), Vec<Fragment3D>)],
    out: &std::path::Path,
    schema: &std::sync::Arc<arrow::datatypes::Schema>,
    props: &std::sync::Arc<parquet::file::properties::WriterProperties>,
    tags: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    world_bounds: (f64, f64, f64, f64, f64, f64),
    max_zoom: u32,
    base_cells: u32,
    max_file_bytes: u64,
    part_counter: &mut std::collections::HashMap<u32, u32>,
) -> Result<u64, String> {
    use rayon::prelude::*;
    use std::collections::HashMap as StdHashMap;

    let rows = collect_parquet_rows(tiles, &world_bounds, max_zoom, base_cells);
    if rows.is_empty() {
        return Ok(0);
    }
    let mut by_zoom: StdHashMap<u32, Vec<ParquetRow>> = StdHashMap::new();
    for r in rows {
        by_zoom.entry(r.zoom as u32).or_default().push(r);
    }
    let total_bytes: u64 = by_zoom
        .values()
        .flat_map(|v| v.iter())
        .map(|r| (r.positions.len() + r.indices.len()) as u64)
        .sum::<u64>()
        .max(1);
    // H1b (streaming_review.md): part-splitting must be CONTENT-deterministic.
    // This previously used rayon::current_num_threads(), which differs between
    // the overlap branch (the (cores − read_k)-wide consumer pool) and the
    // serial branch (the global pool), and varies with RAYON_NUM_THREADS — so
    // part boundaries/numbering changed with the thread count whenever the
    // parallelism term was binding (zoom bytes ≥ 16 MB × cores). A fixed
    // splitting grain keeps the file layout identical everywhere; the parallel
    // write below still uses however many threads actually exist (scheduling
    // is free — the SLICING is what must be stable).
    const PART_SPLIT_GRAIN: u64 = 64;
    let grain = PART_SPLIT_GRAIN;
    let mut zoom_vecs: Vec<(u32, Vec<ParquetRow>)> = by_zoom.into_iter().collect();
    zoom_vecs.sort_by_key(|(z, _)| *z);

    let mut work: Vec<(u32, u32, &[ParquetRow])> = Vec::new();
    for (z, zrows) in &zoom_vecs {
        if zrows.is_empty() {
            continue;
        }
        let zbytes: u64 = zrows
            .iter()
            .map(|r| (r.positions.len() + r.indices.len()) as u64)
            .sum();
        const MIN_PART_BYTES: u64 = 16 * 1024 * 1024;
        let by_parallel = (grain * zbytes + total_bytes - 1) / total_bytes;
        let by_size = (zbytes + max_file_bytes.max(1) - 1) / max_file_bytes.max(1);
        let cap_minsize = (zbytes / MIN_PART_BYTES).max(1);
        let n_parts = by_parallel
            .max(by_size)
            .max(1)
            .min(cap_minsize)
            .min(zrows.len() as u64) as usize;
        let per = (zrows.len() + n_parts - 1) / n_parts;
        let counter = part_counter.entry(*z).or_insert(0);
        let mut s = 0usize;
        while s < zrows.len() {
            let e = (s + per).min(zrows.len());
            work.push((*z, *counter, &zrows[s..e]));
            *counter += 1;
            s = e;
        }
    }

    let results: Vec<Result<u64, String>> = work
        .into_par_iter()
        .map(|(z, idx, slice)| {
            let dir = out.join(format!("zoom={}", z));
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
            // muDM tile-geometry parquet (custom schema, NOT GeoParquet) — see mudm-data .mu.parquet convention
            let path = dir.join(format!("part_{:03}.mu.parquet", idx));
            let batch = build_batch_no_zoom(slice, tags)?;
            let file = std::fs::File::create(&path)
                .map_err(|e| format!("create {}: {}", path.display(), e))?;
            let mut w = parquet::arrow::ArrowWriter::try_new(
                file,
                schema.clone(),
                Some((**props).clone()),
            )
            .map_err(|e| format!("ArrowWriter: {}", e))?;
            w.write(&batch).map_err(|e| format!("write: {}", e))?;
            w.close().map_err(|e| format!("close: {}", e))?;
            Ok(slice.len() as u64)
        })
        .collect();
    let mut chunk_total = 0u64;
    for r in results {
        chunk_total += r?;
    }
    Ok(chunk_total)
}

/// Transform one chunk's tiles -> rows, partition by zoom, and APPEND each zoom's
/// rows to its PERSISTENT `RotatingWriterRs` in `writers` (one open writer per
/// zoom, kept across all chunks). Part files therefore span chunks and rotate
/// only when a zoom's cumulative bytes exceed `max_file_bytes` — this is the
/// de-fragmentation fix (replaces `consume_chunk`'s fresh per-chunk part set).
///
/// Determinism: the single ORDERED consumer feeds chunks in fixed order and
/// `tiles` arrive canonicalized (H1a), so each per-zoom writer sees a stable row
/// sequence -> stable part bytes, independent of thread count (the H1b property,
/// now via accumulation rather than a fixed grain). Bounded memory: peak resident
/// is the current chunk plus one in-flight row group (bounded by `row_group_target`,
/// 128 MB default, of source bytes) per open zoom writer — independent of chunk count.
#[allow(clippy::too_many_arguments)]
fn consume_chunk_rotating(
    tiles: &[((u32, u32, u32, u32), Vec<Fragment3D>)],
    out: &std::path::Path,
    schema: &std::sync::Arc<arrow::datatypes::Schema>,
    props: &std::sync::Arc<parquet::file::properties::WriterProperties>,
    tags: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    world_bounds: (f64, f64, f64, f64, f64, f64),
    max_zoom: u32,
    base_cells: u32,
    max_file_bytes: u64,
    writers: &mut std::collections::HashMap<u32, RotatingWriterRs>,
) -> Result<u64, String> {
    use std::collections::HashMap as StdHashMap;

    let rows = collect_parquet_rows(tiles, &world_bounds, max_zoom, base_cells);
    if rows.is_empty() {
        return Ok(0);
    }
    let mut by_zoom: StdHashMap<u32, Vec<ParquetRow>> = StdHashMap::new();
    for r in rows {
        by_zoom.entry(r.zoom as u32).or_default().push(r);
    }
    // Deterministic zoom order (mirrors consume_chunk's canonical ordering).
    let mut zoom_vecs: Vec<(u32, Vec<ParquetRow>)> = by_zoom.into_iter().collect();
    zoom_vecs.sort_by_key(|(z, _)| *z);

    let mut chunk_total = 0u64;
    for (z, zrows) in &zoom_vecs {
        if zrows.is_empty() {
            continue;
        }
        let w = writers.entry(*z).or_insert_with(|| {
            RotatingWriterRs::new(
                out.join(format!("zoom={}", z)),
                schema.clone(),
                props.clone(),
                max_file_bytes,
            )
        });
        w.write(zrows, tags)?;
        chunk_total += zrows.len() as u64;
    }
    Ok(chunk_total)
}

#[allow(clippy::too_many_arguments)]
fn run_native_partitioned(
    shard_paths: Vec<PathBuf>,
    output_dir: &str,
    world_bounds: (f64, f64, f64, f64, f64, f64),
    max_zoom: u32,
    base_cells: u32,
    io_threads: usize,
    tags: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    max_batch_bytes: usize,
    max_file_bytes: u64,
    props: std::sync::Arc<parquet::file::properties::WriterProperties>,
    overlap_read: bool,
    channel_cap: usize,
) -> Result<u64, String> {
    use std::collections::HashMap as StdHashMap;

    let out = std::path::Path::new(output_dir);
    std::fs::create_dir_all(out).map_err(|e| format!("mkdir {}: {}", output_dir, e))?;
    let schema = build_batch_no_zoom(&[], tags)?.schema();

    // Precompute the byte-budget chunk path-lists (identical for both paths).
    let mut chunks: Vec<Vec<PathBuf>> = Vec::new();
    {
        let n = shard_paths.len();
        let mut cursor = 0usize;
        while cursor < n {
            let start = cursor;
            let mut est = 0usize;
            let mut end = start;
            while end < n && (end == start || est < max_batch_bytes) {
                est += std::fs::metadata(&shard_paths[end])
                    .map(|m| m.len() as usize * 3)
                    .unwrap_or(0);
                end += 1;
            }
            chunks.push(shard_paths[start..end].to_vec());
            cursor = end;
        }
    }

    let t_scope = std::time::Instant::now();

    let total: u64 = if overlap_read {
        // PIPELINE: a producer OS thread reads chunk N+1 on its own scoped
        // K-thread read pool (blocking idle, stealing nothing from the consumer)
        // while the MAIN thread is the sole ORDERED consumer (transform+write,
        // owns its part_counter -> byte-identical). The consumer runs on a
        // DEDICATED (cores-K)-wide pool to avoid oversubscription with the read
        // pool; build_global is NOT used (other call sites need the full pool).
        let cores = rayon::current_num_threads().max(1);
        // M4 (streaming_review.md): never starve the consumer on small hosts.
        // Readers block on I/O + zstd; the consumer runs the QEM-heavy
        // transform (the actual bottleneck). The old `min(16)`-only sizing
        // left a 1-wide consumer on ≤16-core machines (read_k = cores, cpw = 1)
        // — slower than MUDM_NO_OVERLAP=1. Cap readers at a quarter of the
        // pool (≥1) so the consumer always keeps the majority share.
        let base = if io_threads == 0 { 12 } else { io_threads };
        let read_k = base.min(16).min((cores / 4).max(1));
        let cpw = cores.saturating_sub(read_k).max(1);
        let consumer_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cpw)
            .build()
            .map_err(|e| e.to_string())?;

        // `move` so the scope owns chunks/schema/props; the producer then moves
        // chunks, and the consumer borrows schema/props by reference (the only
        // value that MUST move into the consumer is the !Sync channel Receiver).
        std::thread::scope(move |sc| -> Result<u64, String> {
            type Chunk = (usize, Vec<((u32, u32, u32, u32), Vec<Fragment3D>)>);
            let (tx, rx) = std::sync::mpsc::sync_channel::<Chunk>(channel_cap.max(1));
            let schema_ref = &schema;
            let props_ref = &props;

            let prod = sc.spawn(move || -> Result<(), String> {
                for (idx, chunk) in chunks.into_iter().enumerate() {
                    let tiles = read_chunk_sorted(chunk, read_k)?;
                    if tx.send((idx, tiles)).is_err() {
                        break; // consumer hung up (error path) — stop reading
                    }
                }
                Ok(()) // drop tx on return -> consumer sees EOF
            });

            // Consumer on the dedicated pool. `move` takes rx by value (Receiver
            // is !Sync) plus the Copy references; all captures are Send.
            let consumed: Result<u64, String> = consumer_pool.install(move || {
                // Persistent per-zoom writers accumulate ACROSS chunks (the
                // de-fragmentation fix). The single ordered consumer keeps the
                // fed-row sequence stable -> deterministic part bytes.
                let mut writers: StdHashMap<u32, RotatingWriterRs> = StdHashMap::new();
                let mut t: u64 = 0;
                let mut expected = 0usize;
                for (got, tiles) in rx {
                    // Structurally unviolable (single producer, FIFO channel),
                    // but it guards write ORDER (and thus part bytes) and costs
                    // one comparison per chunk — keep it hard (S3).
                    assert_eq!(got, expected, "consumer received chunks out of order");
                    expected += 1;
                    t += consume_chunk_rotating(
                        &tiles, out, schema_ref, props_ref, tags, world_bounds,
                        max_zoom, base_cells, max_file_bytes, &mut writers,
                    )?;
                }
                for (_z, w) in writers.iter_mut() {
                    w.close()?;
                }
                Ok(t)
            });
            let t = consumed?;
            prod.join().map_err(|_| "producer thread panicked".to_string())??;
            Ok(t)
        })?
    } else {
        let mut writers: StdHashMap<u32, RotatingWriterRs> = StdHashMap::new();
        let mut t: u64 = 0;
        for chunk in chunks {
            let tiles = read_chunk_sorted(chunk, io_threads)?;
            t += consume_chunk_rotating(
                &tiles, out, &schema, &props, tags, world_bounds, max_zoom,
                base_cells, max_file_bytes, &mut writers,
            )?;
        }
        for (_z, w) in writers.iter_mut() {
            w.close()?;
        }
        t
    };

    if std::env::var("MUDM_NATIVE_PROFILE").is_ok() {
        use std::sync::atomic::Ordering::Relaxed;
        eprintln!(
            "[native] overlap={} scope={:.1}s rows={}",
            overlap_read,
            t_scope.elapsed().as_secs_f64(),
            total
        );
        let geom = PROF_GEOM_NS.load(Relaxed) as f64 / 1e9;
        let qem = PROF_QEM_NS.load(Relaxed) as f64 / 1e9;
        let ser = PROF_SERIALIZE_NS.load(Relaxed) as f64 / 1e9;
        eprintln!(
            "[prof CPU-time sums] geom={:.1}s  qem={:.1}s  dedup+proj={:.1}s  serialize={:.1}s",
            geom, qem, geom - qem, ser
        );
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// PyO3 helpers: extract features and tags from Python dicts
// ---------------------------------------------------------------------------

// Shared by both 2D (streaming2d.rs) and 3D ingestion. The reserved-key
// promotion block below therefore covers both pipelines; no duplicate
// exists in streaming2d.rs (which imports this function via
// `use crate::streaming::extract_tags`).
pub(crate) fn extract_tags(feat: &Bound<'_, PyDict>) -> PyResult<Vec<(String, TagValue)>> {
    let tags_obj = feat.get_item("tags")?;
    let mut result = Vec::new();

    if let Some(tags) = tags_obj {
        if let Ok(tags_dict) = tags.downcast::<PyDict>() {
            for (k, v) in tags_dict.iter() {
                if v.is_none() {
                    continue;
                }
                let key: String = k.extract()?;

                // Check bool before int (bool is subclass of int in Python)
                if v.is_instance_of::<PyBool>() {
                    let b: bool = v.extract()?;
                    result.push((key, TagValue::Bool(b)));
                } else if v.is_instance_of::<PyString>() {
                    let s: String = v.extract()?;
                    result.push((key, TagValue::Str(s)));
                } else if v.is_instance_of::<PyFloat>() {
                    let f: f64 = v.extract()?;
                    result.push((key, TagValue::Float(f)));
                } else if v.is_instance_of::<PyInt>() {
                    let i: i64 = v.extract()?;
                    result.push((key, TagValue::Int(i)));
                }
            }
        }
    }

    // Promote muDM-native top-level fields into the tags map under
    // reserved keys so they round-trip through tiling to Parquet/GLB/etc.
    // This repairs the pre-existing gap where MuDMFeature.parentId was
    // documented in the Pydantic model but silently dropped by Rust.
    for (src_key, dst_key) in [
        ("parentId",     "_parent_id"),
        ("ref",          "_ref"),
        ("id",           "_id"),
        ("featureClass", "_feature_class"),
    ] {
        if let Some(v) = feat.get_item(src_key)? {
            if v.is_none() {
                continue;
            }
            if v.is_instance_of::<PyString>() {
                let s: String = v.extract()?;
                result.push((dst_key.into(), TagValue::Str(s)));
            } else if v.is_instance_of::<PyInt>() {
                let i: i64 = v.extract()?;
                result.push((dst_key.into(), TagValue::Int(i)));
            }
            // Non-string/non-int values silently skipped (e.g. lists).
        }
    }

    Ok(result)
}

fn extract_clip_feature(feat: &Bound<'_, PyDict>) -> PyResult<ClipFeature> {
    let xy: Vec<f64> = feat.get_item("geometry")?.unwrap().extract()?;
    let z: Vec<f64> = feat.get_item("geometry_z")?.unwrap().extract()?;
    let geom_type: u8 = feat.get_item("type")?.unwrap().extract()?;

    let ring_lengths: Vec<u32> = if let Some(rl) = feat.get_item("ring_lengths")? {
        if rl.is_none() {
            vec![]
        } else {
            rl.extract()?
        }
    } else {
        vec![]
    };

    let bbox = BBox3D {
        min_x: feat.get_item("minX")?.unwrap().extract()?,
        min_y: feat.get_item("minY")?.unwrap().extract()?,
        min_z: feat.get_item("minZ")?.unwrap().extract()?,
        max_x: feat.get_item("maxX")?.unwrap().extract()?,
        max_y: feat.get_item("maxY")?.unwrap().extract()?,
        max_z: feat.get_item("maxZ")?.unwrap().extract()?,
    };

    Ok(ClipFeature { xy, z, ring_lengths, geom_type, bbox })
}

/// The path of shard file `id` in a fragment folder: `shard_{:03}.mjf`. The
/// single-feature writers and `add_parquet_meshes` take their ids from the
/// generator's `shard_counter`, so no name is used twice.
fn shard_path(dir: &Path, id: usize) -> PathBuf {
    dir.join(format!("shard_{:03}.mjf", id))
}

/// The single-feature writer (`add_feature`, `add_obj_file`). The generator
/// opens it on `shard_000.mjf`. A batch ingest call closes it, and the next
/// single-feature call opens a new one (`get`), so the ingest methods may be
/// called in any order; a generate call closes it for good.
struct FeatureWriter3D {
    open: Option<Fragment3DWriter>,
    /// A generate call has closed the writer.
    generated: bool,
}

impl FeatureWriter3D {
    /// The open writer, or a new one on the next shard file of `dir` (its id
    /// taken from `counter`) when a batch call closed it. `RuntimeError` once
    /// a generate call has closed it; the caller asks before it takes an id.
    fn get(&mut self, dir: &Path, counter: &AtomicUsize) -> PyResult<&mut Fragment3DWriter> {
        match self.open {
            Some(ref mut writer) => Ok(writer),
            None if self.generated => {
                Err(pyo3::exceptions::PyRuntimeError::new_err(ADD_AFTER_GENERATE))
            }
            None => {
                let path = shard_path(dir, counter.fetch_add(1, Ordering::Relaxed));
                let writer = Fragment3DWriter::new(&path)
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
                Ok(self.open.insert(writer))
            }
        }
    }
}

/// The fragment files an `add_obj_files` call starts, each listed before it is
/// created. Dropped without `keep` (the call returned an error or panicked),
/// it removes them, so a failed call leaves no file behind.
#[derive(Default)]
struct CallFiles {
    files: std::sync::Mutex<Vec<PathBuf>>,
    /// The call succeeded: its files stay.
    keep: bool,
}

impl CallFiles {
    fn push(&self, path: PathBuf) {
        self.files.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(path);
    }
}

impl Drop for CallFiles {
    fn drop(&mut self) {
        if self.keep {
            return;
        }
        let files = self.files.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner());
        for path in files.drain(..) {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ---------------------------------------------------------------------------
// StreamingTileGenerator — PyO3 class
// ---------------------------------------------------------------------------

/// Streaming 3D tile generator.
///
/// Processes features one at a time via ``add_feature()``, clipping through
/// an octree and writing binary fragments to a temp file. Call
/// ``generate_pbf3()`` to read fragments back, transform to tile-local
/// integers, encode to protobuf, and write ``.pbf3`` tiles in parallel.
///
/// Memory: O(1 feature) during ingestion, O(fragments) during encoding.
#[pyclass]
pub struct StreamingTileGenerator {
    min_zoom: u32,
    max_zoom: u32,
    extent: u32,
    extent_z: u32,
    buffer: f64,
    base_cells: u32,
    /// The next feature id to hand out (`checked_next_fid` keeps it at or
    /// below `MAX_FEATURE_ID`).
    feature_count: FeatureId,
    tags_registry: HashMap<FeatureId, Vec<(String, TagValue)>>,
    fragment_writer: FeatureWriter3D,
    frag_dir: PathBuf,
    /// Id of the next `shard_*.mjf` file (`shard_path`).
    shard_counter: std::sync::atomic::AtomicUsize,
    /// Index of the next `add_obj_files` input over the generator's life; it
    /// numbers the call's `frag_*` files, so no call reuses a name.
    obj_files_next_index: usize,
    num_buckets: usize,
    tiles_written: u32,
    fragment_reader: Option<Fragment3DReader>,
    parquet_stream_active: bool,
    /// Sorted snapshot of shard paths for the parallel read path.
    /// Populated by `_init_parquet_stream`; empty until then.
    shard_paths_snapshot: Vec<PathBuf>,
    /// Cursor into `shard_paths_snapshot` for the chunked parallel reader.
    parallel_shard_cursor: usize,
    /// I/O concurrency for the parallel read path. 0 == use the global rayon
    /// pool; 1 == serial; N>1 == a scoped pool of N threads. Auto-detected at
    /// construction via `detect_io_threads()`; the Python layer may override
    /// it with `_set_io_threads`.
    io_threads: usize,
    /// Hard ceiling on resident decoded-fragment bytes per output path.
    /// Resolved at construction via `detect_max_memory_bytes(0)` (env
    /// `MUDM_MAX_MEMORY_GB` / 0.8×RAM / 8 GiB fallback). The Python layer may
    /// override it with `_set_max_memory`.
    max_memory_bytes: usize,
    /// Optional run directory for the WS-D error-log facility. When `Some`,
    /// each phase constructs an `ErrorCollector` that streams `errors.jsonl`
    /// + `run_summary.json` here. `None` (the default) → in-memory only, no
    /// files written, so existing callers see no behavior change. Set via the
    /// PyO3 `_set_run_dir` setter (mirrors `_set_io_threads`/`_set_max_memory`).
    run_dir: Option<PathBuf>,
    /// Features of the latest ingest call that have no fragment at `max_zoom`
    /// (`has_fragment_at`): they keep their ids and are not stored. 0 after a
    /// call that raised.
    last_dropped: u64,
    /// The sum of `last_dropped` over every ingest call of this generator that
    /// returned.
    dropped_total: u64,
}

/// Total physical RAM in bytes, cross-platform. Replaces the old
/// `/proc/meminfo`-only path (which was macOS-broken and KB-unit-coupled).
fn total_physical_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        // "MemTotal:  N kB"  → KB → bytes
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024); // KB source
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        // sysctl hw.memsize → BYTES (do NOT *1024)
        let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
        String::from_utf8(out.stdout).ok()?.trim().parse::<usize>().ok() // bytes source
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    { None }
}

/// Ceiling on resident decoded-fragment bytes per output path.
/// (1) explicit>0; (2) env MUDM_MAX_MEMORY_GB; (3) 0.8 * RAM; (4) 8 GiB.
fn detect_max_memory_bytes(explicit: usize) -> usize {
    const GIB: usize = 1024 * 1024 * 1024;
    if explicit > 0 { return explicit; }
    if let Ok(v) = std::env::var("MUDM_MAX_MEMORY_GB") {
        if let Ok(g) = v.parse::<f64>() { if g > 0.0 { return (g * GIB as f64) as usize; } }
    }
    total_physical_ram_bytes().map(|r| (r as f64 * 0.8) as usize).unwrap_or(8 * GIB)
}

/// Detect the default I/O concurrency for the parallel read path.
///
/// Honors the `MUDM_IO_THREADS` env override (an explicit `1` selects the
/// serial fallback; the override is taken as-is — an explicit user choice);
/// otherwise uses `available_parallelism()` capped at 16 (L5,
/// streaming_review.md: shard reads hit the measured I/O + zstd-decode knee
/// well before nproc on many-core hosts; the old uncapped default built an
/// nproc-wide scoped read pool).
fn detect_io_threads() -> usize {
    if let Ok(v) = std::env::var("MUDM_IO_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n; // 1 == serial fallback
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8)
}

#[pymethods]
impl StreamingTileGenerator {
    /// Create a new streaming tile generator.
    ///
    /// Args:
    ///   min_zoom: Minimum zoom level to generate tiles for.
    ///   max_zoom: Maximum zoom level to generate tiles for.
    ///   extent: XY tile extent in integer coordinates (default 4096).
    ///   extent_z: Z tile extent in integer coordinates (default 4096).
    ///   buffer: Tile buffer in normalized space (fraction of tile size).
    ///   base_cells: Grid resolution at zoom 0 for vertex clustering (default 10).
    ///     Higher values preserve finer detail at lower zoom levels.
    ///     Solid regions: 10. Thin branching structures (neurons): 50-200.
    #[new]
    #[pyo3(signature = (min_zoom=0, max_zoom=4, extent=4096, extent_z=4096, buffer=0.0, base_cells=10, temp_dir=None, num_buckets=256))]
    fn new(
        min_zoom: u32,
        max_zoom: u32,
        extent: u32,
        extent_z: u32,
        buffer: f64,
        base_cells: u32,
        temp_dir: Option<&str>,
        num_buckets: usize,
    ) -> PyResult<Self> {
        let gen_id = GENERATOR_ID.fetch_add(1, Ordering::Relaxed);
        let base_tmp = match temp_dir {
            Some(d) => PathBuf::from(d),
            None => std::env::temp_dir(),
        };
        let frag_dir = base_tmp
            .join(format!("microjson_frags_{}_{}", std::process::id(), gen_id));
        std::fs::create_dir_all(&frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        // Create shard 0 for the single-feature add_feature() path
        let writer = Fragment3DWriter::new(&shard_path(&frag_dir, 0))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        Ok(Self {
            min_zoom,
            max_zoom,
            extent,
            extent_z,
            buffer,
            base_cells: if base_cells == 0 { DEFAULT_BASE_CELLS } else { base_cells },
            feature_count: 0,
            tags_registry: HashMap::new(),
            fragment_writer: FeatureWriter3D { open: Some(writer), generated: false },
            frag_dir,
            shard_counter: std::sync::atomic::AtomicUsize::new(1), // shard 0 already created
            obj_files_next_index: 0,
            num_buckets: if num_buckets == 0 { 256 } else { num_buckets },
            tiles_written: 0,
            fragment_reader: None,
            parquet_stream_active: false,
            shard_paths_snapshot: Vec::new(),
            parallel_shard_cursor: 0,
            io_threads: detect_io_threads(),
            max_memory_bytes: detect_max_memory_bytes(0),
            run_dir: None,
            last_dropped: 0,
            dropped_total: 0,
        })
    }

    /// Add a single intermediate feature (already projected to [0,1]³).
    ///
    /// The feature dict must have keys: geometry, geometry_z, type,
    /// minX/minY/minZ/maxX/maxY/maxZ, and optionally tags, ring_lengths.
    ///
    /// Returns the assigned feature ID, also for a feature that reaches no
    /// tile at `max_zoom`: such a feature is counted by `last_dropped_count`
    /// (0 or 1 for this call) and `dropped_count`, without a line on stderr.
    fn add_feature(&mut self, feat: &Bound<'_, PyDict>) -> PyResult<FeatureId> {
        self.last_dropped = 0;
        // Refused after a generate call before an id is taken; opened again
        // after a batch call.
        let writer = self.fragment_writer.get(&self.frag_dir, &self.shard_counter)?;
        let fid = self.feature_count;
        self.feature_count = checked_next_fid(fid, 1)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        // Store tags in registry
        let tags = extract_tags(feat)?;
        self.tags_registry.insert(fid, tags);

        // Extract geometry to ClipFeature
        let clip_feat = extract_clip_feature(feat)?;

        // Clip through octree at all zoom levels
        let fragments = octree_clip(&clip_feat, self.min_zoom, self.max_zoom, self.buffer);
        let stored = has_fragment_at(&fragments, self.max_zoom);

        // Write fragments to disk
        for ((tz, tx, ty, td), cf) in fragments {
            let frag = Fragment3D {
                feature_id: fid,
                tile_z: tz,
                tile_x: tx,
                tile_y: ty,
                tile_d: td,
                geom_type: cf.geom_type,
                xy: cf.xy.iter().map(|&v| v as f32).collect(),
                z: cf.z.iter().map(|&v| v as f32).collect(),
                ring_lengths: cf.ring_lengths,
            };
            writer.write(&frag)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }

        // One feature: counted, not said (a caller looping over this method
        // would get a line per feature).
        self.record_dropped(u64::from(!stored), 1, None, false);
        Ok(fid)
    }

    /// Generate .pbf3 tiles from accumulated fragments.
    ///
    /// Reads all fragments from the temp file, groups by tile key,
    /// transforms geometry to tile-local integers, encodes to protobuf,
    /// and writes tiles to ``output_dir/{z}/{x}/{y}/{d}.pbf3``.
    ///
    /// Uses rayon for parallel tile encoding (GIL released).
    ///
    /// Returns the number of tiles written.
    #[pyo3(signature = (output_dir, layer_name="default"))]
    fn generate_pbf3(&mut self, py: Python<'_>, output_dir: &str, layer_name: &str) -> PyResult<u32> {
        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments grouped by tile key
        let mut reader = Fragment3DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let groups = reader.read_all_grouped()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        // Collect for rayon
        let tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = groups.into_iter().collect();
        let tags_ref = &self.tags_registry;
        let extent = self.extent;
        let extent_z = self.extent_z;
        let out_dir = PathBuf::from(output_dir);
        let layer = layer_name.to_string();

        // Parallel tile encoding (GIL released)
        let count = py.allow_threads(|| {
            tiles.par_iter()
                .map(|((tz, tx, ty, td), frags)| {
                    let data = encode_tile_from_fragments(
                        frags, tags_ref,
                        *tz, *tx, *ty, *td,
                        extent, extent_z, &layer,
                    );
                    let tile_path = out_dir
                        .join(tz.to_string())
                        .join(tx.to_string())
                        .join(ty.to_string())
                        .join(format!("{}.pbf3", td));
                    if let Some(parent) = tile_path.parent() {
                        std::fs::create_dir_all(parent).ok();
                    }
                    std::fs::write(&tile_path, data).ok();
                    1u32
                })
                .sum::<u32>()
        });

        self.tiles_written = count;
        Ok(count)
    }

    /// Generate Parquet files from accumulated fragments using arrow-rs + parquet-rs.
    ///
    /// Reads fragments, transforms to world coords (parallel via Rayon),
    /// writes partitioned Parquet files per zoom level.
    ///
    /// Returns total number of rows written.
    #[pyo3(signature = (output_dir, world_bounds, simplify=true, compression="zstd"))]
    fn generate_parquet_native(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        simplify: bool,
        compression: &str,
    ) -> PyResult<u64> {
        // Flush fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments grouped by tile
        let mut reader = Fragment3DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let groups = reader.read_all_grouped()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        let tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = groups.into_iter().collect();
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;
        let tags_snapshot: HashMap<FeatureId, Vec<(String, TagValue)>> = self.tags_registry.clone();
        let out_dir = output_dir.to_string();
        let comp = compression.to_string();

        let total = py.allow_threads(|| {
            write_parquet_native_3d(
                &tiles, &out_dir, &world_bounds, max_zoom, base_cells,
                simplify, &tags_snapshot, &comp,
            )
        }).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

        Ok(total)
    }

    /// Drive the ENTIRE partitioned Parquet consolidation natively in Rust:
    /// chunked parallel read + transform + parallel per-zoom ZSTD write, all
    /// under ONE `py.allow_threads` (GIL-free, no Python dict bridge, no
    /// `_dict_to_record_batch`, no Python-side rotation). Bounded memory via the
    /// byte-budget shard cursor + persistent per-zoom rotating writers. Output is
    /// `{output_dir}/zoom=N/part_NNN.parquet`. Determinism: tile order and part
    /// splitting are canonicalized (H1a/H1b, streaming_review.md), so output is
    /// byte-identical run-to-run, across thread counts, and between the overlap
    /// and sequential branches. `overlap_read` runs the producer/consumer
    /// read∥transform pipeline (default ON; measured ~23% faster cold on oden) —
    /// pass `False` or set `MUDM_NO_OVERLAP=1` for the strictly-sequential path.
    ///
    /// `max_batch_bytes = 0` (the default) auto-derives the chunk budget from
    /// the configured memory ceiling (M3): ceiling × 0.8 × 0.4 ÷ the number of
    /// chunk-sized buffers the pipeline can hold at once ((2 + cap) in flight
    /// when overlapping, plus the consumer's row copy). An explicit value is
    /// used as-is (the old fixed default was 2 GB).
    #[pyo3(signature = (output_dir, world_bounds, compression="zstd", compression_level=3, max_batch_bytes=0, max_file_bytes=500_000_000, overlap_read=true))]
    fn generate_parquet_native_partitioned(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        compression: &str,
        compression_level: i32,
        max_batch_bytes: usize,
        max_file_bytes: u64,
        overlap_read: bool,
    ) -> PyResult<u64> {
        // Read∥transform pipeline. Default ON (byte-identical to the sequential
        // path, ~23% faster cold). MUDM_OVERLAP=1 force-enables even if a caller
        // passes overlap_read=False; MUDM_NO_OVERLAP=1 is the kill switch (wins).
        // MUDM_OVERLAP_CAP sets the in-flight chunk depth (default 1 = strict
        // double-buffer, the measured optimum).
        let overlap = (overlap_read || std::env::var("MUDM_OVERLAP").is_ok())
            && std::env::var("MUDM_NO_OVERLAP").is_err();
        let channel_cap = std::env::var("MUDM_OVERLAP_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        // M3 (streaming_review.md): this path previously ignored the configured
        // memory ceiling entirely (fixed 2 GB chunks; MUDM_MAX_MEMORY_GB had no
        // effect here), and the overlap pipeline holds up to (2 + cap) chunks
        // resident (consumer's + channel + producer's in-progress) plus the
        // consumer's ParquetRow copy. 0 = auto: divide the headroom-adjusted
        // ceiling (the same 0.8 × 0.4 convention as the other emit paths) by
        // that buffer count. Floor at 64 MB so tiny ceilings still make progress
        // (single-shard chunks remain the irreducible floor).
        let max_batch_bytes = if max_batch_bytes > 0 {
            max_batch_bytes
        } else {
            let buffers = if overlap { 3 + channel_cap } else { 2 };
            ((self.max_memory_bytes as f64 * 0.8 * 0.4) as usize / buffers)
                .max(64 * 1024 * 1024)
        };
        self._init_parquet_stream()?;
        let shard_paths = std::mem::take(&mut self.shard_paths_snapshot);
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;
        let io_threads = self.io_threads;
        let tags = self.tags_registry.clone();
        let props = std::sync::Arc::new(
            native_writer_props(compression, compression_level)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?,
        );
        let out = output_dir.to_string();
        let wb = world_bounds;

        let result = py.allow_threads(|| {
            run_native_partitioned(
                shard_paths, &out, wb, max_zoom, base_cells, io_threads, &tags,
                max_batch_bytes, max_file_bytes, props, overlap, channel_cap,
            )
        });
        // Always close the stream, even on error (avoid leaking the active lock).
        let _ = self._close_parquet_stream();
        let total = result.map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
        Ok(total)
    }

    /// Number of tiles written by the last generate_pbf3() call.
    fn tile_count(&self) -> u32 {
        self.tiles_written
    }

    /// Number of features added so far.
    fn feature_count_val(&self) -> FeatureId {
        self.feature_count
    }

    /// Number of features of every ingest call of this generator so far that
    /// were given an id but have no fragment with coordinates at `max_zoom`, so
    /// are in no tile. They keep their ids and are not stored. When `max_zoom`
    /// is above 0, these include every feature outside the bounds by more than
    /// the tile buffer and every point with a coordinate that is not finite; at
    /// any `max_zoom` they include every feature without coordinates. A call
    /// that raised adds nothing.
    fn dropped_count(&self) -> u64 {
        self.dropped_total
    }

    /// Number of features of the latest ingest call that were given an id but
    /// have no fragment with coordinates at `max_zoom` (see `dropped_count`);
    /// 0 or 1 after `add_feature` and `add_obj_file`, and 0 after a call that raised.
    fn last_dropped_count(&self) -> u64 {
        self.last_dropped
    }

    /// Generate .glb tiles for OGC 3D Tiles from accumulated fragments.
    ///
    /// Uses bucketed streaming: redistributes fragments into bucket files
    /// grouped by tile-key hash, then encodes one bucket at a time.
    /// Peak memory is O(fragments_per_bucket) instead of O(all_fragments),
    /// enabling datasets that exceed available RAM.
    ///
    /// When the corpus does not fit one partition (K>1), fragments are spilled
    /// to disk under the temp dir before encoding, so the run needs roughly
    /// **1× the on-disk fragment size as free scratch space** (reclaimed after).
    /// Partition count K scales with the dataset vs the memory ceiling
    /// (``MUDM_MAX_MEMORY_GB`` / ``_set_max_memory``).
    ///
    /// Writes tiles to ``output_dir/{z}/{x}/{y}/{d}.glb`` and
    /// ``tileset.json`` to ``output_dir/tileset.json``.
    ///
    /// Uses rayon for parallel tile encoding within each bucket (GIL released).
    ///
    /// Returns the number of tiles written.
    #[pyo3(signature = (output_dir, world_bounds, layer_name="default", compression="none", use_draco=false, max_concurrent_buckets=8, max_memory_gb=0))]
    fn generate_3dtiles(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        #[allow(unused)]
        layer_name: &str,
        compression: &str,
        use_draco: bool,
        #[allow(unused)]
        max_concurrent_buckets: usize,
        max_memory_gb: usize,
    ) -> PyResult<u32> {
        // Backward compat: use_draco=True with compression="none" → "draco"
        let effective_compression = if use_draco && compression == "none" {
            "draco"
        } else {
            compression
        };

        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        let wb = world_bounds;
        let (xmin, ymin, zmin, xmax, ymax, zmax) = wb;
        let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
        let dz = if zmax != zmin { zmax - zmin } else { 1.0 };
        let out_dir = PathBuf::from(output_dir);
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;
        let tags_ref = &self.tags_registry;
        let comp = effective_compression.to_string();

        // Memory budget: an explicit `max_memory_gb` wins; otherwise fall back
        // to the generator's already-resolved ceiling (`self.max_memory_bytes`,
        // from `detect_max_memory_bytes(0)` at construction or `_set_max_memory`).
        // This replaces the old `/proc/meminfo`-only branch, which was
        // macOS-broken and KB-unit-coupled (WS-0).
        let max_memory_bytes = if max_memory_gb > 0 {
            detect_max_memory_bytes(max_memory_gb * 1024 * 1024 * 1024)
        } else {
            self.max_memory_bytes
        };

        // WS-D error-log facility (D.3): streams `errors.jsonl`/`run_summary.json`
        // to `run_dir` when set; in-memory only otherwise (no behavior change /
        // no new file for existing callers). Constructed before the GIL is
        // released so a dir-open failure is a normal early PyErr. GLB tile-write
        // failures are NON-FATAL: recorded inside the rayon pool, the tile is
        // pruned, and the rest continue — no PyErr is raised from the pool.
        let collector = ErrorCollector::new(self.run_dir.clone())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let collector_ref = &collector;
        let phase_start = std::time::Instant::now();

        // Per-zoom batched in-memory pipeline. The read result is captured
        // WITHOUT `?` so the collect-then-raise discipline holds: a Fatal
        // `ceiling_floor` violation (WS-C Step 2b) is recorded in the collector
        // inside `read_group_simplify_encode` (outside any rayon pool, under
        // `allow_threads`); here in the GIL-held frame we write the honest
        // summary, then raise the typed `PyErr`.
        let frag_dir = self.frag_dir.clone();
        // WS-C C.3 (Option A): hand the per-zoom read the configured I/O-thread
        // count so it can cap its scoped read pool (≤16). Captured before
        // `allow_threads` releases the GIL (no `self` borrow inside the closure).
        let io_threads = self.io_threads;
        let read_result = py.allow_threads(|| {
            read_group_simplify_encode(
                &frag_dir, tags_ref, &out_dir,
                xmin, ymin, zmin, dx, dy, dz,
                max_zoom, base_cells, &comp,
                max_memory_bytes,
                io_threads,
                collector_ref,
            )
        });

        // On a Fatal floor violation, write the summary then raise from here.
        if collector.had_fatal() {
            let _ = collector
                .finish_summary("3dtiles", phase_start.elapsed().as_secs_f64());
            let detail = read_result
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| "ceiling_floor violation".to_string());
            return Err(pyo3::exceptions::PyMemoryError::new_err(format!(
                "generate_3dtiles: memory-ceiling floor violation \
                 (a single tile exceeds the configured ceiling): {} (see errors.jsonl)",
                detail,
            )));
        }

        let (total_count, all_tile_keys) =
            read_result.map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        // Write tileset.json (built from the PRUNED tile_keys → no dangling
        // content URI referencing a missing .glb, GLB-4).
        let tileset = tileset_json::generate_tileset_json(
            &all_tile_keys, &wb, self.min_zoom, self.max_zoom,
        );
        let tileset_path = out_dir.join("tileset.json");
        let tileset_str = serde_json::to_string_pretty(&tileset)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        std::fs::write(&tileset_path, tileset_str)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        // Honest summary (no-op when run_dir is None).
        collector
            .finish_summary("3dtiles", phase_start.elapsed().as_secs_f64())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        self.tiles_written = total_count;
        Ok(total_count)
    }

    /// Collect tile-centric Parquet data from all fragments.
    ///
    /// Flushes the fragment writer, reads all fragments grouped by tile key,
    /// processes meshes in parallel (vertex clustering at coarse zooms, world-coord
    /// transform), and returns columnar data as a Python dict of lists suitable
    /// for constructing a PyArrow table.
    ///
    /// Returns dict with keys: zoom, tile_x, tile_y, tile_d, feature_id,
    /// geom_type, positions (bytes), indices (bytes), tags (list of (str,str) tuples).
    #[pyo3(signature = (world_bounds,))]
    fn _collect_parquet_data(
        &mut self,
        py: Python<'_>,
        world_bounds: (f64, f64, f64, f64, f64, f64),
    ) -> PyResult<PyObject> {
        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments grouped by tile key
        let mut reader = Fragment3DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let groups = reader.read_all_grouped()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        // Collect for rayon
        let tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = groups.into_iter().collect();
        let wb = world_bounds;
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;

        // GIL-released parallel mesh processing
        let rows = py.allow_threads(|| {
            collect_parquet_rows(&tiles, &wb, max_zoom, base_cells)
        });

        // Build Python dict of lists
        let tags_ref = &self.tags_registry;
        let n = rows.len();

        let zoom_list = pyo3::types::PyList::empty(py);
        let tx_list = pyo3::types::PyList::empty(py);
        let ty_list = pyo3::types::PyList::empty(py);
        let td_list = pyo3::types::PyList::empty(py);
        let fid_list = pyo3::types::PyList::empty(py);
        let gt_list = pyo3::types::PyList::empty(py);
        let pos_list = pyo3::types::PyList::empty(py);
        let idx_list = pyo3::types::PyList::empty(py);
        let tags_list = pyo3::types::PyList::empty(py);

        for row in &rows {
            zoom_list.append(row.zoom)?;
            tx_list.append(row.tile_x)?;
            ty_list.append(row.tile_y)?;
            td_list.append(row.tile_d)?;
            fid_list.append(row.feature_id)?;
            gt_list.append(row.geom_type)?;
            pos_list.append(pyo3::types::PyBytes::new(py, &row.positions))?;
            idx_list.append(pyo3::types::PyBytes::new(py, &row.indices))?;

            // Tags: list of (key, value_as_string) tuples for pa.map_ input
            let tag_pairs = pyo3::types::PyList::empty(py);
            if let Some(tags) = tags_ref.get(&row.feature_id) {
                for (k, v) in tags {
                    let vs = match v {
                        TagValue::Str(s) => s.clone(),
                        TagValue::Int(i) => i.to_string(),
                        TagValue::Float(f) => f.to_string(),
                        TagValue::Bool(b) => b.to_string(),
                    };
                    tag_pairs.append((k.as_str(), vs.as_str()))?;
                }
            }
            tags_list.append(tag_pairs)?;
        }

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("zoom", zoom_list)?;
        dict.set_item("tile_x", tx_list)?;
        dict.set_item("tile_y", ty_list)?;
        dict.set_item("tile_d", td_list)?;
        dict.set_item("feature_id", fid_list)?;
        dict.set_item("geom_type", gt_list)?;
        dict.set_item("positions", pos_list)?;
        dict.set_item("indices", idx_list)?;
        dict.set_item("tags", tags_list)?;
        dict.set_item("row_count", n)?;

        Ok(dict.into())
    }

    // ------------------------------------------------------------------
    // Streaming Parquet batch API — O(batch_size) memory
    // ------------------------------------------------------------------

    /// Override the I/O concurrency used by the parallel read path.
    ///
    /// `n == 0` means "use the global rayon pool"; `n == 1` means serial;
    /// `n > 1` sizes a scoped pool to `n` threads. Stored as-is so the caller
    /// (the Python layer in Task 5) keeps full control; `0` is the documented
    /// "global pool" sentinel rather than a "use detect default" request.
    fn _set_io_threads(&mut self, n: usize) {
        self.io_threads = n;
    }

    /// Override the resolved per-output-path memory ceiling (in bytes).
    ///
    /// Stored as-is; `generate_3dtiles`/`generate_neuroglancer_multilod` and
    /// the Python Parquet writer derive their per-path budgets from it when an
    /// explicit per-call budget is not supplied. Mirrors `_set_io_threads`.
    fn _set_max_memory(&mut self, max_memory_bytes: usize) {
        self.max_memory_bytes = max_memory_bytes;
    }

    /// Test hook: the next feature id to hand out, so that a small input can
    /// get ids past 2^32. `ValueError` for an id below the counter (ids stay
    /// unique, and so do the file names built from them) or above
    /// `MAX_FEATURE_ID`.
    fn _set_next_feature_id(&mut self, n: FeatureId) -> PyResult<()> {
        if n < self.feature_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "next feature id {} is below the counter {}", n, self.feature_count
            )));
        }
        if n > MAX_FEATURE_ID {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "next feature id {} exceeds {}", n, MAX_FEATURE_ID
            )));
        }
        self.feature_count = n;
        Ok(())
    }

    /// Set the run directory for the WS-D error-log facility.
    ///
    /// When set, each phase streams `errors.jsonl` + `run_summary.json` here.
    /// Stored as `Some(PathBuf)`; left `None` by default so existing callers
    /// see no new files and no behavior change. Mirrors `_set_io_threads` /
    /// `_set_max_memory`.
    fn _set_run_dir(&mut self, dir: &str) {
        self.run_dir = Some(PathBuf::from(dir));
    }

    /// Read the resolved per-output-path memory ceiling (in bytes).
    ///
    /// Lets the Python layer derive the Parquet `max_batch_bytes` default from
    /// the same ceiling without re-running the resolver.
    fn _get_max_memory(&self) -> usize {
        self.max_memory_bytes
    }

    /// WS-B test probe: the fragment temp dir, so tests can inject a corrupt
    /// shard before `generate_neuroglancer_multilod` reads it (to exercise the
    /// non-fatal parse-error → ErrorCollector folding).
    fn _frag_dir(&self) -> String {
        self.frag_dir.to_string_lossy().into_owned()
    }

    /// WS-B test probe: the bucket count `k` used by the last
    /// `generate_neuroglancer_multilod` call. `k > 1` proves the bounded
    /// feature-bucketed read actually split the corpus (e.g. under a tiny
    /// `_set_max_memory`); `k == 1` is the whole-corpus-equivalent path.
    fn _get_ng_bucket_count(&self) -> usize {
        NG_LAST_BUCKET_COUNT.load(Ordering::Relaxed)
    }

    /// WS-C test probe: the partition count `k` used by the last
    /// `generate_3dtiles` call. `k > 1` proves the hash-partition spill split the
    /// corpus under the memory ceiling; `k == 1` is the no-spill fast path.
    fn _get_tiles_partition_count(&self) -> usize {
        TILES_LAST_PARTITION_COUNT.load(Ordering::Relaxed)
    }

    /// WS-C C.2 test probe: read the maximum *actual* resident decoded-fragment
    /// bytes observed in any single GLB batch during the last
    /// `read_group_simplify_encode` (after re-split). Process-global; pair with
    /// `_reset_peak_resident_bytes` immediately before the `generate_3dtiles`
    /// call under test. Used by the back-pressure / peak-RSS tests to assert the
    /// batch stayed within the derived budget without a full RSS measurement.
    fn _get_peak_resident_bytes(&self) -> usize {
        PEAK_RESIDENT_BYTES.load(Ordering::Relaxed)
    }

    /// WS-C C.2 test probe: reset the peak-resident counter to 0. Call right
    /// before the `generate_3dtiles` invocation whose peak is being measured.
    fn _reset_peak_resident_bytes(&self) {
        PEAK_RESIDENT_BYTES.store(0, Ordering::Relaxed);
    }

    /// WS-B test probe: read the maximum *actual* resident decoded-fragment
    /// bytes held in any single bucket's RETAINED feature map during the last
    /// `generate_neuroglancer_multilod` (Σ `Fragment3D::estimate_bytes` over the
    /// kept features, `fetch_max` across buckets). With the bounded
    /// filter-during-decode fix this scales ≈ corpus / k, so a tiny ceiling
    /// (large k) yields a substantially smaller peak than a huge ceiling
    /// (k == 1). Pair with `_reset_ng_peak_resident_bytes` immediately before
    /// the `generate_neuroglancer_multilod` call under test.
    fn _get_ng_peak_resident_bytes(&self) -> usize {
        NG_PEAK_RESIDENT_BYTES.load(Ordering::Relaxed)
    }

    /// WS-B test probe: reset the NG peak-resident counter to 0. Call right
    /// before the `generate_neuroglancer_multilod` invocation whose peak is
    /// being measured.
    fn _reset_ng_peak_resident_bytes(&self) {
        NG_PEAK_RESIDENT_BYTES.store(0, Ordering::Relaxed);
    }

    /// Initialize the streaming Parquet iterator.
    ///
    /// Flushes the fragment writer and opens a Fragment3DReader for sequential
    /// batch reading. Must be called before `_next_parquet_batch()`.
    fn _init_parquet_stream(&mut self) -> PyResult<()> {
        if self.parquet_stream_active {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Parquet stream already active — call _close_parquet_stream() first",
            ));
        }

        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Open reader (serial fallback — unchanged)
        let reader = Fragment3DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        self.fragment_reader = Some(reader);
        self.parquet_stream_active = true;

        // Snapshot the sorted shard paths for the parallel read path. Mirrors
        // the discovery + lexical sort in `Fragment3DReader::open_dir` so both
        // paths visit shards in the same order.
        let mut snapshot: Vec<PathBuf> = std::fs::read_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |ext| ext == "mjf"))
            .collect();
        snapshot.sort(); // deterministic order — same lexical sort as open_dir
        self.shard_paths_snapshot = snapshot;
        self.parallel_shard_cursor = 0;

        Ok(())
    }

    /// Read the next batch of fragments and return processed Parquet rows.
    ///
    /// Returns a Python dict with the same format as `_collect_parquet_data()`,
    /// or `None` when all fragments have been consumed (EOF).
    ///
    /// Memory: O(batch_size) — only `batch_size` fragments are loaded at a time.
    #[pyo3(signature = (batch_size, world_bounds, max_batch_bytes=2_000_000_000))]
    fn _next_parquet_batch(
        &mut self,
        py: Python<'_>,
        batch_size: usize,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        max_batch_bytes: usize,
    ) -> PyResult<Option<PyObject>> {
        if !self.parquet_stream_active {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Parquet stream not active — call _init_parquet_stream() first",
            ));
        }

        let reader = self.fragment_reader.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Fragment3D reader is None")
        })?;

        // Read up to batch_size fragments, stopping early if byte budget exceeded.
        // Always read at least 1 fragment so we make progress.
        let mut groups: AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>> = AHashMap::new();
        let mut count = 0usize;
        let mut batch_bytes = 0usize;
        while count < batch_size && (count == 0 || batch_bytes < max_batch_bytes) {
            match reader.read_next() {
                Ok(Some(frag)) => {
                    batch_bytes += frag.estimate_bytes();
                    let key = (frag.tile_z, frag.tile_x, frag.tile_y, frag.tile_d);
                    groups.entry(key).or_default().push(frag);
                    count += 1;
                }
                Ok(None) => break,  // EOF
                Err(e) => return Err(pyo3::exceptions::PyIOError::new_err(e.to_string())),
            }
        }

        // EOF — no fragments read
        if count == 0 {
            return Ok(None);
        }

        // Process fragments into ParquetRows (GIL-released, parallel)
        let tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = groups.into_iter().collect();
        let wb = world_bounds;
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;

        let rows = py.allow_threads(|| {
            collect_parquet_rows(&tiles, &wb, max_zoom, base_cells)
        });

        // Build Python dict (same format as _collect_parquet_data)
        Ok(Some(build_batch_dict(py, &rows, &self.tags_registry)?))
    }

    /// Parallel sibling of `_next_parquet_batch` (same signature + behaviour
    /// contract; output equals serial modulo row order).
    ///
    /// Instead of reading one shard at a time through a single decoder, this
    /// chunks the snapshotted shard paths (`shard_paths_snapshot`, taken in
    /// `_init_parquet_stream`) by estimated uncompressed bytes and reads each
    /// chunk via `Fragment3DReader::read_all_grouped_parallel` (par_iter +
    /// DashMap merge). The `collect_parquet_rows` transform is byte-identical to
    /// the serial path; each tile's `Vec` is sorted by `feature_id` first to
    /// remove the only theoretical (tile, feature_id) ordering ambiguity.
    ///
    /// `io_threads` is read from `self.io_threads` (NOT an argument). EOF returns
    /// `Ok(None)`. Empty chunks are skipped iteratively (no recursion).
    ///
    /// Memory: O(chunk) — peak ≈ `max_batch_bytes` uncompressed plus the row
    /// staging for one chunk, independent of the total dataset size.
    #[pyo3(signature = (batch_size, world_bounds, max_batch_bytes=2_000_000_000))]
    fn _next_parquet_batch_parallel(
        &mut self,
        py: Python<'_>,
        batch_size: usize,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        max_batch_bytes: usize,
    ) -> PyResult<Option<PyObject>> {
        let _ = batch_size; // chunking is byte-budget driven; arg kept for signature parity
        if !self.parquet_stream_active {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Parquet stream not active — call _init_parquet_stream() first",
            ));
        }

        let wb = world_bounds;
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;
        let io_threads = self.io_threads;

        // Iterative loop to skip chunks that produce zero rows (no recursion).
        loop {
            let start = self.parallel_shard_cursor;
            let total = self.shard_paths_snapshot.len();
            if start >= total {
                return Ok(None); // EOF
            }

            // Accumulate shard paths until the estimated uncompressed bytes
            // (disk size × 3 — the same ZSTD ratio used elsewhere) reach the
            // budget. Always take at least one shard so we make progress.
            let mut end = start;
            let mut est = 0usize;
            while end < total && (end == start || est < max_batch_bytes) {
                est += std::fs::metadata(&self.shard_paths_snapshot[end])
                    .map(|m| m.len() as usize * 3)
                    .unwrap_or(0);
                end += 1;
            }
            let chunk: Vec<PathBuf> = self.shard_paths_snapshot[start..end].to_vec();
            self.parallel_shard_cursor = end;

            // GIL-released: parallel shard read + the (unchanged) transform.
            // Shard-read errors are propagated (matching the serial path's `?`),
            // NOT swallowed — a failed/corrupt shard must surface, never be
            // silently skipped with the cursor advancing past it (data loss).
            let rows = py
                .allow_threads(|| -> std::io::Result<Vec<ParquetRow>> {
                    let reader = Fragment3DReader::from_paths(chunk);
                    let groups = reader.read_all_grouped_parallel(io_threads, true)?;
                    // Determinism belt-and-suspenders: sort each tile's Vec by
                    // feature_id before the transform (cheap, deterministic).
                    let mut tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> =
                        groups.into_iter().collect();
                    for (_k, v) in tiles.iter_mut() {
                        v.sort_by(crate::fragment::frag_cmp);
                    }
                    Ok(collect_parquet_rows(&tiles, &wb, max_zoom, base_cells))
                })
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

            // Skip empty chunks while shards remain; otherwise emit the batch.
            if rows.is_empty() {
                continue;
            }

            // Build the SAME 9-column dict as the serial path (GIL held).
            return Ok(Some(build_batch_dict(py, &rows, &self.tags_registry)?));
        }
    }

    /// Like `_next_parquet_batch_parallel`, but builds the Arrow `RecordBatch`
    /// in Rust (GIL-released) and returns it via the Arrow C-Data interface —
    /// eliminating the GIL-held per-row `build_batch_dict` (PyList/PyBytes) and
    /// the Python-side `_dict_to_record_batch` (`pa.array(list(...))`) copies.
    /// Output is byte-identical modulo within-tile row order to the dict path.
    #[pyo3(signature = (batch_size, world_bounds, max_batch_bytes=2_000_000_000))]
    fn _next_parquet_batch_arrow(
        &mut self,
        py: Python<'_>,
        batch_size: usize,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        max_batch_bytes: usize,
    ) -> PyResult<Option<arrow::pyarrow::PyArrowType<arrow::record_batch::RecordBatch>>> {
        let _ = batch_size; // chunking is byte-budget driven; arg kept for signature parity
        if !self.parquet_stream_active {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Parquet stream not active — call _init_parquet_stream() first",
            ));
        }

        let wb = world_bounds;
        let max_zoom = self.max_zoom;
        let base_cells = self.base_cells;
        let io_threads = self.io_threads;

        loop {
            let start = self.parallel_shard_cursor;
            let total = self.shard_paths_snapshot.len();
            if start >= total {
                return Ok(None); // EOF
            }

            let mut end = start;
            let mut est = 0usize;
            while end < total && (end == start || est < max_batch_bytes) {
                est += std::fs::metadata(&self.shard_paths_snapshot[end])
                    .map(|m| m.len() as usize * 3)
                    .unwrap_or(0);
                end += 1;
            }
            let chunk: Vec<PathBuf> = self.shard_paths_snapshot[start..end].to_vec();
            self.parallel_shard_cursor = end;

            let tags = &self.tags_registry;
            // Everything (read + transform + RecordBatch build) is GIL-released.
            let batch = py
                .allow_threads(|| -> Result<Option<arrow::record_batch::RecordBatch>, String> {
                    let reader = Fragment3DReader::from_paths(chunk);
                    let groups = reader
                        .read_all_grouped_parallel(io_threads, true)
                        .map_err(|e| e.to_string())?;
                    let mut tiles: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> =
                        groups.into_iter().collect();
                    for (_k, v) in tiles.iter_mut() {
                        v.sort_by(crate::fragment::frag_cmp);
                    }
                    let rows = collect_parquet_rows(&tiles, &wb, max_zoom, base_cells);
                    if rows.is_empty() {
                        return Ok(None);
                    }
                    Ok(Some(build_batch_recordbatch(&rows, tags)?))
                })
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

            match batch {
                None => continue, // empty chunk — skip while shards remain
                Some(b) => return Ok(Some(arrow::pyarrow::PyArrowType(b))),
            }
        }
    }

    /// Close the streaming Parquet iterator and release resources.
    fn _close_parquet_stream(&mut self) -> PyResult<()> {
        self.fragment_reader.take();
        self.parquet_stream_active = false;
        Ok(())
    }

    /// Add an OBJ file directly — parse, project, clip, and write fragments in Rust.
    ///
    /// This avoids creating Python intermediate objects entirely.
    /// Memory: O(1 mesh) — the OBJ vertices/faces are freed after clipping.
    ///
    /// Args:
    ///   path: Path to the OBJ file.
    ///   bounds: World bounding box (xmin, ymin, zmin, xmax, ymax, zmax).
    ///   tags: Property dict to attach to the feature.
    ///
    /// Returns the assigned feature ID, also for a mesh that reaches no tile
    /// at `max_zoom`: such a mesh is counted by `last_dropped_count` (0 or 1
    /// for this call) and `dropped_count`, without a line on stderr.
    fn add_obj_file(
        &mut self,
        path: &str,
        bounds: (f64, f64, f64, f64, f64, f64),
        tags: &Bound<'_, PyDict>,
    ) -> PyResult<FeatureId> {
        self.last_dropped = 0;
        let (xmin, ymin, zmin, xmax, ymax, zmax) = bounds;
        let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
        let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

        // Parse OBJ in Rust
        let (vertices, faces) = obj_parser::parse_obj(path)?;

        // Refused after a generate call before an id is taken; opened again
        // after a batch call.
        let writer = self.fragment_writer.get(&self.frag_dir, &self.shard_counter)?;

        // Assign feature ID and store tags
        let fid = self.feature_count;
        self.feature_count = checked_next_fid(fid, 1)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let mut tag_vec: Vec<(String, TagValue)> = Vec::new();
        for (k, v) in tags.iter() {
            if v.is_none() {
                continue;
            }
            let key: String = k.extract()?;
            if v.is_instance_of::<PyBool>() {
                tag_vec.push((key, TagValue::Bool(v.extract()?)));
            } else if v.is_instance_of::<PyString>() {
                tag_vec.push((key, TagValue::Str(v.extract()?)));
            } else if v.is_instance_of::<PyFloat>() {
                tag_vec.push((key, TagValue::Float(v.extract()?)));
            } else if v.is_instance_of::<PyInt>() {
                tag_vec.push((key, TagValue::Int(v.extract()?)));
            }
        }
        self.tags_registry.insert(fid, tag_vec);

        // Build indexed mesh in [0,1]³ normalized coords
        let (positions, indices, bb) = build_indexed_mesh(
            &vertices, &faces, xmin, ymin, zmin, dx, dy, dz,
        );
        drop(vertices);
        drop(faces);

        // Pre-simplify per zoom level, then clip each LOD to its zoom
        let fragments = simplify_and_clip_per_zoom(
            &positions, &indices, bb,
            self.min_zoom, self.max_zoom, self.base_cells, self.buffer, true,
        );
        let stored = has_fragment_at(&fragments, self.max_zoom);
        drop(positions);
        drop(indices);

        // Write fragments to disk
        for ((tz, tx, ty, td), cf) in fragments {
            let frag = Fragment3D {
                feature_id: fid,
                tile_z: tz,
                tile_x: tx,
                tile_y: ty,
                tile_d: td,
                geom_type: cf.geom_type,
                xy: cf.xy.iter().map(|&v| v as f32).collect(),
                z: cf.z.iter().map(|&v| v as f32).collect(),
                ring_lengths: cf.ring_lengths,
            };
            writer.write(&frag)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }

        // One feature: counted, not said (as `add_feature`).
        self.record_dropped(u64::from(!stored), 1, None, false);
        Ok(fid)
    }

    /// Add multiple OBJ files in parallel using rayon.
    ///
    /// Tags are extracted from Python dicts while holding the GIL,
    /// then the GIL is released for parallel Rust processing.
    /// Each rayon thread parses an OBJ, projects to [0,1]³, clips through
    /// the octree, and writes fragments to disk under a mutex.
    ///
    /// Memory: O(N_cores * 1 mesh) — only in-flight meshes are in memory.
    ///
    /// Args:
    ///   paths: List of OBJ file paths.
    ///   bounds: World bounding box (xmin, ymin, zmin, xmax, ymax, zmax).
    ///   tags_list: List of property dicts (one per file).
    ///
    /// Returns the list of assigned feature IDs of the files that were read
    /// and written, including those of meshes that reach no tile at
    /// `max_zoom` (counted by `last_dropped_count`). Every file takes an id
    /// before any is read: one that cannot be read is skipped, is not in the
    /// list and is not counted. A record of it is written to `errors.jsonl`
    /// only when the generator has a run folder (`_set_run_dir`); without one,
    /// nothing about it is written or printed.
    ///
    /// A call that raises (ids exhausted, a tag that cannot be read, a fatal
    /// write error) leaves the generator as it was: no fragment file, id or
    /// tags of the call remain.
    #[pyo3(signature = (paths, bounds, tags_list, ingest_threads=0, simplify=true))]
    fn add_obj_files(
        &mut self,
        py: Python<'_>,
        paths: Vec<String>,
        bounds: (f64, f64, f64, f64, f64, f64),
        tags_list: &Bound<'_, PyList>,
        ingest_threads: usize,
        simplify: bool,
    ) -> PyResult<Vec<FeatureId>> {
        self.last_dropped = 0;
        let n_files = paths.len();
        if n_files != tags_list.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "paths and tags_list must have the same length"));
        }

        let (xmin, ymin, zmin, xmax, ymax, zmax) = bounds;
        let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
        let dz = if zmax != zmin { zmax - zmin } else { 1.0 };
        // Capture the param as a local so the rayon closures below capture a bool (not the
        // `crate::simplify` module, which shares the `simplify` name in value position).
        let do_simplify = simplify;

        // Pre-assign sequential feature IDs (all or none: past the limit the
        // call fails before anything is written). The id counter and the tags
        // registry take the call's ids and tags only when it succeeds (at the
        // end), so a call that fails leaves both as they were.
        let base_fid = self.feature_count;
        let end_fid = checked_next_fid(base_fid, n_files)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let fids: Vec<FeatureId> = (base_fid..end_fid).collect();

        // The call's file numbering continues from the previous call, and
        // moves on by this call's inputs whether it succeeds or not.
        let file_base = self.obj_files_next_index;
        self.obj_files_next_index += n_files;

        // Extract all tags from Python dicts (GIL held)
        let mut call_tags: Vec<(FeatureId, Vec<(String, TagValue)>)> = Vec::with_capacity(n_files);
        for (i, item) in tags_list.iter().enumerate() {
            let tags_dict: &Bound<'_, PyDict> = item.downcast()?;
            let mut tag_vec: Vec<(String, TagValue)> = Vec::new();
            for (k, v) in tags_dict.iter() {
                if v.is_none() { continue; }
                let key: String = k.extract()?;
                if v.is_instance_of::<PyBool>() {
                    tag_vec.push((key, TagValue::Bool(v.extract()?)));
                } else if v.is_instance_of::<PyString>() {
                    tag_vec.push((key, TagValue::Str(v.extract()?)));
                } else if v.is_instance_of::<PyFloat>() {
                    tag_vec.push((key, TagValue::Float(v.extract()?)));
                } else if v.is_instance_of::<PyInt>() {
                    tag_vec.push((key, TagValue::Int(v.extract()?)));
                }
            }
            call_tags.push((fids[i], tag_vec));
        }

        // Close the single-feature writer — add_obj_files writes files of its
        // own; the next single-feature call opens a new writer.
        self.finish_feature_writer(ClosedBy::Batch)?;

        let min_zoom = self.min_zoom;
        let max_zoom = self.max_zoom;
        let buffer = self.buffer;
        let base_cells = self.base_cells;

        // Each file gets its own fragment output file — completely lock-free.
        // Files are named per input index, counted over the generator's life
        // (`file_base` + the index in this call): frag_{index}.mjf
        // Encoding phase reads all fragment files and groups by tile key.
        let frag_dir = self.frag_dir.clone();

        let mut indexed_paths: Vec<(usize, &String)> = paths.iter().enumerate().collect();
        indexed_paths.sort_by(|a, b| {
            let size_a = std::fs::metadata(a.1).map(|m| m.len()).unwrap_or(0);
            let size_b = std::fs::metadata(b.1).map(|m| m.len()).unwrap_or(0);
            size_b.cmp(&size_a)
        });

        // WS-D error-log facility: streams `errors.jsonl` + `run_summary.json`
        // to `run_dir` when set; in-memory only otherwise (no behavior change
        // for existing callers). Constructed before the GIL is released so the
        // dir-open failure is a normal early PyErr (collect-then-raise pattern
        // is only for failures discovered inside the rayon pool).
        let collector = ErrorCollector::new(self.run_dir.clone())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let collector_ref = &collector;
        // Successful fids (honest count) — only files that parsed and wrote
        // every fragment cleanly. Bounded O(n_files); rayon-safe.
        let ok_fids: std::sync::Mutex<Vec<FeatureId>> = std::sync::Mutex::new(Vec::new());
        let ok_fids_ref = &ok_fids;
        // Files read and returned whose mesh has no fragment at `max_zoom`.
        // Each file adds at most once, on the thread that ingests it; read
        // after the pool has finished.
        let dropped = AtomicU64::new(0);
        let dropped_ref = &dropped;
        // Every fragment file the call starts, listed before it is created:
        // removed again unless the call succeeds (`CallFiles`).
        let mut call_files = CallFiles::default();
        let call_files_ref = &call_files;
        let ingest_start = std::time::Instant::now();

        // Release GIL — parallel parse + project + clip + write
        // with_min_len(1) forces rayon to steal one file at a time.
        // No locks: each thread writes to its own file.
        let n_threads = ingest_threads;
        py.allow_threads(|| {
            let do_ingest = |indexed_paths: &[(usize, &String)]| {
            indexed_paths.par_iter().with_min_len(1).for_each(|(i, path)| {
                let fid = base_fid + *i as FeatureId;

                // Parse OBJ in Rust
                let (vertices, faces) = match obj_parser::parse_obj(path) {
                    Ok(vf) => vf,
                    Err(e) => {
                        // Non-fatal: skip this broken file, record + continue.
                        collector_ref.record_failure(
                            "ingest", Severity::NonFatal, path, "parse", &e.to_string(),
                        );
                        // Not returned, so not counted as dropped (it is
                        // recorded above instead).
                        return;
                    }
                };

                // Tracks any fatal write failure for THIS file (incl. nested
                // chunk writes). On any failure the file is not counted as ok
                // and its fragments may be incomplete — recorded as Fatal.
                let file_failed = std::sync::atomic::AtomicBool::new(false);
                // Whether any of the file's clip results has a fragment at
                // `max_zoom` (a large file is clipped there in chunks, on
                // several threads; the file counts once).
                let stored = std::sync::atomic::AtomicBool::new(false);

                // Build indexed mesh in [0,1]³ normalized coords
                let (positions, indices, bb) = build_indexed_mesh(
                    &vertices, &faces, xmin, ymin, zmin, dx, dy, dz,
                );
                drop(vertices);
                drop(faces);

                let n_tris = indices.len() / 3;
                const PARALLEL_CLIP_THRESHOLD: usize = 500_000;
                const CLIP_CHUNK_SIZE: usize = 50_000;

                // Write helper closure for fragment output. Returns the
                // checked io::Result so the caller can record a Fatal write
                // failure (writer-create / per-write / flush all checked —
                // NOT Drop, which take()s the writer making Drop a no-op).
                let write_clip_results = |clip_results: Vec<((u32,u32,u32,u32), ClipFeature)>,
                                          frag_path: PathBuf,
                                          fid: FeatureId| -> io::Result<()> {
                    call_files_ref.push(frag_path.clone());
                    let mut writer = Fragment3DWriter::new(&frag_path)?;
                    for ((tz, tx_coord, ty, td), cf) in clip_results {
                        let frag = Fragment3D {
                            feature_id: fid,
                            tile_z: tz, tile_x: tx_coord, tile_y: ty, tile_d: td,
                            geom_type: cf.geom_type,
                            xy: cf.xy.iter().map(|&v| v as f32).collect(),
                            z: cf.z.iter().map(|&v| v as f32).collect(),
                            ring_lengths: cf.ring_lengths,
                        };
                        writer.write(&frag)?;
                    }
                    writer.flush()?;
                    Ok(())
                };

                if n_tris >= PARALLEL_CLIP_THRESHOLD {
                    // Large file: cascaded pre-simplify for coarse zooms, chunk only max_zoom
                    let full_index_count = indices.len();

                    // Coarse zooms: cascade simplify (each step from previous result)
                    let mut cur_pos = positions.clone();
                    let mut cur_idx = indices.clone();
                    for zoom in (min_zoom..max_zoom).rev() {
                        let target_idx = simplify::compute_target_index_count(
                            base_cells, zoom, max_zoom, full_index_count,
                        );
                        let target_tris = target_idx / 3;
                        if target_tris == 0 { continue; }
                        let (sp, mut si) = simplify::simplify_mesh(&cur_pos, &cur_idx, target_tris);
                        if si.is_empty() { continue; }
                        filter_oversized_triangles(&sp, &mut si, tile_max_edge_sq_normalized(base_cells, zoom));
                        if si.is_empty() { continue; }
                        let cf = indexed_mesh_to_clip_feature(&sp, &si, bb);
                        let clip_results = octree_clip(&cf, zoom, zoom, buffer);
                        let frag_path = frag_dir.join(
                            format!("frag_{:05}_z{}.mjf", file_base + i, zoom)
                        );
                        if let Err(e) = write_clip_results(clip_results, frag_path, fid) {
                            collector_ref.record_failure(
                                "ingest", Severity::Fatal, path, "write", &e.to_string(),
                            );
                            file_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        cur_pos = sp;
                        cur_idx = si;
                    }

                    // Max zoom: chunk the full-resolution indexed mesh for parallel clipping
                    let chunk_count = (n_tris + CLIP_CHUNK_SIZE - 1) / CLIP_CHUNK_SIZE;
                    let indices_ref = &indices;
                    let positions_ref = &positions;
                    (0..chunk_count).into_par_iter().for_each(|chunk_idx| {
                        let start = chunk_idx * CLIP_CHUNK_SIZE * 3;
                        let end = (start + CLIP_CHUNK_SIZE * 3).min(indices_ref.len());
                        let chunk_indices = &indices_ref[start..end];
                        // Build ClipFeature directly from indexed chunk
                        let cn = chunk_indices.len() / 3;
                        let mut xy = Vec::with_capacity(cn * 4 * 2);
                        let mut z_vec = Vec::with_capacity(cn * 4);
                        let ring_lengths: Vec<u32> = vec![4; cn];
                        let mut cbb = BBox3D::empty();
                        for tri in 0..cn {
                            let i0 = chunk_indices[tri * 3] as usize;
                            let i1 = chunk_indices[tri * 3 + 1] as usize;
                            let i2 = chunk_indices[tri * 3 + 2] as usize;
                            for &vi in &[i0, i1, i2, i0] {
                                let px = positions_ref[vi * 3] as f64;
                                let py = positions_ref[vi * 3 + 1] as f64;
                                let pz = positions_ref[vi * 3 + 2] as f64;
                                xy.push(px);
                                xy.push(py);
                                z_vec.push(pz);
                                cbb.expand(px, py, pz);
                            }
                        }
                        let clip_feat = ClipFeature {
                            xy, z: z_vec, ring_lengths,
                            geom_type: TIN, bbox: cbb,
                        };
                        let clip_results = octree_clip(&clip_feat, max_zoom, max_zoom, buffer);
                        if has_fragment_at(&clip_results, max_zoom) {
                            stored.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let frag_path = frag_dir.join(
                            format!("frag_{:05}_c{:04}.mjf", file_base + i, chunk_idx)
                        );
                        if let Err(e) = write_clip_results(clip_results, frag_path, fid) {
                            collector_ref.record_failure(
                                "ingest", Severity::Fatal, path, "write", &e.to_string(),
                            );
                            file_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                } else {
                    // Small file: pre-simplify per zoom, clip each LOD
                    let clip_results = simplify_and_clip_per_zoom(
                        &positions, &indices, bb,
                        min_zoom, max_zoom, base_cells, buffer, do_simplify,
                    );
                    if has_fragment_at(&clip_results, max_zoom) {
                        stored.store(true, std::sync::atomic::Ordering::Relaxed);
                    }

                    let frag_path = frag_dir.join(format!("frag_{:05}.mjf", file_base + i));
                    if let Err(e) = write_clip_results(clip_results, frag_path, fid) {
                        collector_ref.record_failure(
                            "ingest", Severity::Fatal, path, "write", &e.to_string(),
                        );
                        file_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }

                // The chunks above have finished (`for_each` returns after
                // every chunk), so `stored` is the file's final answer.
                if !stored.load(std::sync::atomic::Ordering::Relaxed) {
                    dropped_ref.fetch_add(1, Ordering::Relaxed);
                }

                // Honest count: this file is OK only if it parsed and every
                // fragment wrote cleanly. Failed files are recorded above and
                // excluded from the returned fids.
                if !file_failed.load(std::sync::atomic::Ordering::Relaxed) {
                    collector_ref.inc_ok();
                    if let Ok(mut v) = ok_fids_ref.lock() {
                        v.push(fid);
                    }
                }
            });
            };

            if n_threads > 0 {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                    .expect("Failed to build ingest thread pool");
                pool.install(|| do_ingest(&indexed_paths));
            } else {
                do_ingest(&indexed_paths);
            }
        });

        // GIL re-held — safe to raise a typed PyErr now (NEVER inside the
        // rayon pool / allow_threads). Collect-then-raise: a Fatal write
        // failure was recorded with plain data inside the pool; surface it
        // here (mirrors the Parquet collect-then-? pattern).
        let _ = fids; // pre-assigned ids superseded by the honest set below
        let elapsed_s = ingest_start.elapsed().as_secs_f64();
        // A call that fails here (or panicked above) leaves the generator as
        // it was, as every earlier exit does: the files it started are removed
        // when `call_files` is dropped (they hold fragments under ids that the
        // next ingest assigns again), and the id counter and the tags registry
        // were never changed. Only the file numbering stays advanced, so no
        // name is used twice.
        collector.finish_summary("ingest", elapsed_s)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        if collector.had_fatal() {
            return Err(pyo3::exceptions::PyIOError::new_err(
                "add_obj_files: fatal write error during ingest (see errors.jsonl)",
            ));
        }
        // The call succeeded: its files, ids and tags are the generator's.
        call_files.keep = true;
        self.feature_count = end_fid;
        for (fid, tags) in call_tags {
            self.tags_registry.insert(fid, tags);
        }

        // Return only the successfully-ingested fids, in ascending order so
        // the result is deterministic regardless of rayon scheduling.
        let mut ok = ok_fids.into_inner().unwrap_or_default();
        ok.sort_unstable();
        // Of the ids returned, the dropped ones are not stored.
        self.record_dropped(dropped.into_inner(), ok.len() as u64, None, true);
        Ok(ok)
    }

    /// Add meshes from a Parquet file with pre-processed binary geometry.
    ///
    /// Each row is one mesh feature with flat binary columns for vertex
    /// positions (f32 LE, xyz triplets) and triangle indices (u32 LE).
    /// An optional string property column can provide per-feature tags.
    ///
    /// Processing is parallelised across rows using rayon. Each thread
    /// normalises the mesh into [0,1]³, runs cascaded QEM simplification
    /// and octree clipping per zoom level, then writes fragments to disk.
    ///
    /// Returns the number of features ingested (rows that got an id),
    /// including meshes that reach no tile at `max_zoom` (counted by
    /// `last_dropped_count`).
    #[pyo3(signature = (path, positions_col="positions", indices_col="indices", prop_col=None, prop_name=None, layer_type="meshes", bounds=(0.0,0.0,0.0,1.0,1.0,1.0)))]
    fn add_parquet_meshes(
        &mut self,
        py: Python<'_>,
        path: &str,
        positions_col: &str,
        indices_col: &str,
        prop_col: Option<&str>,
        prop_name: Option<&str>,
        layer_type: &str,
        bounds: (f64, f64, f64, f64, f64, f64),
    ) -> PyResult<u64> {
        use arrow::array::{Array, LargeBinaryArray, BinaryArray, StringArray, LargeStringArray};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use std::fs::File;
        use std::sync::Mutex;

        self.last_dropped = 0;

        let (xmin, ymin, zmin, xmax, ymax, zmax) = bounds;
        let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
        let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

        // Close the single-feature writer; we'll use per-thread shard writers
        // (the next single-feature call opens a new one)
        self.finish_feature_writer(ClosedBy::Batch)?;

        let min_zoom = self.min_zoom;
        let max_zoom = self.max_zoom;
        let buffer = self.buffer;
        let base_cells = self.base_cells;

        let positions_col = positions_col.to_string();
        let indices_col = indices_col.to_string();
        let prop_col = prop_col.map(|s| s.to_string());
        let prop_name_str = prop_name.unwrap_or("name").to_string();
        let layer_type_str = layer_type.to_string();
        let path = path.to_string();

        // Ids are handed out in the order the rows are processed. Each one is
        // taken with the checked advance in one atomic step, so the counter
        // never passes MAX_FEATURE_ID and no two rows get the same id. A row
        // that finds the ids exhausted gets none and keeps the first such
        // error here; the call then fails (see below).
        let fid_counter = AtomicU64::new(self.feature_count);
        let fid_counter_ref = &fid_counter;
        let exhausted: Mutex<Option<String>> = Mutex::new(None);
        let exhausted_ref = &exhausted;
        // Rows with an id and no fragment at `max_zoom`; each row adds at most
        // once, on the thread that clips it. Read after the threads are done.
        let dropped = AtomicU64::new(0);
        let dropped_ref = &dropped;

        // Per-thread fragment writers for lock-free parallelism
        let n_writers = rayon::current_num_threads() + 1;
        // The call's own shard files: removed again if the call fails.
        let call_shards: Vec<PathBuf> = (0..n_writers)
            .map(|_| shard_path(&self.frag_dir, self.shard_counter.fetch_add(1, Ordering::Relaxed)))
            .collect();
        let writers: Vec<Mutex<Fragment3DWriter>> = call_shards
            .iter()
            .map(|shard_path| {
                Mutex::new(
                    Fragment3DWriter::new(shard_path)
                        .expect("Failed to create fragment shard file")
                )
            })
            .collect();
        let writers_ref = &writers;

        // Read Parquet and process batches — GIL released
        let all_tags: PyResult<Vec<Vec<(FeatureId, Vec<(String, TagValue)>)>>> = py.allow_threads(|| {
            use arrow::datatypes::DataType;
            use crate::streaming2d::{
                batch_read_error, check_column_type, is_dictionary_text, plain_text_column,
            };
            let file = File::open(&path).expect("Cannot open parquet file");
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("Parquet reader error");

            // Column types are checked once against the file's schema: an
            // unsupported type is an error, not rows skipped or left unnamed.
            {
                let schema = builder.schema();
                let binary = |dt: &DataType| matches!(dt, DataType::Binary | DataType::LargeBinary);
                check_column_type(schema, &path, "positions", &positions_col, binary)?;
                check_column_type(schema, &path, "indices", &indices_col, binary)?;
                if let Some(name) = prop_col.as_deref() {
                    check_column_type(schema, &path, "property", name, |dt| {
                        matches!(dt, DataType::Utf8 | DataType::LargeUtf8) || is_dictionary_text(dt)
                    })?;
                }
            }
            let reader = builder.build().expect("Parquet build error");

            let mut batch_tags = Vec::new();

            for batch_result in reader {
                let batch = batch_result.map_err(|e| batch_read_error(&path, e))?;

                let pos_col_idx = batch.schema().index_of(&positions_col)
                    .expect("positions column not found");
                let idx_col_idx = batch.schema().index_of(&indices_col)
                    .expect("indices column not found");
                let pos_arr = batch.column(pos_col_idx);
                let idx_arr = batch.column(idx_col_idx);

                // Optional property column
                let prop_arr = match prop_col.as_ref() {
                    None => None,
                    Some(col_name) => {
                        let col_idx = batch.schema().index_of(col_name)
                            .expect("property column not found");
                        Some(plain_text_column(batch.column(col_idx), &path)?)
                    }
                };

                let n = batch.num_rows();

                // Collect row data for parallel processing
                struct RowData {
                    positions_bytes: Vec<u8>,
                    indices_bytes: Vec<u8>,
                    prop_value: Option<String>,
                }

                let mut rows: Vec<RowData> = Vec::with_capacity(n);

                for i in 0..n {
                    // Extract positions bytes
                    let pos_bytes = if let Some(a) = pos_arr.as_any().downcast_ref::<LargeBinaryArray>() {
                        if a.is_null(i) { continue; }
                        a.value(i).to_vec()
                    } else if let Some(a) = pos_arr.as_any().downcast_ref::<BinaryArray>() {
                        if a.is_null(i) { continue; }
                        a.value(i).to_vec()
                    } else {
                        continue;
                    };

                    // Extract indices bytes
                    let idx_bytes = if let Some(a) = idx_arr.as_any().downcast_ref::<LargeBinaryArray>() {
                        if a.is_null(i) { continue; }
                        a.value(i).to_vec()
                    } else if let Some(a) = idx_arr.as_any().downcast_ref::<BinaryArray>() {
                        if a.is_null(i) { continue; }
                        a.value(i).to_vec()
                    } else {
                        continue;
                    };

                    // Extract optional property
                    let prop_value = prop_arr.as_ref().and_then(|arr| {
                        if arr.is_null(i) { return None; }
                        if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
                            Some(a.value(i).to_string())
                        } else if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
                            Some(a.value(i).to_string())
                        } else {
                            None
                        }
                    });

                    rows.push(RowData { positions_bytes: pos_bytes, indices_bytes: idx_bytes, prop_value });
                }

                // Process rows in parallel
                let this_tags: Vec<(FeatureId, Vec<(String, TagValue)>)> = rows.par_iter()
                    .filter_map(|row| {
                        // Deserialize positions: flat f32 LE bytes → Vec<f32>
                        let n_floats = row.positions_bytes.len() / 4;
                        if n_floats < 3 || n_floats % 3 != 0 { return None; }
                        let mut positions = Vec::with_capacity(n_floats);
                        for chunk in row.positions_bytes.chunks_exact(4) {
                            positions.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                        }

                        // Deserialize indices: flat u32 LE bytes → Vec<u32>
                        let n_ints = row.indices_bytes.len() / 4;
                        if n_ints < 3 || n_ints % 3 != 0 { return None; }
                        let mut indices = Vec::with_capacity(n_ints);
                        for chunk in row.indices_bytes.chunks_exact(4) {
                            indices.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                        }

                        let n_verts = n_floats / 3;

                        // Validate: all indices must be in range
                        if indices.iter().any(|&idx| idx as usize >= n_verts) {
                            return None;
                        }

                        // Normalize positions to [0,1]³ in-place
                        let mut bb = BBox3D::empty();
                        for v in 0..n_verts {
                            let px = ((positions[v * 3] as f64 - xmin) / dx) as f32;
                            let py = ((positions[v * 3 + 1] as f64 - ymin) / dy) as f32;
                            let pz = ((positions[v * 3 + 2] as f64 - zmin) / dz) as f32;
                            positions[v * 3] = px;
                            positions[v * 3 + 1] = py;
                            positions[v * 3 + 2] = pz;
                            bb.expand(px as f64, py as f64, pz as f64);
                        }

                        // Assign feature ID
                        let fid = match fid_counter_ref.fetch_update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |current| checked_next_fid(current, 1).ok(),
                        ) {
                            Ok(fid) => fid,
                            Err(current) => {
                                let mut first = exhausted_ref.lock().unwrap();
                                if first.is_none() {
                                    *first = checked_next_fid(current, 1).err();
                                }
                                return None;
                            }
                        };

                        // Build tags
                        let mut tags: Vec<(String, TagValue)> = Vec::with_capacity(2);
                        tags.push(("layer_type".to_string(), TagValue::Str(layer_type_str.clone())));
                        if let Some(ref val) = row.prop_value {
                            tags.push((prop_name_str.clone(), TagValue::Str(val.clone())));
                        }

                        // Simplify + clip per zoom level
                        let fragments = simplify_and_clip_per_zoom(
                            &positions, &indices, bb,
                            min_zoom, max_zoom, base_cells, buffer, true,
                        );
                        if !has_fragment_at(&fragments, max_zoom) {
                            dropped_ref.fetch_add(1, Ordering::Relaxed);
                        }

                        // Write fragments to shard
                        let writer_idx = rayon::current_thread_index().unwrap_or(n_writers - 1);
                        let mut w = writers_ref[writer_idx].lock().unwrap();
                        for ((tz, tx, ty, td), cf) in fragments {
                            let frag = Fragment3D {
                                feature_id: fid,
                                tile_z: tz,
                                tile_x: tx,
                                tile_y: ty,
                                tile_d: td,
                                geom_type: cf.geom_type,
                                xy: cf.xy.iter().map(|&v| v as f32).collect(),
                                z: cf.z.iter().map(|&v| v as f32).collect(),
                                ring_lengths: cf.ring_lengths,
                            };
                            w.write(&frag).ok();
                        }

                        Some((fid, tags))
                    })
                    .collect();

                if let Some(msg) = exhausted_ref.lock().unwrap().take() {
                    return Err(pyo3::exceptions::PyValueError::new_err(msg));
                }
                batch_tags.push(this_tags);
            }

            Ok(batch_tags)
        });
        // A failed call leaves the generator as it was: the batches before the
        // failure wrote fragments under feature ids that the next ingest would
        // assign again, so the call's shard files go, and neither the feature
        // count nor the tags registry has been touched.
        let all_tags = match all_tags {
            Ok(tags) => tags,
            Err(e) => {
                drop(writers);
                for shard in &call_shards {
                    let _ = std::fs::remove_file(shard);
                }
                return Err(e);
            }
        };

        // Flush shard writers
        for w in &writers {
            w.lock().unwrap().flush()
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }

        // Collect tags into registry and update feature count
        let mut total_count: u64 = 0;
        for batch in all_tags {
            for (fid, tags) in batch {
                self.tags_registry.insert(fid, tags);
                total_count += 1;
            }
        }

        self.feature_count = fid_counter.load(Ordering::Relaxed);

        self.record_dropped(dropped.into_inner(), total_count, Some(layer_type), true);
        Ok(total_count)
    }

    /// Generate Neuroglancer precomputed legacy meshes from accumulated fragments.
    ///
    /// Unlike PBF3/3D Tiles which are tile-centric (one tile → many features),
    /// Neuroglancer meshes are segment-centric (one mesh per feature ID).
    ///
    /// For each feature:
    /// 1. Collect all fragments at max_zoom (highest resolution)
    /// 2. Merge geometry, unproject [0,1]³ → world coordinates
    /// 3. Vertex-dedup via hash map
    /// 4. Write binary mesh + JSON manifest + info file
    ///
    /// Directory structure:
    ///   {output_dir}/info                    — JSON {"@type":"neuroglancer_legacy_mesh"}
    ///   {output_dir}/{segment_id}            — binary mesh data
    ///   {output_dir}/{segment_id}:0          — JSON fragment manifest
    ///   {output_dir}/segment_properties/info — segment properties from tags
    ///
    /// Returns the number of segments written.
    #[pyo3(signature = (output_dir, world_bounds))]
    fn generate_neuroglancer(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64, f64, f64),
    ) -> PyResult<u32> {
        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments grouped by feature_id
        let mut reader = Fragment3DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let feature_groups = reader.read_all_grouped_by_feature()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        let (xmin, ymin, zmin, xmax, ymax, zmax) = world_bounds;
        let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
        let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

        let max_zoom = self.max_zoom;
        let out_dir = PathBuf::from(output_dir);
        let tags_ref = &self.tags_registry;

        // Process features in parallel
        let features: Vec<(FeatureId, Vec<Fragment3D>)> = feature_groups.into_iter().collect();

        let count = py.allow_threads(|| {
            // Create output directory
            std::fs::create_dir_all(&out_dir).ok();

            // Write info file
            let info = serde_json::json!({
                "@type": "neuroglancer_legacy_mesh",
                "segment_properties": "segment_properties"
            });
            let info_str = serde_json::to_string_pretty(&info).unwrap_or_default();
            std::fs::write(out_dir.join("info"), info_str).ok();

            // Process each feature in parallel
            let segment_count: u32 = features.par_iter()
                .map(|(feature_id, frags)| {
                    // Filter to max_zoom fragments only (highest resolution)
                    let max_zoom_frags: Vec<&Fragment3D> = frags.iter()
                        .filter(|f| f.tile_z == max_zoom)
                        .collect();

                    if max_zoom_frags.is_empty() {
                        return 0u32;
                    }

                    // Merge geometry with vertex deduplication
                    let mut vertex_map: AHashMap<(i64, i64, i64), u32> = AHashMap::new();
                    let mut positions: Vec<f32> = Vec::new();
                    let mut indices: Vec<u32> = Vec::new();

                    for frag in &max_zoom_frags {
                        let n_verts = frag.z.len();
                        let ring_lengths: Vec<usize> = if frag.ring_lengths.is_empty() {
                            vec![n_verts]
                        } else {
                            frag.ring_lengths.iter().map(|&r| r as usize).collect()
                        };

                        match frag.geom_type {
                            5 | 4 => {
                                // TIN / PolyhedralSurface
                                let mut offset = 0usize;
                                for &rl in &ring_lengths {
                                    let nv = if rl >= 4 { 3 } else { rl };
                                    if nv < 3 || offset + 2 >= n_verts {
                                        offset += rl;
                                        continue;
                                    }

                                    let mut tri = [0u32; 3];
                                    for vi_off in 0..3 {
                                        let vi = offset + vi_off;
                                        // Unproject to world coordinates
                                        let wx = xmin + frag.xy[vi * 2] as f64 * dx;
                                        let wy = ymin + frag.xy[vi * 2 + 1] as f64 * dy;
                                        let wz = zmin + frag.z[vi] as f64 * dz;

                                        // Quantize to float32 precision for dedup
                                        let wx_f32 = wx as f32;
                                        let wy_f32 = wy as f32;
                                        let wz_f32 = wz as f32;

                                        let key = (
                                            wx_f32.to_bits() as i64,
                                            wy_f32.to_bits() as i64,
                                            wz_f32.to_bits() as i64,
                                        );

                                        let idx = match vertex_map.get(&key) {
                                            Some(&idx) => idx,
                                            None => {
                                                let idx = vertex_map.len() as u32;
                                                vertex_map.insert(key, idx);
                                                positions.push(wx_f32);
                                                positions.push(wy_f32);
                                                positions.push(wz_f32);
                                                idx
                                            }
                                        };
                                        tri[vi_off] = idx;
                                    }

                                    // Skip degenerate triangles
                                    if is_valid_triangle(&positions, &tri, f32::MAX) {
                                        indices.extend_from_slice(&tri);
                                    }

                                    offset += rl;
                                }
                            }
                            _ => {
                                // Skip non-triangle geometry for mesh output
                            }
                        }
                    }

                    if positions.is_empty() || indices.is_empty() {
                        return 0u32;
                    }

                    let num_vertices = positions.len() / 3;

                    // Encode as Neuroglancer legacy mesh binary
                    // Layout: uint32 num_vertices | float32[N*3] xyz | uint32[M] indices
                    let mut buf: Vec<u8> = Vec::with_capacity(
                        4 + positions.len() * 4 + indices.len() * 4
                    );
                    buf.extend_from_slice(&(num_vertices as u32).to_le_bytes());
                    for &p in &positions {
                        buf.extend_from_slice(&p.to_le_bytes());
                    }
                    for &i in &indices {
                        buf.extend_from_slice(&i.to_le_bytes());
                    }

                    // Write binary mesh file
                    let seg_path = out_dir.join(feature_id.to_string());
                    std::fs::write(&seg_path, &buf).ok();

                    // Write fragment manifest JSON
                    let manifest = format!(
                        "{{\"fragments\":[\"{}\"]}}",
                        feature_id
                    );
                    let manifest_path = out_dir.join(format!("{}:0", feature_id));
                    std::fs::write(&manifest_path, manifest).ok();

                    1u32
                })
                .sum::<u32>();

            // Write segment_properties/info from tags_registry
            let sp_dir = out_dir.join("segment_properties");
            std::fs::create_dir_all(&sp_dir).ok();

            let mut ids: Vec<String> = Vec::new();
            let mut all_keys: Vec<String> = Vec::new();
            let mut seen_keys: AHashMap<String, usize> = AHashMap::new();
            let mut columns: Vec<Vec<serde_json::Value>> = Vec::new();

            // Collect all feature IDs and property keys
            let mut sorted_features: Vec<&(FeatureId, Vec<Fragment3D>)> = features.iter().collect();
            sorted_features.sort_by_key(|(fid, _)| *fid);

            for (fid, _) in &sorted_features {
                ids.push(fid.to_string());
                if let Some(tags) = tags_ref.get(fid) {
                    for (key, _) in tags {
                        if !seen_keys.contains_key(key) {
                            let col_idx = all_keys.len();
                            seen_keys.insert(key.clone(), col_idx);
                            all_keys.push(key.clone());
                            columns.push(Vec::new());
                        }
                    }
                }
            }

            // Fill column values
            for (fid, _) in &sorted_features {
                let tags = tags_ref.get(fid);
                for (ki, key) in all_keys.iter().enumerate() {
                    let val = tags.and_then(|t| {
                        t.iter().find(|(k, _)| k == key).map(|(_, v)| match v {
                            TagValue::Str(s) => serde_json::json!(s),
                            TagValue::Int(i) => serde_json::json!(i),
                            TagValue::Float(f) => serde_json::json!(f),
                            TagValue::Bool(b) => serde_json::json!(b),
                        })
                    }).unwrap_or(serde_json::json!(""));
                    columns[ki].push(val);
                }
            }

            // Build properties array
            let mut properties = Vec::new();
            for (ki, key) in all_keys.iter().enumerate() {
                let values = &columns[ki];
                // Determine type
                let all_numeric = values.iter().all(|v| v.is_number() || v == "");
                if all_numeric {
                    properties.push(serde_json::json!({
                        "id": key,
                        "type": "label",
                        "values": values
                    }));
                } else {
                    properties.push(serde_json::json!({
                        "id": key,
                        "type": "label",
                        "values": values
                    }));
                }
            }

            let sp_info = serde_json::json!({
                "@type": "neuroglancer_segment_properties",
                "inline": {
                    "ids": ids,
                    "properties": properties
                }
            });
            let sp_str = serde_json::to_string_pretty(&sp_info).unwrap_or_default();
            std::fs::write(sp_dir.join("info"), sp_str).ok();

            segment_count
        });

        self.tiles_written = count;
        Ok(count)
    }

    /// Generate per-feature .pbf3 files from accumulated fragments.
    ///
    /// Unlike tile-centric PBF3 (one tile → many features), this produces
    /// feature-centric PBF3 (one .pbf3 file per feature) for O(1) segment retrieval.
    ///
    /// When `multilod=True` (default), each .pbf3 contains one Layer per zoom level
    /// with genuine vertex reduction at coarser levels via grid-based clustering.
    /// When `multilod=False`, only max_zoom fragments are used (single-LOD, backward compat).
    ///
    /// Also writes `manifest.json` with per-feature bboxes, tags, and LOD count.
    ///
    /// Returns the number of feature files written.
    #[pyo3(signature = (output_dir, world_bounds, layer_name="default", multilod=true))]
    fn generate_feature_pbf3(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        layer_name: &str,
        multilod: bool,
    ) -> PyResult<u32> {
        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments grouped by feature_id
        let mut reader = Fragment3DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let feature_groups = reader.read_all_grouped_by_feature()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        let max_zoom = self.max_zoom;
        let extent = self.extent;
        let extent_z = self.extent_z;
        let base_cells = self.base_cells;
        let out_dir = PathBuf::from(output_dir);
        let tags_ref = &self.tags_registry;
        let wb = world_bounds;
        let layer = layer_name.to_string();

        let features: Vec<(FeatureId, Vec<Fragment3D>)> = feature_groups.into_iter().collect();

        // Results include lod_count for manifest
        let count = py.allow_threads(|| {
            std::fs::create_dir_all(&out_dir).ok();

            // Process each feature in parallel → collect results for manifest
            let results: Vec<(FeatureId, [f64; 6], usize, u32)> = features.par_iter()
                .filter_map(|(feature_id, frags)| {
                    if multilod {
                        // Multi-LOD: use all zoom levels
                        let all_refs: Vec<&Fragment3D> = frags.iter().collect();
                        if all_refs.is_empty() {
                            return None;
                        }

                        let tags = tags_ref.get(feature_id);
                        let (pbf3_bytes, bbox) = encode_feature_pbf3_multilod(
                            &all_refs, tags, &wb, max_zoom, extent, extent_z, base_cells,
                        );

                        if pbf3_bytes.is_empty() {
                            return None;
                        }

                        // Count distinct zoom levels
                        let mut zoom_set: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
                        for f in frags { zoom_set.insert(f.tile_z); }
                        let lod_count = zoom_set.len() as u32;
                        let byte_count = pbf3_bytes.len();

                        let feat_path = out_dir.join(format!("{}.pbf3", feature_id));
                        std::fs::write(&feat_path, pbf3_bytes).ok();

                        Some((*feature_id, bbox, byte_count, lod_count))
                    } else {
                        // Single-LOD: only max_zoom fragments (backward compat)
                        let max_zoom_frags: Vec<&Fragment3D> = frags.iter()
                            .filter(|f| f.tile_z == max_zoom)
                            .collect();

                        if max_zoom_frags.is_empty() {
                            return None;
                        }

                        let tags = tags_ref.get(feature_id);
                        let (pbf3_bytes, bbox) = encode_feature_pbf3(
                            &max_zoom_frags, tags, &wb, &layer, extent, extent_z,
                        );

                        if pbf3_bytes.is_empty() {
                            return None;
                        }

                        let byte_count = pbf3_bytes.len();
                        let feat_path = out_dir.join(format!("{}.pbf3", feature_id));
                        std::fs::write(&feat_path, pbf3_bytes).ok();

                        Some((*feature_id, bbox, byte_count, 1u32))
                    }
                })
                .collect();

            // Write manifest.json
            let (wb_xmin, wb_ymin, wb_zmin, wb_xmax, wb_ymax, wb_zmax) = wb;
            let mut features_json = serde_json::Map::new();
            for (fid, bbox, _byte_count, lod_count) in &results {
                let mut entry = serde_json::Map::new();
                entry.insert("bbox".to_string(), serde_json::json!([
                    bbox[0], bbox[1], bbox[2], bbox[3], bbox[4], bbox[5]
                ]));
                if multilod {
                    entry.insert("lod_count".to_string(), serde_json::json!(lod_count));
                }
                // Include tags
                if let Some(tag_list) = tags_ref.get(fid) {
                    let mut tags_obj = serde_json::Map::new();
                    for (k, v) in tag_list {
                        let jv = match v {
                            TagValue::Str(s) => serde_json::json!(s),
                            TagValue::Int(i) => serde_json::json!(i),
                            TagValue::Float(f) => serde_json::json!(f),
                            TagValue::Bool(b) => serde_json::json!(b),
                        };
                        tags_obj.insert(k.clone(), jv);
                    }
                    entry.insert("tags".to_string(), serde_json::Value::Object(tags_obj));
                }
                features_json.insert(fid.to_string(), serde_json::Value::Object(entry));
            }

            let version = if multilod { 2 } else { 1 };
            let mut manifest_map = serde_json::Map::new();
            manifest_map.insert("format".to_string(), serde_json::json!("mudm_feature_pbf3"));
            manifest_map.insert("version".to_string(), serde_json::json!(version));
            manifest_map.insert("feature_count".to_string(), serde_json::json!(results.len()));
            manifest_map.insert("world_bounds".to_string(), serde_json::json!([wb_xmin, wb_ymin, wb_zmin, wb_xmax, wb_ymax, wb_zmax]));
            if multilod {
                manifest_map.insert("multilod".to_string(), serde_json::json!(true));
            }
            manifest_map.insert("features".to_string(), serde_json::Value::Object(features_json));

            let manifest = serde_json::Value::Object(manifest_map);
            let manifest_str = serde_json::to_string_pretty(&manifest).unwrap_or_default();
            std::fs::write(out_dir.join("manifest.json"), manifest_str).ok();

            results.len() as u32
        });

        self.tiles_written = count;
        Ok(count)
    }

    /// Generate Neuroglancer multilod_draco output from accumulated fragments.
    ///
    /// Produces one `.index` manifest and one Draco fragment data file per segment.
    /// All zoom levels are used — lod 0 = max_zoom (finest), lod N = zoom 0 (coarsest).
    /// Fragment positions within each LOD are sorted in Z-curve (Morton) order.
    ///
    /// Output structure:
    ///   {output_dir}/info                    (@type: neuroglancer_multilod_draco)
    ///   {output_dir}/{seg_id}.index          (binary manifest)
    ///   {output_dir}/{seg_id}                (concatenated Draco fragments)
    ///   {output_dir}/segment_properties/info (metadata from tags)
    ///
    /// Returns the number of segments written.
    #[pyo3(signature = (output_dir, world_bounds, vertex_quantization_bits=10, max_memory_bytes=0, sharded=false, minishard_bits=6, shard_bits=0))]
    fn generate_neuroglancer_multilod(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64, f64, f64),
        vertex_quantization_bits: u8,
        max_memory_bytes: usize,
        sharded: bool,
        minishard_bits: u8,
        shard_bits: u8,
    ) -> PyResult<u32> {
        // WS-B: resolve the per-path memory ceiling (explicit arg wins, else the
        // generator's resolved ceiling). Now USED to derive the feature-bucket
        // count `k` so the read stays bounded to one bucket's decoded bytes.
        let max_memory_bytes = if max_memory_bytes > 0 {
            detect_max_memory_bytes(max_memory_bytes)
        } else {
            self.max_memory_bytes
        };

        // Flush and close the fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // WS-B: discover the sorted *.mjf shard paths (mirroring `open_dir`'s
        // discovery, but kept as an explicit list we hand to `from_paths` per
        // bucket). We do NOT open a whole-corpus reader.
        let shard_paths: Vec<PathBuf> = {
            let mut paths: Vec<PathBuf> = std::fs::read_dir(&self.frag_dir)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().map_or(false, |ext| ext == "mjf"))
                .collect();
            paths.sort(); // deterministic
            paths
        };

        // WS-B: derive the bucket count `k` from the configured ceiling. Each
        // bucket re-reads ALL shards (shards are unlabeled w.r.t. feature
        // distribution) but keeps ONLY the features whose `hash(fid) % k == b`,
        // so per-bucket resident bytes ≈ corpus_bytes / k. We fold the ZSTD
        // decode expansion (`*3`, matching the Parquet chunker at the
        // `len*3` estimate) into the residency estimate. `ng_bucket_count`
        // applies the SAME 0.8 × 0.4 = 0.32×ceiling per-bucket budget headroom
        // the 3D-tiles encode planner uses (the NG path formerly divided by the
        // bare ceiling → 3.125× too few buckets → the 139k-feature OOM). A huge
        // ceiling still yields k==1 (whole-corpus-equivalent, byte-identical
        // path).
        let est_resident_bytes: usize = shard_paths
            .iter()
            .map(|p| std::fs::metadata(p).map(|m| m.len() as usize * 3).unwrap_or(0))
            .sum();
        // Cap k so a pathologically tiny ceiling does not spin an unbounded
        // number of full re-read passes (mirrors the encode planner's K≤256). The
        // cap is NOT silent: if the ideal exceeds it the per-bucket peak runs
        // above plan, so warn (matching the encode path) — raise MUDM_MAX_MEMORY_GB.
        let k_ideal = ng_bucket_count(est_resident_bytes, max_memory_bytes);
        if k_ideal > 256 {
            eprintln!(
                "[ng] WARNING: corpus needs {} feature-buckets for the 0.32×ceiling \
                 target but K is capped at 256; per-bucket peak (~{} bytes) may \
                 exceed it. Raise MUDM_MAX_MEMORY_GB if this approaches physical RAM.",
                k_ideal, est_resident_bytes / 256,
            );
        }
        let k = k_ideal.min(256);
        NG_LAST_BUCKET_COUNT.store(k, Ordering::Relaxed);
        // WS-B: reset the per-bucket peak-resident probe at the START of the
        // generate (mirrors WS-C's reset-before-measure). The bucket loop below
        // observes the RETAINED bucket map's bytes via `observe_ng_resident_bytes`.
        NG_PEAK_RESIDENT_BYTES.store(0, Ordering::Relaxed);

        let (xmin, ymin, zmin, xmax, ymax, zmax) = world_bounds;
        let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let dy = if ymax != ymin { ymax - ymin } else { 1.0 };
        let dz = if zmax != zmin { zmax - zmin } else { 1.0 };

        let max_zoom = self.max_zoom;
        let qbits = vertex_quantization_bits;
        let qmax = ((1u32 << qbits) - 1) as f64;
        let out_dir = PathBuf::from(output_dir);
        let tags_ref = &self.tags_registry;
        let io_threads = self.io_threads;

        // WS-D: error-log facility. Streams to `run_dir` when set; in-memory only
        // otherwise (no new file / no behavior change for existing callers).
        // Built before the GIL is released so a dir-open failure is a normal
        // early PyErr.
        let collector = ErrorCollector::new(self.run_dir.clone())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let collector_ref = &collector;
        let phase_start = std::time::Instant::now();

        // chunk_shape = world extent / 2^max_zoom (finest tile size in world coords)
        let n_tiles = (1u32 << max_zoom) as f64;
        let chunk_shape = [dx / n_tiles, dy / n_tiles, dz / n_tiles];
        let grid_origin = [xmin as f32, ymin as f32, zmin as f32];

        // T6: opt-in `neuroglancer_uint64_sharded_v1` output. The loose
        // per-segment files stay the default. In sharded mode each segment's
        // (manifest, fragment bytes) is accumulated and packed into `.shard`
        // files AFTER the bucket loop (the shard index can only be built once all
        // per-feature bytes are known). NOTE: this accumulation holds the NG mesh
        // corpus in RAM — it does NOT preserve WS-B's per-bucket memory bound, so
        // it is an opt-in deploy-scale path; a streaming-to-disk writer is a
        // follow-up. The loose path is unchanged and stays bounded.
        let sharding_spec = crate::ng_sharded::ShardingSpec {
            preshift_bits: 0,
            minishard_bits: minishard_bits as u32,
            shard_bits: shard_bits as u32,
        };
        let sharded_segments: std::sync::Mutex<Vec<(FeatureId, Vec<u8>, Vec<u8>)>> =
            std::sync::Mutex::new(Vec::new());
        let sharded_ref = &sharded_segments;

        let count = py.allow_threads(|| {
            std::fs::create_dir_all(&out_dir).ok();

            // Write info file
            // Build the 4x3 transform matrix: identity scaling from stored model to model coords
            // stored_model_coord = grid_origin + vertex_offset + chunk_shape * 2^lod * (frag_pos + v/(2^bits-1))
            // The info transform maps stored model → model (identity for us since we use world coords)
            let transform = [
                1.0f64, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ];
            let mut info = serde_json::json!({
                "@type": "neuroglancer_multilod_draco",
                "vertex_quantization_bits": qbits,
                "transform": transform,
                "lod_scale_multiplier": 1.0,
                "segment_properties": "segment_properties"
            });
            if sharded {
                info["sharding"] = serde_json::json!({
                    "@type": "neuroglancer_uint64_sharded_v1",
                    "preshift_bits": 0,
                    "hash": "murmurhash3_x86_128",
                    "minishard_bits": minishard_bits,
                    "shard_bits": shard_bits,
                    "minishard_index_encoding": "raw",
                    "data_encoding": "raw"
                });
            }
            let info_str = serde_json::to_string_pretty(&info).unwrap_or_default();
            std::fs::write(out_dir.join("info"), info_str).ok();

            // WS-B feature-bucketed bounded read + sever the segment_properties
            // re-borrow. For each bucket b in 0..k we re-read ALL shards in
            // parallel (non-fatal: per-shard parse errors are folded into the
            // ErrorCollector, not aborted), keep ONLY the features with
            // `hash(fid) % k == b` (per-feature completeness — a feature is never
            // split across buckets), encode+write each, then DROP the bucket map
            // before the next bucket. Peak ≈ one bucket's decoded bytes, not the
            // whole corpus.
            //
            // We accumulate ONLY a lightweight set of every feature_id seen
            // across all buckets (geometry-independent) so segment_properties can
            // be built in a SEPARATE final pass from `tags_ref` — the heavy
            // per-feature geometry is dropped per bucket. The feature-bucket
            // partition is now applied INSIDE the reader's decode loop (see the
            // `(b, k)` args below), so no DefaultHasher is needed here.
            let mut seen_fids: std::collections::BTreeSet<FeatureId> =
                std::collections::BTreeSet::new();
            let mut segment_count: u32 = 0;
            // M1 (streaming_review.md): per-shard errors are deduped by message
            // ACROSS bucket passes instead of being recorded only on bucket 0.
            // The old `b == 0` gate assumed every pass sees the identical error
            // set; a TRANSIENT failure on bucket b > 0 (NFS hiccup, fd limit)
            // was silently swallowed while that bucket's share of the shard's
            // features went missing — silent data loss with a clean error log.
            let mut reported_shard_errors: std::collections::BTreeSet<String> =
                std::collections::BTreeSet::new();

            for b in 0..k {
                let reader = Fragment3DReader::from_paths(shard_paths.clone());
                // WS-B: pass (b, k) so the reader applies the feature-bucket
                // filter DURING the per-shard decode loop — only features with
                // `hash(fid) % k == b` are RETAINED, the rest are dropped before
                // they ever enter the merged map. `k == 1` is the no-filter
                // sentinel (whole-corpus-equivalent, byte-identical path). The
                // returned `bucket_map` is therefore ALREADY this bucket's
                // features — no post-filter pass is needed.
                let (bucket_map, errs) = match reader
                    .read_all_grouped_by_feature_parallel_collect_errors(io_threads, true, b, k)
                {
                    Ok(pair) => pair,
                    Err(e) => {
                        // Pool-build failure (not a per-shard parse error) — record
                        // once and skip this bucket.
                        collector_ref.record_failure(
                            "neuroglancer",
                            Severity::NonFatal,
                            "<bucket read>",
                            "read",
                            &e.to_string(),
                        );
                        continue;
                    }
                };

                // WS-B peak probe: measure the ACTUAL resident decoded-fragment
                // bytes of the map returned by the reader for this bucket and
                // take the max across buckets. With the filter-during-decode fix
                // this map is ALREADY restricted to `hash(fid) % k == b`, so it
                // scales ≈ corpus / k.
                let bucket_resident: usize = bucket_map
                    .values()
                    .flat_map(|frags| frags.iter())
                    .map(|f| f.estimate_bytes())
                    .sum();
                observe_ng_resident_bytes(bucket_resident);

                // Fold per-shard parse errors into the ErrorCollector, deduped
                // by message across bucket passes: a PERSISTENT corrupt shard is
                // reported exactly once (its message repeats every pass), while
                // a TRANSIENT failure unique to a later pass still surfaces
                // instead of being dropped by the old `b == 0` gate (M1).
                for msg in &errs {
                    if !reported_shard_errors.insert(msg.clone()) {
                        continue; // already reported on an earlier pass
                    }
                    // Split "<path>: <detail>" back into item / message.
                    let (item, detail) = match msg.split_once(": ") {
                        Some((p, d)) => (p, d),
                        None => (msg.as_str(), msg.as_str()),
                    };
                    collector_ref.record_failure(
                        "neuroglancer",
                        Severity::NonFatal,
                        item,
                        "parse",
                        detail,
                    );
                }

                // WS-B: `bucket_map` is ALREADY restricted to this bucket's
                // features (the filter was applied during decode), so we no
                // longer post-filter — we just materialize it for the parallel
                // encode. Per-feature completeness still holds: a feature's
                // fragments are merged across all shards within the one bucket
                // that owns its hash. This is what bounds peak RSS to ≈ 1/k.
                let bucket_features: Vec<(FeatureId, Vec<Fragment3D>)> =
                    bucket_map.into_iter().collect();

                for (fid, _) in &bucket_features {
                    seen_fids.insert(*fid);
                }

                let bucket_count: u32 = bucket_features.par_iter()
                .map(|(feature_id, frags)| {
                    // Group fragments by tile_z → BTreeMap for ordered iteration
                    let mut by_zoom: std::collections::BTreeMap<u32, Vec<&Fragment3D>> = std::collections::BTreeMap::new();
                    for frag in frags {
                        if frag.geom_type == 4 || frag.geom_type == 5 {
                            by_zoom.entry(frag.tile_z).or_default().push(frag);
                        }
                    }

                    if by_zoom.is_empty() {
                        return 0u32;
                    }

                    let num_lods = by_zoom.len() as u32;
                    let mut all_draco_data: Vec<u8> = Vec::new();
                    let mut lod_scales: Vec<f32> = Vec::new();
                    let mut vertex_offsets: Vec<f32> = Vec::new();
                    let mut num_fragments_per_lod: Vec<u32> = Vec::new();
                    // Per-LOD fragment positions and sizes
                    let mut all_frag_positions: Vec<Vec<[u32; 3]>> = Vec::new();
                    let mut all_frag_offsets: Vec<Vec<u32>> = Vec::new();

                    // Process each zoom level: max_zoom → 0 = lod 0 → lod N
                    for (&zoom, zoom_frags) in by_zoom.iter().rev() {
                        let lod = max_zoom.saturating_sub(zoom);
                        let lod_scale = (1u32 << lod) as f32;
                        lod_scales.push(lod_scale);

                        // Vertex offsets (zero for now since we quantize per-fragment)
                        vertex_offsets.push(0.0);
                        vertex_offsets.push(0.0);
                        vertex_offsets.push(0.0);

                        // Group fragments by tile position (tile_x, tile_y, tile_d)
                        let mut by_tile: std::collections::BTreeMap<(u32, u32, u32), Vec<&Fragment3D>> = std::collections::BTreeMap::new();
                        for frag in zoom_frags {
                            by_tile.entry((frag.tile_x, frag.tile_y, frag.tile_d)).or_default().push(frag);
                        }

                        // Sort by Morton code
                        let mut tile_keys: Vec<(u32, u32, u32)> = by_tile.keys().cloned().collect();
                        tile_keys.sort_by(|a, b| crate::morton::morton_cmp(*a, *b));

                        let mut frag_positions: Vec<[u32; 3]> = Vec::new();
                        let mut frag_offsets: Vec<u32> = Vec::new();

                        for (tx, ty, td) in &tile_keys {
                            let tile_frags = &by_tile[&(*tx, *ty, *td)];

                            // Merge all TIN fragments in this tile into one mesh
                            let mut vertex_map: AHashMap<(i64, i64, i64), u32> = AHashMap::new();
                            let mut positions: Vec<f32> = Vec::new();
                            let mut indices: Vec<u32> = Vec::new();

                            for frag in tile_frags {
                                let n_verts = frag.z.len();
                                let ring_lengths: Vec<usize> = if frag.ring_lengths.is_empty() {
                                    vec![n_verts]
                                } else {
                                    frag.ring_lengths.iter().map(|&r| r as usize).collect()
                                };

                                let mut offset = 0usize;
                                for &rl in &ring_lengths {
                                    let nv = if rl >= 4 { 3 } else { rl };
                                    if nv < 3 || offset + 2 >= n_verts {
                                        offset += rl;
                                        continue;
                                    }

                                    let mut tri = [0u32; 3];
                                    for vi_off in 0..3 {
                                        let vi = offset + vi_off;
                                        let wx = xmin + frag.xy[vi * 2] as f64 * dx;
                                        let wy = ymin + frag.xy[vi * 2 + 1] as f64 * dy;
                                        let wz = zmin + frag.z[vi] as f64 * dz;

                                        let wx_f32 = wx as f32;
                                        let wy_f32 = wy as f32;
                                        let wz_f32 = wz as f32;

                                        let key = (
                                            wx_f32.to_bits() as i64,
                                            wy_f32.to_bits() as i64,
                                            wz_f32.to_bits() as i64,
                                        );

                                        let idx = match vertex_map.get(&key) {
                                            Some(&idx) => idx,
                                            None => {
                                                let idx = vertex_map.len() as u32;
                                                vertex_map.insert(key, idx);
                                                positions.push(wx_f32);
                                                positions.push(wy_f32);
                                                positions.push(wz_f32);
                                                idx
                                            }
                                        };
                                        tri[vi_off] = idx;
                                    }

                                    if is_valid_triangle(&positions, &tri, f32::MAX) {
                                        indices.extend_from_slice(&tri);
                                    }
                                    offset += rl;
                                }
                            }

                            if positions.is_empty() || indices.is_empty() {
                                continue;
                            }

                            // Quantize world-coord positions to [0, 2^bits) within this tile's bounding box
                            let tile_scale = (1u32 << zoom) as f64;
                            let tile_xmin = xmin + (*tx as f64 / tile_scale) * dx;
                            let tile_ymin = ymin + (*ty as f64 / tile_scale) * dy;
                            let tile_zmin = zmin + (*td as f64 / tile_scale) * dz;
                            let tile_dx = dx / tile_scale;
                            let tile_dy = dy / tile_scale;
                            let tile_dz = dz / tile_scale;

                            let n_mesh_verts = positions.len() / 3;
                            let mut quant_positions: Vec<u32> = Vec::with_capacity(n_mesh_verts * 3);
                            for i in 0..n_mesh_verts {
                                let wx = positions[i * 3] as f64;
                                let wy = positions[i * 3 + 1] as f64;
                                let wz = positions[i * 3 + 2] as f64;
                                let qx = ((wx - tile_xmin) / tile_dx * qmax).round().max(0.0).min(qmax) as u32;
                                let qy = ((wy - tile_ymin) / tile_dy * qmax).round().max(0.0).min(qmax) as u32;
                                let qz = ((wz - tile_zmin) / tile_dz * qmax).round().max(0.0).min(qmax) as u32;
                                quant_positions.push(qx);
                                quant_positions.push(qy);
                                quant_positions.push(qz);
                            }

                            // Encode with Draco. Thread the SAME vertex_quantization_bits
                            // used to pre-quantize above (`qbits`) into the encoder so the
                            // lossless grid-identity transform spans [0, 2^qbits - 1].
                            match crate::encoder_draco::encode_draco_mesh(&quant_positions, &indices, qbits) {
                                Ok(draco_bytes) => {
                                    frag_positions.push([*tx, *ty, *td]);
                                    frag_offsets.push(draco_bytes.len() as u32);
                                    all_draco_data.extend_from_slice(&draco_bytes);
                                }
                                Err(e) => {
                                    // WS-D: a degenerate/un-encodable tile mesh is a
                                    // NON-FATAL skip — report it (not silently
                                    // dropped) and continue. The skip itself does
                                    // not change healthy-feature geometry bytes.
                                    collector_ref.record_failure(
                                        "neuroglancer",
                                        Severity::NonFatal,
                                        &format!(
                                            "feature {} tile ({},{},{})",
                                            feature_id, tx, ty, td
                                        ),
                                        "draco_encode",
                                        &e,
                                    );
                                }
                            }
                        }

                        num_fragments_per_lod.push(frag_positions.len() as u32);
                        all_frag_positions.push(frag_positions);
                        all_frag_offsets.push(frag_offsets);
                    }

                    if all_draco_data.is_empty() {
                        return 0u32;
                    }

                    // Write .index binary manifest
                    let mut index_buf: Vec<u8> = Vec::new();
                    // chunk_shape: 3 x float32le
                    for &cs in &chunk_shape {
                        index_buf.extend_from_slice(&(cs as f32).to_le_bytes());
                    }
                    // grid_origin: 3 x float32le
                    for &go in &grid_origin {
                        index_buf.extend_from_slice(&go.to_le_bytes());
                    }
                    // num_lods: uint32le
                    index_buf.extend_from_slice(&num_lods.to_le_bytes());
                    // lod_scales: num_lods x float32le
                    for &ls in &lod_scales {
                        index_buf.extend_from_slice(&ls.to_le_bytes());
                    }
                    // vertex_offsets: num_lods * 3 x float32le (C-order [num_lods, 3])
                    for &vo in &vertex_offsets {
                        index_buf.extend_from_slice(&vo.to_le_bytes());
                    }
                    // num_fragments_per_lod: num_lods x uint32le
                    for &nf in &num_fragments_per_lod {
                        index_buf.extend_from_slice(&nf.to_le_bytes());
                    }
                    // Per-LOD: fragment_positions [3, N] uint32le then fragment_offsets [N] uint32le
                    for lod_idx in 0..num_lods as usize {
                        let fp = &all_frag_positions[lod_idx];
                        let fo = &all_frag_offsets[lod_idx];
                        // fragment_positions: [3, num_fragments] uint32le — column-major per spec
                        // x values
                        for pos in fp { index_buf.extend_from_slice(&pos[0].to_le_bytes()); }
                        // y values
                        for pos in fp { index_buf.extend_from_slice(&pos[1].to_le_bytes()); }
                        // z values
                        for pos in fp { index_buf.extend_from_slice(&pos[2].to_le_bytes()); }
                        // fragment_offsets: [num_fragments] uint32le
                        for &off in fo { index_buf.extend_from_slice(&off.to_le_bytes()); }
                    }

                    if sharded {
                        // Accumulate (label, manifest, fragment bytes) for the
                        // final shard-assembly pass; loose files are NOT written
                        // in this mode. write_sharded sorts internally, so the
                        // parallel push order does not affect output.
                        sharded_ref
                            .lock()
                            .unwrap()
                            .push((*feature_id, index_buf, all_draco_data));
                    } else {
                        let index_path = out_dir.join(format!("{}.index", feature_id));
                        std::fs::write(&index_path, &index_buf).ok();
                        // Write concatenated Draco data
                        let data_path = out_dir.join(feature_id.to_string());
                        std::fs::write(&data_path, &all_draco_data).ok();
                    }

                    1u32
                })
                .sum::<u32>();

                segment_count += bucket_count;
                // `bucket_features` (the heavy per-feature geometry for THIS
                // bucket) is dropped here at the end of the loop iteration,
                // before the next bucket is read — this is what bounds peak RSS.
            }

            // T6: assemble the sharded output now that every segment's bytes are
            // known (the shard index references all minishard indexes). In loose
            // mode the per-segment files were written inside the loop instead.
            if sharded {
                let segs = std::mem::take(&mut *sharded_ref.lock().unwrap());
                if let Err(e) = crate::ng_sharded::write_sharded(&out_dir, segs, sharding_spec) {
                    collector_ref.record_failure(
                        "neuroglancer",
                        Severity::Fatal,
                        "<sharded write>",
                        "write",
                        &e.to_string(),
                    );
                }
            }

            // WS-B: build segment_properties in a SEPARATE final pass over the
            // lightweight `seen_fids` (the union of every feature_id observed
            // across all buckets), sorted by fid, preserving the EXACT first-seen
            // (in fid-sorted order) column order the whole-corpus path produced.
            // Geometry is already dropped; only `tags_ref` (geometry-independent)
            // is read here.
            let sp_dir = out_dir.join("segment_properties");
            std::fs::create_dir_all(&sp_dir).ok();

            let mut ids: Vec<String> = Vec::new();
            let mut all_keys: Vec<String> = Vec::new();
            let mut seen_keys: AHashMap<String, usize> = AHashMap::new();
            let mut columns: Vec<Vec<serde_json::Value>> = Vec::new();

            // `seen_fids` is a BTreeSet → already fid-sorted, matching the prior
            // `sorted_features.sort_by_key(fid)` order exactly.
            let sorted_fids: Vec<FeatureId> = seen_fids.iter().copied().collect();

            for fid in &sorted_fids {
                ids.push(fid.to_string());
                if let Some(tags) = tags_ref.get(fid) {
                    for (key, _) in tags {
                        if !seen_keys.contains_key(key) {
                            let col_idx = all_keys.len();
                            seen_keys.insert(key.clone(), col_idx);
                            all_keys.push(key.clone());
                            columns.push(Vec::new());
                        }
                    }
                }
            }

            // Track, per column, whether EVERY non-empty value is numeric (and
            // whether all are integers) so we can emit `type:"number"` +
            // `data_type` (T4 / B3). Mirrors `properties_writer.py:60-74`:
            // all-int → uint32, any-float → float32, else → label.
            let mut col_all_numeric: Vec<bool> = vec![true; all_keys.len()];
            let mut col_all_int: Vec<bool> = vec![true; all_keys.len()];
            let mut col_any_value: Vec<bool> = vec![false; all_keys.len()];

            for fid in &sorted_fids {
                let tags = tags_ref.get(fid);
                for (ki, key) in all_keys.iter().enumerate() {
                    let found = tags.and_then(|t| {
                        t.iter().find(|(k, _)| k == key).map(|(_, v)| v)
                    });
                    let val = match found {
                        Some(TagValue::Str(s)) => {
                            col_all_numeric[ki] = false;
                            col_any_value[ki] = true;
                            serde_json::json!(s)
                        }
                        Some(TagValue::Int(i)) => {
                            col_any_value[ki] = true;
                            serde_json::json!(i)
                        }
                        Some(TagValue::Float(f)) => {
                            col_all_int[ki] = false;
                            col_any_value[ki] = true;
                            serde_json::json!(f)
                        }
                        Some(TagValue::Bool(b)) => {
                            // bool is non-numeric for NG segment props.
                            col_all_numeric[ki] = false;
                            col_any_value[ki] = true;
                            serde_json::json!(b)
                        }
                        None => {
                            // Missing value: empty string sentinel, matching the
                            // prior behavior AND `properties_writer.py` (which
                            // ignores `""` when inferring the column type).
                            serde_json::json!("")
                        }
                    };
                    columns[ki].push(val);
                }
            }

            let mut properties = Vec::new();
            for (ki, key) in all_keys.iter().enumerate() {
                // A column is numeric only if it has at least one value and every
                // non-empty value is numeric (matches the Python `all(...)` over
                // non-`""` values, which is vacuously true but we additionally
                // require a present value to avoid labeling an empty column).
                if col_all_numeric[ki] && col_any_value[ki] {
                    let data_type = if col_all_int[ki] { "uint32" } else { "float32" };
                    properties.push(serde_json::json!({
                        "id": key,
                        "type": "number",
                        "data_type": data_type,
                        "values": columns[ki]
                    }));
                } else {
                    properties.push(serde_json::json!({
                        "id": key,
                        "type": "label",
                        "values": columns[ki]
                    }));
                }
            }

            let sp_info = serde_json::json!({
                "@type": "neuroglancer_segment_properties",
                "inline": {
                    "ids": ids,
                    "properties": properties
                }
            });
            let sp_str = serde_json::to_string_pretty(&sp_info).unwrap_or_default();
            std::fs::write(sp_dir.join("info"), sp_str).ok();

            segment_count
        });

        // WS-D: honest summary (no-op when run_dir is None).
        collector
            .finish_summary("neuroglancer", phase_start.elapsed().as_secs_f64())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        self.tiles_written = count;
        Ok(count)
    }

    /// Write tilejson3d.json metadata file.
    ///
    /// Args:
    ///   path: Output file path.
    ///   bounds: World bounds (xmin, ymin, zmin, xmax, ymax, zmax).
    ///   layer_name: Layer name (default "default").
    ///   encodings: Optional list of encoding dicts (format, compression, path, extension).
    ///   zoom_counts: Optional dict of zoom level (str) -> tile count.
    ///   id_fields: Optional list of identifier field names.
    #[pyo3(signature = (path, bounds, layer_name="default", encodings=None, zoom_counts=None, id_fields=None))]
    fn write_tilejson3d(
        &self,
        path: &str,
        bounds: (f64, f64, f64, f64, f64, f64),
        layer_name: &str,
        encodings: Option<Vec<std::collections::HashMap<String, String>>>,
        zoom_counts: Option<std::collections::HashMap<String, u64>>,
        id_fields: Option<Vec<String>>,
    ) -> PyResult<()> {
        let (xmin, ymin, zmin, xmax, ymax, zmax) = bounds;
        let center = [
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            (zmin + zmax) / 2.0,
            self.min_zoom as f64,
        ];

        let mut json = serde_json::json!({
            "tilejson": "3.0.0",
            "tiles": ["{z}/{x}/{y}/{d}"],
            "name": layer_name,
            "minzoom": self.min_zoom,
            "maxzoom": self.max_zoom,
            "bounds3d": [xmin, ymin, zmin, xmax, ymax, zmax],
            "center3d": center,
            "depthsize": self.extent_z,
            "vector_layers": [{
                "id": layer_name,
                "fields": {},
                "minzoom": self.min_zoom,
                "maxzoom": self.max_zoom,
            }],
        });

        if let Some(enc) = encodings {
            json["encodings"] = serde_json::to_value(enc)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        }
        if let Some(zc) = zoom_counts {
            json["zoom_counts"] = serde_json::to_value(zc)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        }
        if let Some(ids) = id_fields {
            json["id_fields"] = serde_json::to_value(ids)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        }

        let json_str = serde_json::to_string_pretty(&json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        std::fs::write(path, json_str)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(())
    }
}

impl StreamingTileGenerator {
    /// Records the dropped features of an ingest call that returned: `dropped`
    /// of the `assigned` ids it handed out have no fragment at `max_zoom`.
    /// With `say` (a batch call) and at least one dropped, prints the line of
    /// `dropped_line` to stderr. Not called on a call that raises, which keeps
    /// `last_dropped` at the 0 it set first and adds nothing to the total.
    fn record_dropped(&mut self, dropped: u64, assigned: u64, layer: Option<&str>, say: bool) {
        self.last_dropped = dropped;
        self.dropped_total += dropped;
        if say && dropped > 0 {
            eprintln!("{}", dropped_line(layer, dropped, assigned, self.max_zoom));
        }
    }

    /// Finishes the single-feature writer (`add_feature`, `add_obj_file`), if
    /// it is open. After a batch call the next single-feature call opens a new
    /// one; after a generate call (`closed_by`, kept also when the writer was
    /// closed already) it refuses.
    fn finish_feature_writer(&mut self, closed_by: ClosedBy) -> PyResult<()> {
        if closed_by == ClosedBy::Generate {
            self.fragment_writer.generated = true;
        }
        if let Some(mut writer) = self.fragment_writer.open.take() {
            writer.flush()
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }
        Ok(())
    }
}

/// Whether the clip result of a feature has a fragment at `zoom`. A feature
/// with none at the generator's `max_zoom` is dropped: it is in no tile there.
/// Meshes are simplified only below `max_zoom`, so a mesh inside the bounds
/// plus the tile buffer always has one; the root tile 0/0/0/0 is not clipped,
/// so its fragment says nothing about the bounds unless `max_zoom` is 0.
/// A fragment without coordinates is not one: the clip accepts a feature
/// whole by its box, so a feature without coordinates (an OBJ file with
/// vertices and no faces) gets such fragments, and no output holds them.
fn has_fragment_at(fragments: &[((u32, u32, u32, u32), ClipFeature)], zoom: u32) -> bool {
    fragments.iter().any(|((z, _, _, _), f)| *z == zoom && !f.z.is_empty())
}

/// The line a batch ingest call prints to stderr when `dropped` of the
/// `assigned` ids it returned (its count, or the length of its list) are in
/// no tile at `max_zoom`; with a layer name when the call has one. The same
/// line as the 2D tiler's.
fn dropped_line(layer: Option<&str>, dropped: u64, assigned: u64, max_zoom: u32) -> String {
    let layer_part = match layer {
        Some(name) => format!("layer '{}': ", name),
        None => String::new(),
    };
    format!(
        "[ingest] WARNING: {}{} of {} features are in no tile at zoom {} (outside the bounds by \
         more than the tile buffer, a coordinate that is not finite, or no coordinates); they \
         keep their ids and are not stored",
        layer_part, dropped, assigned, max_zoom
    )
}

/// Clean up temp fragment directory on drop.
impl Drop for StreamingTileGenerator {
    fn drop(&mut self) {
        // Drop the writer and reader to release file handles
        self.fragment_writer.open.take();
        self.fragment_reader.take();
        std::fs::remove_dir_all(&self.frag_dir).ok();
    }
}

// ---------------------------------------------------------------------------
// Parquet generation (pure Rust, parallel row collection + sequential write)
// ---------------------------------------------------------------------------

fn write_parquet_native_3d(
    tiles: &[((u32, u32, u32, u32), Vec<Fragment3D>)],
    output_dir: &str,
    world_bounds: &(f64, f64, f64, f64, f64, f64),
    max_zoom: u32,
    base_cells: u32,
    _simplify: bool,
    tags: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    compression: &str,
) -> Result<u64, String> {
    use arrow::array::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;

    if tiles.is_empty() {
        return Ok(0);
    }

    // Group tiles by zoom level
    let min_zoom = tiles.iter().map(|((z, _, _, _), _)| *z).min().unwrap_or(0);
    let max_z = tiles.iter().map(|((z, _, _, _), _)| *z).max().unwrap_or(0);

    let mut tiles_by_zoom: Vec<Vec<&((u32, u32, u32, u32), Vec<Fragment3D>)>> =
        vec![Vec::new(); (max_z as usize) + 1];
    for entry in tiles {
        tiles_by_zoom[entry.0 .0 as usize].push(entry);
    }

    // Arrow schema for 3D tiles (no ring_lengths, has tile_d)
    let schema = Schema::new(vec![
        Field::new("tile_x", DataType::UInt16, false),
        Field::new("tile_y", DataType::UInt16, false),
        Field::new("tile_d", DataType::UInt16, false),
        Field::new("feature_id", DataType::UInt64, false),
        Field::new("geom_type", DataType::UInt8, false),
        Field::new("positions", DataType::LargeBinary, false),
        Field::new("indices", DataType::LargeBinary, false),
        Field::new("tags",
            DataType::Map(
                std::sync::Arc::new(Field::new("entries", DataType::Struct(
                    vec![
                        Field::new("keys", DataType::Utf8, false),
                        Field::new("values", DataType::Utf8, true),
                    ].into()
                ), false)),
                false,
            ),
            false),
    ]);
    let schema_ref = std::sync::Arc::new(schema);

    // PY-1 (streaming_review.md §G): parquet-rs `ZSTD(Default)` is level 1; the
    // partitioned path (`native_writer_props`) and the Python writers both use
    // level 3. This legacy 3D path — the one the OBJ/geojson/xenium converters
    // actually call — silently shipped weaker level-1 compression. Match level 3.
    let comp = match compression {
        "zstd" => Compression::ZSTD(
            parquet::basic::ZstdLevel::try_new(3)
                .map_err(|e| format!("zstd level: {}", e))?,
        ),
        "lz4" => Compression::LZ4_RAW,
        "snappy" => Compression::SNAPPY,
        _ => Compression::UNCOMPRESSED,
    };

    let props = WriterProperties::builder()
        .set_compression(comp)
        .build();

    let out_path = std::path::Path::new(output_dir);
    std::fs::create_dir_all(out_path).map_err(|e| format!("mkdir: {}", e))?;

    let total_rows = std::sync::atomic::AtomicU64::new(0);
    let total_rows_ref = &total_rows;

    // Process one zoom level at a time
    for zoom in min_zoom..=max_z {
        let zoom_tiles = &tiles_by_zoom[zoom as usize];
        if zoom_tiles.is_empty() {
            continue;
        }

        let zoom_dir = out_path.join(format!("zoom={}", zoom));
        std::fs::create_dir_all(&zoom_dir).map_err(|e| format!("mkdir: {}", e))?;

        // PY-2 / H1 (streaming_review.md §G): this legacy path — the one the
        // converters actually use — had the SAME nondeterminism the partitioned
        // path was fixed for. (1) `zoom_tiles` arrives in ahash iteration order
        // (the `read_all_grouped().into_iter()` in `generate_parquet_native`),
        // so part boundaries and row order varied run-to-run; sort by tile key.
        // (2) `n_parts = current_num_threads()` made the file count/numbering
        // thread-dependent; use a FIXED grain so output is identical across
        // hosts (the par_iter below still parallelizes over whatever pool
        // exists — scheduling is free; the SLICING must be stable).
        let mut zoom_tiles: Vec<&((u32, u32, u32, u32), Vec<Fragment3D>)> =
            zoom_tiles.clone();
        zoom_tiles.sort_by_key(|entry| entry.0);
        const PART_GRAIN: usize = 64;
        let n_parts = PART_GRAIN.min(zoom_tiles.len()).max(1);
        let chunk_size = (zoom_tiles.len() + n_parts - 1) / n_parts;

        let chunks: Vec<(usize, &[&((u32, u32, u32, u32), Vec<Fragment3D>)])> =
            zoom_tiles.chunks(chunk_size).enumerate().collect();
        chunks.par_iter().try_for_each(|(part_idx, tile_chunk)| -> Result<(), String> {
            let part_idx = *part_idx;
            // Collect rows for this chunk of tiles
            let mut tiles_owned: Vec<((u32, u32, u32, u32), Vec<Fragment3D>)> = tile_chunk
                .iter()
                .map(|&entry| entry.clone())
                .collect();
            // H1a: canonicalize within-tile fragment order (mirrors the
            // partitioned path's `read_chunk_sorted`), so row order matches
            // regardless of which reader produced the groups.
            for (_k, frags) in tiles_owned.iter_mut() {
                frags.sort_by(crate::fragment::frag_cmp);
            }
            let rows = collect_parquet_rows(&tiles_owned, world_bounds, max_zoom, base_cells);
            drop(tiles_owned);

            if rows.is_empty() { return Ok(()); }

            // muDM tile-geometry parquet (custom schema, NOT GeoParquet) — see mudm-data .mu.parquet convention
            let file_path = zoom_dir.join(format!("part_{:03}.mu.parquet", part_idx));
            let file = std::fs::File::create(&file_path)
                .map_err(|e| format!("create {}: {}", file_path.display(), e))?;
            let mut pq_writer = ArrowWriter::try_new(file, schema_ref.clone(), Some(props.clone()))
                .map_err(|e| format!("ArrowWriter: {}", e))?;

            let n = rows.len();
            let tile_x: UInt16Array = rows.iter().map(|r| Some(r.tile_x)).collect();
            let tile_y: UInt16Array = rows.iter().map(|r| Some(r.tile_y)).collect();
            let tile_d: UInt16Array = rows.iter().map(|r| Some(r.tile_d)).collect();
            let feature_id: UInt64Array = rows.iter().map(|r| Some(r.feature_id)).collect();
            let geom_type: UInt8Array = rows.iter().map(|r| Some(r.geom_type)).collect();
            let positions: LargeBinaryArray = rows.iter().map(|r| Some(r.positions.as_slice())).collect();
            let indices: LargeBinaryArray = rows.iter().map(|r| Some(r.indices.as_slice())).collect();

            let key_builder = StringBuilder::with_capacity(n * 2, n * 32);
            let val_builder = StringBuilder::with_capacity(n * 2, n * 32);
            let mut map_builder = MapBuilder::new(None, key_builder, val_builder);

            for row in &rows {
                if let Some(tag_vec) = tags.get(&row.feature_id) {
                    for (k, v) in tag_vec {
                        map_builder.keys().append_value(k);
                        match v {
                            TagValue::Str(s) => map_builder.values().append_value(s),
                            TagValue::Int(i) => map_builder.values().append_value(i.to_string()),
                            TagValue::Float(f) => map_builder.values().append_value(f.to_string()),
                            TagValue::Bool(b) => map_builder.values().append_value(b.to_string()),
                        }
                    }
                }
                map_builder.append(true).map_err(|e| format!("map: {}", e))?;
            }

            let batch = arrow::record_batch::RecordBatch::try_new(
                schema_ref.clone(),
                vec![
                    std::sync::Arc::new(tile_x),
                    std::sync::Arc::new(tile_y),
                    std::sync::Arc::new(tile_d),
                    std::sync::Arc::new(feature_id),
                    std::sync::Arc::new(geom_type),
                    std::sync::Arc::new(positions),
                    std::sync::Arc::new(indices),
                    std::sync::Arc::new(map_builder.finish()),
                ],
            ).map_err(|e| format!("RecordBatch: {}", e))?;

            pq_writer.write(&batch).map_err(|e| format!("write: {}", e))?;
            pq_writer.close().map_err(|e| format!("close: {}", e))?;

            total_rows_ref.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })?;
    }

    Ok(total_rows.load(std::sync::atomic::Ordering::Relaxed))
}

/// Scan a list of OBJ files and return the combined world bounding box.
///
/// Uses rayon to scan files in parallel across CPU cores.
/// Only reads vertex data — skips face parsing for speed.
/// Returns (xmin, ymin, zmin, xmax, ymax, zmax).
#[pyfunction]
pub fn scan_obj_bounds(py: Python<'_>, paths: Vec<String>) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    py.allow_threads(|| {
        scan_bounds_parallel(&paths)
    }).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))
}

/// Inner parallel bounds scan (no GIL).
fn scan_bounds_parallel(paths: &[String]) -> Result<(f64, f64, f64, f64, f64, f64), String> {
    use std::io::BufRead;

    // Each file scanned independently in parallel
    let per_file: Result<Vec<([f64; 3], [f64; 3])>, String> = paths.par_iter().with_min_len(1).map(|path| {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Cannot open {}: {}", path, e))?;
        let reader = std::io::BufReader::new(file);

        let mut fmin = [f64::INFINITY; 3];
        let mut fmax = [f64::NEG_INFINITY; 3];

        for line in reader.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let line = line.trim_start();
            if !line.starts_with("v ") {
                continue;
            }
            let mut parts = line.split_whitespace();
            parts.next(); // skip "v"
            if let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) {
                if let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f64>(), ys.parse::<f64>(), zs.parse::<f64>()) {
                    if x < fmin[0] { fmin[0] = x; }
                    if y < fmin[1] { fmin[1] = y; }
                    if z < fmin[2] { fmin[2] = z; }
                    if x > fmax[0] { fmax[0] = x; }
                    if y > fmax[1] { fmax[1] = y; }
                    if z > fmax[2] { fmax[2] = z; }
                }
            }
        }

        Ok((fmin, fmax))
    }).collect();

    let per_file = per_file?;

    // Merge per-file bounds
    let mut gmin = [f64::INFINITY; 3];
    let mut gmax = [f64::NEG_INFINITY; 3];

    for (fmin, fmax) in per_file {
        for i in 0..3 {
            if fmin[i] < gmin[i] { gmin[i] = fmin[i]; }
            if fmax[i] > gmax[i] { gmax[i] = fmax[i]; }
        }
    }

    Ok((gmin[0], gmin[1], gmin[2], gmax[0], gmax[1], gmax[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotating_writer_drop_finalizes_open_part() {
        // Fix-2 regression guard: a RotatingWriterRs dropped WITHOUT close() (the
        // mid-run-error path) must still leave a COMPLETE, readable parquet (footer
        // written by the Drop impl) — not a footerless/corrupt file.
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use std::collections::HashMap;

        let dir = std::env::temp_dir().join(format!("rwdrop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tags: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        let schema = build_batch_no_zoom(&[], &tags).unwrap().schema();
        let props = std::sync::Arc::new(native_writer_props("zstd", 3).unwrap());
        let rows = vec![
            ParquetRow { zoom: 0, tile_x: 0, tile_y: 0, tile_d: 0, feature_id: 7,
                         geom_type: 5, positions: vec![1u8; 48], indices: vec![0u8; 12] },
            ParquetRow { zoom: 0, tile_x: 1, tile_y: 0, tile_d: 0, feature_id: 8,
                         geom_type: 5, positions: vec![2u8; 48], indices: vec![0u8; 12] },
        ];
        {
            let mut w = RotatingWriterRs::new(dir.clone(), schema, props, 10_000_000_000);
            w.write(&rows, &tags).unwrap();
            // intentionally NO close() — exercise the Drop finalizer
        }
        let file = std::fs::File::open(dir.join("part_000.mu.parquet")).expect("no part file");
        let n: usize = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("footerless/corrupt parquet — Drop did not finalize the writer")
            .build()
            .unwrap()
            .map(|b| b.unwrap().num_rows())
            .sum();
        assert_eq!(n, 2, "expected 2 rows in the Drop-finalized part");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_clip_surface_basic() {
        // A single triangle face at x=[0.1, 0.9], should be kept when clipping [0, 0.5)
        let feat = ClipFeature {
            xy: vec![0.1, 0.2, 0.9, 0.3, 0.5, 0.8],
            z: vec![0.1, 0.2, 0.3],
            ring_lengths: vec![3],
            geom_type: TIN,
            bbox: BBox3D {
                min_x: 0.1, min_y: 0.2, min_z: 0.1,
                max_x: 0.9, max_y: 0.8, max_z: 0.3,
            },
        };

        // Should keep the face (it straddles [0, 0.5))
        let result = clip_surface_rs(&feat, 0.0, 0.5, 0);
        assert!(result.is_some());
        let r = result.unwrap();
        assert_eq!(r.z.len(), 3);
    }

    #[test]
    fn test_clip_surface_reject() {
        // Triangle entirely at x=[0.6, 0.9], clipping [0, 0.5) should reject
        let feat = ClipFeature {
            xy: vec![0.6, 0.2, 0.9, 0.3, 0.7, 0.8],
            z: vec![0.1, 0.2, 0.3],
            ring_lengths: vec![3],
            geom_type: TIN,
            bbox: BBox3D {
                min_x: 0.6, min_y: 0.2, min_z: 0.1,
                max_x: 0.9, max_y: 0.8, max_z: 0.3,
            },
        };

        let result = clip_surface_rs(&feat, 0.0, 0.5, 0);
        assert!(result.is_none());
    }

    #[test]
    fn test_octree_clip_single_point() {
        let feat = ClipFeature {
            xy: vec![0.3, 0.4],
            z: vec![0.5],
            ring_lengths: vec![],
            geom_type: POINT3D,
            bbox: BBox3D {
                min_x: 0.3, min_y: 0.4, min_z: 0.5,
                max_x: 0.3, max_y: 0.4, max_z: 0.5,
            },
        };

        let result = octree_clip(&feat, 0, 1, 0.0);
        // Should appear at zoom 0 (one tile) and zoom 1 (one tile)
        assert!(result.len() >= 2);

        // At zoom 0, should be (0,0,0,0)
        let zoom0: Vec<_> = result.iter().filter(|((z, _, _, _), _)| *z == 0).collect();
        assert_eq!(zoom0.len(), 1);
        assert_eq!(zoom0[0].0, (0, 0, 0, 0));

        // At zoom 1, point at (0.3, 0.4, 0.5) should be in tile (1, 0, 0, 1)
        // x=0.3 → left half (x=0), y=0.4 → bottom half (y=0), z=0.5 → back half (d=1)
        let zoom1: Vec<_> = result.iter().filter(|((z, _, _, _), _)| *z == 1).collect();
        assert_eq!(zoom1.len(), 1);
        assert_eq!(zoom1[0].0, (1, 0, 0, 1));
    }

    #[test]
    fn test_clip_line_basic() {
        // Line from x=0.1 to x=0.9
        let feat = ClipFeature {
            xy: vec![0.1, 0.5, 0.9, 0.5],
            z: vec![0.5, 0.5],
            ring_lengths: vec![],
            geom_type: LINESTRING3D,
            bbox: BBox3D {
                min_x: 0.1, min_y: 0.5, min_z: 0.5,
                max_x: 0.9, max_y: 0.5, max_z: 0.5,
            },
        };

        // Clip to [0, 0.5) along X
        let result = clip_line_rs(&feat, 0.0, 0.5, 0);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].z.len(), 2); // start + intersection at x=0.5
    }

    #[test]
    fn test_encode_tag_value_roundtrip() {
        let tag = TagValue::Int(42);
        let encoded = encode_tag_value(&tag);
        assert!(!encoded.is_empty());

        let tag = TagValue::Str("hello".to_string());
        let encoded = encode_tag_value(&tag);
        assert!(!encoded.is_empty());
    }

    /// The NG bucket planner must reserve the SAME budget headroom the 3D-tiles
    /// encode planner uses (0.8 × 0.4 = 0.32 × ceiling per bucket), so it never
    /// under-buckets the way the bare-ceiling math did (the 139k-feature OOM).
    /// With ceiling = 1000 the per-bucket target is 320 bytes:
    ///   - est 1600 → ceil(1600/320) = 5 buckets (the OLD bare-ceiling math gave
    ///     ceil(1600/1000) = 2 → each bucket ~1.0×ceiling → OOM);
    ///   - est 1000 → ceil(1000/320) = 4 (OLD gave 1).
    #[test]
    fn ng_bucket_count_matches_encode_headroom() {
        assert_eq!(ng_bucket_count(1600, 1000), 5, "must mirror encode's 0.32×ceiling target");
        assert_eq!(ng_bucket_count(1000, 1000), 4);
        assert_eq!(ng_bucket_count(321, 1000), 2);
        // Edges: empty/sub-target estimate → 1 bucket; zero ceiling must not panic
        // (partition_target floors at 1).
        assert_eq!(ng_bucket_count(0, 1000), 1);
        assert_eq!(ng_bucket_count(10, 1000), 1);
        assert_eq!(ng_bucket_count(5, 0), 5);
        // Pathologically large corpus vs ceiling → ideal exceeds the caller's 256
        // cap (so the cap, not this fn, bounds the re-read passes).
        assert!(ng_bucket_count(1_000_000_000, 1000) > 256);
    }

    #[test]
    fn test_detect_max_memory_env_override() {
        std::env::set_var("MUDM_MAX_MEMORY_GB", "4");
        assert_eq!(detect_max_memory_bytes(0), 4 * 1024 * 1024 * 1024);
        std::env::remove_var("MUDM_MAX_MEMORY_GB");
        // explicit arg wins over env + default
        assert_eq!(detect_max_memory_bytes(2 * 1024 * 1024 * 1024), 2 * 1024 * 1024 * 1024);
        // default is positive and not the bare KB-vs-bytes bug (must be >= 1 GiB)
        assert!(detect_max_memory_bytes(0) >= 1024 * 1024 * 1024);
    }

    /// WS-C C.3 (Option A): `prefetch_advise` (the partition-read readahead hint
    /// used by `read_all_grouped_parallel(..., fadvise=true)`) must be a safe
    /// best-effort no-op on every platform — including the non-Linux (`memmap2`
    /// `madvise`) branch this host (macOS) compiles. Asserting it compiles + runs
    /// here is the visibility guard; the I/O behavior itself is best-effort and
    /// produces no output change (the byte-identity gate in
    /// `tests/test_tiling3d_3dtiles.py` proves that).
    #[test]
    fn test_prefetch_advise_is_callable_from_streaming() {
        use crate::fragment::prefetch_advise;
        let dir = std::env::temp_dir()
            .join(format!("mudm_prefetch_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("frag_00000.mjf");
        std::fs::write(&p, b"not-a-real-shard-just-bytes-for-the-readahead-hint").unwrap();
        // Reachable from `super::*` (i.e. re-exported from `fragment`) and a
        // safe no-op; a missing/empty file must also not panic.
        prefetch_advise(&p);
        prefetch_advise(&dir.join("does_not_exist.mjf"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// WS-C spill invariants: `redistribute_fragments_to_buckets(simplify=false)`
    /// must (1) preserve the exact fragment multiset verbatim (no simplification
    /// — the encode runs `do_simplify=false`), and (2) route every fragment of a
    /// given tile key into exactly ONE partition (so per-tile groups are never
    /// split across partitions). These are the grouping + byte-identity
    /// guarantees the hash-partition-spill encode relies on.
    #[test]
    fn test_redistribute_spill_preserves_multiset_and_routes_tilekey_to_one_bucket() {
        let dir = std::env::temp_dir().join(format!("mudm_spill_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Assorted fragments across several tile keys + zooms; geom_type 4 (TIN)
        // at tile_z < max_zoom would hit the simplify gate if simplify were true.
        let mk = |feature_id: FeatureId, tz: u32, tx: u32, ty: u32, td: u32, v: f32| Fragment3D {
            feature_id,
            tile_z: tz,
            tile_x: tx,
            tile_y: ty,
            tile_d: td,
            geom_type: 4,
            xy: vec![v, v + 1.0, v + 2.0, v + 3.0, v + 4.0, v + 5.0],
            z: vec![v, v + 1.0, v + 2.0],
            ring_lengths: vec![3],
        };
        let inputs = vec![
            mk(0, 0, 0, 0, 0, 1.0),
            mk(1, 0, 0, 0, 0, 2.0), // same tile key as the previous
            mk(2, 3, 5, 7, 0, 3.0),
            mk(3, 3, 5, 7, 0, 4.0),
            mk(4, 2, 1, 1, 0, 5.0),
            mk(5, 1, 9, 9, 0, 6.0),
            mk(6, 3, 0, 0, 0, 7.0),
        ];
        // Split across two shards; the (3,5,7,0) key spans both input files.
        {
            let mut w0 = Fragment3DWriter::new(&dir.join("frag_00000.mjf")).unwrap();
            for f in &inputs[..4] {
                w0.write(f).unwrap();
            }
            w0.flush().unwrap();
            let mut w1 = Fragment3DWriter::new(&dir.join("frag_00001.mjf")).unwrap();
            for f in &inputs[4..] {
                w1.write(f).unwrap();
            }
            w1.flush().unwrap();
        }

        let sig = |f: &Fragment3D| {
            format!(
                "{}|{},{},{},{}|{}|{:?}|{:?}|{:?}",
                f.feature_id, f.tile_z, f.tile_x, f.tile_y, f.tile_d,
                f.geom_type, f.xy, f.z, f.ring_lengths,
            )
        };

        let buckets = redistribute_fragments_to_buckets(&dir, 4, 3, 100, false).unwrap();

        let mut out_sigs: Vec<String> = Vec::new();
        let mut key_sets: Vec<std::collections::HashSet<(u32, u32, u32, u32)>> = Vec::new();
        for files in &buckets {
            let mut keys = std::collections::HashSet::new();
            for p in files {
                let mut r = Fragment3DReader::new(p).unwrap();
                while let Some(f) = r.read_next().unwrap() {
                    keys.insert((f.tile_z, f.tile_x, f.tile_y, f.tile_d));
                    out_sigs.push(sig(&f));
                }
            }
            key_sets.push(keys);
        }

        // (1) Multiset preserved verbatim.
        let mut in_sigs: Vec<String> = inputs.iter().map(sig).collect();
        in_sigs.sort();
        out_sigs.sort();
        assert_eq!(in_sigs, out_sigs, "spill changed the fragment multiset");

        // (2) Each tile key lands in exactly one partition (disjoint key sets).
        for i in 0..key_sets.len() {
            for j in (i + 1)..key_sets.len() {
                let overlap: Vec<_> = key_sets[i].intersection(&key_sets[j]).collect();
                assert!(
                    overlap.is_empty(),
                    "tile key {:?} split across partitions {} and {}",
                    overlap, i, j
                );
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    type Fragments = Vec<((u32, u32, u32, u32), ClipFeature)>;

    /// The fragments of one triangle at `x` (all three vertices), clipped as the
    /// mesh paths clip it (`max_zoom` 2).
    fn mesh_fragments(x: f64, min_zoom: u32, buffer: f64) -> Fragments {
        let verts = [[x, 0.4, 0.4], [x, 0.45, 0.4], [x, 0.4, 0.45]];
        let (positions, indices, bbox) =
            build_indexed_mesh(&verts, &[[0, 1, 2]], 0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
        simplify_and_clip_per_zoom(&positions, &indices, bbox, min_zoom, 2, 10, buffer, true)
    }

    /// The fragments of one point at `x`, clipped as `add_feature` clips it
    /// (`max_zoom` 2).
    fn point_fragments(x: f64, min_zoom: u32, buffer: f64) -> Fragments {
        let feat = ClipFeature {
            xy: vec![x, 0.5],
            z: vec![0.5],
            ring_lengths: vec![],
            geom_type: POINT3D,
            bbox: BBox3D { min_x: x, min_y: 0.5, min_z: 0.5, max_x: x, max_y: 0.5, max_z: 0.5 },
        };
        octree_clip(&feat, min_zoom, 2, buffer)
    }

    #[test]
    fn a_feature_is_stored_when_it_has_a_fragment_at_max_zoom() {
        let clips: [fn(f64, u32, f64) -> Fragments; 2] = [mesh_fragments, point_fragments];
        for min_zoom in [0, 1, 2] {
            for clip in clips {
                // inside, and on both faces of the cube across x
                for x in [0.5, 0.0, 1.0] {
                    assert!(has_fragment_at(&clip(x, min_zoom, 0.0), 2), "{} {}", x, min_zoom);
                }
                // outside, within and beyond a buffer of 0.1 of a tile (1/40 at zoom 2)
                assert!(has_fragment_at(&clip(-0.02, min_zoom, 0.1), 2));
                assert!(!has_fragment_at(&clip(-0.03, min_zoom, 0.1), 2));
                assert!(!has_fragment_at(&clip(-0.01, min_zoom, 0.0), 2));
                // a coordinate that is not finite
                for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    assert!(!has_fragment_at(&clip(x, min_zoom, 0.0), 2), "{} {}", x, min_zoom);
                }
            }
        }
        // the root tile is not clipped: an outside point keeps a zoom-0 fragment at
        // min_zoom 0, which does not make it stored at a deeper max_zoom
        let outside = point_fragments(-0.5, 0, 0.0);
        assert!(has_fragment_at(&outside, 0));
        assert!(!has_fragment_at(&outside, 2));
    }

    #[test]
    fn the_dropped_line_with_and_without_a_layer() {
        let tail = "features are in no tile at zoom 2 (outside the bounds by more than the tile \
                    buffer, a coordinate that is not finite, or no coordinates); they keep their ids \
                    and are not stored";
        assert_eq!(
            dropped_line(Some("meshes"), 8, 10, 2),
            format!("[ingest] WARNING: layer 'meshes': 8 of 10 {}", tail)
        );
        assert_eq!(dropped_line(None, 1, 3, 2), format!("[ingest] WARNING: 1 of 3 {}", tail));
    }

    #[test]
    fn a_feature_without_coordinates_is_not_stored() {
        // every geometry type the clip handles, inside one tile of zoom 2; with its
        // coordinates it is stored, without them (and the same box) it is not
        let bbox = BBox3D { min_x: 0.1, min_y: 0.1, min_z: 0.1, max_x: 0.12, max_y: 0.12, max_z: 0.12 };
        let feature = |geom_type: u8, xy: Vec<f64>, z: Vec<f64>, ring_lengths: Vec<u32>| {
            ClipFeature { xy, z, ring_lengths, geom_type, bbox: bbox.clone() }
        };
        let ring_xy = vec![0.1, 0.1, 0.12, 0.1, 0.1, 0.12, 0.1, 0.1];
        let ring_z = vec![0.1, 0.1, 0.12, 0.1];
        let kinds = [
            (POINT3D, vec![0.11, 0.11], vec![0.11], vec![]),
            (LINESTRING3D, vec![0.1, 0.1, 0.12, 0.12], vec![0.1, 0.12], vec![]),
            (POLYGON3D, ring_xy.clone(), ring_z.clone(), vec![4]),
            (POLYHEDRALSURFACE, ring_xy.clone(), ring_z.clone(), vec![4]),
            (TIN, ring_xy.clone(), ring_z.clone(), vec![4]),
        ];
        for (geom_type, xy, z, ring_lengths) in kinds {
            for (min_zoom, max_zoom) in [(0, 2), (2, 2), (0, 0)] {
                let full = feature(geom_type, xy.clone(), z.clone(), ring_lengths.clone());
                let fragments = octree_clip(&full, min_zoom, max_zoom, 0.0);
                assert!(has_fragment_at(&fragments, max_zoom), "{} {}", geom_type, max_zoom);
                let empty = feature(geom_type, vec![], vec![], vec![]);
                let fragments = octree_clip(&empty, min_zoom, max_zoom, 0.0);
                assert!(!fragments.is_empty(), "the box alone gives a fragment");
                assert!(!has_fragment_at(&fragments, max_zoom), "{} {}", geom_type, max_zoom);
            }
        }
        // a mesh with vertices and no faces, clipped as the mesh paths clip it: its box
        // comes from the vertices
        let verts = [[0.1, 0.1, 0.1], [0.12, 0.1, 0.1], [0.1, 0.12, 0.12]];
        let (positions, indices, bbox) =
            build_indexed_mesh(&verts, &[], 0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
        for simplify in [true, false] {
            let fragments =
                simplify_and_clip_per_zoom(&positions, &indices, bbox.clone(), 0, 2, 10, 0.0, simplify);
            assert!(!has_fragment_at(&fragments, 2));
        }
    }
}
