/// Streaming 2D tile generator — processes GeoJSON features through a quadtree.
///
/// Architecture:
///   For each feature: project → clip through quadtree → write Fragment2D to disk
///   For Parquet output: read fragments → encode to world-coord f32 LE → return to Python
///
/// # API differences from StreamingTileGenerator (streaming.rs)
///
/// **Constructor**: 2D omits `extent_z`, `base_cells`, `num_buckets` (3D-only params).
/// Both share: `min_zoom`, `max_zoom`, `buffer`, `temp_dir`.
///
/// **generate_mvt vs generate_pbf3**: 2D encodes MVT (Mapbox Vector Tiles) with XY-only
/// geometry. 3D encodes PBF3/GLB/Neuroglancer formats with Z coordinates and 3D geometry
/// types (TIN, PolyhedralSurface). Unifying signatures would require breaking changes.
///
/// **Shared utilities**: `extract_tags` is shared via `crate::streaming::extract_tags`.
///
/// **Precision**: 2D uses `extent` for quantization. 3D adds `extent_z`.
/// A future `precision` parameter could unify these.
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use rayon::prelude::*;
use ahash::AHashMap;

use crate::types2d::BBox2D;
use crate::clip2d::{self, ClipFeature2D};
use crate::feature_id::{checked_next_fid, FeatureId, MAX_FEATURE_ID};
use crate::fragment2d::{frag2d_cmp, Fragment2D, Fragment2DWriter, Fragment2DReader, IntTags, RotatingFragment2DWriter, NO_ATTR};
use crate::simplify2d;
use crate::streaming::{TagValue, extract_tags};
use crate::encoder_mvt;

/// Whether a Parquet text column of this type is read as text: `Utf8`,
/// `LargeUtf8`, or a dictionary of either (any integer key type).
pub(crate) fn is_dictionary_text(dt: &arrow::datatypes::DataType) -> bool {
    use arrow::datatypes::DataType;
    match dt {
        DataType::Dictionary(key, value) => {
            key.is_integer() && matches!(value.as_ref(), DataType::Utf8 | DataType::LargeUtf8)
        }
        _ => false,
    }
}

/// Checks one column's type against the file's schema, before any row is read.
/// A column that is not in the file passes (what a missing column does is
/// decided where the column is read). An unsupported type is a `ValueError`.
pub(crate) fn check_column_type(
    schema: &arrow::datatypes::Schema,
    path: &str,
    role: &str,
    name: &str,
    supported: impl Fn(&arrow::datatypes::DataType) -> bool,
) -> PyResult<()> {
    if let Ok(idx) = schema.index_of(name) {
        let dt = schema.field(idx).data_type();
        if !supported(dt) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{}: {} column {:?} has unsupported type {}", path, role, name, dt
            )));
        }
    }
    Ok(())
}

/// A dictionary-encoded text column as plain `Utf8`; any other column as is.
pub(crate) fn plain_text_column(
    arr: &arrow::array::ArrayRef,
    path: &str,
) -> PyResult<arrow::array::ArrayRef> {
    if is_dictionary_text(arr.data_type()) {
        arrow::compute::cast(arr, &arrow::datatypes::DataType::Utf8).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{}: cannot decode a dictionary-encoded column: {}", path, e
            ))
        })
    } else {
        Ok(arr.clone())
    }
}

/// The error of a record batch that cannot be read: an `OSError`, in every
/// Parquet ingest (a skipped batch would be rows lost without a word).
pub(crate) fn batch_read_error(path: &str, e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyIOError::new_err(format!(
        "cannot read a record batch of {}: {}", path, e
    ))
}

// Geometry type constants
const POINT: u8 = 1;
const LINESTRING: u8 = 2;
const POLYGON: u8 = 3;

/// Unique generator ID counter for temp file naming.
static GENERATOR_2D_ID: AtomicU32 = AtomicU32::new(0);

/// Process-wide counter mixed into the nonce of each fragment folder's name
/// (`create_frag_dir`), so two names taken within one clock tick differ.
static FRAG_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The names `create_frag_dir` tries, each with a new nonce, before it fails.
const FRAG_DIR_ATTEMPTS: usize = 64;

/// Resident bytes of the fragments `generate_pbf` holds, per byte of their
/// summed `estimate_bytes()`: covers what the estimate leaves out (allocator
/// overhead, the grouping, the encoded features). Two measured layers gave
/// about 1.7 to 1.9, so 2.0 holds.
const PBF_RESIDENT_FACTOR: f64 = 2.0;

/// The same for a chunk of shard files that
/// `generate_parquet_native_partitioned` reads: the rows built from the
/// chunk come on top of its fragments (measured 2.3 to 2.6). A chunk is
/// filled while its estimate times this stays within `max_batch_bytes`
/// (`shard_chunks`).
const PARQUET_RESIDENT_FACTOR: f64 = 3.0;

/// The most bucket writers the routing pass of `generate_pbf` keeps open at
/// once (shard groups × buckets), as the 3D spill does. The pass counts each
/// group's shard reader against it too, and a low soft open-file limit lowers
/// it (`routing_file_cap`).
const MAX_BUCKET_WRITERS: usize = 512;

/// Open files the routing pass leaves to the rest of the process when its cap
/// comes from the soft open-file limit: what is already open (4 in a bare
/// interpreter, 16 in a pytest test that captures output) and a margin for
/// files opened meanwhile (input tables, logs).
const OPEN_FILE_HEADROOM: usize = 64;

/// The smallest routing cap, however low the limit: one group of 15 bucket
/// writers and its shard reader.
const MIN_ROUTING_FILES: usize = 16;

/// The `estimate_bytes()` past which an ingest writer finishes its shard file
/// and starts the next (`RotatingFragment2DWriter`), so that a shard holds
/// less than this plus one fragment and a Parquet chunk of whole shards can
/// stay within its budget. Per generator: `_set_shard_rotate_bytes`.
const SHARD_ROTATE_BYTES: u64 = 256 * 1024 * 1024;

/// Test probe: the largest sum of `estimate_bytes()` of the fragments
/// `generate_pbf` held at once (the whole layer for one bucket, else one
/// bucket), or `generate_parquet_native_partitioned` (one chunk), as
/// `fetch_max` per read. Process-wide, like the 3D
/// `PEAK_RESIDENT_BYTES`; no effect on output.
static PEAK_RESIDENT_FRAG_BYTES: AtomicUsize = AtomicUsize::new(0);

fn observe_resident_frag_bytes(n: usize) {
    PEAK_RESIDENT_FRAG_BYTES.fetch_max(n, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Parquet row for 2D data
// ---------------------------------------------------------------------------

struct ParquetRow2D {
    zoom: u8,
    tile_x: u16,
    tile_y: u16,
    feature_id: FeatureId,
    geom_type: u8,
    positions: Vec<u8>,    // raw LE float32 bytes [x,y,x,y,...]
    indices: Vec<u8>,      // raw LE uint32 bytes (line segment indices)
    ring_lengths: Vec<u32>, // ring vertex counts for polygons
    attr: u32,              // the fragment's point property code (NO_ATTR: none)
    ints: IntTags,          // the fragment's point int tags (empty: none)
}

// ---------------------------------------------------------------------------
// Point records and the tag resolver
// ---------------------------------------------------------------------------

/// The tags of the points one `add_parquet_points` call ingested, kept once
/// per call instead of once per point: the ids the call assigned
/// (`fid_start..fid_end`, end exclusive), the layer name, the property name,
/// the property's values in order of first appearance and the names of the
/// call's int tags. A point's fragment carries its value as an index into
/// `dict` (`Fragment2D::attr`) and its int tags as one slot per name, in the
/// order of `int_names` (`Fragment2D::ints`).
struct PointRecord {
    fid_start: FeatureId,
    fid_end: FeatureId,
    layer_type: String,
    prop_name: String,
    dict: Vec<String>,
    int_names: Vec<String>,
}

/// The key a point's layer is stored under.
const LAYER_TAG_KEY: &str = "layer_type";

/// The tags of feature `fid`, whose fragment carries `attr` and `ints`: the
/// registry's entry when there is one, else `("layer_type", <layer>)`, unless
/// `attr` is `NO_ATTR` `(<property name>, <value>)`, and an integer
/// `(<int tag name>, <value>)` for each int tag slot that holds one, from the
/// point record whose id range holds `fid`, else none. `records` are in
/// ascending id order. The zoom gate on tags (`tag_min_zoom`) is left to the
/// caller. A registry entry is lent, not copied; only a point's pairs are
/// built.
fn resolve_tags<'a>(
    registry: &'a HashMap<FeatureId, Vec<(String, TagValue)>>,
    records: &[PointRecord],
    fid: FeatureId,
    attr: u32,
    ints: &[Option<i64>],
) -> Cow<'a, [(String, TagValue)]> {
    if let Some(tags) = registry.get(&fid) {
        return Cow::Borrowed(tags.as_slice());
    }
    // The first record that ends after `fid` (an empty range never does so
    // without also starting after it), then whether it starts at or before.
    let i = records.partition_point(|r| r.fid_end <= fid);
    match records.get(i) {
        Some(r) if r.fid_start <= fid => {
            let mut tags: Vec<(String, TagValue)> = Vec::with_capacity(2 + ints.len());
            tags.push((LAYER_TAG_KEY.to_string(), TagValue::Str(r.layer_type.clone())));
            if attr != NO_ATTR {
                debug_assert!((attr as usize) < r.dict.len(), "point code {} outside its dictionary", attr);
                if let Some(v) = r.dict.get(attr as usize) {
                    tags.push((r.prop_name.clone(), TagValue::Str(v.clone())));
                }
            }
            debug_assert!(
                ints.is_empty() || ints.len() == r.int_names.len(),
                "{} int tag slots for {} names", ints.len(), r.int_names.len()
            );
            for (name, slot) in r.int_names.iter().zip(ints) {
                if let Some(v) = slot {
                    tags.push((name.clone(), TagValue::Int(*v)));
                }
            }
            Cow::Owned(tags)
        }
        _ => Cow::Borrowed(&[]),
    }
}

/// One entry of `add_parquet_points(int_tags=...)`: the point gets the tag
/// `name` with round(value / `scale`) of its row's value in `column`.
struct IntTagSpec {
    column: String,
    name: String,
    scale: f64,
}

/// The entries of `int_tags` (None or empty: none), checked: each a tuple
/// (str, str, number) whose scale is finite and above 0 and whose tag name is
/// not empty, not the layer's key or `prop_name`, and not another entry's.
/// Anything else is a `ValueError` naming the entry.
fn parse_int_tags(obj: Option<&Bound<'_, PyAny>>, prop_name: &str) -> PyResult<Vec<IntTagSpec>> {
    use pyo3::types::{PyBool, PyString, PyTuple};
    let refuse = |msg: String| pyo3::exceptions::PyValueError::new_err(msg);
    let obj = match obj {
        Some(o) if !o.is_none() => o,
        _ => return Ok(Vec::new()),
    };
    let entries: Vec<Bound<'_, PyAny>> = if let Ok(list) = obj.downcast::<PyList>() {
        list.iter().collect()
    } else if let Ok(tuple) = obj.downcast::<PyTuple>() {
        tuple.iter().collect()
    } else {
        return Err(refuse(format!(
            "int_tags must be None or a list of (column, tag_name, scale) tuples, not {}",
            obj.get_type().name()?
        )));
    };
    let text = |item: Bound<'_, PyAny>| -> Option<String> {
        Some(item.downcast::<PyString>().ok()?.to_str().ok()?.to_owned())
    };
    let mut tags: Vec<IntTagSpec> = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        let tag = entry.downcast::<PyTuple>().ok().filter(|t| t.len() == 3).and_then(|t| {
            let scale = t.get_item(2).ok()?;
            if scale.is_instance_of::<PyBool>() {
                return None;
            }
            Some(IntTagSpec {
                column: text(t.get_item(0).ok()?)?,
                name: text(t.get_item(1).ok()?)?,
                scale: scale.extract().ok()?,
            })
        });
        let tag = tag.ok_or_else(|| refuse(format!(
            "int_tags[{}] must be a (column, tag_name, scale) tuple of (str, str, number), not {}",
            i, entry.repr().map(|r| r.to_string()).unwrap_or_default()
        )))?;
        if !(tag.scale.is_finite() && tag.scale > 0.0) {
            return Err(refuse(format!(
                "int_tags[{}]: scale {} of tag {:?} must be finite and above 0", i, tag.scale, tag.name
            )));
        }
        if tag.name.is_empty() {
            return Err(refuse(format!("int_tags[{}]: the tag name is empty", i)));
        }
        if tag.name == LAYER_TAG_KEY {
            return Err(refuse(format!(
                "int_tags[{}]: tag name {:?} is the key of the layer tag", i, tag.name
            )));
        }
        if tag.name == prop_name {
            return Err(refuse(format!(
                "int_tags[{}]: tag name {:?} is prop_name, the key of the point's property", i, tag.name
            )));
        }
        if tags.iter().any(|t| t.name == tag.name) {
            return Err(refuse(format!(
                "int_tags[{}]: tag name {:?} appears twice in int_tags", i, tag.name
            )));
        }
        tags.push(tag);
    }
    Ok(tags)
}

/// The index in `schema` of each int tag's column, in order. A column that
/// is not in the file, or whose type is not a float or integer one
/// (`IntTagSource::supports`), is a `ValueError`.
fn int_tag_columns(
    schema: &arrow::datatypes::Schema,
    path: &str,
    tags: &[IntTagSpec],
) -> PyResult<Vec<usize>> {
    tags.iter()
        .map(|tag| {
            let idx = schema.index_of(&tag.column).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "{}: int tag column {:?} is not in the file", path, tag.column
                ))
            })?;
            check_column_type(schema, path, "int tag", &tag.column, IntTagSource::supports)?;
            Ok(idx)
        })
        .collect()
}

/// An int tag's column in one record batch, widened without loss: floats to
/// f64, signed integers to i64, unsigned integers to u64.
enum IntTagSource {
    Float(arrow::array::Float64Array),
    Signed(arrow::array::Int64Array),
    Unsigned(arrow::array::UInt64Array),
}

impl IntTagSource {
    /// Float32, Float64, Int8 to Int64 and UInt8 to UInt64.
    fn supports(dt: &arrow::datatypes::DataType) -> bool {
        use arrow::datatypes::DataType::*;
        matches!(
            dt,
            Float32 | Float64 | Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
        )
    }

    fn new(arr: &arrow::array::ArrayRef, path: &str) -> PyResult<Self> {
        use arrow::array::AsArray;
        use arrow::datatypes::{DataType, Float64Type, Int64Type, UInt64Type};
        let wide = match arr.data_type() {
            DataType::Float32 | DataType::Float64 => DataType::Float64,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => DataType::Int64,
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => DataType::UInt64,
            other => unreachable!("int tag column of type {} (checked before the first batch)", other),
        };
        let arr = arrow::compute::cast(arr, &wide).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{}: cannot read an int tag column: {}", path, e
            ))
        })?;
        Ok(match wide {
            DataType::Float64 => Self::Float(arr.as_primitive::<Float64Type>().clone()),
            DataType::Int64 => Self::Signed(arr.as_primitive::<Int64Type>().clone()),
            _ => Self::Unsigned(arr.as_primitive::<UInt64Type>().clone()),
        })
    }

    /// The int tag of row `i`: `quantize(value, scale)`, None for a null. With
    /// scale 1 an integer is taken exactly (a u64 above i64::MAX is None).
    fn value(&self, i: usize, scale: f64) -> Option<i64> {
        use arrow::array::Array;
        match self {
            Self::Float(a) if a.is_null(i) => None,
            Self::Float(a) => quantize(a.value(i), scale),
            Self::Signed(a) if a.is_null(i) => None,
            Self::Signed(a) if scale == 1.0 => Some(a.value(i)),
            Self::Signed(a) => quantize(a.value(i) as f64, scale),
            Self::Unsigned(a) if a.is_null(i) => None,
            Self::Unsigned(a) if scale == 1.0 => i64::try_from(a.value(i)).ok(),
            Self::Unsigned(a) => quantize(a.value(i) as f64, scale),
        }
    }
}

/// round(value / scale), half away from zero, as an i64; None when that is
/// NaN, infinite or outside the range of i64.
fn quantize(value: f64, scale: f64) -> Option<i64> {
    const TWO_TO_THE_63: f64 = 9_223_372_036_854_775_808.0;
    let r = (value / scale).round();
    (r >= -TWO_TO_THE_63 && r < TWO_TO_THE_63).then(|| r as i64)
}

// ---------------------------------------------------------------------------
// Parquet row collection (pure Rust, no GIL)
// ---------------------------------------------------------------------------

/// One row per fragment, tile by tile, in the order given. A tile's fragments
/// are owned (`Fragment2D`) or borrowed (`&Fragment2D`).
fn collect_parquet_rows_2d<F: std::borrow::Borrow<Fragment2D> + Sync>(
    tiles: &[((u32, u32, u32), Vec<F>)],
    world_bounds: &(f64, f64, f64, f64),
    max_zoom: u32,
    simplify: bool,
    per_zoom_tolerances: Option<&[f64]>,
    min_verts: usize,
) -> Vec<ParquetRow2D> {
    let (xmin, ymin, xmax, ymax) = *world_bounds;
    let dx = if xmax != xmin { xmax - xmin } else { 1.0 };
    let dy = if ymax != ymin { ymax - ymin } else { 1.0 };

    tiles.par_iter()
        .flat_map(|((tz, tx, ty), frags)| {
            let tz = *tz;
            let do_simplify = simplify && tz < max_zoom;

            let mut rows: Vec<ParquetRow2D> = Vec::new();

            for frag in frags {
                let frag: &Fragment2D = frag.borrow();
                let n_verts = frag.xy.len() / 2;
                if n_verts == 0 {
                    continue;
                }

                // Optionally simplify at coarse zoom levels (simplify operates on f64)
                let (work_xy_f32, work_rl) = if do_simplify && frag.geom_type == POLYGON && per_zoom_tolerances.is_some() && !frag.ring_lengths.is_empty() {
                    let eps = per_zoom_tolerances
                        .and_then(|t| t.get(tz as usize).copied())
                        .unwrap_or_else(|| simplify2d::compute_tolerance(tz, max_zoom));
                    if eps > 0.0 {
                        let xy_f64: Vec<f64> = frag.xy.iter().map(|&v| v as f64).collect();
                        let (simp, rl) = simplify2d::simplify_polygon_rings(&xy_f64, &frag.ring_lengths, eps, min_verts);
                        let simp_f32: Vec<f32> = simp.iter().map(|&v| v as f32).collect();
                        (simp_f32, rl)
                    } else {
                        (frag.xy.clone(), frag.ring_lengths.to_vec())
                    }
                } else if do_simplify && frag.geom_type == LINESTRING {
                    let eps = simplify2d::compute_tolerance(tz, max_zoom);
                    if eps > 0.0 {
                        let xy_f64: Vec<f64> = frag.xy.iter().map(|&v| v as f64).collect();
                        let simplified = simplify2d::douglas_peucker(&xy_f64, eps);
                        let simp_f32: Vec<f32> = simplified.iter().map(|&v| v as f32).collect();
                        (simp_f32, vec![])
                    } else {
                        (frag.xy.clone(), vec![])
                    }
                } else {
                    (frag.xy.clone(), frag.ring_lengths.to_vec())
                };

                let work_n = work_xy_f32.len() / 2;
                if work_n == 0 {
                    continue;
                }

                // Convert to world coordinates as f32 LE bytes (x,y pairs)
                let mut pos_f32: Vec<f32> = Vec::with_capacity(work_n * 2);
                for i in 0..work_n {
                    pos_f32.push(xmin as f32 + work_xy_f32[i * 2] * dx as f32);
                    pos_f32.push(ymin as f32 + work_xy_f32[i * 2 + 1] * dy as f32);
                }

                // Build indices for LineString (line segment pairs)
                let idx_u32: Vec<u32> = if frag.geom_type == LINESTRING {
                    let mut indices = Vec::with_capacity(work_n.saturating_sub(1) * 2);
                    for i in 0..work_n.saturating_sub(1) {
                        indices.push(i as u32);
                        indices.push((i + 1) as u32);
                    }
                    indices
                } else {
                    Vec::new()
                };

                let pos_bytes: Vec<u8> = pos_f32.iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect();
                let idx_bytes: Vec<u8> = idx_u32.iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect();

                rows.push(ParquetRow2D {
                    zoom: tz as u8,
                    tile_x: *tx as u16,
                    tile_y: *ty as u16,
                    feature_id: frag.feature_id,
                    geom_type: frag.geom_type,
                    positions: pos_bytes,
                    indices: idx_bytes,
                    ring_lengths: work_rl,
                    attr: frag.attr,
                    ints: frag.ints.clone(),
                });
            }

            rows
        })
        .collect()
}

// ---------------------------------------------------------------------------
// GeoJSON parsing helpers
// ---------------------------------------------------------------------------

/// Parse a single GeoJSON geometry into ClipFeature2D(s).
fn parse_geojson_geometry(
    geom_type: &str,
    coordinates: &serde_json::Value,
    projector_xmin: f64, projector_ymin: f64,
    proj_dx: f64, proj_dy: f64,
) -> Vec<(ClipFeature2D, u8)> {
    let mut results = Vec::new();

    match geom_type {
        "Point" => {
            if let Some(coords) = coordinates.as_array() {
                if coords.len() >= 2 {
                    let x = coords[0].as_f64().unwrap_or(0.0);
                    let y = coords[1].as_f64().unwrap_or(0.0);
                    let nx = (x - projector_xmin) / proj_dx;
                    let ny = (y - projector_ymin) / proj_dy;
                    results.push((ClipFeature2D {
                        xy: vec![nx, ny],
                        ring_lengths: vec![],
                        geom_type: POINT,
                        bbox: BBox2D { min_x: nx, min_y: ny, max_x: nx, max_y: ny },
                    }, POINT));
                }
            }
        }
        "MultiPoint" => {
            if let Some(points) = coordinates.as_array() {
                for pt in points {
                    if let Some(coords) = pt.as_array() {
                        if coords.len() >= 2 {
                            let x = coords[0].as_f64().unwrap_or(0.0);
                            let y = coords[1].as_f64().unwrap_or(0.0);
                            let nx = (x - projector_xmin) / proj_dx;
                            let ny = (y - projector_ymin) / proj_dy;
                            results.push((ClipFeature2D {
                                xy: vec![nx, ny],
                                ring_lengths: vec![],
                                geom_type: POINT,
                                bbox: BBox2D { min_x: nx, min_y: ny, max_x: nx, max_y: ny },
                            }, POINT));
                        }
                    }
                }
            }
        }
        "LineString" => {
            if let Some(coords) = coordinates.as_array() {
                let mut xy = Vec::with_capacity(coords.len() * 2);
                let mut bb = BBox2D::empty();
                for pt in coords {
                    if let Some(c) = pt.as_array() {
                        let x = c[0].as_f64().unwrap_or(0.0);
                        let y = c[1].as_f64().unwrap_or(0.0);
                        let nx = (x - projector_xmin) / proj_dx;
                        let ny = (y - projector_ymin) / proj_dy;
                        xy.push(nx);
                        xy.push(ny);
                        bb.expand(nx, ny);
                    }
                }
                if xy.len() >= 4 {
                    results.push((ClipFeature2D {
                        xy, ring_lengths: vec![], geom_type: LINESTRING, bbox: bb,
                    }, LINESTRING));
                }
            }
        }
        "MultiLineString" => {
            if let Some(lines) = coordinates.as_array() {
                for line in lines {
                    let sub = parse_geojson_geometry("LineString", line, projector_xmin, projector_ymin, proj_dx, proj_dy);
                    results.extend(sub);
                }
            }
        }
        "Polygon" => {
            if let Some(rings) = coordinates.as_array() {
                let mut xy = Vec::new();
                let mut ring_lengths = Vec::new();
                let mut bb = BBox2D::empty();
                for ring in rings {
                    if let Some(coords) = ring.as_array() {
                        let start = xy.len() / 2;
                        for pt in coords {
                            if let Some(c) = pt.as_array() {
                                let x = c[0].as_f64().unwrap_or(0.0);
                                let y = c[1].as_f64().unwrap_or(0.0);
                                let nx = (x - projector_xmin) / proj_dx;
                                let ny = (y - projector_ymin) / proj_dy;
                                xy.push(nx);
                                xy.push(ny);
                                bb.expand(nx, ny);
                            }
                        }
                        let count = xy.len() / 2 - start;
                        if count >= 3 {
                            ring_lengths.push(count as u32);
                        }
                    }
                }
                if !ring_lengths.is_empty() {
                    results.push((ClipFeature2D {
                        xy, ring_lengths, geom_type: POLYGON, bbox: bb,
                    }, POLYGON));
                }
            }
        }
        "MultiPolygon" => {
            if let Some(polygons) = coordinates.as_array() {
                // Flatten all polygons into a single feature with all rings
                let mut xy = Vec::new();
                let mut ring_lengths = Vec::new();
                let mut bb = BBox2D::empty();
                for polygon in polygons {
                    if let Some(rings) = polygon.as_array() {
                        for ring in rings {
                            if let Some(coords) = ring.as_array() {
                                let start = xy.len() / 2;
                                for pt in coords {
                                    if let Some(c) = pt.as_array() {
                                        let x = c[0].as_f64().unwrap_or(0.0);
                                        let y = c[1].as_f64().unwrap_or(0.0);
                                        let nx = (x - projector_xmin) / proj_dx;
                                        let ny = (y - projector_ymin) / proj_dy;
                                        xy.push(nx);
                                        xy.push(ny);
                                        bb.expand(nx, ny);
                                    }
                                }
                                let count = xy.len() / 2 - start;
                                if count >= 3 {
                                    ring_lengths.push(count as u32);
                                }
                            }
                        }
                    }
                }
                if !ring_lengths.is_empty() {
                    results.push((ClipFeature2D {
                        xy, ring_lengths, geom_type: POLYGON, bbox: bb,
                    }, POLYGON));
                }
            }
        }
        "GeometryCollection" => {
            if let Some(geometries) = coordinates.as_array() {
                for geom in geometries {
                    if let (Some(gt), Some(c)) = (geom.get("type").and_then(|v| v.as_str()), geom.get("coordinates")) {
                        let sub = parse_geojson_geometry(gt, c, projector_xmin, projector_ymin, proj_dx, proj_dy);
                        results.extend(sub);
                    }
                }
            }
        }
        _ => {}
    }

    results
}

// ---------------------------------------------------------------------------
// The single-feature writer
// ---------------------------------------------------------------------------

/// What closes a generator's single-feature writer (2D and 3D).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClosedBy {
    /// A batch ingest call, which writes files of its own: the next
    /// single-feature call opens a new writer.
    Batch,
    /// A generate call: the single-feature calls refuse from then on.
    Generate,
}

/// The message of a single-feature call after a generate call (2D and 3D).
pub(crate) const ADD_AFTER_GENERATE: &str = "Cannot add features after generate";

/// The single-feature writer (`add_feature`, `add_geojson`). The generator
/// opens it on its first shard file. A batch ingest call closes it, and the
/// next single-feature call opens a new one (`get`), so the ingest methods
/// may be called in any order; a generate call closes it for good.
struct FeatureWriter2D {
    open: Option<RotatingFragment2DWriter>,
    /// A generate call has closed the writer.
    generated: bool,
}

impl FeatureWriter2D {
    /// The open writer, or a new one on the next shard file of `dir` when a
    /// batch call closed it: its name comes from `counter`, which every writer
    /// of the folder shares, so no name is used twice. `RuntimeError` once a
    /// generate call has closed it; the caller asks before it takes an id.
    fn get(
        &mut self,
        dir: &Path,
        counter: &std::sync::Arc<AtomicUsize>,
        limit: u64,
    ) -> PyResult<&mut RotatingFragment2DWriter> {
        match self.open {
            Some(ref mut writer) => Ok(writer),
            None if self.generated => {
                Err(pyo3::exceptions::PyRuntimeError::new_err(ADD_AFTER_GENERATE))
            }
            None => {
                let writer = RotatingFragment2DWriter::new(dir, counter.clone(), limit)
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
                Ok(self.open.insert(writer))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// StreamingTileGenerator2D — PyO3 class
// ---------------------------------------------------------------------------

#[pyclass]
pub struct StreamingTileGenerator2D {
    min_zoom: u32,
    max_zoom: u32,
    buffer: f64,
    /// The next feature id to hand out (`checked_next_fid` keeps it at or
    /// below `MAX_FEATURE_ID`).
    feature_count: FeatureId,
    tags_registry: HashMap<FeatureId, Vec<(String, TagValue)>>,
    /// The tags of point features, one record per `add_parquet_points` call, in
    /// ascending id order (points have no registry entry; see `resolve_tags`).
    point_records: Vec<PointRecord>,
    /// LOD gate: per-feature tag keys present only on tiles at zoom >= the
    /// recorded value (keys absent here appear at all zooms). Lets heavy
    /// per-feature tags (e.g. per-cell expression) ride the fine tiles without
    /// bloating coarse ones, where features are sub-pixel anyway.
    tag_min_zoom: HashMap<String, u32>,
    fragment_writer: FeatureWriter2D,
    frag_dir: PathBuf,
    /// Next shard id, shared by every writer of `frag_dir` (`shard_path`).
    shard_counter: std::sync::Arc<AtomicUsize>,
    /// Sum of `estimate_bytes()` of every fragment written to `frag_dir`, over
    /// all ingest calls and writers: added as each writer is finished.
    frag_est_bytes: u64,
    /// Each shard file written to `frag_dir`, with the sum of
    /// `estimate_bytes()` of the fragments it holds: recorded as each writer
    /// is finished. The partitioned Parquet path chunks shards by it.
    shard_est: HashMap<PathBuf, u64>,
    /// The writers' rotate limit (`SHARD_ROTATE_BYTES` unless a test sets it).
    shard_rotate_bytes: u64,
    /// Bucket count of the last `generate_pbf` (0 before the first).
    last_bucket_count: usize,
    /// The first failure (`<exception type>: <message>`) of an ingest call
    /// that may have written fragments: those stay in `frag_dir` without the
    /// tags, point record or ids that go with them, so every later ingest and
    /// generate call raises `RuntimeError` (`check_usable`).
    ingest_failure: Option<String>,
    fragment_reader: Option<Fragment2DReader>,
    parquet_stream_active: bool,
    /// Per-zoom polygon Douglas-Peucker tolerances (one per simplified zoom
    /// level, indexed by zoom; the finest level is never simplified). None =>
    /// polygon simplification is DISABLED (full detail at every zoom). Providing
    /// an array is what opts in to polygon LOD. Set via
    /// `configure_polygon_simplify`.
    poly_simplify_tolerances: Option<Vec<f64>>,
    /// Minimum ring vertex count (incl. closing vertex): polygons are reduced
    /// *to* this floor, never below it. Default 4 (a triangle).
    poly_min_verts: usize,
    /// Features of the latest ingest call that have no fragment at `max_zoom`
    /// (`has_fragment_at`): they keep their ids and are not stored. 0 after a
    /// call that raised.
    last_dropped: u64,
    /// The sum of `last_dropped` over every ingest call of this generator that
    /// returned.
    dropped_total: u64,
}

#[pymethods]
impl StreamingTileGenerator2D {
    /// Create a new streaming 2D tile generator.
    ///
    /// Args:
    ///   min_zoom: Minimum zoom level (default 0).
    ///   max_zoom: Maximum zoom level (default 4).
    ///   buffer: Tile buffer in normalized space (fraction of tile size).
    #[new]
    #[pyo3(signature = (min_zoom=0, max_zoom=4, buffer=0.0, temp_dir=None))]
    fn new(
        min_zoom: u32,
        max_zoom: u32,
        buffer: f64,
        temp_dir: Option<&str>,
    ) -> PyResult<Self> {
        let gen_id = GENERATOR_2D_ID.fetch_add(1, Ordering::Relaxed);
        let base_tmp = match temp_dir {
            Some(d) => PathBuf::from(d),
            None => std::env::temp_dir(),
        };
        let frag_dir = create_frag_dir(&base_tmp, gen_id)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        // shard_000.mf2d, the first id of the folder's counter
        let shard_counter = std::sync::Arc::new(AtomicUsize::new(0));
        let writer = RotatingFragment2DWriter::new(&frag_dir, shard_counter.clone(), SHARD_ROTATE_BYTES)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        Ok(Self {
            min_zoom,
            max_zoom,
            buffer,
            feature_count: 0,
            tags_registry: HashMap::new(),
            point_records: Vec::new(),
            tag_min_zoom: HashMap::new(),
            fragment_writer: FeatureWriter2D { open: Some(writer), generated: false },
            frag_dir,
            shard_counter,
            frag_est_bytes: 0,
            shard_est: HashMap::new(),
            shard_rotate_bytes: SHARD_ROTATE_BYTES,
            last_bucket_count: 0,
            ingest_failure: None,
            fragment_reader: None,
            parquet_stream_active: false,
            poly_simplify_tolerances: None,
            poly_min_verts: 4,
            last_dropped: 0,
            dropped_total: 0,
        })
    }

    /// Configure polygon Douglas-Peucker simplification (POLYGON geometry only).
    ///
    /// Polygon LOD is opt-in: it is applied only when `per_zoom_tolerances` is
    /// provided. `per_zoom_tolerances`: one tolerance per simplified zoom level
    /// in normalized [0,1] space, indexed by zoom (the finest `max_zoom` level is
    /// never simplified, so this typically has length `max_zoom`); None (the
    /// default) leaves polygons at full detail at every zoom. `min_edges`:
    /// minimum ring vertex count (including the closing vertex) — a ring is
    /// reduced *to* this floor rather than reverting to full detail (clamped to
    /// >= 4); it only takes effect alongside a tolerance array.
    #[pyo3(signature = (per_zoom_tolerances=None, min_edges=4))]
    fn configure_polygon_simplify(
        &mut self,
        per_zoom_tolerances: Option<Vec<f64>>,
        min_edges: usize,
    ) {
        self.poly_simplify_tolerances = per_zoom_tolerances;
        self.poly_min_verts = min_edges.max(4);
    }

    /// LOD gate (Path B): emit the tag `key` only on tiles at zoom >= `min_zoom`.
    /// Used to keep heavy per-feature tags (e.g. per-cell `expression`) off the
    /// coarse tiles, where features are sub-pixel. Tags without a gate appear at
    /// all zooms.
    fn set_tag_min_zoom(&mut self, key: String, min_zoom: u32) {
        self.tag_min_zoom.insert(key, min_zoom);
    }

    /// Attach extra tags to already-ingested features by matching an existing
    /// tag value (Path B): for every feature whose `id_key` tag equals a key in
    /// `attrs`, append that entry's (tag_key, value) pairs. Lets a converter
    /// join per-entity attributes (e.g. per-cell expression keyed by `cell_id`)
    /// onto the muDM tag registry AFTER `add_parquet_polygons`, so the tags flow
    /// natively into BOTH the PBF and the Parquet output (no sidecar). Returns
    /// the number of features that received at least one extra tag.
    ///
    /// Works on features with a registry entry (polygons, GeoJSON, `add_feature`)
    /// only: a generator holding points from `add_parquet_points`, whose tags
    /// are kept per call rather than per feature, raises `ValueError`.
    fn attach_tags_by_id(
        &mut self,
        id_key: &str,
        attrs: HashMap<String, Vec<(String, String)>>,
    ) -> PyResult<u64> {
        if !self.point_records.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "attach_tags_by_id does not apply to point layers: this generator holds points \
                 from add_parquet_points, whose tags are kept per ingest call, not per feature",
            ));
        }
        let mut n: u64 = 0;
        for tags in self.tags_registry.values_mut() {
            // Read the id value first; the immutable borrow ends before we push.
            let id_val = tags.iter().find_map(|(k, v)| {
                if k == id_key {
                    if let TagValue::Str(s) = v { Some(s.clone()) } else { None }
                } else {
                    None
                }
            });
            if let Some(id) = id_val {
                if let Some(extra) = attrs.get(&id) {
                    if !extra.is_empty() {
                        for (k, v) in extra {
                            tags.push((k.clone(), TagValue::Str(v.clone())));
                        }
                        n += 1;
                    }
                }
            }
        }
        Ok(n)
    }

    /// Add a single 2D feature (already projected to [0,1]²).
    ///
    /// The feature dict must have keys: xy (flat [x,y,...]), geom_type (1/2/3),
    /// min_x/min_y/max_x/max_y, and optionally tags, ring_lengths.
    ///
    /// Returns the assigned feature ID, also for a feature that reaches no
    /// tile at `max_zoom`: such a feature is counted by `last_dropped_count`
    /// (0 or 1 for this call) and `dropped_count`, without a line on stderr.
    fn add_feature(&mut self, feat: &Bound<'_, PyDict>) -> PyResult<FeatureId> {
        self.last_dropped = 0;
        self.check_usable()?;
        // Refused after a generate call before an id is taken; opened again
        // after a batch call.
        let writer = self.fragment_writer
            .get(&self.frag_dir, &self.shard_counter, self.shard_rotate_bytes)?;
        let fid = self.feature_count;
        self.feature_count = checked_next_fid(fid, 1)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let tags = extract_tags(feat)?;
        self.tags_registry.insert(fid, tags);

        let xy: Vec<f64> = feat.get_item("xy")?.unwrap().extract()?;
        let geom_type: u8 = feat.get_item("geom_type")?.unwrap().extract()?;
        let ring_lengths: Vec<u32> = if let Some(rl) = feat.get_item("ring_lengths")? {
            if rl.is_none() { vec![] } else { rl.extract()? }
        } else {
            vec![]
        };

        let bbox = BBox2D {
            min_x: feat.get_item("min_x")?.unwrap().extract()?,
            min_y: feat.get_item("min_y")?.unwrap().extract()?,
            max_x: feat.get_item("max_x")?.unwrap().extract()?,
            max_y: feat.get_item("max_y")?.unwrap().extract()?,
        };

        let clip_feat = ClipFeature2D { xy, ring_lengths, geom_type, bbox };

        let fragments = clip2d::quadtree_clip(&clip_feat, self.min_zoom, self.max_zoom, self.buffer);
        let stored = has_fragment_at(&fragments, self.max_zoom);

        for ((tz, tx, ty), cf) in fragments {
            let frag = Fragment2D {
                feature_id: fid,
                tile_z: tz,
                tile_x: tx,
                tile_y: ty,
                attr: NO_ATTR,
                geom_type: cf.geom_type,
                xy: cf.xy.iter().map(|&v| v as f32).collect(),
                ring_lengths: cf.ring_lengths.into(),
                ints: IntTags::default(),
            };
            writer.write(&frag)
                .map_err(|e| record_ingest_failure(
                    &mut self.ingest_failure,
                    pyo3::exceptions::PyIOError::new_err(e.to_string()),
                ))?;
        }

        // One feature: counted, not said (a caller looping over this method
        // would get a line per feature).
        self.record_dropped(u64::from(!stored), 1, None, false);
        Ok(fid)
    }

    /// Add a GeoJSON string — parse, project, clip, and write fragments.
    ///
    /// Args:
    ///   json_str: GeoJSON string (Feature, FeatureCollection, or Geometry).
    ///   bounds: World bounding box (xmin, ymin, xmax, ymax).
    ///
    /// Returns list of assigned feature IDs, including those of features that
    /// reach no tile at `max_zoom` (counted by `last_dropped_count`).
    fn add_geojson(
        &mut self,
        json_str: &str,
        bounds: (f64, f64, f64, f64),
    ) -> PyResult<Vec<FeatureId>> {
        self.last_dropped = 0;
        self.check_usable()?;
        let (xmin, ymin, xmax, ymax) = bounds;
        let proj_dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let proj_dy = if ymax != ymin { ymax - ymin } else { 1.0 };

        let parsed: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {}", e)))?;

        let features = extract_geojson_features(&parsed);

        // Refused after a generate call before an id is taken; opened again
        // after a batch call.
        let writer = self.fragment_writer
            .get(&self.frag_dir, &self.shard_counter, self.shard_rotate_bytes)?;

        let mut fids = Vec::new();
        // Whether a fragment write was attempted: an error after it makes the
        // generator unusable (`check_usable`).
        let mut wrote = false;
        // Features given an id that reach no tile at `max_zoom`.
        let mut dropped: u64 = 0;

        for (geom_type, coordinates, properties) in features {
            let clip_feats = parse_geojson_geometry(
                &geom_type, &coordinates,
                xmin, ymin, proj_dx, proj_dy,
            );

            if clip_feats.is_empty() {
                continue;
            }

            let fid = self.feature_count;
            self.feature_count = checked_next_fid(fid, 1)
                .map_err(|e| {
                    let err = pyo3::exceptions::PyValueError::new_err(e);
                    if wrote { record_ingest_failure(&mut self.ingest_failure, err) } else { err }
                })?;

            // Extract tags from properties
            let mut tag_vec: Vec<(String, TagValue)> = Vec::new();
            if let Some(obj) = properties.as_object() {
                for (k, v) in obj {
                    match v {
                        serde_json::Value::String(s) => tag_vec.push((k.clone(), TagValue::Str(s.clone()))),
                        serde_json::Value::Number(n) => {
                            if let Some(i) = n.as_i64() {
                                tag_vec.push((k.clone(), TagValue::Int(i)));
                            } else if let Some(f) = n.as_f64() {
                                tag_vec.push((k.clone(), TagValue::Float(f)));
                            }
                        }
                        serde_json::Value::Bool(b) => tag_vec.push((k.clone(), TagValue::Bool(*b))),
                        _ => {}
                    }
                }
            }
            self.tags_registry.insert(fid, tag_vec);

            // Stored when any of its parts has a fragment at `max_zoom`.
            let mut stored = false;
            for (cf, gt) in clip_feats {
                let fragments = clip2d::quadtree_clip(&cf, self.min_zoom, self.max_zoom, self.buffer);
                stored |= has_fragment_at(&fragments, self.max_zoom);
                for ((tz, tx, ty), clipped) in fragments {
                    // Decimation for point features: at lower zooms, skip most points
                    if gt == POINT && tz < self.max_zoom {
                        let skip_factor: FeatureId = 1 << (self.max_zoom - tz);
                        if fid % skip_factor != 0 {
                            continue;
                        }
                    }
                    let frag = Fragment2D {
                        feature_id: fid,
                        tile_z: tz,
                        tile_x: tx,
                        tile_y: ty,
                        attr: NO_ATTR,
                        geom_type: clipped.geom_type,
                        xy: clipped.xy.iter().map(|&v| v as f32).collect(),
                        ring_lengths: clipped.ring_lengths.into(),
                        ints: IntTags::default(),
                    };
                    wrote = true;
                    writer.write(&frag)
                        .map_err(|e| record_ingest_failure(
                            &mut self.ingest_failure,
                            pyo3::exceptions::PyIOError::new_err(e.to_string()),
                        ))?;
                }
            }

            dropped += u64::from(!stored);
            fids.push(fid);
        }

        self.record_dropped(dropped, fids.len() as u64, None, true);
        Ok(fids)
    }

    /// Add point features directly from a Parquet file — no JSON intermediary.
    ///
    /// Reads x/y coordinate columns and an optional property column directly
    /// from Parquet using arrow-rs. Each row becomes a Point feature.
    /// Coordinates are scaled by coord_scale (e.g., 1/um_per_px for µm→px).
    /// The points' tags are kept as one record for the call (the layer, the
    /// property name and a dictionary of its values, and the int tags'
    /// names), not per point; each fragment carries its point's value as a
    /// dictionary code, and its int tags as integers.
    ///
    /// Args:
    ///   path: Path to the Parquet file.
    ///   x_col: Column name for x coordinates.
    ///   y_col: Column name for y coordinates.
    ///   prop_col: Optional column name for a string property (e.g., "feature_name").
    ///   prop_name: Property name in the output tags (e.g., "gene_name").
    ///   layer_type: Value for the "layer_type" tag.
    ///   bounds: World bounding box (xmin, ymin, xmax, ymax) AFTER scaling.
    ///   coord_scale: Multiply raw coordinates by this (default 1.0).
    ///   int_tags: None, or a list of (column, tag_name, scale): each point
    ///     gets the tag `tag_name` with the integer round(value / scale),
    ///     rounded half away from zero, of its row's value in `column` (a
    ///     float or integer column). A null, NaN or infinite value, or a
    ///     result outside i64, leaves that tag off that point. A list that
    ///     cannot be used raises `ValueError` before anything is written.
    ///
    /// Returns the number of ids assigned (rows with both coordinates), including
    /// points that reach no tile at `max_zoom` (counted by `last_dropped_count`).
    #[pyo3(signature = (path, x_col, y_col, prop_col, prop_name, layer_type, bounds, coord_scale=1.0, int_tags=None))]
    fn add_parquet_points(
        &mut self,
        py: Python<'_>,
        path: &str,
        x_col: &str,
        y_col: &str,
        prop_col: &str,
        prop_name: &str,
        layer_type: &str,
        bounds: (f64, f64, f64, f64),
        coord_scale: f64,
        int_tags: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        use arrow::array::{Float32Array, Float64Array, Array};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use std::fs::File;
        use std::sync::Mutex;

        self.last_dropped = 0;
        self.check_usable()?;
        // The int tags are refused before anything is written: the list here,
        // their columns against the file's schema below. A file that cannot be
        // opened is left to the read further down, which fails as it does
        // for a call without int tags.
        let int_tags = parse_int_tags(int_tags, prop_name)?;
        if !int_tags.is_empty() {
            if let Ok(file) = File::open(path) {
                if let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) {
                    int_tag_columns(builder.schema(), path, &int_tags)?;
                }
            }
        }
        let (xmin, ymin, xmax, ymax) = bounds;
        let proj_dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let proj_dy = if ymax != ymin { ymax - ymin } else { 1.0 };

        // Close the single-feature writer; we'll use per-thread shard writers
        self.finish_feature_writer(ClosedBy::Batch)
            .map_err(|e| record_ingest_failure(&mut self.ingest_failure, e))?;

        let min_zoom = self.min_zoom;
        let max_zoom = self.max_zoom;
        let buffer = self.buffer;
        // Points of the call with no fragment at `max_zoom`: each row is
        // clipped once, by one thread, which adds 1 here when it has none.
        let dropped = AtomicU64::new(0);
        let dropped_ref = &dropped;
        let lt_str = layer_type.to_string();
        let prop_name_str = prop_name.to_string();
        let x_col = x_col.to_string();
        let y_col = y_col.to_string();
        let prop_col = prop_col.to_string();
        let path = path.to_string();

        // Per-thread fragment writers (same pattern as add_geojson_files),
        // each a series of shard files of bounded size
        let n_writers = rayon::current_num_threads() + 1;
        let writers: Vec<Mutex<RotatingFragment2DWriter>> = (0..n_writers)
            .map(|_| {
                RotatingFragment2DWriter::new(&self.frag_dir, self.shard_counter.clone(), self.shard_rotate_bytes)
                    .map(Mutex::new)
            })
            .collect::<std::io::Result<_>>()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let writers_ref = &writers;

        // H2 (streaming_review.md): feature ids must be DETERMINISTIC. The old
        // `AtomicU32::fetch_add` inside the par_iter assigned ids in rayon
        // scheduling order — different every run — and coarse-zoom decimation
        // keys off `fid % skip_factor`, so the SET OF POINTS KEPT varied
        // run-to-run. Ids are now derived from the (stable) row position:
        // batch base + index within the batch's surviving rows.
        let base_fid = self.feature_count;

        // Read Parquet and process batches in parallel — GIL released.
        // Returns the call's dictionary, the id counter after the batches
        // written, the error that stopped the call, if any, and whether a
        // batch's fragments were written.
        let (dict, final_fid, failure, wrote): (Vec<String>, FeatureId, Option<PyErr>, bool) = py.allow_threads(|| {
            let file = File::open(&path).expect("Cannot open parquet file");
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("Parquet reader error");

            // Column types are checked once against the file's schema: an
            // unsupported type is an error, not rows skipped or left unnamed.
            {
                use arrow::datatypes::DataType;
                let schema = builder.schema();
                let float = |dt: &DataType| matches!(dt, DataType::Float32 | DataType::Float64);
                let checked = check_column_type(schema, &path, "x", &x_col, float)
                    .and_then(|_| check_column_type(schema, &path, "y", &y_col, float))
                    .and_then(|_| check_column_type(schema, &path, "property", &prop_col, |dt| {
                        matches!(dt, DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary)
                            || is_dictionary_text(dt)
                    }));
                if let Err(e) = checked {
                    return (Vec::new(), base_fid, Some(e), false);
                }
            }
            // The int tags' columns, checked where they are read too (the
            // check before the writers is skipped for a file it cannot open).
            let int_cols = match int_tag_columns(builder.schema(), &path, &int_tags) {
                Ok(cols) => cols,
                Err(e) => return (Vec::new(), base_fid, Some(e), false),
            };
            let reader = builder.build().expect("Parquet build error");

            let mut next_fid = base_fid;
            // One dictionary for the whole call (all its batches): a value's
            // code is its order of first appearance in the file, assigned in
            // the sequential pass below, so codes do not depend on scheduling.
            let mut dict: Vec<String> = Vec::new();
            let mut codes: HashMap<String, u32> = HashMap::new();
            let mut wrote = false;

            for batch_result in reader {
                let batch = match batch_result {
                    Ok(b) => b,
                    Err(e) => return (dict, next_fid, Some(batch_read_error(&path, e)), wrote),
                };

                let x_col_idx = batch.schema().index_of(&x_col).unwrap();
                let y_col_idx = batch.schema().index_of(&y_col).unwrap();
                let x_arr = batch.column(x_col_idx);
                let y_arr = batch.column(y_col_idx);
                let prop_col_idx = batch.schema().index_of(&prop_col).ok();
                let prop_arr = match prop_col_idx {
                    None => None,
                    Some(i) => match plain_text_column(batch.column(i), &path) {
                        Ok(a) => Some(a),
                        Err(e) => return (dict, next_fid, Some(e), wrote),
                    },
                };

                let int_srcs = match int_cols.iter()
                    .map(|&c| IntTagSource::new(batch.column(c), &path))
                    .collect::<PyResult<Vec<_>>>()
                {
                    Ok(srcs) => srcs,
                    Err(e) => return (dict, next_fid, Some(e), wrote),
                };
                let n_ints = int_srcs.len();

                // Collect row data for parallel processing: coordinates and the
                // property's code (NO_ATTR for a null or missing value), and the
                // int tags of the rows kept, `n_ints` slots a row in one vector
                // for the batch (empty without int tags)
                let n = batch.num_rows();
                let mut rows: Vec<(f64, f64, u32)> = Vec::with_capacity(n);
                let mut row_ints: Vec<Option<i64>> = Vec::with_capacity(n * n_ints);

                for i in 0..n {
                    if x_arr.is_null(i) || y_arr.is_null(i) { continue; }

                    let raw_x = if let Some(a) = x_arr.as_any().downcast_ref::<Float32Array>() {
                        a.value(i) as f64
                    } else if let Some(a) = x_arr.as_any().downcast_ref::<Float64Array>() {
                        a.value(i)
                    } else { continue };

                    let raw_y = if let Some(a) = y_arr.as_any().downcast_ref::<Float32Array>() {
                        a.value(i) as f64
                    } else if let Some(a) = y_arr.as_any().downcast_ref::<Float64Array>() {
                        a.value(i)
                    } else { continue };

                    let prop_val: Option<&str> = if let Some(ref arr) = prop_arr {
                        if let Some(sa) = arr.as_any().downcast_ref::<arrow::array::StringArray>() {
                            if !sa.is_null(i) { Some(sa.value(i)) } else { None }
                        } else if let Some(ba) = arr.as_any().downcast_ref::<arrow::array::BinaryArray>() {
                            if !ba.is_null(i) {
                                std::str::from_utf8(ba.value(i)).ok()
                            } else { None }
                        } else if let Some(sa) = arr.as_any().downcast_ref::<arrow::array::LargeStringArray>() {
                            if !sa.is_null(i) { Some(sa.value(i)) } else { None }
                        } else { None }
                    } else { None };

                    let attr = match prop_val {
                        None => NO_ATTR,
                        Some(v) => match codes.get(v) {
                            Some(&code) => code,
                            None => {
                                let code = dict.len() as u32;
                                dict.push(v.to_string());
                                codes.insert(v.to_string(), code);
                                code
                            }
                        },
                    };

                    for (src, tag) in int_srcs.iter().zip(&int_tags) {
                        row_ints.push(src.value(i, tag.scale));
                    }
                    rows.push((raw_x, raw_y, attr));
                }

                // Parallel clip + write for this batch. fid = batch base + row
                // index (H2): deterministic regardless of rayon scheduling.
                // The ids are checked before any fragment of the batch is
                // written; the batches before it stay, with their record.
                let batch_base = next_fid;
                let batch_end = match checked_next_fid(batch_base, rows.len()) {
                    Ok(end) => end,
                    Err(e) => {
                        return (dict, next_fid, Some(pyo3::exceptions::PyValueError::new_err(e)), wrote)
                    }
                };
                wrote |= !rows.is_empty();
                let written = rows.par_iter()
                    .enumerate()
                    .try_for_each(|(ri, (raw_x, raw_y, attr))| -> std::io::Result<()> {
                        let x = raw_x * coord_scale;
                        let y = raw_y * coord_scale;
                        let nx = (x - xmin) / proj_dx;
                        let ny = (y - ymin) / proj_dy;

                        let fid = batch_base + ri as FeatureId;
                        let slots = &row_ints[ri * n_ints..(ri + 1) * n_ints];

                        let cf = ClipFeature2D {
                            xy: vec![nx, ny],
                            ring_lengths: vec![],
                            geom_type: 1,
                            bbox: BBox2D { min_x: nx, min_y: ny, max_x: nx, max_y: ny },
                        };

                        let fragments = clip2d::quadtree_clip(&cf, min_zoom, max_zoom, buffer);
                        if !has_fragment_at(&fragments, max_zoom) {
                            dropped_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        // L6 (streaming_review.md): total indexing — falls back
                        // to the last writer if this ever runs inside a pool
                        // larger than the one the writers were sized for.
                        let writer_idx = rayon::current_thread_index().unwrap_or(n_writers - 1);
                        let mut w = writers_ref
                            .get(writer_idx)
                            .unwrap_or(&writers_ref[n_writers - 1])
                            .lock()
                            .unwrap();
                        for ((tz, tx, ty), clipped) in fragments {
                            // Decimation: at lower zooms, skip most points
                            if tz < max_zoom {
                                let skip_factor: FeatureId = 1 << (max_zoom - tz);
                                if fid % skip_factor != 0 {
                                    continue;
                                }
                            }
                            let frag = Fragment2D {
                                feature_id: fid,
                                tile_z: tz, tile_x: tx, tile_y: ty,
                                attr: *attr,
                                geom_type: clipped.geom_type,
                                xy: clipped.xy.iter().map(|&v| v as f32).collect(),
                                ring_lengths: clipped.ring_lengths.into(),
                                ints: IntTags::new(slots.to_vec()),
                            };
                            w.write(&frag)?;
                        }
                        Ok(())
                    });
                if let Err(e) = written {
                    return (dict, next_fid, Some(pyo3::exceptions::PyIOError::new_err(e.to_string())), wrote);
                }

                next_fid = batch_end;
            }

            (dict, next_fid, None, wrote)
        });
        // A failure after fragments of the call were written makes the
        // generator unusable; it is kept before a flush failure below.
        let failure = failure.map(|err| {
            if wrote { record_ingest_failure(&mut self.ingest_failure, err) } else { err }
        });

        // What the writers hold stays on disk even when a flush below fails
        // (they are finished when dropped), so it is counted first.
        for w in &writers {
            self.record_shards(&w.lock().unwrap());
        }
        // Flush shard writers
        for w in &writers {
            w.lock().unwrap().flush()
                .map_err(|e| record_ingest_failure(
                    &mut self.ingest_failure,
                    pyo3::exceptions::PyIOError::new_err(e.to_string()),
                ))?;
        }

        // One record for the call: the ids it assigned and how to tag them.
        // A call that assigned no ids leaves none.
        if final_fid > base_fid {
            self.point_records.push(PointRecord {
                fid_start: base_fid,
                fid_end: final_fid,
                layer_type: lt_str,
                prop_name: prop_name_str,
                dict,
                int_names: int_tags.into_iter().map(|tag| tag.name).collect(),
            });
        }

        self.feature_count = final_fid;
        if let Some(err) = failure {
            return Err(err);
        }
        self.record_dropped(dropped.into_inner(), final_fid - base_fid, Some(layer_type), true);
        Ok(final_fid - base_fid)
    }

    /// Add polygon features from a Parquet file with vertex-per-row layout.
    ///
    /// Reads id/x/y columns, groups rows by id_col to build polygon rings,
    /// projects to [0,1]², clips through quadtree, and writes fragments.
    ///
    /// Args:
    ///   path: Path to the Parquet file.
    ///   id_col: Column name for polygon identifier (e.g., "cell_id").
    ///   x_col: Column name for vertex x coordinate.
    ///   y_col: Column name for vertex y coordinate.
    ///   layer_type: Value for the "layer_type" tag.
    ///   bounds: World bounding box (xmin, ymin, xmax, ymax) AFTER scaling.
    ///   coord_scale: Multiply raw coordinates by this (default 1.0).
    ///   ring_col: Optional column numbering the rings of an id (e.g., "label_id").
    ///     A run of rows then also ends where this key changes, so each ring is
    ///     one polygon, tagged with its id. Integer (32/64-bit) or string.
    ///
    /// Returns the number of polygons that got an id, including polygons that
    /// reach no tile at `max_zoom` (counted by `last_dropped_count`).
    #[pyo3(signature = (path, id_col, x_col, y_col, layer_type, bounds, coord_scale=1.0, ring_col=None))]
    fn add_parquet_polygons(
        &mut self,
        py: Python<'_>,
        path: &str,
        id_col: &str,
        x_col: &str,
        y_col: &str,
        layer_type: &str,
        bounds: (f64, f64, f64, f64),
        coord_scale: f64,
        ring_col: Option<&str>,
    ) -> PyResult<u64> {
        use arrow::array::{Float32Array, Float64Array, Int32Array, Int64Array,
                           UInt32Array, UInt64Array,
                           StringArray, BinaryArray, LargeStringArray, Array};
        use arrow::datatypes::DataType;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use std::fs::File;
        use std::sync::Mutex;

        self.last_dropped = 0;
        self.check_usable()?;
        let (xmin, ymin, xmax, ymax) = bounds;
        let proj_dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let proj_dy = if ymax != ymin { ymax - ymin } else { 1.0 };

        // Close the single-feature writer; we'll use per-thread shard writers
        self.finish_feature_writer(ClosedBy::Batch)
            .map_err(|e| record_ingest_failure(&mut self.ingest_failure, e))?;

        let min_zoom = self.min_zoom;
        let max_zoom = self.max_zoom;
        let buffer = self.buffer;
        // Polygons of the call with no fragment at `max_zoom`: each polygon is
        // emitted once (a run open at the end of a batch is carried over, not
        // emitted twice), by one thread, which adds 1 here when it has none.
        let dropped = AtomicU64::new(0);
        let dropped_ref = &dropped;
        let lt_str = layer_type.to_string();
        let id_col = id_col.to_string();
        let x_col = x_col.to_string();
        let y_col = y_col.to_string();
        let ring_col = ring_col.map(|s| s.to_string());
        let path = path.to_string();

        // Per-thread fragment writers, each a series of shard files of bounded size
        let n_writers = rayon::current_num_threads() + 1;
        let writers: Vec<Mutex<RotatingFragment2DWriter>> = (0..n_writers)
            .map(|_| {
                RotatingFragment2DWriter::new(&self.frag_dir, self.shard_counter.clone(), self.shard_rotate_bytes)
                    .map(Mutex::new)
            })
            .collect::<std::io::Result<_>>()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let writers_ref = &writers;

        // H2 (streaming_review.md): deterministic feature ids — batch base +
        // polygon index instead of fetch_add in rayon scheduling order (ids
        // flow into the emitted fragments, so output bytes depended on
        // scheduling). Polygon order itself is already deterministic
        // (`id_order` tracks first occurrence in row order).
        let base_fid = self.feature_count;
        // Whether polygons were handed to the writers: an error after that
        // makes the generator unusable (`check_usable`).
        let mut wrote = false;

        // Read Parquet and process batches — GIL released
        let ingest: PyResult<(Vec<Vec<(FeatureId, Vec<(String, TagValue)>)>>, FeatureId)> = py.allow_threads(|| {
            let file = File::open(&path).expect("Cannot open parquet file");
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("Parquet reader error");

            // The id, x and y columns are checked the same way.
            {
                let schema = builder.schema();
                let float = |dt: &DataType| matches!(dt, DataType::Float32 | DataType::Float64);
                check_column_type(schema, &path, "id", &id_col, |dt| {
                    matches!(dt, DataType::Int32 | DataType::Int64 | DataType::Utf8
                        | DataType::LargeUtf8 | DataType::Binary)
                        || is_dictionary_text(dt)
                })?;
                check_column_type(schema, &path, "x", &x_col, float)?;
                check_column_type(schema, &path, "y", &y_col, float)?;
            }

            // The ring column, if any, is checked once against the schema every
            // batch carries: an unknown type is an error, not rows skipped.
            let ring_idx: Option<usize> = match ring_col.as_deref() {
                None => None,
                Some(name) => {
                    let schema = builder.schema();
                    let idx = schema.index_of(name).map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "{}: ring column {:?} is not in the file", path, name
                        ))
                    })?;
                    match schema.field(idx).data_type() {
                        DataType::Int32 | DataType::Int64 | DataType::UInt32
                        | DataType::UInt64 | DataType::Utf8 | DataType::LargeUtf8 => Some(idx),
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "{}: ring column {:?} has unsupported type {}", path, name, other
                            )));
                        }
                    }
                }
            };
            // The ring key of row `i` as text (integers in decimal). A null key
            // is `None`, a key of its own.
            fn ring_key(arr: &dyn Array, i: usize) -> Option<String> {
                if arr.is_null(i) {
                    return None;
                }
                let any = arr.as_any();
                if let Some(a) = any.downcast_ref::<Int32Array>() {
                    Some(a.value(i).to_string())
                } else if let Some(a) = any.downcast_ref::<Int64Array>() {
                    Some(a.value(i).to_string())
                } else if let Some(a) = any.downcast_ref::<UInt32Array>() {
                    Some(a.value(i).to_string())
                } else if let Some(a) = any.downcast_ref::<UInt64Array>() {
                    Some(a.value(i).to_string())
                } else if let Some(a) = any.downcast_ref::<StringArray>() {
                    Some(a.value(i).to_string())
                } else if let Some(a) = any.downcast_ref::<LargeStringArray>() {
                    Some(a.value(i).to_string())
                } else {
                    unreachable!("the ring column's type is checked before the first batch")
                }
            }

            let reader = builder.build().expect("Parquet build error");

            let mut next_fid = base_fid;
            let mut batch_tags = Vec::new();

            // A polygon is one RUN of consecutive rows with the same id. The
            // reader hands rows over in batches (1,024 rows by default) that
            // end anywhere, so the run still open at the end of a batch is
            // carried into the next one instead of being emitted in two parts.
            // A run is keyed by (id, ring key), the ring key `None` without
            // `ring_col`: with it, a run also ends where the ring key changes.
            let mut open_run: Option<((String, Option<String>), Vec<(f64, f64)>)> = None;
            // Keys whose run has ended: seeing one again means the file is not
            // one run per key, which would otherwise split that polygon.
            let mut closed_ids: ahash::AHashSet<(String, Option<String>)> = ahash::AHashSet::new();

            // Clip one batch of complete polygons in parallel and write their
            // fragments; returns (feature id, tags) per polygon, or the first
            // write error as an `OSError`.
            let emit = |polygons: &[(String, Vec<(f64, f64)>)], batch_base: FeatureId|
                -> PyResult<Vec<(FeatureId, Vec<(String, TagValue)>)>> {
                polygons.par_iter()
                    .enumerate()
                    .map(|(pi, (cell_id, verts))| -> std::io::Result<(FeatureId, Vec<(String, TagValue)>)> {
                        // Build normalized polygon ring
                        let mut xy = Vec::with_capacity(verts.len() * 2);
                        let mut bb = BBox2D::empty();
                        for &(raw_x, raw_y) in verts {
                            let x = raw_x * coord_scale;
                            let y = raw_y * coord_scale;
                            let nx = (x - xmin) / proj_dx;
                            let ny = (y - ymin) / proj_dy;
                            xy.push(nx);
                            xy.push(ny);
                            bb.expand(nx, ny);
                        }

                        let ring_lengths = vec![verts.len() as u32];

                        let fid = batch_base + pi as FeatureId; // H2: deterministic

                        let mut tags: Vec<(String, TagValue)> = Vec::with_capacity(2);
                        tags.push(("layer_type".to_string(), TagValue::Str(lt_str.clone())));
                        tags.push(("cell_id".to_string(), TagValue::Str(cell_id.clone())));

                        let cf = ClipFeature2D {
                            xy,
                            ring_lengths,
                            geom_type: POLYGON,
                            bbox: bb,
                        };

                        let fragments = clip2d::quadtree_clip(&cf, min_zoom, max_zoom, buffer);
                        if !has_fragment_at(&fragments, max_zoom) {
                            dropped_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        // L6 (streaming_review.md): total indexing — falls back
                        // to the last writer if this ever runs inside a pool
                        // larger than the one the writers were sized for.
                        let writer_idx = rayon::current_thread_index().unwrap_or(n_writers - 1);
                        let mut w = writers_ref
                            .get(writer_idx)
                            .unwrap_or(&writers_ref[n_writers - 1])
                            .lock()
                            .unwrap();
                        for ((tz, tx, ty), clipped) in fragments {
                            let frag = Fragment2D {
                                feature_id: fid,
                                tile_z: tz, tile_x: tx, tile_y: ty,
                                attr: NO_ATTR,
                                geom_type: clipped.geom_type,
                                xy: clipped.xy.iter().map(|&v| v as f32).collect(),
                                ring_lengths: clipped.ring_lengths.into(),
                                ints: IntTags::default(),
                            };
                            w.write(&frag)?;
                        }

                        Ok((fid, tags))
                    })
                    .collect::<std::io::Result<Vec<_>>>()
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
            };

            for batch_result in reader {
                let batch = batch_result.map_err(|e| batch_read_error(&path, e))?;

                let id_col_idx = batch.schema().index_of(&id_col).unwrap();
                let x_col_idx = batch.schema().index_of(&x_col).unwrap();
                let y_col_idx = batch.schema().index_of(&y_col).unwrap();
                let id_arr = &plain_text_column(batch.column(id_col_idx), &path)?;
                let x_arr = batch.column(x_col_idx);
                let y_arr = batch.column(y_col_idx);
                let ring_arr = ring_idx.map(|i| batch.column(i));

                let n = batch.num_rows();

                // Complete runs found in this batch, in row order.
                let mut polygons: Vec<(String, Vec<(f64, f64)>)> = Vec::new();

                for i in 0..n {
                    if x_arr.is_null(i) || y_arr.is_null(i) || id_arr.is_null(i) {
                        continue;
                    }

                    // Extract id as string from various types
                    let id_str = if let Some(a) = id_arr.as_any().downcast_ref::<Int32Array>() {
                        a.value(i).to_string()
                    } else if let Some(a) = id_arr.as_any().downcast_ref::<Int64Array>() {
                        a.value(i).to_string()
                    } else if let Some(a) = id_arr.as_any().downcast_ref::<StringArray>() {
                        a.value(i).to_string()
                    } else if let Some(a) = id_arr.as_any().downcast_ref::<BinaryArray>() {
                        match std::str::from_utf8(a.value(i)) {
                            Ok(s) => s.to_string(),
                            Err(_) => continue,
                        }
                    } else if let Some(a) = id_arr.as_any().downcast_ref::<LargeStringArray>() {
                        a.value(i).to_string()
                    } else {
                        continue;
                    };

                    let raw_x = if let Some(a) = x_arr.as_any().downcast_ref::<Float32Array>() {
                        a.value(i) as f64
                    } else if let Some(a) = x_arr.as_any().downcast_ref::<Float64Array>() {
                        a.value(i)
                    } else { continue };

                    let raw_y = if let Some(a) = y_arr.as_any().downcast_ref::<Float32Array>() {
                        a.value(i) as f64
                    } else if let Some(a) = y_arr.as_any().downcast_ref::<Float64Array>() {
                        a.value(i)
                    } else { continue };

                    let key = (id_str, ring_arr.and_then(|a| ring_key(a.as_ref(), i)));

                    match open_run.as_mut() {
                        Some((open_key, verts)) if *open_key == key => {
                            verts.push((raw_x, raw_y));
                        }
                        _ => {
                            if let Some((done_key, verts)) = open_run.take() {
                                if verts.len() >= 3 {
                                    polygons.push((done_key.0.clone(), verts));
                                }
                                closed_ids.insert(done_key);
                            }
                            if closed_ids.contains(&key) {
                                let (id_str, ring) = &key;
                                return Err(pyo3::exceptions::PyValueError::new_err(match ring_col {
                                    None => format!(
                                        "{}: rows of id {:?} are not consecutive (the id returns \
                                         after another id's rows); one run of rows per id is required",
                                        path, id_str
                                    ),
                                    Some(_) => format!(
                                        "{}: rows of id {:?} and ring key {} are not consecutive \
                                         (the pair returns after another pair's rows); one run of \
                                         rows per (id, ring key) pair is required",
                                        path,
                                        id_str,
                                        ring.as_ref().map_or("null".to_string(), |r| format!("{:?}", r))
                                    ),
                                }));
                            }
                            open_run = Some((key, vec![(raw_x, raw_y)]));
                        }
                    }
                }

                let batch_end = checked_next_fid(next_fid, polygons.len())
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                wrote |= !polygons.is_empty();
                let this_tags = emit(&polygons, next_fid)?;
                next_fid = batch_end;
                batch_tags.push(this_tags);
            }

            // The last run of the file has no following id to close it.
            if let Some(((last_id, _), verts)) = open_run.take() {
                if verts.len() >= 3 {
                    let batch_end = checked_next_fid(next_fid, 1)
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                    let polygons = vec![(last_id, verts)];
                    wrote = true;
                    batch_tags.push(emit(&polygons, next_fid)?);
                    next_fid = batch_end;
                }
            }

            Ok((batch_tags, next_fid))
        });
        // What the writers hold stays on disk even when the ingest failed (they
        // are finished when dropped), so it counts toward the layer's estimate.
        for w in &writers {
            self.record_shards(&w.lock().unwrap());
        }
        let (all_tags, final_fid) = ingest.map_err(|err| {
            if wrote { record_ingest_failure(&mut self.ingest_failure, err) } else { err }
        })?;

        // Flush shard writers
        for w in &writers {
            w.lock().unwrap().flush()
                .map_err(|e| record_ingest_failure(
                    &mut self.ingest_failure,
                    pyo3::exceptions::PyIOError::new_err(e.to_string()),
                ))?;
        }

        // Collect tags into registry
        let mut total_count: u64 = 0;
        for batch in all_tags {
            for (fid, tags) in batch {
                self.tags_registry.insert(fid, tags);
                total_count += 1;
            }
        }

        self.feature_count = final_fid;
        self.record_dropped(dropped.into_inner(), total_count, Some(layer_type), true);
        Ok(total_count)
    }

    /// Add multiple GeoJSON files in parallel using rayon.
    ///
    /// Args:
    ///   paths: List of file paths.
    ///   bounds: World bounding box (xmin, ymin, xmax, ymax).
    ///
    /// Returns list of assigned feature IDs, including those of features that
    /// reach no tile at `max_zoom` (counted by `last_dropped_count`). A feature
    /// whose geometry parses to nothing takes an id but is not in the list,
    /// and is not counted as dropped.
    fn add_geojson_files(
        &mut self,
        py: Python<'_>,
        paths: Vec<String>,
        bounds: (f64, f64, f64, f64),
    ) -> PyResult<Vec<FeatureId>> {
        self.last_dropped = 0;
        self.check_usable()?;
        let (xmin, ymin, xmax, ymax) = bounds;
        let proj_dx = if xmax != xmin { xmax - xmin } else { 1.0 };
        let proj_dy = if ymax != ymin { ymax - ymin } else { 1.0 };

        // Close the single-feature writer
        self.finish_feature_writer(ClosedBy::Batch)
            .map_err(|e| record_ingest_failure(&mut self.ingest_failure, e))?;

        let min_zoom = self.min_zoom;
        let max_zoom = self.max_zoom;
        let buffer = self.buffer;

        // Pre-create per-thread writers, each a series of shard files of bounded size
        let n_writers = rayon::current_num_threads() + 1;
        let writers: Vec<std::sync::Mutex<RotatingFragment2DWriter>> = (0..n_writers)
            .map(|_| {
                RotatingFragment2DWriter::new(&self.frag_dir, self.shard_counter.clone(), self.shard_rotate_bytes)
                    .map(std::sync::Mutex::new)
            })
            .collect::<std::io::Result<_>>()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let writers_ref = &writers;

        // H2 (streaming_review.md): deterministic feature ids. The old
        // `fetch_add` assigned ids in rayon scheduling order across files —
        // different every run, and the ids flow into the emitted fragments.
        // Ids are now (per-file offset + feature index within the file): a
        // parallel pre-pass counts each file's features (the JSON is parsed
        // twice — acceptable on this path), offsets are prefix-summed
        // sequentially. Every extracted feature consumes an id, including
        // those whose geometry yields no clip output (deterministic gaps).
        let counts: Vec<usize> = py.allow_threads(|| {
            paths.par_iter().map(|path| {
                let json_str = match std::fs::read_to_string(path) {
                    Ok(s) => s,
                    Err(_) => return 0,
                };
                let parsed: serde_json::Value = match serde_json::from_str(&json_str) {
                    Ok(v) => v,
                    Err(_) => return 0,
                };
                extract_geojson_features(&parsed).len()
            }).collect()
        });
        let mut file_base: Vec<FeatureId> = Vec::with_capacity(paths.len());
        let mut acc = self.feature_count;
        for c in &counts {
            file_base.push(acc);
            acc = checked_next_fid(acc, *c)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        let file_base_ref = &file_base;
        let final_fid = acc;
        // Features of the returned list with no fragment at `max_zoom`: each
        // file is read by one thread, which adds 1 here per such feature.
        let dropped = AtomicU64::new(0);
        let dropped_ref = &dropped;

        // Collect tags from all files in parallel; a fragment write error
        // stops the call
        let all_results: std::io::Result<Vec<Vec<(FeatureId, Vec<(String, TagValue)>)>>> = py.allow_threads(|| {
            paths.par_iter().enumerate().map(|(pi, path)| -> std::io::Result<Vec<(FeatureId, Vec<(String, TagValue)>)>> {
                let json_str = match std::fs::read_to_string(path) {
                    Ok(s) => s,
                    Err(_) => return Ok(vec![]),
                };
                let parsed: serde_json::Value = match serde_json::from_str(&json_str) {
                    Ok(v) => v,
                    Err(_) => return Ok(vec![]),
                };

                let features = extract_geojson_features(&parsed);
                let mut file_results = Vec::new();
                let mut local_idx: FeatureId = 0;

                for (geom_type, coordinates, properties) in features {
                    let fid = file_base_ref[pi] + local_idx; // H2: deterministic
                    local_idx += 1;

                    let clip_feats = parse_geojson_geometry(
                        &geom_type, &coordinates,
                        xmin, ymin, proj_dx, proj_dy,
                    );
                    if clip_feats.is_empty() { continue; }

                    let mut tag_vec: Vec<(String, TagValue)> = Vec::new();
                    if let Some(obj) = properties.as_object() {
                        for (k, v) in obj {
                            match v {
                                serde_json::Value::String(s) => tag_vec.push((k.clone(), TagValue::Str(s.clone()))),
                                serde_json::Value::Number(n) => {
                                    if let Some(i) = n.as_i64() { tag_vec.push((k.clone(), TagValue::Int(i))); }
                                    else if let Some(f) = n.as_f64() { tag_vec.push((k.clone(), TagValue::Float(f))); }
                                }
                                serde_json::Value::Bool(b) => tag_vec.push((k.clone(), TagValue::Bool(*b))),
                                _ => {}
                            }
                        }
                    }

                    // Clip and write; stored when any part has a fragment at
                    // `max_zoom`
                    let mut stored = false;
                    for (cf, _gt) in clip_feats {
                        let fragments = clip2d::quadtree_clip(&cf, min_zoom, max_zoom, buffer);
                        stored |= has_fragment_at(&fragments, max_zoom);
                        let writer_idx = rayon::current_thread_index()
                            .unwrap_or(n_writers - 1);
                        // L6: total indexing (see the parquet sites).
                        let mut w = writers_ref
                            .get(writer_idx)
                            .unwrap_or(&writers_ref[n_writers - 1])
                            .lock()
                            .unwrap();
                        for ((tz, tx, ty), clipped) in fragments {
                            let frag_out = Fragment2D {
                                feature_id: fid,
                                tile_z: tz, tile_x: tx, tile_y: ty,
                                attr: NO_ATTR,
                                geom_type: clipped.geom_type,
                                xy: clipped.xy.iter().map(|&v| v as f32).collect(),
                                ring_lengths: clipped.ring_lengths.into(),
                                ints: IntTags::default(),
                            };
                            w.write(&frag_out)?;
                        }
                    }
                    if !stored {
                        dropped_ref.fetch_add(1, Ordering::Relaxed);
                    }

                    file_results.push((fid, tag_vec));
                }

                Ok(file_results)
            }).collect()
        });

        // What the writers hold stays on disk even when a flush below fails
        // (they are finished when dropped), so it is counted first.
        for w in &writers {
            self.record_shards(&w.lock().unwrap());
        }
        let all_results = all_results.map_err(|e| record_ingest_failure(
            &mut self.ingest_failure,
            pyo3::exceptions::PyIOError::new_err(e.to_string()),
        ))?;
        // Flush all shard writers
        for w in &writers {
            w.lock().unwrap().flush()
                .map_err(|e| record_ingest_failure(
                    &mut self.ingest_failure,
                    pyo3::exceptions::PyIOError::new_err(e.to_string()),
                ))?;
        }

        // Collect all fids and tags back into the registry
        let mut fids = Vec::new();
        for file_results in all_results {
            for (fid, tags) in file_results {
                self.tags_registry.insert(fid, tags);
                fids.push(fid);
            }
        }

        self.feature_count = final_fid;
        fids.sort();
        self.record_dropped(dropped.into_inner(), fids.len() as u64, None, true);
        Ok(fids)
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
    /// 0 or 1 after `add_feature`, and 0 after a call that raised.
    fn last_dropped_count(&self) -> u64 {
        self.last_dropped
    }

    /// Test hook: number of features whose tags are in the per-feature registry.
    fn _registry_len(&self) -> usize {
        self.tags_registry.len()
    }

    /// Test hook: number of point records (one per `add_parquet_points` call
    /// that assigned ids).
    fn _point_record_count(&self) -> usize {
        self.point_records.len()
    }

    /// Test hook: the fragment folder (shards, and buckets during `generate_pbf`).
    fn _frag_dir(&self) -> String {
        self.frag_dir.to_string_lossy().into_owned()
    }

    /// Test hook: the bucket count of the last `generate_pbf` (1: one read of
    /// the whole layer; 0 before the first call).
    fn _last_bucket_count(&self) -> usize {
        self.last_bucket_count
    }

    /// Test hook: the estimate past which this generator's writers start a new
    /// shard file (`SHARD_ROTATE_BYTES` by default), for the open writer and
    /// every writer made later. No other generator is affected.
    fn _set_shard_rotate_bytes(&mut self, n: u64) {
        self.shard_rotate_bytes = n;
        if let Some(w) = self.fragment_writer.open.as_mut() {
            w.set_limit(n);
        }
    }

    /// Test hook: the next feature id to hand out, so that a small input can
    /// get ids past 2^32. `ValueError` for an id below the counter (ids stay
    /// unique and the point records ascending) or above `MAX_FEATURE_ID`.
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

    /// Test hook: the number of shard files this generator has written: those
    /// recorded with their estimate, and the open writer's.
    fn _shard_count(&self) -> usize {
        self.shard_est.len() + self.fragment_writer.open.as_ref().map_or(0, |w| w.files().count())
    }

    /// Test hook: the largest sum of `estimate_bytes()` of fragments that
    /// `generate_pbf` or `generate_parquet_native_partitioned` held at once
    /// since the last reset. Process-wide.
    fn _get_peak_resident_frag_bytes(&self) -> usize {
        PEAK_RESIDENT_FRAG_BYTES.load(Ordering::Relaxed)
    }

    /// Test hook: reset the peak to 0, right before the call to measure.
    fn _reset_peak_resident_frag_bytes(&self) {
        PEAK_RESIDENT_FRAG_BYTES.store(0, Ordering::Relaxed);
    }

    // ------------------------------------------------------------------
    // Parquet data collection (in-memory)
    // ------------------------------------------------------------------

    /// Collect tile-centric Parquet data from all fragments.
    #[pyo3(signature = (world_bounds, simplify=true))]
    fn _collect_parquet_data(
        &mut self,
        py: Python<'_>,
        world_bounds: (f64, f64, f64, f64),
        simplify: bool,
    ) -> PyResult<PyObject> {
        self.check_usable()?;
        self.finish_feature_writer(ClosedBy::Generate)?;

        let mut reader = Fragment2DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let groups = reader.read_all_grouped()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
        let wb = world_bounds;
        let max_zoom = self.max_zoom;
        let poly_tol = self.poly_simplify_tolerances.clone();
        let min_verts = self.poly_min_verts;

        let rows = py.allow_threads(|| {
            collect_parquet_rows_2d(&tiles, &wb, max_zoom, simplify, poly_tol.as_deref(), min_verts)
        });

        build_python_dict(py, &rows, &self.tags_registry, &self.point_records)
    }

    // ------------------------------------------------------------------
    // Streaming Parquet batch API
    // ------------------------------------------------------------------

    fn _init_parquet_stream(&mut self) -> PyResult<()> {
        self.check_usable()?;
        if self.parquet_stream_active {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Parquet stream already active"));
        }
        self.finish_feature_writer(ClosedBy::Generate)?;
        let reader = Fragment2DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        self.fragment_reader = Some(reader);
        self.parquet_stream_active = true;
        Ok(())
    }

    #[pyo3(signature = (batch_size, world_bounds, max_batch_bytes=2_000_000_000, simplify=true))]
    fn _next_parquet_batch(
        &mut self,
        py: Python<'_>,
        batch_size: usize,
        world_bounds: (f64, f64, f64, f64),
        max_batch_bytes: usize,
        simplify: bool,
    ) -> PyResult<Option<PyObject>> {
        self.check_usable()?;
        if !self.parquet_stream_active {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Parquet stream not active"));
        }

        let reader = self.fragment_reader.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Fragment reader is None")
        })?;

        let mut groups: AHashMap<(u32, u32, u32), Vec<Fragment2D>> = AHashMap::new();
        let mut count = 0usize;
        let mut batch_bytes = 0usize;
        while count < batch_size && (count == 0 || batch_bytes < max_batch_bytes) {
            match reader.read_next() {
                Ok(Some(frag)) => {
                    batch_bytes += frag.estimate_bytes();
                    let key = (frag.tile_z, frag.tile_x, frag.tile_y);
                    groups.entry(key).or_default().push(frag);
                    count += 1;
                }
                Ok(None) => break,
                Err(e) => return Err(pyo3::exceptions::PyIOError::new_err(e.to_string())),
            }
        }

        if count == 0 {
            return Ok(None);
        }

        let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
        let wb = world_bounds;
        let max_zoom = self.max_zoom;
        let poly_tol = self.poly_simplify_tolerances.clone();
        let min_verts = self.poly_min_verts;

        let rows = py.allow_threads(|| {
            collect_parquet_rows_2d(&tiles, &wb, max_zoom, simplify, poly_tol.as_deref(), min_verts)
        });

        let dict = build_python_dict(py, &rows, &self.tags_registry, &self.point_records)?;
        Ok(Some(dict))
    }

    fn _close_parquet_stream(&mut self) -> PyResult<()> {
        self.fragment_reader.take();
        self.parquet_stream_active = false;
        Ok(())
    }

    // ------------------------------------------------------------------
    // PBF (Mapbox Vector Tile) output
    // ------------------------------------------------------------------

    /// Generate PBF vector tiles from all fragments.
    ///
    /// Writes tiles to `{output_dir}/{z}/{x}/{y}.pbf` and a `metadata.json`.
    /// Returns the number of tiles written.
    ///
    /// `max_batch_bytes` bounds the fragments held at once. A layer whose
    /// estimate (times `PBF_RESIDENT_FACTOR`) fits is read whole, as before.
    /// A larger one is first routed, in one pass, into K bucket files of whole
    /// tiles under `<fragment folder>/buckets`, encoded one bucket at a time;
    /// the folder is removed when the call ends, also on error. The pass
    /// prints one line to stderr with K, the budget, the layer's estimate and
    /// its shard groups. The files the routing pass holds open stay within a
    /// fixed cap and the soft open-file limit, which can lower K (with a
    /// warning). Then a single tile whose fragments exceed the budget raises
    /// `MemoryError` (`ceiling_floor`, with what to do). A tile's bytes are
    /// the same for any K, thread count and run.
    #[pyo3(signature = (output_dir, world_bounds, extent=4096, simplify=true, layer_name="geojsonLayer", max_batch_bytes=2_000_000_000))]
    fn generate_pbf(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64),
        extent: u32,
        simplify: bool,
        layer_name: &str,
        max_batch_bytes: usize,
    ) -> PyResult<u32> {
        self.check_usable()?;
        // Flush fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // The routing pass's open files stay within the fixed cap and the
        // soft open-file limit; one group's K writers and its reader must fit.
        let soft_limit = soft_open_file_limit(py);
        let file_cap = routing_file_cap(soft_limit);
        let k = bucket_count(self.frag_est_bytes, max_batch_bytes).min(file_cap - 1);
        self.last_bucket_count = k;

        let max_zoom = self.max_zoom;
        let min_zoom = self.min_zoom;
        let out_dir = output_dir.to_string();
        let ln = layer_name.to_string();
        let tags_snapshot: &HashMap<FeatureId, Vec<(String, TagValue)>> = &self.tags_registry;
        let records: &[PointRecord] = &self.point_records;
        let tmz_snapshot: HashMap<String, u32> = self.tag_min_zoom.clone();

        let poly_tol = self.poly_simplify_tolerances.clone();
        let min_verts = self.poly_min_verts;
        let tile_count = if k == 1 {
            // Read all fragments grouped by tile
            let mut reader = Fragment2DReader::open_dir(&self.frag_dir)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            let groups = reader.read_all_grouped()
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

            let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
            // The read holds the whole layer, whose estimate the writers added up.
            observe_resident_frag_bytes(self.frag_est_bytes as usize);
            py.allow_threads(|| {
                generate_pbf_tiles(
                    &tiles, &out_dir, &world_bounds, max_zoom, extent,
                    simplify, &ln, tags_snapshot, records, &tmz_snapshot,
                    poly_tol.as_deref(), min_verts,
                )
            }).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?
        } else {
            let ideal = ideal_bucket_count(self.frag_est_bytes, max_batch_bytes);
            if ideal > k {
                let (bound_by, raise) = if file_cap < MAX_BUCKET_WRITERS {
                    (
                        format!(
                            "the soft open-file limit of {} less {} for other open files",
                            soft_limit.unwrap_or(0), OPEN_FILE_HEADROOM
                        ),
                        format!(
                            "raise the open-file limit (ulimit -n; helps up to {}) or max_batch_bytes",
                            MAX_BUCKET_WRITERS + OPEN_FILE_HEADROOM
                        ),
                    )
                } else {
                    (
                        format!("the fixed cap of {} open bucket files", MAX_BUCKET_WRITERS),
                        "raise max_batch_bytes".to_string(),
                    )
                };
                eprintln!(
                    "[pbf] WARNING: the layer needs {} buckets for the {}-byte budget but uses {}, \
                     bound by {}; each bucket holds about {} bytes, more than the budget. To fit, {}.",
                    ideal, max_batch_bytes, k, bound_by,
                    (self.frag_est_bytes as f64 * PBF_RESIDENT_FACTOR / k as f64) as u64,
                    raise,
                );
            }
            let frag_dir: &Path = &self.frag_dir;
            let bucket_dir = frag_dir.join("buckets");
            // Files left by an earlier call would mix into this call's buckets.
            let _ = std::fs::remove_dir_all(&bucket_dir);
            // Removes the buckets when this block ends: after the last one, on
            // an error and during a panic.
            let _remove_buckets = RemoveDirOnDrop(bucket_dir.clone());
            let layer_est = self.frag_est_bytes;
            py.allow_threads(|| -> PyResult<u32> {
                let (buckets, n_groups) = route_fragments_to_buckets(frag_dir, &bucket_dir, k, file_cap)
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
                eprintln!(
                    "[pbf] routed the layer into {} buckets of whole tiles for the {}-byte budget \
                     (layer estimate {} bytes, {} shard groups)",
                    k, max_batch_bytes, layer_est, n_groups,
                );
                let mut count = 0u32;
                for files in buckets {
                    if files.is_empty() {
                        continue;
                    }
                    let groups = Fragment2DReader::from_paths(files)
                        .and_then(|mut reader| reader.read_all_grouped())
                        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

                    // The bucket's resident bytes and its largest tile (ties:
                    // the smallest key, so the error names the same tile every run).
                    let mut resident = 0usize;
                    let mut largest = 0usize;
                    let mut largest_key = (0u32, 0u32, 0u32);
                    for (key, frags) in &groups {
                        let bytes: usize = frags.iter().map(|f| f.estimate_bytes()).sum();
                        resident += bytes;
                        if bytes > largest || (bytes == largest && *key < largest_key) {
                            largest = bytes;
                            largest_key = *key;
                        }
                    }
                    observe_resident_frag_bytes(resident);
                    // A tile is encoded whole: one over the budget cannot be split.
                    if largest > max_batch_bytes {
                        let (z, x, y) = largest_key;
                        return Err(pyo3::exceptions::PyMemoryError::new_err(format!(
                            "ceiling_floor: tile {}/{}/{} resident {} bytes exceeds memory ceiling {} bytes; \
                             raise max_batch_bytes, or raise min_zoom for a dense layer",
                            z, x, y, largest, max_batch_bytes
                        )));
                    }

                    let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
                    count += generate_pbf_tiles(
                        &tiles, &out_dir, &world_bounds, max_zoom, extent,
                        simplify, &ln, tags_snapshot, records, &tmz_snapshot,
                        poly_tol.as_deref(), min_verts,
                    ).map_err(pyo3::exceptions::PyIOError::new_err)?;
                }
                Ok(count)
            })?
        };

        // Write metadata.json in TileJSON 3.0.0 format
        let meta_path = std::path::Path::new(output_dir).join("metadata.json");
        let center_x = (world_bounds.0 + world_bounds.2) / 2.0;
        let center_y = (world_bounds.1 + world_bounds.3) / 2.0;
        let meta = serde_json::json!({
            "tilejson": "3.0.0",
            "tiles": ["{z}/{x}/{y}.pbf"],
            "name": "MicroJSON Vector Tiles",
            "description": "Vector tiles generated by microjson Rust pipeline",
            "version": "1.0.0",
            "minzoom": min_zoom,
            "maxzoom": max_zoom,
            "bounds": [world_bounds.0, world_bounds.1, world_bounds.2, world_bounds.3],
            "center": [0.0, center_x, center_y],
            "vector_layers": [{
                "id": ln,
                "fields": {},
                "minzoom": min_zoom,
                "maxzoom": max_zoom,
            }],
            "tile_count": tile_count,
        });
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        Ok(tile_count)
    }

    /// Generate partitioned Parquet entirely in Rust — no Python round-trip.
    ///
    /// Reads fragments, transforms to world coords (parallel via Rayon),
    /// writes one Parquet file per zoom level using arrow-rs + parquet-rs.
    ///
    /// Returns total number of rows written.
    #[pyo3(signature = (output_dir, world_bounds, simplify=true, compression="zstd"))]
    fn generate_parquet_native(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64),
        simplify: bool,
        compression: &str,
    ) -> PyResult<u64> {
        self.check_usable()?;
        // Flush fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments grouped by tile
        let mut reader = Fragment2DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let groups = reader.read_all_grouped()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
        let max_zoom = self.max_zoom;
        let tags_snapshot: &HashMap<FeatureId, Vec<(String, TagValue)>> = &self.tags_registry;
        let records: &[PointRecord] = &self.point_records;
        let tmz_snapshot: HashMap<String, u32> = self.tag_min_zoom.clone();
        let out_dir = output_dir.to_string();
        let comp = compression.to_string();

        let poly_tol = self.poly_simplify_tolerances.clone();
        let min_verts = self.poly_min_verts;
        let total = py.allow_threads(|| {
            write_parquet_native(
                &tiles, &out_dir, &world_bounds, max_zoom,
                simplify, tags_snapshot, records, &comp, &mut HashMap::new(), &tmz_snapshot,
                poly_tol.as_deref(), min_verts,
            )
        }).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

        Ok(total)
    }

    /// Bounded Parquet (G1, streaming_review.md §G): byte-chunk the shard files
    /// and write each chunk via `write_parquet_native` with a PERSISTENT
    /// per-zoom part counter, so peak resident scales with `max_batch_bytes`
    /// (one chunk's tiles) instead of the whole corpus (the unbounded
    /// `generate_parquet_native` read everything into RAM). Output ROWS are
    /// identical; only part-file numbering differs (persistent cross-chunk vs
    /// per-zoom restart) — readers use Hive/glob discovery. Truncated shards are
    /// surfaced (S1 trailer) rather than silently dropped.
    ///
    /// A chunk is whole shard files whose recorded estimates (`shard_est`) add
    /// up to no more than `max_batch_bytes / PARQUET_RESIDENT_FACTOR` (a
    /// third of the budget), or one shard larger than that; a shard holds
    /// less than the rotate limit plus one fragment. So `max_batch_bytes`
    /// bounds resident memory here as in `generate_pbf`. A layer whose
    /// estimate times the factor is within the budget is one chunk, and then
    /// the part files are the same on every run. Part files follow the
    /// chunks, so with more than one chunk the parts (not the rows) depend on
    /// how the fragments fell into shard files, which follows thread
    /// scheduling.
    #[pyo3(signature = (output_dir, world_bounds, simplify=true, compression="zstd", max_batch_bytes=2_000_000_000))]
    fn generate_parquet_native_partitioned(
        &mut self,
        py: Python<'_>,
        output_dir: &str,
        world_bounds: (f64, f64, f64, f64),
        simplify: bool,
        compression: &str,
        max_batch_bytes: usize,
    ) -> PyResult<u64> {
        self.check_usable()?;
        self.finish_feature_writer(ClosedBy::Generate)?;
        let mut shard_paths: Vec<std::path::PathBuf> = std::fs::read_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |ext| ext == "mf2d"))
            .collect();
        shard_paths.sort(); // stable chunk boundaries

        let max_zoom = self.max_zoom;
        let tags_snapshot: &HashMap<FeatureId, Vec<(String, TagValue)>> = &self.tags_registry;
        let records: &[PointRecord] = &self.point_records;
        let tmz_snapshot: HashMap<String, u32> = self.tag_min_zoom.clone();
        let out_dir = output_dir.to_string();
        let comp = compression.to_string();
        let poly_tol = self.poly_simplify_tolerances.clone();
        let min_verts = self.poly_min_verts;
        let budget = max_batch_bytes.max(1);
        let shard_est = &self.shard_est;

        let total = py.allow_threads(|| -> Result<u64, String> {
            // Chunks of whole shard files, each within the budget once its
            // estimate is multiplied by PARQUET_RESIDENT_FACTOR (`shard_chunks`),
            // counted by each shard's recorded estimate; a file without one
            // (none this generator wrote) by the old guess, its size times 3.
            let chunks = shard_chunks(&shard_paths, |p| match shard_est.get(p) {
                Some(&est) => est as usize,
                None => std::fs::metadata(p).map(|m| m.len() as usize * 3).unwrap_or(0),
            }, budget);
            // One chunk resident at a time; persistent per-zoom part numbering.
            let mut part_base: HashMap<u32, u32> = HashMap::new();
            let mut total = 0u64;
            for chunk in chunks {
                let mut reader = Fragment2DReader::from_paths(chunk).map_err(|e| e.to_string())?;
                let groups = reader.read_all_grouped().map_err(|e| e.to_string())?;
                // What the chunk holds, read back (not the recorded estimates).
                observe_resident_frag_bytes(
                    groups.values().flatten().map(|f| f.estimate_bytes()).sum(),
                );
                let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
                total += write_parquet_native(
                    &tiles, &out_dir, &world_bounds, max_zoom,
                    simplify, tags_snapshot, records, &comp, &mut part_base, &tmz_snapshot,
                    poly_tol.as_deref(), min_verts,
                )?;
            }
            Ok(total)
        }).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

        Ok(total)
    }

    /// Generate PBF + Parquet concurrently from the same fragments.
    ///
    /// Reads fragments once, then uses rayon::join to run PBF encoding
    /// and Parquet writing in parallel. Returns (tile_count, parquet_rows).
    #[pyo3(signature = (pbf_dir, parquet_dir, world_bounds, extent=4096, simplify=true, layer_name="geojsonLayer", compression="zstd"))]
    fn generate_all(
        &mut self,
        py: Python<'_>,
        pbf_dir: &str,
        parquet_dir: &str,
        world_bounds: (f64, f64, f64, f64),
        extent: u32,
        simplify: bool,
        layer_name: &str,
        compression: &str,
    ) -> PyResult<(u32, u64)> {
        self.check_usable()?;
        // Flush fragment writer
        self.finish_feature_writer(ClosedBy::Generate)?;

        // Read all fragments once
        let mut reader = Fragment2DReader::open_dir(&self.frag_dir)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let groups = reader.read_all_grouped()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        let tiles: Vec<((u32, u32, u32), Vec<Fragment2D>)> = groups.into_iter().collect();
        let max_zoom = self.max_zoom;
        let min_zoom = self.min_zoom;
        let tags_snapshot: &HashMap<FeatureId, Vec<(String, TagValue)>> = &self.tags_registry;
        let records: &[PointRecord] = &self.point_records;
        let tmz_snapshot: HashMap<String, u32> = self.tag_min_zoom.clone();
        let pbf_out = pbf_dir.to_string();
        let pq_out = parquet_dir.to_string();
        let ln = layer_name.to_string();
        let comp = compression.to_string();
        let poly_tol = self.poly_simplify_tolerances.clone();
        let min_verts = self.poly_min_verts;

        // Run PBF + Parquet concurrently via rayon::join (GIL released)
        let (pbf_result, pq_result) = py.allow_threads(|| {
            rayon::join(
                || generate_pbf_tiles(
                    &tiles, &pbf_out, &world_bounds, max_zoom, extent,
                    simplify, &ln, tags_snapshot, records, &tmz_snapshot,
                    poly_tol.as_deref(), min_verts,
                ),
                || write_parquet_native(
                    &tiles, &pq_out, &world_bounds, max_zoom,
                    simplify, tags_snapshot, records, &comp, &mut HashMap::new(), &tmz_snapshot,
                    poly_tol.as_deref(), min_verts,
                ),
            )
        });

        let tile_count = pbf_result
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
        let pq_rows = pq_result
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

        // Write PBF metadata.json
        let meta_path = std::path::Path::new(pbf_dir).join("metadata.json");
        let center_x = (world_bounds.0 + world_bounds.2) / 2.0;
        let center_y = (world_bounds.1 + world_bounds.3) / 2.0;
        let meta = serde_json::json!({
            "tilejson": "3.0.0",
            "tiles": ["{z}/{x}/{y}.pbf"],
            "name": "MicroJSON Vector Tiles",
            "description": "Vector tiles generated by microjson Rust pipeline",
            "version": "1.0.0",
            "minzoom": min_zoom,
            "maxzoom": max_zoom,
            "bounds": [world_bounds.0, world_bounds.1, world_bounds.2, world_bounds.3],
            "center": [0.0, center_x, center_y],
            "vector_layers": [{
                "id": ln,
                "fields": {},
                "minzoom": min_zoom,
                "maxzoom": max_zoom,
            }],
            "tile_count": tile_count,
        });
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

        Ok((tile_count, pq_rows))
    }
}

impl StreamingTileGenerator2D {
    /// Counts what `writer` wrote toward the layer's estimate and records each
    /// of its files with its estimate (the finished ones and the open one).
    /// Once per writer, before its last file is finished: a flush that fails
    /// leaves nothing uncounted.
    fn record_shards(&mut self, writer: &RotatingFragment2DWriter) {
        self.frag_est_bytes += writer.est_bytes();
        for (path, est) in writer.files() {
            self.shard_est.insert(path.to_path_buf(), est);
        }
    }

    /// Records and finishes the single-feature writer (`add_feature`,
    /// `add_geojson`), if it is open. After a batch call the next
    /// single-feature call opens a new one; after a generate call
    /// (`closed_by`, kept also when the writer was closed already) it refuses.
    fn finish_feature_writer(&mut self, closed_by: ClosedBy) -> PyResult<()> {
        if closed_by == ClosedBy::Generate {
            self.fragment_writer.generated = true;
        }
        if let Some(mut writer) = self.fragment_writer.open.take() {
            self.record_shards(&writer);
            writer.flush()
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }
        Ok(())
    }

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

    /// `RuntimeError` once an ingest call has failed after it may have
    /// written fragments (`ingest_failure`). Every ingest and generate method
    /// calls this first.
    fn check_usable(&self) -> PyResult<()> {
        match &self.ingest_failure {
            None => Ok(()),
            Some(first) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "this generator is unusable after a failed ingest: its fragment folder holds \
                 fragments of a call that did not complete (first failure: {}). Create a new \
                 StreamingTileGenerator2D and ingest again.",
                first
            ))),
        }
    }
}

/// Whether the clip result of a feature has a fragment at `zoom`. A feature
/// with none at the generator's `max_zoom` is dropped: it is in no tile there.
/// Points are thinned only below `max_zoom`, so a point inside the bounds plus
/// the tile buffer always has one; the root tile 0/0/0 is not clipped, so its
/// fragment says nothing about the bounds unless `max_zoom` is 0.
/// A fragment without coordinates is not one: the clip accepts a feature
/// whole by its box, so an `add_feature` feature without coordinates gets
/// such fragments, and no output holds them.
fn has_fragment_at(fragments: &[((u32, u32, u32), ClipFeature2D)], zoom: u32) -> bool {
    fragments.iter().any(|((z, _, _), cf)| *z == zoom && !cf.xy.is_empty())
}

/// The line a batch ingest call prints to stderr when `dropped` of the
/// `assigned` ids it returned (its count, or the length of its list) are in
/// no tile at `max_zoom`; with a layer name when the call has one.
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

/// Keeps `err` as the generator's ingest failure unless one is kept already
/// (`ingest_failure`, which `slot` is), and returns it. Takes the field, not
/// the generator, so that a closure can call it while a writer borrows the
/// generator.
fn record_ingest_failure(slot: &mut Option<String>, err: PyErr) -> PyErr {
    if slot.is_none() {
        *slot = Some(err.to_string());
    }
    err
}

/// Remove the generator's fragment folder (shards, and any buckets) on drop,
/// as the 3D generator does. The folder is this generator's own (created by
/// it under a name with a nonce, `create_frag_dir`), so no other generator's
/// files go.
impl Drop for StreamingTileGenerator2D {
    fn drop(&mut self) {
        // Release the file handles first
        self.fragment_writer.open.take();
        self.fragment_reader.take();
        std::fs::remove_dir_all(&self.frag_dir).ok();
    }
}

/// Creates a new fragment folder in `base` (made first if missing), named
/// `microjson_frags2d_<pid>_<gen_id>_<nonce>`: the nonce is the system clock's
/// nanoseconds mixed with a process-wide counter, in hex. The folder is made
/// with a call that fails if it exists, and a name that exists is tried again
/// with a new nonce, so an existing folder is never adopted: not one left by a
/// killed process whose pid has come round again (its shards would enter this
/// generator's output), nor a live one (dropping this generator would remove
/// it).
fn create_frag_dir(base: &Path, gen_id: u32) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(base)?;
    for _ in 0..FRAG_DIR_ATTEMPTS {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let count = FRAG_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nonce = nanos ^ count.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let dir = base.join(format!(
            "microjson_frags2d_{}_{}_{:016x}", std::process::id(), gen_id, nonce
        ));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("no new fragment folder name in {} after {} tries", base.display(), FRAG_DIR_ATTEMPTS),
    ))
}

// ---------------------------------------------------------------------------
// Parquet generation (pure Rust, parallel row collection + sequential write)
// ---------------------------------------------------------------------------

/// The chunks of `paths`, in their order, that the partitioned Parquet path
/// reads one at a time: a chunk takes the next shard while the shards'
/// `bytes_of` add up to no more than `budget / PARQUET_RESIDENT_FACTOR`, so
/// a chunk holds more than that only when it is one shard larger than that.
/// Every path is in one chunk; shards whose total times the factor is within
/// the budget are all one chunk.
fn shard_chunks(paths: &[PathBuf], bytes_of: impl Fn(&Path) -> usize, budget: usize) -> Vec<Vec<PathBuf>> {
    let mut chunks: Vec<Vec<PathBuf>> = Vec::new();
    let n = paths.len();
    let fits = |est: usize| est as f64 * PARQUET_RESIDENT_FACTOR <= budget as f64;
    let mut cursor = 0usize;
    while cursor < n {
        let start = cursor;
        let mut est = 0usize;
        let mut end = start;
        while end < n && (end == start || fits(est.saturating_add(bytes_of(&paths[end])))) {
            est = est.saturating_add(bytes_of(&paths[end]));
            end += 1;
        }
        chunks.push(paths[start..end].to_vec());
        cursor = end;
    }
    chunks
}

fn write_parquet_native(
    tiles: &[((u32, u32, u32), Vec<Fragment2D>)],
    output_dir: &str,
    world_bounds: &(f64, f64, f64, f64),
    max_zoom: u32,
    simplify: bool,
    tags: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    records: &[PointRecord],
    compression: &str,
    // G1 (streaming_review.md §G): persistent per-zoom part-number base so the
    // bounded partitioned path can call this once per shard-chunk without part
    // files colliding. The whole-corpus callers pass a fresh empty map (base 0
    // ⇒ byte-identical to before).
    part_base: &mut HashMap<u32, u32>,
    tag_min_zoom: &HashMap<String, u32>,
    per_zoom_tolerances: Option<&[f64]>,
    min_verts: usize,
) -> Result<u64, String> {
    use arrow::array::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;

    if tiles.is_empty() {
        return Ok(0);
    }

    // Group tiles by zoom level first — no row collection yet
    let min_zoom = tiles.iter().map(|((z, _, _), _)| *z).min().unwrap_or(0);
    let max_z = tiles.iter().map(|((z, _, _), _)| *z).max().unwrap_or(0);

    let mut tiles_by_zoom: Vec<Vec<&((u32, u32, u32), Vec<Fragment2D>)>> =
        vec![Vec::new(); (max_z as usize) + 1];
    for entry in tiles {
        tiles_by_zoom[entry.0 .0 as usize].push(entry);
    }

    // Arrow schema matching the Python parquet_writer output
    let schema = Schema::new(vec![
        Field::new("tile_x", DataType::UInt16, false),
        Field::new("tile_y", DataType::UInt16, false),
        Field::new("feature_id", DataType::UInt64, false),
        Field::new("geom_type", DataType::UInt8, false),
        Field::new("positions", DataType::LargeBinary, false),
        Field::new("indices", DataType::LargeBinary, false),
        Field::new("ring_lengths",
            DataType::List(std::sync::Arc::new(Field::new("item", DataType::UInt32, true))),
            false),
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

    // PY-1 (streaming_review.md §G): match level 3 (parquet-rs ZSTD(Default) is
    // level 1) — same fix as the 3D legacy path.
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

        // PY-2 / H1 (streaming_review.md §G): deterministic output — sort tiles
        // by key (the source is ahash iteration order) and use a FIXED part
        // grain instead of `current_num_threads()`. Mirrors the 3D legacy fix.
        let mut zoom_tiles: Vec<&((u32, u32, u32), Vec<Fragment2D>)> = zoom_tiles.clone();
        zoom_tiles.sort_by_key(|entry| entry.0);
        const PART_GRAIN: usize = 64;
        let n_parts = PART_GRAIN.min(zoom_tiles.len()).max(1);
        // G1: continue part numbering across chunk-calls (0 for whole-corpus).
        let part_base_z = *part_base.get(&zoom).unwrap_or(&0);
        let chunk_size = (zoom_tiles.len() + n_parts - 1) / n_parts;

        let chunks: Vec<(usize, &[&((u32, u32, u32), Vec<Fragment2D>)])> =
            zoom_tiles.chunks(chunk_size).enumerate().collect();
        chunks.par_iter().try_for_each(|(part_idx, tile_chunk)| -> Result<(), String> {
            let part_idx = *part_idx;
            // Collect rows for this chunk of tiles (Rayon parallel internally),
            // borrowing the fragments: only their order is the part's own
            let mut tiles_sorted: Vec<((u32, u32, u32), Vec<&Fragment2D>)> = tile_chunk
                .iter()
                .map(|&entry| (entry.0, entry.1.iter().collect()))
                .collect();
            // H1a: canonicalize within-tile fragment order with `frag2d_cmp`
            // (feature_id, geom_type, ring_lengths, xy bits, ...) — a total
            // order over the fields, deterministic across readers.
            for (_k, frags) in tiles_sorted.iter_mut() {
                frags.sort_by(|a, b| frag2d_cmp(a, b));
            }
            let rows = collect_parquet_rows_2d(&tiles_sorted, world_bounds, max_zoom, simplify, per_zoom_tolerances, min_verts);
            drop(tiles_sorted);

            if rows.is_empty() { return Ok(()); }

            // muDM tile-geometry Parquet (custom schema, NOT GeoParquet): named `.mu.parquet`
            let file_path =
                zoom_dir.join(format!("part_{:03}.mu.parquet", part_base_z as usize + part_idx));
            let file = std::fs::File::create(&file_path)
                .map_err(|e| format!("create {}: {}", file_path.display(), e))?;
            let mut pq_writer = ArrowWriter::try_new(file, schema_ref.clone(), Some(props.clone()))
                .map_err(|e| format!("ArrowWriter: {}", e))?;

            let n = rows.len();
            let tile_x: UInt16Array = rows.iter().map(|r| Some(r.tile_x)).collect();
            let tile_y: UInt16Array = rows.iter().map(|r| Some(r.tile_y)).collect();
            let feature_id: UInt64Array = rows.iter().map(|r| Some(r.feature_id)).collect();
            let geom_type: UInt8Array = rows.iter().map(|r| Some(r.geom_type)).collect();
            let positions: LargeBinaryArray = rows.iter().map(|r| Some(r.positions.as_slice())).collect();
            let indices: LargeBinaryArray = rows.iter().map(|r| Some(r.indices.as_slice())).collect();

            let mut rl_builder = ListBuilder::new(UInt32Builder::new());
            let key_builder = StringBuilder::with_capacity(n * 2, n * 32);
            let val_builder = StringBuilder::with_capacity(n * 2, n * 32);
            let mut map_builder = MapBuilder::new(None, key_builder, val_builder);

            for row in &rows {
                rl_builder.values().append_slice(&row.ring_lengths);
                rl_builder.append(true);

                for (k, v) in resolve_tags(tags, records, row.feature_id, row.attr, row.ints.slots()).iter() {
                    // LOD gate (Path B): skip tags whose tag_min_zoom exceeds
                    // this zoom (e.g. per-cell expression on coarse tiles).
                    if tag_min_zoom.get(k).map_or(false, |&mz| zoom < mz) {
                        continue;
                    }
                    map_builder.keys().append_value(k);
                    match v {
                        TagValue::Str(s) => map_builder.values().append_value(s),
                        TagValue::Int(i) => map_builder.values().append_value(i.to_string()),
                        TagValue::Float(f) => map_builder.values().append_value(f.to_string()),
                        TagValue::Bool(b) => map_builder.values().append_value(b.to_string()),
                    }
                }
                map_builder.append(true).map_err(|e| format!("map: {}", e))?;
            }

            let batch = arrow::record_batch::RecordBatch::try_new(
                schema_ref.clone(),
                vec![
                    std::sync::Arc::new(tile_x),
                    std::sync::Arc::new(tile_y),
                    std::sync::Arc::new(feature_id),
                    std::sync::Arc::new(geom_type),
                    std::sync::Arc::new(positions),
                    std::sync::Arc::new(indices),
                    std::sync::Arc::new(rl_builder.finish()),
                    std::sync::Arc::new(map_builder.finish()),
                ],
            ).map_err(|e| format!("RecordBatch: {}", e))?;

            pq_writer.write(&batch).map_err(|e| format!("write: {}", e))?;
            pq_writer.close().map_err(|e| format!("close: {}", e))?;

            total_rows_ref.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })?;
        part_base.insert(zoom, part_base_z + n_parts as u32); // G1
    }

    Ok(total_rows.load(std::sync::atomic::Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Vector tiles in bounded memory: buckets of whole tiles
// ---------------------------------------------------------------------------

/// The bucket count `generate_pbf` wants for a layer whose fragments' summed
/// `estimate_bytes()` is `est_bytes`, under `budget` bytes, before the cap:
/// `max(1, ceil(est × PBF_RESIDENT_FACTOR / budget))`. A zero budget counts as
/// one byte.
fn ideal_bucket_count(est_bytes: u64, budget: usize) -> usize {
    let k = (est_bytes as f64 * PBF_RESIDENT_FACTOR / budget.max(1) as f64).ceil();
    (k as usize).max(1)
}

/// `ideal_bucket_count` capped at `MAX_BUCKET_WRITERS`. Past the cap the
/// buckets are larger than the budget, and `generate_pbf` warns.
fn bucket_count(est_bytes: u64, budget: usize) -> usize {
    ideal_bucket_count(est_bytes, budget).min(MAX_BUCKET_WRITERS)
}

/// The soft limit on open files (`RLIMIT_NOFILE`), read through Python's
/// `resource` module; None where the module is missing (not POSIX) or the
/// limit is unlimited or not a positive number. Never changes the limit.
fn soft_open_file_limit(py: Python<'_>) -> Option<u64> {
    let resource = py.import("resource").ok()?;
    let which = resource.getattr("RLIMIT_NOFILE").ok()?;
    let limits = resource.call_method1("getrlimit", (which,)).ok()?;
    let soft: i64 = limits.get_item(0).ok()?.extract().ok()?;
    let unlimited: Option<i64> = resource.getattr("RLIM_INFINITY").ok().and_then(|v| v.extract().ok());
    if soft <= 0 || Some(soft) == unlimited {
        return None;
    }
    Some(soft as u64)
}

/// The most files the routing pass holds open at once (bucket writers and one
/// shard reader per group): `MAX_BUCKET_WRITERS`, or the soft open-file limit
/// less `OPEN_FILE_HEADROOM` when that is lower, but never below
/// `MIN_ROUTING_FILES`. Without a usable limit, `MAX_BUCKET_WRITERS`.
fn routing_file_cap(soft_limit: Option<u64>) -> usize {
    match soft_limit {
        None => MAX_BUCKET_WRITERS,
        Some(n) => n
            .saturating_sub(OPEN_FILE_HEADROOM as u64)
            .clamp(MIN_ROUTING_FILES as u64, MAX_BUCKET_WRITERS as u64) as usize,
    }
}

/// Shard groups the routing pass reads in parallel, each with its own `k`
/// bucket writers and one shard reader: one per thread, but few enough that
/// `groups × (k + 1)` stays within `cap` (`k < cap`), so `groups × k` does too
/// (the 3D spill's `n_groups`, `streaming.rs`, with the readers counted).
fn bucket_writer_groups(threads: usize, k: usize, cap: usize) -> usize {
    threads.max(1).min((cap / (k + 1)).max(1))
}

/// The bucket of tile (z, x, y) among `k`. A fixed hash of the key, the same in
/// every process, on every platform and with every toolchain: SplitMix64
/// (Steele, Lea and Flood, 2014; constants fixed, u64 wrapping arithmetic) over
/// (x, y), mixed with z, then again. Not std's `DefaultHasher`, whose algorithm
/// may change between releases, nor a seeded `RandomState`.
fn tile_bucket(z: u32, x: u32, y: u32, k: usize) -> usize {
    fn splitmix64(v: u64) -> u64 {
        let mut v = v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    }
    let h = splitmix64(splitmix64(((x as u64) << 32) | y as u64) ^ z as u64);
    (h % k.max(1) as u64) as usize
}

/// Removes a folder when dropped (errors ignored): at the end of a call, on an
/// error and during a panic.
struct RemoveDirOnDrop(PathBuf);

impl Drop for RemoveDirOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One streaming pass over the shard files in `frag_dir` (`*.mf2d`, so not the
/// `buckets` folder) that writes each fragment, unchanged, to bucket
/// `tile_bucket(its tile, k)` in `bucket_dir`: every bucket then holds whole
/// tiles. As the 3D `redistribute_fragments_to_buckets`: the sorted shard
/// files are split into `bucket_writer_groups` runs read in parallel, each
/// with its own lazily opened bucket writers (`g{group}_b{bucket}.mf2d`) and
/// one shard reader, so no more than `file_cap` files are open at once
/// (`k < file_cap`). Returns each bucket's files, in group order (an empty
/// bucket has none), and the number of groups.
fn route_fragments_to_buckets(
    frag_dir: &Path,
    bucket_dir: &Path,
    k: usize,
    file_cap: usize,
) -> std::io::Result<(Vec<Vec<PathBuf>>, usize)> {
    let mut shard_paths: Vec<PathBuf> = std::fs::read_dir(frag_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |ext| ext == "mf2d"))
        .collect();
    shard_paths.sort();
    std::fs::create_dir_all(bucket_dir)?;

    let mut buckets: Vec<Vec<PathBuf>> = vec![Vec::new(); k];
    if shard_paths.is_empty() {
        return Ok((buckets, 0));
    }
    let n_groups = bucket_writer_groups(rayon::current_num_threads(), k, file_cap);
    let chunk_size = shard_paths.len().div_ceil(n_groups).max(1);
    let groups: Vec<&[PathBuf]> = shard_paths.chunks(chunk_size).collect();

    let written: Vec<Vec<(usize, PathBuf)>> = groups
        .par_iter()
        .enumerate()
        .map(|(g, shards)| -> std::io::Result<Vec<(usize, PathBuf)>> {
            let mut writers: Vec<Option<(PathBuf, Fragment2DWriter)>> = (0..k).map(|_| None).collect();
            for shard in shards.iter() {
                let mut reader = Fragment2DReader::new(shard)?;
                while let Some(frag) = reader.read_next()? {
                    let b = tile_bucket(frag.tile_z, frag.tile_x, frag.tile_y, k);
                    if writers[b].is_none() {
                        let path = bucket_dir.join(format!("g{:04}_b{:04}.mf2d", g, b));
                        let writer = Fragment2DWriter::new(&path)?;
                        writers[b] = Some((path, writer));
                    }
                    if let Some((_, w)) = writers[b].as_mut() {
                        w.write(&frag)?;
                    }
                }
            }
            // Finish every file here, so a failed flush is an error, not lost.
            let mut files = Vec::new();
            for (b, slot) in writers.into_iter().enumerate() {
                if let Some((path, mut w)) = slot {
                    w.flush()?;
                    files.push((b, path));
                }
            }
            Ok(files)
        })
        .collect::<std::io::Result<Vec<_>>>()?;

    for files in written {
        for (b, path) in files {
            buckets[b].push(path);
        }
    }
    Ok((buckets, groups.len()))
}

// ---------------------------------------------------------------------------
// PBF generation (pure Rust, parallel)
// ---------------------------------------------------------------------------

fn generate_pbf_tiles(
    tiles: &[((u32, u32, u32), Vec<Fragment2D>)],
    output_dir: &str,
    _world_bounds: &(f64, f64, f64, f64),
    max_zoom: u32,
    extent: u32,
    simplify: bool,
    layer_name: &str,
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    records: &[PointRecord],
    tag_min_zoom: &HashMap<String, u32>,
    per_zoom_tolerances: Option<&[f64]>,
    min_verts: usize,
) -> Result<u32, String> {
    let tile_count = std::sync::atomic::AtomicU32::new(0);

    tiles.par_iter().try_for_each(|((tz, tx, ty), frags)| -> Result<(), String> {
        let tz = *tz;
        let tx = *tx;
        let ty = *ty;
        let do_simplify = simplify && tz < max_zoom;

        let mut mvt_features: Vec<encoder_mvt::MvtFeature> = Vec::new();

        // Features in `frag2d_cmp` order, not the order the fragments were
        // read in, so the tile's bytes do not depend on threads or buckets.
        let mut frags: Vec<&Fragment2D> = frags.iter().collect();
        frags.sort_by(|a, b| frag2d_cmp(a, b));

        for frag in frags {
            let n_verts = frag.xy.len() / 2;
            if n_verts == 0 {
                continue;
            }

            // Widen f32 → f64 for simplify + MVT encoding
            let xy_f64: Vec<f64> = frag.xy.iter().map(|&v| v as f64).collect();

            // Optionally simplify at coarse zoom levels
            let (work_xy, work_rl) = if do_simplify && frag.geom_type == POLYGON && per_zoom_tolerances.is_some() && !frag.ring_lengths.is_empty() {
                let eps = per_zoom_tolerances
                    .and_then(|t| t.get(tz as usize).copied())
                    .unwrap_or_else(|| simplify2d::compute_tolerance(tz, max_zoom));
                if eps > 0.0 {
                    simplify2d::simplify_polygon_rings(&xy_f64, &frag.ring_lengths, eps, min_verts)
                } else {
                    (xy_f64, frag.ring_lengths.to_vec())
                }
            } else if do_simplify && frag.geom_type == LINESTRING {
                let eps = simplify2d::compute_tolerance(tz, max_zoom);
                if eps > 0.0 {
                    let simplified = simplify2d::douglas_peucker(&xy_f64, eps);
                    (simplified, vec![])
                } else {
                    (xy_f64, vec![])
                }
            } else {
                (xy_f64, frag.ring_lengths.to_vec())
            };

            let work_n = work_xy.len() / 2;
            if work_n == 0 {
                continue;
            }

            // Build MVT geometry commands from normalized coords
            let cmds = encoder_mvt::encode_geometry_commands(
                frag.geom_type, &work_xy, &work_rl,
                tz, tx, ty, extent,
            );

            if cmds.is_empty() {
                continue;
            }

            // Collect tags for this feature. LOD gate (Path B): drop tags whose
            // tag_min_zoom exceeds this tile's zoom (e.g. per-cell expression on
            // coarse tiles), so heavy tags ride only the fine tiles.
            let mut tags = resolve_tags(tags_registry, records, frag.feature_id, frag.attr, frag.ints.slots()).into_owned();
            if !tag_min_zoom.is_empty() {
                tags.retain(|(k, _)| tag_min_zoom.get(k).map_or(true, |&mz| tz >= mz));
            }

            mvt_features.push(encoder_mvt::MvtFeature {
                id: frag.feature_id,
                geom_type: frag.geom_type,
                geometry_commands: cmds,
                tags,
            });
        }

        if mvt_features.is_empty() {
            return Ok(());
        }

        // Encode the tile
        let tile_bytes = encoder_mvt::encode_mvt_tile(&mvt_features, layer_name, extent);

        // Write to file: {output_dir}/{z}/{x}/{y}.pbf
        let tile_dir = std::path::Path::new(output_dir)
            .join(tz.to_string())
            .join(tx.to_string());
        std::fs::create_dir_all(&tile_dir)
            .map_err(|e| format!("Failed to create dir {}: {}", tile_dir.display(), e))?;

        let tile_path = tile_dir.join(format!("{}.pbf", ty));
        std::fs::write(&tile_path, &tile_bytes)
            .map_err(|e| format!("Failed to write {}: {}", tile_path.display(), e))?;

        tile_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    })?;

    Ok(tile_count.load(std::sync::atomic::Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Extract features from a GeoJSON value (supports Feature, FeatureCollection, and bare Geometry).
fn extract_geojson_features(parsed: &serde_json::Value) -> Vec<(String, serde_json::Value, serde_json::Value)> {
    let mut features = Vec::new();

    let geojson_type = parsed.get("type").and_then(|v| v.as_str()).unwrap_or("");

    match geojson_type {
        "FeatureCollection" => {
            if let Some(feats) = parsed.get("features").and_then(|v| v.as_array()) {
                for feat in feats {
                    let props = feat.get("properties").cloned().unwrap_or(serde_json::Value::Null);
                    if let Some(geom) = feat.get("geometry") {
                        let gt = geom.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        let coords = geom.get("coordinates").cloned().unwrap_or(serde_json::Value::Null);
                        if !gt.is_empty() {
                            features.push((gt.to_string(), coords, props));
                        }
                    }
                }
            }
        }
        "Feature" => {
            let props = parsed.get("properties").cloned().unwrap_or(serde_json::Value::Null);
            if let Some(geom) = parsed.get("geometry") {
                let gt = geom.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let coords = geom.get("coordinates").cloned().unwrap_or(serde_json::Value::Null);
                if !gt.is_empty() {
                    features.push((gt.to_string(), coords, props));
                }
            }
        }
        _ => {
            // Bare geometry
            let coords = parsed.get("coordinates").cloned().unwrap_or(serde_json::Value::Null);
            if !geojson_type.is_empty() && !coords.is_null() {
                features.push((geojson_type.to_string(), coords, serde_json::Value::Null));
            }
        }
    }

    features
}

/// Build the Python dict from ParquetRow2D slices.
fn build_python_dict(
    py: Python<'_>,
    rows: &[ParquetRow2D],
    tags_registry: &HashMap<FeatureId, Vec<(String, TagValue)>>,
    records: &[PointRecord],
) -> PyResult<PyObject> {
    let n = rows.len();

    let zoom_list = PyList::empty(py);
    let tx_list = PyList::empty(py);
    let ty_list = PyList::empty(py);
    let fid_list = PyList::empty(py);
    let gt_list = PyList::empty(py);
    let pos_list = PyList::empty(py);
    let idx_list = PyList::empty(py);
    let rl_list = PyList::empty(py);
    let tags_list = PyList::empty(py);

    for row in rows {
        zoom_list.append(row.zoom)?;
        tx_list.append(row.tile_x)?;
        ty_list.append(row.tile_y)?;
        fid_list.append(row.feature_id)?;
        gt_list.append(row.geom_type)?;
        pos_list.append(pyo3::types::PyBytes::new(py, &row.positions))?;
        idx_list.append(pyo3::types::PyBytes::new(py, &row.indices))?;

        // Ring lengths as Python list
        let rl_py = PyList::empty(py);
        for &rl in &row.ring_lengths {
            rl_py.append(rl)?;
        }
        rl_list.append(rl_py)?;

        // Tags
        let tag_pairs = PyList::empty(py);
        for (k, v) in resolve_tags(tags_registry, records, row.feature_id, row.attr, row.ints.slots()).iter() {
            let vs = match v {
                TagValue::Str(s) => s.clone(),
                TagValue::Int(i) => i.to_string(),
                TagValue::Float(f) => f.to_string(),
                TagValue::Bool(b) => b.to_string(),
            };
            tag_pairs.append((k.as_str(), vs.as_str()))?;
        }
        tags_list.append(tag_pairs)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("zoom", zoom_list)?;
    dict.set_item("tile_x", tx_list)?;
    dict.set_item("tile_y", ty_list)?;
    dict.set_item("feature_id", fid_list)?;
    dict.set_item("geom_type", gt_list)?;
    dict.set_item("positions", pos_list)?;
    dict.set_item("indices", idx_list)?;
    dict.set_item("ring_lengths", rl_list)?;
    dict.set_item("tags", tags_list)?;
    dict.set_item("row_count", n)?;

    Ok(dict.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_geojson_point() {
        let coords = serde_json::json!([10.0, 20.0]);
        let results = parse_geojson_geometry("Point", &coords, 0.0, 0.0, 100.0, 100.0);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, POINT);
        assert!((results[0].0.xy[0] - 0.1).abs() < 1e-10);
        assert!((results[0].0.xy[1] - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_parse_geojson_linestring() {
        let coords = serde_json::json!([[0.0, 0.0], [50.0, 50.0], [100.0, 0.0]]);
        let results = parse_geojson_geometry("LineString", &coords, 0.0, 0.0, 100.0, 100.0);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, LINESTRING);
        assert_eq!(results[0].0.xy.len(), 6); // 3 vertices * 2
    }

    #[test]
    fn test_parse_geojson_polygon() {
        let coords = serde_json::json!([[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]]);
        let results = parse_geojson_geometry("Polygon", &coords, 0.0, 0.0, 100.0, 100.0);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, POLYGON);
        assert_eq!(results[0].0.ring_lengths.len(), 1);
        assert_eq!(results[0].0.ring_lengths[0], 4);
    }

    #[test]
    fn test_extract_geojson_feature_collection() {
        let json = serde_json::json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [1.0, 2.0]},
                    "properties": {"name": "test"}
                }
            ]
        });
        let features = extract_geojson_features(&json);
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].0, "Point");
    }

    fn point_record(fid_start: FeatureId, fid_end: FeatureId, layer: &str, prop: &str, dict: &[&str]) -> PointRecord {
        PointRecord {
            fid_start,
            fid_end,
            layer_type: layer.to_string(),
            prop_name: prop.to_string(),
            dict: dict.iter().map(|s| s.to_string()).collect(),
            int_names: vec![],
        }
    }

    /// Tags as (key, text) pairs in their order; every value must be a string,
    /// which is what the point path has always stored.
    fn str_pairs(tags: &[(String, TagValue)]) -> Vec<(String, String)> {
        tags.iter()
            .map(|(k, v)| match v {
                TagValue::Str(s) => (k.clone(), s.clone()),
                other => panic!("tag {} is not a string: {:?}", k, other),
            })
            .collect()
    }

    fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn resolve_prefers_registry_then_record() {
        let records = vec![point_record(10, 20, "transcripts", "gene_name", &["g0", "g1"])];
        let mut registry: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        registry.insert(5, vec![
            ("layer_type".to_string(), TagValue::Str("cells".to_string())),
            ("cell_id".to_string(), TagValue::Str("cell-00001".to_string())),
        ]);
        // an entry inside the record's range: the registry still wins
        registry.insert(12, vec![("layer_type".to_string(), TagValue::Str("from-registry".to_string()))]);

        // registry hit
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 5, NO_ATTR, &[])),
            pairs(&[("layer_type", "cells"), ("cell_id", "cell-00001")])
        );
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 12, 1, &[])),
            pairs(&[("layer_type", "from-registry")])
        );
        // record hit with a value: layer_type first, then the property
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 11, 1, &[])),
            pairs(&[("layer_type", "transcripts"), ("gene_name", "g1")])
        );
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 13, 0, &[])),
            pairs(&[("layer_type", "transcripts"), ("gene_name", "g0")])
        );
        // NO_ATTR -> layer_type only
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 14, NO_ATTR, &[])),
            pairs(&[("layer_type", "transcripts")])
        );
        // no hit -> empty
        assert!(resolve_tags(&registry, &records, 4, NO_ATTR, &[]).is_empty());
        assert!(resolve_tags(&registry, &records, 20, 0, &[]).is_empty());
        assert!(resolve_tags(&registry, &[], 11, 0, &[]).is_empty());
    }

    #[test]
    fn resolve_picks_the_record_that_holds_the_id() {
        // two calls with overlapping values in different orders, ids 4..6 between
        // them belonging to something else (not in this registry)
        let records = vec![
            point_record(0, 4, "transcripts", "gene_name", &["x", "y"]),
            point_record(6, 9, "spots", "marker", &["y", "x"]),
        ];
        let registry: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        let at = |fid: FeatureId, attr: u32| str_pairs(&resolve_tags(&registry, &records, fid, attr, &[]));

        // both edges of the first range
        assert_eq!(at(0, 0), pairs(&[("layer_type", "transcripts"), ("gene_name", "x")]));
        assert_eq!(at(3, 1), pairs(&[("layer_type", "transcripts"), ("gene_name", "y")]));
        // the gap and the first range's (exclusive) end
        assert!(at(4, 0).is_empty());
        assert!(at(5, 0).is_empty());
        // both edges of the second range: its own dictionary and property name
        assert_eq!(at(6, 0), pairs(&[("layer_type", "spots"), ("marker", "y")]));
        assert_eq!(at(8, 1), pairs(&[("layer_type", "spots"), ("marker", "x")]));
        // past the last range
        assert!(at(9, 0).is_empty());
        assert!(at(FeatureId::from(u32::MAX), NO_ATTR).is_empty());
        assert!(at(MAX_FEATURE_ID, NO_ATTR).is_empty());
    }

    #[test]
    fn resolve_finds_ids_on_both_sides_of_2_to_the_32() {
        const B: FeatureId = 1 << 32;
        // a call whose ids start below 2^32 and end above it, then a later one
        let records = vec![
            point_record(B - 4, B + 4, "transcripts", "gene_name", &["g0", "g1"]),
            point_record(B + 10, B + 12, "spots", "marker", &["m0"]),
        ];
        let mut registry: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        registry.insert(B + 6, vec![("cell_id".to_string(), TagValue::Str("c6".to_string()))]);
        // the same low 32 bits as B - 2, an id of the first record
        registry.insert(2 * B - 2, vec![("cell_id".to_string(), TagValue::Str("far".to_string()))]);
        let at = |fid: FeatureId, attr: u32| str_pairs(&resolve_tags(&registry, &records, fid, attr, &[]));

        // both edges of the range, and both sides of 2^32
        assert_eq!(at(B - 4, 0), pairs(&[("layer_type", "transcripts"), ("gene_name", "g0")]));
        assert_eq!(at(B - 1, 1), pairs(&[("layer_type", "transcripts"), ("gene_name", "g1")]));
        assert_eq!(at(B, 0), pairs(&[("layer_type", "transcripts"), ("gene_name", "g0")]));
        assert_eq!(at(B + 3, NO_ATTR), pairs(&[("layer_type", "transcripts")]));
        // before the range, at its (exclusive) end, and in the gap
        assert!(at(B - 5, 0).is_empty());
        assert!(at(B + 4, 0).is_empty());
        assert!(at(B + 9, 0).is_empty());
        // the ids of the range less 2^32 are not in it
        assert!(at(0, 0).is_empty());
        assert!(at(3, 0).is_empty());
        // the later record
        assert_eq!(at(B + 11, 0), pairs(&[("layer_type", "spots"), ("marker", "m0")]));
        assert!(at(B + 12, 0).is_empty());
        // registry keys above 2^32, each found by its whole value only
        assert_eq!(at(B + 6, NO_ATTR), pairs(&[("cell_id", "c6")]));
        assert_eq!(at(2 * B - 2, NO_ATTR), pairs(&[("cell_id", "far")]));
        assert!(at(6, NO_ATTR).is_empty());
        assert_eq!(at(B - 2, 0), pairs(&[("layer_type", "transcripts"), ("gene_name", "g0")]));
    }

    #[test]
    fn resolve_skips_an_empty_range() {
        // ingest leaves no record for a call without points; if one were there,
        // an empty range must not capture the next call's first id
        let records = vec![
            point_record(0, 4, "a", "p", &["v0"]),
            point_record(4, 4, "empty", "q", &[]),
            point_record(4, 7, "b", "r", &["w0"]),
        ];
        let registry: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 4, 0, &[])),
            pairs(&[("layer_type", "b"), ("r", "w0")])
        );
        assert_eq!(
            str_pairs(&resolve_tags(&registry, &records, 3, 0, &[])),
            pairs(&[("layer_type", "a"), ("p", "v0")])
        );
    }

    #[test]
    fn resolve_lends_registry_tags_and_builds_point_tags() {
        let records = vec![point_record(10, 20, "transcripts", "gene_name", &["g0"])];
        let mut registry: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        registry.insert(5, vec![("layer_type".to_string(), TagValue::Str("cells".to_string()))]);

        // a registry hit lends the entry itself: no copy
        match resolve_tags(&registry, &records, 5, NO_ATTR, &[]) {
            Cow::Borrowed(tags) => assert!(std::ptr::eq(tags, registry[&5].as_slice())),
            Cow::Owned(_) => panic!("a registry hit must be borrowed"),
        }
        // a point record hit is built
        assert!(matches!(resolve_tags(&registry, &records, 11, 0, &[]), Cow::Owned(_)));
        assert!(matches!(resolve_tags(&registry, &records, 11, NO_ATTR, &[]), Cow::Owned(_)));
        // no hit: an empty borrowed slice, nothing allocated
        assert!(matches!(resolve_tags(&registry, &records, 30, 0, &[]), Cow::Borrowed(t) if t.is_empty()));
    }

    #[test]
    fn resolve_adds_the_int_tags_a_point_holds_after_its_property() {
        let registry: HashMap<FeatureId, Vec<(String, TagValue)>> = HashMap::new();
        let mut with_ints = point_record(10, 20, "spots", "gene", &["GENE_A"]);
        with_ints.int_names = vec!["z".to_string(), "qv".to_string()];
        let records = vec![with_ints, point_record(20, 30, "spots", "gene", &["GENE_B"])];
        // each pair with its value's kind: an int tag is an integer, not text
        let at = |fid: FeatureId, attr: u32, ints: &[Option<i64>]| -> Vec<(String, String)> {
            resolve_tags(&registry, &records, fid, attr, ints)
                .iter()
                .map(|(k, v)| (k.clone(), match v {
                    TagValue::Str(s) => format!("str {}", s),
                    TagValue::Int(i) => format!("int {}", i),
                    other => panic!("unexpected {:?}", other),
                }))
                .collect()
        };
        assert_eq!(
            at(12, 0, &[Some(123), Some(-4)]),
            pairs(&[("layer_type", "str spots"), ("gene", "str GENE_A"), ("z", "int 123"), ("qv", "int -4")])
        );
        // a missing value has no pair; nor has a missing property
        assert_eq!(at(12, NO_ATTR, &[None, Some(7)]), pairs(&[("layer_type", "str spots"), ("qv", "int 7")]));
        assert_eq!(at(12, 0, &[None, None]), pairs(&[("layer_type", "str spots"), ("gene", "str GENE_A")]));
        // a point of a call without int tags
        assert_eq!(at(25, 0, &[]), pairs(&[("layer_type", "str spots"), ("gene", "str GENE_B")]));
    }

    #[test]
    fn quantize_rounds_half_away_from_zero_within_i64() {
        assert_eq!(quantize(1.25, 0.5), Some(3)); // 2.5
        assert_eq!(quantize(-1.25, 0.5), Some(-3)); // -2.5
        assert_eq!(quantize(0.75, 0.5), Some(2)); // 1.5
        assert_eq!(quantize(-0.75, 0.5), Some(-2));
        assert_eq!(quantize(12.3, 0.1), Some(123));
        assert_eq!(quantize(-0.4, 0.1), Some(-4));
        assert_eq!(quantize(-0.2, 1.0), Some(0));
        assert_eq!(quantize(-(2f64.powi(63)), 1.0), Some(i64::MIN));
        assert_eq!(quantize(2f64.powi(63), 1.0), None);
        assert_eq!(quantize(1e300, 1e-300), None); // the quotient is infinite
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(quantize(v, 1.0), None);
        }
    }

    #[test]
    fn generate_paths_do_not_clone_the_registry() {
        // Needles are built at run time so this test does not match itself.
        let src = include_str!("streaming2d.rs");
        for field in ["tags_registry", "tags_reg"] {
            let needle = format!("{}{}", field, ".clone()");
            assert!(!src.contains(&needle), "registry cloned via {}", needle);
        }
    }

    #[test]
    fn bucket_count_is_one_under_the_budget_and_capped() {
        assert_eq!(bucket_count(1000, 4000), 1);
        assert_eq!(bucket_count(10_000, 4000), 5);
        assert_eq!(bucket_count(u64::MAX, 4000), MAX_BUCKET_WRITERS);
        assert_eq!(MAX_BUCKET_WRITERS, 512);
        // the ceiling: a whole number of budgets, then one byte past it
        assert_eq!(bucket_count(2000, 4000), 1);
        assert_eq!(bucket_count(2001, 4000), 2);
        // just under the cap, and past it
        assert_eq!(bucket_count(511 * 2000, 4000), 511);
        assert_eq!(bucket_count(513 * 2000, 4000), MAX_BUCKET_WRITERS);
        // nothing ingested; a zero budget counts as one byte, never a division by zero
        assert_eq!(bucket_count(0, 4000), 1);
        assert_eq!(bucket_count(0, 0), 1);
        assert_eq!(bucket_count(100, 0), 200);
    }

    #[test]
    fn bucket_writer_groups_stay_within_the_cap() {
        for cap in [MIN_ROUTING_FILES, 64, 192, MAX_BUCKET_WRITERS] {
            for threads in [1usize, 2, 7, 64, 1000] {
                // K is at most cap - 1: one group's writers and its reader fit
                for k in 1..cap {
                    let groups = bucket_writer_groups(threads, k, cap);
                    assert!(groups >= 1 && groups <= threads, "cap {} threads {} k {}", cap, threads, k);
                    // writers and one shard reader per group
                    assert!(groups * (k + 1) <= cap, "cap {} threads {} k {}: {} groups", cap, threads, k, groups);
                }
            }
        }
        // the cap is spent on groups when K is small
        assert_eq!(bucket_writer_groups(64, 7, 512), 64);
        assert_eq!(bucket_writer_groups(1000, 7, 512), 64);
        assert_eq!(bucket_writer_groups(64, 17, 64), 3);
        assert_eq!(bucket_writer_groups(16, MAX_BUCKET_WRITERS - 1, MAX_BUCKET_WRITERS), 1);
        assert_eq!(bucket_writer_groups(0, 4, 512), 1);
    }

    #[test]
    fn routing_file_cap_follows_the_soft_limit() {
        // no usable limit, or one far above the fixed cap: the fixed cap
        assert_eq!(routing_file_cap(None), MAX_BUCKET_WRITERS);
        assert_eq!(routing_file_cap(Some(1_048_576)), MAX_BUCKET_WRITERS);
        assert_eq!(routing_file_cap(Some(u64::MAX)), MAX_BUCKET_WRITERS);
        assert_eq!(routing_file_cap(Some((MAX_BUCKET_WRITERS + OPEN_FILE_HEADROOM) as u64)), MAX_BUCKET_WRITERS);
        // a lower limit, less the headroom for the rest of the process
        assert_eq!(OPEN_FILE_HEADROOM, 64);
        assert_eq!(routing_file_cap(Some(256)), 192);
        assert_eq!(routing_file_cap(Some(128)), 64);
        // a very low limit still gives a working cap
        assert_eq!(MIN_ROUTING_FILES, 16);
        assert_eq!(routing_file_cap(Some(70)), MIN_ROUTING_FILES);
        assert_eq!(routing_file_cap(Some(1)), MIN_ROUTING_FILES);
    }

    #[test]
    fn shard_chunks_stay_within_the_budget() {
        let sizes = [0usize, 40, 50, 30, 250, 10, 100, 100];
        let paths: Vec<PathBuf> = (0..sizes.len()).map(|i| PathBuf::from(format!("shard_{:03}.mf2d", i))).collect();
        let bytes_of = |p: &Path| sizes[paths.iter().position(|q| q == p).unwrap()];
        let index = |chunks: &[Vec<PathBuf>]| -> Vec<Vec<usize>> {
            chunks.iter()
                .map(|c| c.iter().map(|p| paths.iter().position(|q| q == p).unwrap()).collect())
                .collect()
        };

        // a chunk holds a third of the budget in estimate at most
        assert_eq!(PARQUET_RESIDENT_FACTOR, 3.0);
        let chunks = shard_chunks(&paths, bytes_of, 300);
        // every shard once, in the given order
        assert_eq!(chunks.concat(), paths);
        // whole shards up to 100 bytes and no further; the 250-byte shard is
        // the one chunk over it, alone
        assert_eq!(index(&chunks), vec![vec![0, 1, 2], vec![3], vec![4], vec![5], vec![6], vec![7]]);
        for c in &chunks {
            let est: usize = c.iter().map(|p| bytes_of(p)).sum();
            assert!(3 * est <= 300 || c.len() == 1, "{:?}: {} bytes", c, est);
        }
        // one byte less and the 90 bytes of shards 0-2 no longer fit together
        assert_eq!(index(&shard_chunks(&paths, bytes_of, 269))[..2], [vec![0, 1], vec![2, 3]]);

        // a layer whose estimate times three is within the budget is one
        // chunk, also when it fills it exactly; the layer's own estimate is not
        let layer: usize = sizes.iter().sum();
        assert_eq!(shard_chunks(&paths, bytes_of, 3 * layer).len(), 1);
        assert_eq!(shard_chunks(&paths, bytes_of, usize::MAX).len(), 1);
        assert_eq!(shard_chunks(&paths, bytes_of, 3 * layer - 1).len(), 2);
        assert!(shard_chunks(&paths, bytes_of, layer).len() > 2);
        // a budget below every shard: one shard per chunk
        assert_eq!(index(&shard_chunks(&paths, bytes_of, 1)), (0..8).map(|i| vec![i]).collect::<Vec<_>>());
        // no shards, no chunks
        assert!(shard_chunks(&[], bytes_of, 100).is_empty());
    }

    #[test]
    fn frag_dirs_are_new_folders_with_a_nonce() {
        let base = std::env::temp_dir().join(format!("test_frag2d_dirs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        // the base is made when missing; each call gives a folder of its own
        let a = create_frag_dir(&base, 7).unwrap();
        let b = create_frag_dir(&base, 7).unwrap();
        assert!(a.is_dir() && b.is_dir() && a != b);
        let prefix = format!("microjson_frags2d_{}_7_", std::process::id());
        for d in [&a, &b] {
            let name = d.file_name().unwrap().to_str().unwrap();
            let nonce = name.strip_prefix(&prefix).unwrap_or_else(|| panic!("{}", name));
            assert!(nonce.len() == 16 && nonce.chars().all(|c| c.is_ascii_hexdigit()), "{}", name);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tile_bucket_is_stable() {
        // fixed values: a changed hash (or a seeded one) fails here
        assert_eq!(tile_bucket(0, 0, 0, 7), 2);
        assert_eq!(tile_bucket(4, 3, 9, 7), 4);
        assert_eq!(tile_bucket(16, 40000, 51234, 7), 5);

        // in range, all in one bucket when there is one, and spread over all of them
        let mut per_bucket = [0usize; 7];
        for z in 0..=4u32 {
            for x in 0..(1u32 << z) {
                for y in 0..(1u32 << z) {
                    let b = tile_bucket(z, x, y, 7);
                    assert!(b < 7);
                    assert_eq!(tile_bucket(z, x, y, 1), 0);
                    per_bucket[b] += 1;
                }
            }
        }
        // the 341 tiles of zooms 0-4: each bucket gets at least half its share
        assert_eq!(per_bucket.iter().sum::<usize>(), 341);
        assert!(per_bucket.iter().all(|&n| n >= 341 / 7 / 2), "{:?}", per_bucket);
    }

    fn clip_point(x: f64, y: f64, min_zoom: u32, max_zoom: u32, buffer: f64) -> Vec<((u32, u32, u32), ClipFeature2D)> {
        let cf = ClipFeature2D {
            xy: vec![x, y],
            ring_lengths: vec![],
            geom_type: POINT,
            bbox: BBox2D { min_x: x, min_y: y, max_x: x, max_y: y },
        };
        clip2d::quadtree_clip(&cf, min_zoom, max_zoom, buffer)
    }

    #[test]
    fn a_point_is_stored_when_it_has_a_fragment_at_max_zoom() {
        for min_zoom in [0, 1, 2] {
            // inside, and on both far edges of the bounds
            for (x, y) in [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)] {
                assert!(has_fragment_at(&clip_point(x, y, min_zoom, 2, 0.0), 2), "{} {}", x, y);
            }
            // outside, within and beyond a buffer of 2/256 of a tile (1/512 at zoom 2)
            let b = 2.0 / 256.0;
            assert!(has_fragment_at(&clip_point(-1.9 / 1024.0, 0.5, min_zoom, 2, b), 2));
            assert!(!has_fragment_at(&clip_point(-2.1 / 1024.0, 0.5, min_zoom, 2, b), 2));
            assert!(!has_fragment_at(&clip_point(-0.5 / 1024.0, 0.5, min_zoom, 2, 0.0), 2));
            // a coordinate that is not finite
            for (x, y) in [(f64::NAN, 0.5), (0.5, f64::NAN), (f64::INFINITY, 0.5), (0.5, f64::NEG_INFINITY)] {
                assert!(!has_fragment_at(&clip_point(x, y, min_zoom, 2, 0.0), 2), "{} {}", x, y);
            }
        }
        // the root tile is not clipped: an outside point keeps a zoom-0 fragment at
        // min_zoom 0, which does not make it stored at a deeper max_zoom
        let outside = clip_point(-0.5, 0.5, 0, 2, 0.0);
        assert!(has_fragment_at(&outside, 0));
        assert!(!has_fragment_at(&outside, 2));
    }

    #[test]
    fn the_dropped_line_with_and_without_a_layer() {
        let tail = "features are in no tile at zoom 2 (outside the bounds by more than the tile \
                    buffer, a coordinate that is not finite, or no coordinates); they keep their ids \
                    and are not stored";
        assert_eq!(
            dropped_line(Some("pts"), 8, 10, 2),
            format!("[ingest] WARNING: layer 'pts': 8 of 10 {}", tail)
        );
        assert_eq!(dropped_line(None, 1, 3, 2), format!("[ingest] WARNING: 1 of 3 {}", tail));
    }
}
