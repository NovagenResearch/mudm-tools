use pyo3::prelude::*;

mod types;
mod obj_parser;
mod projector;
mod clip;
mod simplify;
mod tile_transform;
mod encoder_pbf3;
mod feature_id;
mod fragment;
mod error_log;
mod encoder_glb;
mod tileset_json;
mod streaming;
mod morton;
mod encoder_draco;
mod encoder_meshopt;
mod codec_mmc;
mod ng_sharded;
mod types2d;
mod projector2d;
mod clip2d;
mod fragment2d;
mod simplify2d;
mod streaming2d;
mod encoder_mvt;
mod decoder_mvt;
mod gltf_decode;

/// The main Python module implemented in Rust.
#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Phase 2: OBJ parser
    m.add_function(wrap_pyfunction!(obj_parser::parse_obj, m)?)?;

    // Phase 3: Clipping
    m.add_function(wrap_pyfunction!(clip::clip_surface, m)?)?;
    m.add_function(wrap_pyfunction!(clip::clip_line, m)?)?;
    m.add_function(wrap_pyfunction!(clip::clip_points, m)?)?;

    // Phase 4: Tile transform + PBF3 encoder
    m.add_function(wrap_pyfunction!(tile_transform::transform_tile_3d, m)?)?;
    m.add_function(wrap_pyfunction!(encoder_pbf3::encode_tile_3d, m)?)?;
    m.add_function(wrap_pyfunction!(encoder_pbf3::build_indexed_mesh, m)?)?;

    // Phase 5: Projector + Simplification
    m.add_class::<projector::CartesianProjector3D>()?;
    m.add_function(wrap_pyfunction!(simplify::decimate_tin, m)?)?;

    // Phase 6: Streaming tile generator
    m.add_class::<streaming::StreamingTileGenerator>()?;
    m.add_function(wrap_pyfunction!(streaming::scan_obj_bounds, m)?)?;

    // Draco encoder
    m.add_function(wrap_pyfunction!(encoder_draco::draco_encode_mesh, m)?)?;
    // Test-only: direct NG (u32) Draco path for lossless round-trip tests.
    m.add_function(wrap_pyfunction!(encoder_draco::draco_encode_ng_u32, m)?)?;

    // MMC experimental mesh codec (encode f32 / encode NG u32 / decode)
    m.add_function(wrap_pyfunction!(codec_mmc::mmc_encode_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(codec_mmc::mmc_encode_ng_u32, m)?)?;
    m.add_function(wrap_pyfunction!(codec_mmc::mmc_decode, m)?)?;

    // 2D tiling pipeline
    m.add_class::<projector2d::CartesianProjector2D>()?;
    m.add_class::<streaming2d::StreamingTileGenerator2D>()?;

    // MVT PBF reader
    m.add_function(wrap_pyfunction!(decoder_mvt::read_pbf, m)?)?;

    // glTF decoder (head-to-head with pygltflib)
    m.add_function(wrap_pyfunction!(gltf_decode::decode_glb_buffer, m)?)?;

    Ok(())
}
