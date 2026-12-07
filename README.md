# mudm-tools

[![Documentation](https://img.shields.io/badge/docs-mkdocs--material-526CFE)](https://novagenresearch.github.io/mudm-tools/)
[![Docs build](https://github.com/NovagenResearch/mudm-tools/actions/workflows/docs.yml/badge.svg)](https://github.com/NovagenResearch/mudm-tools/actions/workflows/docs.yml)

Processing pipelines, tiling engines, and format converters for [muDM](https://github.com/NovagenResearch/mudm) spatial data. Includes optional Rust acceleration via prebuilt wheels.

📖 **Documentation:** <https://novagenresearch.github.io/mudm-tools/>

## Install

```bash
pip install mudm-tools
```

On supported platforms (Linux x86_64, macOS x86_64/arm64, Windows x86_64), this automatically includes the Rust-accelerated tiling engine. On other platforms, a pure-Python fallback is used.

```python
import mudm_tools
print(mudm_tools.RUST_AVAILABLE)  # True with prebuilt wheel
```

## Features

- **2D tiling**: Rust-accelerated quadtree pipeline (StreamingTileGenerator2D) + legacy Python pipeline
- **3D tiling**: Octree-based mesh tiling with meshopt/Draco compression (StreamingTileGenerator)
- **Format converters**: Xenium spatial transcriptomics, OBJ meshes, GeoJSON
- **GeoParquet/Arrow**: Import and export via Apache Arrow
- **glTF/GLB export**: 3D mesh export with optional Draco compression
- **OME-Zarr volumes**: `write_ome_zarr_volume` writes a voxel volume as an OME-Zarr 0.5 store (sharded, with a mean pyramid), and the 3D viewer reads such stores beside its brick and shard layouts
- **OME-Zarr images (2D)**: `write_ome_zarr_image` writes a 2D image as an OME-Zarr 0.5 store (sharded, with a mean pyramid, the source's data type and every channel) beside the picture tiles, `link_ome_zarr_image` lists it in the descriptor, and `read_ome_zarr_region` reads stored values back (`pip install "mudm-tools[zarr]"`). The 2D viewer draws the store, with a window per channel, a switch between the store and the picture tiles, and the stored values under the cursor
- **Neuroglancer**: Precomputed format for browser-based 3D visualization
- **Single-file packaging**: `mudm-pack --2d [--keep-tree] [--stacks] <dataset dir>...` packs a 2D raster or vector tile tree into one PMTiles archive read by HTTP byte ranges, and `mudm-pack --2d --unpack <dataset dir>...` restores it; `mudm-pack --3d <dataset dir>...` turns a volume's brick files into one shard file per channel and level, read by HTTP byte ranges, and `mudm-pack --3d --unpack <dataset dir>...` restores the bricks
- **Multiple output formats**: PBF (MVT), 3D Tiles (GLB), tiled Parquet (ZSTD), Neuroglancer precomputed

## Quick start

```python
from mudm import MuDM  # core data model (separate package)
from mudm_tools._rs import StreamingTileGenerator2D  # Rust-accelerated
from mudm_tools.tiling2d import generate_pbf

gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=7, buffer=64/4096)
gen.add_geojson(open("data.json").read(), bounds)
generate_pbf(gen, "tiles/", bounds)
```

## License

MIT
