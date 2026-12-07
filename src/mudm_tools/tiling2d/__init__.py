"""2D vector tile generation and reading for MuDM.

Provides quadtree-based spatial indexing and a full pipeline from
GeoJSON features to tiled Parquet output for ML training.
"""

from .ome_zarr_image import (
    describe_ome_zarr_image,
    link_ome_zarr_image,
    open_ome_tiff,
    open_zarr_image,
    read_ome_zarr_region,
    write_ome_zarr_image,
)
from .parquet_prime import deprime_parquet, prime_parquet, repartition_parquet
from .parquet_reader import read_parquet
from .parquet_writer import generate_parquet
from .pbf_reader import read_pbf
from .pbf_writer import generate_pbf
from .pmtiles_archive import (
    PMTILES_MEDIA_TYPE,
    TILE_TYPES,
    archive_header,
    pack_dataset,
    read_archive_tile,
    unpack_dataset,
    write_archive,
)

try:
    from mudm_tools._rs import CartesianProjector2D, StreamingTileGenerator2D  # noqa: F401

    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False

__all__ = [
    "RUST_AVAILABLE",
    "PMTILES_MEDIA_TYPE",
    "TILE_TYPES",
    "archive_header",
    "pack_dataset",
    "read_archive_tile",
    "unpack_dataset",
    "write_archive",
    "generate_parquet",
    "read_parquet",
    "generate_pbf",
    "read_pbf",
    "prime_parquet",
    "deprime_parquet",
    "repartition_parquet",
    "write_ome_zarr_image",
    "describe_ome_zarr_image",
    "link_ome_zarr_image",
    "read_ome_zarr_region",
    "open_zarr_image",
    "open_ome_tiff",
]
