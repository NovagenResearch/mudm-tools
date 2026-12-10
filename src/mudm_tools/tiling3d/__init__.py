"""3D vector tile generation and reading for MuDM.

Provides octree-based spatial indexing, 3D protobuf encoding,
and a full pipeline from MuDM features to 3D vector tiles.
"""

from .generator3d import TileGenerator3D
from .octree import OctreeConfig
from .ome_zarr import (
    OME_ZARR_MEDIA_TYPE,
    describe_ome_zarr,
    read_ome_zarr_level,
    write_ome_zarr_volume,
)
from .parquet_prime import deprime_parquet, prime_parquet, repartition_parquet
from .parquet_reader import read_parquet
from .parquet_writer import generate_parquet
from .reader3d import TileReader3D
from .tilejson3d import TileModel3D
from .volume_tiles import (
    BRICKS_MEDIA_TYPE,
    SHARD_ENTRY,
    SHARD_HEADER,
    SHARD_MAGIC,
    SHARD_MEDIA_TYPE,
    SHARD_VERSION,
    level_matrix,
    pack_volume,
    read_shard,
    read_volume_level,
    unpack_volume,
    volume_matrix,
    write_volume_tiles,
)

# Rust acceleration is always available (built via maturin)
RUST_AVAILABLE = True

try:
    from mudm_tools._rs import parse_obj  # noqa: F401
except ImportError:
    RUST_AVAILABLE = False

__all__ = [
    "TileGenerator3D",
    "OctreeConfig",
    "TileReader3D",
    "TileModel3D",
    "RUST_AVAILABLE",
    "generate_parquet",
    "read_parquet",
    "prime_parquet",
    "deprime_parquet",
    "repartition_parquet",
    "OME_ZARR_MEDIA_TYPE",
    "write_ome_zarr_volume",
    "read_ome_zarr_level",
    "describe_ome_zarr",
    "write_volume_tiles",
    "read_volume_level",
    "volume_matrix",
    "level_matrix",
    "BRICKS_MEDIA_TYPE",
    "SHARD_MEDIA_TYPE",
    "SHARD_MAGIC",
    "SHARD_VERSION",
    "SHARD_HEADER",
    "SHARD_ENTRY",
    "read_shard",
    "pack_volume",
    "unpack_volume",
]
