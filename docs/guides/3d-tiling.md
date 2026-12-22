# 3D Tiling

muDM represents 3D mesh data with dedicated geometry types and turns it into multi-resolution tile pyramids you can stream to a browser, an ML pipeline, or a Neuroglancer client. This guide covers the full 3D workflow: the 3D geometry types, the two independent tiling engines (the Rust `StreamingTileGenerator` and the pure-Python `TileGenerator3D`), every output format, and the bundled Three.js viewer.

!!! tip "Which engine should I use?"
    There are **two distinct 3D tiling implementations**, and they do **not** share code:

    - **`StreamingTileGenerator`** (Rust, `mudm_tools._rs`) — the disk-streaming, out-of-core path. Ingests OBJ or Parquet files plus world bounds, accumulates on-disk fragment shards, and emits 3D Tiles / PBF3 / Parquet / Neuroglancer. Built for very large datasets (thousands of meshes). Start here for most production work.
    - **`TileGenerator3D`** (pure Python, `mudm_tools.tiling3d`) — the in-memory path driven by a `MuDMFeatureCollection`. Simple `add_features()` → `generate()` → `write_metadata()` flow for moderate datasets. See [Pure-Python alternative: TileGenerator3D](#pure-python-alternative-tilegenerator3d).

    Both produce the same on-disk `{z}/{x}/{y}/{d}.*` tile layout and `tilejson3d.json` / `tileset.json` metadata, so they are interchangeable at the output level — they just take different inputs.

For installation and a first end-to-end run, see [Getting Started](../getting-started.md). For 2D vector tiling see [2D Tiling](2d-tiling.md).

## 3D geometry types

muDM extends GeoJSON with two 3D mesh geometry types based on ISO 19107. Both are accepted on ingest and emitted in tiled output (their integer GeomType codes are `PolyhedralSurface = 4` and `TIN = 5`).

### TIN (Triangulated Irregular Network)

A triangle mesh surface. Each face is a closed ring of exactly four positions (3 vertices + the repeated first vertex). This is the primary geometry type for tiled 3D mesh output.

```json
{
    "type": "Feature",
    "geometry": {
        "type": "TIN",
        "coordinates": [
            [[[0, 0, 0], [10, 0, 0], [5, 8, 3], [0, 0, 0]]],
            [[[10, 0, 0], [10, 8, 0], [5, 8, 3], [10, 0, 0]]],
            [[[0, 0, 0], [0, 8, 0], [5, 8, 3], [0, 0, 0]]]
        ]
    },
    "properties": {
        "featureClass": "neuron",
        "cellType": "pyramidal",
        "region": "CA1"
    }
}
```

### PolyhedralSurface

A closed surface mesh of polygonal faces (not limited to triangles). Each face follows the same structure as a Polygon ring.

```json
{
    "type": "Feature",
    "geometry": {
        "type": "PolyhedralSurface",
        "coordinates": [
            [[[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 0]]],
            [[[0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5], [0, 0, 5]]],
            [[[0, 0, 0], [10, 0, 0], [10, 0, 5], [0, 0, 5], [0, 0, 0]]],
            [[[0, 10, 0], [10, 10, 0], [10, 10, 5], [0, 10, 5], [0, 10, 0]]],
            [[[0, 0, 0], [0, 10, 0], [0, 10, 5], [0, 0, 5], [0, 0, 0]]],
            [[[10, 0, 0], [10, 10, 0], [10, 10, 5], [10, 0, 5], [10, 0, 0]]]
        ]
    },
    "properties": {
        "featureClass": "organelle"
    }
}
```

Both types also support a `tiles` field as an alternative to inline `coordinates`, referencing external tiled data (e.g. a 3D Tiles tileset).

## StreamingTileGenerator (Rust)

`StreamingTileGenerator` is a compiled Rust `#[pyclass]`. Accumulate features into on-disk fragment shards (octree-clipped per zoom level), then call one `generate_*` method to emit a format.

!!! danger "Canonical import"
    The compiled extension module is **`mudm_tools._rs`** — never `mudm._rs` (that module does not exist).

    ```python
    from mudm_tools._rs import StreamingTileGenerator
    ```

### Constructor

```python
from mudm_tools._rs import StreamingTileGenerator

gen = StreamingTileGenerator(
    min_zoom=0,        # minimum octree zoom level
    max_zoom=4,        # maximum (finest) octree zoom level
    extent=4096,       # XY tile extent in integer tile-local coords
    extent_z=4096,     # Z tile extent in integer coords
    buffer=0.0,        # tile buffer as a fraction of a tile's size, at each zoom
    base_cells=10,     # grid resolution at zoom 0 (vertex clustering / QEM target)
    temp_dir=None,     # base dir for fragment files; None -> system temp dir
    num_buckets=256,   # bucket count for redistribution
)
```

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `min_zoom` | `int` | `0` | Minimum octree zoom level. |
| `max_zoom` | `int` | `4` | Maximum (finest) octree zoom level. |
| `extent` | `int` | `4096` | XY tile extent in integer tile-local coordinates (used by the PBF3 encoders). |
| `extent_z` | `int` | `4096` | Z tile extent in integer coordinates. |
| `buffer` | `float` | `0.0` | Tile buffer as a fraction of a tile's size, at each zoom: every tile from zoom 1 down is clipped to its own box widened on each side by `buffer` times its size along that axis (the root tile at zoom 0 is not clipped). Its size in world units at `max_zoom` is in [Features in no tile](#features-in-no-tile). |
| `base_cells` | `int` | `10` | Grid resolution at zoom 0 for vertex clustering / the QEM simplify target. Use `10` for solid regions, `50`–`200` for thin branching structures (neurons). A passed value of `0` is silently replaced by the internal default. |
| `temp_dir` | `str \| None` | `None` | Base dir for intermediate fragment files; defaults to the system temp dir. Fragments live in `{temp_dir}/microjson_frags_{pid}_{genid}/`. Use a large volume for big datasets. |
| `num_buckets` | `int` | `256` | Bucket count for redistribution; a passed `0` is replaced by `256`. |

The fragment folder is opened if it does not exist and reused if it does, and the folder name has no random part. A folder left behind by a process that was killed (the same process id and generator number can come up again, in a container, say) should be removed before a new run can meet it: the generate methods read every `*.mjf` file in the folder, so a leftover file would be read with the new run's. Files written by a version with 32-bit feature ids are not read: the generate methods raise `Bad fragment magic` (in most of them without naming the file) or, for `generate_neuroglancer_multilod`, skip the file.

!!! note "Auto-resolved settings at construction"
    On construction the generator resolves two values automatically:

    - **I/O threads** — `MUDM_IO_THREADS` env var, else `available_parallelism()`, else `8`.
    - **Memory ceiling** — see [memory budget](#memory-budget-auto-detection) below.

    The object implements `Drop`: when it is garbage-collected it removes its temp fragment directory.

### Ingesting OBJ meshes

The `add_obj_*` methods parse OBJ files entirely in Rust and normalize them to `[0,1]³` using the supplied world `bounds`, avoiding Python intermediate objects. A handy companion, `scan_obj_bounds`, computes the combined world bounding box across a list of OBJ files.

=== "Single file"

    ```python
    feature_id = gen.add_obj_file(
        "neuron_001.obj",
        (xmin, ymin, zmin, xmax, ymax, zmax),  # world bbox
        {"cellType": "pyramidal", "region": "CA1"},  # tags
    )
    ```

    All three arguments are required and positional. Degenerate axes (`max == min`) default their span to `1.0`.

=== "Batch (parallel)"

    ```python
    from mudm_tools._rs import StreamingTileGenerator, scan_obj_bounds

    paths = ["neuron_001.obj", "neuron_002.obj", "neuron_003.obj"]
    bounds = scan_obj_bounds(paths)  # (xmin, ymin, zmin, xmax, ymax, zmax)

    gen = StreamingTileGenerator(max_zoom=5, base_cells=100)

    feature_ids = gen.add_obj_files(
        paths,
        bounds,
        tags_list=[
            {"cellType": "pyramidal"},
            {"cellType": "basket"},
            {"cellType": "pyramidal"},
        ],
        ingest_threads=0,  # 0 = global rayon pool (all cores); N>0 = scoped N-thread pool
    )
    ```

| Method | Signature | Returns |
|--------|-----------|---------|
| `scan_obj_bounds` | `scan_obj_bounds(paths: list[str])` | `(xmin, ymin, zmin, xmax, ymax, zmax)` |
| `add_obj_file` | `add_obj_file(path, bounds, tags)` | `int` — assigned feature ID |
| `add_obj_files` | `add_obj_files(paths, bounds, tags_list, ingest_threads=0)` | `list[int]` — feature IDs of the files that ingested successfully (ascending, deterministic) |

A mesh that lies outside the bounds by more than the tile buffer gets its id and is in what both methods return; when `max_zoom` is above 0 it is not stored (see [Features in no tile](#features-in-no-tile)). `add_obj_file` then prints nothing and `last_dropped_count()` is 1.

!!! note "Batch ingestion details"
    - `tags_list` must be the same length as `paths` (otherwise `ValueError`). Supported tag value types: `bool`, `str`, `float`, `int` — `None` values are skipped.
    - `add_obj_files` may be called several times on one generator; each call's features are kept.
    - Files are size-sorted (largest first) for load balancing; large meshes (≥ 500k triangles) use a cascaded pre-simplify for coarse zooms.
    - A file that fails to parse is skipped non-fatally, with a record in `errors.jsonl` only when the generator has a run folder (see [Features in no tile](#features-in-no-tile)); only the genuinely successful feature IDs are returned. Every file takes an id before any file is read, so a skipped file leaves its id unused; `last_dropped_count()` does not count it. A fatal write error raises `IOError`.
    - A call that raises (ids exhausted, a tag that cannot be read, a fatal write error) adds nothing: the fragment files it wrote are removed, and its ids and tags are not kept, so the next call takes the same ids.

`scan_obj_bounds` is exactly how the bundled OBJ converter derives bounds before ingestion — see [Converters](converters.md) and `src/mudm_tools/converters/obj.py`, the best end-to-end usage example for this subsystem.

### Ingesting from Parquet

For pre-processed mesh data, bypass OBJ parsing and read flat binary geometry columns directly. Each row is one mesh feature; rows are processed in parallel.

```python
count = gen.add_parquet_meshes(
    "meshes.parquet",
    positions_col="positions",   # f32 LE [x,y,z,x,y,z,...]
    indices_col="indices",       # u32 LE [i0,i1,i2,...]
    prop_col=None,               # optional string property column
    prop_name=None,              # output tag name (None -> "name")
    layer_type="meshes",         # stored under the literal tag key 'layer_type'
    bounds=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),  # world bbox for normalization
)
```

| Parameter | Default | Notes |
|-----------|---------|-------|
| `path` | *(required)* | Parquet file path. |
| `positions_col` | `"positions"` | `large_binary`/`binary` column of f32 LE vertex positions. |
| `indices_col` | `"indices"` | `large_binary`/`binary` column of u32 LE triangle indices. |
| `prop_col` | `None` | Optional string property column for per-feature tags (plain or dictionary-encoded). |
| `prop_name` | `None` | Output tag name for that property; **falls back to `"name"`** when `None`. |
| `layer_type` | `"meshes"` | Value written under the literal tag key `layer_type` on **every** feature. |
| `bounds` | `(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)` | World bbox for normalization. |

Returns the number of features ingested. A `('layer_type', layer_type)` tag pair is always added to each feature; if `prop_col` is set, a `(prop_name or 'name', value)` pair is added too. A mesh wholly outside the bounds by more than the tile buffer is counted here; when `max_zoom` is above 0 it is not stored (see [Features in no tile](#features-in-no-tile)).

A column of another type raises `ValueError` naming the file, the column and its type, before any row is read. A record batch that cannot be read raises `OSError`. In both cases the call adds nothing: the generator holds what it held before the call, also when the failure comes after part of the file was read.

### Features in no tile

A feature is stored when it has a fragment with coordinates at `max_zoom`. A feature that is given an id but has no such fragment is in no tile, and it is dropped. It keeps its id and its place in what the ingest call returns, and the features after it keep their ids. Nothing is moved into the bounds. The 2D tiler counts and reports these features in the same way (see [Features in no tile](2d-tiling.md#features-in-no-tile) in the 2D guide).

With `max_zoom` above 0 and `min_zoom` at most `max_zoom`, a feature is dropped when it lies outside the bounds by more than the tile buffer, when it is a point with a coordinate that is NaN or infinite, or when it has no coordinates at all (an OBJ file with vertices and no faces, say). A mesh with some coordinates that are not finite among finite ones can be dropped or stored.

The tile buffer here is that of a tile at `max_zoom`: `buffer` times the size of such a tile along each axis. In world units that is `buffer * (xmax - xmin) / 2^max_zoom` along x, and likewise along y and z; in the `[0,1]` coordinates that `add_feature` takes, it is `buffer / 2^max_zoom`. For example, with bounds `(0, 0, 0, 1000, 1000, 500)`, `max_zoom` 3 and `buffer=0.1`, a tile at zoom 3 is 125 × 125 × 62.5 units, and the tile buffer is 12.5 units along x and y and 6.25 along z: a mesh that lies between x = −12.4 and x = −12.1 (and inside the bounds along y and z) is stored, and one between x = −12.9 and x = −12.6 is dropped.

With those settings, these are not dropped:

- A mesh simplified away at coarser zooms. Meshes are simplified only below `max_zoom`, so every mesh inside the bounds has a fragment there.
- A mesh or point exactly on the far face of the bounds (`x == xmax`, `y == ymax` or `z == zmax`), or outside them by less than the tile buffer.
- A mesh that crosses a face of the bounds. Its triangles that reach inside are stored.

```python
def dropped_count(self) -> int
def last_dropped_count(self) -> int
```

`last_dropped_count()` returns the number of features of the latest ingest call that were dropped; after `add_feature` and `add_obj_file` it is 0 or 1. `dropped_count()` returns the sum over every ingest call of the generator. A call that raises adds nothing to `dropped_count()` and leaves `last_dropped_count()` at 0.

The features a call stored are its returned count, or the length of its returned list, minus `last_dropped_count()` read right after the call. `add_obj_files` gives every file an id before it reads any; a file that cannot be read is skipped: it is not in the returned list and is not counted here. The call writes a record of it to `errors.jsonl` only when the generator has a run folder (an existing folder given to `_set_run_dir`); without one, nothing about the file is written or printed.

A batch call (`add_obj_files`, `add_parquet_meshes`) that dropped at least one feature prints one line to stderr when its work is done. `add_parquet_meshes` names the layer (its `layer_type`):

```text
[ingest] WARNING: layer 'meshes': 1 of 3 features are in no tile at zoom 2 (outside the bounds by more than the tile buffer, a coordinate that is not finite, or no coordinates); they keep their ids and are not stored
```

`add_obj_files` prints the same line without the `layer 'meshes': ` part. The second number is the number of ids the call returned: the length of the list for `add_obj_files`, the returned count for `add_parquet_meshes`. `add_feature` and `add_obj_file` print nothing, because a loop over them would print a line per feature; read `last_dropped_count()` instead. A call that dropped nothing prints nothing.

Which features are dropped depends only on their fragments at `max_zoom`, so it is the same for every `min_zoom` up to `max_zoom`. A fragment at a coarser zoom does not count. A dropped feature can still have such fragments, and with them tiles and Parquet rows at coarser zooms; they do not count as stored:

- With `min_zoom` 0 the root tile 0/0/0/0 is not clipped, so it can hold a copy of a dropped feature. `add_feature` writes a dropped feature that has coordinates there unclipped, so it is in the root tile and in the zoom-0 rows of the Parquet output. `add_obj_file`, `add_obj_files` and `add_parquet_meshes` write there, unclipped, the mesh as they keep it for zoom 0: simplified, except by `add_obj_files` called with `simplify=False` for a file of fewer than 500,000 triangles. When that simplification leaves no triangle, a dropped mesh has no copy there.
- A tile at a coarser zoom is larger, and so is its buffer. A feature just beyond the tile buffer at `max_zoom` can still be within it at a coarser zoom, and then it can be in that zoom's tiles and rows when that zoom is `min_zoom` or deeper.
- A feature without coordinates (an OBJ file with vertices and no faces, say) is in no tile and has no Parquet row at any zoom.

So the distinct feature ids over all zooms of the Parquet output can number more than the stored features, by at most `dropped_count()`; with `min_zoom` 0 and a zoom-0 copy of every dropped feature, by exactly that. The stored features are the feature ids of the Parquet rows at `max_zoom`.

With `max_zoom` 0 the root tile is the tile at `max_zoom`, and it is not clipped: a feature outside the bounds or with a coordinate that is not finite is stored there, and only a feature without coordinates is dropped. With `min_zoom` above `max_zoom` every feature is dropped, because none has a fragment, except a file of 500,000 triangles or more read by `add_obj_files`: such a file is clipped at `max_zoom` whatever `min_zoom` is.

The `obj` converter declares the stored count as its `feature_count`, returns the dropped one beside it as `dropped_count` when it is above 0, and then prints a second line saying how many of how many are not stored (see [Converters](converters.md)).

### Feature ids

Feature ids are unsigned 64-bit integers and start at `0`. They name the files of the feature-centric outputs (`{feature_id}.pbf3`, the Neuroglancer segments) and fill the `feature_id` column of the tiled Parquet. One generator holds at most 9,007,199,254,740,991 features (2^53 − 1), counted over all its ingest calls together, the same limit as in the 2D tiler (see [Feature ids](2d-tiling.md#feature-ids)). Every ingest method checks that the ids it is about to assign stay below the limit, and raises `ValueError` if not, with the message `feature ids exhausted: <next id> + <ids to assign> exceeds 9007199254740991`. `add_feature`, `add_obj_file` and `add_obj_files` raise before they write anything. `add_parquet_meshes` raises when a row finds no id left, and the call then adds nothing, as for its other errors. Versions with 32-bit ids did not check: past 4,294,967,295 features the ids started again at `0`. A generator now raises at the limit instead.

A feature that is in no tile keeps its id, and the ids of the features after it do not move (see [Features in no tile](#features-in-no-tile)). Its id is then not in the tiles or the Parquet rows of `max_zoom`.

!!! warning "No more adds after a generate"
    The ingest methods may be called in any order before the first `generate_*` call: `add_obj_files` and `add_parquet_meshes` close the single-feature writer, and the next `add_feature` or `add_obj_file` opens a new one on a new shard file. Calling any `generate_*` method closes the single-feature writer for good: `add_feature` and `add_obj_file` then raise `RuntimeError: Cannot add features after generate`, before they take an id. Add everything first, then emit.

## Output formats

After ingesting, emit one or more formats. The methods below return integer counts and write directly to disk.

### 3D Tiles (GLB)

OGC 3D Tiles: per-tile `.glb` files plus a `tileset.json` manifest. The reader runs a per-zoom, memory-bounded pipeline (GIL released), encodes each tile, prunes failed tiles, and writes `tileset.json` from the surviving keys.

```python
n_tiles = gen.generate_3dtiles(
    "output/3dtiles",
    (xmin, ymin, zmin, xmax, ymax, zmax),  # world_bounds
    layer_name="default",      # accepted but currently unused
    compression="none",        # "draco" | "meshopt" | anything else -> uncompressed
    use_draco=False,           # backward-compat alias (see below)
    max_concurrent_buckets=8,  # accepted but currently unused
    max_memory_gb=0,           # 0 = auto (see "Memory budget")
)
```

| Parameter | Default | Notes |
|-----------|---------|-------|
| `output_dir` | *(required)* | Output root. Layout: `output_dir/{z}/{x}/{y}/{d}.glb` + `tileset.json`. |
| `world_bounds` | *(required)* | `(xmin, ymin, zmin, xmax, ymax, zmax)`. Degenerate axis spans default to `1.0`. |
| `layer_name` | `"default"` | Accepted for signature compatibility; **currently unused** by this method. |
| `compression` | `"none"` | Selects the GLB encoder — see the exact dispatch below. |
| `use_draco` | `False` | Backward-compat alias — see below. |
| `max_concurrent_buckets` | `8` | Accepted for signature compatibility; **currently unused**. |
| `max_memory_gb` | `0` | Per-output memory ceiling; `0` falls back to the generator's resolved budget. See [memory budget](#memory-budget-auto-detection). |

!!! warning "Exact compression semantics — read carefully"
    The GLB encoder match has **exactly three arms**:

    | `compression` value | Encoder |
    |---------------------|---------|
    | `"draco"` | Draco (`KHR_draco_mesh_compression`) |
    | `"meshopt"` | meshopt (`EXT_meshopt_compression`) |
    | anything else, including `"none"` | uncompressed |

    `use_draco` is a **backward-compat alias only**. Its *sole* effect: if `use_draco=True` **and** `compression == "none"`, the effective compression is promoted to `"draco"`. If `compression` is already set to any non-`"none"` value, `use_draco` is ignored — **`compression` always wins.** They are not independent knobs.

    A single-tile memory-ceiling floor violation raises `MemoryError`.

```python
# Equivalent ways to request Draco:
gen.generate_3dtiles("out", bounds, compression="draco")
gen.generate_3dtiles("out", bounds, use_draco=True)              # promoted (compression was "none")

# use_draco is ignored here — meshopt wins:
gen.generate_3dtiles("out", bounds, compression="meshopt", use_draco=True)
```

#### Compression comparison

| Compression | Encode speed | Browser decode | Lossless |
|-------------|-------------|----------------|----------|
| `"meshopt"` | Fast | Very fast (~1 GB/s) | Yes |
| `"draco"` | Slow | Slow (~50–100 MB/s) | No (quantizes positions) |
| `"none"` | Fastest | N/A | Yes |

!!! tip "Recommendation for web delivery"
    Prefer `meshopt`. The bundled `mudm-serve` server applies Brotli/gzip HTTP transport compression to `.glb` responses on the fly, so meshopt GLBs approach Draco transfer sizes while decoding far faster in the browser. The 3D viewer decodes **both** Draco and meshopt GLBs.

### Tiled Parquet

Columnar output partitioned by zoom level — ideal for ML training pipelines. Two methods are available.

```python
# Streaming-friendly native writer
n_rows = gen.generate_parquet_native(
    "output/parquet",
    bounds,
    simplify=True,        # accepted but inert in this 3D writer (the 2D engine's same-named method DOES honor it)
    compression="zstd",   # "zstd" | "lz4" | "snappy" | anything else -> uncompressed
)

# Fully-Rust partitioned consolidation (one GIL-free region, rotating per-part writers)
n_rows = gen.generate_parquet_native_partitioned(
    "output/parquet",
    bounds,
    compression="zstd",            # "zstd" | "lz4" | "snappy" | else uncompressed
    compression_level=3,           # ZSTD level (only used when compression="zstd")
    max_batch_bytes=2_000_000_000, # uncompressed read-chunk byte budget
    max_file_bytes=500_000_000,    # per-part-file rotation threshold
    overlap_read=True,             # producer/consumer read || transform pipeline
)
```

!!! warning "Parquet codec strings are different from GLB compression"
    For both Parquet methods the accepted `compression` strings are **`"zstd"`, `"lz4"`, `"snappy"`** (anything else → uncompressed). `"draco"` and `"meshopt"` are **not** valid here — those are GLB-only encoders. An invalid ZSTD level raises `ValueError`.

Output layout for both methods:

```text
output_dir/
  zoom={z}/part_NNN.parquet
```

The schema fields are `tile_x` / `tile_y` / `tile_d` (`UInt16`), `feature_id` (`UInt64`; files written by earlier versions hold `UInt32`), `geom_type` (`UInt8`), `positions` / `indices` (`LargeBinary`), and `tags` (map). For `generate_parquet_native_partitioned`, the `overlap_read` pipeline is ~23% faster on a cold cache and byte-identical; the env vars `MUDM_OVERLAP` / `MUDM_NO_OVERLAP` (disable wins) and `MUDM_OVERLAP_CAP` (in-flight depth, default 1) tune it.

`generate_parquet_native_partitioned` reads the shard files in chunks, adding shard files to a chunk until three times their total size on disk reaches `max_batch_bytes`, and writes each chunk's rows before it reads the next. When the input is read in more than one chunk, the order of rows inside a part file and the split into part files depend on `max_batch_bytes`, and so on the machine's memory when the budget is automatic (`max_batch_bytes=0`, the default of the method's signature); the set of rows and every value do not. Compare rows, not part files or their digests. Each record is 4 bytes larger than with 32-bit feature ids, so the same budget can cut at a different place than an earlier version did.

### PBF3

A compact protobuf format for 3D tiles. Two flavors:

```python
# Tile-centric: one .pbf3 per tile
n_tiles = gen.generate_pbf3("output/pbf3", layer_name="neurons")

# Feature-centric: one {feature_id}.pbf3 per feature for O(1) segment retrieval
n_files = gen.generate_feature_pbf3(
    "output/feature_pbf3",
    bounds,
    layer_name="default",  # used only in single-LOD (multilod=False) encoding
    multilod=True,         # each file holds one Layer per zoom with real coarse-LOD reduction
)
```

| Method | Output layout | Notes |
|--------|---------------|-------|
| `generate_pbf3` | `output_dir/{z}/{x}/{y}/{d}.pbf3` | Tile-centric: groups fragments by tile key, transforms to tile-local integers. |
| `generate_feature_pbf3` | `output_dir/{feature_id}.pbf3` + `manifest.json` | Feature-centric. `manifest.json` has `format = mudm_feature_pbf3`, version `2` when `multilod=True` (with a `multilod: true` flag and `world_bounds`), else version `1` (single-LOD, only `max_zoom` fragments). |

### Neuroglancer precomputed

Two methods emit the Neuroglancer precomputed mesh format. The full guide — including sharding, LOD, and serving — lives on its own page.

```python
# Legacy single-resolution mesh (one mesh per feature, at max_zoom only)
n_segments = gen.generate_neuroglancer("output/ng", bounds)

# Multi-resolution Draco mesh (all zoom levels; optional sharding)
n_segments = gen.generate_neuroglancer_multilod(
    "output/ng_multilod",
    bounds,
    vertex_quantization_bits=10,
    sharded=False,   # True -> neuroglancer_uint64_sharded_v1 (holds whole corpus in RAM)
)
```

!!! tip "Full Neuroglancer detail is on its own page"
    Sharding parameters (`minishard_bits`, `shard_bits`), the per-bucket memory bound, info-file contents, and the `/neuroglancer/<id>/` serving route are all covered in **[Neuroglancer Export](neuroglancer.md)**. Use that page for anything Neuroglancer-specific.

### Memory budget (auto-detection)

`max_memory_gb` / `max_memory_bytes` arguments default to `0`, which means **auto**. The resolution order is:

1. An explicit value passed to the method (`> 0` → that many GiB).
2. Otherwise the env var `MUDM_MAX_MEMORY_GB`.
3. Otherwise **0.8 × physical RAM** (cross-platform: macOS via `sysctl hw.memsize`, Linux via `/proc/meminfo`).
4. Otherwise an **8 GiB fallback**.

!!! note
    This is fully cross-platform — the older "auto-detect from `/proc/meminfo` only" description is stale. On macOS the detector reads `sysctl hw.memsize`.

### Bucketed redistribution

For datasets that exceed RAM (thousands of meshes, hundreds of GB of fragments), the pipeline redistributes work into buckets so peak memory stays bounded:

1. **Shard → bucket.** Each ingestion shard is read on its own thread; fragments are hashed by tile key and written to per-shard bucket files — no locks.
2. **Bucket processing.** Each bucket is loaded and processed independently, with tile encoding parallelized via rayon. Memory per bucket is bounded by the resolved budget above.

The constructor's `num_buckets` controls this redistribution knob (default `256`; raise to `512`–`1024` for very large datasets).

!!! note "About `max_concurrent_buckets`"
    `generate_3dtiles`' bucketing is now driven by the per-zoom, memory-bounded pipeline (`max_memory_gb` / the resolved budget). Its `max_concurrent_buckets` argument is accepted for signature compatibility but **currently unused**. The constructor's `num_buckets` is the separate redistribution knob.

### Full example: OBJ folder to 3D Tiles + Parquet

```python
from pathlib import Path
from mudm_tools._rs import StreamingTileGenerator, scan_obj_bounds

paths = [str(p) for p in Path("neurons/").glob("*.obj")]
bounds = scan_obj_bounds(paths)

gen = StreamingTileGenerator(max_zoom=5, base_cells=100, num_buckets=256)
gen.add_obj_files(paths, bounds, tags_list=[{} for _ in paths])

n_tiles = gen.generate_3dtiles("out/3dtiles", bounds, compression="meshopt")
n_rows = gen.generate_parquet_native("out/parquet", bounds, compression="zstd")
print(f"{n_tiles} GLB tiles, {n_rows} Parquet rows")
```

This mirrors `src/mudm_tools/converters/obj.py` — the production OBJ → 3D Tiles
path. The simplest way to run it end-to-end is the [OBJ converter](converters.md)
(`convert("obj", ...)`), which wraps exactly this sequence and also writes the
tiled Parquet sidecar.

!!! note "Example scripts are 2D"
    The bundled `mudm_tools.examples.tiling` / `examples.readtiles` scripts
    demonstrate the **legacy 2D** `TileWriter` pipeline, not 3D meshes — see the
    [Legacy Pipeline guide](legacy-pipeline.md). For the Rust 2D path, see
    `mudm_tools.examples.tiling_rust`.

!!! note "Status helpers"
    `gen.tile_count()` returns the number of tiles/segments written by the last `generate_*` call; `gen.feature_count_val()` returns the number of features added so far. `gen.last_dropped_count()` and `gen.dropped_count()` count the features that are in no tile (see [Features in no tile](#features-in-no-tile)).

## Pure-Python alternative: TileGenerator3D

`TileGenerator3D` is a **fully independent, pure-Python** 3D tiling pipeline (`convert → octree index → transform → encode → write`). It is **not** a wrapper around `StreamingTileGenerator` and **not** a "Rust unavailable" fallback — it has no import of the Rust extension. The only place this subsystem touches Rust is the `transform_tile_3d` helper, which is transparently accelerated when the extension is present.

Use it when you already have an in-memory `MuDMFeatureCollection` and want a simple `add_features → generate → write_metadata` flow.

```python
from pathlib import Path
from mudm_tools import TileGenerator3D, OctreeConfig

config = OctreeConfig(
    min_zoom=0,
    max_zoom=4,
    extent=4096,
    extent_z=4096,
)
gen = TileGenerator3D(config=config, output_format="3dtiles")  # or "pbf3"
gen.add_features(collection, layer_name="neurons")   # MuDMFeatureCollection
n_tiles = gen.generate(Path("out/3dtiles"))
gen.write_metadata("out/3dtiles")  # tileset.json (3dtiles) or tilejson3d.json (pbf3)
print(f"{n_tiles} tiles")
```

### TileGenerator3D constructor

```python
TileGenerator3D(
    config: OctreeConfig | None = None,
    output_format: Literal["pbf3", "3dtiles"] = "pbf3",
    workers: int | None = None,
)
```

| Parameter | Default | Notes |
|-----------|---------|-------|
| `config` | `None` | Octree configuration; defaults to `OctreeConfig()`. |
| `output_format` | `"pbf3"` | `"pbf3"` → `.pbf3` tiles + `tilejson3d.json`; `"3dtiles"` → `.glb` + `tileset.json`. |
| `workers` | `None` | Parallel worker processes. `None` or `0` = auto (`os.cpu_count()`); `1` = single-threaded; `N>1` = explicit count. The parallel path only triggers when the tile count is ≥ 16 and `workers > 1` (fork on Unix, spawn on Windows). |

!!! warning "Call `add_features()` first"
    `TileGenerator3D` is stateful. Calling `generate()`, `write_metadata()`, `write_tilejson()`, or `write_tileset_json()` before `add_features()` raises `RuntimeError`. `add_features()` also **overwrites `config.bounds` in place** with the collection's computed world bounds.

### OctreeConfig

```python
OctreeConfig(
    bounds=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    min_zoom=0,
    max_zoom=4,
    extent=4096,
    extent_z=4096,
    tolerance=0.0,
    buffer=0.0,
)
```

| Field | Default | Notes |
|-------|---------|-------|
| `bounds` | `(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)` | World bounds `(xmin,ymin,zmin,xmax,ymax,zmax)`. **Overwritten by `add_features()`.** |
| `min_zoom` | `0` | Minimum zoom level to write. |
| `max_zoom` | `4` | Maximum zoom level (octree split depth). |
| `extent` | `4096` | XY tile extent in integer coordinates. |
| `extent_z` | `4096` | Z tile extent in integer coordinates. |
| `tolerance` | `0.0` | Simplification tolerance in normalized space (currently not consumed by the octree build). |
| `buffer` | `0.0` | Tile buffer as a fraction of tile size; when `> 0`, expands clip ranges per octant. |

### Output layout

=== "pbf3"

    ```text
    output_dir/
      tilejson3d.json          # TileModel3D metadata
      {z}/{x}/{y}/{d}.pbf3      # protobuf 3D vector tiles (z >= config.min_zoom)
    ```

=== "3dtiles"

    ```text
    output_dir/
      tileset.json             # OGC 3D Tiles 1.1 manifest
      {z}/{x}/{y}/{d}.glb       # glTF/GLB tile content (z >= config.min_zoom)
    ```

Tile keys are 4-tuples `(z, x, y, d)` where `d` is the depth (3rd spatial) axis of the octree. For `"3dtiles"` output, per-zoom mesh simplification applies: the leaf level (`z == max_zoom`) keeps ratio `1.0`, and each level above keeps `1/(4**levels_above)` of its faces.

### Reading pure-Python tiles

```python
from mudm_tools import TileReader3D

reader = TileReader3D("out/pbf3/tilejson3d.json")  # parent dir is the tile root
layers = reader.read_tile(z=4, x=2, y=3, d=1)       # list[dict] | None
all_at_z = reader.tiles_at_zoom(4)                  # [(z, x, y, d, layers), ...]
collection = reader.tiles2microjson(4)              # rebuild a MuDMFeatureCollection
```

`TileReader3D` reads the `.pbf3` output of `TileGenerator3D`. For OGC 3D Tiles output, use `TileReader3DTiles` from `mudm_tools.tiling3d.reader_3dtiles` (not exported at the top level).

!!! warning "depthsize gotcha"
    `TileModel3D.depthsize` has a Pydantic default of **`256`**, but `TileGenerator3D.write_tilejson()` writes `depthsize = config.extent_z` (default **`4096`**). So an emitted `tilejson3d.json` shows `4096`, not `256` — a common point of confusion when comparing the model default against a generated file.

### Top-level exports vs. submodule imports

These names are re-exported from `mudm_tools` directly:

```python
from mudm_tools import (
    TileGenerator3D, OctreeConfig, TileReader3D, TileModel3D,
    TileEncoding, KnownTileFormat, KnownCompression,
)
```

These live only in submodules (import explicitly):

```python
from mudm_tools.tiling3d.octree import Octree
from mudm_tools.tiling3d.reader_3dtiles import TileReader3DTiles
from mudm_tools.tiling3d.projector3d import CartesianProjector3D
from mudm_tools.tiling3d.reader3d import decode_tile
```

### API reference (autodoc)

::: mudm_tools.tiling3d.generator3d.TileGenerator3D
    options:
      show_root_heading: true

::: mudm_tools.tiling3d.octree.OctreeConfig
    options:
      show_root_heading: true

::: mudm_tools.tiling3d.reader3d.TileReader3D
    options:
      show_root_heading: true

::: mudm_tools.tiling3d.tilejson3d.TileModel3D
    options:
      show_root_heading: true

::: mudm_tools.tiling3d.tilejson3d.TileEncoding
    options:
      show_root_heading: true

For the rest of the pure-Python helpers — `Octree`, `TileReader3DTiles`, `CartesianProjector3D`, `decode_tile`, `convert_collection_3d`, `convert_feature_3d`, `compute_bounds_3d`, `create_tile_3d`, `transform_tile_3d_py` — see the [Python API reference](../reference/python-api.md).

## 3D viewer

The bundled Three.js viewer provides interactive visualization of 3D Tiles output. It uses a **Z-up** coordinate system (`camera.up = (0,0,1)`) matching muDM world coordinates, and decodes both Draco (`KHR_draco_mesh_compression`) and meshopt (`EXT_meshopt_compression`) GLBs.

### Starting the viewer

```bash
mudm-serve --tiles-base out/ --port 8080
# Open http://localhost:8080/
```

`--tiles-base` is the only required flag. When you run with the default `--viewer 3d`, the 2D viewer is **also** auto-mounted (best-effort) at `/2d/`. For the full flag reference and directory layout, see [CLI reference](../reference/cli.md#mudm-serve).

The server serves `.glb` tiles with on-the-fly Brotli (quality 5) or gzip (compresslevel 6) `Content-Encoding`, cached per (file, encoding) up to 512 MB total. It also passes through the Neuroglancer precomputed format under `/neuroglancer/<pyramid_id>/`.

!!! note "Offline use of the 3D viewer"
    The 3D viewer vendors three.js, the Draco decoder and the meshopt decoder in the package, so it needs no network access. URL options: `?pyramid=<id>` opens that dataset, `?smooth=1` opts into smooth shading, `?select=all` selects every feature on open. The descriptor `attribution` is shown as plain text (HTML is not rendered). `scripts/vendor_viewer3d_libs.py` re-vendors three.js and Draco and rewrites `MANIFEST.json`.

### Viewer features

- **Level of detail (two modes):** a `dynamic` mode (screen-space-error per-feature zoom) and a `forced` mode where a zoom slider picks a single level (0..maxZoom). Each feature is shown at exactly one zoom; old tiles stay visible during transitions.
- **GPU memory budget slider:** 256–16384 MB, with LRU + stale-tile eviction so the scene respects the budget.
- **Feature selection:** a searchable, filterable checkbox list (from `features.json`) with select-all / clear and per-attribute categorical/numeric filters.
- **Color by attributes:** dropdown auto-discovered from feature properties; categorical (color palette) or numeric (a blue-to-red ramp with min/max inputs), with the legend under the control, in the sidebar. "Original" restores per-feature colors. The 2D viewer's layer panel has the same controls with the same look.
- **Slice plane:** a global renderer clipping plane with selectable axis (x/y/z) and a flip toggle for examining internal structure.
- **Orbit camera:** Z-up `OrbitControls` with damping.
- **Axis gizmo:** inset X=red, Y=green, Z=blue arrows.
- **Micron scale bar:** adaptive nm/µm/mm bar.
- **Overview panel:** orthographic projection panels; clicking sets a spatial filter cube (with a neighbor "ring" slider) and recenters the main camera.
- **Info panel:** hover/click raycast shows feature properties (name, acronym, cell type, vertex/face counts, …).
- **Background selector:** dark / light / white, persisted in `localStorage`.
- **Screenshot:** PNG download with the scale bar composited in.
- **Keyboard shortcuts:** `R` reset camera, `A` select all visible, `Esc` clear + hide info, `S` screenshot, `F` focus/fit selected.

### Volume datasets

A dataset can carry a voxel volume instead of (or beside) mesh tiles. The viewer draws it by ray casting on 3D textures.

**The descriptor.** A volume is one 3D raster asset per channel in the dataset's descriptor: `role: "raster"` with the media type `application/vnd.mudm.volume-bricks`, the 3D twin of the 2D raster asset. The descriptor's `multiscale` holds the coordinate system: its `transformationMatrix` is the 4x4 row-major matrix from voxel index (column, row, slice) at full resolution to world units, last row `[0, 0, 0, 1]`. The viewer places the volume with it as given, so oblique and mirrored volumes land where they belong. `bounds3d` is the world box of the descriptor's volumes (and mesh tiles, if any), `maxzoom` stays the mesh tiles' range (0 without them), and `mudm:frame` names the anatomical frame of the world axes, in words. The viewer reads the descriptor named by the pyramid entry's `tilejson` field first, then `tilejson.json`, then `tilejson3d.json`. A dataset with a bricks asset and no `tileset.json` loads volume-only: no tiles, and a missing `features.json` counts as an empty feature list.

```json
{
  "tilejson": "3.0.0",
  "tiles": [],
  "name": "example series",
  "maxzoom": 0,
  "bounds3d": [-115.45, -115.45, -41.0, 114.95, 114.95, 39.0],
  "meters_per_unit": 0.001,
  "multiscale": {
    "axes": [{"name": "x", "type": "space", "unit": "millimeter"},
             {"name": "y", "type": "space", "unit": "millimeter"},
             {"name": "z", "type": "space", "unit": "millimeter"}],
    "transformationMatrix": [[0.9, 0, 0, -115.0], [0, 0.9, 0, -115.0], [0, 0, 2.0, -40.0], [0, 0, 0, 1]]
  },
  "mudm:frame": "LPS",
  "vector_layers": [{"id": "default", "fields": {}}],
  "assets": [
    {
      "role": "raster",
      "href": "volume/intensity/{z}/{x}/{y}/{d}.bin.gz",
      "media_type": "application/vnd.mudm.volume-bricks",
      "channel": "intensity", "title": "intensity", "is_default": true,
      "volume_size_vx": [256, 256, 40],
      "max_zoom": 2,
      "tile_size": [64, 64, 64],
      "mudm:range": "volume/intensity/{z}/range.bin",
      "mudm:window": [0, 1200]
    }
  ]
}
```

| Asset member | Meaning |
|---|---|
| `href` | the brick template, with `{z}`, `{x}`, `{y}`, `{d}`; relative to the dataset folder, or a server path starting with `/` |
| `media_type` | `application/vnd.mudm.volume-bricks` |
| `channel`, `title`, `description` | the channel's name, its label and its detail |
| `is_default` | `true` on the channel meant to show first (the writer marks the first channel, the one the viewer starts on) |
| `volume_size_vx` | `[columns, rows, slices]` at full resolution |
| `max_zoom` | the zoom of full resolution |
| `tile_size` | `[bx, by, bz]`, the brick in voxels |
| `mudm:range` | the template of a level's brick index, with `{z}`; resolved like `href` |
| `mudm:window` | `[low, high]`, the input range that was mapped onto 0..255 |
| `mudm:floor` | optional: the writer zeroed the voxels below this uint8 value; informative to readers |
| `multiscale` | optional: this asset's own coordinate system; it replaces the descriptor's for this asset |
| `mudm:volume` | optional group key: assets that share it are the channels of one volume (one matrix, one size); assets without it are the descriptor's own volume |

A second channel is a second asset with its own `href`, `mudm:range`, `mudm:window` and `is_default: false`. Level sizes and voxel spacing are not stored: they follow from `volume_size_vx`, the zoom rule below and the matrix's column norms.

**Per-asset coordinate systems.** A descriptor that composes volumes with different matrices, such as a scene of several series or a series split into stacks, gives each such asset its own `multiscale` and a `mudm:volume` key: a member series' id, or a stack's name. The viewer groups the assets by that key in the descriptor's order and takes each group's matrix from its first asset's `multiscale`, else from the descriptor's.

**The bricks.** Each channel is a pyramid of levels cut into bricks under muDM's `{z}/{x}/{y}/{d}` addressing; a reader takes the template from the asset and never hard-codes the path.

```
<dataset>/
  tilejson3d.json                     the descriptor
  volume/{c}/{z}/{x}/{y}/{d}.bin.gz   one brick: raw uint8 voxels, gzipped
  volume/{c}/{z}/range.bin            per brick of that level: min and max, one byte each
```

- **Zoom:** `max_zoom` is full resolution; zoom `z` is downsampled by `2 ** (max_zoom - z)` on every axis, to `ceil(size / 2 ** (max_zoom - z))` voxels per axis. Each level is the mean of the next finer level's 2x2x2 blocks (an odd axis padded by repeating its last voxel). Zoom 0 is the coarsest level and fits in one brick: `max_zoom` is the smallest zoom count for which it does. Example: 256 x 256 x 40 voxels in 64-voxel bricks has `max_zoom` 2: zoom 2 is 256 x 256 x 40 in 4 x 4 x 1 bricks, zoom 1 is 128 x 128 x 20 in 2 x 2 x 1, zoom 0 is 64 x 64 x 10 in one.
- **Bricks:** `tile_size` voxels, the same at every level. Brick `(x, y, d)` of a level holds that level's voxels `[x*bx, min((x+1)*bx, nx))` along columns and likewise along rows (`y`) and slices (`d`); an edge brick is cropped, not padded, so its decoded size is the product of its extent. Bytes: uint8, column fastest, then row, then slice; gzip.
- **`range.bin`:** two bytes per brick of the level, min then max, bricks in order column fastest, then row, then slice. A brick whose max is 0 holds only zeros and is not fetched.
- **Geometry:** with `s = 2 ** (max_zoom - z)`, a level's voxel `j` is centred at full-resolution index `s * j + (s - 1) / 2`, so the level's matrix is `M · [[s,0,0,(s-1)/2], [0,s,0,(s-1)/2], [0,0,s,(s-1)/2], [0,0,0,1]]` with `M` the volume's matrix. Every level covers the volume's world box.
- **Serving:** `mudm-serve` serves the bricks and `range.bin` as plain files (no `Content-Encoding`); the viewer decompresses each brick itself with the browser's `DecompressionStream`.

`mudm_tools.tiling3d.write_volume_tiles(dataset_dir, channels, windows=..., brick=(64, 64, 64), subdir="volume")` writes every channel's levels, bricks and ranges from uint8 cubes shaped `(slices, rows, columns)` and returns the asset dicts; the caller adds `description` (and, for a stack or a scene member, `multiscale` and `mudm:volume`) and writes the descriptor. `read_volume_level` assembles a level back into a cube, and `volume_matrix` returns an asset's matrix (its own, else the descriptor's).

**Single-file packaging.** A volume's bricks may instead be stored as one shard file per channel and level, `<subdir>/<channel>/<z>.shard`, which the viewer reads with HTTP byte ranges (a level takes a few requests instead of one per brick). The asset has the media type `application/vnd.mudm.volume-shard`, an `href` with only `{z}` (`volume/intensity/{z}.shard`) and no `mudm:range`; every other member is as for bricks. A shard holds a 24-byte header (the magic `mudmshrd`, the version `1`, three reserved zero bytes, then the brick grid `gx`, `gy`, `gd` as little-endian uint32), a directory of one 14-byte entry per brick (offset from the file start as uint64, length as uint32, then min and max, in the order of `range.bin`), and then the same gzip streams as the per-file bricks, in that order. A length of 0 means the brick is not stored and is all zero. The server must answer `Range` requests with `206` (`mudm-serve` does); the viewer groups the bricks it wants into runs of at most 8 MiB, reading through gaps of at most 4096 bytes, and one run is one request. Write a shard volume with `write_volume_tiles(..., shard=True)`, or convert a written dataset in place with `mudm-pack --3d <dataset dir>` (`--unpack` converts back; `mudm_tools.tiling3d.pack_volume` and `unpack_volume` are the same as functions). Both layouts stay valid. Choose shards for a static host or an object store, where hundreds of small brick files are slow to list, copy and request; behind an object store or CDN its CORS rule must allow the `Range` request header and expose `Content-Range`, `Content-Length` and `ETag`. Only a dataset's own relative assets are converted: a descriptor that copies another dataset's assets with absolute hrefs (a scene or a session) is left unchanged, so rebuild it after packing its members.

**Level choice and loading.** Each volume loads one level, the finest whose every axis fits the GPU's largest 3D texture (`MAX_3D_TEXTURE_SIZE`) and whose voxel count fits a budget of 128 MiB per channel; zoom 0 when no finer level fits. The choice is made once per load, not per frame. A channel shows its zoom 0, one brick, as soon as it arrives; the chosen level's bricks are then fetched, at most six at a time, and assembled into one texture that replaces the coarse one. Bricks whose maximum (from `range.bin`, or the shard's directory) cannot show under the ramp are not fetched: those at or below the ramp's low value (both modes apply the ramp). When the ramp's low is lowered under a skipped brick's maximum, that brick is fetched into the loaded level in place, without a reload, and the console logs `[VolumeLayer] <channel>: <n> bricks refilled`. A volume whose chosen level is zoom 0 loads in one step. The browser console logs every level that lands (`[VolumeLayer] <channel>: zoom <z> of <max_zoom>`), and the URL option `?volumeBudget=<bytes>` sets the budget, for checking the level choice. A brick that is missing or whose decoded size differs from its extent fails that level: the channel keeps its coarse level and the console names the brick. A dataset whose descriptor lists only an older `role: "volume"` asset is not drawn; the panel says to re-import it with the tiled writer.

**OME-Zarr volumes.** The descriptor separates what a volume is (axes, matrix, channels, windows) from how its bytes are fetched (the asset's `href` and `media_type`), so a volume may also be stored as an OME-Zarr image (OME-NGFF 0.5 on Zarr v3), the format many other tools expect. The viewer reads such a store beside the brick and shard layouts, and mudm-tools writes one; every viewer capability above the fetch (the ray march, modes, tints, clip plane, skipping, the Raster zoom slider) is the same. A reader takes the asset whose media type it understands and ignores the rest. The descriptor lists the store as one `role: "raster"` asset per channel, all pointing at the same store:

```json
{
  "role": "raster",
  "href": "volume/volume.ome.zarr",
  "media_type": "application/vnd.ome.zarr",
  "channel": "intensity", "title": "intensity", "is_default": true,
  "mudm:channel_index": 0,
  "mudm:window": [0, 1200]
}
```

| Member | Meaning |
|---|---|
| `href` | the store's group folder, relative to the descriptor's folder or a server path starting with `/`; with or without a trailing `/` |
| `media_type` | `application/vnd.ome.zarr` (constant `OME_ZARR_MEDIA_TYPE` in Python and JavaScript) |
| `channel`, `title`, `description`, `is_default` | as for the bricks asset |
| `mudm:channel_index` | the index on the store's channel axis; absent: the asset's position among the assets of its volume group that share its `href`, in descriptor order |
| `mudm:window` | optional. uint8 stores: informative, the input range mapped onto 0..255 (as for bricks). Other data types: the display window in stored units, mapped onto 0..255 on load; absent: the store's `omero` window (`start`, `end`) of that channel; absent too: the data type's full range (floats: 0..1) |
| `multiscale`, `mudm:volume` | as for bricks: the asset's own coordinate system; the group key of a scene |

There are no pyramid members (`volume_size_vx`, `max_zoom`, `tile_size`, `mudm:range`): the store's metadata gives the levels, their sizes, chunks and placement. When a volume is listed in several carriers (bricks or shards beside a store, in one volume group), the viewer draws the first-listed kind and leaves the other's assets aside, with one console line (`[VolumeLayer] a volume lists several carriers; drawing the first-listed kind`).

**Placement.** The matrix (the asset's own `multiscale`, else the descriptor's) maps a voxel index (column, row, slice) of the store's finest level (dataset 0) to world, voxel centres at integer indices, as for bricks. The store's own level-0 `scale` and `translation` are not applied by the viewer: the matrix replaces them. Coarser levels are placed relative to level 0 by the store's own transforms: for level `i` with scale `s_i` and translation `t_i` (zero when absent), per space axis `f = s_i / s_0` and `h = (t_i - t_0) / s_0`, and the level's matrix is the volume's matrix times `[[fx,0,0,hx], [0,fy,0,hy], [0,0,fz,hz], [0,0,0,1]]`. For a 2x2x2 mean pyramid with the half-voxel offset this is exactly the bricks' level matrix, and a pyramid with another factor is placed right too. The store's last three axes are slice, row and column (`z`, `y`, `x`) whatever their names; a rank-3 array has no channel axis, rank 4 has the channel axis first, rank 5 has a time axis first, which must have size 1.

**The store mudm-tools writes.** `write_ome_zarr_volume` writes, under `<dataset>/<subdir>/<store_name>/` (by default `volume/volume.ome.zarr/`):

```
zarr.json                         the group: attributes.ome (version, multiscales, omero), attributes.mudm
0/zarr.json, 0/c/<c>/0/0/0        dataset "0": the finest level, array (C, nz, ny, nx), one shard per channel
1/...                             dataset "1": half the size on every axis
<k>/...                           dataset "<k>": the coarsest level, one chunk (zoom 0 of the bricks)
mudm/zarr.json                    a sub-group
mudm/ranges/zarr.json             a sub-group
mudm/ranges/<i>/zarr.json         per dataset: uint8 (C, gz, gy, gx, 2), the min and max of each inner chunk
mudm/ranges/<i>/c/0/0/0/0/0       its one chunk, uncompressed
```

The pyramid is the bricks' (rounded 2x2x2 means, odd axes padded by repeating the last voxel; dataset `i` is zoom `max_zoom - i`). Each dataset is a Zarr v3 array of shape (C, nz, ny, nx) in the cube's own type (uint8 or uint16), `dimension_names` `["c", "z", "y", "x"]`, inner chunk the brick clamped to the level, `gzip` level 6; with `shard=True` (the default) the outer chunk spans each channel's whole level, so there is one shard file per channel and level, and with `shard=False` one chunk file per inner chunk. The group's `ome` attributes hold the multiscale (axes with the caller's unit, default `millimeter`; each dataset's `scale` and half-voxel `translation`; `type` `mean`) and `omero` (channel labels, colours, and windows); `mudm.ranges` names the companion.

**What the viewer reads.** OME-Zarr 0.5 on Zarr v3: regular chunk grids, the default chunk key encoding (separator `/` or `.`), the data types `uint8`, `int8`, `uint16`, `int16` and `float32`, codecs `bytes` optionally followed by `gzip`, `zstd` or `blosc` (zstd, lz4 or lz4hc inside, byte shuffle or none), and sharding (`sharding_indexed`, its index read with one range request per shard (a suffix range for an index at the end of the file, a prefix range for one at the start), chunks fetched in runs by byte range). The browser decodes the gzip itself; zstd and blosc are decoded by a decoder file shared with the 2D viewer and a vendored zstd reader (`fzstd`). Types other than uint8 are mapped onto the 0..255 the textures hold through the channel's window (`mudm:window`, else the store's `omero` window, else the type's range). It does not read OME-NGFF 0.4 on Zarr v2, blosc with bit shuffle or another compressor inside, transpose or any other codec: such a store is refused when it is opened, and the console names what it met (`unsupported Zarr codec: <name>`, `unsupported Zarr codec: blosc (bitshuffle)`, `unsupported Zarr codec: blosc (<compressor>)`, `OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)`). A host that ignores `Range` and answers with the whole file is read too: the viewer cuts the asked bytes from it and writes one console warning per store. A store whose coarsest level exceeds the GPU's 3D texture size, or holds more voxels than the level budget, fails to load (`the store's coarsest level exceeds the level budget (raise ?volumeBudget=)`): unlike the bricks' zoom 0, a store's coarsest level may be any size. The level choice, preview and refill are those of the bricks: the coarsest level shows first, then the chosen one. A sharded store is served by byte ranges (`mudm-serve` answers them) and no `Content-Encoding`, as the gzip is inside the chunks. Behind an object store or a CDN on another origin, the shard index's suffix range request (`Range: bytes=-N`) is not a CORS-safelisted header value, so the server's preflight must allow `Range` (`Access-Control-Allow-Headers`); and some object stores answer a missing key with 403 rather than 404. The viewer reads a 403 for a chunk file, a shard file or a ranges chunk as the fill value (or no ranges), with one console warning per store; a 403 on the group's, a level's or a level's ranges `zarr.json` is still a failed load.

**The ranges companion.** `attributes.mudm.ranges` names a group with, per dataset, a uint8 array of each inner chunk's min and max, so the viewer skips chunks that cannot show under the ramp, as it skips bricks. For a uint16 store the bytes are the stored values divided by 256 (floor); the viewer maps the upper end of each interval through the channel's window before the skip test, so a chunk that can show is never skipped. The companion is written for uint8 and uint16 stores only. A store without it (any foreign store) loads in full, every chunk fetched.

**Writing and describing stores.** `mudm_tools.tiling3d.write_ome_zarr_volume(dataset_dir, channels, *, windows, spacing, unit="millimeter", brick=DEFAULT_BRICK, subdir="volume", store_name="volume.ome.zarr", shard=True, colors=None, name=None, compress=True)` takes named cubes (slices, rows, columns; uint8 or uint16, one shape and type), a window per channel and the voxel spacing (column, row, slice), and returns one asset dict per channel, ready for the descriptor; `compress=False` writes the chunks without gzip. `read_ome_zarr_level(dataset_dir, asset, zoom)` reads a channel's level back as a NumPy array. The writer and `read_ome_zarr_level` need the `zarr` extra (`uv sync --extra zarr`); `describe_ome_zarr` does not. `describe_ome_zarr(group_dir, href)` reads a store's `zarr.json` files (no zarr needed) and returns the descriptor parts for it: `assets` (one per channel, named by the `omero` labels; a repeated label gets `-<index>`), a `multiscale` with the axis-aligned matrix derived from the store's level-0 transforms, `volume_size_vx` and `bounds3d`; it refuses a Zarr v2 store, a time axis above 1 and a rank outside 3 to 5. A foreign store therefore opens in the viewer through a descriptor built from `describe_ome_zarr`'s output; it writes nothing itself, so the descriptor file is the caller's.

**The panel.** A "Volume" panel below the slice plane controls appears for such datasets:

- **Channels:** one row per channel, as in the 2D viewer: a checkbox, a colour swatch and an opacity slider. A click on the swatch opens the colours to choose from: the palette's seven, or any other through the browser's colour input.
- **Mode:** *Maximum intensity* (the brightest sample along each ray) or *Ramp* (front-to-back compositing).
- **Ramp low / high:** values up to *low* are transparent; from *high* on, the channel's colour at its opacity.
- **Opacity:** scales the alpha of both modes, for every channel.

**Channel rows.** As many channels show together as the GPU binds textures in one draw less three, for the occupancy atlas and the two pre-pass depth textures (its fragment texture-unit count less three, thirteen on most machines), across the whole scene (all volumes count). The first channel starts on in white; the others start off with the 2D viewer's palette colours in order (cyan, magenta, yellow, green, red, blue). A click on a swatch moves that channel to the next colour; a checkbox beyond that is refused, snaps back, and the panel says how many may show. A channel's bricks are fetched the first time it is switched on (its checkbox waits for zoom 0) and kept until another dataset is shown. Visible channels add up: in *Ramp* each step sums the channels' tinted samples (of every volume the step lies in) before compositing, in *Maximum intensity* each channel's brightest sample is tinted and the colours are summed. One channel on in white looks as a single-channel volume always did. A *Raster zoom* slider shows another level of the pyramid (every volume, each clamped to its own finest level): the level chosen at load is the finest that fits the GPU's 3D-texture limit and the byte budget, and nothing re-chooses it with the camera, so the slider is a check control, for comparing levels or lightening a heavy session on purpose. The sidebar's sections (Features, Color by, Opacity, Background, Slice plane, Volume, Zoom level) fold on a click of their heading and remember their state in the browser; the mesh sections hide on a dataset without mesh tiles; in the volume panel the controls come first and each volume's channel rows fold under its title, open while one of its channels shows.

**Several volumes.** A descriptor may describe several volumes (several `mudm:volume` groups); the viewer draws them all in one scene, each with its own box, matrix, level and channels. An `href` (and a `mudm:range`) that starts with `/` is a server path and is used as it is, so a dataset can show volumes kept in other dataset folders (`/tiles/<dataset>/volume/<channel>/{z}/{x}/{y}/{d}.bin.gz`); any other is relative to the dataset folder (for example `volume/<stack>/{z}/{x}/{y}/{d}.bin.gz` for the stacks of one series, each stack one channel named after it). The panel names each volume by the descriptor's `name` (for its own volume) or by the group's first asset's `title`; without one, by the name of the folder that holds `volume/`. It groups the channel rows under each volume's name in the descriptor's order: the first volume's first channel starts on, every other channel starts off (the other volumes fetch nothing at load, and a channel's bricks when it is first switched on), and the channel limit holds for the scene as a whole. Mode, ramp, opacity and the slice plane apply to every volume. A volume that fails to load is logged and left out; the others still show. Framing and the slice plane bounds use the union of all the boxes. All volumes are drawn in one pass: one box over the union of their boxes, and one ray per pixel that, at each step, samples every visible channel of every volume it is inside, each through the matrix of the level its texture holds. Where volumes overlap, their samples are composited in true depth order, so the picture does not change as the camera orbits. A ray steps only through the volumes it crosses, at the finest of their sample steps (half the smallest voxel extent of the level each one shows, so nothing one or two voxels thick falls between samples; coarser only when the stretch of the ray through them is longer than 1024 such steps); while the camera moves (a drag, a wheel, the damping after) it steps at the volumes' reference steps instead, a few voxels, so orbiting stays fluid, and the frame after the motion settles is drawn fine again; in *Ramp* each volume's opacity is corrected from the step taken to its own reference step (its full-resolution diagonal / 256, the same for every level), so neither the level shown, the motion, nor switching another volume on changes how a volume looks. The march skips empty space: for the level in each channel's texture the viewer keeps a small occupancy grid, a texel per cell of eight voxels with the cell's maximum, dilated by one cell, all of them in one atlas; the march checks it once per cell it enters, and where every volume's cell holds nothing above the ramp's low (in *Maximum intensity*, nothing above what the ray has already seen in that volume), nothing is read and the ray jumps to the nearest exit of those cells, so the air around a body, and in *Maximum intensity* everything behind the brightest structure, costs almost nothing and the picture is unchanged (such cells draw nothing). In *Ramp* the check runs only while a fair share of the cells lie at or below the low; otherwise it would cost more than it saves.

The slice plane cuts the volume as well: the volume's shader skips the samples behind the plane. The volume is not pickable (clicks and hover pass through it). Mesh tiles and volumes combine in one scene: a mesh at full opacity sits in the volume, covered by the tissue in front of it and covering what lies behind it (the volume's ray march ends each ray at the depth of the opaque meshes, from a depth pre-pass of the scene drawn with a depth-only material before the volume); a mesh with its opacity below 100% is covered by the tissue in front of it as well and shows the tissue behind it through itself (a second pre-pass takes the nearest mesh surface, and the volume is marched in two parts: behind that surface before the mesh is drawn, in front of it after). Three things stay approximate: half-transparent meshes that overlap each other blend in draw order, not in depth order; a closed half-transparent mesh blends both its walls over the tissue inside it, which therefore shows dimmer than the mesh's opacity suggests; and in *Maximum intensity* the brightest samples in front of the mesh and behind it are blended over it rather than taken together, so the mesh's outline shows even at a low opacity. The pre-passes have one sample per pixel, so a mesh's outline against the volume is not antialiased. Framing (`R`) and the slice plane bounds use the union of the tiles' box and the volumes' boxes; the overview keeps the tiles' box (its grid is the tiles' grid) and uses the volumes' box only when there are no tiles.

!!! note "Neuroglancer is server-only"
    The bundled viewer contains no Neuroglancer client code. `/neuroglancer/` is a server passthrough route that serves the precomputed files for an *external* Neuroglancer client. See [Neuroglancer Export](neuroglancer.md).

## Dataset examples

| Dataset | Features | Output | Notes |
|---------|----------|--------|-------|
| MouseLight (38 brains) | ~876K rows | meshopt 3D Tiles | Web delivery via `mudm-serve` |
| Hemibrain (5,000 neurons) | 95 cell types | Tiled Parquet | ML training pipeline; raise `num_buckets` to 512–1024 |

## See also

- [Neuroglancer Export](neuroglancer.md) — full detail on `generate_neuroglancer` / `generate_neuroglancer_multilod`, sharding, and serving.
- [GeoParquet & glTF](geoparquet-gltf.md) — more on the Parquet and GLB outputs.
- [Converters](converters.md) — the high-level OBJ/SWC → tiles conversion paths.
- [2D Tiling](2d-tiling.md) — the 2D vector tiling pipeline and viewer.
- [CLI reference](../reference/cli.md) — `mudm-serve` flags.
- [Python API reference](../reference/python-api.md) — every public symbol.
- [TileJSON-3D reference](../reference/tilejson.md) — the `tilejson3d.json` schema.
