# 2D Tiling

This guide covers the **Rust-accelerated 2D vector tiling pipeline** in `mudm-tools`. You feed it GeoJSON (or read points/polygons straight out of Parquet), it builds a quadtree from `min_zoom` to `max_zoom`, clips every feature into tiles, and writes the result either as **PBF (Mapbox Vector Tiles)** for web viewers or as **tiled Parquet** for ML pipelines.

The engine is the compiled class [`StreamingTileGenerator2D`](#streamingtilegenerator2d) from `mudm_tools._rs`. Thin Python helpers in `mudm_tools.tiling2d` wrap its output methods and provide readers and a few maintenance utilities.

!!! tip "Where things live"
    - Engine class: `from mudm_tools._rs import StreamingTileGenerator2D` (canonical import).
    - Python helpers/readers: `from mudm_tools.tiling2d import generate_pbf, read_pbf, generate_parquet, read_parquet, ...`
    - Runnable end-to-end example: `python -m mudm_tools.examples.tiling_rust` (source: `src/mudm_tools/examples/tiling_rust.py`).

For the legacy pure-Python tiling modules (`mudm2vt`, `tilewriter`, `tilereader`), see [Legacy pipeline](legacy-pipeline.md). For autodoc API listings, see the [Python API reference](../reference/python-api.md) and the [CLI reference](../reference/cli.md).

---

## Quick start

The fastest way to produce tiles is: construct a generator, add GeoJSON, then call a `generate_*` helper.

=== "PBF (web viewers)"

    ```python
    from mudm_tools._rs import StreamingTileGenerator2D
    from mudm_tools.tiling2d import generate_pbf, read_pbf

    # max_zoom and buffer here are EXAMPLE values, not the API defaults
    # (defaults are max_zoom=4, buffer=0.0). buffer is in normalized [0,1] space:
    # 64 px at MVT extent 4096 => 64/4096.
    gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=7, buffer=64 / 4096)

    geojson_str = open("data.json").read()
    bounds = (0.0, 0.0, 10000.0, 10000.0)   # world bbox: (xmin, ymin, xmax, ymax)
    gen.add_geojson(geojson_str, bounds)

    # Write the {z}/{x}/{y}.pbf tree + metadata.json under tiles/
    n_tiles = generate_pbf(gen, "tiles/", bounds, simplify=True)
    print(f"Wrote {n_tiles} PBF tiles")

    # Read tiles back (decoded to world coordinates)
    features = read_pbf("tiles/", bounds, zoom=0)
    ```

=== "Parquet (ML pipelines)"

    ```python
    from mudm_tools._rs import StreamingTileGenerator2D
    from mudm_tools.tiling2d import generate_parquet, read_parquet

    gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=7, buffer=64 / 4096)

    geojson_str = open("data.json").read()
    bounds = (0.0, 0.0, 10000.0, 10000.0)
    gen.add_geojson(geojson_str, bounds)

    # Default (partitioned=False) => a SINGLE .parquet file with a `zoom` column
    n_rows = generate_parquet(gen, "output.parquet", bounds, simplify=True)
    print(f"Wrote {n_rows} rows")

    # Read with optional zoom/tile filtering (predicate pushdown)
    rows = read_parquet("output.parquet", zoom=0)
    ```

=== "Command line"

    ```bash
    # Random polygons -> single-file tiled Parquet (tiles_2d.parquet)
    uv run python -m mudm_tools.examples.tiling_rust

    # Your own GeoJSON, higher zoom, Hive-partitioned output
    uv run python -m mudm_tools.examples.tiling_rust my_data.json \
        --max-zoom 6 --partitioned

    # PBF vector tiles instead of Parquet
    uv run python -m mudm_tools.examples.tiling_rust my_data.json --pbf
    ```

!!! note "How the pipeline works"
    For each feature the generator projects world coordinates into `[0,1]²` against `world_bounds`, clips the geometry through the quadtree for every zoom in `min_zoom..=max_zoom`, and writes `Fragment2D` records to temp shard files (`shard_NNN.mf2d`) in a folder that belongs to the generator. The `generate_*` methods then read those fragments back, transform positions to **world coordinates as `f32`**, and encode them as MVT and/or Parquet. Because storage is `f32`, output coordinates are precision-limited. How much of the layer is held in memory while that happens is covered in [Memory](#memory).

---

## `StreamingTileGenerator2D`

The streaming quadtree generator. Construct it directly from `mudm_tools._rs`.

```python
from mudm_tools._rs import StreamingTileGenerator2D

gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=4, buffer=0.0, temp_dir=None)
```

!!! warning "These are the real defaults"
    The constructor defaults are **`min_zoom=0`, `max_zoom=4`, `buffer=0.0`, `temp_dir=None`**. The `max_zoom=7` and `buffer=64/4096` you see throughout the examples are *example* values, not defaults. Any claim that the default `max_zoom` is 7 is wrong — the source default is **4**.

### Constructor parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_zoom` | int | `0` | Minimum quadtree zoom level. |
| `max_zoom` | int | `4` | Maximum / leaf zoom level. |
| `buffer` | float | `0.0` | Tile buffer in **normalized `[0,1]` space** (a fraction of the full extent, *not* per-tile units). For PBF, examples pass `buffer=64/4096`. |
| `temp_dir` | str \| None | `None` | Base directory for fragment shard files; falls back to the OS temp dir. Each generator creates a new fragment folder in it, `<temp_dir>/microjson_frags2d_<pid>_<genid>_<nonce>`, and removes it when the generator object is deleted. Use a real disk with room for the layer; see [Temp folder](#temp-folder). |

!!! danger "Add features before you generate"
    Calling any `generate_*` (or the internal `_collect_parquet_data` / `_init_parquet_stream`) method **consumes the single-feature writer**. After that, `add_feature` / `add_geojson` raise `RuntimeError: Cannot add features after generate`. Add everything first, then generate.

### Geometry-type codes

The `geom_type` field is an integer throughout the subsystem:

| Code | Geometry |
|------|----------|
| `1` | Point |
| `2` | LineString |
| `3` | Polygon |

A GeoJSON `MultiPolygon` is flattened into a single `POLYGON` feature carrying all rings; a `GeometryCollection` is recursed.

---

## Ingestion methods

There are several ways to add features. All ingestion must happen **before** any `generate_*` call.

### `add_geojson`

Parse a GeoJSON string (a `Feature`, `FeatureCollection`, or bare `Geometry`), project each geometry, clip through the quadtree, and return the list of assigned feature ids.

```python
def add_geojson(self, json_str: str, bounds: tuple[float, float, float, float]) -> list[int]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `json_str` | str | GeoJSON text. Supports `Point`, `MultiPoint`, `LineString`, `MultiLineString`, `Polygon`, `MultiPolygon`, `GeometryCollection`. |
| `bounds` | tuple | World bbox `(xmin, ymin, xmax, ymax)` used for normalization. A degenerate axis (`max == min`) uses span `1.0`. |

**Returns:** `list[int]` — the assigned feature ids.

```python
gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=7)
fids = gen.add_geojson(open("data.json").read(), (0.0, 0.0, 10000.0, 10000.0))
print(f"Added {len(fids)} features")
```

**Properties become tags** with these type mappings: `String → Str`, integer `Number → Int`, float `Number → Float`, `Bool → Bool`. Arrays, objects, and `null` are skipped.

**Geometry minimums:** LineStrings need ≥ 4 coordinate values (≥ 2 vertices); polygon rings need ≥ 3 vertices.

!!! note "Point decimation"
    Point features are thinned at coarse zooms. At a zoom `tz < max_zoom`, a point is kept **only if `fid % (1 << (max_zoom - tz)) == 0`**. So at `max_zoom` every point survives; one level coarser keeps every other point, and so on. This applies to `add_geojson` and [`add_parquet_points`](#add_parquet_points), but **not** to [`add_geojson_files`](#add_geojson_files). It changes point counts at coarse zooms — expect fewer point rows there.

### `add_geojson_files`

Parallel (rayon) bulk ingest of many GeoJSON files, with the GIL released. Reads, parses, projects, clips, and writes each file across threads using per-thread shard writers.

```python
def add_geojson_files(self, paths: list[str], bounds: tuple[float, float, float, float]) -> list[int]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `paths` | list[str] | GeoJSON file paths. Unreadable or invalid-JSON files are **silently skipped** (yield no features). |
| `bounds` | tuple | World bbox `(xmin, ymin, xmax, ymax)` for normalization. |

**Returns:** `list[int]` — assigned feature ids, **sorted ascending**.

```python
fids = gen.add_geojson_files(
    ["roi_001.geojson", "roi_002.geojson", "roi_003.geojson"],
    (0.0, 0.0, 10000.0, 10000.0),
)
```

!!! warning "No point decimation here"
    Unlike `add_geojson`, this bulk path does **not** apply point decimation — every point is kept at every zoom. Ids are deterministic for a given list of files: each file's ids start where the previous file's end, in the order of `paths`, and every feature in a file takes one id, in file order. The returned list is sorted and leaves a gap for a feature whose geometry produced nothing. Internally this closes the single-feature writer; each worker thread then writes its own series of shard files. If the ids would pass the 32-bit limit the call raises `ValueError` (see [Feature ids](#feature-ids)).

### `add_feature`

Add a single feature that is **already projected to `[0,1]²`**. No projection is applied — you must pre-normalize coordinates yourself (see [`CartesianProjector2D`](#cartesianprojector2d)).

```python
def add_feature(self, feat: dict) -> int
```

The `feat` dict must contain:

| Key | Type | Description |
|-----|------|-------------|
| `xy` | list[float] | Flat `[x, y, x, y, ...]` in `[0,1]`. |
| `geom_type` | int | `1` point, `2` linestring, `3` polygon. |
| `min_x`, `min_y`, `max_x`, `max_y` | float | Geometry bbox in `[0,1]`. |
| `ring_lengths` | list[int] | *Optional* — for polygons; `None`/absent ⇒ `[]`. |
| `tags` | dict | *Optional* — extracted into feature tags. |

**Returns:** `int` — the assigned feature id (sequential, starting at `0`).

```python
from mudm_tools._rs import StreamingTileGenerator2D, CartesianProjector2D

bounds = (0.0, 0.0, 10000.0, 10000.0)
proj = CartesianProjector2D(bounds)
gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=4)

# A single normalized point at world (2500, 5000)
nx, ny = proj.project(2500.0, 5000.0)
fid = gen.add_feature({
    "xy": [nx, ny],
    "geom_type": 1,
    "min_x": nx, "min_y": ny, "max_x": nx, "max_y": ny,
    "tags": {"layer_type": "markers"},
})
```

### `add_parquet_points`

Read point features directly from a Parquet file via arrow-rs (no JSON intermediary). Each row becomes a `POINT`; coordinates are multiplied by `coord_scale`, normalized against `bounds`, clipped, and written with the GIL released.

```python
def add_parquet_points(
    self, path, x_col, y_col, prop_col, prop_name, layer_type, bounds, coord_scale=1.0
) -> int
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str | — | Parquet file path. |
| `x_col`, `y_col` | str | — | Coordinate columns (`Float32` or `Float64`). |
| `prop_col` | str | — | Source column for a string property; if missing/non-string it is ignored. Supports `StringArray`, `BinaryArray` (utf8-decoded), `LargeStringArray`. |
| `prop_name` | str | — | Tag key under which the `prop_col` value is stored. |
| `layer_type` | str | — | Value stored under the **fixed** tag key `'layer_type'`. |
| `bounds` | tuple | — | World bbox `(xmin, ymin, xmax, ymax)` **after** scaling. |
| `coord_scale` | float | `1.0` | Multiply raw coordinates by this before normalization (e.g. `1 / um_per_px`). |

**Returns:** `int` — number of point features added.

```python
count = gen.add_parquet_points(
    "transcripts.parquet",
    "x_location", "y_location",   # coordinate columns
    "feature_name", "gene_name",  # prop_col -> output tag key "gene_name"
    "transcripts",                # stored under tag key "layer_type"
    (0.0, 0.0, 8192.0, 8192.0),   # world bounds (after scaling)
    coord_scale=1.0 / 0.2125,     # microns -> pixels
)
```

Each feature gets the tags `[('layer_type', layer_type)]` plus `('<prop_name>', value)` when the row has a value in `prop_col` (no tag for a null value or a missing column). Point decimation applies (same rule as `add_geojson`).

Ids are the call's first id plus the row's index among the rows with non-null coordinates, so they are the same on every run for a given file.

!!! warning "The property should be categorical"
    The generator keeps one dictionary of the distinct values of `prop_col` for each call, and stores a 4-byte code per point. Memory for the property therefore grows with the number of *distinct* values, not with the number of points. That suits a name chosen from a few thousand values. A property that is different for every point (a unique label, say) costs memory in proportion to the number of points. See [Memory](#memory).

### `add_parquet_polygons`

Read polygon features from a Parquet file with a **vertex-per-row** layout. A run of consecutive rows with the same `id_col` value (or, with `ring_col`, the same id and ring key) becomes one polygon ring, which is scaled, normalized, clipped, and written. The file is read in batches, and a run that spans two batches is still one polygon.

```python
def add_parquet_polygons(
    self, path, id_col, x_col, y_col, layer_type, bounds, coord_scale=1.0, ring_col=None
) -> int
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str | — | Parquet file path. |
| `id_col` | str | — | Polygon identifier column. Accepts `Int32`, `Int64`, `String`, `Binary` (utf8), `LargeString` — stringified. |
| `x_col`, `y_col` | str | — | Vertex coordinate columns (`Float32`/`Float64`). |
| `layer_type` | str | — | Value for the `'layer_type'` tag. |
| `bounds` | tuple | — | World bbox `(xmin, ymin, xmax, ymax)` **after** scaling. |
| `coord_scale` | float | `1.0` | Multiply raw coords before normalization. |
| `ring_col` | str \| None | `None` | Column that numbers the rings of one id. With it, a run also ends where this value changes, so each ring becomes its own feature. See below. |

**Returns:** `int` — number of polygons added (runs with ≥ 3 vertices).

```python
count = gen.add_parquet_polygons(
    "cell_boundaries.parquet",
    "cell_id", "vertex_x", "vertex_y",  # id + coordinate columns
    "cells",                            # layer_type tag value
    (0.0, 0.0, 8192.0, 8192.0),
    coord_scale=1.0 / 0.2125,
)
```

!!! danger "Hardcoded tag keys"
    Tags are `[('layer_type', layer_type), ('cell_id', <id string>)]`. The polygon id is stored under the **hardcoded** tag key `'cell_id'` regardless of what you pass for `id_col`. (`add_parquet_points` likewise stores `layer_type` under the fixed key `'layer_type'`.)

!!! warning "Keep the rows of each polygon together"
    The rows of one polygon must be consecutive in the file. If an id (or an id and ring key pair) appears again after other rows, the call raises `ValueError` saying the rows are not consecutive; sort the file by id first. Rows with a null id, x or y are skipped. Runs with fewer than 3 vertices are dropped. No point decimation applies.

**Polygons with several rings.** Without `ring_col`, all consecutive rows of one id are a single ring, so a cell that has several rings needs a column that tells them apart. Pass it as `ring_col`:

```python
count = gen.add_parquet_polygons(
    "cell_boundaries.parquet",
    "cell_id", "vertex_x", "vertex_y",
    "cells",
    (0.0, 0.0, 8192.0, 8192.0),
    ring_col="ring_no",   # a cell with three rings gives three features
)
```

- Each run of rows with the same id and ring key is one feature, tagged with the id under `cell_id`. A cell with three rings gives three features with the same `cell_id`. No tag is added for the ring key.
- `ring_col` may hold signed or unsigned 32- or 64-bit integers, or text. Any other type raises `ValueError` naming the column and its type, and so does a column that is not in the file.
- A null ring key counts as a key of its own: its rows are kept, and a run ends where the key turns null or stops being null.
- The returned count is the number of rings (features), not the number of cells.

### `feature_count_val`

```python
def feature_count_val(self) -> int
```

Returns the number of features added so far, which is also the next feature id. It is up to date as soon as any ingest call returns.

### Feature ids

Feature ids are 32-bit and start at `0`. Every ingest method checks, before it writes a batch, that the ids it is about to assign stay at or below 4,294,967,295, and raises `ValueError` (message starting `feature ids exhausted:`) if not. So one generator holds at most 4,294,967,295 features (about 4.29 billion), counted over all its ingest calls together; split a larger set of features over several generators. If the error comes after the call has written fragments, the generator is unusable (see [When an ingest fails](#when-an-ingest-fails)).

Ids are deterministic for a given input: the same file ingested into a fresh generator gets the same ids on every run. This matters because point decimation (see [`add_geojson`](#add_geojson)) keeps a point by its id.

### When an ingest fails

An ingest call that fails after it has started writing fragments leaves part of that call's fragments in the generator's fragment folder. The generator is then unusable: every later ingest or `generate_*` call raises `RuntimeError`, naming the first failure. Create a new `StreamingTileGenerator2D` and ingest again. A `ValueError` raised before anything is written, such as a `ring_col` of an unsupported type, leaves the generator as it was. A missing input file, or a missing coordinate or id column, in `add_parquet_points` or `add_parquet_polygons` does not: it raises `PanicException` (which `except Exception` does not catch) after the call's fragment files were created, and every later `generate_*` call then fails with `OSError`. Create a new generator in that case too.

A fragment file that cannot be created, written or finished (on a full disk, say) raises `OSError` with the file's path in the message.

### `attach_tags_by_id`

Add tags to features that are already ingested, by matching a tag value they already carry. Use it to join per-entity attributes (for example per-cell values keyed by the `cell_id` tag) onto polygons after `add_parquet_polygons`, so they appear in both the PBF and the Parquet output.

```python
def attach_tags_by_id(self, id_key: str, attrs: dict[str, list[tuple[str, str]]]) -> int
```

For every feature whose string tag `id_key` equals a key of `attrs`, the pairs listed under that key are appended to its tags (values are stored as strings). **Returns:** `int` — the number of features that received at least one tag.

```python
gen.add_parquet_polygons("cell_boundaries.parquet", "cell_id", "vertex_x", "vertex_y",
                         "cells", (0.0, 0.0, 8192.0, 8192.0))
n = gen.attach_tags_by_id("cell_id", {
    "cell_17": [("cluster", "a"), ("area", "120.5")],
    "cell_18": [("cluster", "b")],
})
```

Call it after ingesting and before generating. It works on polygons, GeoJSON features and `add_feature` features, whose tags the generator stores per feature. It does not apply to points from [`add_parquet_points`](#add_parquet_points), whose tags are stored once per call: on a generator that has ingested any such points it raises `ValueError`. Use a separate generator for point layers.

---

## Output methods

After ingesting, call one or more of these to emit tiles. Each reads the generator's fragments, which stay on disk until the generator is deleted, so one generator can write both vector tiles and Parquet (for a large layer, `generate_pbf` and then `generate_parquet_native_partitioned`; see [Memory](#memory)). The first call closes the single-feature writer, so add every feature before you generate.

### `generate_pbf`

Flush fragments, group by tile, encode each tile as an MVT in parallel, write the `{z}/{x}/{y}.pbf` tree, and write `metadata.json` (TileJSON 3.0.0).

```python
def generate_pbf(
    self, output_dir, world_bounds, extent=4096, simplify=True, layer_name="geojsonLayer",
    max_batch_bytes=2_000_000_000
) -> int
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | str | — | Root directory for the `{z}/{x}/{y}.pbf` tree. |
| `world_bounds` | tuple | — | `(xmin, ymin, xmax, ymax)`. |
| `extent` | int | `4096` | MVT tile extent. |
| `simplify` | bool | `True` | Apply Douglas-Peucker (polygons via `simplify_polygon_rings`, linestrings via `douglas_peucker`) at zooms `tz < max_zoom`. |
| `layer_name` | str | `"geojsonLayer"` | MVT layer id (also the `vector_layers` id in `metadata.json`). |
| `max_batch_bytes` | int | `2_000_000_000` | Byte budget for the fragments held in memory at once. A layer that fits is read in one pass; a larger layer is encoded in several passes over groups of whole tiles. A single tile over the budget raises `MemoryError`. See [Memory](#memory). |

**Returns:** `int` — number of `.pbf` tiles written. **Empty tiles are skipped.**

```python
n_tiles = gen.generate_pbf("tiles/", bounds, simplify=True, layer_name="features")
```

The written `metadata.json` is TileJSON 3.0.0 with: `tilejson "3.0.0"`, `tiles ["{z}/{x}/{y}.pbf"]`, `name "MicroJSON Vector Tiles"`, `minzoom`/`maxzoom`, `bounds`, `center [0, cx, cy]`, `vector_layers [{id, fields: {}, minzoom, maxzoom}]`, and `tile_count`. See [TileJSON reference](../reference/tilejson.md) for the full schema.

!!! tip "Prefer the Python wrapper for keyword-only args"
    The [`tiling2d.generate_pbf`](#tiling2dgenerate_pbf) helper does `mkdir -p` for you and exposes `extent`/`simplify`/`layer_name`/`max_batch_bytes` as keyword-only. The Rust method takes them positionally.

### `generate_parquet_native`

Pure-Rust **partitioned** Parquet writer. Flushes fragments, transforms to world-coordinate `f32` in parallel, and writes one or more part files per zoom under `{output_dir}/zoom={z}/part_NNN.mu.parquet`.

```python
def generate_parquet_native(
    self, output_dir, world_bounds, simplify=True, compression="zstd"
) -> int
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | str | — | Root directory; per-zoom subdirs `zoom={z}/` each contain `part_000.mu.parquet`, … (up to 64 parts per zoom, each a run of the zoom's tiles in tile order). |
| `world_bounds` | tuple | — | `(xmin, ymin, xmax, ymax)`. |
| `simplify` | bool | `True` | Douglas-Peucker at coarse zooms. |
| `compression` | str | `"zstd"` | One of `"zstd"`, `"lz4"` (→ `LZ4_RAW`), `"snappy"`; any other string ⇒ `UNCOMPRESSED`. |

**Returns:** `int` — total number of rows written.

!!! warning "Not bounded by a memory budget"
    `generate_parquet_native` reads the whole layer into memory at once. For a large layer use [`generate_parquet_native_partitioned`](#generate_parquet_native_partitioned), which takes a byte budget.

!!! warning "This always writes a directory, never a single file"
    `generate_parquet_native` **always** produces a Hive-partitioned directory tree (`zoom={z}/part_NNN.mu.parquet`) regardless of the name you pass. Naming the path `features.parquet/` is misleading — it is a directory, not a single `.parquet` file. For single-file output, use the Python helper [`tiling2d.generate_parquet`](#tiling2dgenerate_parquet) with the default `partitioned=False`.

**Arrow schema (8 columns — NO `zoom` column, since zoom is the partition):**

| Column | Arrow type | Notes |
|--------|-----------|-------|
| `tile_x` | `UInt16` | |
| `tile_y` | `UInt16` | |
| `feature_id` | `UInt32` | |
| `geom_type` | `UInt8` | `1`/`2`/`3` |
| `positions` | `LargeBinary` | `f32` LE world `x,y` pairs |
| `indices` | `LargeBinary` | `u32` LE line-segment index pairs; empty for non-linestrings |
| `ring_lengths` | `List<UInt32>` | |
| `tags` | `Map<Utf8,Utf8>` | all tag values stringified |

### `generate_parquet_native_partitioned`

The same output as `generate_parquet_native` (a Hive-partitioned directory, same 8-column schema), written in chunks so that memory stays near a budget instead of growing with the layer.

```python
def generate_parquet_native_partitioned(
    self, output_dir, world_bounds, simplify=True, compression="zstd",
    max_batch_bytes=2_000_000_000
) -> int
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | str | — | Root directory; per-zoom subdirs `zoom={z}/` hold the part files. |
| `world_bounds` | tuple | — | `(xmin, ymin, xmax, ymax)`. |
| `simplify` | bool | `True` | Douglas-Peucker at coarse zooms. |
| `compression` | str | `"zstd"` | As for `generate_parquet_native`. |
| `max_batch_bytes` | int | `2_000_000_000` | Byte budget for one chunk: its fragments' estimate is held to a third of it, leaving room for the rows built from them. A smaller budget gives more chunks and more, smaller part files. See [Memory](#parquet). |

**Returns:** `int` — total number of rows written.

The rows are the same as `generate_parquet_native` writes. When the layer needs more than one chunk, how the rows divide into part files can differ from run to run, so compare rows rather than part files. When one chunk is enough, the part files are the same on every run.

### `generate_all`

Read fragments **once**, then run PBF encoding and native partitioned-Parquet writing concurrently (`rayon::join`, GIL released). Equivalent to `generate_pbf` + `generate_parquet_native` sharing one fragment read. Also writes `pbf_dir/metadata.json`. Like `generate_parquet_native`, it reads the whole layer at once and is not bounded by a memory budget; for a large layer call `generate_pbf` and `generate_parquet_native_partitioned` instead.

```python
def generate_all(
    self, pbf_dir, parquet_dir, world_bounds,
    extent=4096, simplify=True, layer_name="geojsonLayer", compression="zstd"
) -> tuple[int, int]
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pbf_dir` | str | — | Root for the `{z}/{x}/{y}.pbf` tree + `metadata.json`. |
| `parquet_dir` | str | — | Root for `zoom={z}/part_NNN.mu.parquet`. |
| `world_bounds` | tuple | — | `(xmin, ymin, xmax, ymax)`. |
| `extent` | int | `4096` | MVT tile extent. |
| `simplify` | bool | `True` | |
| `layer_name` | str | `"geojsonLayer"` | |
| `compression` | str | `"zstd"` | |

**Returns:** `tuple[int, int]` — `(tile_count, parquet_rows)` (u32 PBF tile count, u64 Parquet row count). The Parquet output uses the same 8-column partitioned schema as `generate_parquet_native`; `metadata.json` matches `generate_pbf`.

```python
tile_count, parquet_rows = gen.generate_all(
    "out/vectors", "out/features", bounds, layer_name="features"
)
```

!!! note "Internal streaming protocol"
    The methods `_collect_parquet_data`, `_init_parquet_stream`, `_next_parquet_batch`, and `_close_parquet_stream` (all leading-underscore) implement the streaming protocol consumed by `tiling2d.parquet_writer`. They are not intended for direct end-user calls — use [`tiling2d.generate_parquet`](#tiling2dgenerate_parquet) instead.

---

## Memory

Ingesting writes clipped fragments to disk as it goes, so the geometry of a layer is never held in memory whole. (The generator does keep the tags of polygon and GeoJSON features in memory, one entry per feature, and a dictionary of the property values of point layers; see below.) Memory is spent when you generate output, because the fragments of a tile have to be read back together. `max_batch_bytes` sets how much of that the generator may hold at once. It applies to [`generate_pbf`](#generate_pbf) and [`generate_parquet_native_partitioned`](#generate_parquet_native_partitioned); both default to 2 GB (`2_000_000_000`).

The budget counts the size of the fragments when read back, which the generator adds up as it writes them. It is an estimate, not a measurement of the process: the rows or tiles built from the fragments come on top.

### Vector tiles

`generate_pbf` compares twice the layer's estimate (the factor allows for encoding overhead the estimate leaves out) with `max_batch_bytes`.

- **The layer fits.** It is read once, all at the same time.
- **The layer is over the budget.** One extra pass over the fragments sorts them into `K` bucket files, each holding whole tiles, in a `buckets` folder inside the generator's fragment folder. `K` is twice the estimate divided by the budget, rounded up. The buckets are then read and encoded one at a time, and the bucket folder is removed when the call ends, also when it fails. The tiles written are the same for any `K`, any number of threads and any run.

After the routing pass the call prints one line to stderr with `K`, the budget, the layer's estimate and the number of groups the shard files were read in (each group writes its own bucket files), for example:

```text
[pbf] routed the layer into 3 buckets of whole tiles for the 2000000000-byte budget (layer estimate 2900000000 bytes, 8 shard groups)
```

The line tells you the layer was over the budget; a budget of at least twice the layer's estimate reads it in one pass instead.

While routing, every open bucket file holds a write buffer and a compression context, a few MiB per open file, which are not counted in the budget. The routing pass keeps at most 512 files open (the bucket files and the shard files it reads), or the process's soft open-file limit less 64 where Python's `resource` module is available and that is lower (never below 16). `K` is limited to just under that number, so the buffers add up to about 2 GiB at the cap, outside the budget. If the limit keeps `K` below what the budget asks for, the buckets are larger than the budget and the call prints one warning line saying which limit applied and what raises it: a larger `max_batch_bytes`, or a higher open-file limit (`ulimit -n`).

!!! failure "A single tile over the budget"
    A tile is encoded whole, so it cannot be split. If the fragments of one tile exceed `max_batch_bytes`, `generate_pbf` raises `MemoryError`, as the [3D pipeline](3d-tiling.md#memory-budget-auto-detection) does for its tiles:

    ```text
    ceiling_floor: tile 5/12/7 resident 2400000000 bytes exceeds memory ceiling 2000000000 bytes; raise max_batch_bytes, or raise min_zoom for a dense layer
    ```

    The check runs only for a layer that is over the budget. Tiles from buckets encoded before the failing one are already on disk, and `metadata.json` is not written, so treat the output folder as incomplete. As the message says, raise `max_batch_bytes`, or, for a dense layer, raise `min_zoom`: that leaves out the coarsest tiles, each of which covers the largest area.

### Parquet

Ingest starts a new shard file whenever the one it is writing passes about 256 MiB of estimate. `generate_parquet_native_partitioned` reads whole shard files in chunks and writes each chunk's rows before it reads the next. The rows built from a chunk come on top of its fragments, so the generator allows three times a chunk's estimate for the two together: a chunk takes shard files while their estimates add up to no more than a third of `max_batch_bytes`. A layer whose estimate is at most a third of the budget is one chunk, and then the part files are the same on every run.

A shard file is never split, so a chunk is at least one shard file. A budget below about three times the 256 MiB at which shard files are rotated (about 768 MiB) therefore cannot be honoured: a chunk of one full shard file needs more. The part files written from a chunk are the rows of its tiles (up to 64 per zoom, numbered on from the previous chunk's); a smaller budget gives more chunks, and so more, smaller part files.

`generate_parquet_native` and [`generate_all`](#generate_all) read the whole layer at once and ignore any budget. For large layers use `generate_pbf` and `generate_parquet_native_partitioned`.

### Point properties

`add_parquet_points` stores each point's property as a 4-byte code, and keeps one dictionary of the distinct values for the call. No per-point record is kept, so ingest memory does not grow with the number of points. It does grow with the number of distinct values: use a categorical property (a name out of a few thousand), not a value that is unique per point. See [`add_parquet_points`](#add_parquet_points).

### Temp folder

Fragments live in `<temp_dir>/microjson_frags2d_<pid>_<genid>_<nonce>` (see the [constructor](#constructor-parameters)). Each generator creates a new folder; if the name exists already it tries another nonce, so it never takes over an existing folder. The folder, with its shard and bucket files, is removed when the generator object is deleted. A process that is killed before that leaves it behind. No later generator reuses such a folder; once that process has ended, you can delete it.

- Put `temp_dir` on a real disk. On a memory-backed temp folder, everything written there counts as memory, which defeats the budget.
- A layer over the vector-tile budget is on disk twice while `generate_pbf` runs: as shard files and as bucket files. Leave room for both.

Ids are 32-bit; see [Feature ids](#feature-ids). [`attach_tags_by_id`](#attach_tags_by_id) is for polygon and GeoJSON features, whose tags are stored per feature; it does not apply to point layers.

---

## `CartesianProjector2D`

Normalizes 2D world coordinates to `[0,1]²` and back. Use it to pre-normalize coordinates for [`add_feature`](#add_feature), which expects `[0,1]` input.

```python
from mudm_tools._rs import CartesianProjector2D

proj = CartesianProjector2D((0.0, 0.0, 10000.0, 10000.0))   # (xmin, ymin, xmax, ymax)

nx, ny = proj.project(2500.0, 5000.0)     # world -> normalized [0,1]^2
x, y = proj.unproject(nx, ny)             # normalized -> world
```

| Method | Signature | Returns |
|--------|-----------|---------|
| `project` | `project(self, x: float, y: float) -> tuple[float, float]` | normalized `(nx, ny)` |
| `unproject` | `unproject(self, nx: float, ny: float) -> tuple[float, float]` | world `(x, y)` |

A degenerate axis (`max == min`) uses span `1.0`, so `project` returns `0.0` on that axis.

---

## Python helper functions (`mudm_tools.tiling2d`)

These wrap the engine's output methods, add the readers, and provide partition-maintenance utilities. All are importable directly from `mudm_tools.tiling2d`.

```python
from mudm_tools.tiling2d import (
    generate_pbf, read_pbf,
    generate_parquet, read_parquet,
    prime_parquet, deprime_parquet, repartition_parquet,
)
```

!!! note "Importing the engine class"
    `tiling2d.__init__` imports `StreamingTileGenerator2D` and `CartesianProjector2D` from `mudm_tools._rs` but does **not** list them in `__all__`. `from mudm_tools.tiling2d import StreamingTileGenerator2D` happens to work, but the canonical, documented import is `from mudm_tools._rs import StreamingTileGenerator2D`.

### `tiling2d.generate_pbf`

```python
def generate_pbf(
    generator, output_path, world_bounds, *,
    extent=4096, simplify=True, layer_name="geojsonLayer", max_batch_bytes=None
) -> int
```

Thin wrapper: `mkdir -p` the output dir, then call `generator.generate_pbf(...)`. Returns the number of tiles written. `extent`, `simplify`, `layer_name`, and `max_batch_bytes` are **keyword-only** here (unlike the positional Rust method).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `generator` | `StreamingTileGenerator2D` | — | A generator with features added. |
| `output_path` | str \| Path | — | Directory for the `{z}/{x}/{y}.pbf` tree. |
| `world_bounds` | tuple | — | `(xmin, ymin, xmax, ymax)`. |
| `extent` | int | `4096` | MVT extent (kw-only). |
| `simplify` | bool | `True` | (kw-only) |
| `layer_name` | str | `"geojsonLayer"` | (kw-only) |
| `max_batch_bytes` | int \| None | `None` | (kw-only) Byte budget for the fragments held at once; `None` uses the generator's default (2 GB). See [Memory](#memory). |

### `tiling2d.read_pbf`

```python
def read_pbf(path, world_bounds, *, zoom=None, tile_x=None, tile_y=None) -> list[dict]
```

Walk the `{z}/{x}/{y}.pbf` tree, decode each MVT tile, convert tile-local integers back to world `f64` coordinates, and return one dict per feature, sorted by `(z, x, y)`. Returns `[]` if `path` is not a directory.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str \| Path | — | Directory containing the `{z}/{x}/{y}.pbf` tree. |
| `world_bounds` | tuple | — | The `(xmin, ymin, xmax, ymax)` used at generation time. |
| `zoom`, `tile_x`, `tile_y` | int \| None | `None` | Optional filters (kw-only). |

**Output dict keys:** `zoom`, `tile_x`, `tile_y`, `feature_id`, `geom_type`, `positions` (numpy `float32` `[N, 2]`), `ring_lengths`, `tags`.

!!! warning "`read_pbf` has no `indices` key"
    The MVT reader does **not** reconstruct line-segment indices. `read_pbf` dicts contain no `'indices'` key. If you need `indices`, read from Parquet instead (see [`read_parquet`](#tiling2dread_parquet)).

```python
features = read_pbf("tiles/", bounds, zoom=0)
if features:
    f = features[0]
    print(f["geom_type"], f["positions"].shape, f["tags"])
```

### `tiling2d.generate_parquet`

```python
def generate_parquet(
    generator, output_path, world_bounds, *,
    compression="zstd", compression_level=3, batch_size=50_000,
    partitioned=False, max_file_bytes=500_000_000,
    max_batch_bytes=2_000_000_000, simplify=True
) -> int
```

Writes tiled Parquet from a `StreamingTileGenerator2D`. It selects one of three paths: in-memory (if the generator lacks `_init_parquet_stream`), **single-file streaming** (the default), or **partitioned streaming** (`partitioned=True`). Returns rows written.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `generator` | `StreamingTileGenerator2D` | — | Generator with fragments added. |
| `output_path` | str \| Path | — | A single `.parquet` file, **or** a directory if `partitioned=True`. |
| `world_bounds` | tuple | — | `(xmin, ymin, xmax, ymax)`. |
| `compression` | str | `"zstd"` | (kw-only) |
| `compression_level` | int | `3` | (kw-only) |
| `batch_size` | int | `50_000` | Fragments per streaming batch (kw-only). |
| `partitioned` | bool | `False` | One Hive `zoom={z}/part_NNN.parquet` tree (no `zoom` column) vs a single sorted-by-zoom file (with `zoom` column). |
| `max_file_bytes` | int | `500_000_000` | Rotating part-file size budget (partitioned mode). |
| `max_batch_bytes` | int | `2_000_000_000` | Per-batch byte budget. |
| `simplify` | bool | `True` | (kw-only) |

```python
# Single file (default): includes a leading `zoom` column
n = generate_parquet(gen, "output.parquet", bounds)

# Hive-partitioned directory: zoom is the partition, no `zoom` column
n = generate_parquet(gen, "output_dir/", bounds, partitioned=True)
```

!!! danger "Single-file and native are DIFFERENT schemas"
    `tiling2d.generate_parquet` (single-file mode, the default) writes a **9-column** table that *includes* a leading `zoom` `UInt8` column. The Rust [`generate_parquet_native`](#generate_parquet_native) method — and `generate_parquet` in `partitioned=True` mode — write an **8-column** table with **no** `zoom` column (zoom is encoded in the directory name `zoom={z}`). Do not conflate them. See [Output structures](#output-structures) below.

### `tiling2d.read_parquet`

```python
def read_parquet(path, *, zoom=None, feature_id=None, tile_x=None, tile_y=None) -> list[dict]
```

Reader for tiled 2D Parquet (single file or Hive-partitioned dir). Uses PyArrow dataset predicate pushdown for the optional filters and decodes binary columns into numpy arrays. For a partitioned dir it auto-detects Arrow IPC (`.arrow`) siblings (the "primed" fast path) vs `.parquet`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str \| Path | — | `.parquet` file or partitioned directory. |
| `zoom`, `feature_id`, `tile_x`, `tile_y` | int \| None | `None` | Optional filters, combined with AND (kw-only). |

**Output dict keys:** `zoom`, `tile_x`, `tile_y`, `feature_id`, `geom_type`, `positions` (np `float32` `[N, 2]`), `indices` (np `uint32` `[M]`), `ring_lengths` (list[int]), `tags` (dict[str, str]).

!!! note "`read_parquet` includes `indices`"
    Unlike `read_pbf`, `read_parquet` dicts **do** contain an `'indices'` key (numpy `uint32`).

```python
rows = read_parquet("output.parquet", zoom=0)
# Or filter a partitioned dir by tile + feature:
rows = read_parquet("output_dir/", zoom=3, tile_x=2, tile_y=5)
```

---

## Single-file packaging (PMTiles)

A 2D pyramid is normally one file per tile (`raster/{z}/{x}/{y}.jpg`, `vectors/{z}/{x}/{y}.pbf`). A gigapixel image is hundreds of thousands of files, which is slow to copy, sync and list on object storage. A [PMTiles](https://github.com/protomaps/PMTiles) v3 archive holds the same tiles in one file that a client reads by HTTP byte ranges. Each tile inside is exactly the file that was in the tree, and unpacking restores an identical tree. Both layouts stay valid; a packed asset says so with `media_type: application/vnd.pmtiles` and keeps the template it replaced in `mudm:tree` (see the [TileJSON reference](../reference/tilejson.md#2d-raster-and-vector-assets)).

**When it packs by default.** In `mudm-pipelines`, the slide importer packs each pyramid and `mudm_pipelines.regions.attach_vectors` packs a region layer when its raster is already packed; screenshots and scan series keep their trees, and `--archive all` or `--archive none` overrides. Stacks (one archive per slice) are supported but never the default.

**Command line.**

```bash
mudm-pack --2d path/to/dataset            # trees -> raster.pmtiles, vectors.pmtiles
mudm-pack --2d --keep-tree path/to/dataset  # keep the trees beside the archives
mudm-pack --2d --stacks path/to/dataset     # also pack z-stacks, one archive per slice
mudm-pack --2d --unpack path/to/dataset     # restore the trees
```

It prints `packed: <dir>`, `unpacked: <dir>` or `unchanged: <dir>` per dataset, or `failed: <dir> <ExceptionClass>` for a dataset that could not be converted (the other datasets are still processed and the exit status is 1). The same operations are `mudm_tools.tiling2d.pack_dataset`, `unpack_dataset`, and `write_archive(tree, archive, tile_type=...)` for one tree, with `read_archive_tile` and `archive_header` to read.

**Disk space.** The `pmtiles` writer buffers the tile data in a temporary file in the system temporary folder (`TMPDIR`, possibly another volume than the dataset), so packing a large pyramid needs free space for about the tree plus twice the archive at its peak.

**Serving.** The server must honour single HTTP byte ranges (`Range: bytes=a-b` answered with `206`); `mudm-serve` does. The tiles are stored as they were (PNG, JPEG or raw vector tile bytes, tile compression `NONE`), so the file must be served as stored bytes, never with a `Content-Encoding`.

**In the viewer.** The 2D viewer recognises an asset path ending in `.pmtiles` and reads it by byte ranges through a vendored copy of the `pmtiles` JavaScript reader (`js/vendor/pmtiles.js`, BSD-3-Clause): raster archives become the base or channel tile layers, a vector archive is served to the vector layer through a `pmtiles://` template that a small `fetch` wrapper answers from the archive. Tree layouts keep working unchanged. For archives the prefetch of neighbouring slices warms the archive's header and directory, not the tiles.

**Object storage.** An archive is one object: upload it as is, set a long `Cache-Control`, allow `Range` requests and expose `Content-Range`, `Content-Length` and `ETag` in the bucket's CORS rules for browser access.

## Partition maintenance utilities

These operate on a Hive-partitioned Parquet pyramid (`zoom={z}/...`). All raise `FileNotFoundError` / `NotADirectoryError` on a bad path.

### `prime_parquet`

```python
def prime_parquet(path, *, compression="uncompressed") -> int
```

Convert each `zoom={z}/*.parquet` partition file to a sibling Arrow IPC (`.arrow`) file — the `read_parquet` fast path. Drops the `zoom` column if present. Returns the number of `.arrow` files written. `compression` (kw-only) is one of `{"uncompressed", "lz4", "zstd"}` (else `ValueError`).

### `deprime_parquet`

```python
def deprime_parquet(path) -> int
```

Delete all `zoom={z}/*.arrow` IPC sibling files from a partitioned pyramid. Returns the number deleted.

### `repartition_parquet`

```python
def repartition_parquet(
    path, *, max_file_bytes=500_000_000, compression="zstd", compression_level=3
) -> dict[int, int]
```

Split oversized per-zoom partition files into uniformly named `part_NNN.parquet` files capped at `max_file_bytes` (uncompressed binary). Skips zoom dirs already correctly named and small. Drops the `zoom` column, removes `.arrow` siblings, and writes via temp files then renames. Returns `{zoom: num_parts}`.

```python
from mudm_tools.tiling2d import prime_parquet, deprime_parquet, repartition_parquet

# Re-balance part files, then add IPC fast-path siblings
repartition_parquet("output_dir/", max_file_bytes=250_000_000)
n_arrow = prime_parquet("output_dir/")          # now read_parquet uses the .arrow files
# ... later, to reclaim space:
deprime_parquet("output_dir/")
```

---

## Output structures

### PBF (MVT) — `generate_pbf` / `generate_all`

```text
output_dir/
  metadata.json          # TileJSON 3.0.0 (tilejson, tiles=["{z}/{x}/{y}.pbf"],
                         #   minzoom, maxzoom, bounds, center, vector_layers, tile_count)
  {z}/
    {x}/
      {y}.pbf            # one MVT per non-empty tile; layer id = layer_name
                         #   (default "geojsonLayer"); MVT extent = extent (default 4096)
```

### Tiled Parquet — partitioned (8-col, no `zoom` column)

Produced by the Rust `generate_parquet_native` and `generate_parquet_native_partitioned`, by `generate_all`, and by `generate_parquet(partitioned=True)`:

```text
output_dir/
  zoom=0/
    part_000.mu.parquet
    part_001.mu.parquet  # native: up to 64 parts per zoom (per chunk for
                         #   generate_parquet_native_partitioned)
  zoom=1/
    part_000.mu.parquet
  ...
```

`generate_parquet(partitioned=True)` writes the same tree with parts named `part_NNN.parquet`, rotated by `max_file_bytes`.

Columns: `tile_x`(u16), `tile_y`(u16), `feature_id`(u32), `geom_type`(u8), `positions`(large_binary, `f32` LE world x,y pairs), `indices`(large_binary, `u32` LE seg-index pairs; empty for non-linestrings), `ring_lengths`(list&lt;u32&gt;), `tags`(map&lt;utf8,utf8&gt;).

### Tiled Parquet — single file (9-col, with `zoom` column)

Produced by `generate_parquet(partitioned=False)`, the default. One file, sorted by zoom (one row group per zoom):

```text
output.parquet           # single file
```

Same columns as above **plus** a leading `zoom`(u8) column.

### Primed fast path

`prime_parquet` adds sibling Arrow IPC files inside each partition:

```text
output_dir/
  zoom=0/
    part_000.parquet
    part_000.arrow       # written by prime_parquet; removed by deprime_parquet
```

---

## End-to-end example

The repository ships a complete, runnable script at `src/mudm_tools/examples/tiling_rust.py`. It generates random polygons with `polygen`, builds a `StreamingTileGenerator2D`, adds them with `add_geojson`, then writes and reads either Parquet or PBF.

```bash
# Default: single-file Parquet at tiles_2d.parquet, max-zoom 7
uv run python -m mudm_tools.examples.tiling_rust

# Hive-partitioned Parquet, lower max-zoom
uv run python -m mudm_tools.examples.tiling_rust --max-zoom 6 --partitioned

# PBF vector tiles (writes to tiles/ when the output path ends in .parquet)
uv run python -m mudm_tools.examples.tiling_rust my_data.json --pbf
```

The script accepts `--min-zoom`, `--max-zoom` (default `7`), `--output`, `--partitioned`, `--pbf`, `--no-simplify`, `--buffer` (pixels at extent 4096, default `64`), `--grid-size`, and `--cell-size`. It converts the pixel buffer to normalized space with `buffer = args.buffer / 4096.0` before constructing the generator.

!!! note "Run modules, not file paths"
    Run the example as a module: `python -m mudm_tools.examples.tiling_rust`. The script's own docstring shows a stale `src/mudm/examples/...` path — the real location is `src/mudm_tools/examples/tiling_rust.py`.

---

## See also

- [Python API reference](../reference/python-api.md) — autodoc listings for the `mudm_tools.tiling2d` package and helpers.
- [CLI reference](../reference/cli.md) — `mudm-serve` and the converter CLI (`python -m mudm_tools.converters.cli`).
- [TileJSON reference](../reference/tilejson.md) — the `metadata.json` schema written alongside PBF tiles.
- [3D tiling](3d-tiling.md) — the octree-based pipeline for OBJ meshes.
- [Converters](converters.md) — Xenium / OBJ / GeoJSON converters that drive this pipeline end to end.
- [Legacy pipeline](legacy-pipeline.md) — the original pure-Python `mudm2vt` / `tilewriter` / `tilereader` modules.

## API reference (autodoc)

::: mudm_tools.tiling2d
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.generate_pbf
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.read_pbf
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.generate_parquet
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.read_parquet
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.prime_parquet
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.deprime_parquet
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.repartition_parquet
    options:
      show_root_heading: true
