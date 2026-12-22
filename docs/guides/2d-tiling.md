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
    # (defaults are max_zoom=4, buffer=0.0). buffer is a fraction of a tile's width
    # at each zoom: 64 px of an MVT tile of extent 4096 => 64/4096.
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
| `buffer` | float | `0.0` | Tile buffer as a **fraction of a tile's width**, at each zoom: every tile from zoom 1 down is clipped to its own box widened on each side by `buffer` times its width (the root tile at zoom 0 is not clipped). For PBF, examples pass `buffer=64/4096`, 64 pixels of an MVT tile of extent 4096. Its size in world units at `max_zoom` is in [Features in no tile](#features-in-no-tile). |
| `temp_dir` | str \| None | `None` | Base directory for fragment shard files; falls back to the OS temp dir. Each generator creates a new fragment folder in it, `<temp_dir>/microjson_frags2d_<pid>_<genid>_<nonce>`, and removes it when the generator object is deleted. Use a real disk with room for the layer; see [Temp folder](#temp-folder). |

!!! danger "Add features before you generate"
    Calling any `generate_*` (or the internal `_collect_parquet_data` / `_init_parquet_stream`) method **consumes the single-feature writer**. After that, `add_feature` / `add_geojson` raise `RuntimeError: Cannot add features after generate`, before they take an id. Add everything first, then generate.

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

There are several ways to add features. All ingestion must happen **before** any `generate_*` call. In this guide the batch methods are `add_geojson_files`, `add_parquet_points` and `add_parquet_polygons`: each call writes through shard files of its own and closes the single-feature writer. `add_feature` and `add_geojson` write through the single-feature writer, so `add_geojson` is not a batch method although one call can add many features. The ingest methods may be called in any order before the first `generate_*` call: after a batch call, the next `add_feature` or `add_geojson` opens a new single-feature writer on a new shard file.

### `add_geojson`

Parse a GeoJSON string (a `Feature`, `FeatureCollection`, or bare `Geometry`), project each geometry, clip through the quadtree, and return the list of assigned feature ids.

```python
def add_geojson(self, json_str: str, bounds: tuple[float, float, float, float]) -> list[int]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `json_str` | str | GeoJSON text. Supports `Point`, `MultiPoint`, `LineString`, `MultiLineString`, `Polygon`, `MultiPolygon`, `GeometryCollection`. |
| `bounds` | tuple | World bbox `(xmin, ymin, xmax, ymax)` used for normalization. A degenerate axis (`max == min`) uses span `1.0`. |

**Returns:** `list[int]` — the assigned feature ids. A feature whose geometry produces nothing (see the geometry minimums below) gets no id. When `max_zoom` is above 0, a feature that lies outside the bounds by more than the tile buffer is in the list but is not stored (see [Features in no tile](#features-in-no-tile), also for where a copy of it can remain).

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

**Returns:** `list[int]` — assigned feature ids, **sorted ascending**. When `max_zoom` is above 0, a feature that lies outside the bounds by more than the tile buffer is in the list but is not stored (see [Features in no tile](#features-in-no-tile), also for where a copy of it can remain).

```python
fids = gen.add_geojson_files(
    ["roi_001.geojson", "roi_002.geojson", "roi_003.geojson"],
    (0.0, 0.0, 10000.0, 10000.0),
)
```

!!! warning "No point decimation here"
    Unlike `add_geojson`, this bulk path does **not** apply point decimation — every point is kept at every zoom. Ids are deterministic for a given list of files: each file's ids start where the previous file's end, in the order of `paths`, and every feature in a file takes one id, in file order. The returned list is sorted and leaves a gap for a feature whose geometry produced nothing. Such a feature has no tags and is not counted by `last_dropped_count()`; a feature outside the bounds is not a gap. Internally this closes the single-feature writer (a later `add_feature` or `add_geojson` opens a new one); each worker thread then writes its own series of shard files. If the ids would pass the limit on feature ids the call raises `ValueError` (see [Feature ids](#feature-ids)).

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

**Returns:** `int` — the assigned feature id (sequential, starting at `0`). When `max_zoom` is above 0, a feature that lies outside the bounds by more than the tile buffer gets its id but is not stored; `last_dropped_count()` is then 1, and nothing is printed (see [Features in no tile](#features-in-no-tile), also for where a copy of it can remain).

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
    self, path, x_col, y_col, prop_col, prop_name, layer_type, bounds, coord_scale=1.0,
    int_tags=None,
) -> int
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str | — | Parquet file path. |
| `x_col`, `y_col` | str | — | Coordinate columns (`Float32` or `Float64`; any other type raises `ValueError`). |
| `prop_col` | str | — | Source column for a string property; a column that is not in the file is ignored. Accepts `String`, `LargeString`, `Binary` (utf8-decoded), or a dictionary-encoded string column; any other type raises `ValueError`. |
| `prop_name` | str | — | Tag key under which the `prop_col` value is stored. |
| `layer_type` | str | — | Value stored under the **fixed** tag key `'layer_type'`. |
| `bounds` | tuple | — | World bbox `(xmin, ymin, xmax, ymax)` **after** scaling. |
| `coord_scale` | float | `1.0` | Multiply raw coordinates by this before normalization (e.g. `1 / um_per_px`). |
| `int_tags` | list \| None | `None` | Integer tags: a list of `(column, tag_name, scale)`, each giving every point the tag `tag_name` with the integer `round(value / scale)` of its row's value in `column`. See [Integer tags](#integer-tags). |

**Returns:** `int` — the number of ids assigned: one for each row whose x and y are not null. When `max_zoom` is above 0, a point outside the bounds by more than the tile buffer, or with a coordinate that is NaN or infinite, gets an id and is counted here but is not stored (see [Features in no tile](#features-in-no-tile), also for where a copy of it can remain).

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

#### Integer tags

`int_tags` gives the points numeric properties, stored as integers in a unit you choose. For each entry `(column, tag_name, scale)`, a point gets the tag `tag_name` with the integer `round(value / scale)`, where `value` is the row's value in `column`. Halves round away from zero: 2.5 becomes 3 and -2.5 becomes -3. `scale` is one unit of the integer in the column's unit, so a column in micrometres with `scale=0.1` is stored in tenths of a micrometre.

```python
count = gen.add_parquet_points(
    "spots.parquet",
    "x", "y",                     # coordinate columns
    "gene", "gene",               # prop_col -> tag key "gene"
    "spots",                      # stored under tag key "layer_type"
    (0.0, 0.0, 8192.0, 8192.0),
    int_tags=[("z_um", "z", 0.1), ("score", "qv", 0.1)],
)
```

Here a row with `z_um` 12.34 and `score` -0.4 gives a point with the tags `[('layer_type', 'spots'), ('gene', <its gene>), ('z', 123), ('qv', -4)]`: the layer, the property, then the int tags in the order of the list.

- `column` is a `Float32`, `Float64`, `Int8` to `Int64` or `UInt8` to `UInt64` column. The division is done in double precision; with `scale` 1, an integer column's values are kept exactly.
- A null, NaN or infinite value, or a result outside the range of a signed 64-bit integer, leaves that tag off that point. The point and its other tags are stored as usual.
- In the vector tiles the tag is an integer property, encoded as an integer property of a GeoJSON feature is. In the feature table (Parquet) the `tags` map holds the integer as decimal text, such as `"123"` or `"-4"`. A point without the tag has no entry for it.
- The call raises `ValueError` before it takes an id or writes anything, when `int_tags` is not a list of `(str, str, number)` tuples, when a column is not in the file or has another type, when a `scale` is not finite and above 0, or when a `tag_name` is empty, is `'layer_type'`, equals `prop_name` or appears twice. A refused call changes nothing: `feature_count` and `dropped_count()` stay as they were, `last_dropped_count()` is 0 as after any call that drops nothing, and a later valid call works.
- With `int_tags=None` or an empty list, the call writes the same files as without the argument.

The integers travel in the point's fragment records: a record with int tags is 4 bytes longer, plus 1 byte a tag and 8 bytes a value present. They are not put in the dictionary of `prop_col`, so how many distinct values they take costs no memory.

There is no float form: a float that differs at almost every point puts a value of its own in the tile for almost every feature, which about doubles the size of a vector tile, while integers in a coarse unit repeat from point to point.

A reader learns the unit of an integer tag from the layer's `tag_scales` in the dataset's descriptor, `{"z": 0.1, "qv": 0.1}` for the call above. The 2D viewer then shows `z` 123 as `z: 12.3`. See [Per-plane vector source](../reference/tilejson.md#per-plane-vector-source).

#### Points per plane

A z-stack's points can also be tiled plane by plane, beside the plain vector tiles that hold every plane's points together. Give each plane with points a generator of its own, and write its tiles to `vectors_planes/<plane token>/`, the token the rasters use (`z000`, `z001`, …). A plane without points gets no folder. Each feature's MVT layer name, or else its `layer_type`, must be the layer's id, as in the plain tiles.

```python
import os
from mudm_tools._rs import StreamingTileGenerator2D

bounds = (0.0, 0.0, 1024.0, 1024.0)
for d, path in enumerate(["plane0.parquet", "plane1.parquet", "plane2.parquet"]):
    if not os.path.exists(path):                 # this plane has no points: no folder
        continue
    gen = StreamingTileGenerator2D(min_zoom=2, max_zoom=4, buffer=64 / 4096)
    gen.add_parquet_points(
        path, "x", "y", "gene", "gene_name", "points", bounds,
        int_tags=[("z_um", "z", 0.1), ("score", "qv", 0.1)],
    )
    out = f"dataset/vectors_planes/z{d:03d}"
    os.makedirs(out, exist_ok=True)
    gen.generate_pbf(out, bounds, 4096, True, "points")
```

Then list the per-plane source in the descriptor: the `vectors_planes` block of `metadata.json`, or a second vector asset with `mudm:per_plane_of` in a TileJSON for muDM, as in the [TileJSON reference](../reference/tilejson.md#per-plane-vector-source), which also says what the 2D viewer does with it.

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
| `id_col` | str | — | Polygon identifier column. Accepts `Int32`, `Int64`, `String`, `Binary` (utf8), `LargeString` or a dictionary-encoded string column, stringified; any other type raises `ValueError`. |
| `x_col`, `y_col` | str | — | Vertex coordinate columns (`Float32`/`Float64`; any other type raises `ValueError`). |
| `layer_type` | str | — | Value for the `'layer_type'` tag. |
| `bounds` | tuple | — | World bbox `(xmin, ymin, xmax, ymax)` **after** scaling. |
| `coord_scale` | float | `1.0` | Multiply raw coords before normalization. |
| `ring_col` | str \| None | `None` | Column that numbers the rings of one id. With it, a run also ends where this value changes, so each ring becomes its own feature. See below. |

**Returns:** `int` — the number of polygons that got an id (runs with ≥ 3 vertices). When `max_zoom` is above 0, a polygon wholly outside the bounds by more than the tile buffer is counted here but is not stored (see [Features in no tile](#features-in-no-tile), also for where a copy of it can remain).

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

### Features in no tile

A feature is stored when it has a fragment with coordinates at `max_zoom`. A feature that is given an id but has no such fragment is in no tile, and it is dropped. It keeps its id and its place in what the ingest call returns, and the features after it keep their ids. Nothing is moved into the bounds.

With `max_zoom` above 0 and `min_zoom` at most `max_zoom`, a feature is dropped when it lies outside the bounds by more than the tile buffer, when it is a point with a coordinate that is NaN or infinite, or when it has no coordinates at all (a feature given to `add_feature` with an empty `xy`, say). A line or polygon with some coordinates that are not finite among finite ones can be dropped or stored.

The tile buffer here is that of a tile at `max_zoom`: `buffer` times the width of such a tile. In world units that is `buffer * (xmax - xmin) / 2^max_zoom` along x and `buffer * (ymax - ymin) / 2^max_zoom` along y; in the `[0,1]` coordinates that `add_feature` takes, it is `buffer / 2^max_zoom`. For example, with bounds `(0, 0, 8192, 8192)`, `max_zoom` 5 and `buffer=64/4096`, a tile at zoom 5 is 256 units wide and the tile buffer is 4 units: a point at `(-3.9, 100)` is stored, and one at `(-4.1, 100)` is dropped.

With those settings, these are not dropped:

- A point thinned out at coarser zooms (see [Point decimation](#add_geojson)). Points are thinned only below `max_zoom`, so every point inside the bounds has a fragment there.
- A point exactly on the far edge of the bounds (`x == xmax` or `y == ymax`), or outside them by less than the tile buffer.
- A polygon or line that crosses the edge of the bounds. Its part inside is stored.

```python
def dropped_count(self) -> int
def last_dropped_count(self) -> int
```

`last_dropped_count()` returns the number of features of the latest ingest call that were dropped; after `add_feature` it is 0 or 1. `dropped_count()` returns the sum over every ingest call of the generator. A call that raises adds nothing to `dropped_count()` and leaves `last_dropped_count()` at 0. The features a call stored are its returned count, or the length of its returned list, minus `last_dropped_count()` read right after the call.

A call of `add_geojson` or of a batch method (`add_geojson_files`, `add_parquet_points`, `add_parquet_polygons`) that dropped at least one feature prints one line to stderr when its work is done. The two Parquet methods name the layer (their `layer_type`):

```text
[ingest] WARNING: layer 'pts': 8 of 10 features are in no tile at zoom 2 (outside the bounds by more than the tile buffer, a coordinate that is not finite, or no coordinates); they keep their ids and are not stored
```

The two GeoJSON methods print the same line without the `layer 'pts': ` part. The second number is the number of ids the call returned: the returned count for the Parquet methods, the length of the returned list for the GeoJSON methods. `add_feature` prints nothing, because a loop over it would print a line per feature; read `last_dropped_count()` instead. A call that dropped nothing prints nothing.

Which features are dropped depends only on their fragments at `max_zoom`, so it is the same for every `min_zoom` up to `max_zoom`. A fragment at a coarser zoom does not count. A dropped feature can still have such fragments, and with them tiles and Parquet rows at coarser zooms; they do not count as stored:

- With `min_zoom` 0 the root tile 0/0/0 is not clipped. A dropped line or polygon that has coordinates is written there unclipped, so it is in the root tile and in the zoom-0 rows of the Parquet output.
- With `min_zoom` 0 a dropped point is there too, unless it is thinned at zoom 0. `add_geojson` and `add_parquet_points` thin points at the zooms below `max_zoom`, so from these two methods a dropped point is at zoom 0 only when its id is a multiple of `2^max_zoom`. `add_feature` and `add_geojson_files` keep every point at every zoom (`add_parquet_polygons` adds no points).
- A tile at a coarser zoom is wider, and so is its buffer. A feature just beyond the tile buffer at `max_zoom` can still be within it at a coarser zoom, and then it is in that zoom's tiles and rows when that zoom is `min_zoom` or deeper (a point, unless it is thinned there).
- A feature without coordinates is in no tile and has no Parquet row at any zoom.

So with `min_zoom` 0, when every dropped feature is a line or polygon with coordinates, the distinct feature ids over all zooms of the Parquet output number the stored features plus the dropped ones (`dropped_count()`). The stored features are the feature ids of the Parquet rows at `max_zoom`.

With `max_zoom` 0 the root tile is the tile at `max_zoom`, and it is not clipped: a feature outside the bounds or with a coordinate that is not finite is stored there, and only a feature without coordinates is dropped. With `min_zoom` above `max_zoom` no feature has a fragment, and every feature is dropped.

The `xenium` and `geojson` converters declare the stored count and record the dropped one beside it as `dropped_count` when it is above 0 (see [Converters](converters.md)).

### Feature ids

Feature ids are unsigned 64-bit integers and start at `0`. One generator holds at most 9,007,199,254,740,991 features (2^53 − 1), counted over all its ingest calls together. Every id is below that number, so it is exact in JSON and in a JavaScript number. Every ingest method checks, before it writes a batch, that the ids it is about to assign stay below the limit, and raises `ValueError` if not, with the message `feature ids exhausted: <next id> + <ids to assign> exceeds 9007199254740991`. If the error comes after the call has written fragments, the generator is unusable (see [When an ingest fails](#when-an-ingest-fails)).

Ids are deterministic for a given input: the same file ingested into a fresh generator gets the same ids on every run. This matters because point decimation (see [`add_geojson`](#add_geojson)) keeps a point by its id.

A feature that is in no tile keeps its id, and the ids of the features after it do not move (see [Features in no tile](#features-in-no-tile)). Its id is then not in the tiles or the Parquet rows of `max_zoom`.

### When an ingest fails

An ingest call that fails after it has started writing fragments leaves part of that call's fragments in the generator's fragment folder. The generator is then unusable: every later ingest or `generate_*` call raises `RuntimeError`, naming the first failure. Create a new `StreamingTileGenerator2D` and ingest again. A record batch of a Parquet file that cannot be read raises `OSError` in `add_parquet_points` and `add_parquet_polygons`; when it comes after earlier rows of the file were written, it is such a failure. A `ValueError` raised before anything is written, such as a `ring_col` or coordinate column of an unsupported type, leaves the generator as it was. A missing input file, or a missing coordinate or id column, in `add_parquet_points` or `add_parquet_polygons` does not: it raises `PanicException` (which `except Exception` does not catch) after the call's fragment files were created, and every later `generate_*` call then fails with `OSError`. Create a new generator in that case too.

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
| `feature_id` | `UInt64` | Files written by earlier versions hold `UInt32`. |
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

    A fragment is counted 4 bytes larger than in versions with 32-bit feature ids (a point: 81 bytes instead of 77). A `max_batch_bytes` that an earlier version accepted with less than about 5% to spare over the largest tile can therefore raise `ceiling_floor` now; the remedy is the one the message names.

### Parquet

Ingest starts a new shard file whenever the one it is writing passes about 256 MiB of estimate. `generate_parquet_native_partitioned` reads whole shard files in chunks and writes each chunk's rows before it reads the next. The rows built from a chunk come on top of its fragments, so the generator allows three times a chunk's estimate for the two together: a chunk takes shard files while their estimates add up to no more than a third of `max_batch_bytes`. A layer whose estimate is at most a third of the budget is one chunk, and then the part files are the same on every run.

A shard file is never split, so a chunk is at least one shard file. A budget below about three times the 256 MiB at which shard files are rotated (about 768 MiB) therefore cannot be honoured: a chunk of one full shard file needs more. The part files written from a chunk are the rows of its tiles (up to 64 per zoom, numbered on from the previous chunk's); a smaller budget gives more chunks, and so more, smaller part files.

`generate_parquet_native` and [`generate_all`](#generate_all) read the whole layer at once and ignore any budget. For large layers use `generate_pbf` and `generate_parquet_native_partitioned`.

### Point properties

`add_parquet_points` stores each point's property as a 4-byte code, and keeps one dictionary of the distinct values for the call. No per-point record is kept, so ingest memory does not grow with the number of points. It does grow with the number of distinct values: use a categorical property (a name out of a few thousand), not a value that is unique per point. See [`add_parquet_points`](#add_parquet_points). [Integer tags](#integer-tags) are stored with each point, not in a dictionary, so they may differ at every point: a fragment with them is counted 16 bytes larger in the estimate, plus 16 bytes a tag.

### Temp folder

Fragments live in `<temp_dir>/microjson_frags2d_<pid>_<genid>_<nonce>` (see the [constructor](#constructor-parameters)). Each generator creates a new folder; if the name exists already it tries another nonce, so it never takes over an existing folder. The folder, with its shard and bucket files, is removed when the generator object is deleted. A process that is killed before that leaves it behind. No later generator reuses such a folder; once that process has ended, you can delete it.

- Put `temp_dir` on a real disk. On a memory-backed temp folder, everything written there counts as memory, which defeats the budget.
- A layer over the vector-tile budget is on disk twice while `generate_pbf` runs: as shard files and as bucket files. Leave room for both.
- A fragment record holds its feature id in 8 bytes, so it is 4 bytes larger than in versions with 32-bit ids, before compression.

Ids are unsigned 64-bit integers; see [Feature ids](#feature-ids). [`attach_tags_by_id`](#attach_tags_by_id) is for polygon and GeoJSON features, whose tags are stored per feature; it does not apply to point layers.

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

A 2D pyramid is normally one file per tile (`raster/{z}/{x}/{y}.jpg`, `vectors/{z}/{x}/{y}.pbf`). A gigapixel image is hundreds of thousands of files, which is slow to copy, sync and list on object storage. A [PMTiles](https://github.com/protomaps/PMTiles) v3 archive holds the same tiles in one file that a client reads by HTTP byte ranges. An image tile inside is exactly the file that was in the tree; a vector tile is that file gzip-compressed, and the archive's header says so. Unpacking restores an identical tree. Both layouts stay valid; a packed asset says so with `media_type: application/vnd.pmtiles` and keeps the template it replaced in `mudm:tree` (see the [TileJSON reference](../reference/tilejson.md#2d-raster-and-vector-assets)).

**When it packs by default.** In `mudm-pipelines`, the slide importer packs each pyramid and `mudm_pipelines.regions.attach_vectors` packs a region layer when its raster is already packed; screenshots and scan series keep their trees, and `--archive all` or `--archive none` overrides. Stacks (one archive per slice) are supported but never the default.

**Command line.**

```bash
mudm-pack --2d path/to/dataset            # trees -> raster.pmtiles, vectors.pmtiles
mudm-pack --2d --keep-tree path/to/dataset  # keep the trees beside the archives
mudm-pack --2d --stacks path/to/dataset     # also pack z-stacks, one archive per slice
mudm-pack --2d --unpack path/to/dataset     # restore the trees
```

It prints `packed: <dir>`, `unpacked: <dir>` or `unchanged: <dir>` per dataset, or `failed: <dir> <ExceptionClass>` for a dataset that could not be converted (the other datasets are still processed and the exit status is 1). The same operations are `mudm_tools.tiling2d.pack_dataset`, `unpack_dataset`, and `write_archive(tree, archive, tile_type=...)` for one tree, with `read_archive_tile` and `archive_header` to read. `read_archive_tile` returns a tile as the tree held it, decompressed when the archive stores it compressed.

**Disk space.** The `pmtiles` writer buffers the tile data in a temporary file in the system temporary folder (`TMPDIR`, possibly another volume than the dataset), so packing a large pyramid needs free space for about the tree plus twice the archive at its peak.

**Serving.** The server must honour single HTTP byte ranges (`Range: bytes=a-b` answered with `206`); `mudm-serve` does. The file must be served as stored bytes, never with a `Content-Encoding`: a reader addresses tiles by their offsets in the stored file.

**Tile compression.** Image tiles (PNG, JPEG) are stored as they were, with tile compression `NONE` in the archive's header. Vector tiles are stored gzip-compressed, with `GZIP` in the header, so a tile travels compressed although the range response is not. Packing the same tiles gives the same archive on one machine; another zlib build may compress to other bytes. A vector tile that is gzip-compressed in the tree already is refused (`ValueError` naming the file). Readers go by the header: the vendored JavaScript reader and `read_archive_tile` return the plain tile, and archives written before 0.6.9, which hold vector tiles uncompressed, stay readable; to compress such an archive, unpack it and pack it again. A reader that returns tiles as stored, such as `Reader.get` of the Python `pmtiles` package, hands back the gzip bytes: decompress them when the header says `GZIP`.

**In the viewer.** The 2D viewer recognises an asset path ending in `.pmtiles` and reads it by byte ranges through a vendored copy of the `pmtiles` JavaScript reader (`js/vendor/pmtiles.js`, BSD-3-Clause): raster archives become the base or channel tile layers, and a vector archive is read tile by tile from the archive and given to the vector layer. Each asset is read in its own layout, tree or archive. For a z-stack drawn from its tiles, with up to four channels on, the tiles of the slice before and the slice after the one on show are read ahead. On the default page this holds for archives as for trees, and a step to a slice read ahead draws the tiles already read. On the Leaflet page (`leaflet.html`) the read-ahead of a tree fills the browser's cache; for an archive it loads the archive's header and directories, and the step asks for the tiles again.

**Object storage.** An archive is one object: upload it as is, set a long `Cache-Control`, allow `Range` requests and expose `Content-Range`, `Content-Length` and `ETag` in the bucket's CORS rules for browser access.

## OME-Zarr images

A tile pyramid shows the image as someone chose to render it: 8-bit PNG or JPEG tiles, the display window baked in. An **OME-Zarr store** keeps the source's stored values instead: the source's data type (`uint8`, `uint16` or `float32`), every channel, and a pyramid of 2x2 means. A tool that opens the store reads measurements, not display values.

A store is a second carrier for the same image. It sits beside the picture tiles in the descriptor, and nothing is removed: a dataset keeps its tile pyramid, and the store adds the values. The store is a plain OME-Zarr 0.5 image (Zarr v3) that zarr-python and other 0.5 readers open without knowing muDM.

Writing and reading regions need the `zarr` extra:

```bash
pip install "mudm-tools[zarr]"
```

The describer and the linker read plain JSON and need no extra. `open_ome_tiff` needs `tifffile` (installed by the `xenium` extra, or `pip install tifffile`), and a tiled or compressed TIFF is read through tifffile's Zarr view, which needs the `zarr` extra as well.

### The asset

The descriptor lists a store as one `role: "raster"` asset per channel, all pointing at the same store:

```json
{
  "role": "raster",
  "href": "raster/image.ome.zarr",
  "media_type": "application/vnd.ome.zarr",
  "channel": "nuclei", "title": "nuclei", "is_default": true,
  "image_size_px": [50000, 40000],
  "max_zoom": 8,
  "mudm:channel_index": 0,
  "mudm:window": [120, 4200],
  "mudm:color": "ffffff"
}
```

| Member | Meaning |
|---|---|
| `href` | The store's group folder, relative to the descriptor's folder. |
| `media_type` | `application/vnd.ome.zarr`. |
| `channel`, `title`, `is_default` | As on a tile-pyramid asset. |
| `image_size_px` | `[columns, rows]` of the store's finest level. |
| `max_zoom` | The zoom at which one pixel of the finest level is one map pixel: `max(0, ceil(log2(max(columns, rows) / 256)))`, the rule the tile pyramids use. When the image is also listed as tiles, both carry the same value. For a store whose levels halve, as this writer's do, dataset `i` of the store is zoom `max_zoom - i`. |
| `mudm:channel_index` | The index on the store's channel axis. Give it when the store has more than one channel: `read_ome_zarr_region` then requires it, while the 2D viewer, without it, takes the asset's position among the assets with the same `href`, in descriptor order. |
| `mudm:window` | The display window `[low, high]` in stored units. For `uint8` stores it is informative: the input range that was mapped onto 0..255, present only when the caller gave one. For the other types the writer always sets it, and the store's `omero` block holds the same window. |
| `mudm:color` | `rrggbb`, the channel's colour. |

There is no `tile_size` and no `mudm:tree`: the store's own metadata gives levels, sizes and chunks. Readers select raster assets by `media_type`; a reader that treats every raster asset as tiles misreads a store. The members are also listed in the [TileJSON reference](../reference/tilejson.md#2d-raster-and-vector-assets).

A reader that wants picture tiles should select raster assets by `media_type`. Store assets are raster assets too and, linked with `first=True`, they come before the tile assets.

### Placement

The descriptor places the image and the store describes itself. Pixel (column, row) of the store's finest level (dataset `0`) is pixel (column, row) of the descriptor's frame, the frame the vector layers use. The store's own level-0 `scale` and `translation` are reported, not applied: the pixel size comes from the descriptor's `multiscale` (else `mudm:um_per_px`, else the store's own scale). A coarser level is placed by the ratio of its scale to level 0's, and its pixels start at multiples of that ratio. For a store this writer makes, the store and the descriptor agree.

### The store the writer makes

`write_ome_zarr_image` writes under `<dataset>/<subdir>/<store_name>/`, by default `raster/image.ome.zarr/`:

```text
zarr.json                      the group: attributes.ome (version, multiscales, omero)
0/zarr.json, 0/c/<c>/<Y>/<X>   dataset "0": the finest level, array (C, rows, columns), one file per shard
1/...                          dataset "1": half the rows and columns
<k>/...                        the coarsest level: both image axes fit one chunk
```

- **Pyramid.** Each level is the 2x2 mean of the finer one until both image axes fit one chunk. Integers are rounded half to even, and an odd side is padded by repeating its last pixel. A stack reduces rows and columns only.
- **Arrays.** Zarr v3, in the source's data type, shape `(C, rows, columns)` with `dimension_names` `["c", "y", "x"]`, or `(C, Z, rows, columns)` with `["c", "z", "y", "x"]` for a stack. The inner chunk is one channel (and one slice) by 512 by 512 pixels, clamped to the level. `fill_value` is 0.
- **Shards.** 16 by 16 inner chunks, so 8,192 pixels a side, clamped to the level's chunk count. The shard index is at the start of the file, so a reader asks for it with an ordinary range from byte 0, never a suffix range.
- **No holes.** Every shard file exists, also one whose chunks are all zero.
- **Codec.** `"blosc"` (the default: zstd, level 5, byte shuffle), `"gzip"` (level 6) or `None` (no compression).
- **Lossless.** No stored value is changed. A source region whose data type differs from the declared one raises an error; nothing is cast silently.
- **Group attributes.** `ome.version` is `"0.5"`. One multiscale has the axes `c`, optional `z`, `y` and `x` (space, unit `micrometer`), and per dataset a `scale` (`um_per_px * 2^i` on `y` and `x`) and a `translation` of `um_per_px * (2^i - 1) / 2` (zero for dataset 0, half a pixel of the finest level for dataset 1, and so on). `ome.omero.channels` holds each channel's `label`, `color`, `active` (the default channel) and `window` (`min`, `max`, `start`, `end`).

**Windows.** A channel without a given window gets the 1st and 99.9th percentile of its non-zero, finite pixels, read from the coarsest level whose longer side is at least 1,024 pixels (the finest level for a smaller image). A stack's window is computed from at most 8 evenly spaced slices of that level. A constant or all-zero channel falls back to the data type's range (`float32`: 0 to 1). A `uint8` channel is shown as stored, because its values are already mapped onto 0..255: its `omero` window is `start` 0 and `end` 255 (`min` 0, `max` 255), whatever window you give, and no percentile is computed. A window you give for it goes into the asset's `mudm:window` only, as the informative input range, and the describer never emits `mudm:window` for `uint8`. For `uint16` and `float32`, a given or computed window is in the store's `omero` block and on the asset. The `omero` `min` and `max` are widened where needed so the window lies inside them.

**Why these sizes.** For an invented image of 50,000 by 50,000 pixels with 40 `uint16` channels (200 GB at full resolution, about 267 GB with the pyramid):

| Layout | Files | Note |
|---|---|---|
| unsharded, chunks of 512 | about 512,000 | the file-count problem PMTiles was adopted to remove |
| shards of 8,192 (the default) | about 3,000 | a shard is at most 128 MiB uncompressed (`uint16`), 256 MiB (`float32`) |
| one shard per channel and level | 320 | a shard of 5 GB must be assembled in memory to be written |

Chunks of 512 give 12 to 20 chunks per channel for a 1920 by 1080 window. Chunks of 256 would be four times the requests, and chunks of 1,024 give fewer requests but 2 MiB each, with more of every chunk off screen. Shards of 8,192 cut the file count by two orders of magnitude and bound the writer's memory by one shard. Both sizes are parameters (`chunk`, `shard_chunks`).

### The functions

All six are importable from `mudm_tools.tiling2d`:

```python
from mudm_tools.tiling2d import (
    write_ome_zarr_image, open_zarr_image, open_ome_tiff,
    describe_ome_zarr_image, link_ome_zarr_image, read_ome_zarr_region,
)
```

**`write_ome_zarr_image(dataset_dir, channels, *, um_per_px, ...)`** writes the store and returns one asset dict per channel, in order. `channels` maps path-safe names (lower-case letters, digits and `-`) to planes `(rows, columns)` or stacks `(slices, rows, columns)` of one shape and data type: NumPy arrays, or lazy sources with `shape`, `dtype` and basic slicing. A stack needs `z_spacing_um`, and a plane refuses it. The writer asks a source only for regions of at most one shard, so memory is a small multiple of one shard per worker whatever the image size. The other parameters are `windows`, `colors` (`rrggbb`), `default` (the default channel, else the first), `chunk=512`, `shard_chunks=16` (`None`: unsharded), `subdir="raster"`, `store_name="image.ome.zarr"`, `name`, `codec="blosc"` and `workers=1` (more than 1 writes shards in threads, so a source must then be safe to slice from several threads). The arguments are checked before the folder is touched; a source region of another data type, or any failure mid-write, leaves a partial store in place of the old one. An existing store at that path is replaced; any other non-empty folder there is refused. The writer also refuses folder names that would leave the dataset folder.

```python
import numpy as np
from mudm_tools.tiling2d import write_ome_zarr_image

rng = np.random.default_rng(0)
channels = {
    "nuclei": rng.integers(0, 4000, (700, 900), dtype=np.uint16),
    "marker-a": rng.integers(0, 900, (700, 900), dtype=np.uint16),
}
assets = write_ome_zarr_image("dataset", channels, um_per_px=0.5, default="nuclei")
print(assets[0]["href"], assets[0]["image_size_px"], assets[0]["max_zoom"])
# raster/image.ome.zarr [900, 700] 2
```

**`open_ome_tiff(paths)`** opens one multi-channel OME-TIFF, or several single-channel TIFFs of one size, as lazily read channels. **`open_zarr_image(group_dir)`** does the same for an existing OME-Zarr image, whatever its version or codec zarr-python reads. Both return `(channels, meta)`: `channels` is a dict with one lazy view per channel, with `shape`, `dtype` and slicing, ready for `write_ome_zarr_image`. The keys are path-safe forms of the channel names (for example `"Marker A"` becomes `"marker-a"`), and `meta["names"]` keeps the names as found. `meta["um_per_px"]` and `meta["z_spacing_um"]` are in micrometres, or `None` when the source has no unit. A region read costs memory in proportion to the region. Only the full-resolution series of a TIFF is read.

```python
from mudm_tools.tiling2d import open_ome_tiff, write_ome_zarr_image

channels, meta = open_ome_tiff("scan.ome.tif")
print(list(channels), meta["names"], meta["um_per_px"])
# ['marker-a', 'marker-b'] ['Marker A', 'Marker B'] 0.25
write_ome_zarr_image("dataset", channels, um_per_px=meta["um_per_px"])
```

**`describe_ome_zarr_image(group_dir, href)`** reads a store's plain JSON, writes nothing, and returns the descriptor parts: `assets`, `image_size_px`, `max_zoom`, `um_per_px`, `bounds`, `slice_count`, `z_spacing_um` and `origin_um`. It reads stores from other producers too: OME-NGFF 0.4 on Zarr v2 and 0.5 on Zarr v3, with `y, x` only or `[t] [c] [z] y x` (a `t` axis of size 1, a `z` axis of size 1 ignored), with or without an `omero` block, and with an axis unit other than micrometre. A channel is named by its `omero` label, else `c0`, `c1`, and so on; the `active` channels are the defaults, else the first. A store without an axis unit is described with `um_per_px` `None`. It raises `ValueError` for a group without multiscales, a rank outside 2 to 5, a time axis above size 1, unequal `x` and `y` scales, or a unit it cannot convert to micrometres.

**`link_ome_zarr_image(dataset_dir, href, *, first=False)`** lists the store at `dataset_dir / href` in the dataset's `tilejson.json` and returns the store's assets. `href` is relative to the dataset folder. The store's assets go after the last raster asset, or before the first with `first=True`, or at the end when there is no raster asset. No other asset is changed, and the store's assets keep their own `is_default` marks. Linking twice changes nothing. A size mismatch with a tile raster asset raises `ValueError` before the file is touched, and a dataset without `tilejson.json` raises an error naming the file.

This example makes its own folder, `linked`, holding a `tilejson.json` and a 400 x 300 store at 1 micrometre a pixel:

```python
import json
from pathlib import Path

import numpy as np
from mudm_tools.tiling2d import (
    describe_ome_zarr_image,
    link_ome_zarr_image,
    write_ome_zarr_image,
)

folder = Path("linked")
folder.mkdir(exist_ok=True)
(folder / "tilejson.json").write_text(json.dumps({"tilejson": "3.0.0", "assets": []}))
plane = np.arange(300 * 400, dtype=np.uint16).reshape(300, 400)
write_ome_zarr_image(folder, {"nuclei": plane}, um_per_px=1.0)

found = describe_ome_zarr_image(folder / "raster/image.ome.zarr", "raster/image.ome.zarr")
print(found["image_size_px"], found["max_zoom"], found["um_per_px"], found["bounds"])
# [400, 300] 1 1.0 [0, 0, 400.0, 300.0]
linked = link_ome_zarr_image(folder, "raster/image.ome.zarr")
print([a["channel"] for a in linked])
# ['nuclei']
```

**`read_ome_zarr_region(dataset_dir, asset, *, level=0, rows=slice(None), columns=slice(None), bounds_um=None, z=0)`** returns the stored values of the asset's channel for a region of one level, as an array `(rows, columns)` in the stored data type. It is the next part's subject.

### Reading pixel values

An agent or tool that knows only the descriptor reads values like this. Take a dataset whose `tilejson.json` lists a store (here with the pixel size in `multiscale`, as a dataset's builder writes it):

```json
{
  "tilejson": "3.0.0",
  "multiscale": {"coordinateTransformations": [{"type": "scale", "scale": [0.5, 0.5]}]},
  "assets": [
    {"role": "raster", "href": "raster/image.ome.zarr", "media_type": "application/vnd.ome.zarr",
     "channel": "nuclei", "is_default": true, "image_size_px": [1000, 600], "max_zoom": 2,
     "mudm:channel_index": 0, "mudm:color": "ffffff"},
    {"role": "raster", "href": "raster/image.ome.zarr", "media_type": "application/vnd.ome.zarr",
     "channel": "membrane", "is_default": false, "image_size_px": [1000, 600], "max_zoom": 2,
     "mudm:channel_index": 1, "mudm:color": "00ffff"}
  ]
}
```

**With plain zarr-python.** Select the assets by `media_type`, open the asset's `href` as a Zarr group, read the finest dataset's path and the axis order from the store's `multiscales`, and index the finest dataset by the channel index, then rows and columns (`[c, rows, columns]` for a plane, `[c, z, rows, columns]` for a stack):

```python
import json
from pathlib import Path

import zarr

dataset = Path("dataset")
descriptor = json.loads((dataset / "tilejson.json").read_text())
store_assets = [a for a in descriptor["assets"] if a.get("media_type") == "application/vnd.ome.zarr"]
asset = next(a for a in store_assets if a["channel"] == "membrane")

group = zarr.open_group(dataset / asset["href"], mode="r")
multiscale = group.attrs["ome"]["multiscales"][0]  # OME-Zarr 0.4 on Zarr v2: group.attrs["multiscales"][0]
axes = [a["name"] for a in multiscale["axes"]]     # ["c", "y", "x"], or ["c", "z", "y", "x"] for a stack
finest = group[multiscale["datasets"][0]["path"]]
c = asset["mudm:channel_index"]
if axes == ["c", "y", "x"]:
    box = finest[c, 100:228, 200:328]              # rows 100..227, columns 200..327
else:
    box = finest[c, 0, 100:228, 200:328]           # the same box in slice 0 of a stack
print(finest.shape, box.shape, box.dtype)
# (2, 600, 1000) (128, 128) uint16
```

`read_ome_zarr_region` does this for any listed store, whatever its axes, paths or version (next). For a store this writer makes, dataset `i` is zoom `max_zoom - i` and holds half the rows and columns of dataset `i - 1`; the levels of another producer's store may differ, so read each dataset's `scale`.

**With `read_ome_zarr_region`.** The same region is given in micrometres, the frame the vector features are in, so "the pixels under this feature's box" is one call:

```python
import json
from pathlib import Path

from mudm_tools.tiling2d import read_ome_zarr_region

dataset = Path("dataset")
descriptor = json.loads((dataset / "tilejson.json").read_text())
asset = next(a for a in descriptor["assets"] if a["channel"] == "membrane")

# xmin, ymin, xmax, ymax in micrometres: columns 200..327, rows 100..227 at 0.5 um per pixel
box = read_ome_zarr_region(dataset, asset, bounds_um=(100, 50, 164, 114))
print(box.shape, box.dtype)
# (128, 128) uint16

coarse = read_ome_zarr_region(dataset, asset, level=1, rows=slice(0, 50), columns=slice(0, 100))
print(coarse.shape)
# (50, 100)
```

The rules of `read_ome_zarr_region`:

- The channel is the asset's `mudm:channel_index`, which may be left out only when the store has one channel; with several, a missing index raises `ValueError`. `z` picks the slice of a stack (0 for a plane).
- Give a region as `rows` and `columns` slices of the level's pixels (step 1), or as `bounds_um`, not both. `bounds_um` covers pixels `floor(min / p)` to `ceil(max / p)`, where `p` is the level's pixel size in micrometres. The pixel size comes from the dataset's descriptor, else from the store; with neither a `scale` nor `mudm:um_per_px` in the descriptor the store's own scale is used (the viewer assumes 1 micrometre a pixel). Rows use the level's `y` scale and columns its `x` scale.
- A region partly outside the image is clamped. A region fully outside gives an array with a zero-length axis. Negative slice ends are clamped to the image and do not count from the end.
- A `level` or `z` out of range raises `ValueError`.
- Values come back in the stored data type, unchanged. An `http(s)` URL as the asset's `href` is opened as it is.

### Hosting

A tool that reads a store over HTTP (zarr-python through fsspec) asks of a host what PMTiles archives already need, and a little more:

| Requirement | PMTiles | OME-Zarr store |
|---|---|---|
| single byte ranges (`bytes=a-b`), answered `206` with `Content-Range` | yes | yes, the same; no suffix ranges are sent to stores this writer makes (the index is at the start) |
| stored bytes served as they are, no `Content-Encoding` | yes | yes, for the shard and chunk files (they have no extension); a CDN's automatic compression must not apply to them. `zarr.json` may be compressed in transit |
| CORS when a browser reads from another origin: allow `GET` and the `Range` request header, expose `Content-Range` and `Content-Length`, answer the preflight | yes | yes, the same |
| many objects | a few | about 3,000 for the sized example; uploads and listings scale with that |
| a missing key answers 404 | not relied on | not relied on for stores this writer makes (no holes); a foreign store with holes needs it |
| HTTP/2 or HTTP/3 | helpful | recommended: a view is tens of small range requests per channel |

Objects never change once written, so they can be cached indefinitely (`Cache-Control: immutable` where a store is published under a versioned path). `mudm-serve` honours byte ranges.

**For the 2D viewer.** The viewer reads a store with the browser's `fetch`: each `zarr.json` and each chunk file of an unsharded store whole, and the index and chunks of a shard by single byte ranges (`bytes=a-b`, answered `206`). A suffix range (`bytes=-n`) is sent only for a store whose shard index is at the end, which this writer never makes. A host that ignores `Range` and answers `200` with the whole file still works: the viewer cuts out the bytes it asked for and says so once in the console, but every chunk then costs its whole file. A missing chunk file (`404`) is drawn as the fill value; a refused one (`403`, as some object stores answer for a missing key) is drawn empty, with one line in the console. When the viewer's page and the datasets are on different origins, the store needs the CORS rules of the table above: `GET` and the `Range` request header allowed, the preflight answered, `Content-Range` and `Content-Length` exposed.

### Size

!!! warning "Size of a lossless store"
    A store keeps every stored value. For an image whose source is JPEG-compressed, the store is many times the source's size and adds no information beyond the tile pyramid. The store is supported for such images but not recommended.

### In the viewer

The 2D viewer draws a store as it draws a tile pyramid: as the dataset's image, with the vector layers on top.

- **The carrier drawn.** A dataset that lists its image both as tiles and as a store opens on the kind whose asset comes first among its raster assets: `link_ome_zarr_image` puts the store after the tiles, or before them with `first=True`. The layer panel then shows `Pixels:` with two buttons, `rendered` (the tile pyramid) and `stored values` (the store), the one drawn marked. A click swaps the image of the dataset on show in place: the view, the slice, the vector layers, the facet overlay and the layer toggles stay. `?raster=tiles` or `?raster=store` in the page's URL picks the kind every dataset of the page opens on, when the dataset lists it; any other value is ignored. A dataset with one kind shows no switch.
- **Channels.** Each channel of the store is a row of the channel control (top left), with its checkbox, colour and opacity, as for tile channels. The rows stand under a label, the one the image has in the layer panel ("Image channels" for several channels). Its colour is the asset's `mudm:color`, else the store's `omero` colour, else one of the palette's. A click on a channel's colour opens the colours to choose from: the palette's seven, or any other through the browser's colour input. The `is_default` channels open, else the first. At most six store channels are on at once: a seventh checkbox springs back, and the control says why.
- **Windows.** Under a store channel that is on, two sliders set its window. They move over the store's `omero` `min` to `max`, else over the data type's range (for `float32` the `omero` window, else 0 to 1), widened to hold the starting window when a store's window lies outside its `omero` range. They step by 1 for integer types and by a thousandth of the range for `float32`, and they never cross. Beside them are the window's two ends, and `auto` returns to the starting window: the asset's `mudm:window` (not for `uint8`, where it is informative), else the store's `omero` window, else the type's range. A drag repaints the image from the chunks in memory; nothing is fetched. A channel keeps its window through slice steps and when it is unchecked and checked again.
- **Values under the cursor.** With the store drawn, the cursor readout (bottom right) adds, after the millimetres, ` · <channel> <value>` for each channel that is on: the stored value at the level on show, an integer as stored and a float to four significant digits. Below full resolution the value is the stored value of that level (for a store this writer makes, the 2x2 mean of the finer one) and is marked `~`. Only chunks already in memory are read: a channel whose chunk under the cursor is not loaded is left out.
- **Tiles and memory.** The store is drawn in tiles of 512 map pixels, painted from its chunks. Decoded chunks are kept in one cache for the page, 256 MiB by default; `?rasterCache=<MiB>` sets another size. A tile that leaves the view stays in the layer's cache until the cache is over its limit. Its request is cancelled if it has not started, and aborted if it is in flight and more requests are in flight than the layer's limit of simultaneous requests (a default of the layer; the page sets none).
- **Which stores.** The viewer reads OME-Zarr 0.5 on Zarr v3: axes `[t] [c] [z] y x` (a `t` axis of size 1), the data types `uint8`, `int8`, `uint16`, `int16` and `float32`, the codecs `bytes`, `gzip`, `zstd` and `blosc` (zstd, lz4 or lz4hc inside; byte shuffle or none), sharded or not, with chunks one channel and one slice wide. A coarser level it cannot use is skipped, with a line in the console. Any other store, for example OME-NGFF 0.4 on Zarr v2, another codec or data type, or a size or slice count other than the descriptor's, is not drawn: the viewer writes one line in the console naming the store and the reason, shows the same line under the image toggle, and draws the tile pyramid instead when the dataset lists one, else no image. The vector layers load either way. A chunk that cannot be read once the store is drawn (a failed request other than a 404 or 403, or a damaged frame) is drawn as the fill value; the viewer says so once per store (again after a carrier switch), in one console line and the same line under the image toggle, naming the first error. `open_zarr_image` and `write_ome_zarr_image` rewrite such a store in a form the viewer reads.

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

Columns: `tile_x`(u16), `tile_y`(u16), `feature_id`(u64; u32 in files written by earlier versions), `geom_type`(u8), `positions`(large_binary, `f32` LE world x,y pairs), `indices`(large_binary, `u32` LE seg-index pairs; empty for non-linestrings), `ring_lengths`(list&lt;u32&gt;), `tags`(map&lt;utf8,utf8&gt;).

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

The script accepts `--min-zoom`, `--max-zoom` (default `7`), `--output`, `--partitioned`, `--pbf`, `--no-simplify`, `--buffer` (pixels at extent 4096, default `64`), `--grid-size`, and `--cell-size`. It converts the pixel buffer to a fraction of a tile's width with `buffer = args.buffer / 4096.0` before constructing the generator.

!!! note "Run modules, not file paths"
    Run the example as a module: `python -m mudm_tools.examples.tiling_rust`. The script's own docstring shows a stale `src/mudm/examples/...` path — the real location is `src/mudm_tools/examples/tiling_rust.py`.

---

## See also

- [Python API reference](../reference/python-api.md) — autodoc listings for the `mudm_tools.tiling2d` package and helpers.
- [CLI reference](../reference/cli.md) — `mudm-serve` and the converter CLI (`python -m mudm_tools.converters.cli`).
- [TileJSON reference](../reference/tilejson.md) — the `metadata.json` schema written alongside PBF tiles, and the members of the 2D raster assets (tiles, PMTiles archives, OME-Zarr stores).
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

::: mudm_tools.tiling2d.write_ome_zarr_image
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.open_zarr_image
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.open_ome_tiff
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.describe_ome_zarr_image
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.link_ome_zarr_image
    options:
      show_root_heading: true

::: mudm_tools.tiling2d.read_ome_zarr_region
    options:
      show_root_heading: true
