# Format Converters

mudm-tools ships a small **converter registry** that turns common source formats into ready-to-serve muDM tiled output — MVT vector tiles, partitioned Parquet, and (for imaging data) a PNG raster pyramid. Three converters are built in:

| Format | Source | Output | Backend |
|--------|--------|--------|---------|
| `xenium` | 10x Genomics Xenium output bundle | MVT + Parquet + raster pyramid | `StreamingTileGenerator2D` |
| `obj` | Wavefront OBJ mesh files | octree 3D Tiles (GLB/Meshopt) + Parquet | `StreamingTileGenerator` |
| `geojson` | GeoJSON file or directory | quadtree MVT + Parquet | `StreamingTileGenerator2D` |

All three delegate the heavy lifting to the Rust extension `mudm_tools._rs` and to `mudm_tools.tiling2d.generate_pbf`. You drive them through one of two interfaces — the Python `convert()` function or the `python -m mudm_tools.converters.cli` command line.

!!! note "No `mudm convert` console script"
    The CLI module's prog name and in-code docstrings say `mudm convert ...`, but **no `mudm` console script is installed**. The only console entry point in this package is `mudm-serve`. Always invoke the converter CLI as `python -m mudm_tools.converters.cli ...`.

## Quick start

=== "Python"

    ```python
    from mudm_tools.converters import convert, list_formats

    # Discover what's registered
    print(list_formats())  # ['geojson', 'obj', 'xenium']

    # Convert a GeoJSON file to MVT + Parquet
    result = convert(
        "geojson",
        input_dir="annotations.geojson",
        output_dir="tiles/annotations",
        config={"max_zoom": 7, "bounds": (0.0, 0.0, 10000.0, 10000.0)},
    )
    print(result["feature_count"])
    ```

=== "CLI"

    ```bash
    # Discover what's registered
    uv run python -m mudm_tools.converters.cli list-formats

    # Convert a GeoJSON file to MVT + Parquet
    uv run python -m mudm_tools.converters.cli convert \
        --format geojson \
        --input annotations.geojson \
        --output tiles/annotations \
        --max-zoom 7
    ```

## The Python API

Two top-level functions live in `mudm_tools.converters`.

### `convert`

```python
convert(
    format: str,
    input_dir: str,
    output_dir: str,
    config: dict[str, Any] | None = None,
) -> dict
```

Looks up `format` in the registry, instantiates the registered converter class, and calls `converter.convert(input_dir, output_dir, config or {})`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `format` | `str` | — | One of `"xenium"`, `"obj"`, `"geojson"`. |
| `input_dir` | `str` | — | Path to the source data directory or file. |
| `output_dir` | `str` | — | Path for tiled output (parents created as needed). |
| `config` | `dict[str, Any] \| None` | `None` | Converter-specific settings; `None` is coerced to `{}`. |

If `format` is not registered, `convert()` raises `ValueError` with the message
`Unknown format '<format>'. Available: geojson, obj, xenium`.

!!! warning "The return dict shape is converter-dependent"
    There is **no uniform result schema**. All three converters return `total_time` (float seconds) and a `timings` dict, but:

    - **Xenium** returns `layer_counts` (`dict[str, int]`) and `tile_count` (`int`), and `dropped_counts` (`dict[str, int]`) when a layer has features in no tile.
    - **OBJ** and **GeoJSON** return `feature_count` (`int`) — and have **no** `layer_counts` or `tile_count`. Both also return `dropped_count` (`int`) when they have features in no tile.

    Always read the keys for the converter you called. See the per-converter sections below.

### `list_formats`

```python
list_formats() -> list[str]
```

Returns the sorted list of registered format names. With the three built-in converters this is exactly `['geojson', 'obj', 'xenium']`.

### Autodoc

::: mudm_tools.converters
    options:
      show_root_heading: true
      members:
        - convert
        - list_formats
        - register

## The CLI

The CLI exposes two subcommands.

```text
python -m mudm_tools.converters.cli convert  --format <fmt> -i <in> -o <out> [options]
python -m mudm_tools.converters.cli list-formats
```

### `convert`

| Flag | Alias | Type | Default | Description |
|------|-------|------|---------|-------------|
| `--format` | `-f` | str | *required* | Source format: `xenium`, `obj`, or `geojson`. |
| `--input` | `-i` | str | *required* | Path to source data directory or file. |
| `--output` | `-o` | str | *required* | Path for tiled output. |
| `--config` | `-c` | str | `None` | Path to a JSON config file with converter-specific settings. |
| `--temp-dir` | | str | `None` | Temp directory; injected as `config["temp_dir"]` when set. |
| `--max-zoom` | | int | `None` | Override max zoom; injected as `config["max_zoom"]` when set. |

On success, `convert` prints the result dict as `Result: <pretty JSON>`.

!!! tip "Config precedence"
    The `--config` JSON file is loaded **first**, then `--temp-dir` and `--max-zoom` overwrite the corresponding keys. Use the JSON file for converter-specific keys (`bounds`, `tags`, `point_zoom_offset`, …) that have no dedicated flag.

```bash
# Inline overrides only
uv run python -m mudm_tools.converters.cli convert \
    --format xenium \
    --input data/Xenium_outs \
    --output tiles/xenium_sample \
    --temp-dir /data/tmp \
    --max-zoom 8

# Rich config from a JSON file
uv run python -m mudm_tools.converters.cli convert \
    --format obj \
    --input data/meshes \
    --output tiles/brain \
    --config obj_config.json
```

### `list-formats`

```bash
$ uv run python -m mudm_tools.converters.cli list-formats
  geojson
  obj
  xenium
```

### Autodoc

::: mudm_tools.converters.cli
    options:
      show_root_heading: true

---

## Xenium converter

`XeniumConverter` (registered as `"xenium"`) converts a 10x Genomics Xenium output bundle into a full muDM tiled tree: MVT vector tiles for cells/nuclei polygons and transcripts points, partitioned Parquet, and a PNG raster pyramid built from the DAPI morphology image.

The three layers are fixed:

| Layer | Source file | Geometry | Color |
|-------|-------------|----------|-------|
| `cells` | `cell_boundaries.parquet` | polygon | `#00ffff` |
| `nuclei` | `nucleus_boundaries.parquet` | polygon | `#00ff00` |
| `transcripts` | `transcripts.parquet` | point (`x_location`/`y_location`/`feature_name`) | `#ff4444` |

Missing layer files are skipped with a printed message rather than raising. Polygon layers tile from min zoom `0`; the transcripts layer starts deeper (see `point_zoom_offset` and [Dense point layers](#dense-point-layers)).

!!! danger "Extra dependencies required"
    The Xenium converter's runtime deps are gated behind the `[xenium]` extra: **polars**, **tifffile**, and **pillow**. Install them with:

    ```bash
    pip install mudm-tools[xenium]
    # or, for development:
    uv run --extra xenium pytest
    ```

    These are imported *lazily* inside the converter's methods, so `import mudm_tools.converters.xenium` (and hence `import mudm_tools.converters`) succeeds **without** the extra. You only need it to actually run `.convert()`. Note that `numpy` is imported at module top level, so it is a hard dependency of importing the module (it ships as a core dependency).

### Config keys

All keys are read from `config` via `config.get(...)`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `temp_dir` | str | system temp (`tempfile.gettempdir()`) | Temp dir for MVT/Parquet fragments. Put it on a real disk with room for a layer's fragment shard files and, for a layer whose estimate is over half of `max_batch_bytes`, its bucket files as well; see [Temp folder](2d-tiling.md#temp-folder). |
| `max_batch_bytes` | int | `8 * 1024**3` (8 GiB) | Byte budget for encoding each layer, used for both its vector tiles and its Parquet. See [Memory](2d-tiling.md#memory). |
| `max_zoom` | int | derived from image size | Override the tile grid's zoom (the raster max zoom). Default is `ceil(log2(max(h, w) / 256))` of the image, and `vector_max_zoom = max_zoom + 1`. Without a morphology image see below. |
| `point_zoom_offset` | int | `3` | Lowest zoom the transcripts layer may ever have: `max(0, vector_max_zoom - point_zoom_offset)`. A dense layer starts higher; see `point_tile_budget`. |
| `point_tile_budget` | int | `30000` | Most points a transcripts tile should hold on average. The layer's min zoom is raised until the average fits; see [Dense point layers](#dense-point-layers). `0` or `None` turns the rule off. |
| `id_column` | str | `"cell_id"` | Boundary polygon ID column for cells and nuclei. |
| `skip_raster` | bool | `false` | Skip raster generation if a `raster/` dir already exists (max_zoom inferred from existing tiles). |

A bundle without a morphology image gets no picture tiles and no `raster` entry in `metadata.json`. Its tile grid comes from the data: `max_zoom` defaults to `ceil(log2(max(w, h) / 256))`, where `w` and `h` are the upper bounds of the layers' coordinates in pixels (micrometres divided by the pixel size), and `vector_max_zoom = max_zoom`. A reader places such a dataset at its deepest vector zoom, where one tile pixel is one pixel of that frame. A `max_zoom` given for such a bundle must be large enough for the data: coordinates beyond `256 * 2^max_zoom` pixels fall outside the grid.

The raster step reads one plane of the morphology image whole and maps it to 8 bits between its 1st and 99th percentile. For an 8- or 16-bit image it holds the plane and its 8-bit copy while doing so (1.5 times a 16-bit plane: about 7.5 GB for 50,000 x 50,000 pixels), and the 8-bit copy alone while it writes the tiles. An image of another data type is rescaled on the whole plane at once, which takes several times the plane. The vector and Parquet steps are bounded by `max_batch_bytes`.

A boundary file that has a `label_id` column numbers the rings of each cell, and the converter makes one feature per ring (see [`add_parquet_polygons`](2d-tiling.md#add_parquet_polygons)). For that layer, `layer_counts` and the layer's `feature_count` in the written metadata count rings, and several features can share a `cell_id`.

The counts the converter declares are the stored features: `layer_counts`, and each layer's `feature_count` in `metadata.json` and in `vectors/metadata.json`. A feature is stored when it is in a tile at its layer's deepest zoom; a feature that is given an id and is in no tile there is dropped (see [Features in no tile](2d-tiling.md#features-in-no-tile)). The tile grid runs from 0 to `256 * 2^max_zoom` pixels on each axis, so a feature with a negative coordinate, or one beyond `256 * 2^max_zoom` pixels, lies outside it. The converter's tile buffer at the deepest zoom is 64/4096 of a tile's width there: 4 pixels for a bundle without a morphology image, and 2 pixels for one with an image, whose deepest vector zoom is one deeper, with tiles 128 pixels wide. With a deepest zoom above 0, a feature outside the grid by more than the tile buffer is dropped, and so is a transcript with a coordinate that is not finite; a cell or nucleus with such a coordinate can be dropped or stored. For a layer with dropped features the converter prints a second line saying how many of how many are not stored, writes their number as `dropped_count` beside the layer's `feature_count` in both files, and returns it in `dropped_counts`, keyed by layer. A layer without such features has no `dropped_count` key, and a dataset without any has no `dropped_counts`.

A dropped feature has no tile and no Parquet row at its layer's deepest zoom. So for every layer, the distinct `feature_id` values of the layer's Parquet files (`<layer>_*`) under `zoom=<deepest zoom>` are its stored features, and their number is its `feature_count`. A copy of a dropped feature can still be at a coarser zoom (see [Features in no tile](2d-tiling.md#features-in-no-tile)). The cells and nuclei layers start at zoom 0, whose tile is not clipped, so a dropped cell or nucleus still has rows under `zoom=0`, and one outside the grid is in the zoom-0 tile too. For these two layers, the distinct `feature_id` values of the layer's files over every `zoom=` folder therefore number `feature_count + dropped_count`. A dropped transcript can still have rows at a coarser zoom of its layer, unless it is thinned there.

### Dense point layers

The tiler thins a point layer below its top zoom: a point is kept at zoom `z` when its feature id is divisible by `2^(max_zoom - z)`. That halves the points per level down while a tile covers four times the area, so a tile holds about twice as many points at each level down. On a very dense layer the coarse levels are then heavy to fetch and draw, and show a solid sheet of dots.

The converter therefore gives the transcripts layer no levels where the average tile would hold more than `point_tile_budget` points. With `n` points in the table and `tiles(z)` the number of zoom-`z` tiles that the points' bounding box touches:

```
mean(z) = n / 2^(vector_max_zoom - z) / tiles(z)
```

Starting at the top zoom, the layer's min zoom goes down a level for as long as the level below still has `mean(z) <= point_tile_budget`, and never lower than the zoom `point_zoom_offset` gives. If even the top zoom is over the budget the layer has the top zoom only; nothing is thinned there, so no point is lost. Below the layer's min zoom there are no transcripts in the vector tiles and no transcripts rows in the Parquet. When the rule raises the min zoom the converter prints one line saying so, and the layer's `min_zoom` in `metadata.json` is the raised one.

An average under-states the fullest tiles, because the points seldom fill their bounding box: expect the fullest tiles at the layer's min zoom to hold somewhat more than the budget.

The 2D viewer has a rule of its own for what it shows at first. From the layer's `feature_count`, its zoom range and the image size it estimates the average points per 256-pixel tile at the layer's min zoom, and a point layer over 10,000 starts unticked in the layer list. Ticking it shows it as usual. A layer whose metadata lacks one of those numbers starts ticked.

When a dataset has a point layer with tiles, the layer list also has a **Point size** slider: the radius of every point, from 1 to 5 pixels in half steps, starting at 2. Moving it redraws the points already loaded and requests nothing. The choice is kept while switching datasets in the page.

### Facet stores

With `"facets": {"enabled": true}` in the config, the per-cell values of the bundle's `cell_feature_matrix/` are written as tables beside the tiles instead of into them. A cell in the tiles then carries only its `cell_id` and `total_counts`, and a reader joins the tables to the cells on `cell_id`.

| Key under `facets` | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Write the facet stores. |
| `layer` | str | `"cells"` | The vector layer whose features the rows describe. |
| `protein` | dict | none | `{"value_metric": str, "value_scale": number}`: what the protein store's integers are, copied onto its asset. A reader divides a stored value by `value_scale`. |
| `emit_zarr` | bool | `false` | Also write the gene rows as a CSC Zarr store, `facets/expression.zarr` (needs `zarr`). |

Each row of `features.tsv.gz` has an id, a name and a type. Rows of type `Protein Expression` go to the protein store; every other row (genes, control probes, codewords) goes to the gene store. A protein run lists some names twice, once as a gene and once as a protein, and the two stores keep those values apart.

| File | Columns | Rows |
|------|---------|------|
| `facets/expression.parquet` | `cell_id`, `gene`, `gene_id`, `feature_type`, `count` (int32) | One per non-zero count, sorted by `gene`. |
| `facets/protein.parquet` | `cell_id`, `protein`, `protein_id`, `intensity` (int32) | One per non-zero value, sorted by `protein`. Written only when the matrix has protein rows. |
| `facets/expression_terms.parquet` | `gene`, `gene_id`, `feature_type`, `uri` | One per name of the gene store, in matrix order. |
| `facets/protein_terms.parquet` | `protein`, `protein_id`, `feature_type` | One per name of the protein store, in matrix order. |

`gene_id`, `protein_id` and `feature_type` are the source's id and type as written, so `WHERE feature_type = 'Gene Expression'` leaves out control probes and codewords. A cell and name without a row has the stored value 0. `intensity` holds the integers as stored in the matrix; they are not counts, and the `protein` config key says what they are when you know it. `uri` is `https://identifiers.org/ensembl:<id>` where the id is an Ensembl gene id and null otherwise. `total_counts` sums a cell's gene-store values only.

`metadata.json` gets a `facets` block. Its `assets` list has one entry per store, the gene store first, and each entry describes its store by itself:

```json
{
  "role": "facets",
  "name": "protein",
  "href": "facets/protein.parquet",
  "media_type": "application/vnd.apache.parquet",
  "facet": "protein",
  "layout": "long",
  "key": "cell_id",
  "layer": "cells",
  "columns": ["cell_id", "protein", "protein_id", "intensity"],
  "value": "intensity",
  "sorted_by": "protein",
  "rows": 5417230,
  "fields": {"protein": "vector<int>"},
  "terms": {
    "href": "facets/protein_terms.parquet",
    "media_type": "application/vnd.apache.parquet",
    "key": "protein",
    "columns": ["protein", "protein_id", "feature_type"],
    "rows": 27
  },
  "value_metric": "mean intensity per cell",
  "value_scale": 10
}
```

`name` is how a client addresses the store and is unique among the dataset's stores; `facet` is the store's name column, `value` its value column, and `layer` and `key` say which features the rows join to. The block itself also lists `layer`, `key`, `fields` and, under `fieldenums`, the names of each store in matrix order. For a gene store of up to 2,000 names it carries `vocabularies.gene` as well, a muDM vocabulary with a term for each name that has a `uri`; a larger panel has its URIs in the per-name table only.

The 2D viewer reads these entries. The "Color by" control of its "Cells" section lists one entry for every store with `"layout": "long"`, the gene store first, titled from the entry's `title` or its `facet` ("Gene (range)" and "Protein (range)" here). An entry's own `layout` decides this, so a block whose `layout` is `"wide"` may list long stores as well: its wide store (one column per name, the names read from `fields`) is then offered after the gene store, titled from that entry's `title`, or "Marker (range)" without one. Choosing an entry shows a search box with the store's names, filled from `fieldenums`, or from the per-name table when the block has no list for it. Choosing a name colours the cells by its values on a ramp from blue to red; the legend under the control is titled with the name as the store writes it and shows five values of the ramp, and two inputs, "≥" and "≤", dim the cells whose value is outside the range typed. A cell whose value is zero, or that has no value, is not filled: the legend's lowest stop reads "> 0" and its last line, "0 or no value", shows the colour of such a cell. The transcripts have a name filter of their own in the panel, so one gene's transcripts can be shown over cells coloured by a protein or by another gene. Hovering a cell shows the stored value divided by `value_scale`, labelled with the `facet` and the `value_metric`. For a store whose `value` is not `count`, and for a column of a wide store, the colour ramp ends at the 99th percentile of the selected name's positive values, so a name whose values are all far below 1 still spans the whole ramp.

A name that occurs twice within one store's rows raises `ValueError`, and a matrix folder without `features.tsv.gz` raises `FileNotFoundError`: the converter does not read the names from the bundle's `.h5` file.

### Return value

```python
{
    "total_time": 412.7,                # float seconds
    "timings": {                        # dict: "raster" + per-layer {ingest, pbf, parquet}
        "raster": 38.1,
        "cells": {"ingest": 12.0, "pbf": 9.4, "parquet": 5.2},
        "nuclei": {"ingest": 11.6, "pbf": 9.1, "parquet": 5.0},
        "transcripts": {"ingest": 80.3, "pbf": 70.2, "parquet": 41.7},
    },
    "layer_counts": {                   # dict[str, int], per present layer
        "cells": 167780,
        "nuclei": 167780,
        "transcripts": 42638083,
    },
    "tile_count": 18421,                # int — merged MVT tiles
    # "dropped_counts": {"transcripts": 12},  # only when a layer has features in no tile
}
```

### Example

=== "Python"

    ```python
    from mudm_tools.converters import convert

    result = convert(
        "xenium",
        input_dir="data/Xenium_outs",
        output_dir="tiles/xenium_sample",
        config={
            "temp_dir": "/data/tmp",
            "point_zoom_offset": 3,   # transcripts only at detailed zooms
            "id_column": "cell_id",
            "skip_raster": False,
        },
    )
    print(result["layer_counts"])  # {'cells': 167780, 'nuclei': 167780, 'transcripts': 42638083}
    print(result["tile_count"])
    ```

=== "CLI"

    ```bash
    uv run python -m mudm_tools.converters.cli convert \
        --format xenium \
        --input data/Xenium_outs \
        --output tiles/xenium_sample \
        --temp-dir /data/tmp
    ```

    With a config file for the Xenium-specific keys:

    ```json title="xenium_config.json"
    {
      "temp_dir": "/data/tmp",
      "point_zoom_offset": 3,
      "id_column": "cell_id",
      "skip_raster": false
    }
    ```

    ```bash
    uv run python -m mudm_tools.converters.cli convert \
        --format xenium \
        --input data/Xenium_outs \
        --output tiles/xenium_sample \
        --config xenium_config.json
    ```

### Output structure

```text
output_dir/
  metadata.json            # name, platform, um_per_px, bounds_um, raster{} (with an image), vectors{layers}, parquet{}
  gene_list.json           # sorted unique transcript feature names (only if transcripts.parquet present)
  raster/                  # PNG tile pyramid (only if morphology image present / not skipped)
    {z}/{x}/{y}.png        # 256x256 grayscale ("L") DAPI tiles
  vectors/                 # merged multi-layer MVT
    metadata.json          # TileJSON 3.0.0 (vector_layers: cells, nuclei, transcripts)
    {z}/{x}/{y}.pbf
  features.parquet/        # partitioned Parquet
    zoom={z}/<layer>_part_NNN.mu.parquet
  facets/                  # only with facets enabled; see "Facet stores"
    expression.parquet  expression_terms.parquet
    protein.parquet  protein_terms.parquet      # only when the matrix has protein rows
```

The resulting tree is exactly what `mudm-serve` expects. See the [2D Tiling guide](2d-tiling.md) for the tile model and the [TileJSON reference](../reference/tilejson.md) for the `vectors/metadata.json` schema.

### Building a FeatureCollection directly: `xenium_to_mudm`

`mudm_tools.converters.xenium` also exposes a lower-level helper that is **not** part of the registry. Use it when you want an in-memory muDM object instead of tiles.

```python
xenium_to_mudm(
    cell_boundaries_path: Path | str,
    cell_feature_matrix_path: Path | str,
    cells_path: Path | str | None = None,
    cell_type_annotations: Path | str | None = None,
    max_cells: int | None = None,
)  # -> mudm.model.MuDMFeatureCollection
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cell_boundaries_path` | `Path \| str` | — | `cell_boundaries.parquet` (`cell_id`, `vertex_x`, `vertex_y`). |
| `cell_feature_matrix_path` | `Path \| str` | — | The `cell_feature_matrix/` directory (`matrix.mtx.gz` + `barcodes.tsv.gz` + `features.tsv.gz`). A `.zarr.zip` path is accepted only if a sibling `cell_feature_matrix/` dir exists, else raises `ValueError`. |
| `cells_path` | `Path \| str \| None` | `None` | `cells.parquet` summary (centroids/counts/areas). |
| `cell_type_annotations` | `Path \| str \| None` | `None` | 10x `clusters.csv` (`Barcode`, `Cluster`) → `properties["cluster_id"]`. |
| `max_cells` | `int \| None` | `None` | Truncate to the first N cell IDs in sorted order; `None` = all. |

It builds one closed-polygon `MuDMFeature` per cell, stores the per-cell expression vector as a JSON-encoded string under `properties["expression"]` (to survive the `map<utf8,utf8>` Parquet tags schema), and sets collection-level properties `{platform: "xenium", crs: {type: "physical", units: "micrometers"}, gene_panel_dimension, gene_panel}`. Coordinates stay in physical micrometres (Xenium native, not normalized). Cells whose ring has fewer than 4 positions after closure are skipped. Rows of the matrix whose type is `Protein Expression` are left out of the vector and of `gene_panel`, as in the [facet stores](#facet-stores).

!!! note "Dependencies for `xenium_to_mudm`"
    `xenium_to_mudm` relies only on packages that are already **core** dependencies of `mudm-tools` — `mudm`, `geojson_pydantic`, `pyarrow`, `numpy`, and `scipy` (all declared in `[project].dependencies`) — so it needs **no** extra install beyond the base package. The `[xenium]` extra (`polars`, `tifffile`, `pillow`) is required only by the full `XeniumConverter.convert()` raster / gene-list paths, not by `xenium_to_mudm` itself.

---

## OBJ converter

`ObjConverter` (registered as `"obj"`) converts a directory of Wavefront OBJ meshes into octree-tiled 3D Tiles (GLB/Meshopt) plus optional partitioned Parquet, using `mudm_tools._rs.StreamingTileGenerator`. Ingest is parallelized across files with Rayon, and world bounds are auto-derived via `scan_obj_bounds` when not supplied.

### Config keys

All keys are read from `config` via `config.get(...)`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `temp_dir` | str | `None` | Temp dir for fragments (passed straight to the Rust generator; `None` uses the generator's own default). |
| `max_zoom` | int | `4` | Octree max zoom level. |
| `min_zoom` | int | `0` | Octree min zoom level. |
| `bounds` | tuple | auto-scan | World bounds — **6-tuple** `(xmin, ymin, zmin, xmax, ymax, zmax)`. Auto-derived via `scan_obj_bounds` when omitted. |
| `tags` | dict | `{}` | Map of filename-stem → property dict; files with no entry get `{"name": <stem>}`. |
| `glob` | str | `"*.obj"` | Glob pattern for selecting OBJ files inside `input_dir`. |
| `generate_parquet` | bool | `true` | Also emit Parquet (`generate_parquet_native` with `simplify=True`). |

!!! note "Bounds are 3D for OBJ"
    OBJ `bounds` is a **6-tuple** (it includes `zmin`/`zmax`), unlike the 4-tuple used by the GeoJSON converter. Leaving it unset triggers a full bounds scan of every OBJ file.

### Return value

```python
{
    "total_time": 22.4,        # float seconds
    "feature_count": 237,      # int — features stored: ids from add_obj_files, less those in no tile
    # "dropped_count": 2,      # int — only when features are in no tile
    "timings": {               # dict
        "ingest": 6.1,
        "tiles": 12.8,
        "parquet": 3.5,        # 0 when generate_parquet is False
    },
}
```

Meshes in no tile at `max_zoom` (see [Features in no tile](3d-tiling.md#features-in-no-tile)) are dropped and not stored. The converter sets no tile buffer, so with `max_zoom` above 0 a mesh that lies wholly outside the `bounds` is dropped, and so is an OBJ file with vertices and no faces. The converter declares only the stored meshes in `feature_count`, returns the number of the others as `dropped_count`, and prints a second line saying how many of how many are not stored. Without such meshes the result has no `dropped_count` key. The stored meshes are the distinct feature ids of the Parquet rows at `max_zoom`. With the default `min_zoom` 0 a dropped mesh can still have rows at zoom 0, so the distinct feature ids over all zooms can number up to `feature_count + dropped_count`.

There is **no** `layer_counts` or `tile_count` key. If no files match the glob, `convert()` raises `FileNotFoundError`.

### Example

=== "Python"

    ```python
    from mudm_tools.converters import convert

    result = convert(
        "obj",
        input_dir="data/meshes/",
        output_dir="tiles/brain",
        config={
            "max_zoom": 4,
            "min_zoom": 0,
            "temp_dir": "/data/tmp",
            "tags": {
                "neuron_001": {"name": "L5 pyramidal", "region": "MOp"},
                "neuron_002": {"name": "interneuron", "region": "MOp"},
            },
            "generate_parquet": True,
        },
    )
    print(result["feature_count"])
    ```

=== "CLI"

    ```bash
    uv run python -m mudm_tools.converters.cli convert \
        --format obj \
        --input data/meshes \
        --output tiles/brain \
        --max-zoom 4 \
        --temp-dir /data/tmp
    ```

    Per-file `tags` and 3D `bounds` have no dedicated flags — pass them via `--config`:

    ```json title="obj_config.json"
    {
      "max_zoom": 4,
      "min_zoom": 0,
      "bounds": [0.0, 0.0, 0.0, 8192.0, 8192.0, 8192.0],
      "tags": {
        "neuron_001": {"name": "L5 pyramidal", "region": "MOp"}
      },
      "generate_parquet": true
    }
    ```

### Output structure

```text
output_dir/
  3dtiles/                 # octree 3D Tiles (tileset.json + GLB/Meshopt content) from generate_3dtiles
  features.parquet/        # partitioned Parquet (only when generate_parquet=True)
    zoom={z}/...
```

For the full 3D Tiles model, compression options, and viewer, see the [3D Tiling guide](3d-tiling.md).

---

## GeoJSON converter

`GeoJsonConverter` (registered as `"geojson"`) converts a single GeoJSON file *or* a directory of GeoJSON files into quadtree-tiled MVT vector tiles plus partitioned Parquet, using `mudm_tools._rs.StreamingTileGenerator2D` and `mudm_tools.tiling2d.generate_pbf`. A single file is ingested with `add_geojson(text, bounds)`; a directory is ingested with `add_geojson_files([paths], bounds)`.

### Config keys

All keys are read from `config` via `config.get(...)`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `temp_dir` | str | system temp (`tempfile.gettempdir()`) | Temp dir for fragments. |
| `max_zoom` | int | `7` | Quadtree max zoom level. |
| `min_zoom` | int | `0` | Quadtree min zoom level. |
| `bounds` | tuple | auto-compute (stub) | World bounds — **4-tuple** `(xmin, ymin, xmax, ymax)`. |
| `layer_name` | str | `"features"` | MVT layer name. |
| `glob` | str | `"*.geojson"` | Glob pattern, only used when `input_dir` is a directory. |

!!! warning "Pass `bounds` explicitly"
    The GeoJSON converter's internal bounds scanner is currently a **stub** — `_update_bounds_from_coords` does nothing — so when `bounds` is omitted the auto-computed bounds fall back to `(0, 0, 1, 1)`. That will mis-tile any real dataset. **Always supply `bounds` explicitly** as a 4-tuple covering your data's world extent.

### Return value

```python
{
    "total_time": 3.9,         # float seconds
    "feature_count": 5821,     # int — features stored: ids from add_geojson / add_geojson_files, less those in no tile
    # "dropped_count": 3,      # int — only when features are in no tile
    "timings": {               # dict
        "ingest": 0.8,
        "pbf": 2.4,
        "parquet": 0.7,
    },
}
```

With `max_zoom` above 0, a feature outside the `bounds` by more than the tile buffer is in no tile at `max_zoom` and is not stored (see [Features in no tile](2d-tiling.md#features-in-no-tile)). The converter's `buffer` is 64/4096, so the tile buffer is `(xmax - xmin) / 2^max_zoom / 64` along x, and likewise along y. The converter then declares only the stored features in `feature_count`, returns the number of the others as `dropped_count`, and prints a second line saying how many of how many are not stored. Without such features the result has no `dropped_count` key. The stored features are the distinct feature ids of the `features.parquet` rows at `max_zoom`. With the default `min_zoom` 0 a dropped polygon or line is still in the root tile and in the `zoom=0` rows, so when every dropped feature is a polygon or line, the distinct feature ids over all zooms of `features.parquet` number `feature_count + dropped_count`. A dropped point is there only when it is not thinned at zoom 0 (see [Features in no tile](2d-tiling.md#features-in-no-tile)).

There is **no** `layer_counts` or `tile_count` key. If no GeoJSON files are found, `convert()` raises `FileNotFoundError`.

### Example

=== "Python"

    ```python
    from mudm_tools.converters import convert

    # Single file — supply bounds explicitly!
    result = convert(
        "geojson",
        input_dir="annotations.geojson",
        output_dir="tiles/annotations",
        config={
            "max_zoom": 7,
            "min_zoom": 0,
            "layer_name": "annotations",
            "bounds": (0.0, 0.0, 10000.0, 10000.0),
        },
    )
    print(result["feature_count"])

    # A directory of GeoJSON files
    result = convert(
        "geojson",
        input_dir="data/regions/",
        output_dir="tiles/regions",
        config={"glob": "*.geojson", "bounds": (0.0, 0.0, 10000.0, 10000.0)},
    )
    ```

=== "CLI"

    ```bash
    uv run python -m mudm_tools.converters.cli convert \
        --format geojson \
        --input annotations.geojson \
        --output tiles/annotations \
        --max-zoom 7 \
        --config geojson_config.json
    ```

    `bounds` and `layer_name` have no dedicated flags — pass them via `--config`:

    ```json title="geojson_config.json"
    {
      "max_zoom": 7,
      "min_zoom": 0,
      "layer_name": "annotations",
      "bounds": [0.0, 0.0, 10000.0, 10000.0]
    }
    ```

### Output structure

```text
output_dir/
  vectors/                 # MVT quadtree tiles
    {z}/{x}/{y}.pbf
  features.parquet/        # partitioned Parquet
    zoom={z}/...
```

See the [2D Tiling guide](2d-tiling.md) for the tile model and [TileJSON reference](../reference/tilejson.md) for vector metadata.

---

## Extending the registry

Adding a new converter is the same pattern the built-ins use: write a class with a `convert(self, input_dir, output_dir, config) -> dict` method, decorate it with `@register("name")`, and import the module so registration runs at import time.

```python
from mudm_tools.converters import register

@register("myformat")
class MyConverter:
    def convert(self, input_dir: str, output_dir: str, config: dict) -> dict:
        # ... do work, write tiles to output_dir ...
        return {"total_time": 0.0, "feature_count": 0, "timings": {}}
```

The `register` decorator stores the class in the module-level `_REGISTRY` and returns the class unchanged. Once the module is imported, `list_formats()` will include `"myformat"` and `convert("myformat", ...)` will dispatch to it. The built-in converters register themselves via the `from . import xenium / obj / geojson` lines at the bottom of `mudm_tools/converters/__init__.py`.

## Module reference

::: mudm_tools.converters.xenium
    options:
      show_root_heading: true
      members:
        - XeniumConverter
        - xenium_to_mudm

::: mudm_tools.converters.obj
    options:
      show_root_heading: true
      members:
        - ObjConverter

::: mudm_tools.converters.geojson
    options:
      show_root_heading: true
      members:
        - GeoJsonConverter

## See also

- [2D Tiling guide](2d-tiling.md) — the MVT + Parquet tile model the GeoJSON and Xenium converters produce.
- [3D Tiling guide](3d-tiling.md) — the octree 3D Tiles model the OBJ converter produces.
- [CLI reference](../reference/cli.md) — full command-line reference, including `mudm-serve`.
