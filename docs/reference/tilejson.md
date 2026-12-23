# TileJSON for muDM

This page is the **specification and model reference** for *TileJSON for muDM* — the JSON descriptor that ties a pyramid of tiled muDM data (vector or binary) together. It defines the object structure, the extension properties muDM adds on top of the upstream TileJSON 3.0.0 spec, and the Pydantic models that implement it.

!!! note "What this page is — and isn't"
    This page covers the **format** and the **data models** only. For step-by-step instructions on *generating* tiles with the original Python tooling (`TileWriter`, `TileReader`, `mudm2vt`), see the [Legacy Pipeline guide](../guides/legacy-pipeline.md). For the coordinate-system and multiscale concepts shared with OME-NGFF, see the [OME-NGFF guide](../guides/ome-ngff.md).

## Purpose

This specification outlines how to use TileJSON to integrate tiled muDM data, both in JSON form as well as binary form. It provides examples of how TileJSON can be used to specify the tiling scheme and zoom levels for muDM data and its binary equivalent. It is based on the [TileJSON 3.0.0 specification](https://github.com/mapbox/tilejson-spec/blob/master/3.0.0/README.md), but extends it by recommending additional properties to enable integration of muDM data and fit the purposes of microscopy imaging. The recommendations provided here are not intrinsic to the original TileJSON specification but have been tailored to suit the needs of microscopy metadata annotation and integration with muDM. However, all suggestions are designed to maintain compatibility with the original TileJSON specification.

## Background of TileJSON

[TileJSON](https://github.com/mapbox/tilejson-spec/) is a widely-used format in mapping applications for specifying tilesets. Developed to streamline the integration of different map layers, TileJSON is essential for ensuring consistency across mapping platforms. It describes tilesets through a JSON object, detailing properties like tile URLs, zoom levels, and spatial coverage.

## TileJSON for muDM object structure

The top-level object describes a complete tileset. Properties marked **Required** must be present for the object to be a valid TileJSON; the rest are optional extensions or upstream fields muDM carries through.

- **`tilejson`:** Specifies the version of the TileJSON spec being used. Required for all TileJSON objects.
- **`name`:** The name of the tileset. Optional but recommended.
- **`description`:** Provide a brief description of the tileset. Optional but recommended.
- **`version`:** The version of the tileset. Optional but recommended.
- **`attribution`:** A link to the data source or other attribution information, e.g. organisational origin. Optional but recommended.
- **`tiles`:** Required. The URL pattern for accessing the vector tiles. The `urlbase/{zlvl}/{t}/{c}/{z}/{x}/{y}` is the recommended default naming pattern for the tiles, in this order, where `urlbase` is the base URL (e.g. `http://example.com/tiles`), `{zlvl}` is the zoom level, `{t}` is the tileset timestamp, `{c}` is the channel, `{z}` is the z coordinate, and `{x}` and `{y}` are the x and y coordinates, respectively. If not using a timestamp, channel, or z coordinate, these can be omitted. The zoom level should always be first.
- **`minzoom` and `maxzoom`:** Defines the range of zoom levels for which the tiles are available.
- **`bounds`:** Optional. Specifies the geometrical bounds included in the tileset. Specified as an array of minimum four numbers in the order `[minX, minY, maxX, maxY]`, but may include up to a further six numbers for a total of ten, `[minT, minC, minZ, minX, minY, maxT, maxC, maxZ, maxX, maxY]`, where `minT` is the minimum tileset timestamp, `minC` is the minimum channel, `minZ` is the minimum z coordinate, `minX` and `minY` are the minimum x and y coordinates, `maxT` is the maximum tileset timestamp, `maxC` is the maximum channel, `maxZ` is the maximum z coordinate, and `maxX` and `maxY` are the maximum x and y coordinates.
- **`center`:** Optional. Indicates the center and suggested default view of the tileset. Minimum of three numbers in the order `[x, y, zoom]`, but may include up to a further three numbers for a total of six, `[t, c, z, x, y, zoom]`, where `t` is the tileset timestamp, `c` is the channel, `z` is the z coordinate, `x` and `y` are the x and y coordinates, and `zoom` is the zoom level. Zoom level should be last.
- **`vector_layers`:** Required. Describes each layer within the vector tiles, and has the structure documented in [Vector layer object](#vector-layer-object) below.
- **`fillzoom`:** Optional. An integer specifying the zoom level from which to generate overzoomed tiles.
- **`legend`:** Optional. Contains a legend to be displayed with the tileset.
- **`multiscale`:** Optional. A multiscale object as defined in [Multiscale object](#multiscale-object). If this property is not present, the default coordinate system is assumed to be the same as the image coordinate system, using cartesian coordinates and pixels as units.
- **`scale_factor`:** Optional. A float specifying the scale factor for the tileset. The Pydantic field default is `None` (the field is simply omitted); per this specification a consumer SHOULD assume a scale factor of `2` when the field is absent. Unless the use case requires a different scale factor, it is highly recommended to rely on `2`, as it is widely supported and assumed by many viewers.

The following fields of TileJSON may be used if the use case requires it, and are included here for completeness:

- **`scheme`:** The tiling scheme of the tileset.
- **`grids`:** The URL pattern for accessing grid data.
- **`data`:** Optional. The URL pattern for accessing data. Used for GeoJSON originally, which in this specification is replaced by muDM and used in the `tiles` field.
- **`template`:** Optional. Contains a mustache template to be used to format data from grids for interaction.

### Vector layer object

The `vector_layers` array is **required**; each entry describes one layer within the vector tiles.

| Property | Required | Description |
| --- | --- | --- |
| `id` | Yes | A unique identifier for the layer. |
| `fields` | Yes | A map of fields (attributes) to their data types. For muDM, this can either be an empty map, or a simple datatype indicator that is either `String`, `Number`, or `Bool`. Complex data types such as arrays or objects are **not** allowed. |
| `fieldranges` | No | A map of field names to their numeric ranges, e.g. `{"label": [0, 100], "channel": [0, 10]}`. |
| `fieldenums` | No | A map of field names to their possible values, e.g. `{"plate": ["A1", "A2", "B1", "B2"]}`. |
| `fielddescriptions` | No | A map of field names to human-readable descriptions, e.g. `{"plate": "Well plate identifier"}`. |
| `description` | No | A brief description of the layer. |
| `minzoom` / `maxzoom` | No | The range of zoom levels at which the layer is visible. |

!!! tip "Populating `fields`, `fieldranges`, and `fieldenums` automatically"
    You don't have to hand-write these. `mudm_tools.tilewriter.extract_fields_ranges_enums(microjson_file)` scans a muDM file's feature properties and returns `(field_names, field_ranges, field_enums)` that map directly onto these properties. See the [Legacy Pipeline guide](../guides/legacy-pipeline.md) for the end-to-end recipe.

### Multiscale object

A multiscale object represents the choice of axes (2–5D) and potentially their transformations that should be applied to the numerical data in order to arrive at the actual size of the object described. If the field is present, it MUST have the following property:

- `"axes"`: Representing the choice of axes as an array of [Axis objects](#axis-object).

It may contain **either** of, but NOT both of, the following properties:

- `"coordinateTransformations"`: Representing the set of coordinate transformations that should be applied to the numerical data in order to arrive at the actual size of the object described. It MUST be an array of objects, each object representing a coordinate transformation. Each object MUST have properties as follows:
    - `"type"`: Representing the type of the coordinate transformation. Currently supported types are `"identity"`, `"scale"`, and `"translation"`. If the type is `"scale"`, the object MUST have the property `"scale"`, representing the scaling factor. It MUST be an array of numbers, with the number of elements equal to the number of axes in the coordinate system. If the type is `"translation"`, the object MUST have the property `"translation"`, representing the translation vector. It MUST be an array of numbers, with the number of elements equal to the number of axes in the coordinate system. If the type is `"identity"`, the object MUST NOT have any other properties.
- `"transformationMatrix"`: Representing the transformation matrix from the coordinate system of the image to the coordinate system of the muDM object. It MUST be an array of arrays of numbers, with the number of rows equal to the number of axes in the coordinate system, and the number of columns equal to the number of axes in the image coordinate system. The transformation matrix MUST be invertible.

### Axis object

Together with the other axes in the `axes` array, an axis object represents the coordinate system of the muDM object (2D–5D). It MUST have the following property:

- `"name"`: Representing the name of the axis. It MUST be a string.

It may contain the following properties:

- `"type"`: The type of the axis. If present, it MUST be one of `"space"`, `"time"`, or `"channel"`.
- `"unit"`: Representing the units of the corresponding axis of the geometries in the muDM object. It MUST be one of the following values: `"angstrom"`, `"attometer"`, `"centimeter"`, `"decimeter"`, `"degree"`, `"exameter"`, `"femtometer"`, `"foot"`, `"gigameter"`, `"hectometer"`, `"inch"`, `"kilometer"`, `"megameter"`, `"meter"`, `"micrometer"`, `"mile"`, `"millimeter"`, `"nanometer"`, `"parsec"`, `"petameter"`, `"picometer"`, `"pixel"`, `"radian"`, `"terameter"`, `"yard"`, `"yoctometer"`, `"yottameter"`, `"zeptometer"`, `"zettameter"`.
- `"description"`: A string describing the axis.

### 3D raster assets

A 3D descriptor (`tilejson3d.json`) lists its files in `assets`, as muDM `Asset` objects: `role`, `href`, `media_type` and `title`, plus members particular to the kind of asset. A voxel volume is one `role: "raster"` asset per channel, the 3D twin of the 2D raster asset; with the media type `application/vnd.mudm.volume-bricks` its voxels are a multiscale pyramid of bricks, and it carries these members:

| Member | Type | Description |
| --- | --- | --- |
| `media_type` | string | `application/vnd.mudm.volume-bricks`: the voxels are muDM bricks, and the members below apply. `application/vnd.mudm.volume-shard`: the same bricks, one shard file per zoom read by byte ranges; its `href` is `{z}` only, and there is no `mudm:range`. `application/vnd.ome.zarr`: an OME-Zarr 0.5 image group (Zarr v3); its `href` is the store's group folder, and the members below that describe bricks do not apply. |
| `href` | string | The brick template, with `{z}`, `{x}`, `{y}`, `{d}` (zoom, then brick indices along columns, rows and slices), e.g. `volume/intensity/{z}/{x}/{y}/{d}.bin.gz` (a shard: `volume/intensity/{z}.shard`); relative to the descriptor's folder, or a server path starting with `/`. |
| `channel` | string | The channel's name, e.g. `intensity`. |
| `is_default` | boolean | `true` on the channel meant to show first. |
| `volume_size_vx` | `[int, int, int]` | Columns, rows and slices at full resolution, e.g. `[256, 256, 40]` (the 3D twin of `image_size_px`). |
| `max_zoom` | int | The zoom of full resolution; each lower zoom halves every axis, and zoom 0 fits in one brick, e.g. `2`. |
| `tile_size` | `[int, int, int]` | The brick in voxels, the same at every zoom, e.g. `[64, 64, 64]` (the 2D asset's integer, as a 3-list). |
| `mudm:range` | string | Bricks media type only. The template of a zoom's brick index, with `{z}`, e.g. `volume/intensity/{z}/range.bin`: two bytes per brick, min then max. |
| `mudm:window` | `[number, number]` | The input range that was mapped onto 0..255, e.g. `[0, 1200]`. On an OME-Zarr store of a type other than uint8 it is the display window in stored units, mapped onto 0..255 on load; absent, the store's `omero` window, then the type's range. |
| `mudm:floor` | `int` | Optional: the writer zeroed the voxels below this uint8 value before bricking; informative, readers need not act on it. |
| `mudm:channel_index` | `int` | OME-Zarr only: the index on the store's channel axis; absent, the asset's position among the assets of its volume group that share its `href`. |

The pyramid members (`volume_size_vx`, `max_zoom`, `tile_size`, and `mudm:range` on bricks only) are read only on the bricks and shard media types (an OME-Zarr store carries its levels in its own metadata, which the viewer reads); the same volume may be listed again under another media type for other readers, which take the asset whose media type they understand. When a volume is listed in several carriers the viewer reads (bricks or shards beside an OME-Zarr store, in one volume group), it draws the first-listed kind and leaves the other aside. The voxel-to-world matrix is the descriptor's `multiscale` `transformationMatrix` (4x4, from voxel index (column, row, slice) at full resolution to world). An asset MAY carry its own `multiscale`; when present it replaces the descriptor's `multiscale` for that asset, as in a descriptor that composes volumes with different matrices. The optional `mudm:volume` member is a group key: assets that share it are the channels of one volume (one matrix, one size), and assets without it are the descriptor's own volume. The brick layout, the zoom rule and the viewer's level choice are in the [3D tiling guide](../guides/3d-tiling.md#volume-datasets).

### 2D raster and vector assets

A 2D descriptor lists its pyramids as `role: "raster"` assets (one per channel) and at most one `role: "vector"` asset, plus, in a z-stack, at most one [per-plane vector source](#per-plane-vector-source). A raster asset carries `href`, `image_size_px`, `max_zoom`, `tile_size`, `is_default`, and optionally `channel`, `title` and `description` (the 2D viewer names a dataset's single image by its `title`; without one it uses a label chosen by platform; with several channels the toggle over them reads "Image channels"), and optionally `mudm:color` (`rrggbb`, with or without a leading `#`), the colour the 2D viewer opens the channel in when the dataset has several channels (without the member the viewer picks white for the channel that opens first and a palette colour for each other one), and `mudm:color_model`, which says what a pixel of the tiles is: `"rgb"` for a colour picture such as a stained section or a photograph, which the 2D viewer draws as stored, with no colour to choose and whatever `mudm:color` says; absent, a pixel is one intensity, drawn in the channel's colour. In a dataset's `metadata.json` the two are the `color` and `color_model` members of a `rasters` entry. A vector asset carries `href` and `media_type` `application/vnd.mapbox-vector-tile`. The `href` is a tile template such as `raster/{z}/{x}/{y}.jpg`, `raster/intensity/{d}/{z}/{x}/{y}.png` (a stack of one channel, `{d}` the slice) or `vectors/{z}/{x}/{y}.pbf`.

A pyramid may instead be packed into a [PMTiles](https://github.com/protomaps/PMTiles) v3 archive, read by HTTP byte ranges:

| Member | Type | Description |
| --- | --- | --- |
| `href` | string | The archive path, e.g. `raster.pmtiles`, `vectors.pmtiles`; for a stack `raster/intensity/{d}.pmtiles`, one archive per slice with `{d}` the slice token. |
| `media_type` | string | `application/vnd.pmtiles`. Readers that do not know it ignore the asset. A descriptor without `media_type` whose `href` ends in `.pmtiles` is read the same way. |
| `mudm:tree` | string | The tile template the archive replaced, e.g. `raster/{z}/{x}/{y}.jpg`; the hint that lets a tool restore the tree. |

Every other member of the asset is unchanged. The archive's header holds the tile type (PNG, JPEG or MVT) and the tile compression, and a reader goes by it. An image tile is the tree's file byte for byte (tile compression `NONE`). A vector tile is the tree's file gzip-compressed (tile compression `GZIP`), because a byte-range response is not compressed on the way; archives written before version 0.6.9 hold vector tiles uncompressed (`NONE`) and stay readable. A vector archive's metadata carries `vector_layers`. See the [2D tiling guide](../guides/2d-tiling.md#single-file-packaging-pmtiles).

A 2D raster asset may instead point at an [OME-Zarr](https://ngff.openmicroscopy.org/latest/) image store (OME-NGFF 0.5 on Zarr v3, or any store zarr-python opens), which keeps the source's stored values and data type. One asset per channel, all with the same `href`:

| Member | Type | Description |
| --- | --- | --- |
| `href` | string | The store's group folder, relative to the descriptor's folder, e.g. `raster/image.ome.zarr`. It has no template keys. |
| `media_type` | string | `application/vnd.ome.zarr`. The members `tile_size` and `mudm:tree` do not apply: the store's metadata gives levels, sizes and chunks. Readers select raster assets by `media_type`; a reader that treats every raster asset as tiles misreads a store. |
| `channel`, `title`, `description`, `is_default` | | As on a tile-pyramid asset. |
| `image_size_px` | `[int, int]` | `[columns, rows]` of the store's finest level, e.g. `[50000, 40000]`. It must equal the store's. |
| `max_zoom` | int | `max(0, ceil(log2(max(columns, rows) / 256)))`, the rule the tile pyramids use; when the image is also listed as tiles, both carry the same value. For a store whose levels halve, as this writer's do, dataset `i` of the store is zoom `max_zoom - i`. |
| `mudm:channel_index` | int | The index on the store's channel axis. Give it when the store has more than one channel: the region reader (`read_ome_zarr_region`) then requires it, while the 2D viewer, without it, takes the asset's position among the assets with the same `href`, in descriptor order. |
| `mudm:window` | `[number, number]` | Optional. For a `uint8` store, informative: the input range that was mapped onto 0..255. For other data types, the display window `[low, high]` in stored units; absent, the store's `omero` window of that channel. |
| `mudm:color` | string | Optional `rrggbb`; absent, the store's `omero` colour. |

A descriptor may list the tile assets and the store assets of one image. They are two carriers of one image, not extra channels. Store assets are raster assets too, so a reader that wants picture tiles selects by `media_type`. Pixel (column, row) of the store's finest level is pixel (column, row) of the descriptor's frame; the store's own transforms do not move the image. The order of the raster assets picks the carrier drawn first: the 2D viewer opens on the kind (tiles or store) whose asset comes first, and offers a switch to the other. The store the writer makes, how to list it and how to read values from it are in the [2D tiling guide](../guides/2d-tiling.md#ome-zarr-images).

### Per-plane vector source

A z-stack (a 2D descriptor with a slice axis) may hold a point layer twice: in the plain vector source, with the points of every plane together, and in a per-plane vector source, tiled plane by plane. The plain source stays the dataset's vector source. A reader that does not know the per-plane source reads the plain one alone and draws everything it draws for a dataset without the per-plane source.

In a dataset's `metadata.json`, the per-plane source is the block `vectors_planes` beside `vectors`. In this invented example, a stack of three planes has a `cells` layer and a `points` layer, and `points` also has a per-plane form:

```json
{
  "depth": {"slice_count": 3, "z_index_format": "z{:03d}", "z_spacing_um": 1.5, "z_origin_um": 10.0},
  "vectors": {
    "path": "vectors/{z}/{x}/{y}.pbf",
    "layers": [
      {"id": "cells", "name": "cells", "type": "polygon", "color": "#44aaff",
       "min_zoom": 0, "max_zoom": 3, "feature_count": 25},
      {"id": "points", "name": "points", "type": "point", "color": "#ff4444",
       "min_zoom": 1, "max_zoom": 3, "feature_count": 1200}
    ]
  },
  "vectors_planes": {
    "path": "vectors_planes/{d}/{z}/{x}/{y}.pbf",
    "per_plane_of": "vectors",
    "layers": [
      {"id": "points", "name": "points", "type": "point", "color": "#ff4444",
       "min_zoom": 2, "max_zoom": 4, "feature_count": 1200,
       "tag_scales": {"z": 0.1, "qv": 0.1}}
    ]
  }
}
```

| Member | Description |
| --- | --- |
| `path` | The tile template. `{d}` is the plane token the rasters use, the plane's index in `depth.z_index_format` (`z000`, `z001`, `z002`), and `{z}/{x}/{y}` is the tile. A plane without features has no folder: its tiles answer 404, which a reader takes as an empty tile. |
| `per_plane_of` | The block this one is the per-plane form of: `"vectors"`. |
| `layers` | Layer entries, as in `vectors`. Each is the per-plane form of the layer of `vectors` with the same `id`. Its `min_zoom` and `max_zoom` are the zoom range of the per-plane tiles, which may differ from the plain layer's. |

`tag_scales`, on a layer entry of `vectors` or of `vectors_planes`, maps an integer property of the layer's features to the size of its unit. `{"z": 0.1}` says that `z` counts tenths, so a point with `z` 123 has the value 12.3. The tiler's [integer tags](../guides/2d-tiling.md#integer-tags) write such properties: give each tag the `scale` it was written with. A layer's scales hold for both of its sources. When both entries of a layer name the same tag, the scale on the `vectors` entry is used.

`depth.z_origin_um` is where the first plane lies on the z axis, in micrometres. It is informative: the viewer keeps it and draws nothing from it.

In a TileJSON for muDM, the per-plane source is a second `role: "vector"` asset. It carries `mudm:per_plane_of`, the `href` of the plain vector asset, and `mudm:layers`, the ids of the `vector_layers` entries it holds. A `vector_layers` entry may carry `mudm:tag_scales`, and the `multiscale` may carry `mudm:z_origin_um`. The same invented stack:

```json
{
  "multiscale": {
    "axes": [{"name": "x", "unit": "micrometer"}, {"name": "y", "unit": "micrometer"},
             {"name": "z", "unit": "micrometer"}],
    "coordinateTransformations": [{"type": "scale", "scale": [0.5, 0.5, 1.5]}],
    "mudm:slice_count": 3, "mudm:z_index_format": "z{:03d}", "mudm:z_origin_um": 10.0
  },
  "vector_layers": [
    {"id": "cells", "fields": {}, "minzoom": 0, "maxzoom": 3,
     "mudm:type": "polygon", "mudm:color": "#44aaff", "mudm:feature_count": 25},
    {"id": "points", "fields": {}, "minzoom": 1, "maxzoom": 3,
     "mudm:type": "point", "mudm:color": "#ff4444", "mudm:feature_count": 1200,
     "mudm:tag_scales": {"z": 0.1, "qv": 0.1}}
  ],
  "assets": [
    {"role": "vector", "href": "vectors/{z}/{x}/{y}.pbf",
     "media_type": "application/vnd.mapbox-vector-tile"},
    {"role": "vector", "href": "vectors_planes/{d}/{z}/{x}/{y}.pbf",
     "media_type": "application/vnd.mapbox-vector-tile",
     "mudm:layers": ["points"], "mudm:per_plane_of": "vectors/{z}/{x}/{y}.pbf"}
  ]
}
```

The plain source is the first `role: "vector"` asset without `mudm:per_plane_of`, and the per-plane source is the first one with it. List the plain asset first, so that a reader that takes the first vector asset reads the plain source. The per-plane layers are the `vector_layers` entries that `mudm:layers` names, with their zoom range and members, so in this form a layer's two sources share one zoom range. `mudm:tag_scales` holds for both sources of the layer. With the per-plane layer's zoom range set to that of its `vector_layers` entry, the `metadata.json` example above and this one give the 2D viewer the same dataset.

A reader ignores the per-plane source, and the dataset is read as without it, when its path has no `{d}` or the dataset has no slice axis (no `depth`). It ignores one per-plane layer whose `id` is not a layer of the plain source, and keeps the others. It ignores one scale that is not a finite number above 0, and keeps the layer's other scales. The 2D viewer's default page writes one console line for each, naming the dataset and the reason.

In the 2D viewer (`index.html`):

- **The switch.** Under the row of each layer with a per-plane form, the layer panel shows two buttons, `All planes` and `This plane`. Every dataset load starts on `All planes`. A dataset without a per-plane source shows no switch.
- **All planes.** The layer is drawn from the plain source. Nothing is read from the per-plane path.
- **This plane.** The layer's features in the plain source are not drawn and cannot be hovered or picked. The layer is drawn from the per-plane source at the plane of the Z slider: `{d}` becomes that plane's token. Moving the slider loads the new plane's tiles and stops drawing the plane left. A plane without features shows none of the layer. The other layers, such as `cells`, still come from the plain source. The layer's tick box, the name filter, "Filter by", the colours, the point size, hover and pin act on the layer the same way in both modes.
- **Zoom.** Per-plane tiles are read only within the per-plane source's zoom range, from the lowest `min_zoom` to the highest `max_zoom` of its layers. Past its highest zoom, its deepest tiles are enlarged, as for the plain source. The page's zoom limit counts the deepest zoom of either source.
- **The property card.** A property named in the layer's `tag_scales` is shown under its own name as value × scale, with the decimals the scale has: one for 0.1 (`z: 12.3`), none for 1, two for 0.25. Other properties are shown as stored.
- **Memory.** While both sources are drawn, they share the memory the page keeps for vector tiles, half each.

The Leaflet page (`leaflet.html`) draws the plain source and ignores the per-plane source.

## General tiling requirements

This specification is designed to be compatible with the [Vector Tile Specification](https://github.com/mapbox/vector-tile-spec/blob/master/2.1/README.md) and the [TileJSON 3.0.0 specification](https://github.com/mapbox/tilejson-spec/blob/master/3.0.0/README.md). The Vector Tile Specification specifically requires vector tiles to be **agnostic of the global coordinate system** — each tile carries a relative coordinate system, and the mapping back to global coordinates is defined in the TileJSON (via `bounds`). Our ambitions in general are to follow the same principles.

!!! warning "Use `.pbf`, not `.mvt`, for binary tiles"
    One difference from upstream: we recommend the file ending for binary tiles be **`.pbf`** instead of `.mvt`, to avoid confusion with the Mapbox Vector Tile format. The binary tiles should be encoded in the [Protobuf format](https://protobuf.dev/) as defined in the Vector Tile Specification.

## Pydantic models for TileJSON for muDM

The TileJSON-for-muDM models live in the **core `mudm` package** at `mudm.tilemodel` (not in `mudm_tools`). The legacy pipeline (`TileWriter` / `TileReader` / `TileHandler`) is constructed from a `mudm.tilemodel.TileModel` instance.

!!! example "Building a `TileModel` in code"
    ```python
    from mudm.tilemodel import TileLayer, TileModel
    from mudm_tools.tilewriter import extract_fields_ranges_enums, getbounds

    microjson_file = "data.json"

    # Derive layer schema + bounds straight from a muDM file
    field_names, field_ranges, field_enums = extract_fields_ranges_enums(microjson_file)
    bounds = getbounds(microjson_file, square=True)  # [minx, miny, maxx, maxy]

    layer = TileLayer(
        id="image_layer",
        fields=field_names,
        fieldranges=field_ranges,
        # NOTE: field_enums values are Python sets — convert to lists before
        # JSON serialization (e.g. {k: sorted(v) for k, v in field_enums.items()})
        fieldenums={k: sorted(v) for k, v in field_enums.items()},
        minzoom=0,
        maxzoom=10,
    )

    tile_model = TileModel(
        tilejson="3.0.0",
        name="2D Data Example",
        tiles=["http://example.com/tiled_example/{z}/{x}/{y}.pbf"],
        minzoom=0,
        maxzoom=10,
        bounds=bounds,
        vector_layers=[layer],
    )
    ```

### TileJSON

The version-field model from the core package.

::: mudm.tilemodel.TileJSON
    options:
      show_root_heading: true

### TileModel

The core TileJSON pyramid configuration model. Beyond the standard TileJSON fields (`tilejson`, `tiles`, `name`, `description`, `version`, `attribution`, `template`, `legend`, `scheme`, `grids`, `data`, `minzoom`, `maxzoom`, `bounds`, `center`, `fillzoom`, `vector_layers`) it adds the muDM extensions `multiscale` and `scale_factor`. This is the object passed to `TileWriter`, `TileReader`, and `TileHandler`.

::: mudm.tilemodel.TileModel
    options:
      show_root_heading: true

### TileLayer

The core vector-layer descriptor model. Beyond the standard TileJSON `vector_layers` fields (`id`, `fields`, `minzoom`, `maxzoom`, `description`) it adds the muDM extensions `fieldranges`, `fieldenums`, `fielddescriptions`, and `vocabularies`.

::: mudm.tilemodel.TileLayer
    options:
      show_root_heading: true

## TileJSON for muDM example with vector layers

The example below illustrates a TileJSON for a muDM tileset with multiple layers of detail. The tileset has a single vector layer that describes images. The `fields` property of the layer specifies the attributes of the layer, including the data types of the attributes. The `tiles` property specifies the URL pattern for accessing the vector tiles, which in this case is a 2D data set (no channels, time, or z-axis) with a zoom level.

The tile files are organized according to the tiling scheme, with the directory structure `zlvl/x/y.json` where `zlvl` is the zoom level, `x` is the x coordinate, and `y` is the y coordinate. The muDM files contain the muDM objects for the corresponding tiles. For example, the muDM object for the tile at zoom level 1, tile `(0, 1)` is located at `tiled_example/1/0/1.json`. Examples for muDM objects at zoom levels 0, 1, and 2 are provided further down.

```json
{
    "tilejson": "3.0.0",
    "name": "2D Data Example",
    "description": "A tileset showing 2D data with multiple layers of detail.",
    "version": "1.0.0",
    "attribution": "<a href='http://example.com'>Example</a>",
    "tiles": [
        "http://example.com/tiled_example/{zlvl}/{x}/{y}.json"
    ],
    "minzoom": 0,
    "maxzoom": 10,
    "bounds": [0, 0, 24000, 24000],
    "center": [12000, 12000, 0],
    "vector_layers": [
        {
            "id": "Tile_layer",
            "description": "Tile layer",
            "minzoom": 0,
            "maxzoom": 10,
            "fields": {
              "plate": "String",
              "image": "String",
              "label": "Number",
              "channel": "Number"
            }
        }
    ],
    "fillzoom": 3,
    "multiscale": {
        "axes": [
            {
                "name": "x",
                "unit": "micrometer",
                "type": "space",
                "description": "x-axis"
            },
            {
                "name": "y",
                "unit": "micrometer",
                "type": "space",
                "description": "y-axis"
            }
        ],
        "transformationMatrix": [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]
    }
}
```

## Tiled binary TileJSON

In addition to the JSON format, tiles may be encoded in a binary Protobuf format. Below is a similar example to the one above, but for binary tiles. The `tiles` property specifies the URL pattern for accessing the binary tiles (note the `.pbf` ending). The `fillzoom` property specifies the zoom level from which to generate overzoomed tiles, which in this case starts at level 3, after the last specified layer. This example also demonstrates the muDM `fieldranges`, `fieldenums`, and `fielddescriptions` extension properties.

```json
{
    "tilejson": "3.0.0",
    "name": "2D Data Example",
    "description": "A tileset showing 2D data with multiple layers of detail.",
    "version": "1.0.0",
    "attribution": "<a href='http://example.com'>Example</a>",
    "tiles": [
        "http://example.com/tiled_example/{zlvl}/{x}/{y}.pbf"
    ],
    "minzoom": 0,
    "maxzoom": 10,
    "bounds": [0, 0, 24000, 24000],
    "center": [12000, 12000, 0],
    "vector_layers": [
        {
            "id": "tile_layer",
            "description": "Tile layer",
            "minzoom": 0,
            "maxzoom": 10,
            "fields": {
              "plate": "String",
              "image": "String",
              "label": "Number",
              "channel": "Number"
            },
            "fieldranges": {
              "label": [0, 100],
              "channel": [0, 10]
            },
            "fieldenums": {
              "plate": ["A1", "A2", "B1", "B2"],
              "image": ["image1.tif", "image2.tif", "image3.tif"]
            },
            "fielddescriptions": {
              "plate": "Well plate identifier",
              "image": "Image filename",
              "label": "Label identifier",
              "channel": "Channel identifier"
            }
        }
    ],
    "fillzoom": 3
}
```

## Tiled muDM examples

The following are examples of the per-tile muDM objects that the TileJSON above points to. The detailed levels are each a `FeatureCollection` whose coordinates are expressed in the global coordinate space defined by the tileset `bounds`. The coarsest level may instead serve a TileJSON *descriptor* as an overview, as shown for Level 0 below.

### Level 0

At the coarsest zoom, this tile is a TileJSON descriptor (an overview of the tileset) rather than a `FeatureCollection`. Example URL: `http://example.com/tiles/0/0/0.json`

```json
{
    "tilejson": "3.0.0",
    "name": "2D Data Example",
    "description": "A tileset showing 2D data with multiple layers of detail.",
    "version": "1.0.0",
    "attribution": "<a href='http://example.com'>Example</a>",
    "tiles": [
        "http://example.com/tiled_example/{zlvl}/{x}/{y}.json"
    ],
    "minzoom": 0,
    "maxzoom": 10,
    "bounds": [0, 0, 24000, 24000],
    "center": [12000, 12000, 0],
    "format": "json",
    "vector_layers": [
        {
            "id": "image_layer",
            "description": "Image layer",
            "minzoom": 0,
            "maxzoom": 10,
            "fields": {
              "plate": "String",
              "image": "String",
              "label": "Number",
              "channel": "Number"
            }
        }
    ],
    "fillzoom": 3
}
```

### Level 1

A muDM object at zoom level 1, tile `(0, 1)`. Example URL: `http://example.com/tiles/1/0/1.json`

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [0, 10000],
            [10000, 10000],
            [10000, 20000],
            [0, 20000],
            [0, 10000]
          ]
        ]
      },
      "properties": {
        "label": 3
      }
    }
  ],
  "multiscale": {
    "axes": [
      {
        "name": "x",
        "type": "space",
        "unit": "micrometer",
        "description": "x-axis"
      },
      {
        "name": "y",
        "type": "space",
        "unit": "micrometer",
        "description": "y-axis"
      }
    ]
  },
  "properties": {
    "plate": "label",
    "image": "x00_y01_p01_c1.ome.tif",
    "channel": 1.0
  }
}
```

### Level 2

A muDM object at zoom level 2, tile `(1, 3)`. Example URL: `http://example.com/tiles/2/1/3.json`

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [5000, 15000],
            [10000, 15000],
            [10000, 20000],
            [5000, 20000],
            [5000, 15000]
          ]
        ]
      },
      "properties": {
        "label": 13
      }
    }
  ],
  "multiscale": {
    "axes": [
      {
        "name": "x",
        "type": "space",
        "unit": "micrometer",
        "description": "x-axis"
      },
      {
        "name": "y",
        "type": "space",
        "unit": "micrometer",
        "description": "y-axis"
      }
    ]
  },
  "properties": {
    "plate": "label",
    "image": "x00_y01_p01_c1.ome.tif",
    "channel": 1.0
  }
}
```

## See also

- [Legacy Pipeline guide](../guides/legacy-pipeline.md) — generating and reading these tiles with `TileWriter`, `TileReader`, and `mudm2vt`.
- [OME-NGFF guide](../guides/ome-ngff.md) — the multiscale and coordinate-system concepts muDM shares with OME-NGFF.
- [Python API reference](python-api.md) — the full `mudm_tools` API surface.
