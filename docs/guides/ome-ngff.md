# Extending OME-NGFF with Tiled Data Models: Integrating TileJSON, muDM, and Vector Tiling

!!! note "Design / integration note"
    This page is a conceptual integration spec, not an API reference. It explores
    how a tile-descriptor layer ([TileJSON](https://github.com/mapbox/tilejson-spec/tree/master/3.0.0))
    can bridge [OME-NGFF](https://ngff.openmicroscopy.org/latest/) chunked
    multiscale arrays with vector-tile payloads expressed in **muDM** and binary
    formats. It documents the data-model argument behind `mudm-tools`; it does not
    describe an installed CLI or Python entry point. For the concrete tile
    descriptor that `mudm-tools` emits, see the
    [TileJSON-for-muDM reference](../reference/tilejson.md); for the practical
    raster/vector tiling workflow, see the [2D Tiling guide](2d-tiling.md).

!!! info "In practice"
    mudm-tools writes OME-Zarr 0.5 (Zarr v3) volumes and the 3D viewer reads them, as muDM `role: "raster"` assets with the media type `application/vnd.ome.zarr`: the descriptor holds the matrix, the frame and the links to meshes, and the store holds the voxels, windows and colours. A store from elsewhere opens through a descriptor built by `describe_ome_zarr`. See [Volume datasets](3d-tiling.md#volume-datasets).

    The same holds for 2D images: `write_ome_zarr_image` writes an OME-Zarr 0.5 image store beside a dataset's picture tiles, with the source's data type and every channel, and the descriptor lists it as `role: "raster"` assets with the same media type. A store from elsewhere (OME-NGFF 0.4 on Zarr v2 or 0.5 on Zarr v3) is described by `describe_ome_zarr_image` and listed with `link_ome_zarr_image`, and `read_ome_zarr_region` reads stored values back. The 2D viewer draws such a store with a display window per channel and shows its stored values under the cursor. See [OME-Zarr images](2d-tiling.md#ome-zarr-images).

!!! info "Which stores the viewers read"
    Both viewers read OME-Zarr 0.5 on Zarr v3 only, through the same decoder file (`ZarrDecode.js`), for these chunk compressions:

    - **gzip**, undone by the browser's own decompression;
    - **blosc**, with zstd, lz4 or lz4hc inside and byte shuffle or none (a store whose metadata names bit shuffle, or another compressor inside, is refused when it is opened);
    - **plain zstd**;
    - **uncompressed** chunks.

    This covers a store written with zarr-python's defaults. Anything else (OME-NGFF 0.4 on Zarr v2, bit shuffle, another compressor inside blosc, another codec or data type) is not drawn: when the store is opened, the viewer names the store and the reason in one console line (`unsupported Zarr codec: <name>`, `unsupported Zarr codec: blosc (<compressor>)`, `OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)`), the 2D viewer also shows that line under the image toggle and draws the tile pyramid instead when the dataset lists one, and the 3D viewer reports the failed load. A chunk that cannot be read later (a failed request other than a 404 or 403, a damaged frame) is drawn as the fill value by the 2D viewer, which says so once per store in one console line and under the image toggle; in the 3D viewer it fails the level being loaded, with a console line. A host that ignores `Range` requests and answers with the whole file is read too (the asked bytes are cut from it, with one console warning per store), and a host that answers 403 for a chunk or shard file that is not there is read as the fill value, also with one warning per store. The 3D viewer's own tiler formats (gzipped bricks and shard files) are unchanged.

## Introduction

[OME Next-Generation File Format](https://ngff.openmicroscopy.org/latest/) is a
format for storing bioimaging data in the cloud, for which there is a growing
need to integrate with established vector tiling formats widely used in
geospatial applications. Vector tiling formats like
[Mapbox Vector Tiles (MVT)](https://github.com/mapbox/vector-tile-spec) and
[muDM](https://github.com/NovagenResearch/mudm) and tiling descriptors like
[TileJSON](https://github.com/mapbox/tilejson-spec/tree/master/3.0.0), which has
been adapted to muDM (see the [TileJSON reference](../reference/tilejson.md)),
provide a standardized way to access and visualize large datasets. This document
explores how these tiling models can be integrated with OME-NGFF.

The **TileJSON** serves as an endpoint mapping that can bridge between NGFF's
chunked multiscale data structures and other tiling models. Tiles may then be of
different formats:

- **muDM**: muDM may be used for each tile, using its intrinsic coordinate
  system to annotate the features of the tile.
- **JSON Vector tiles**: JSON representations of vector data, like Mapbox Vector
  Tiles (MVT) in JSON format.
- **Binary tile formats** encoded either like Mapbox Vector Tiles (MVT,
  protobuf-encoded tiles), or GeoParquet (Apache Parquet-based vector tiles).

## Background: OME-NGFF

**OME-NGFF** provides a standardized way to store large image datasets (in for
example Zarr format) with metadata describing scale transformations, coordinate
systems, and multiple resolution levels. Each resolution level consists of a set
of chunked arrays, allowing efficient partial retrieval and processing of large
images by tiled raster data.

Key features of NGFF:

- **Multidimensional data** (2-5D): time (t), channel (c), z-depth (z), and
  spatial dimensions (y, x).
- **Multiscale pyramids**, each level providing a different resolution.
- **Flexible coordinate transformations** that can place data in a variety of
  coordinate reference systems (CRS).

## TileJSON as an endpoint mapping layer

**TileJSON** is a well-established specification within the geospatial community
that describes tiled data sources via a simple JSON schema. It is commonly used
in web mapping to:

- Reference a set of tiled resources (raster or vector) defined by zoom levels
  and tile coordinates (z/x/y). The standard order differs from NGFF's (z/y/x).
- Provide metadata such as bounding boxes, attribution, min/max zoom levels, and
  tile endpoints.

While TileJSON has traditionally been used in 2D applications, there is nothing
that hinders it from being used with higher dimensions, including 5D as with
NGFF. The muDM implementation of TileJSON outlines such usage. It thus can be
used to map endpoints for a coordinate system that is not strictly geospatial,
given the following:

1. NGFF's multiscale pyramids could be mapped directly to TileJSON's `zoom`
   levels; however, TileJSON assumes a zoom factor of 2, while NGFF may have
   arbitrary scale factors. This may require additional adaptions of the
   TileJSON schema, to allow for arbitrary scale factors. This could be done by
   defining a new `scale_factor` field in the TileJSON schema. Following this,
   the `Multiscale` class in muDM should be moved to the TileJSON schema.
2. Associate NGFF array chunks with tile indices (z/x/y) derived from spatial
   transformations, given the NGFF multiscale metadata and the corresponding
   TileJSON metadata.
3. A practical observation is that if the multiscale pyramids differ,
   transformations between the two systems are needed, in addition to what is
   described above, which could be avoided by using the same multiscale pyramid
   structure in both systems. This is also valid for the tile size (expressed in
   the global coordinates), which should be the same in both systems for a
   specific zoom level.
4. Layering of data is supported in TileJSON, as the array `vector_layers` in
   its schema. Layers are thus stored together for each tile, as a contrast to
   NGFF, where the layers are stored in separate arrays as labeled images.
5. The NGFF raster data hierarchy could be expressed with a TileJSON which does
   not have a vector layer but instead just maps the raster data endpoints as
   formatted in the field `tiles` in the TileJSON schema.

!!! tip "Keep the pyramids aligned"
    The single biggest simplification is to share the same multiscale pyramid
    (and per-zoom tile size) between the NGFF store and the TileJSON descriptor.
    When the zoom levels and tile sizes match, no coordinate transformation is
    needed between the two systems — tile indices map one-to-one onto NGFF
    chunks. See point 3 above.

## Incorporating muDM and Vector Tiles

**muDM** is a valid GeoJSON but with a few extra additions, including for example
feature classes and parent-relations between features. It aligns well with
TileJSON as individual tiles could be specified in muDM, but with the same
agnostic coordinate system as for the binary vector tiles, and the intermediate
vector tile JSON.

**Vector Tiles** is a binary format for encoding vector data in tiles, either
using protobuf, or directly as vector tile JSON, or some other format, like
GeoParquet. Protobuf is widely used in geospatial applications to express them in
compact form. The MVT format can be used to represent vector data in a tile-based
system, with each tile containing a subset of the vector data. The MVT format is
well-suited for representing vector data in a tile-based system, as it allows for
efficient storage and retrieval of vector data.

## NGFF Labels and Vector Tiles

NGFF labels can be represented as vector tiles, where each tile contains a subset
of the labels. This allows for efficient storage and retrieval of labels, as well
as the ability to overlay them on raster data. Labels can be stored as both
raster data and vector tiles, providing flexibility for different tools and
applications. It is strongly suggested to use the same identifier for the labels
in the NGFF and the vector tiles, to allow for easy integration between the two
systems.

## Conclusion

TileJSON can serve as a bridge between OME-NGFF and individual vector tiles
expressed in different formats, including muDM and binary vector tiles. This
integration provides a standardized way to access and visualize large datasets
while allowing efficient storage and retrieval of vector data. By aligning
coordinate reference systems and handling higher-dimensional data through slicing
or conventions, seamless integration between OME-NGFF and tiling models is
achievable. Vector tiles may replace NGFF labels, or be stored in parallel for
flexibility. For practical use, zoom levels and tile sizes should be consistent
between the two systems.

The current version of muDM must be adapted to support the NGFF data model, and
the TileJSON schema should be extended to support arbitrary scale factors.

## Related pages

- [TileJSON reference](../reference/tilejson.md) — the concrete TileJSON-for-muDM
  descriptor emitted by `mudm-tools`, including the `scale_factor` and
  `vector_layers` extensions discussed above.
- [2D Tiling guide](2d-tiling.md) — the practical workflow for slicing data into
  the tile pyramid this design note maps onto NGFF.
