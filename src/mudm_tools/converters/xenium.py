"""Xenium spatial transcriptomics → muDM tiled format.

Converts 10x Genomics Xenium output (boundaries, transcripts, DAPI image)
into MVT vector tiles, partitioned Parquet, and a PNG raster tile pyramid.

Source files:
    cell_boundaries.parquet     — polygon vertices (cell_id, vertex_x, vertex_y)
    nucleus_boundaries.parquet  — polygon vertices
    transcripts.parquet         — point detections (x_location, y_location, feature_name)
    morphology_focus.ome.tif    — DAPI fluorescence image
    experiment.xenium           — metadata (pixel_size)
    cells.parquet               — per-cell summary (cell_id, x_centroid, y_centroid, …)
    cell_feature_matrix/        — sparse expression matrix (cells × features)
        ├── matrix.mtx.gz
        ├── barcodes.tsv.gz
        └── features.tsv.gz
    analysis/clustering/.../clusters.csv  — graph clustering assignments
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import register


def _find_morphology_image(data_dir: Path) -> Path | None:
    """Locate the DAPI morphology image inside a Xenium output bundle.

    Handles the layouts 10x has shipped across XOA versions:
      * ``morphology_focus/ch0000_dapi.ome.tif`` — named single-channel DAPI (e.g. XOA 4.0)
      * ``morphology_focus/morphology_focus_0000.ome.tif`` — numbered per-channel files
        (XOA 2.0/3.0); channel 0 is DAPI by Xenium convention
      * ``morphology_focus.ome.tif`` — single-file morphology image

    Returns the first existing candidate, or ``None`` if no DAPI image is present.
    """
    candidates = [
        data_dir / "morphology_focus" / "ch0000_dapi.ome.tif",
        data_dir / "morphology_focus" / "morphology_focus_0000.ome.tif",
        data_dir / "morphology_focus.ome.tif",
    ]
    return next((p for p in candidates if p.exists()), None)


# Mean points per tile a point layer may have at its lowest zoom (config key ``point_tile_budget``).
DEFAULT_POINT_TILE_BUDGET = 30_000


def _point_floor_zoom(
    n_points: int,
    bounds_px: tuple[float, float, float, float],
    grid_size: float,
    vector_max_zoom: int,
    budget: int | None,
) -> int:
    """The lowest zoom at which a point layer's mean points per tile is within ``budget``.

    The tiler keeps one point in ``2^(vector_max_zoom - z)`` at zoom ``z`` while a tile covers four
    times the area per level down, so points per tile double per level down. The mean at a zoom is the
    points kept there over the tiles its bounding box (``bounds_px``, in grid pixels) touches. The top
    zoom is returned when even it is over the budget: nothing is thinned there. ``0`` when there is no
    budget or no points.
    """
    if not budget or n_points <= 0:
        return 0
    x0, y0, x1, y1 = bounds_px

    def mean(z: int) -> float:
        side = grid_size / (2**z)
        tiles = (math.floor(x1 / side) - math.floor(x0 / side) + 1) * (
            math.floor(y1 / side) - math.floor(y0 / side) + 1
        )
        return n_points / (2 ** (vector_max_zoom - z)) / max(tiles, 1)

    z = vector_max_zoom
    while z > 0 and mean(z - 1) <= budget:
        z -= 1
    return z


def _grid_zoom(width_px: float, height_px: float) -> int:
    """The lowest zoom whose grid of 256-pixel tiles holds ``width_px`` x ``height_px`` (0 for no extent)."""
    side = max(width_px, height_px)
    if not math.isfinite(side) or side <= 256:
        return 0
    return math.ceil(math.log2(side / 256))


def _dropped_entry(layer_dropped: dict[str, int], name: str) -> dict[str, int]:
    """``{"dropped_count": n}`` for a layer with ``n`` features in no tile, else nothing."""
    return {"dropped_count": layer_dropped[name]} if name in layer_dropped else {}


# Pixels rescaled at a time by the raster step: its float temporaries are this many pixels, not a plane.
_RASTER_BAND_PIXELS = 1_000_000


def _histogram_percentiles(raw: np.ndarray, q: tuple[int, ...]) -> list:
    """The percentiles ``np.percentile(raw.astype(np.float32), q)`` gives, for an 8- or 16-bit image.

    They are taken from a histogram, so the plane is neither copied nor sorted. A percentile lies
    between two order statistics of the image; those come from the cumulative counts, and they are
    interpolated as numpy does it (float32 values, a float64 weight), so the result is the same number.
    """
    n = raw.size
    counts = np.zeros(np.iinfo(raw.dtype).max + 1, dtype=np.int64)
    rows = max(1, _RASTER_BAND_PIXELS // max(1, raw.shape[1]))
    for y in range(0, raw.shape[0], rows):
        counts += np.bincount(raw[y : y + rows].ravel(), minlength=counts.size)
    cumulative = np.cumsum(counts)

    def order_statistic(k: int):
        return np.float32(np.searchsorted(cumulative, k, side="right"))

    out = []
    for quantile in np.true_divide(np.asanyarray(q), 100):
        virtual = (n - 1) * quantile
        previous = int(np.floor(virtual))
        a = order_statistic(previous)
        b = order_statistic(min(previous + 1, n - 1))
        t = virtual - previous
        d = b - a
        out.append(a + d * t if t < 0.5 else b - d * (1 - t))
    return out


def _rescale_to_uint8(raw: np.ndarray) -> np.ndarray:
    """Map a 2D image to 8 bits between its 1st and 99th percentile.

    For 8- and 16-bit images the percentiles come from a histogram and the rescale runs in bands of
    rows, so the memory used is the 8-bit result plus one band's temporaries, with the same pixels as
    the whole-array computation. Other data types are rescaled on the whole plane.
    """

    def scale(block, lo, hi):
        return (np.clip((block - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)

    if raw.dtype not in (np.uint8, np.uint16) or raw.size == 0:
        whole = raw.astype(np.float32)
        p_lo, p_hi = np.percentile(whole, [1, 99])
        return scale(whole, p_lo, p_hi)

    p_lo, p_hi = _histogram_percentiles(raw, (1, 99))
    out = np.empty(raw.shape, dtype=np.uint8)
    rows = max(1, _RASTER_BAND_PIXELS // max(1, raw.shape[1]))
    for y in range(0, raw.shape[0], rows):
        out[y : y + rows] = scale(raw[y : y + rows].astype(np.float32), p_lo, p_hi)
    return out


@register("xenium")
class XeniumConverter:
    """Convert 10x Genomics Xenium data to muDM tiled format."""

    # Default layer colors for the viewer
    LAYER_COLORS = {
        "cells": "#00ffff",
        "nuclei": "#00ff00",
        "transcripts": "#ff4444",
    }

    def convert(
        self,
        input_dir: str,
        output_dir: str,
        config: dict[str, Any],
    ) -> dict:
        """Run the full Xenium → muDM conversion.

        Config keys:
            temp_dir (str): Temp directory for fragments. Default: system temp.
            max_zoom (int): Override the tile grid's zoom. Default: derived from the image, or
                from the extent of the data when the bundle has no image.
            point_zoom_offset (int): Transcripts start at max_zoom - offset. Default: 3.
            point_tile_budget (int): A point layer starts at the lowest zoom whose mean
                points per tile is within this, never below what point_zoom_offset
                allows. Default: 30000; 0 or None turns the rule off.
            id_column (str): Boundary ID column name. Default: "cell_id".
            skip_raster (bool): Skip raster tile generation. Default: False.
            max_batch_bytes (int): Byte budget of the vector-tile and Parquet
                encoding of each layer. Default: 8 GiB.
        """
        import pyarrow.parquet as pq

        from mudm_tools._rs import StreamingTileGenerator2D
        from mudm_tools.tiling2d import generate_pbf

        data_dir = Path(input_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        temp_dir = config.get("temp_dir", tempfile.gettempdir())
        max_zoom_override = config.get("max_zoom")
        point_zoom_offset = config.get("point_zoom_offset", 3)
        point_tile_budget = config.get("point_tile_budget", DEFAULT_POINT_TILE_BUDGET)
        id_column = config.get("id_column", "cell_id")
        skip_raster = config.get("skip_raster", False)
        # One budget for both encoding steps of a layer. Vector tiles: a layer
        # is read whole when twice its estimate fits, else in buckets of whole
        # tiles. Parquet: a chunk of shard files holds a third of it in estimate.
        max_batch_bytes = config.get("max_batch_bytes", 8 * 1024**3)

        # Path B (expression_lod): per-cell expression as muDM feature properties
        # on the cells layer — emitted to BOTH the PBF (MVT props) and the
        # Parquet `tags`, zoom-banded so the heavy `expression` tag rides only
        # the fine tiles. No sidecar. Default OFF → no behavior change.
        expr_cfg = config.get("expression_lod", {}) or {}
        expr_enabled = bool(expr_cfg.get("enabled", False))
        expr_min_zoom = int(expr_cfg.get("expr_min_zoom", 3))
        expr_topn = expr_cfg.get("topn")
        expr_layer = expr_cfg.get("layer", "cells")

        # Facets (Phase 1): high-cardinality / multifaceted per-object metadata
        # moves OUT of the tiles into a sibling, cell_id-keyed parquet store
        # joined at view time. Tiles keep only cell_id + total_counts. This is
        # an INDEPENDENT new path — the legacy expression_lod path is untouched.
        # Default OFF → no behavior change.
        facets_cfg = config.get("facets", {}) or {}
        facets_enabled = bool(facets_cfg.get("enabled", False))
        facets_layer = facets_cfg.get("layer", "cells")
        facets_meta = None

        timings: dict[str, float | dict[str, float]] = {}
        t_start = time.time()

        # Read pixel size
        experiment_path = data_dir / "experiment.xenium"
        um_per_px = self._read_um_per_px(experiment_path)
        print(f"Pixel size: {um_per_px} µm/px", flush=True)

        # Define layers
        layers = [
            ("cells", data_dir / "cell_boundaries.parquet", "polygon", id_column),
            ("nuclei", data_dir / "nucleus_boundaries.parquet", "polygon", id_column),
            ("transcripts", data_dir / "transcripts.parquet", "point", None),
        ]
        bounds_um = self._compute_bounds_um(data_dir, layers)
        coord_scale = 1.0 / um_per_px

        # Raster tiles
        raster_info, max_zoom = self._generate_raster(
            data_dir, out_dir, skip_raster, max_zoom_override
        )
        timings["raster"] = time.time() - t_start

        # Tile grid alignment. With an image the grid is the image's and the vector tiles go one
        # zoom deeper. Without one the grid comes from the extent of the data, and the deepest
        # vector zoom is the grid's own: a reader places a dataset that has no raster there.
        if raster_info is not None:
            vector_max_zoom = max_zoom + 1
        else:
            max_zoom = max_zoom_override
            if max_zoom is None:
                max_zoom = _grid_zoom(bounds_um[2] * coord_scale, bounds_um[3] * coord_scale)
            vector_max_zoom = max_zoom
        grid_size = 256.0 * (2**max_zoom)
        tile_bounds = (0.0, 0.0, grid_size, grid_size)
        point_min_zoom = max(0, vector_max_zoom - point_zoom_offset)

        print(
            f"Tile grid: {int(grid_size)}×{int(grid_size)} px, vector zoom 0-{vector_max_zoom} "
            + (f"(raster 0-{max_zoom})" if raster_info is not None else "(no image)"),
            flush=True,
        )

        layer_counts = {}
        layer_dropped = {}  # only layers with features in no tile
        layer_fields = {}
        layer_min_zooms = {}
        layer_tmp_dirs = []

        for layer_name, parquet_path, geom_type, id_col in layers:
            if not parquet_path.exists():
                print(f"Skipping {layer_name}: {parquet_path.name} not found", flush=True)
                continue

            layer_min = point_min_zoom if geom_type == "point" else 0
            if geom_type == "point":
                # A dense layer gets no coarse levels: start where a tile's mean fits the budget.
                import pyarrow.parquet as pq

                raw_bounds = _bounds_of(parquet_path)
                if raw_bounds is not None:
                    density_floor = _point_floor_zoom(
                        pq.read_metadata(parquet_path).num_rows,
                        tuple(v * coord_scale for v in raw_bounds),
                        grid_size,
                        vector_max_zoom,
                        point_tile_budget,
                    )
                    if density_floor > layer_min:
                        print(
                            f"{layer_name}: dense, lowest zoom raised from {layer_min} to "
                            f"{density_floor} (point_tile_budget={point_tile_budget})",
                            flush=True,
                        )
                        layer_min = density_floor
            layer_min_zooms[layer_name] = layer_min

            gen = StreamingTileGenerator2D(
                min_zoom=layer_min,
                max_zoom=vector_max_zoom,
                buffer=64 / 4096.0,
                temp_dir=temp_dir,
            )

            print(
                f"Ingesting {layer_name} (zoom {layer_min}-{vector_max_zoom})...",
                end=" ",
                flush=True,
            )
            t0 = time.time()

            if geom_type == "point":
                count = gen.add_parquet_points(
                    str(parquet_path),
                    "x_location",
                    "y_location",
                    "feature_name",
                    "gene_name",
                    layer_name,
                    tile_bounds,
                    coord_scale,
                )
                layer_fields[layer_name] = {"gene_name": "String"}
            else:
                # A `label_id` column numbers the rings of an id: one feature per ring.
                # Only the schema is read here, not the data.
                has_rings = "label_id" in pq.read_schema(parquet_path).names
                count = gen.add_parquet_polygons(
                    str(parquet_path),
                    id_col,
                    "vertex_x",
                    "vertex_y",
                    layer_name,
                    tile_bounds,
                    coord_scale,
                    ring_col="label_id" if has_rings else None,
                )
                layer_fields[layer_name] = {"cell_id": "String"}

            # A feature that is given an id but has no fragment at the deepest zoom is dropped
            # and not stored. With a deepest zoom above 0, a feature outside the tile grid by
            # more than the tile buffer at that zoom is dropped, and so is a point with a
            # coordinate that is not finite; a polygon with such a coordinate can be dropped
            # or stored. A polygon layer starts at zoom 0, which is not clipped, so a dropped
            # polygon still has a row at zoom 0 of the Parquet output. The layer declares the
            # stored count, and the dropped one beside it when there is one.
            dropped = gen.last_dropped_count()
            layer_counts[layer_name] = count - dropped
            if dropped:
                layer_dropped[layer_name] = dropped
            t_ingest = time.time() - t0
            print(f"{count - dropped:,} features ({t_ingest:.1f}s)", flush=True)
            if dropped:
                print(
                    f"  {dropped:,} of {count:,} features are in no tile at the deepest zoom "
                    "and are not stored",
                    flush=True,
                )

            # Path B: per-cell expression as muDM feature properties (tags) on
            # the cells layer — attached AFTER ingest by matching the existing
            # cell_id tag, so the counts flow natively into BOTH the PBF and the
            # Parquet. `total_counts` (cheap scalar) rides all zooms as the
            # overview signal; the heavy sparse `expression` map is gated to
            # z >= expr_min_zoom. No sidecar; like CODEX `m_<marker>`.
            if expr_enabled and geom_type != "point" and layer_name == expr_layer:
                mtx_dir = data_dir / "cell_feature_matrix"
                if mtx_dir.is_dir():
                    print(
                        f"  Attaching per-cell expression (total_counts all z, "
                        f"expression z>={expr_min_zoom})...",
                        end=" ",
                        flush=True,
                    )
                    t0e = time.time()
                    sparse = _load_cell_expression_sparse(mtx_dir, expr_topn)
                    attrs = {
                        cid: [("total_counts", tot), ("expression", ej)]
                        for cid, (ej, tot) in sparse.items()
                    }
                    n_attached = gen.attach_tags_by_id(id_col, attrs)
                    gen.set_tag_min_zoom("expression", expr_min_zoom)
                    layer_fields[layer_name]["total_counts"] = "String"
                    layer_fields[layer_name]["expression"] = "String"
                    print(f"{n_attached:,} cells ({time.time() - t0e:.1f}s)", flush=True)
                else:
                    print(
                        f"  expression_lod enabled but no {mtx_dir.name}/ found — skipping",
                        flush=True,
                    )

            # Facets path: emit the joined facet store and attach ONLY the cheap
            # total_counts scalar to the tiles (NO expression tag, NO min-zoom
            # gate). Independent of expression_lod above.
            if facets_enabled and geom_type != "point" and layer_name == facets_layer:
                mtx_dir = data_dir / "cell_feature_matrix"
                if mtx_dir.is_dir():
                    print(
                        "  Emitting facet store (facets/expression.parquet)"
                        + (" + expression.zarr" if facets_cfg.get("emit_zarr") else "")
                        + "...",
                        end=" ",
                        flush=True,
                    )
                    t0f = time.time()
                    result = _emit_facet_store(mtx_dir, out_dir, facets_cfg)
                    attrs = {
                        cid: [("total_counts", str(tot))]
                        for cid, tot in result["total_counts"].items()
                    }
                    n_attached = gen.attach_tags_by_id(id_col, attrs)
                    layer_fields[layer_name]["total_counts"] = "String"
                    facets_meta = result["facets"]
                    print(f"{n_attached:,} cells ({time.time() - t0f:.1f}s)", flush=True)
                else:
                    print(
                        f"  facets enabled but no {mtx_dir.name}/ found — skipping",
                        flush=True,
                    )

            # Encode PBF
            print("  Encoding PBF...", end=" ", flush=True)
            t0 = time.time()
            mvt_tmp = Path(tempfile.mkdtemp(dir=temp_dir, prefix=f"mvt_{layer_name}_"))
            generate_pbf(
                gen, str(mvt_tmp), tile_bounds, simplify=True, layer_name=layer_name,
                max_batch_bytes=max_batch_bytes,
            )
            t_pbf = time.time() - t0
            print(f"done ({t_pbf:.1f}s)", flush=True)

            # Encode Parquet
            print("  Encoding Parquet...", end=" ", flush=True)
            t0 = time.time()
            pq_tmp = Path(tempfile.mkdtemp(dir=temp_dir, prefix=f"pq_{layer_name}_"))
            # G1 (streaming_review.md §G): bounded path (was unbounded
            # generate_parquet_native). Peak scales with max_batch_bytes
            # (the config key above), not the transcript/cell corpus size.
            pq_rows = gen.generate_parquet_native_partitioned(
                str(pq_tmp), tile_bounds, simplify=True, max_batch_bytes=max_batch_bytes
            )
            # Release the generator: its fragment folder goes now, not when the
            # name is next bound (for the last layer, after the merges below).
            del gen
            t_pq = time.time() - t0
            print(f"{pq_rows:,} rows ({t_pq:.1f}s)", flush=True)

            layer_tmp_dirs.append((layer_name, mvt_tmp, pq_tmp))
            timings[layer_name] = {"ingest": t_ingest, "pbf": t_pbf, "parquet": t_pq}

        # Merge MVT
        print("Merging MVT layers...", end=" ", flush=True)
        t0 = time.time()
        mvt_dir = out_dir / "vectors"
        mvt_dir.mkdir(parents=True, exist_ok=True)
        n_tiles = _merge_tile_trees([mvt_tmp for _, mvt_tmp, _ in layer_tmp_dirs], mvt_dir)
        print(f"{n_tiles} tiles ({time.time() - t0:.1f}s)", flush=True)

        # Merge Parquet
        print("Merging Parquet partitions...", end=" ", flush=True)
        t0 = time.time()
        parquet_dir = out_dir / "features.parquet"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        for layer_name, _, pq_tmp in layer_tmp_dirs:
            for zoom_dir in sorted(pq_tmp.glob("zoom=*")):
                target = parquet_dir / zoom_dir.name
                target.mkdir(exist_ok=True)
                for pq_file in zoom_dir.glob("*.parquet"):
                    dest = target / f"{layer_name}_{pq_file.name}"
                    shutil.move(str(pq_file), str(dest))
        print(f"done ({time.time() - t0:.1f}s)", flush=True)

        # Clean up temp
        for _, mvt_tmp, pq_tmp in layer_tmp_dirs:
            shutil.rmtree(mvt_tmp, ignore_errors=True)
            shutil.rmtree(pq_tmp, ignore_errors=True)

        # Write TileJSON
        tj = {
            "tilejson": "3.0.0",
            "version": "1.0.0",
            "name": "MuDM Vector Tiles",
            "description": "Multi-layer vector tiles generated by mudm",
            "tiles": ["{z}/{x}/{y}.pbf"],
            "minzoom": 0,
            "maxzoom": vector_max_zoom,
            "bounds": list(tile_bounds),
            "tile_count": n_tiles,
            "vector_layers": [
                {
                    "id": name,
                    "fields": fields,
                    "minzoom": layer_min_zooms.get(name, 0),
                    "maxzoom": vector_max_zoom,
                    "feature_count": layer_counts[name],
                    **_dropped_entry(layer_dropped, name),
                }
                for name, fields in layer_fields.items()
            ],
        }
        (mvt_dir / "metadata.json").write_text(json.dumps(tj, indent=2))

        # Write metadata.json
        vector_layers = []
        for name, fields in layer_fields.items():
            vector_layers.append(
                {
                    "id": name,
                    "name": name,
                    "type": "point" if "gene_name" in fields else "polygon",
                    "color": self.LAYER_COLORS.get(name, "#ffffff"),
                    "min_zoom": layer_min_zooms.get(name, 0),
                    "max_zoom": vector_max_zoom,
                    "feature_count": layer_counts[name],
                    **_dropped_entry(layer_dropped, name),
                }
            )

        metadata = {
            "name": data_dir.name,
            "platform": "xenium",
            "um_per_px": um_per_px,
            "bounds_um": list(bounds_um),
            "vectors": {"path": "vectors/{z}/{x}/{y}.pbf", "layers": vector_layers},
            "parquet": {"path": "features.parquet", "partitioned": True},
        }
        if raster_info is not None:  # no image, no picture tiles: the entry is left out
            metadata["raster"] = {
                "path": "raster/{z}/{x}/{y}.png",
                "min_zoom": 0,
                "max_zoom": raster_info["max_zoom"],
                "tile_size": 256,
                "image_size_px": raster_info["image_size_px"],
            }
        if expr_enabled:
            # Hint the viewer: cells carry total_counts at all zooms (overview
            # signal) + a sparse {gene:count} `expression` JSON from expr_min_zoom up.
            metadata["expression_lod"] = {
                "enabled": True,
                "layer": expr_layer,
                "expr_min_zoom": expr_min_zoom,
                "fields": {
                    "total_counts": "all zooms (per-cell total expression)",
                    "expression": f"z>={expr_min_zoom} (sparse {{gene:count}} JSON)",
                },
            }
        if facets_enabled and facets_meta is not None:
            metadata["facets"] = facets_meta
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

        # Write gene_list.json for the viewer gene filter
        transcripts_path = data_dir / "transcripts.parquet"
        if transcripts_path.exists():
            genes = _distinct_names(transcripts_path)
            (out_dir / "gene_list.json").write_text(json.dumps(genes))
            print(f"Wrote gene_list.json ({len(genes)} genes)", flush=True)

        total_time = time.time() - t_start
        print(f"Done. Output: {out_dir} ({total_time:.0f}s)", flush=True)

        result = {
            "total_time": total_time,
            "timings": timings,
            "layer_counts": layer_counts,
            "tile_count": n_tiles,
        }
        if layer_dropped:
            result["dropped_counts"] = layer_dropped
        return result

    def _read_um_per_px(self, experiment_path: Path) -> float:
        with open(experiment_path) as f:
            return float(json.load(f)["pixel_size"])

    def _generate_raster(self, data_dir, out_dir, skip_raster, max_zoom_override):
        """Generate raster tile pyramid from DAPI image; ``(None, None)`` when the bundle has none."""
        import tifffile
        from PIL import Image

        morph_path = _find_morphology_image(data_dir)

        raster_dir = out_dir / "raster"
        if morph_path is None:
            return None, None

        if skip_raster and raster_dir.exists():
            # Infer max_zoom from existing tiles
            zooms = [int(d.name) for d in raster_dir.iterdir() if d.is_dir() and d.name.isdigit()]
            max_zoom = max(zooms) if zooms else 7
            with tifffile.TiffFile(str(morph_path)) as tf:
                # the size from the page's header: no pixels are read
                h, w = [d for d in tf.pages[0].shape if d != 1][:2]
            print(f"Raster tiles exist, skipping (max_zoom={max_zoom})", flush=True)
            return {"max_zoom": max_zoom, "image_size_px": [w, h]}, max_zoom

        print(f"Generating raster tiles from {morph_path.name}...", end=" ", flush=True)
        t0 = time.time()

        with tifffile.TiffFile(str(morph_path)) as tf:
            raw = np.squeeze(tf.pages[0].asarray())
        if raw.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {raw.shape}")

        img_uint8 = _rescale_to_uint8(raw)
        del raw  # the source plane is not needed for tiling

        h, w = img_uint8.shape
        max_zoom = max_zoom_override or max(0, math.ceil(math.log2(max(h, w) / 256)))
        tile_size = 256

        current = img_uint8
        for z in range(max_zoom, -1, -1):
            ch, cw = current.shape
            nx, ny = math.ceil(cw / tile_size), math.ceil(ch / tile_size)
            for ty in range(ny):
                for tx in range(nx):
                    y0, x0 = ty * tile_size, tx * tile_size
                    tile_data = current[y0 : min(y0 + tile_size, ch), x0 : min(x0 + tile_size, cw)]
                    if tile_data.shape != (tile_size, tile_size):
                        padded = np.zeros((tile_size, tile_size), dtype=np.uint8)
                        padded[: tile_data.shape[0], : tile_data.shape[1]] = tile_data
                        tile_data = padded
                    tile_path = raster_dir / str(z) / str(tx) / f"{ty}.png"
                    tile_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(tile_data, mode="L").save(tile_path)
            if z > 0:
                pil_img = Image.fromarray(current, mode="L")
                current = np.array(
                    pil_img.resize((max(1, cw // 2), max(1, ch // 2)), Image.LANCZOS)
                )

        print(f"done ({time.time()-t0:.1f}s, max_zoom={max_zoom})", flush=True)
        return {"max_zoom": max_zoom, "image_size_px": [w, h]}, max_zoom

    def _compute_bounds_um(self, data_dir, layers):
        xmin, ymin = float("inf"), float("inf")
        xmax, ymax = float("-inf"), float("-inf")
        for _, path, _, _ in layers:
            if not path.exists():
                continue
            b = _bounds_of(path)
            if b is None:
                continue
            xmin = min(xmin, b[0])
            ymin = min(ymin, b[1])
            xmax = max(xmax, b[2])
            ymax = max(ymax, b[3])
        return (xmin, ymin, xmax, ymax)


# ---------------------------------------------------------------------------
# Bounded-memory helpers: memory scales with a batch or one tile, not the input
# ---------------------------------------------------------------------------


# Rows per batch of the table scans below (a batch of two float64 columns is about 1 MiB), and how the
# file is opened for them: no read-ahead of the column chunks (the default buffers every selected chunk
# of the file at once) and a small buffer per column instead of a whole chunk.
_SCAN_BATCH_ROWS = 1 << 16
_SCAN_OPEN = {"pre_buffer": False, "buffer_size": 1 << 20}


def _bounds_of(path: Path) -> tuple[float, float, float, float] | None:
    """Raw ``(xmin, ymin, xmax, ymax)`` of a vertex or location table, else None.

    Only the two coordinate columns are read, in batches of ``_SCAN_BATCH_ROWS`` rows on one
    thread and without read-ahead, so memory is a few MiB whatever the table's size and its row
    groups (a scan that decodes row groups on every core at once peaks at several GB on large
    ones). Nulls are left out and NaN counts only when a column holds nothing else, as a
    whole-table minimum and maximum give; a column without values gives None. Row-group
    statistics are not used: they can disagree with that on NaN.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path, **_SCAN_OPEN)
    cols = pf.schema_arrow.names
    if "vertex_x" in cols:
        xc, yc = "vertex_x", "vertex_y"
    elif "x_location" in cols:
        xc, yc = "x_location", "y_location"
    else:
        return None
    # per column: [minimum, maximum] over the batches so far, and whether a NaN was the only thing seen
    best: list[list[float | None]] = [[None, None], [None, None]]
    only_nan = [False, False]
    for batch in pf.iter_batches(batch_size=_SCAN_BATCH_ROWS, columns=[xc, yc], use_threads=False):
        for i, name in enumerate((xc, yc)):
            found = pc.min_max(batch.column(name)).as_py()
            lo, hi = found["min"], found["max"]
            if lo is None:
                continue  # a batch of nulls
            if lo != lo:  # a batch whose values are all NaN
                only_nan[i] = best[i][0] is None
                continue
            only_nan[i] = False
            best[i][0] = lo if best[i][0] is None else min(best[i][0], lo)
            best[i][1] = hi if best[i][1] is None else max(best[i][1], hi)
    for i in range(2):
        if only_nan[i]:
            best[i] = [float("nan"), float("nan")]
    return (best[0][0], best[1][0], best[0][1], best[1][1])


def _distinct_names(path: Path, column: str = "feature_name") -> list[str]:
    """Sorted distinct values of ``column``; binary values are read as UTF-8 text, nulls left out.

    The column is read in batches of ``_SCAN_BATCH_ROWS`` rows on one thread, without read-ahead,
    and kept dictionary-encoded, so memory is a few MiB plus the names themselves.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path, read_dictionary=[column], **_SCAN_OPEN)
    names: set = set()
    for batch in pf.iter_batches(batch_size=_SCAN_BATCH_ROWS, columns=[column], use_threads=False):
        names.update(pc.unique(batch.column(column)).to_pylist())
    names.discard(None)
    return sorted(n.decode() if isinstance(n, bytes) else n for n in names)


def _merge_tile_trees(layer_dirs: list[Path], out_dir: Path) -> int:
    """Write each tile as the concatenation of the layers' tiles; return the tile count."""
    rels = sorted({str(p.relative_to(d)) for d in layer_dirs for p in d.rglob("*.pbf")})
    for rel in rels:
        merged = b"".join(
            (d / rel).read_bytes() for d in layer_dirs if (d / rel).is_file()
        )
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(merged)
    return len(rels)


# ---------------------------------------------------------------------------
# Function-level entry point: xenium_to_mudm
# ---------------------------------------------------------------------------


def xenium_to_mudm(
    cell_boundaries_path: Path | str,
    cell_feature_matrix_path: Path | str,
    cells_path: Path | str | None = None,
    cell_type_annotations: Path | str | None = None,
    max_cells: int | None = None,
):
    """Build a muDM FeatureCollection from a Xenium output bundle.

    Each cell becomes a ``MuDMFeature`` whose geometry is the closed polygon
    produced by joining ``cell_boundaries.parquet`` rows on ``cell_id``. The
    per-cell expression vector from ``cell_feature_matrix`` is stored under
    ``properties["expression"]`` as a **JSON-encoded string** of the list
    of integer counts (one entry per feature row in the matrix). This
    encoding is required because the downstream Parquet ``tags`` column is
    ``map<utf8, utf8>`` and the Rust ingest path silently drops array-valued
    properties; storing the list as a JSON string lets it round-trip
    through ``StreamingTileGenerator2D.add_geojson`` -> ``generate_parquet``
    untouched. Consumers read it back via ``json.loads(props["expression"])``.

    Args:
        cell_boundaries_path: Path to ``cell_boundaries.parquet`` (vertex-
            per-row layout: ``cell_id``, ``vertex_x``, ``vertex_y``).
        cell_feature_matrix_path: Path to either the directory containing
            ``matrix.mtx.gz`` / ``barcodes.tsv.gz`` / ``features.tsv.gz``
            (Xenium ``cell_feature_matrix/``) or directly to a ``.zarr.zip``
            archive (the latter requires the optional ``zarr`` extra).
        cells_path: Optional path to ``cells.parquet`` (cell summary with
            centroids, total counts, areas). Used for cell-level metadata
            attachment when present.
        cell_type_annotations: Optional path to a per-cell-cluster CSV (e.g.
            ``analysis/clustering/gene_expression_graphclust/clusters.csv``).
            Each row is ``Barcode, Cluster``. Attaches a ``cluster_id``
            property and (when curated mappings are provided) Cell Ontology
            URIs in the future. The Xenium ``Rep1`` "preview" dataset has
            no curated cell-type → ontology mapping; pass ``None`` to skip.
        max_cells: Truncate to the first N cells (in ``cell_id`` order) for
            smoke-test ingestion. Use ``None`` for the full dataset.

    Returns:
        ``MuDMFeatureCollection`` with one ``Polygon`` feature per cell.
        Coordinates are in physical micrometres (Xenium native).
    """
    # Lazy import muDM model classes — keeps converters/__init__ light.
    from mudm.model import MuDMFeature, MuDMFeatureCollection
    from geojson_pydantic import Polygon
    import pyarrow.parquet as pq

    cell_boundaries_path = Path(cell_boundaries_path)
    cell_feature_matrix_path = Path(cell_feature_matrix_path)
    cells_path = Path(cells_path) if cells_path is not None else None
    cell_type_annotations = (
        Path(cell_type_annotations) if cell_type_annotations is not None else None
    )

    # 1) Boundary polygons -----------------------------------------------------
    table = pq.read_table(cell_boundaries_path)
    cols = table.column_names
    if "cell_id" not in cols:
        raise ValueError(f"cell_boundaries.parquet missing 'cell_id' column (got: {cols})")
    if "vertex_x" not in cols or "vertex_y" not in cols:
        raise ValueError(f"cell_boundaries.parquet missing 'vertex_x'/'vertex_y' (got: {cols})")

    cell_id_arr = table.column("cell_id").to_numpy(zero_copy_only=False)
    vx_arr = table.column("vertex_x").to_numpy(zero_copy_only=False)
    vy_arr = table.column("vertex_y").to_numpy(zero_copy_only=False)

    # Cap to first N cells using a stable, sorted cell_id ordering.
    distinct_ids = np.unique(cell_id_arr)
    distinct_ids.sort()
    if max_cells is not None:
        distinct_ids = distinct_ids[:max_cells]
    selected = set(distinct_ids.tolist())

    # 2) Optional per-cell summary (centroid, total_counts, areas) ------------
    cell_summary: dict[Any, dict[str, Any]] = {}
    if cells_path is not None and cells_path.exists():
        cells_table = pq.read_table(cells_path)
        cell_summary = _extract_cell_summary(cells_table, selected)

    # 3) Expression matrix -----------------------------------------------------
    expression_by_cell, gene_panel = _load_xenium_expression(
        cell_feature_matrix_path, only_cells=selected
    )

    # 4) Optional cluster annotations -----------------------------------------
    cluster_by_cell: dict[Any, int] = {}
    if cell_type_annotations is not None and cell_type_annotations.exists():
        cluster_by_cell = _load_xenium_clusters(cell_type_annotations, selected)

    # 5) Build features --------------------------------------------------------
    # Group vertex rows by cell_id while preserving 10x's vertex order.
    # mask = membership of selected ids (vectorised) -> stable group-by.
    mask = np.isin(cell_id_arr, distinct_ids)
    sel_ids = cell_id_arr[mask]
    sel_vx = vx_arr[mask]
    sel_vy = vy_arr[mask]
    # Build groups indexed by first-occurrence order
    groups: dict[Any, list[tuple[float, float]]] = {}
    for cid, x, y in zip(sel_ids.tolist(), sel_vx.tolist(), sel_vy.tolist()):
        groups.setdefault(cid, []).append((float(x), float(y)))

    features: list[MuDMFeature] = []
    for cell_id, ring in groups.items():
        if not ring:
            continue
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        if len(ring) < 4:
            # GeoJSON polygons need >=4 positions (3 distinct + closure)
            continue

        # Expression is JSON-encoded as a string so it survives the
        # tags: map<utf8, utf8> Parquet schema. Decode with json.loads.
        expr_list = expression_by_cell.get(cell_id, [])
        props: dict[str, Any] = {
            "cell_id": str(cell_id),
            "expression": json.dumps(expr_list, separators=(",", ":")),
        }
        summary = cell_summary.get(cell_id)
        if summary is not None:
            props.update({k: v for k, v in summary.items() if v is not None})
        if cell_id in cluster_by_cell:
            props["cluster_id"] = cluster_by_cell[cell_id]

        feat = MuDMFeature(
            type="Feature",
            geometry=Polygon(type="Polygon", coordinates=[ring]),  # type: ignore[list-item]  # geojson-pydantic accepts coord lists
            properties=props,
        )
        features.append(feat)

    fc = MuDMFeatureCollection(
        type="FeatureCollection",
        features=features,
        properties={
            "platform": "xenium",
            "crs": {"type": "physical", "units": "micrometers"},
            "gene_panel_dimension": len(gene_panel),
            "gene_panel": gene_panel,
        },
    )
    return fc


def _extract_cell_summary(
    table,
    only_cells: set[Any],
) -> dict[Any, dict[str, Any]]:
    """Filter a ``cells.parquet`` pyarrow Table to the selected cell_ids.

    Returns a dict from cell_id to a per-cell metadata dict. We pull only
    columns the muDM consumer cares about (centroids, counts, areas) when
    they are present.
    """
    cols_of_interest = (
        "x_centroid",
        "y_centroid",
        "transcript_counts",
        "total_counts",
        "cell_area",
        "nucleus_area",
    )
    available = [c for c in cols_of_interest if c in table.column_names]
    if "cell_id" not in table.column_names:
        return {}
    cid = table.column("cell_id").to_numpy(zero_copy_only=False)
    mask = np.isin(cid, list(only_cells))
    sub = table.select(["cell_id", *available]).filter(mask)

    out: dict[Any, dict[str, Any]] = {}
    rows = sub.to_pylist()
    for row in rows:
        out[row["cell_id"]] = {k: row[k] for k in available if k in row}
    return out


def _load_xenium_expression(
    matrix_path: Path,
    only_cells: set[Any] | None = None,
) -> tuple[dict[Any, list[int]], list[str]]:
    """Read a Xenium ``cell_feature_matrix`` and return per-cell vectors.

    Supports the directory layout (``matrix.mtx.gz`` + ``barcodes.tsv.gz`` +
    ``features.tsv.gz``). The ``.zarr.zip`` form is accepted as a path but
    only when the optional ``zarr`` dependency is installed; otherwise
    ``ValueError`` is raised so callers can fall back.

    Returns:
        (expression_by_cell, gene_panel) where:
          * expression_by_cell[cell_id] = list[int] of length len(gene_panel)
          * gene_panel is the ordered list of feature names
            (``ENSG…`` symbol or codeword id).
    """
    if matrix_path.is_dir():
        return _load_xenium_expression_mtx(matrix_path, only_cells)
    if matrix_path.suffix == ".zip" or matrix_path.name.endswith(".zarr.zip"):
        # Defer to zarr if available; otherwise look for a sibling mtx dir.
        sibling = matrix_path.parent / "cell_feature_matrix"
        if sibling.is_dir():
            return _load_xenium_expression_mtx(sibling, only_cells)
        raise ValueError(
            f"Cannot read {matrix_path}: zarr-zip is not yet supported by "
            "xenium_to_mudm; pass cell_feature_matrix/ directory instead."
        )
    raise FileNotFoundError(f"cell_feature_matrix path not understood: {matrix_path}")


def _load_xenium_expression_mtx(
    matrix_dir: Path,
    only_cells: set[Any] | None,
) -> tuple[dict[Any, list[int]], list[str]]:
    """Load matrix from an mtx.gz triplet (Xenium ``cell_feature_matrix/``).

    Matrix is stored in MatrixMarket convention (features × cells), 1-based
    row/column indices. Barcodes correspond to integer ``cell_id`` values.
    Only the gene rows are returned (see :func:`_split_rows`); protein rows are left out.
    """
    m, barcodes, gene_panel = _read_gene_matrix(matrix_dir)

    # Map barcode (string) to its column index. Xenium barcodes are integer
    # strings ("1", "2", …) that correspond directly to ``cell_id``.
    expression_by_cell: dict[Any, list[int]] = {}
    barcode_lookup = {bc: idx for idx, bc in enumerate(barcodes)}
    for cell_id in only_cells or set(barcode_lookup.keys()):
        bc = str(cell_id)
        col_idx = barcode_lookup.get(bc)
        if col_idx is None:
            continue
        col = m.getcol(col_idx).toarray().ravel().astype(np.int64)
        expression_by_cell[cell_id] = [int(v) for v in col]
    return expression_by_cell, gene_panel


def _load_cell_expression_sparse(
    matrix_dir: Path,
    topn: int | None = None,
) -> dict[str, tuple[str, str]]:
    """Read a Xenium ``cell_feature_matrix/`` (MEX triplet) into the Path-B
    muDM-property payload: per cell, a SPARSE non-zero ``{gene: count}`` map plus
    a total count.

    Reuses the scipy CSC read of :func:`_load_xenium_expression_mtx` (no new
    dependency) but emits only non-zero genes — most genes are absent in any
    given cell, so the dense vector is mostly wasted bytes.

    Returns:
        ``{cell_id (barcode str): (expression_json, total_counts_str)}`` where
        ``expression_json`` is a compact ``{gene: count}`` JSON string of the
        non-zero entries (top-``topn`` by count when ``topn`` is set) and
        ``total_counts_str`` is the per-cell total over ALL genes. Only the gene
        rows count (see :func:`_split_rows`); protein rows are left out.
    """
    m, barcodes, gene_panel = _read_gene_matrix(matrix_dir)

    indptr, indices, data = m.indptr, m.indices, m.data
    out: dict[str, tuple[str, str]] = {}
    for col, bc in enumerate(barcodes):
        lo, hi = int(indptr[col]), int(indptr[col + 1])
        if hi <= lo:
            out[bc] = ("{}", "0")
            continue
        rows = indices[lo:hi]
        vals = data[lo:hi].astype(np.int64)
        total = int(vals.sum())
        if topn is not None and len(rows) > topn:
            keep = np.argsort(vals)[::-1][:topn]
            rows, vals = rows[keep], vals[keep]
        expr = {gene_panel[int(r)]: int(c) for r, c in zip(rows, vals)}
        out[bc] = (json.dumps(expr, separators=(",", ":")), str(total))
    return out


PROTEIN_TYPE = "Protein Expression"
DEFAULT_FEATURE_TYPE = "Gene Expression"
ENSEMBL_NAMESPACE = "https://identifiers.org/ensembl:"
# A gene vocabulary is copied into the metadata block only for panels up to this many names; larger
# panels keep their URIs in the per-name table alone, so the block stays small enough to read whole.
INLINE_VOCABULARY_MAX = 2000
_ENSEMBL_GENE_ID = re.compile(r"ENS[A-Z]*G\d+(\.\d+)?")


def _read_features(matrix_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Read ``features.tsv.gz`` (``id<TAB>name[<TAB>type]``) as ``(ids, names, types)`` in matrix-row order.

    Each value is the source text with surrounding white space removed. A row without a type column is
    ``"Gene Expression"``, which is what a two-column file means.
    """
    path = matrix_dir / "features.tsv.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}: the feature ids, names and types are read from it. A bundle without it "
            "keeps them in cell_feature_matrix.h5 (matrix/features), which this converter does not read."
        )
    ids: list[str] = []
    names: list[str] = []
    types: list[str] = []
    with gzip.open(path, "rt") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            cols = [c.strip() for c in line.rstrip("\r\n").split("\t")]
            if len(cols) < 2:
                raise ValueError(
                    f"{path}, line {number}: expected id<TAB>name[<TAB>type], got {line!r}"
                )
            ids.append(cols[0])
            names.append(cols[1])
            types.append(cols[2] if len(cols) > 2 and cols[2] else DEFAULT_FEATURE_TYPE)
    return ids, names, types


def _split_rows(
    ids: list[str], names: list[str], types: list[str], source: Path
) -> tuple[list[int], list[int]]:
    """Split the matrix rows into ``(gene_rows, protein_rows)``, as row indices in matrix order.

    A protein row is one whose type is ``"Protein Expression"``; every other row (genes, control probes,
    codewords) is a gene row. A protein run has a gene row and a protein row of one name, so the two
    classes are never merged. Within one class a name must be unique, since each store lists its names
    once: a repeat raises ``ValueError``.
    """
    gene_rows: list[int] = []
    protein_rows: list[int] = []
    for i, feature_type in enumerate(types):
        (protein_rows if feature_type == PROTEIN_TYPE else gene_rows).append(i)
    for label, rows in (("gene", gene_rows), ("protein", protein_rows)):
        first: dict[str, int] = {}
        for i in rows:
            j = first.setdefault(names[i], i)
            if j != i:
                raise ValueError(
                    f"{source}: the name {names[i]!r} occurs twice among the {label} rows "
                    f"(ids {ids[j]!r} and {ids[i]!r}); a store lists each name once"
                )
    return gene_rows, protein_rows


def _read_cell_feature_matrix(matrix_dir: Path):
    """Read a Xenium ``cell_feature_matrix/`` MEX triplet ONCE.

    Returns:
        ``(m, barcodes, ids, names, types)`` where ``m`` is a scipy CSC matrix in
        MatrixMarket convention (features × cells), ``barcodes`` is the list of
        integer-string cell ids (matrix column order) and ``ids``, ``names`` and
        ``types`` describe the matrix rows in order (see :func:`_read_features`).
    """
    import scipy.io as sio

    mtx_path = matrix_dir / "matrix.mtx.gz"
    bc_path = matrix_dir / "barcodes.tsv.gz"
    for p in (mtx_path, bc_path):
        if not p.exists():
            raise FileNotFoundError(f"missing {p}")
    ids, names, types = _read_features(matrix_dir)

    with gzip.open(bc_path, "rt") as f:
        barcodes = [line.strip() for line in f if line.strip()]

    with gzip.open(mtx_path, "rb") as f:
        m = sio.mmread(f).tocsc()  # (features × cells), efficient column slicing
    # Defensive: if shape happens to be transposed (cells × features), re-orient.
    if m.shape[0] == len(barcodes) and m.shape[1] == len(names):
        m = m.T.tocsc()
    if m.shape != (len(names), len(barcodes)):
        raise ValueError(
            f"matrix shape {m.shape} != ({len(names)} features × {len(barcodes)} cells)"
        )
    return m, barcodes, ids, names, types


def _read_gene_matrix(matrix_dir: Path):
    """The gene rows of the matrix: ``(m, barcodes, gene_panel)``, ``m`` CSC (gene rows × cells)."""
    m, barcodes, ids, names, types = _read_cell_feature_matrix(matrix_dir)
    gene_rows, _ = _split_rows(ids, names, types, matrix_dir / "features.tsv.gz")
    if len(gene_rows) != len(names):
        m = m.tocsr()[gene_rows].tocsc()
    return m, barcodes, [names[i] for i in gene_rows]


def _long_table(sub, barcodes, names, ids, types, facet: str, value: str):
    """One store's long table from ``sub`` (its rows × cells): one row per stored value, sorted by name.

    Columns: ``cell_id``, ``<facet>``, ``<facet>_id``, ``feature_type`` (only when ``types`` is given)
    and ``<value>`` (int32). Sorted by the NAME (the key a reader filters on), not the matrix row: the
    row order is not alphabetical, and an unsorted name column would defeat skipping row groups by their
    min/max for ``WHERE <facet> = ...``. Within a name the rows keep cell order.
    """
    import pyarrow as pa

    coo = sub.tocoo()
    rank = {name: i for i, name in enumerate(sorted(names))}
    rank_by_row = np.array([rank[name] for name in names], dtype=np.int64)
    order = np.argsort(rank_by_row[coo.row], kind="stable")
    rows = coo.row[order]

    def per_value(values):
        return pa.array(np.asarray(values, dtype=object)[rows].tolist(), pa.string())

    columns = {
        "cell_id": pa.array(
            np.asarray(barcodes, dtype=object)[coo.col[order]].tolist(), pa.string()
        ),
        facet: per_value(names),
        f"{facet}_id": per_value(ids),
    }
    if types is not None:
        columns["feature_type"] = per_value(types)
    columns[value] = pa.array(coo.data[order].astype(np.int32), pa.int32())
    return pa.table(columns)


def _emit_facet_store(matrix_dir: Path, out_dir: Path, cfg: dict[str, Any]) -> dict:
    """Emit the joined facet stores from a Xenium cell×feature matrix.

    Reads the MEX triplet ONCE and writes, under ``<out_dir>/facets/``:

      * ``expression.parquet`` — the gene store in LONG form, one row per non-zero
        of a gene row: ``cell_id, gene (sorted ASC), gene_id, feature_type, count:int32``.
        ``gene_id`` and ``feature_type`` are the source's id and type as written.
        "Gene row" means every row that is not a protein row, so control probes and
        codewords are here too, told apart by ``feature_type``.
      * ``protein.parquet`` — only when the matrix has protein rows: ``cell_id,
        protein (sorted ASC), protein_id, intensity:int32``, the stored integers.
        ``cfg['protein']`` may give ``value_metric`` and ``value_scale``, which say
        what those integers are; they are copied onto the store's asset.
      * ``expression_terms.parquet`` / ``protein_terms.parquet`` — one row per name
        in matrix order (the order of ``fieldenums``): the name, its source id and
        type, and for genes a ``uri`` where the id is an Ensembl gene id.
      * ``expression.zarr`` (only when ``cfg['emit_zarr']``) — the gene rows as a CSC
        Zarr store, lazily importing ``zarr``.

    Returns ``{"facets": <metadata block>, "total_counts": {barcode: int}}``, the
    totals summed over the gene rows only. The caller attaches ONLY ``total_counts``
    to the cells tiles and writes the facets block into ``metadata.json``; no store
    value enters a tile.
    """
    import pyarrow as pa

    from mudm_tools.facets import FacetPolicy, emit_facet_store

    m, barcodes, ids, names, types = _read_cell_feature_matrix(matrix_dir)
    gene_rows, protein_rows = _split_rows(ids, names, types, matrix_dir / "features.tsv.gz")
    by_row = m.tocsr()
    layer = cfg.get("layer", "cells")

    def pick(values, rows):
        return [values[i] for i in rows]

    # Snappy keeps per-row-group min/max stats intact, so skipping row groups by name works and
    # hyparquet/DuckDB read the stores identically.
    pol = FacetPolicy.from_config(
        {"key": "cell_id", "layout": "long", "encoding": {"codec": "snappy"}}
    )

    # --- Gene store --------------------------------------------------------
    genes = by_row[gene_rows].tocsc()
    gene_names, gene_ids, gene_types = (pick(v, gene_rows) for v in (names, ids, types))
    # Per-cell total expression (cheap scalar, rides the tiles inline): gene rows only.
    total = np.asarray(genes.sum(axis=0)).ravel().astype(np.int64)
    uris = [
        ENSEMBL_NAMESPACE + gene_id if _ENSEMBL_GENE_ID.fullmatch(gene_id) else None
        for gene_id in gene_ids
    ]
    gene_terms = pa.table(
        {
            "gene": pa.array(gene_names, pa.string()),
            "gene_id": pa.array(gene_ids, pa.string()),
            "feature_type": pa.array(gene_types, pa.string()),
            "uri": pa.array(uris, pa.string()),
        }
    )
    facets_block = emit_facet_store(
        out_dir,
        None,
        {},
        pol,
        long_table=_long_table(genes, barcodes, gene_names, gene_ids, gene_types, "gene", "count"),
        terms=gene_terms,
        layer=layer,
    )
    facets_block["fieldenums"] = {"gene": gene_names}  # the panel, in matrix order
    vocabulary = {
        name: {"uri": uri, "label": name} for name, uri in zip(gene_names, uris) if uri is not None
    }
    if vocabulary and len(gene_names) <= INLINE_VOCABULARY_MAX:
        facets_block["vocabularies"] = {
            "gene": {"namespace": ENSEMBL_NAMESPACE, "terms": vocabulary}
        }

    # --- Protein store (after the gene store: a reader may take the first as its default) ---
    if protein_rows:
        protein_names, protein_ids, protein_types = (
            pick(v, protein_rows) for v in (names, ids, types)
        )
        protein_terms = pa.table(
            {
                "protein": pa.array(protein_names, pa.string()),
                "protein_id": pa.array(protein_ids, pa.string()),
                "feature_type": pa.array(protein_types, pa.string()),
            }
        )
        protein_block = emit_facet_store(
            out_dir,
            None,
            {},
            pol,
            long_table=_long_table(
                by_row[protein_rows].tocsc(),
                barcodes,
                protein_names,
                protein_ids,
                None,
                "protein",
                "intensity",
            ),
            facet="protein",
            stem="protein",
            value="intensity",
            terms=protein_terms,
            layer=layer,
        )
        protein_asset = protein_block["assets"][0]
        for key in ("value_metric", "value_scale"):
            if (cfg.get("protein") or {}).get(key) is not None:
                protein_asset[key] = cfg["protein"][key]
        facets_block["assets"].append(protein_asset)
        facets_block["fields"].update(protein_block["fields"])
        facets_block["fieldenums"]["protein"] = protein_names

    # --- Optional Zarr CSC companion of the gene rows (lazy zarr import) ----
    if cfg.get("emit_zarr"):
        _emit_facet_zarr(genes, gene_names, barcodes, out_dir / "facets")
        facets_block["assets"].append(
            {
                "role": "facets",
                "name": "expression_zarr",
                "href": "facets/expression.zarr",
                "media_type": "application/zarr",
                "facet": "gene",
                "layout": "csc",
                "key": "cell_id",
                "layer": layer,
            }
        )

    return {
        "facets": facets_block,
        "total_counts": {bc: int(total[i]) for i, bc in enumerate(barcodes)},
    }


def _emit_facet_zarr(m, gene_panel: list[str], barcodes: list[str], facets_dir: Path) -> None:
    """Task 1b — write the cell×gene matrix as CSC Zarr (lazy ``zarr`` import).

    Stores the matrix transposed to cells × genes so a single gene loads as one
    CSC column slice (Vitessce-style: chunked many-cells-by-few-genes). ``var``
    order == ``gene_panel`` (matrix-row order, == ``fieldenums.gene``) and the
    obs index == ``cell_id`` (barcode order). Targets the zarr 3.x array API
    (``create_array`` with native variable-length ``dtype=str``). Only imported
    when ``emit_zarr`` is set, so the default path adds no dependency.
    """
    import zarr  # lazy: the default path must not import zarr

    # cells × genes CSC (column = gene); chunk many cells by few genes.
    cells_x_genes = m.T.tocsc()
    n_cells, n_genes = int(cells_x_genes.shape[0]), int(cells_x_genes.shape[1])
    nnz = max(1, int(cells_x_genes.nnz))

    root = zarr.open_group(str(facets_dir / "expression.zarr"), mode="w")
    root.attrs["shape"] = [n_cells, n_genes]
    root.attrs["format"] = "csc"

    def _write(group, name, arr, chunks=None):
        a = group.create_array(
            name,
            shape=arr.shape,
            dtype=arr.dtype,
            chunks=chunks if chunks is not None else arr.shape,
        )
        a[:] = arr

    _write(root, "data", cells_x_genes.data, chunks=(min(65536, nnz),))
    _write(root, "indices", cells_x_genes.indices.astype(np.int64))
    _write(root, "indptr", cells_x_genes.indptr.astype(np.int64))

    var = root.create_group("var")
    gene_arr = var.create_array("gene", shape=(n_genes,), dtype=str)
    gene_arr[:] = np.asarray(gene_panel, dtype=object)

    obs = root.create_group("obs")
    cell_arr = obs.create_array("cell_id", shape=(n_cells,), dtype=str)
    cell_arr[:] = np.asarray(barcodes, dtype=object)


def _load_xenium_clusters(
    clusters_csv: Path,
    only_cells: set[Any] | None,
) -> dict[Any, int]:
    """Load 10x graph-clustering CSV (Barcode, Cluster) into a dict."""
    out: dict[Any, int] = {}
    with open(clusters_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bc = row.get("Barcode") or row.get("barcode")
            cl = row.get("Cluster") or row.get("cluster")
            if bc is None or cl is None:
                continue
            try:
                cell_id_int = int(bc)
            except ValueError:
                cell_id_int = bc  # type: ignore[assignment]
            if only_cells is not None and cell_id_int not in only_cells:
                continue
            try:
                out[cell_id_int] = int(cl)
            except ValueError:
                continue
    return out
