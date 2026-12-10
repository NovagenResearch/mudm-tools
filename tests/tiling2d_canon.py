"""Canonical form of the 2D tiling generator's output, for pinning it.

Invented inputs, a scenario runner and an order-independent digest of the PBF
tiles and the partitioned Parquet rows. The canonical form ignores thread
scheduling, feature order inside a tile and how rows are split across part
files, so two runs that produce the same features compare equal.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import pyarrow as pa
import pyarrow.parquet as pq

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d.pbf_reader import read_pbf
from mudm_tools.tiling2d.pbf_writer import generate_pbf

WORLD = (0.0, 0.0, 1000.0, 1000.0)
MIN_ZOOM = 0
MAX_ZOOM = 4
BUFFER = 64 / 4096


def points_table(
    path: Path, n: int = 20_000, prop_null_every: int = 11, with_prop: bool = True
) -> Path:
    """Write ``n`` points spread over WORLD by a fixed formula (no RNG)."""
    idx = range(n)
    cols = {
        "x_location": pa.array([((i * 7919) % 10007) / 10007 * 1000 for i in idx], pa.float32()),
        "y_location": pa.array([((i * 104729 + 13) % 10009) / 10009 * 1000 for i in idx], pa.float32()),
    }
    if with_prop:
        cols["feature_name"] = pa.array(
            [None if i % prop_null_every == 0 else f"g{i % 7}" for i in idx], pa.string()
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path, row_group_size=3_000)
    return path


def polygons_table(
    path: Path,
    n_cells: int = 400,
    ring_col: bool = False,
    rings_of: dict[int, int] | None = None,
) -> Path:
    """Write vertex-per-row polygons: one small closed ring per cell by default.

    ``rings_of`` maps a cell index to its number of rings; the rings of a cell
    sit side by side. With ``ring_col`` a ``label_id`` column numbers every ring
    of the file from 1.
    """
    rings_of = rings_of or {}
    grid = math.ceil(math.sqrt(n_cells))
    step = WORLD[2] / grid
    radius = step * 0.08
    n_verts = 8
    ids, xs, ys, labels = [], [], [], []
    label = 0
    for c in range(n_cells):
        cx = (c % grid + 0.5) * step
        cy = (c // grid + 0.5) * step
        for r in range(rings_of.get(c, 1)):
            label += 1
            rx = cx + r * 3 * radius
            ring = [
                (
                    rx + radius * math.cos(2 * math.pi * k / n_verts),
                    cy + radius * math.sin(2 * math.pi * k / n_verts),
                )
                for k in range(n_verts)
            ]
            ring.append(ring[0])  # closed
            for x, y in ring:
                ids.append(f"cell-{c:05d}")
                xs.append(x)
                ys.append(y)
                labels.append(label)
    cols = {
        "cell_id": pa.array(ids, pa.string()),
        "vertex_x": pa.array(xs, pa.float32()),
        "vertex_y": pa.array(ys, pa.float32()),
    }
    if ring_col:
        cols["label_id"] = pa.array(labels, pa.int64())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)
    return path


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canon_tiles(pbf_dir: Path, world_bounds) -> dict[str, list]:
    """PBF tiles as ``{"z/x/y": sorted [id, geom_type, sha(positions), ring_lengths, tags]}``."""
    tiles: dict[str, list] = {}
    for f in read_pbf(pbf_dir, world_bounds):
        key = f"{f['zoom']}/{f['tile_x']}/{f['tile_y']}"
        tiles.setdefault(key, []).append(
            [
                int(f["feature_id"]),
                int(f["geom_type"]),
                _sha(f["positions"].tobytes()),
                [int(v) for v in f["ring_lengths"]],
                # sorted: the reader returns tags as a dict, so their order is not observable here
                sorted([k, v] for k, v in dict(f["tags"]).items()),
            ]
        )
    return {k: sorted(v) for k, v in sorted(tiles.items())}


def canon_rows(parquet_dir: Path) -> list:
    """Every row of every ``zoom=*/*.parquet`` part, sorted, independent of part split."""
    rows = []
    for part in sorted(glob.glob(str(Path(parquet_dir) / "zoom=*" / "*.parquet"))):
        zoom = int(Path(part).parent.name.split("=", 1)[1])
        # Read a single file, not the directory, so no partition column is added.
        table = pq.ParquetFile(part).read()
        for r in table.to_pylist():
            rows.append(
                [
                    zoom,
                    int(r["tile_x"]),
                    int(r["tile_y"]),
                    int(r["feature_id"]),
                    int(r["geom_type"]),
                    _sha(r["positions"]),
                    _sha(r["indices"]),
                    [int(v) for v in r["ring_lengths"]],
                    # stored order, unsorted: the contract fixes the tag pair order in a row
                    [[k, v] for k, v in r["tags"]],
                ]
            )
    return sorted(rows)


def digest(obj) -> str:
    return _sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def _generator(folder: Path) -> StreamingTileGenerator2D:
    return StreamingTileGenerator2D(
        min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER, temp_dir=str(folder / "frag")
    )


def _generate(gen: StreamingTileGenerator2D, folder: Path, name: str) -> tuple[dict, list]:
    pbf_dir = folder / "pbf"
    parquet_dir = folder / "parquet"
    generate_pbf(gen, pbf_dir, WORLD, simplify=True, layer_name=name)
    gen.generate_parquet_native_partitioned(str(parquet_dir), WORLD, simplify=True)
    return canon_tiles(pbf_dir, WORLD), canon_rows(parquet_dir)


def _points(folder: Path, name: str, with_prop: bool = True) -> tuple[dict, list]:
    gen = _generator(folder)
    path = points_table(folder / "in" / "points.parquet", with_prop=with_prop)
    gen.add_parquet_points(
        str(path), "x_location", "y_location", "feature_name", "gene_name", "transcripts", WORLD, 1.0
    )
    return _generate(gen, folder, name)


def _two_point_files(folder: Path) -> tuple[dict, list]:
    gen = _generator(folder)
    first = points_table(folder / "in" / "a.parquet", n=6_000)
    second = points_table(folder / "in" / "b.parquet", n=6_000)
    gen.add_parquet_points(
        str(first), "x_location", "y_location", "feature_name", "gene_name", "transcripts", WORLD, 1.0
    )
    gen.add_parquet_points(
        str(second), "x_location", "y_location", "feature_name", "marker", "transcripts", WORLD, 1.0
    )
    return _generate(gen, folder, "two_point_files")


def _polygons(folder: Path, name: str, gated: bool = False) -> tuple[dict, list]:
    gen = _generator(folder)
    path = polygons_table(folder / "in" / "cells.parquet")
    gen.add_parquet_polygons(str(path), "cell_id", "vertex_x", "vertex_y", "cells", WORLD, 1.0)
    if gated:
        attrs = {
            f"cell-{c:05d}": [("expression", f"level-{c % 5}")] for c in range(0, 400, 10)
        }
        gen.attach_tags_by_id("cell_id", attrs)
        gen.set_tag_min_zoom("expression", 3)
    return _generate(gen, folder, name)


SCENARIOS: dict[str, Callable[[Path], tuple[dict, list]]] = {
    "points": lambda folder: _points(Path(folder), "points"),
    "points_no_prop": lambda folder: _points(Path(folder), "points_no_prop", with_prop=False),
    "two_point_files": lambda folder: _two_point_files(Path(folder)),
    "polygons": lambda folder: _polygons(Path(folder), "polygons"),
    "polygons_gated": lambda folder: _polygons(Path(folder), "polygons_gated", gated=True),
}
