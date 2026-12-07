"""``add_parquet_polygons`` must build one polygon per id, whatever the reader's batching.

The input is a vertex-per-row Parquet file (the Xenium ``cell_boundaries`` /
``nucleus_boundaries`` layout): consecutive rows with the same id are the
vertices of one polygon. The Arrow reader hands the rows over in batches of
1,024, so a polygon's rows regularly straddle two batches. Such a polygon must
still come out as ONE feature with ALL of its vertices.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator2D
from tiling2d_canon import WORLD, canon_rows, polygons_table

BOUNDS = (0.0, 0.0, 1.0, 1.0)
N_CELLS = 400  # 400 cells x 13 rows = 5,200 rows -> five 1,024-row boundaries
N_VERTS = 13  # 13 does not divide 1,024, so cells straddle the boundaries
GRID = 20


def _cell_rows(cell_index: int) -> list[tuple[str, float, float]]:
    """13 distinct vertices of a small convex polygon, one grid slot per cell."""
    cx = (cell_index % GRID + 0.5) / GRID
    cy = (cell_index // GRID + 0.5) / GRID
    cell_id = f"cell-{cell_index:05d}"
    return [
        (
            cell_id,
            cx + 0.01 * math.cos(2 * math.pi * k / N_VERTS),
            cy + 0.01 * math.sin(2 * math.pi * k / N_VERTS),
        )
        for k in range(N_VERTS)
    ]


def _write(path: Path, rows: list[tuple[str, float, float]], **kwargs) -> Path:
    table = pa.table(
        {
            "cell_id": pa.array([r[0] for r in rows], pa.string()),
            "vertex_x": pa.array([r[1] for r in rows], pa.float32()),
            "vertex_y": pa.array([r[2] for r in rows], pa.float32()),
        }
    )
    pq.write_table(table, path, **kwargs)
    return path


def _all_cells() -> list[tuple[str, float, float]]:
    return [row for i in range(N_CELLS) for row in _cell_rows(i)]


def _ingest(path: Path, tmp_path: Path) -> tuple[StreamingTileGenerator2D, int]:
    gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=1, temp_dir=str(tmp_path / "frag"))
    count = gen.add_parquet_polygons(
        str(path), "cell_id", "vertex_x", "vertex_y", "cells", BOUNDS
    )
    return gen, count


def _zoom0_features(gen: StreamingTileGenerator2D, out: Path) -> list[dict]:
    gen.generate_parquet_native(str(out), BOUNDS, simplify=False)
    rows: list[dict] = []
    for leaf in glob.glob(str(out / "zoom=0" / "*.parquet")):
        t = pq.ParquetFile(leaf).read()
        for fid, rings, tags in zip(
            t.column("feature_id").to_pylist(),
            t.column("ring_lengths").to_pylist(),
            t.column("tags").to_pylist(),
        ):
            rows.append({"feature_id": fid, "ring_lengths": rings, "tags": dict(tags)})
    return rows


# One row group for the whole file, and row groups that end in the middle of a cell.
@pytest.fixture(params=[None, 1000], ids=["one-row-group", "row-groups-of-1000"])
def boundaries_file(request, tmp_path) -> Path:
    kwargs = {} if request.param is None else {"row_group_size": request.param}
    return _write(tmp_path / "cell_boundaries.parquet", _all_cells(), **kwargs)


def test_reports_one_polygon_per_cell(boundaries_file, tmp_path):
    _, count = _ingest(boundaries_file, tmp_path)

    assert count == N_CELLS


def test_each_cell_is_exactly_one_feature_in_the_tiles(boundaries_file, tmp_path):
    gen, _ = _ingest(boundaries_file, tmp_path)

    features = _zoom0_features(gen, tmp_path / "out")

    cell_ids = sorted(f["tags"]["cell_id"] for f in features)
    assert cell_ids == [f"cell-{i:05d}" for i in range(N_CELLS)]


def test_every_cell_keeps_all_of_its_vertices(boundaries_file, tmp_path):
    gen, _ = _ingest(boundaries_file, tmp_path)

    features = _zoom0_features(gen, tmp_path / "out")

    short = {
        f["tags"]["cell_id"]: f["ring_lengths"]
        for f in features
        if f["ring_lengths"] != [N_VERTS]
    }
    assert short == {}


def test_id_that_returns_after_another_cell_is_an_error(tmp_path):
    # cell 0, cell 1, then two more rows of cell 0: not one run of rows per id.
    rows = _cell_rows(0) + _cell_rows(1) + _cell_rows(0)[:2]
    path = _write(tmp_path / "cell_boundaries.parquet", rows)

    with pytest.raises(ValueError, match="cell-00000"):
        _ingest(path, tmp_path)


def test_unreadable_batch_is_an_error(tmp_path):
    path = _write(
        tmp_path / "cell_boundaries.parquet",
        _all_cells(),
        row_group_size=2000,
        compression="zstd",
    )
    # Overwrite the middle of the second row group's first column chunk.
    col = pq.ParquetFile(path).metadata.row_group(1).column(0)
    start = col.dictionary_page_offset or col.data_page_offset
    data = bytearray(path.read_bytes())
    middle = start + col.total_compressed_size // 2
    data[middle : middle + 64] = b"\xff" * 64
    path.write_bytes(bytes(data))

    with pytest.raises(OSError, match="cannot read a record batch"):
        _ingest(path, tmp_path)


# ---------------------------------------------------------------------------
# One feature per ring (``ring_col``)
#
# A boundary table can hold several rings under one id, numbered by a second
# column (``label_id``). With ``ring_col`` a run of rows also ends where that
# key changes, so each ring becomes a feature of its own, tagged with the id.
# ---------------------------------------------------------------------------

RING_COL = "label_id"


def _ring_rows(cell_id: str, label, slot: int, n_verts: int = N_VERTS) -> list[tuple]:
    """The first ``n_verts`` vertices of grid slot ``slot``'s polygon, as a ring of ``cell_id``."""
    return [(cell_id, x, y, label) for _, x, y in _cell_rows(slot)[:n_verts]]


def _write_labelled(path: Path, rows: list[tuple], label_type=pa.int64(), **kwargs) -> Path:
    table = pa.table(
        {
            "cell_id": pa.array([r[0] for r in rows], pa.string()),
            "vertex_x": pa.array([r[1] for r in rows], pa.float32()),
            "vertex_y": pa.array([r[2] for r in rows], pa.float32()),
            RING_COL: pa.array([r[3] for r in rows], label_type),
        }
    )
    pq.write_table(table, path, **kwargs)
    return path


def _ingest_rings(
    path: Path, tmp_path: Path, bounds=BOUNDS, ring_col=RING_COL
) -> tuple[StreamingTileGenerator2D, int]:
    gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=1, temp_dir=str(tmp_path / "frag"))
    count = gen.add_parquet_polygons(
        str(path), "cell_id", "vertex_x", "vertex_y", "nuclei", bounds, 1.0, ring_col=ring_col
    )
    return gen, count


def _features(gen: StreamingTileGenerator2D, out: Path, bounds, zoom: int) -> list[dict]:
    """The features of one zoom level, with the centre of each one's vertex bounding box."""
    gen.generate_parquet_native(str(out), bounds, simplify=False)
    rows: list[dict] = []
    for leaf in glob.glob(str(out / f"zoom={zoom}" / "*.parquet")):
        for r in pq.ParquetFile(leaf).read().to_pylist():
            xy = np.frombuffer(r["positions"], dtype="<f4").reshape(-1, 2)
            rows.append(
                {
                    "feature_id": r["feature_id"],
                    "ring_lengths": r["ring_lengths"],
                    "tags": dict(r["tags"]),
                    "centre": tuple(float(v) for v in (xy.min(axis=0) + xy.max(axis=0)) / 2),
                }
            )
    return rows


def _two_ring_table(path: Path, label_type=None) -> Path:
    """Four cells, cell 2 with two rings: five rings in all, ``label_id`` 1 to 5."""
    path = polygons_table(path, n_cells=4, ring_col=True, rings_of={2: 2})
    if label_type is not None:
        table = pq.read_table(path)
        i = table.schema.get_field_index(RING_COL)
        table = table.set_column(i, RING_COL, table.column(RING_COL).cast(label_type))
        pq.write_table(table, path)
    return path


def test_two_adjacent_rings_under_one_id_are_two_features_with_ring_col(tmp_path):
    path = polygons_table(tmp_path / "n.parquet", n_cells=4, ring_col=True, rings_of={2: 2})
    gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=1, temp_dir=str(tmp_path / "frag"))
    assert (
        gen.add_parquet_polygons(
            str(path), "cell_id", "vertex_x", "vertex_y", "nuclei", WORLD, 1.0, ring_col="label_id"
        )
        == 5
    )

    features = _features(gen, tmp_path / "out", WORLD, zoom=1)  # max zoom

    assert len(features) == 5
    assert all(set(f["tags"]) == {"layer_type", "cell_id"} for f in features)  # no ring tag
    cell2 = sorted(
        (f for f in features if f["tags"]["cell_id"] == "cell-00002"), key=lambda f: f["centre"]
    )
    assert len(cell2) == 2
    assert len({f["feature_id"] for f in cell2}) == 2
    # Cell 2 sits at (250, 750) in a 2 x 2 grid of 500-unit slots; its second ring is
    # 3 radii (120 units) to the right. Each feature is one closed ring of 8 + 1 vertices.
    assert [f["ring_lengths"] for f in cell2] == [[9], [9]]
    assert [f["centre"] for f in cell2] == [
        pytest.approx((250.0, 750.0), abs=0.01),
        pytest.approx((370.0, 750.0), abs=0.01),
    ]


def test_without_ring_col_the_rings_are_one_feature_as_before(tmp_path):
    path = _two_ring_table(tmp_path / "n.parquet")
    gen = StreamingTileGenerator2D(min_zoom=0, max_zoom=1, temp_dir=str(tmp_path / "frag"))

    count = gen.add_parquet_polygons(
        str(path), "cell_id", "vertex_x", "vertex_y", "nuclei", WORLD, 1.0
    )

    assert count == 4
    features = _features(gen, tmp_path / "out", WORLD, zoom=1)
    cell2 = [f for f in features if f["tags"]["cell_id"] == "cell-00002"]
    assert [f["ring_lengths"] for f in cell2] == [[18]]  # both rings' rows in one polygon


def test_ring_col_with_one_ring_per_cell_gives_the_same_rows_as_without(tmp_path):
    path = polygons_table(tmp_path / "n.parquet", n_cells=400, ring_col=True)
    with_ring, _ = _ingest_rings(path, tmp_path / "a", bounds=WORLD)
    without, _ = _ingest_rings(path, tmp_path / "b", bounds=WORLD, ring_col=None)

    with_ring.generate_parquet_native(str(tmp_path / "a" / "out"), WORLD, simplify=False)
    without.generate_parquet_native(str(tmp_path / "b" / "out"), WORLD, simplify=False)

    rows = canon_rows(tmp_path / "a" / "out")
    assert rows and rows == canon_rows(tmp_path / "b" / "out")  # feature ids included


def test_ring_boundary_on_a_batch_boundary(tmp_path):
    # 78 one-ring cells fill rows 0-1013; cell 78's first ring takes rows 1014-1023 and
    # its second ring starts at row 1024, the first row of the reader's second batch.
    rows = [r for c in range(78) for r in _ring_rows(f"cell-{c:05d}", c, c)]
    rows += _ring_rows("cell-00078", 78, 78, n_verts=10)
    assert len(rows) == 1024
    rows += _ring_rows("cell-00078", 79, 79)
    rows += [r for c in range(80, 100) for r in _ring_rows(f"cell-{c:05d}", c, c)]
    path = _write_labelled(tmp_path / "n.parquet", rows)

    gen, count = _ingest_rings(path, tmp_path)

    assert count == 100  # 78 + 2 + 20
    features = _zoom0_features(gen, tmp_path / "out")
    rings = sorted((f["tags"]["cell_id"], f["ring_lengths"]) for f in features)
    expected = sorted(
        [(f"cell-{c:05d}", [N_VERTS]) for c in [*range(78), *range(80, 100)]]
        + [("cell-00078", [10]), ("cell-00078", [N_VERTS])]
    )
    assert rings == expected


@pytest.mark.parametrize(
    "row_group_size", [None, 1000], ids=["one-row-group", "row-groups-of-1000"]
)
def test_ring_that_straddles_a_batch_boundary_stays_one_feature_with_ring_col(
    row_group_size, tmp_path
):
    rows = [r for c in range(N_CELLS) for r in _ring_rows(f"cell-{c:05d}", c, c)]
    kwargs = {} if row_group_size is None else {"row_group_size": row_group_size}
    path = _write_labelled(tmp_path / "n.parquet", rows, **kwargs)

    gen, count = _ingest_rings(path, tmp_path)

    assert count == N_CELLS
    features = _zoom0_features(gen, tmp_path / "out")
    assert sorted((f["tags"]["cell_id"], f["ring_lengths"]) for f in features) == [
        (f"cell-{c:05d}", [N_VERTS]) for c in range(N_CELLS)
    ]


@pytest.mark.parametrize(
    "arrow_type",
    [pa.int32(), pa.int64(), pa.uint32(), pa.uint64(), pa.string(), pa.large_string()],
    ids=str,
)
def test_ring_col_types(arrow_type, tmp_path):
    path = _two_ring_table(tmp_path / "n.parquet", arrow_type)
    assert pq.read_schema(path).field(RING_COL).type == arrow_type

    _, count = _ingest_rings(path, tmp_path, bounds=WORLD)

    assert count == 5


def test_ring_col_of_unsupported_type_raises(tmp_path):
    path = _two_ring_table(tmp_path / "n.parquet", pa.float32())

    with pytest.raises(ValueError) as excinfo:
        _ingest_rings(path, tmp_path, bounds=WORLD)

    message = str(excinfo.value)
    assert '"label_id"' in message
    assert "Float32" in message


def test_ring_col_missing_from_the_file_raises(tmp_path):
    path = polygons_table(tmp_path / "n.parquet", n_cells=4)  # no label_id column

    with pytest.raises(ValueError, match='"label_id"'):
        _ingest_rings(path, tmp_path, bounds=WORLD)


def test_null_ring_key_is_a_key_of_its_own(tmp_path):
    # One id with three rings keyed 1, null, 2; then a cell whose only ring has a null key.
    rows = (
        _ring_rows("cell-00000", 1, 0)
        + _ring_rows("cell-00000", None, 1)
        + _ring_rows("cell-00000", 2, 2)
        + _ring_rows("cell-00001", None, 3)
    )
    path = _write_labelled(tmp_path / "n.parquet", rows)

    gen, count = _ingest_rings(path, tmp_path)

    assert count == 4
    features = _zoom0_features(gen, tmp_path / "out")
    assert sorted((f["tags"]["cell_id"], f["ring_lengths"]) for f in features) == [
        ("cell-00000", [N_VERTS]),
        ("cell-00000", [N_VERTS]),
        ("cell-00000", [N_VERTS]),
        ("cell-00001", [N_VERTS]),
    ]


def test_pair_returning_after_another_pairs_rows_raises(tmp_path):
    # ring 1 of cell 0, ring 2 of cell 0, then two more rows of ring 1.
    rows = (
        _ring_rows("cell-00000", 1, 0)
        + _ring_rows("cell-00000", 2, 1)
        + _ring_rows("cell-00000", 1, 0)[:2]
    )
    path = _write_labelled(tmp_path / "n.parquet", rows)

    with pytest.raises(ValueError, match="not consecutive") as excinfo:
        _ingest_rings(path, tmp_path)

    assert "cell-00000" in str(excinfo.value)
