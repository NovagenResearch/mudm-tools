"""Xenium converter: polygon layers on invented boundary tables.

A boundary table with a ``label_id`` column numbers the rings of each id; the
converter then passes it as the ring column, so a cell with two rings becomes
two features carrying the same ``cell_id``.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

# The converter imports these on its way (raster step and metadata).
pytest.importorskip("polars")
pytest.importorskip("tifffile")

import pyarrow as pa
import pyarrow.parquet as pq

from mudm_tools.converters.xenium import XeniumConverter

CELLS = [("c1", 10.0, 10.0), ("c2", 40.0, 10.0), ("c3", 10.0, 40.0), ("c4", 40.0, 40.0)]


def _square(x0: float, y0: float, s: float = 8.0) -> list[tuple[float, float]]:
    return [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s), (x0, y0)]


def _boundaries(path: Path, rings: list[tuple[str, float, float]], label_id: bool) -> None:
    """Vertex rows of closed squares; consecutive rings of one id are that cell's rings."""
    ids, xs, ys, labels = [], [], [], []
    for label, (cell_id, x0, y0) in enumerate(rings, start=1):
        for x, y in _square(x0, y0):
            ids.append(cell_id)
            xs.append(x)
            ys.append(y)
            labels.append(label)
    cols = {
        "cell_id": pa.array(ids, pa.string()),
        "vertex_x": pa.array(xs, pa.float32()),
        "vertex_y": pa.array(ys, pa.float32()),
    }
    if label_id:
        cols["label_id"] = pa.array(labels, pa.uint32())
    pq.write_table(pa.table(cols), path)


def _bundle(tmp_path: Path, nuclei: list[tuple[str, float, float]], label_id: bool) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.2125}))
    _boundaries(bundle / "cell_boundaries.parquet", CELLS, label_id=False)
    _boundaries(bundle / "nucleus_boundaries.parquet", nuclei, label_id=label_id)
    return bundle  # no morphology image, no transcripts


def _convert(tmp_path: Path, bundle: Path) -> tuple[dict, Path]:
    out = tmp_path / "out"
    result = XeniumConverter().convert(
        str(bundle),
        str(out),
        {"skip_raster": True, "max_zoom": 1, "temp_dir": str(tmp_path / "t")},
    )
    return result, out


def _feature_ids(out: Path, layer: str, cell_id: str) -> set[int]:
    ids: set[int] = set()
    for leaf in glob.glob(str(out / "features.parquet" / "zoom=*" / f"{layer}_*.parquet")):
        t = pq.ParquetFile(leaf).read()
        for fid, tags in zip(t.column("feature_id").to_pylist(), t.column("tags").to_pylist()):
            if dict(tags).get("cell_id") == cell_id:
                ids.add(fid)
    return ids


def test_converter_keeps_every_ring_when_the_table_has_label_id(tmp_path):
    # nucleus c3 has a second ring beside its first
    nuclei = [CELLS[0], CELLS[1], CELLS[2], ("c3", 25.0, 40.0), CELLS[3]]
    result, out = _convert(tmp_path, _bundle(tmp_path, nuclei, label_id=True))

    assert result["layer_counts"]["nuclei"] == 5
    assert result["layer_counts"]["cells"] == 4  # no label_id in the cells table: unchanged
    assert len(_feature_ids(out, "nuclei", "c3")) == 2


def test_converter_without_label_id_is_unchanged(tmp_path):
    result, out = _convert(tmp_path, _bundle(tmp_path, CELLS, label_id=False))

    assert result["layer_counts"]["nuclei"] == 4
    assert result["layer_counts"]["cells"] == 4
    assert len(_feature_ids(out, "nuclei", "c3")) == 1


# ---------------------------------------------------------------------------
# Bounded-memory helpers: bounds, distinct names, tile-by-tile merge
# ---------------------------------------------------------------------------

import polars as pl

from mudm_tools.converters import xenium as xenium_mod


def _write_xy(path: Path, xcol: str, ycol: str, dtype, n: int = 5000, row_group: int = 700) -> None:
    import random

    rnd = random.Random(7)
    xs = [rnd.uniform(-50.0, 900.0) for _ in range(n)]
    ys = [rnd.uniform(-20.0, 1200.0) for _ in range(n)]
    pq.write_table(
        pa.table({xcol: pa.array(xs, dtype), ycol: pa.array(ys, dtype)}),
        path,
        row_group_size=row_group,
    )


def _eager_bounds(path: Path):
    """The present eager code, for one table."""
    df = pl.read_parquet(path)
    if "vertex_x" in df.columns:
        return (
            df["vertex_x"].min(), df["vertex_y"].min(),
            df["vertex_x"].max(), df["vertex_y"].max(),
        )
    if "x_location" in df.columns:
        return (
            df["x_location"].min(), df["y_location"].min(),
            df["x_location"].max(), df["y_location"].max(),
        )
    return None


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
@pytest.mark.parametrize("cols", [("vertex_x", "vertex_y"), ("x_location", "y_location")])
def test_bounds_of_equals_the_eager_minimum_and_maximum(tmp_path, dtype, cols):
    path = tmp_path / "t.parquet"
    _write_xy(path, cols[0], cols[1], dtype)

    got = xenium_mod._bounds_of(path)

    assert got == _eager_bounds(path)
    assert all(type(v) is float for v in got)


def test_bounds_of_without_coordinate_columns_is_none(tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), path)
    assert xenium_mod._bounds_of(path) is None


def _no_whole_table_read(monkeypatch) -> None:
    """Any read of a whole table, or of a whole row group, fails."""

    def boom(*a, **k):
        raise AssertionError("whole-table or whole-row-group read")

    monkeypatch.setattr(pl, "read_parquet", boom)
    monkeypatch.setattr(pq, "read_table", boom)
    monkeypatch.setattr(pq.ParquetFile, "read", boom)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", boom)
    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", boom)


def _scan_in_a_fresh_process(call: str, path: Path) -> tuple[object, int]:
    """Run one scan of the converter in a new interpreter: its result and Arrow's high-water mark.

    A new process, because the mark of Arrow's default pool (which also holds the file buffers)
    cannot be reset, and other tests have raised it.
    """
    import subprocess
    import sys

    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import pyarrow as pa\n"
        "from mudm_tools.converters import xenium\n"
        f"out = xenium.{call}(Path(sys.argv[1]))\n"
        "print(json.dumps([out, pa.default_memory_pool().max_memory()]))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=300
    )
    assert r.returncode == 0, r.stderr
    out, peak = json.loads(r.stdout.strip().splitlines()[-1])
    return out, peak


# One row group far larger than a batch: a reader that takes a row group at a time, buffers the column
# chunks ahead, or decodes them with every core at once holds tens of megabytes here; a reader that goes
# batch by batch through a small file buffer holds a few.
BIG_GROUP_ROWS = 4_000_000
SCAN_BOUND = 16 * 1024 * 1024


def test_bounds_of_reads_no_whole_table_or_row_group(tmp_path, monkeypatch):
    path = tmp_path / "t.parquet"
    _write_xy(path, "vertex_x", "vertex_y", pa.float32())
    expected = _eager_bounds(path)
    _no_whole_table_read(monkeypatch)

    assert xenium_mod._bounds_of(path) == expected


def test_bounds_of_holds_about_one_batch_of_a_large_row_group(tmp_path):
    import numpy as np

    rng = np.random.default_rng(5)
    x = rng.random(BIG_GROUP_ROWS) * 900.0 - 50.0
    y = rng.random(BIG_GROUP_ROWS) * 1200.0 - 20.0
    path = tmp_path / "big.parquet"
    pq.write_table(
        pa.table({"x_location": x, "y_location": y, "other": np.arange(BIG_GROUP_ROWS)}),
        path,
        row_group_size=BIG_GROUP_ROWS,
        compression="none",
    )
    assert pq.read_metadata(path).num_row_groups == 1

    got, peak = _scan_in_a_fresh_process("_bounds_of", path)

    assert got == [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
    # the two columns are 64 MiB in the file; read through Arrow, batch by batch
    assert 0 < peak < SCAN_BOUND, peak


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
def test_bounds_of_treats_nan_and_null_as_the_eager_code_does(tmp_path, monkeypatch, dtype):
    # small batches, so that a column's answer is put together from many of them
    monkeypatch.setattr(xenium_mod, "_SCAN_BATCH_ROWS", 100)
    nan = float("nan")
    cases = {
        "mixed": ([3.0, nan, None, -7.5, 2.0] * 400, [nan, 10.0, 4.0, None, 6.0] * 400),
        "all-nan": ([nan] * 900, [1.0, 2.0, 3.0] * 300),
        "all-null": ([None] * 900, [1.0, 2.0, 3.0] * 300),
        "nan-then-values": ([nan] * 700 + [5.0, 1.0] * 100, [2.0] * 900),
        "values-then-nan": ([5.0, 1.0] * 100 + [nan] * 700, [2.0] * 900),
        "nan-then-null": ([nan] * 300 + [None] * 600, [None] * 600 + [nan] * 300),
    }
    for name, (xs, ys) in cases.items():
        path = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.table({"x_location": pa.array(xs, dtype), "y_location": pa.array(ys, dtype)}),
            path,
            row_group_size=250,
        )
        got, want = xenium_mod._bounds_of(path), _eager_bounds(path)
        assert len(got) == 4
        for g, w in zip(got, want):
            assert (g is None and w is None) or g == w or (g != g and w != w), (name, got, want)


def test_bounds_of_an_empty_table(tmp_path):
    path = tmp_path / "empty.parquet"
    empty = pa.array([], pa.float32())
    pq.write_table(pa.table({"x_location": empty, "y_location": empty}), path)
    assert xenium_mod._bounds_of(path) == _eager_bounds(path) == (None, None, None, None)


@pytest.mark.parametrize("binary", [False, True])
def test_distinct_names_equals_sorted_unique(tmp_path, monkeypatch, binary):
    names = ["GeneB", "GeneA", "GeneB", "Gene10", "Gene2", "GeneA", "UNASSIGNED"] * 300
    arr = pa.array([n.encode() for n in names], pa.binary()) if binary else pa.array(names)
    path = tmp_path / "tx.parquet"
    pq.write_table(pa.table({"feature_name": arr, "other": list(range(len(names)))}), path,
                   row_group_size=500)

    df = pl.read_parquet(path, columns=["feature_name"])
    if df.schema["feature_name"] == pl.Binary:
        df = df.with_columns(pl.col("feature_name").cast(pl.Utf8))
    eager = sorted(df["feature_name"].unique().to_list())

    got = xenium_mod._distinct_names(path)
    assert got == eager
    assert got == sorted(set(names))
    monkeypatch.setattr(xenium_mod, "_SCAN_BATCH_ROWS", 64)  # the same from many batches
    assert xenium_mod._distinct_names(path) == eager


def test_distinct_names_reads_no_whole_table_or_row_group(tmp_path, monkeypatch):
    path = tmp_path / "tx.parquet"
    pq.write_table(pa.table({"feature_name": ["b", "a", "b"]}), path)
    _no_whole_table_read(monkeypatch)
    assert xenium_mod._distinct_names(path) == ["a", "b"]


@pytest.mark.parametrize("dictionary", [True, False])
def test_distinct_names_holds_about_one_batch_of_a_large_row_group(tmp_path, dictionary):
    import numpy as np

    rng = np.random.default_rng(6)
    pool_names = np.array([f"Name{i:04d}" for i in range(700)])
    names = pool_names[rng.integers(0, 700, BIG_GROUP_ROWS)]
    path = tmp_path / "names.parquet"
    pq.write_table(
        pa.table({"feature_name": names, "other": np.arange(BIG_GROUP_ROWS)}),
        path,
        row_group_size=BIG_GROUP_ROWS,
        compression="none",
        use_dictionary=dictionary,
    )
    assert pq.read_metadata(path).num_row_groups == 1

    got, peak = _scan_in_a_fresh_process("_distinct_names", path)

    assert got == sorted(pool_names.tolist())
    assert 0 < peak < SCAN_BOUND, peak


def test_distinct_names_skips_nulls(tmp_path):
    path = tmp_path / "tx.parquet"
    pq.write_table(pa.table({"feature_name": ["b", None, "a", None]}), path)
    assert xenium_mod._distinct_names(path) == ["a", "b"]


def _layer_trees(tmp_path: Path) -> list[Path]:
    spec = [
        {"1/0/0.pbf": b"A00", "1/1/0.pbf": b"A10", "0/0/0.pbf": b"A-root"},
        {"1/0/0.pbf": b"B00", "2/3/1.pbf": b"B31", "0/0/0.pbf": b"B-root"},
        {"1/1/0.pbf": b"C10", "3/7/7.pbf": b"C77"},
    ]
    dirs = []
    for i, files in enumerate(spec):
        d = tmp_path / f"layer{i}"
        for rel, data in files.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_bytes(data)
        dirs.append(d)
    return dirs


def old_merge(layer_dirs):
    """The merge loop as it was before the change, over layer directories."""
    tile_files: dict[str, list[bytes]] = {}
    for mvt_tmp in layer_dirs:
        for pbf_path in mvt_tmp.rglob("*.pbf"):
            key = str(pbf_path.relative_to(mvt_tmp))
            tile_files.setdefault(key, []).append(pbf_path.read_bytes())
    return tile_files


def test_merge_tile_trees_gives_the_old_concatenation(tmp_path):
    layer_dirs = _layer_trees(tmp_path)
    old = {rel: b"".join(chunks) for rel, chunks in old_merge(layer_dirs).items()}
    out = tmp_path / "out"
    out.mkdir()

    assert xenium_mod._merge_tile_trees(layer_dirs, out) == len(old)
    assert {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*.pbf")} == old
    assert old["1/0/0.pbf"] == b"A00B00"  # layer order, not alphabetical accident


def test_merge_holds_one_tile_at_a_time(tmp_path, monkeypatch):
    layer_dirs = _layer_trees(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    outstanding = 0
    peak = 0
    orig_read, orig_write = Path.read_bytes, Path.write_bytes

    def read_bytes(self):
        nonlocal outstanding, peak
        outstanding += 1
        peak = max(peak, outstanding)
        return orig_read(self)

    def write_bytes(self, data):
        nonlocal outstanding
        outstanding = 0  # the tile in hand has been written; nothing is held after it
        return orig_write(self, data)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(Path, "write_bytes", write_bytes)

    n = xenium_mod._merge_tile_trees(layer_dirs, out)

    assert n == 5
    assert peak <= len(layer_dirs)


# ---------------------------------------------------------------------------
# One byte budget for both encoding steps
# ---------------------------------------------------------------------------

import mudm_tools._rs as rs_mod

from tiling2d_canon import canon_rows, canon_tiles


def _transcripts(path: Path, n: int = 5_000) -> None:
    """``n`` points in µm, spread by a fixed formula inside the 512 px grid of max_zoom 1."""
    pq.write_table(
        pa.table({
            "x_location": pa.array([1.0 + ((i * 7919) % 10007) / 10007 * 100 for i in range(n)],
                                   pa.float32()),
            "y_location": pa.array([1.0 + ((i * 104729 + 13) % 10009) / 10009 * 100 for i in range(n)],
                                   pa.float32()),
            "feature_name": pa.array([f"gene{i % 5}" for i in range(n)], pa.string()),
        }),
        path,
        row_group_size=1_000,
    )


class _RecordingGenerator:
    """Wraps the generator to record the budget each encoding call gets."""

    real = rs_mod.StreamingTileGenerator2D
    calls: list = []

    def __init__(self, *args, **kwargs):
        self._gen = self.real(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._gen, name)

    def generate_pbf(self, *args, **kwargs):
        n = self._gen.generate_pbf(*args, **kwargs)
        self.calls.append(("pbf", kwargs.get("max_batch_bytes"), self._gen._last_bucket_count()))
        return n

    def generate_parquet_native_partitioned(self, *args, **kwargs):
        self.calls.append(("parquet", kwargs.get("max_batch_bytes"), None))
        return self._gen.generate_parquet_native_partitioned(*args, **kwargs)


def test_converter_passes_its_max_batch_bytes(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, CELLS, label_id=False)
    _transcripts(bundle / "transcripts.parquet")
    monkeypatch.setattr(rs_mod, "StreamingTileGenerator2D", _RecordingGenerator)

    def convert(name: str, extra: dict) -> tuple[list, Path]:
        _RecordingGenerator.calls = []
        out = tmp_path / name
        XeniumConverter().convert(
            str(bundle), str(out),
            {"skip_raster": True, "max_zoom": 1, "temp_dir": str(tmp_path / f"t_{name}"), **extra},
        )
        return list(_RecordingGenerator.calls), out

    default_calls, default_out = convert("default", {})
    # above the largest tile's estimate (2,500 points at zoom 0, 81 bytes each),
    # well below the transcripts layer's
    small = 210_000
    small_calls, small_out = convert("small", {"max_batch_bytes": small})

    # three layers, two encoding calls each, both with the one value
    assert [(step, b) for step, b, _ in default_calls] == [("pbf", 8 * 1024**3), ("parquet", 8 * 1024**3)] * 3
    assert [(step, b) for step, b, _ in small_calls] == [("pbf", small), ("parquet", small)] * 3
    assert all(k == 1 for step, _, k in default_calls if step == "pbf")
    # the transcripts layer (the last) is over the small budget: it went through buckets
    assert small_calls[4][0] == "pbf" and small_calls[4][2] > 1

    bounds = (0.0, 0.0, 512.0, 512.0)  # the tile grid of max_zoom 1
    assert canon_tiles(small_out / "vectors", bounds) == canon_tiles(default_out / "vectors", bounds)
    assert canon_rows(small_out / "features.parquet") == canon_rows(default_out / "features.parquet")
    tiles = {str(p.relative_to(default_out / "vectors")): p.read_bytes()
             for p in (default_out / "vectors").rglob("*.pbf")}
    assert tiles and tiles == {str(p.relative_to(small_out / "vectors")): p.read_bytes()
                               for p in (small_out / "vectors").rglob("*.pbf")}


def test_a_layer_s_fragment_folder_goes_after_its_parquet_step(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, CELLS, label_id=False)
    _transcripts(bundle / "transcripts.parquet")
    temp = tmp_path / "t"

    def folders() -> list[str]:
        return sorted(p.name for p in temp.glob("microjson_frags2d_*"))

    real_gen = rs_mod.StreamingTileGenerator2D
    at_new: list[list[str]] = []

    def new_gen(*args, **kwargs):
        at_new.append(folders())
        return real_gen(*args, **kwargs)

    real_merge = xenium_mod._merge_tile_trees
    at_merge: list[list[str]] = []

    def merge(layer_dirs, out_dir):
        at_merge.append(folders())
        return real_merge(layer_dirs, out_dir)

    monkeypatch.setattr(rs_mod, "StreamingTileGenerator2D", new_gen)
    monkeypatch.setattr(xenium_mod, "_merge_tile_trees", merge)
    XeniumConverter().convert(
        str(bundle), str(tmp_path / "out"), {"skip_raster": True, "max_zoom": 1, "temp_dir": str(temp)}
    )

    # no layer's folder is left when the next layer starts or the merge runs
    assert at_new == [[], [], []]
    assert at_merge == [[]]
