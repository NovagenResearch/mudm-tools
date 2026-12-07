"""The 2D Parquet ingests read dictionary-encoded text like plain text, and a
column of any other type they do not read raises a ``ValueError`` before any
row is taken (it used to give every row "no value", or skip every row)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d.pbf_writer import generate_pbf
from tiling2d_canon import BUFFER, MAX_ZOOM, MIN_ZOOM, WORLD, canon_rows, canon_tiles

N = 300
NAMES = ["alpha", "beta", "gamma"]


def _gen(folder: Path) -> StreamingTileGenerator2D:
    return StreamingTileGenerator2D(
        min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER, temp_dir=str(folder / "frag")
    )


def _outputs(gen, folder: Path) -> tuple[dict, list]:
    generate_pbf(gen, folder / "pbf", WORLD, simplify=True, layer_name="layer")
    gen.generate_parquet_native_partitioned(str(folder / "parquet"), WORLD, simplify=True)
    return canon_tiles(folder / "pbf", WORLD), canon_rows(folder / "parquet")


def _xy(i: int) -> tuple[float, float]:
    return ((i * 37) % 997) + 0.5, ((i * 91) % 991) + 0.5


def _points(path: Path, **override) -> Path:
    cols = {
        "x": pa.array([_xy(i)[0] for i in range(N)], pa.float64()),
        "y": pa.array([_xy(i)[1] for i in range(N)], pa.float64()),
        "name": pa.array([None if i % 13 == 0 else NAMES[i % 3] for i in range(N)], pa.string()),
    }
    cols.update(override)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)
    return path


def _add_points(gen, path):
    return gen.add_parquet_points(str(path), "x", "y", "name", "gene", "pts", WORLD, 1.0)


def _ring(c: int) -> list[tuple[float, float]]:
    cx, cy = 100.0 + (c % 5) * 150, 100.0 + (c // 5) * 150
    return [(cx, cy), (cx + 40, cy), (cx + 40, cy + 40), (cx, cy + 40), (cx, cy)]


def _polygons(path: Path, n_cells: int = 20, **override) -> Path:
    ids, xs, ys = [], [], []
    for c in range(n_cells):
        for x, y in _ring(c):
            ids.append(f"cell-{c:03d}")
            xs.append(x)
            ys.append(y)
    cols = {
        "cell_id": pa.array(ids, pa.string()),
        "vx": pa.array(xs, pa.float64()),
        "vy": pa.array(ys, pa.float64()),
    }
    cols.update(override)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)
    return path


def _add_polygons(gen, path):
    return gen.add_parquet_polygons(str(path), "cell_id", "vx", "vy", "cells", WORLD, 1.0)


def _tag_values(rows: list, key: str) -> set[str]:
    return {v for r in rows for k, v in r[8] if k == key}


# ---------------------------------------------------------------- dictionary text


@pytest.mark.parametrize("values", [pa.string(), pa.large_string()], ids=str)
@pytest.mark.parametrize("key", [pa.int8(), pa.int32(), pa.uint16()], ids=str)
def test_dictionary_property_gives_the_plain_column_s_output(tmp_path, values, key):
    plain = _points(tmp_path / "in" / "plain.parquet")
    names = [None if i % 13 == 0 else NAMES[i % 3] for i in range(N)]
    column = pa.array(names, values).dictionary_encode().cast(pa.dictionary(key, values))
    encoded = _points(tmp_path / "in" / "dict.parquet", name=column)
    # Parquet stores dictionary values as plain strings, so a file written from
    # large_string values reads back with string values; the key type is kept.
    assert pq.read_schema(encoded).field("name").type.index_type == key

    want_gen, got_gen = _gen(tmp_path / "plain"), _gen(tmp_path / "dict")
    assert _add_points(want_gen, plain) == _add_points(got_gen, encoded) == N
    want = _outputs(want_gen, tmp_path / "plain")
    got = _outputs(got_gen, tmp_path / "dict")
    assert got == want
    assert _tag_values(got[1], "gene") == set(NAMES)


@pytest.mark.parametrize("values", [pa.string(), pa.large_string()], ids=str)
def test_dictionary_id_gives_the_plain_column_s_output(tmp_path, values):
    plain = _polygons(tmp_path / "in" / "plain.parquet")
    ids = pq.read_table(plain).column("cell_id").to_pylist()
    encoded = _polygons(
        tmp_path / "in" / "dict.parquet", cell_id=pa.array(ids, values).dictionary_encode()
    )
    assert pa.types.is_dictionary(pq.read_schema(encoded).field("cell_id").type)

    want_gen, got_gen = _gen(tmp_path / "plain"), _gen(tmp_path / "dict")
    assert _add_polygons(want_gen, plain) == _add_polygons(got_gen, encoded) == 20
    want = _outputs(want_gen, tmp_path / "plain")
    got = _outputs(got_gen, tmp_path / "dict")
    assert got == want
    assert _tag_values(got[1], "cell_id") == {f"cell-{c:03d}" for c in range(20)}


# ---------------------------------------------------------------- unsupported types


def _raises(gen, call, path, role, name, type_text):
    with pytest.raises(ValueError) as err:
        call(gen, path)
    message = str(err.value)
    assert str(path) in message
    assert f'{role} column "{name}" has unsupported type {type_text}' in message


def _nothing_ingested(gen, tmp_path):
    assert gen._registry_len() == 0 and gen._point_record_count() == 0
    # the generator is still usable
    assert _add_points(gen, _points(tmp_path / "ok.parquet")) == N


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("arrow_type", [pa.int32(), pa.int64()], ids=str)
def test_integer_coordinates_raise_in_both_ingests(tmp_path, axis, arrow_type):
    values = pa.array([int(_xy(i)[0]) for i in range(N)], arrow_type)
    path = _points(tmp_path / "pts.parquet", **{axis: values})
    gen = _gen(tmp_path / "g")
    _raises(gen, _add_points, path, axis, axis, arrow_type.__str__().capitalize())
    _nothing_ingested(gen, tmp_path)

    column = {"x": "vx", "y": "vy"}[axis]
    n_rows = pq.read_table(_polygons(tmp_path / "ref.parquet")).num_rows
    path = _polygons(tmp_path / "poly.parquet", **{column: pa.array([1] * n_rows, arrow_type)})
    gen = _gen(tmp_path / "g2")
    _raises(gen, _add_polygons, path, axis, column, str(arrow_type).capitalize())
    assert gen._registry_len() == 0
    assert _add_polygons(gen, _polygons(tmp_path / "ok2.parquet")) == 20


@pytest.mark.parametrize(
    "column, type_text",
    [
        (pa.array(list(range(N)), pa.int64()), "Int64"),
        (pa.array([float(i) for i in range(N)], pa.float64()), "Float64"),
        (
            pa.array([NAMES[i % 3] for i in range(N)])
            .dictionary_encode()
            .cast(pa.dictionary(pa.int8(), pa.string())),
            None,
        ),
    ],
    ids=["int64", "float64", "dictionary-of-int64"],
)
def test_unsupported_property_type_raises(tmp_path, column, type_text):
    if type_text is None:  # a dictionary whose values are integers
        column = pa.array([i % 3 for i in range(N)], pa.int64()).dictionary_encode()
        type_text = "Dictionary(Int32, Int64)"
    path = _points(tmp_path / "pts.parquet", name=column)
    gen = _gen(tmp_path / "g")
    _raises(gen, _add_points, path, "property", "name", type_text)
    _nothing_ingested(gen, tmp_path)


def test_unsupported_id_type_raises(tmp_path):
    n_rows = pq.read_table(_polygons(tmp_path / "ref.parquet")).num_rows
    ids = pa.array([float(i // 5) for i in range(n_rows)], pa.float64())
    path = _polygons(tmp_path / "poly.parquet", cell_id=ids)
    gen = _gen(tmp_path / "g")
    _raises(gen, _add_polygons, path, "id", "cell_id", "Float64")
    assert gen._registry_len() == 0
    assert _add_polygons(gen, _polygons(tmp_path / "ok.parquet")) == 20


# ---------------------------------------------------------------- existing behaviour


@pytest.mark.parametrize("coord", [pa.float32(), pa.float64()], ids=str)
@pytest.mark.parametrize("prop", [pa.string(), pa.large_string(), pa.binary()], ids=str)
def test_float_coordinates_and_plain_text_properties_still_ingest(tmp_path, coord, prop):
    names = [None if i % 13 == 0 else NAMES[i % 3] for i in range(N)]
    if prop == pa.binary():
        names = [None if v is None else v.encode() for v in names]
    path = _points(
        tmp_path / "pts.parquet",
        x=pa.array([_xy(i)[0] for i in range(N)], coord),
        y=pa.array([_xy(i)[1] for i in range(N)], coord),
        name=pa.array(names, prop),
    )
    gen = _gen(tmp_path / "g")
    assert _add_points(gen, path) == N
    _, rows = _outputs(gen, tmp_path / "out")
    assert _tag_values(rows, "gene") == set(NAMES)


@pytest.mark.parametrize(
    "id_type", [pa.int32(), pa.int64(), pa.string(), pa.large_string(), pa.binary()], ids=str
)
def test_id_types_still_ingest(tmp_path, id_type):
    n_rows = pq.read_table(_polygons(tmp_path / "ref.parquet")).num_rows
    raw = [i // 5 for i in range(n_rows)]
    if id_type in (pa.string(), pa.large_string()):
        raw = [f"c{v}" for v in raw]
    elif id_type == pa.binary():
        raw = [f"c{v}".encode() for v in raw]
    path = _polygons(tmp_path / "poly.parquet", cell_id=pa.array(raw, id_type))
    gen = _gen(tmp_path / "g")
    assert _add_polygons(gen, path) == 20


# ---------------------------------------------------------------- unreadable batch


def _corrupt_pages(path: Path) -> None:
    """Overwrite the start of the data (after the magic), leaving the footer."""
    data = bytearray(path.read_bytes())
    for i in range(4, 4 + 200):
        data[i] = 0xFF
    path.write_bytes(bytes(data))


def test_an_unreadable_record_batch_raises_in_both_ingests(tmp_path):
    points = _points(tmp_path / "pts.parquet")
    _corrupt_pages(points)
    gen = _gen(tmp_path / "g")
    with pytest.raises(OSError, match="cannot read a record batch") as err:
        _add_points(gen, points)
    assert str(points) in str(err.value)

    polygons = _polygons(tmp_path / "poly.parquet")
    _corrupt_pages(polygons)
    gen = _gen(tmp_path / "g2")
    with pytest.raises(OSError, match="cannot read a record batch") as err:
        _add_polygons(gen, polygons)
    assert str(polygons) in str(err.value)


# ---------------------------------------------------------------- 3D mesh ingest

MESH_BOUNDS = (0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
N_MESHES = 12


def _mesh_table(path: Path, n: int = N_MESHES, write: dict | None = None, **override) -> Path:
    import struct

    positions, indices = [], []
    for i in range(n):
        o = 5.0 + 7.0 * (i % N_MESHES)
        positions.append(struct.pack("<9f", o, o, o, o + 4, o, o, o, o + 4, o + 2))
        indices.append(struct.pack("<3I", 0, 1, 2))
    cols = {
        "positions": pa.array(positions, pa.binary()),
        "indices": pa.array(indices, pa.binary()),
        "name": pa.array([NAMES[i % 3] for i in range(n)], pa.string()),
    }
    cols.update(override)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path, **(write or {}))
    return path


def _mesh_gen(folder: Path):
    from mudm_tools._rs import StreamingTileGenerator

    return StreamingTileGenerator(min_zoom=0, max_zoom=1, temp_dir=str(folder / "frag"))


def _add_meshes(gen, path):
    return gen.add_parquet_meshes(
        str(path), "positions", "indices", "name", "label", "meshes", MESH_BOUNDS
    )


def _mesh_names(gen, folder: Path) -> set[str]:
    import glob

    gen.generate_parquet_native(str(folder), MESH_BOUNDS, simplify=False)
    seen: set[str] = set()
    for leaf in glob.glob(str(folder / "**" / "*.parquet"), recursive=True):
        for tags in pq.ParquetFile(leaf).read().column("tags").to_pylist():
            seen |= {v for k, v in tags if k == "label"}
    return seen


def test_dictionary_mesh_property_is_read_like_plain_text(tmp_path):
    names = [NAMES[i % 3] for i in range(N_MESHES)]
    plain = _mesh_table(tmp_path / "plain.parquet")
    encoded = _mesh_table(tmp_path / "dict.parquet", name=pa.array(names).dictionary_encode())
    assert pa.types.is_dictionary(pq.read_schema(encoded).field("name").type)
    want_gen, got_gen = _mesh_gen(tmp_path / "a"), _mesh_gen(tmp_path / "b")
    assert _add_meshes(want_gen, plain) == _add_meshes(got_gen, encoded) == N_MESHES
    assert _mesh_names(got_gen, tmp_path / "out_b") == _mesh_names(want_gen, tmp_path / "out_a")
    assert _mesh_names(_gen_with(tmp_path, "c", encoded), tmp_path / "out_c") == set(NAMES)


def _gen_with(tmp_path: Path, tag: str, path: Path):
    gen = _mesh_gen(tmp_path / tag)
    _add_meshes(gen, path)
    return gen


@pytest.mark.parametrize(
    "column, role, name, type_text",
    [
        (pa.array(list(range(N_MESHES)), pa.int64()), "property", "name", "Int64"),
        (pa.array([[1.0]] * N_MESHES, pa.list_(pa.float32())), "positions", "positions", None),
        (pa.array(list(range(N_MESHES)), pa.int32()), "indices", "indices", "Int32"),
    ],
    ids=["property-int64", "positions-list", "indices-int32"],
)
def test_unsupported_mesh_column_type_raises(tmp_path, column, role, name, type_text):
    path = _mesh_table(tmp_path / "m.parquet", **{name: column})
    gen = _mesh_gen(tmp_path / "g")
    with pytest.raises(ValueError) as err:
        _add_meshes(gen, path)
    message = str(err.value)
    assert str(path) in message
    assert f'{role} column "{name}" has unsupported type' in message
    if type_text:
        assert message.endswith(type_text)
    assert gen.feature_count_val() == 0
    assert _add_meshes(gen, _mesh_table(tmp_path / "ok.parquet")) == N_MESHES


def test_an_unreadable_mesh_record_batch_raises(tmp_path):
    path = _mesh_table(tmp_path / "m.parquet")
    _corrupt_pages(path)
    gen = _mesh_gen(tmp_path / "g")
    with pytest.raises(OSError, match="cannot read a record batch") as err:
        _add_meshes(gen, path)
    assert str(path) in str(err.value)


def _mesh_rows(gen, folder: Path) -> list[tuple]:
    import glob

    gen.generate_parquet_native(str(folder), MESH_BOUNDS, simplify=False)
    rows = []
    for leaf in sorted(glob.glob(str(folder / "**" / "*.parquet"), recursive=True)):
        table = pq.ParquetFile(leaf).read()
        rows += zip(
            *(
                table.column(c).to_pylist()
                for c in ("tile_x", "tile_y", "tile_d", "feature_id", "positions")
            )
        )
    return sorted(rows)


def test_a_mesh_ingest_that_fails_after_its_first_batch_leaves_the_generator_as_it_was(tmp_path):
    """The reader hands over 1024 rows at a time: the first batch is written before the second fails. Nothing of the
    failed call may stay, or the next ingest's features (which get the same ids) would be joined with its meshes."""
    bad = _mesh_table(
        tmp_path / "bad.parquet", n=3000, write={"row_group_size": 1024, "compression": "zstd"}
    )
    col = pq.ParquetFile(bad).metadata.row_group(1).column(0)
    middle = (col.dictionary_page_offset or col.data_page_offset) + col.total_compressed_size // 2
    data = bytearray(bad.read_bytes())
    data[middle : middle + 64] = b"\xff" * 64
    bad.write_bytes(bytes(data))

    gen = _mesh_gen(tmp_path / "g")
    frag = Path(gen._frag_dir())
    before = sorted(f.name for f in frag.glob("*.mjf"))
    with pytest.raises(OSError, match="cannot read a record batch"):
        _add_meshes(gen, bad)
    assert gen.feature_count_val() == 0
    assert sorted(f.name for f in frag.glob("*.mjf")) == before

    good = _mesh_table(tmp_path / "good.parquet")
    assert _add_meshes(gen, good) == N_MESHES
    fresh = _mesh_gen(tmp_path / "fresh")
    assert _add_meshes(fresh, good) == N_MESHES
    rows = _mesh_rows(gen, tmp_path / "out")
    assert len({r[3] for r in rows}) == N_MESHES

    # ids are handed out by parallel workers, so their order differs from run to run
    def placed(rs):
        return sorted((r[0], r[1], r[2], r[4]) for r in rs)

    assert placed(rows) == placed(_mesh_rows(fresh, tmp_path / "out_fresh"))
