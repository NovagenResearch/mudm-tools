"""Features that reach no tile at the deepest zoom of the 3D tiler (invented data).

A feature that is given an id but has no fragment at the generator's ``max_zoom`` is
dropped: it lies outside the bounds by more than the tile buffer, or it has a coordinate
that is not finite. It keeps its id and its place in what the ingest call returns. The
generator counts such features per call (``last_dropped_count``) and over its life
(``dropped_count``), and a batch call that dropped any says so in one line on stderr, as
the 2D tiler does.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator

CUBE = (0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
MAX_ZOOM = 2
LIMIT = 2**53 - 1
# A buffer of 0.1 of a tile is 2.5 units of CUBE at zoom 2 (a zoom-2 tile is 25 units wide).
BUFFER = 0.1

LINE_TAIL = (
    "features are in no tile at zoom 2 (outside the bounds by more than the tile buffer, "
    "a coordinate that is not finite, or no coordinates); they keep their ids and are not "
    "stored"
)
NAN = float("nan")

# One triangle each, in the units of CUBE.
MESHES = {
    "inside": [(10.0, 10.0, 10.0), (15.0, 10.0, 10.0), (10.0, 15.0, 15.0)],
    "outside": [(-60.0, 40.0, 40.0), (-55.0, 40.0, 40.0), (-60.0, 45.0, 45.0)],
    # outside the bounds by 1 to 2 units: within a buffer of 2.5 units, beyond a buffer of 0
    "near": [(-2.0, 40.0, 40.0), (-1.0, 40.0, 40.0), (-2.0, 45.0, 45.0)],
    # in the plane of the far face x == 100
    "edge": [(100.0, 40.0, 40.0), (100.0, 45.0, 40.0), (100.0, 40.0, 45.0)],
    "nan": [(NAN, 40.0, 40.0), (NAN, 45.0, 40.0), (NAN, 40.0, 45.0)],
}


def _gen(folder: Path, min_zoom: int = 1, max_zoom: int = MAX_ZOOM, buffer: float = 0.0):
    return StreamingTileGenerator(
        min_zoom=min_zoom, max_zoom=max_zoom, buffer=buffer, temp_dir=str(folder / "frag")
    )


def _obj(path: Path, verts: list[tuple[float, float, float]], faces: str = "f 1 2 3\n") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in verts) + faces)
    return str(path)


def _objs(folder: Path, names: list[str]) -> list[str]:
    return [_obj(folder / f"{i}_{n}.obj", MESHES[n]) for i, n in enumerate(names)]


def _add_objs(gen, paths: list[str]) -> list[int]:
    return gen.add_obj_files(paths, CUBE, [{"name": Path(p).stem} for p in paths])


def _mesh_table(path: Path, names: list[str], row_group: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "positions": pa.array(
                [struct.pack("<9f", *(c for v in MESHES[n] for c in v)) for n in names],
                pa.binary(),
            ),
            "indices": pa.array([struct.pack("<3I", 0, 1, 2)] * len(names), pa.binary()),
            "name": pa.array(names, pa.string()),
        }
    )
    pq.write_table(table, path, row_group_size=row_group)
    return path


def _add_meshes(gen, path: Path, layer: str = "meshes") -> int:
    return gen.add_parquet_meshes(str(path), "positions", "indices", "name", "label", layer, CUBE)


def _point(x: float, y: float, z: float) -> dict:
    """A point feature for ``add_feature``, in the [0, 1] cube."""
    return {
        "geometry": [x, y],
        "geometry_z": [z],
        "type": 1,
        "tags": {},
        "minX": x,
        "minY": y,
        "minZ": z,
        "maxX": x,
        "maxY": y,
        "maxZ": z,
    }


def _rows(gen, out: Path, zoom: int = MAX_ZOOM) -> list[tuple[int, dict]]:
    """``(feature_id, tags)`` of every Parquet row at ``zoom`` (``gen`` is written first)."""
    if not out.exists():
        gen.generate_parquet_native(str(out), CUBE)
    rows = []
    for f in sorted((out / f"zoom={zoom}").rglob("*.parquet")):
        table = pq.read_table(f)
        tags = (dict(t) for t in table.column("tags").to_pylist())
        rows.extend(zip(table.column("feature_id").to_pylist(), tags))
    return rows


def _ids_in_tiles(gen, out: Path, zoom: int = MAX_ZOOM) -> set[int]:
    return {fid for fid, _ in _rows(gen, out, zoom)}


@pytest.mark.parametrize("min_zoom", [0, 1])
@pytest.mark.parametrize("buffer, dropped, ids", [(0.0, 2, {0}), (BUFFER, 1, {0, 2})])
def test_meshes_outside_the_bounds_are_counted(tmp_path, min_zoom, buffer, dropped, ids):
    gen = _gen(tmp_path, min_zoom=min_zoom, buffer=buffer)
    assert _add_objs(gen, _objs(tmp_path / "in", ["inside", "outside", "near"])) == [0, 1, 2]
    assert gen.last_dropped_count() == dropped
    assert gen.dropped_count() == dropped
    assert gen.feature_count_val() == 3
    out = tmp_path / "out"
    assert _ids_in_tiles(gen, out) == ids
    if min_zoom == 0:
        # the root tile is not clipped: it keeps a copy of every mesh, also of those in no
        # tile at max_zoom, and that copy does not make them stored
        assert _ids_in_tiles(gen, out, zoom=0) == {0, 1, 2}


@pytest.mark.parametrize("min_zoom", [0, 1])
def test_parquet_meshes_outside_the_bounds_are_counted(tmp_path, min_zoom):
    gen = _gen(tmp_path, min_zoom=min_zoom, buffer=BUFFER)
    table = _mesh_table(tmp_path / "in" / "m.parquet", ["inside", "outside", "near"])
    assert _add_meshes(gen, table) == 3
    assert gen.last_dropped_count() == 1
    assert gen.dropped_count() == 1
    assert gen.feature_count_val() == 3
    # rows take their ids in the order the threads reach them, so the rows are named by tag
    rows = _rows(gen, tmp_path / "out")
    assert {tags["label"] for _, tags in rows} == {"inside", "near"}
    assert len({fid for fid, _ in rows}) == 2


def test_a_mesh_on_the_far_edge_is_stored(tmp_path):
    gen = _gen(tmp_path / "a")
    assert _add_objs(gen, _objs(tmp_path / "in", ["edge", "inside"])) == [0, 1]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 0)
    assert _ids_in_tiles(gen, tmp_path / "a" / "out") == {0, 1}

    gen = _gen(tmp_path / "b")
    assert gen.add_feature(_point(1.0, 1.0, 1.0)) == 0
    assert gen.add_feature(_point(0.0, 0.0, 0.0)) == 1
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 0)
    assert _ids_in_tiles(gen, tmp_path / "b" / "out") == {0, 1}


def test_single_feature_calls_are_counted_and_not_said(tmp_path, capfd):
    gen = _gen(tmp_path)
    seen = []
    assert gen.add_feature(_point(5.0, 0.5, 0.5)) == 0
    seen.append((gen.last_dropped_count(), gen.dropped_count()))
    assert gen.add_obj_file(_obj(tmp_path / "out.obj", MESHES["outside"]), CUBE, {}) == 1
    seen.append((gen.last_dropped_count(), gen.dropped_count()))
    assert gen.add_feature(_point(0.5, 0.5, 0.5)) == 2
    seen.append((gen.last_dropped_count(), gen.dropped_count()))
    assert gen.add_obj_file(_obj(tmp_path / "in.obj", MESHES["inside"]), CUBE, {}) == 3
    seen.append((gen.last_dropped_count(), gen.dropped_count()))
    assert seen == [(1, 1), (1, 2), (0, 2), (0, 2)]
    # one feature at a time: counted, not said (a loop would print a line per feature)
    assert capfd.readouterr().err == ""
    assert gen.feature_count_val() == 4
    assert _ids_in_tiles(gen, tmp_path / "o") == {2, 3}


def test_two_calls_add_up_and_ids_keep_their_places(tmp_path):
    gen = _gen(tmp_path, buffer=BUFFER)
    names = ["inside", "outside", "near"]
    assert _add_objs(gen, _objs(tmp_path / "a", names)) == [0, 1, 2]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    assert _add_objs(gen, _objs(tmp_path / "b", names)) == [3, 4, 5]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 2)
    assert _add_meshes(gen, _mesh_table(tmp_path / "m.parquet", names)) == 3
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 3)
    assert gen.feature_count_val() == 9
    ids = _ids_in_tiles(gen, tmp_path / "out")
    assert ids - {6, 7, 8} == {0, 2, 3, 5}
    assert len(ids) == 9 - 3


def test_the_count_is_exact_over_chunks_batches_and_threads(tmp_path):
    # OBJ files: two of 500,000 triangles, which are clipped at max_zoom in chunks of 50,000
    # on several threads, and forty small ones; the first large file has one triangle inside
    # the bounds, in its last chunk; the second has none
    n = 500_000
    verts = MESHES["outside"] + MESHES["inside"]
    big_in = _obj(tmp_path / "in" / "big_in.obj", verts, "f 1 2 3\n" * (n - 1) + "f 4 5 6\n")
    big_out = _obj(tmp_path / "in" / "big_out.obj", verts, "f 1 2 3\n" * n)
    small = []
    for i in range(40):
        x0 = -60.0 if i % 2 else 5.0 + (i % 8) * 11
        y0 = 5.0 + (i // 8) * 11
        tri = [(x0, y0, 50.0), (x0 + 5, y0, 50.0), (x0, y0 + 5, 55.0)]
        small.append(_obj(tmp_path / "in" / f"s{i}.obj", tri))
    gen = _gen(tmp_path / "objs", min_zoom=MAX_ZOOM)
    assert _add_objs(gen, [big_in, big_out, *small]) == list(range(42))
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1 + 20, 1 + 20)
    stored = {0} | {2 + i for i in range(40) if i % 2 == 0}
    assert _ids_in_tiles(gen, tmp_path / "objs" / "out") == stored

    # Parquet meshes: 1,100 rows read in batches of 1,024 and clipped in parallel; every
    # third mesh is outside
    names = ["outside" if i % 3 == 0 else "inside" for i in range(1100)]
    gen = _gen(tmp_path / "pq")
    assert _add_meshes(gen, _mesh_table(tmp_path / "m.parquet", names, row_group=100)) == 1100
    assert (gen.last_dropped_count(), gen.dropped_count()) == (367, 367)
    assert len(_ids_in_tiles(gen, tmp_path / "pq" / "out")) == 1100 - 367


def _assert_stored_is_returned_minus_dropped(gen, returned: list[int], out: Path) -> None:
    """A batch call stores the ids it returned, less ``last_dropped_count()`` of them."""
    stored = _ids_in_tiles(gen, out)
    assert stored <= set(returned)
    assert len(returned) - gen.last_dropped_count() == len(stored)


def test_a_file_that_cannot_be_read_takes_an_id_and_is_not_counted(tmp_path, capfd):
    # add_obj_files gives every file an id before it reads any. A file that cannot be read
    # is skipped (recorded in errors.jsonl only when the generator has a run folder, which
    # this one has not) and left out of the returned list; it is not counted as dropped
    paths = _objs(tmp_path / "in", ["inside", "outside"])
    missing = str(tmp_path / "in" / "missing.obj")
    gen = _gen(tmp_path)
    returned = _add_objs(gen, [paths[0], missing, paths[1]])
    assert returned == [0, 2]
    assert gen.feature_count_val() == 3
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    # the second number of the line is the number of ids returned
    assert capfd.readouterr().err == f"[ingest] WARNING: 1 of 2 {LINE_TAIL}\n"
    assert _ids_in_tiles(gen, tmp_path / "out") == {0}
    _assert_stored_is_returned_minus_dropped(gen, returned, tmp_path / "out")


def test_a_feature_without_coordinates_is_counted(tmp_path):
    # An OBJ file with vertices inside the bounds and no faces is read and returned, and
    # stores nothing: the clip takes its box from the vertices and gives it a fragment
    # without coordinates, which is not a fragment.
    no_faces = _obj(tmp_path / "in" / "no_faces.obj", MESHES["inside"], faces="")
    inside = _obj(tmp_path / "in" / "inside.obj", MESHES["inside"])
    gen = _gen(tmp_path / "a")
    returned = _add_objs(gen, [no_faces, inside])
    assert returned == [0, 1]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    assert _ids_in_tiles(gen, tmp_path / "a" / "out") == {1}
    _assert_stored_is_returned_minus_dropped(gen, returned, tmp_path / "a" / "out")

    # add_feature with no coordinates and a box inside the bounds: point, line, mesh
    gen = _gen(tmp_path / "b")
    seen = []
    for geom_type in (1, 2, 5):
        empty = {**_point(0.1, 0.1, 0.1), "geometry": [], "geometry_z": [], "type": geom_type}
        assert gen.add_feature(empty) == len(seen)
        seen.append(gen.last_dropped_count())
    assert gen.add_feature(_point(0.5, 0.5, 0.5)) == 3
    assert seen == [1, 1, 1]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 3)
    assert _ids_in_tiles(gen, tmp_path / "b" / "out") == {3}


@pytest.mark.parametrize("min_zoom", [0, 1])
def test_a_coordinate_that_is_not_finite_is_counted(tmp_path, min_zoom):
    gen = _gen(tmp_path / "a", min_zoom=min_zoom)
    assert _add_objs(gen, _objs(tmp_path / "in", ["nan", "inside"])) == [0, 1]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    assert _ids_in_tiles(gen, tmp_path / "a" / "out") == {1}

    gen = _gen(tmp_path / "b", min_zoom=min_zoom)
    for p in [(NAN, 0.5, 0.5), (0.5, 0.5, float("inf")), (0.5, 0.5, 0.5)]:
        gen.add_feature(_point(*p))
    assert gen.dropped_count() == 2
    assert _ids_in_tiles(gen, tmp_path / "b" / "out") == {2}


def test_inside_meshes_are_never_dropped(tmp_path):
    # meshes inside the bounds are simplified at the coarser zooms and may vanish there by
    # design; at max_zoom they are not simplified, so none is dropped at any zoom range
    names = ["inside", "edge"]
    big = [(1.0, 1.0, 1.0), (99.0, 1.0, 1.0), (1.0, 99.0, 99.0)]
    paths = _objs(tmp_path / "in", names) + [_obj(tmp_path / "in" / "big.obj", big)]
    table = _mesh_table(tmp_path / "in" / "m.parquet", names)
    for max_zoom in range(4):
        for min_zoom in range(max_zoom + 1):
            gen = _gen(tmp_path / f"z{min_zoom}-{max_zoom}", min_zoom=min_zoom, max_zoom=max_zoom)
            assert _add_objs(gen, paths) == [0, 1, 2]
            assert gen.last_dropped_count() == 0, (min_zoom, max_zoom)
            assert _add_meshes(gen, table) == 2
            assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 0), (min_zoom, max_zoom)


def test_with_max_zoom_0_nothing_is_dropped(tmp_path):
    # the root tile is the only tile and it is not clipped: every mesh is written to it
    gen = _gen(tmp_path, min_zoom=0, max_zoom=0)
    assert _add_objs(gen, _objs(tmp_path / "in", ["inside", "outside"])) == [0, 1]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 0)
    assert _ids_in_tiles(gen, tmp_path / "out", zoom=0) == {0, 1}


def test_the_line_is_printed_once_per_batch_call(tmp_path, capfd):
    names = ["inside", "outside", "near"]
    gen = _gen(tmp_path / "a", buffer=BUFFER)
    _add_objs(gen, _objs(tmp_path / "in", names))
    assert capfd.readouterr().err == f"[ingest] WARNING: 1 of 3 {LINE_TAIL}\n"

    # a call that dropped nothing says nothing
    _add_objs(gen, _objs(tmp_path / "in2", ["inside", "near"]))
    assert capfd.readouterr().err == ""
    assert gen.last_dropped_count() == 0

    # the Parquet method names the layer (its layer_type)
    _add_meshes(gen, _mesh_table(tmp_path / "m.parquet", names * 2), layer="cells")
    assert capfd.readouterr().err == f"[ingest] WARNING: layer 'cells': 2 of 6 {LINE_TAIL}\n"
    _add_meshes(gen, _mesh_table(tmp_path / "m2.parquet", ["inside"]))
    assert capfd.readouterr().err == ""
    assert gen.dropped_count() == 3


def test_a_failed_call_leaves_the_total_as_it_was(tmp_path):
    exhausted = re.escape("feature ids exhausted: ")
    names = ["inside", "outside", "near"]

    # add_obj_files refused before anything is written: ids exhausted, or tags of another
    # length than the paths
    gen = _gen(tmp_path / "a")
    paths = _objs(tmp_path / "in", names)
    _add_objs(gen, paths)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (2, 2)
    with pytest.raises(ValueError, match="same length"):
        gen.add_obj_files(paths, CUBE, [{}])
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 2)
    _add_objs(gen, paths)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (2, 4)
    gen._set_next_feature_id(LIMIT - 1)
    with pytest.raises(ValueError, match=exhausted):
        _add_objs(gen, paths)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 4)

    # add_parquet_meshes refused part-way: two outside meshes take the last two ids (and are
    # counted inside the call), the third finds none; the call adds nothing
    gen = _gen(tmp_path / "b")
    _add_meshes(gen, _mesh_table(tmp_path / "m.parquet", names))
    assert (gen.last_dropped_count(), gen.dropped_count()) == (2, 2)
    gen._set_next_feature_id(LIMIT - 2)
    with pytest.raises(ValueError, match=exhausted):
        _add_meshes(gen, _mesh_table(tmp_path / "out3.parquet", ["outside"] * 3))
    assert gen.feature_count_val() == LIMIT - 2
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 2)

    # one feature at a time: a feature that fails after its id was taken, and an OBJ file
    # that cannot be read
    gen = _gen(tmp_path / "c")
    gen.add_feature(_point(5.0, 0.5, 0.5))
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    with pytest.raises(TypeError):
        gen.add_feature({**_point(5.0, 0.5, 0.5), "geometry": "not a list"})
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)
    gen.add_obj_file(_obj(tmp_path / "o.obj", MESHES["outside"]), CUBE, {})
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 2)
    with pytest.raises(OSError, match="Cannot open"):
        gen.add_obj_file(str(tmp_path / "missing.obj"), CUBE, {})
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 2)


def test_the_obj_converter_declares_the_stored_count(tmp_path, capfd):
    from mudm_tools.converters.obj import ObjConverter

    config = {
        "temp_dir": str(tmp_path / "t"),
        "max_zoom": MAX_ZOOM,
        "bounds": CUBE,
        "generate_parquet": False,
    }
    _objs(tmp_path / "in1", ["inside", "outside", "near"])
    result = ObjConverter().convert(str(tmp_path / "in1"), str(tmp_path / "o1"), config)
    assert result["feature_count"] == 1
    assert result["dropped_count"] == 2
    out = capfd.readouterr().out
    assert re.search(r"^Ingesting 3 meshes\.\.\. 1 features \(\d+\.\ds\)$", out, re.M)
    assert "\n  2 of 3 features are in no tile at the deepest zoom and are not stored\n" in out

    # without such features the result and the printed lines are as before
    _objs(tmp_path / "in2", ["inside", "edge"])
    result = ObjConverter().convert(str(tmp_path / "in2"), str(tmp_path / "o2"), config)
    assert set(result) == {"total_time", "feature_count", "timings"}
    assert result["feature_count"] == 2
    out = capfd.readouterr().out
    assert re.search(r"^Ingesting 2 meshes\.\.\. 2 features \(\d+\.\ds\)$", out, re.M)
    assert "not stored" not in out
