"""Several ``add_obj_files`` calls on one 3D generator keep every call's features.

The temp fragment files of a call are named by the input's index; the index
continues over the generator's life, so a later call never overwrites the files
of an earlier one. A generator's first call keeps the names ``frag_00000.mjf``,
``frag_00001.mjf`` and so on.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from mudm_tools._rs import StreamingTileGenerator

WORLD = (0.0, 0.0, 0.0, 10.0, 10.0, 10.0)


def _gen(folder: Path) -> StreamingTileGenerator:
    return StreamingTileGenerator(min_zoom=0, max_zoom=1, temp_dir=str(folder / "frag"))


def _objs(folder: Path, names: list[str]) -> list[str]:
    """One tiny triangle per name, each at its own place."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, name in enumerate(names):
        p = folder / f"{name}.obj"
        o = 1 + 0.7 * i
        p.write_text(f"v {o} 1 1\nv {o + 1} 1 1\nv {o} 2 1\nf 1 2 3\n")
        paths.append(str(p))
    return paths


def _tags(names: list[str]) -> list[dict]:
    return [{"n": n} for n in names]


def _parquet_tags(out: Path) -> dict[int, str]:
    """feature_id -> its ``n`` tag, over every Parquet file under ``out``."""
    result: dict[int, str] = {}
    for f in sorted(out.rglob("*.parquet")):
        table = pq.ParquetFile(f).read()
        fids = table.column("feature_id").to_pylist()
        for fid, tags in zip(fids, table.column("tags").to_pylist()):
            result[fid] = dict(tags)["n"]
    return result


def _mesh_table(path: Path, names: list[str]) -> Path:
    positions, indices = [], []
    for i in range(len(names)):
        o = 6.0 + 0.5 * i
        positions.append(struct.pack("<9f", o, 1, 1, o + 1, 1, 1, o, 2, 1))
        indices.append(struct.pack("<3I", 0, 1, 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "positions": pa.array(positions, pa.binary()),
                "indices": pa.array(indices, pa.binary()),
                "name": pa.array(names, pa.string()),
            }
        ),
        path,
    )
    return path


def _feature(i: int, name: str) -> dict:
    """A small TIN with the tag ``n``."""
    x = 1.0 + 0.5 * i
    return {
        "geometry": [x, 1.0, x + 1, 1.0, x, 2.0],
        "geometry_z": [1.0, 1.0, 1.0],
        "ring_lengths": [3],
        "type": 5,
        "tags": {"n": name},
        "minX": x,
        "minY": 1.0,
        "minZ": 1.0,
        "maxX": x + 1,
        "maxY": 2.0,
        "maxZ": 1.0,
    }


def test_two_add_obj_files_calls_keep_both_calls_features(tmp_path):
    gen = _gen(tmp_path)
    a, b = ["a0", "a1"], ["b0", "b1"]
    assert gen.add_obj_files(_objs(tmp_path / "a", a), WORLD, _tags(a)) == [0, 1]
    assert gen.add_obj_files(_objs(tmp_path / "b", b), WORLD, _tags(b)) == [2, 3]

    out = tmp_path / "parquet"
    gen.generate_parquet_native(str(out), WORLD)
    assert _parquet_tags(out) == {0: "a0", 1: "a1", 2: "b0", 3: "b1"}

    # the Neuroglancer legacy output holds one file per feature
    gen2 = _gen(tmp_path / "second")
    assert gen2.add_obj_files(_objs(tmp_path / "a2", a), WORLD, _tags(a)) == [0, 1]
    assert gen2.add_obj_files(_objs(tmp_path / "b2", b), WORLD, _tags(b)) == [2, 3]
    ng = tmp_path / "ng"
    assert gen2.generate_neuroglancer(str(ng), WORLD) == 4
    for fid in range(4):
        assert (ng / str(fid)).stat().st_size > 0, fid


def test_three_calls_of_uneven_size(tmp_path):
    gen = _gen(tmp_path)
    groups = [["a0"], ["b0", "b1", "b2"], ["c0", "c1"]]
    ids = []
    for k, names in enumerate(groups):
        ids.extend(gen.add_obj_files(_objs(tmp_path / f"in{k}", names), WORLD, _tags(names)))
    assert ids == [0, 1, 2, 3, 4, 5]

    out = tmp_path / "parquet"
    gen.generate_parquet_native(str(out), WORLD)
    assert _parquet_tags(out) == {
        0: "a0",
        1: "b0",
        2: "b1",
        3: "b2",
        4: "c0",
        5: "c1",
    }


def test_a_single_call_writes_the_same_fragment_file_names_as_before(tmp_path):
    gen = _gen(tmp_path)
    frag = Path(gen._frag_dir())
    before = {f.name for f in frag.glob("*.mjf")}
    names = ["m0", "m1", "m2"]
    gen.add_obj_files(_objs(tmp_path / "in", names), WORLD, _tags(names))
    added = sorted({f.name for f in frag.glob("*.mjf")} - before)
    assert added == ["frag_00000.mjf", "frag_00001.mjf", "frag_00002.mjf"]


def test_obj_files_after_other_ingest_paths_keep_everything(tmp_path):
    gen = _gen(tmp_path)
    expected = {}

    # add_feature, then add_obj_file, then two add_obj_files calls
    assert gen.add_feature(_feature(0, "f0")) == 0
    expected[0] = "f0"
    obj = _objs(tmp_path / "single", ["s0"])[0]
    assert gen.add_obj_file(obj, WORLD, {"n": "s0"}) == 1
    expected[1] = "s0"
    a, b = ["a0", "a1"], ["b0", "b1"]
    assert gen.add_obj_files(_objs(tmp_path / "a", a), WORLD, _tags(a)) == [2, 3]
    assert gen.add_obj_files(_objs(tmp_path / "b", b), WORLD, _tags(b)) == [4, 5]
    expected.update({2: "a0", 3: "a1", 4: "b0", 5: "b1"})

    # add_parquet_meshes after add_obj_files, then add_obj_files again
    table = _mesh_table(tmp_path / "meshes.parquet", ["p0", "p1"])
    assert (
        gen.add_parquet_meshes(str(table), "positions", "indices", "name", "n", "meshes", WORLD)
        == 2
    )
    expected.update({6: "p0", 7: "p1"})
    c = ["c0", "c1"]
    assert gen.add_obj_files(_objs(tmp_path / "c", c), WORLD, _tags(c)) == [8, 9]
    expected.update({8: "c0", 9: "c1"})

    out = tmp_path / "parquet"
    gen.generate_parquet_native(str(out), WORLD)
    assert _parquet_tags(out) == expected
