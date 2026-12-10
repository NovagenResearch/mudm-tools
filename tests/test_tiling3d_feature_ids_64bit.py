"""Feature ids of the 3D tiler past 2^32.

A generator's ids are unsigned 64-bit integers, capped at 2^53 - 1. The test
hook ``_set_next_feature_id`` starts a generator just below 2^32, so that a
small invented input gets ids on both sides of it: every output that names a
feature or looks up its tags by id must use the whole id, every Parquet writer
writes the column as ``uint64``, and every ingest path raises at the limit.
"""

from __future__ import annotations

import json
import random
import re
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator
from mudm_tools.tiling3d.parquet_writer import (
    _generate_parquet_partitioned_streaming,
    _parquet_schema,
    _parquet_schema_no_zoom,
    generate_parquet,
)
from mudm_tools.tiling3d.reader3d import decode_tile
from test_ng_sharded import _decode_sharded

WORLD = (0.0, 0.0, 0.0, 100.0, 200.0, 300.0)
OBJ_BOUNDS = (0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
B = 2**32
LIMIT = 2**53 - 1
IDS = [B - 2, B - 1, B, B + 1]
EXHAUSTED = r"feature ids exhausted: .* exceeds 9007199254740991"


def _gen(folder: Path, max_zoom: int = 2) -> StreamingTileGenerator:
    return StreamingTileGenerator(min_zoom=0, max_zoom=max_zoom, temp_dir=str(folder / "frag"))


def _tags(i: int) -> dict:
    return {"name": f"cell_{i}", "rank": i}


def _tin(i: int) -> dict:
    """A small TIN mesh in [0,1]^3, different for every ``i``."""
    rng = random.Random(100 + i)
    xy, z, ring_lengths = [], [], []
    for _ in range(12 + i):
        cx, cy, cz = (rng.uniform(0.15, 0.85) for _ in range(3))
        d = 0.05
        xy.extend([cx - d, cy - d, cx + d, cy - d, cx, cy + d])
        z.extend([cz - d, cz + d, cz])
        ring_lengths.append(3)
    n = len(z)
    return {
        "geometry": xy,
        "geometry_z": z,
        "ring_lengths": ring_lengths,
        "type": 5,
        "tags": _tags(i),
        "minX": min(xy[k * 2] for k in range(n)),
        "minY": min(xy[k * 2 + 1] for k in range(n)),
        "minZ": min(z),
        "maxX": max(xy[k * 2] for k in range(n)),
        "maxY": max(xy[k * 2 + 1] for k in range(n)),
        "maxZ": max(z),
    }


def _point(x: float, y: float, z: float) -> dict:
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


def _built(folder: Path, start: int = IDS[0], n: int = 4) -> StreamingTileGenerator:
    """A generator that holds ``n`` meshes with the ids ``start .. start + n - 1``."""
    gen = _gen(folder)
    gen._set_next_feature_id(start)
    assert [gen.add_feature(_tin(i)) for i in range(n)] == list(range(start, start + n))
    assert gen.feature_count_val() == start + n
    return gen


def _parquet_rows(root: Path) -> list[tuple[int, dict]]:
    """``(feature_id, tags)`` of every row of every Parquet file under ``root``.

    Every file holds ``feature_id`` as ``uint64``, and inside a file the rows
    of one tile come in ascending id order.
    """
    files = sorted(root.rglob("*.parquet")) if root.is_dir() else [root]
    assert files
    rows = []
    for f in files:
        table = pq.ParquetFile(f).read()
        assert table.schema.field("feature_id").type == pa.uint64(), f
        key = [c for c in ("zoom", "tile_x", "tile_y", "tile_d") if c in table.column_names]
        tiles = zip(*(table.column(c).to_pylist() for c in key))
        fids = table.column("feature_id").to_pylist()
        last: dict = {}
        for tile, fid in zip(tiles, fids):
            assert fid >= last.get(tile, 0), (f, tile, fid)
            last[tile] = fid
        rows.extend(zip(fids, (dict(t) for t in table.column("tags").to_pylist())))
    return rows


def _assert_parquet_holds(root: Path, ids: list[int]) -> None:
    rows = _parquet_rows(root)
    assert {fid for fid, _ in rows} == set(ids), root
    for fid, tags in rows:
        i = ids.index(fid)
        assert tags == {"name": f"cell_{i}", "rank": str(i)}, (root, fid)


def _ng_geometry(out: Path) -> dict[str, tuple[bytes, bytes]]:
    """id -> (manifest, fragment data) of a loose multilod folder."""
    return {
        p.stem: (p.read_bytes(), (out / p.stem).read_bytes()) for p in sorted(out.glob("*.index"))
    }


def _segment_properties(out: Path) -> dict:
    return json.loads((out / "segment_properties" / "info").read_text())["inline"]


def _assert_segment_properties(out: Path, ids: list[int]) -> None:
    inline = _segment_properties(out)
    assert inline["ids"] == [str(f) for f in ids], out
    names = next(p for p in inline["properties"] if p["id"] == "name")
    assert names["values"] == [f"cell_{i}" for i in range(len(ids))], out


def _obj_files(folder: Path, n: int) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = folder / f"m{i}.obj"
        o = 1 + 2 * i
        p.write_text(f"v {o} 1 1\nv {o + 1} 1 1\nv {o} 2 1\nf 1 2 3\n")
        paths.append(str(p))
    return paths


def _mesh_table(path: Path, n: int) -> Path:
    positions, indices = [], []
    for i in range(n):
        o = 1.0 + 2.0 * i
        positions.append(struct.pack("<9f", o, 1, 1, o + 1, 1, 1, o, 2, 1))
        indices.append(struct.pack("<3I", 0, 1, 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "positions": pa.array(positions, pa.binary()),
                "indices": pa.array(indices, pa.binary()),
                "name": pa.array([f"mesh_{i}" for i in range(n)], pa.string()),
            }
        ),
        path,
    )
    return path


def _add_meshes(gen: StreamingTileGenerator, path: Path) -> int:
    return gen.add_parquet_meshes(
        str(path), "positions", "indices", "name", "label", "meshes", OBJ_BOUNDS
    )


def test_features_across_the_32_bit_boundary(tmp_path):
    # Parquet: the Rust writers (whole and partitioned) and the Python writer,
    # single file, and partitioned from the Rust Arrow batches and from the
    # dict batches
    gen = _built(tmp_path / "native")
    gen.generate_parquet_native(str(tmp_path / "native" / "out"), WORLD)
    _assert_parquet_holds(tmp_path / "native" / "out", IDS)

    gen = _built(tmp_path / "parts")
    gen.generate_parquet_native_partitioned(str(tmp_path / "parts" / "out"), WORLD)
    _assert_parquet_holds(tmp_path / "parts" / "out", IDS)

    gen = _built(tmp_path / "py")
    generate_parquet(gen, tmp_path / "py" / "out.parquet", WORLD)
    _assert_parquet_holds(tmp_path / "py" / "out.parquet", IDS)

    for name, parallel in (("arrow", True), ("dict", False)):
        gen = _built(tmp_path / name)
        _generate_parquet_partitioned_streaming(
            gen, tmp_path / name / "out", WORLD, parallel=parallel
        )
        _assert_parquet_holds(tmp_path / name / "out", IDS)

    # tiles: each feature carries its own tags
    gen = _built(tmp_path / "pbf3")
    out = tmp_path / "pbf3" / "out"
    gen.generate_pbf3(str(out))
    top = decode_tile((out / "0" / "0" / "0" / "0.pbf3").read_bytes())
    assert sorted(f["tags"]["rank"] for f in top[0]["features"]) == [0, 1, 2, 3]
    for f in top[0]["features"]:
        assert f["tags"] == _tags(f["tags"]["rank"])

    # Neuroglancer legacy: one file and one manifest per id
    gen = _built(tmp_path / "legacy")
    out = tmp_path / "legacy" / "out"
    assert gen.generate_neuroglancer(str(out), WORLD) == 4
    for fid in IDS:
        assert (out / str(fid)).stat().st_size > 0
        assert (out / f"{fid}:0").read_text() == f'{{"fragments":["{fid}"]}}'
    _assert_segment_properties(out, IDS)
    # the same four meshes with the ids 0 to 3 give the same bytes in each file
    plain = _built(tmp_path / "legacy_plain", 0)
    plain_out = tmp_path / "legacy_plain" / "out"
    assert plain.generate_neuroglancer(str(plain_out), WORLD) == 4
    for k, fid in enumerate(IDS):
        assert (out / str(fid)).read_bytes() == (plain_out / str(k)).read_bytes(), fid

    # Neuroglancer multilod, loose
    gen = _built(tmp_path / "multilod")
    loose_out = tmp_path / "multilod" / "out"
    assert gen.generate_neuroglancer_multilod(str(loose_out), WORLD) == 4
    loose = _ng_geometry(loose_out)
    assert set(loose) == {str(f) for f in IDS}
    assert (loose_out / "4294967296").exists() and (loose_out / "4294967296.index").exists()
    _assert_segment_properties(loose_out, IDS)

    # Neuroglancer multilod, sharded: each segment is found by its 64-bit key
    gen = _built(tmp_path / "sharded")
    out = tmp_path / "sharded" / "out"
    gen.generate_neuroglancer_multilod(str(out), WORLD, sharded=True, minishard_bits=3)
    assert not list(out.glob("*.index"))
    sharded = _decode_sharded(out)
    assert sharded["4294967296"] == loose["4294967296"]
    assert sharded == loose
    _assert_segment_properties(out, IDS)

    # feature pbf3: one file per id, and the manifest keyed by the id
    gen = _built(tmp_path / "feature")
    out = tmp_path / "feature" / "out"
    assert gen.generate_feature_pbf3(str(out), WORLD) == 4
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["features"]) == {str(f) for f in IDS}
    for i, fid in enumerate(IDS):
        assert (out / f"{fid}.pbf3").stat().st_size > 0
        assert manifest["features"][str(fid)]["tags"] == _tags(i)
    assert (out / "4294967296.pbf3").exists()
    # the same four meshes with the ids 0 to 3 give the same bytes in each file
    plain = _built(tmp_path / "feature_plain", 0)
    plain_out = tmp_path / "feature_plain" / "out"
    assert plain.generate_feature_pbf3(str(plain_out), WORLD) == 4
    for k, fid in enumerate(IDS):
        assert (out / f"{fid}.pbf3").read_bytes() == (plain_out / f"{k}.pbf3").read_bytes(), fid


def test_the_rust_arrow_batch_has_the_python_schema(tmp_path):
    # the Python partitioned writer passes its own schema to from_batches, so
    # the Rust-built batch must equal it field for field
    gen = _built(tmp_path)
    gen._init_parquet_stream()
    try:
        batch = gen._next_parquet_batch_arrow(50_000, WORLD, 2_000_000_000)
    finally:
        gen._close_parquet_stream()
    assert batch.schema.field("feature_id").type == pa.uint64()
    assert batch.schema.equals(_parquet_schema())
    assert batch.drop_columns(["zoom"]).schema.equals(_parquet_schema_no_zoom())
    assert set(batch.column("feature_id").to_pylist()) == set(IDS)


def test_bucketed_neuroglancer_equals_whole_above_the_boundary(tmp_path):
    start, n = B - 4, 8
    ids = list(range(start, start + n))

    def run(name: str, ceiling: int):
        gen = _built(tmp_path / name, start, n)
        gen._set_max_memory(ceiling)
        out = tmp_path / name / "ng"
        count = gen.generate_neuroglancer_multilod(str(out), WORLD)
        info = (out / "segment_properties" / "info").read_text()
        return count, gen._get_ng_bucket_count(), _ng_geometry(out), info

    whole = run("whole", 1 << 40)
    bucketed = run("bucketed", 1)
    assert whole[1] == 1
    assert bucketed[1] > 1
    assert whole[0] == bucketed[0] == n
    assert set(whole[2]) == {str(f) for f in ids}
    # more than one bucket gives the same bytes as one
    assert bucketed[2] == whole[2]
    assert bucketed[3] == whole[3]


def test_3d_ids_exhausted_at_the_limit(tmp_path):
    # one at a time: the last id below the limit is handed out, then none
    gen = _gen(tmp_path / "feature")
    gen._set_next_feature_id(LIMIT - 1)
    assert gen.add_feature(_point(0.5, 0.5, 0.5)) == LIMIT - 1
    with pytest.raises(ValueError, match=EXHAUSTED):
        gen.add_feature(_point(0.25, 0.25, 0.25))
    assert gen.feature_count_val() == LIMIT

    # a batch of OBJ files is refused whole, before anything is written
    gen = _gen(tmp_path / "objs")
    gen._set_next_feature_id(LIMIT - 1)
    message = "feature ids exhausted: 9007199254740990 + 2 exceeds 9007199254740991"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        gen.add_obj_files(_obj_files(tmp_path / "in2", 2), OBJ_BOUNDS, [{}, {}])
    assert gen.feature_count_val() == LIMIT - 1
    assert gen.add_obj_files(_obj_files(tmp_path / "in1", 1), OBJ_BOUNDS, [{}]) == [LIMIT - 1]
    assert gen.feature_count_val() == LIMIT

    # a single OBJ file at the limit
    gen = _gen(tmp_path / "obj")
    gen._set_next_feature_id(LIMIT)
    with pytest.raises(ValueError, match=EXHAUSTED):
        gen.add_obj_file(_obj_files(tmp_path / "in1", 1)[0], OBJ_BOUNDS, {})
    assert gen.feature_count_val() == LIMIT


def test_3d_parquet_meshes_exhausted_at_the_limit(tmp_path):
    gen = _gen(tmp_path / "g")
    gen._set_next_feature_id(LIMIT - 1)
    frag = Path(gen._frag_dir())
    before = sorted(f.name for f in frag.glob("*.mjf"))
    with pytest.raises(ValueError, match=EXHAUSTED):
        _add_meshes(gen, _mesh_table(tmp_path / "in" / "two.parquet", 2))
    # a failed call leaves the generator as it was: no id was used up and no
    # shard of the call stays on disk
    assert gen.feature_count_val() == LIMIT - 1
    assert sorted(f.name for f in frag.glob("*.mjf")) == before

    assert _add_meshes(gen, _mesh_table(tmp_path / "in" / "one.parquet", 1)) == 1
    assert gen.feature_count_val() == LIMIT
    out = tmp_path / "out"
    gen.generate_parquet_native(str(out), OBJ_BOUNDS)
    rows = _parquet_rows(out)
    # as many rows as one good call gives on a fresh generator: none from the failed call
    ref = _gen(tmp_path / "ref")
    assert _add_meshes(ref, _mesh_table(tmp_path / "in" / "ref.parquet", 1)) == 1
    ref.generate_parquet_native(str(tmp_path / "ref_out"), OBJ_BOUNDS)
    assert len(rows) == len(_parquet_rows(tmp_path / "ref_out")) >= 1
    assert {fid for fid, _ in rows} == {LIMIT - 1}
    assert {tags["label"] for _, tags in rows} == {"mesh_0"}


def test_the_3d_hook_refuses_to_go_back_or_past_the_limit(tmp_path):
    gen = _gen(tmp_path)
    gen._set_next_feature_id(10)
    assert gen.feature_count_val() == 10
    assert gen.add_feature(_point(0.5, 0.5, 0.5)) == 10
    with pytest.raises(ValueError, match="^next feature id 10 is below the counter 11$"):
        gen._set_next_feature_id(10)
    with pytest.raises(
        ValueError, match="^next feature id 9007199254740992 exceeds 9007199254740991$"
    ):
        gen._set_next_feature_id(2**53)
    assert gen.feature_count_val() == 11
    gen._set_next_feature_id(11)  # the counter itself is no step back
    gen._set_next_feature_id(LIMIT)
    assert gen.feature_count_val() == LIMIT


def test_3d_ids_below_the_boundary_are_unchanged(tmp_path):
    gen = _gen(tmp_path / "a")
    assert [gen.add_feature(_tin(i)) for i in range(4)] == [0, 1, 2, 3]
    gen.generate_parquet_native(str(tmp_path / "a" / "out"), WORLD)
    _assert_parquet_holds(tmp_path / "a" / "out", [0, 1, 2, 3])

    gen = _gen(tmp_path / "b")
    assert [gen.add_feature(_tin(i)) for i in range(4)] == [0, 1, 2, 3]
    generate_parquet(gen, tmp_path / "b" / "out.parquet", WORLD)
    _assert_parquet_holds(tmp_path / "b" / "out.parquet", [0, 1, 2, 3])

    gen = _gen(tmp_path / "c")
    assert gen.add_obj_files(_obj_files(tmp_path / "in", 2), OBJ_BOUNDS, [{}, {}]) == [0, 1]
    assert _add_meshes(gen, _mesh_table(tmp_path / "in" / "m.parquet", 3)) == 3
    assert gen.feature_count_val() == 5
