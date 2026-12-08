"""Feature ids of the 2D tiler past 2^32.

A generator's ids are unsigned 64-bit integers, capped at 2^53 - 1. The test
hook ``_set_next_feature_id`` starts a generator just below 2^32, so that a
small invented input gets ids on both sides of it: decimation, order and tags
must follow the numeric value with no break at 2^32, and every Parquet writer
writes the column as ``uint64``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d import generate_parquet, generate_pbf, read_parquet, read_pbf

WORLD = (0.0, 0.0, 1000.0, 1000.0)
B = 2**32
LIMIT = 2**53 - 1


def _gen(folder: Path, max_zoom: int) -> StreamingTileGenerator2D:
    return StreamingTileGenerator2D(
        min_zoom=0, max_zoom=max_zoom, buffer=0.0, temp_dir=str(folder / "frag")
    )


def _value(i: int) -> str | None:
    """The property value of point row ``i``: one null, the rest distinct."""
    return None if i == 9 else f"v{i}"


def _points_table(path: Path, n: int) -> Path:
    """``n`` points, each at the centre of its own zoom-4 tile of WORLD."""
    step = WORLD[2] / 16
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "x": pa.array([step / 2 + step * (i % 16) for i in range(n)], pa.float64()),
            "y": pa.array(
                [step / 2 + step * ((i * 5 + i // 16) % 16) for i in range(n)], pa.float64()
            ),
            "name": pa.array([_value(i) for i in range(n)], pa.string()),
        }
    )
    pq.write_table(table, path)
    return path


def _add_points(gen: StreamingTileGenerator2D, path: Path) -> int:
    return gen.add_parquet_points(str(path), "x", "y", "name", "gene", "pts", WORLD, 1.0)


def _point_tags(i: int) -> dict[str, str]:
    value = _value(i)
    return {"layer_type": "pts"} if value is None else {"layer_type": "pts", "gene": value}


def _ids_by_zoom(features: list[dict]) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for f in features:
        seen.setdefault(int(f["zoom"]), set()).add(f["feature_id"])
    return seen


def _assert_feature_id_column_is_uint64(root: Path) -> None:
    files = sorted(root.rglob("*.parquet")) if root.is_dir() else [root]
    assert files
    for f in files:
        assert pq.read_schema(f).field("feature_id").type == pa.uint64(), f


def _square(cx: float, cy: float, r: float = 40.0) -> list[list[list[float]]]:
    return [
        [[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r], [cx - r, cy - r]]
    ]


def _collection(features: list[tuple[list, dict]]) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": c}, "properties": p}
            for c, p in features
        ],
    }


def _centre(k: int) -> tuple[float, float]:
    """The centre of zoom-3 tile ``k`` of WORLD, row by row."""
    step = WORLD[2] / 8
    return (step / 2 + step * (k % 8), step / 2 + step * (k // 8))


def _point_feature(x: float, y: float) -> dict:
    return {"xy": [x, y], "geom_type": 1, "min_x": x, "min_y": y, "max_x": x, "max_y": y}


def test_points_across_the_32_bit_boundary(tmp_path):
    max_zoom = 4
    gen = _gen(tmp_path, max_zoom)
    gen._set_next_feature_id(B - 8)
    n = _add_points(gen, _points_table(tmp_path / "in" / "p.parquet", 16))
    assert n == 16
    assert gen.feature_count_val() == B + 8

    pbf_dir = tmp_path / "pbf"
    parquet_dir = tmp_path / "parquet"
    generate_pbf(gen, pbf_dir, WORLD, layer_name="pts")
    gen.generate_parquet_native_partitioned(str(parquet_dir), WORLD)
    tiles = read_pbf(pbf_dir, WORLD)
    rows = read_parquet(parquet_dir)

    ids = range(B - 8, B + 8)
    for name, features in (("pbf", tiles), ("parquet", rows)):
        by_zoom = _ids_by_zoom(features)
        # every point at the deepest zoom, and the same thinning rule on both
        # sides of 2^32 at every coarser one
        assert by_zoom[max_zoom] == set(ids), name
        for z in range(max_zoom + 1):
            assert by_zoom.get(z, set()) == {f for f in ids if f % 2 ** (max_zoom - z) == 0}, (
                name,
                z,
            )
        # each point carries the value of its own row
        for f in features:
            assert f["tags"] == _point_tags(f["feature_id"] - (B - 8)), (name, f["feature_id"])
    assert _ids_by_zoom(rows)[1] == {B - 8, B}
    _assert_feature_id_column_is_uint64(parquet_dir)


def test_polygons_and_tags_across_the_boundary(tmp_path):
    max_zoom = 3
    gen = _gen(tmp_path, max_zoom)
    gen._set_next_feature_id(B - 2)

    geo = _collection(
        [(_square(*_centre(k)), {"cell_id": f"g{k}", "kind": "geojson"}) for k in range(3)]
    )
    assert gen.add_geojson(json.dumps(geo), WORLD) == [B - 2, B - 1, B]

    cx, cy = _centre(3)
    r = 40.0
    ring = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]
    xy = [v / WORLD[2] for p in ring for v in p]
    feature = {
        "xy": xy,
        "geom_type": 3,
        "ring_lengths": [4],
        "min_x": (cx - r) / WORLD[2],
        "min_y": (cy - r) / WORLD[3],
        "max_x": (cx + r) / WORLD[2],
        "max_y": (cy + r) / WORLD[3],
        "tags": {"cell_id": "f0", "kind": "feature"},
    }
    assert gen.add_feature(feature) == B + 1

    files = []
    for name, ks in (("a", [4, 5]), ("b", [6])):
        path = tmp_path / "in" / f"{name}.geojson"
        path.parent.mkdir(parents=True, exist_ok=True)
        coll = _collection(
            [(_square(*_centre(k)), {"cell_id": f"h{k - 4}", "kind": "file"}) for k in ks]
        )
        path.write_text(json.dumps(coll))
        files.append(str(path))
    assert gen.add_geojson_files(files, WORLD) == [B + 2, B + 3, B + 4]

    cells, xs, ys = [], [], []
    for c, k in enumerate((7, 8)):
        x0, y0 = _centre(k)
        for x, y in ((x0 - r, y0 - r), (x0 + r, y0 - r), (x0 + r, y0 + r), (x0 - r, y0 + r)):
            cells.append(f"c{c}")
            xs.append(x)
            ys.append(y)
    poly_path = tmp_path / "in" / "cells.parquet"
    pq.write_table(pa.table({"cell_id": cells, "vx": xs, "vy": ys}), poly_path)
    assert gen.add_parquet_polygons(str(poly_path), "cell_id", "vx", "vy", "cells", WORLD) == 2
    assert gen.feature_count_val() == B + 7

    attached = gen.attach_tags_by_id(
        "cell_id",
        {"g0": [("extra", "x-g0")], "f0": [("extra", "x-f0")], "c1": [("extra", "x-c1")]},
    )
    assert attached == 3

    expected = {
        B - 2: {"cell_id": "g0", "kind": "geojson", "extra": "x-g0"},
        B - 1: {"cell_id": "g1", "kind": "geojson"},
        B: {"cell_id": "g2", "kind": "geojson"},
        B + 1: {"cell_id": "f0", "kind": "feature", "extra": "x-f0"},
        B + 2: {"cell_id": "h0", "kind": "file"},
        B + 3: {"cell_id": "h1", "kind": "file"},
        B + 4: {"cell_id": "h2", "kind": "file"},
        B + 5: {"layer_type": "cells", "cell_id": "c0"},
        B + 6: {"layer_type": "cells", "cell_id": "c1", "extra": "x-c1"},
    }

    pbf_dir = tmp_path / "pbf"
    parquet_dir = tmp_path / "parquet"
    generate_pbf(gen, pbf_dir, WORLD, layer_name="cells")
    gen.generate_parquet_native_partitioned(str(parquet_dir), WORLD)
    for name, features in (
        ("pbf", read_pbf(pbf_dir, WORLD)),
        ("parquet", read_parquet(parquet_dir)),
    ):
        # polygons are not thinned: every feature at every zoom
        by_zoom = _ids_by_zoom(features)
        assert by_zoom == {z: set(expected) for z in range(max_zoom + 1)}, name
        for f in features:
            assert f["tags"] == expected[f["feature_id"]], (name, f["feature_id"])
    _assert_feature_id_column_is_uint64(parquet_dir)


def test_the_python_parquet_writer_writes_uint64(tmp_path):
    max_zoom = 2
    gen = _gen(tmp_path, max_zoom)
    gen._set_next_feature_id(B - 3)
    assert _add_points(gen, _points_table(tmp_path / "in" / "p.parquet", 6)) == 6
    ids = set(range(B - 3, B + 3))

    single = tmp_path / "single.parquet"
    generate_parquet(gen, single, WORLD)
    _assert_feature_id_column_is_uint64(single)
    table = pq.read_table(single)
    deepest = table.filter(pc.equal(table.column("zoom"), max_zoom))
    assert set(deepest.column("feature_id").to_pylist()) == ids

    parts = tmp_path / "parts"
    generate_parquet(gen, parts, WORLD, partitioned=True)
    _assert_feature_id_column_is_uint64(parts)
    by_zoom = _ids_by_zoom(read_parquet(parts))
    assert by_zoom[max_zoom] == ids
    assert by_zoom[0] == {f for f in ids if f % 4 == 0} == {B}


def test_ids_exhausted_at_the_limit(tmp_path):
    gen = _gen(tmp_path / "a", 2)
    gen._set_next_feature_id(LIMIT - 1)
    message = "feature ids exhausted: 9007199254740990 + 2 exceeds 9007199254740991"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _add_points(gen, _points_table(tmp_path / "in" / "two.parquet", 2))
    # refused before anything was written: the counter is where it was
    assert gen.feature_count_val() == LIMIT - 1

    # one at a time: the last id below the limit is handed out, then none
    gen = _gen(tmp_path / "b", 2)
    gen._set_next_feature_id(LIMIT - 1)
    assert gen.add_feature(_point_feature(0.5, 0.5)) == LIMIT - 1
    with pytest.raises(ValueError, match=r"feature ids exhausted: .* exceeds 9007199254740991"):
        gen.add_feature(_point_feature(0.25, 0.25))
    assert gen.feature_count_val() == LIMIT


def test_the_hook_refuses_to_go_back_or_past_the_limit(tmp_path):
    gen = _gen(tmp_path, 2)
    gen._set_next_feature_id(10)
    assert gen.feature_count_val() == 10
    assert gen.add_feature(_point_feature(0.5, 0.5)) == 10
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


def test_ids_below_the_boundary_are_unchanged(tmp_path):
    max_zoom = 4
    gen = _gen(tmp_path, max_zoom)
    assert _add_points(gen, _points_table(tmp_path / "in" / "p.parquet", 16)) == 16
    parquet_dir = tmp_path / "parquet"
    gen.generate_parquet_native_partitioned(str(parquet_dir), WORLD)
    rows = read_parquet(parquet_dir)
    by_zoom = _ids_by_zoom(rows)
    for z in range(max_zoom + 1):
        assert by_zoom.get(z, set()) == {f for f in range(16) if f % 2 ** (max_zoom - z) == 0}
    for f in rows:
        assert f["tags"] == _point_tags(f["feature_id"])
    _assert_feature_id_column_is_uint64(parquet_dir)

    geo = _collection([(_square(*_centre(k)), {"cell_id": f"g{k}"}) for k in range(3)])
    assert _gen(tmp_path / "geo", 2).add_geojson(json.dumps(geo), WORLD) == [0, 1, 2]
