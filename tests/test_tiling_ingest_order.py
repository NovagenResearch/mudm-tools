"""Ingest calls of the 2D and the 3D tiler in any order (invented data).

A batch ingest call (2D ``add_geojson_files``, ``add_parquet_points`` and
``add_parquet_polygons``; 3D ``add_obj_files`` and ``add_parquet_meshes``) closes the
generator's single-feature writer, and the next single-feature call (``add_feature``, 2D
``add_geojson``, 3D ``add_obj_file``) opens a new one on a new fragment file. So the ingest
methods may be called in any order before the first generate call. After a generate call a
single-feature call raises before it takes an id. A failed ``add_obj_files`` call leaves the
generator as it was. A generator that does not mix the two kinds of call writes the fragment
files it always wrote.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator, StreamingTileGenerator2D
from mudm_tools.tiling2d import generate_pbf, read_pbf

LIMIT = 2**53 - 1
REFUSED = r"^Cannot add features after generate$"

# ---------------------------------------------------------------------------
# 2D
# ---------------------------------------------------------------------------

WORLD2 = (0.0, 0.0, 1024.0, 1024.0)
ZOOM2 = 2


def _gen2(folder: Path) -> StreamingTileGenerator2D:
    return StreamingTileGenerator2D(min_zoom=0, max_zoom=ZOOM2, temp_dir=str(folder / "frag"))


def _square(k: int) -> list[tuple[float, float]]:
    """A small square, the k-th of 360 places (k is taken modulo 360), inside one zoom-2 tile
    of WORLD2."""
    k %= 360
    x, y = 10.0 + 12.0 * (k % 18), 10.0 + 12.0 * (k // 18)
    return [(x, y), (x + 5, y), (x + 5, y + 5), (x, y + 5)]


def _away(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The same shape far outside WORLD2 (to the left of it)."""
    return [(x - 900.0, y) for x, y in ring]


def _collection(names: list[str], start: int, outside: frozenset = frozenset()) -> dict:
    """GeoJSON polygons, the i-th at place ``start + i`` (far outside WORLD2 when its name is
    in ``outside``) and tagged ``n``."""
    features = []
    for i, n in enumerate(names):
        ring = _away(_square(start + i)) if n in outside else _square(start + i)
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[list(p) for p in ring + ring[:1]]],
                },
                "properties": {"n": n},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _feature2(gen, name: str, outside: bool = False) -> tuple[list[int], list[dict]]:
    """``add_feature`` with a square at the next place (or far outside WORLD2)."""
    ring = _square(gen.feature_count_val())
    if outside:
        ring = _away(ring)
    xy = [v / WORLD2[2] for p in ring for v in p]
    xs, ys = xy[0::2], xy[1::2]
    feat = {
        "xy": xy,
        "geom_type": 3,
        "ring_lengths": [len(ring)],
        "tags": {"n": name},
        "min_x": min(xs),
        "min_y": min(ys),
        "max_x": max(xs),
        "max_y": max(ys),
    }
    return [gen.add_feature(feat)], [{"n": name}]


def _geojson(
    gen, names: list[str], outside: frozenset = frozenset()
) -> tuple[list[int], list[dict]]:
    text = json.dumps(_collection(names, gen.feature_count_val(), outside))
    return gen.add_geojson(text, WORLD2), [{"n": n} for n in names]


def _geojson_files(
    gen, folder: Path, names: list[str], outside: frozenset = frozenset()
) -> tuple[list[int], list[dict]]:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{names[0]}.geojson"
    f.write_text(json.dumps(_collection(names, gen.feature_count_val(), outside)))
    return gen.add_geojson_files([str(f)], WORLD2), [{"n": n} for n in names]


def _parquet_points(
    gen, folder: Path, names: list[str], outside: frozenset = frozenset()
) -> tuple[list[int], list[dict]]:
    folder.mkdir(parents=True, exist_ok=True)
    base = gen.feature_count_val()
    places = []
    for i, n in enumerate(names):
        ring = _away(_square(base + i)) if n in outside else _square(base + i)
        places.append(ring[0])
    f = folder / f"{names[0]}.parquet"
    xs, ys = [x for x, _ in places], [y for _, y in places]
    pq.write_table(pa.table({"x": xs, "y": ys, "name": names}), f)
    count = gen.add_parquet_points(str(f), "x", "y", "name", "n", "pts", WORLD2, 1.0)
    return list(range(base, base + count)), [{"layer_type": "pts", "n": n} for n in names]


def _parquet_polygons(
    gen, folder: Path, names: list[str], outside: frozenset = frozenset()
) -> tuple[list[int], list[dict]]:
    folder.mkdir(parents=True, exist_ok=True)
    base = gen.feature_count_val()
    cells, xs, ys = [], [], []
    for i, n in enumerate(names):
        for x, y in _away(_square(base + i)) if n in outside else _square(base + i):
            cells.append(n)
            xs.append(x)
            ys.append(y)
    f = folder / f"{names[0]}.parquet"
    pq.write_table(pa.table({"cell_id": cells, "vx": xs, "vy": ys}), f)
    count = gen.add_parquet_polygons(str(f), "cell_id", "vx", "vy", "cells", WORLD2)
    return list(range(base, base + count)), [{"layer_type": "cells", "cell_id": n} for n in names]


BATCH2 = {
    "add_geojson_files": _geojson_files,
    "add_parquet_points": _parquet_points,
    "add_parquet_polygons": _parquet_polygons,
}


def _tiles2(gen, out: Path) -> dict[int, dict]:
    """feature id -> tags of every feature in the tiles of the deepest zoom."""
    generate_pbf(gen, str(out), WORLD2, layer_name="layer")
    return {f["feature_id"]: f["tags"] for f in read_pbf(str(out), WORLD2, zoom=ZOOM2)}


def _rows2(gen, out: Path) -> dict[int, dict]:
    """feature id -> tags of every Parquet row of the deepest zoom."""
    gen.generate_parquet_native(str(out), WORLD2, True, "zstd")
    rows = {}
    for f in sorted((out / f"zoom={ZOOM2}").rglob("*.parquet")):
        table = pq.read_table(f)
        for fid, tags in zip(
            table.column("feature_id").to_pylist(), table.column("tags").to_pylist()
        ):
            rows[fid] = dict(tags)
    return rows


@pytest.mark.parametrize("batch", sorted(BATCH2))
def test_single_feature_calls_work_after_each_batch_call(tmp_path, batch):
    gen = _gen2(tmp_path)
    add_batch = BATCH2[batch]
    calls = [_feature2(gen, "f0")]
    calls.append(add_batch(gen, tmp_path / "in", ["a0", "a1"]))
    calls.append(_feature2(gen, "f1"))
    calls.append(_geojson(gen, ["g0", "g1"]))
    calls.append(add_batch(gen, tmp_path / "in", ["b0", "b1"]))
    calls.append(_feature2(gen, "f2"))
    calls.append(_geojson(gen, ["h0"]))

    ids = [i for call_ids, _ in calls for i in call_ids]
    assert ids == list(range(10))  # consecutive, in call order
    assert gen.feature_count_val() == 10
    expected = {i: tags for call_ids, call_tags in calls for i, tags in zip(call_ids, call_tags)}
    assert _tiles2(gen, tmp_path / "pbf") == expected
    assert _rows2(gen, tmp_path / "pq") == expected


@pytest.mark.parametrize("batch", sorted(BATCH2))
def test_dropped_features_are_counted_through_a_reopened_writer(tmp_path, batch):
    # A batch call that drops two features, a single-feature call outside the bounds and one
    # inside (on the writer the batch call closed and the first of them opened again), then
    # the batch call again, dropping one.
    gen = _gen2(tmp_path)
    add_batch = BATCH2[batch]
    folder = tmp_path / "in"
    steps = [
        (lambda: add_batch(gen, folder, ["a0", "a1", "a2"], frozenset({"a0", "a2"})), [1, 0, 1]),
        (lambda: _feature2(gen, "f0", outside=True), [1]),
        (lambda: _geojson(gen, ["g0"]), [0]),
        (lambda: add_batch(gen, folder, ["b0", "b1"], frozenset({"b1"})), [0, 1]),
    ]
    counts, returned, stored = [], [], {}
    for step, dropped in steps:
        ids, tags = step()
        counts.append((gen.last_dropped_count(), gen.dropped_count()))
        returned += ids
        stored.update({i: t for i, t, out in zip(ids, tags, dropped) if not out})
    # each call's own number, and the running total
    assert counts == [(2, 2), (1, 3), (0, 3), (1, 4)]
    assert returned == list(range(7))
    # the deepest zoom holds exactly the returned ids less the dropped ones
    assert _rows2(gen, tmp_path / "pq") == stored


def _generate2(gen, name: str, out: Path) -> None:
    calls = {
        "generate_pbf": lambda: generate_pbf(gen, str(out), WORLD2),
        "generate_parquet_native": lambda: gen.generate_parquet_native(str(out), WORLD2),
        "generate_parquet_native_partitioned": lambda: gen.generate_parquet_native_partitioned(
            str(out), WORLD2
        ),
        "generate_all": lambda: gen.generate_all(str(out / "pbf"), str(out / "pq"), WORLD2),
        "_collect_parquet_data": lambda: gen._collect_parquet_data(WORLD2),
        "_init_parquet_stream": lambda: gen._init_parquet_stream(),
    }
    calls[name]()


GENERATE2 = [
    "generate_pbf",
    "generate_parquet_native",
    "generate_parquet_native_partitioned",
    "generate_all",
    "_collect_parquet_data",
    "_init_parquet_stream",
]


def _refusal_run2(folder: Path, generate: str, refuse: bool) -> dict[int, dict]:
    """Ingest, generate, (refused calls), a batch call, and the Parquet rows after it."""
    gen = _gen2(folder)
    _feature2(gen, "f0")
    _geojson(gen, ["g0"])
    _feature2(gen, "out", outside=True)  # dropped: in no tile
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    _generate2(gen, generate, folder / "first")
    if refuse:
        count, registry = gen.feature_count_val(), gen._registry_len()
        with pytest.raises(RuntimeError, match=REFUSED):
            _feature2(gen, "x0", outside=True)
        with pytest.raises(RuntimeError, match=REFUSED):
            _geojson(gen, ["x1"])
        assert gen.feature_count_val() == count
        assert gen._registry_len() == registry
        assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)
    # a batch call is still taken after a generate call, as before
    assert _parquet_polygons(gen, folder / "in", ["p0"])[0] == [3]
    return _rows2(gen, folder / "second")


@pytest.mark.parametrize("generate", GENERATE2)
def test_a_refused_single_feature_call_changes_nothing(tmp_path, generate):
    refused = _refusal_run2(tmp_path / "a", generate, refuse=True)
    assert refused == _refusal_run2(tmp_path / "b", generate, refuse=False)
    assert refused == {0: {"n": "f0"}, 1: {"n": "g0"}, 3: {"layer_type": "cells", "cell_id": "p0"}}


def test_an_unusable_generator_refuses_before_it_takes_an_id(tmp_path):
    # a call that fails after it wrote fragments makes the generator unusable: the first
    # batch of 1,024 points fits below the limit on ids, the second does not
    gen = _gen2(tmp_path)
    _feature2(gen, "out", outside=True)  # dropped: in no tile
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    gen._set_next_feature_id(LIMIT - 1024 - 2)
    many = tmp_path / "many.parquet"
    pq.write_table(pa.table({"x": [10.0] * 1030, "y": [10.0] * 1030}), many, row_group_size=1024)
    with pytest.raises(ValueError, match="feature ids exhausted"):
        gen.add_parquet_points(str(many), "x", "y", "name", "n", "pts", WORLD2, 1.0)
    # the failed call counts nothing and leaves its own number at 0
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)
    count, registry = gen.feature_count_val(), gen._registry_len()
    with pytest.raises(RuntimeError, match="unusable after a failed ingest"):
        _feature2(gen, "x0", outside=True)
    with pytest.raises(RuntimeError, match="unusable after a failed ingest"):
        _geojson(gen, ["x1"], frozenset({"x1"}))
    assert (gen.feature_count_val(), gen._registry_len()) == (count, registry)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)


# ---------------------------------------------------------------------------
# 3D
# ---------------------------------------------------------------------------

WORLD3 = (0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
ZOOM3 = 1


def _gen3(folder: Path) -> StreamingTileGenerator:
    return StreamingTileGenerator(min_zoom=0, max_zoom=ZOOM3, temp_dir=str(folder / "frag"))


def _triangle(k: int) -> list[tuple[float, float, float]]:
    """A small triangle, the k-th of 200 places (k is taken modulo 200), inside WORLD3."""
    k %= 200
    x, y = 0.2 + 0.45 * (k % 20), 1.0 + 0.45 * (k // 20)
    return [(x, y, 1.0), (x + 0.3, y, 1.0), (x, y + 0.3, 1.2)]


def _away3(tri: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """The same triangle far outside WORLD3 (beyond its x = 0 face)."""
    return [(x - 50.0, y, z) for x, y, z in tri]


def _place3(k: int, outside: bool) -> list[tuple[float, float, float]]:
    return _away3(_triangle(k)) if outside else _triangle(k)


def _obj3(folder: Path, name: str, k: int, outside: bool = False) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.obj"
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in _place3(k, outside)) + "f 1 2 3\n")
    return str(path)


def _feature3(gen, name: str, outside: bool = False) -> tuple[list[int], list[dict]]:
    """``add_feature`` with a triangle (TIN) at the next place, in the [0, 1] cube (or far
    outside it)."""
    tri = [(x / 10, y / 10, z / 10) for x, y, z in _place3(gen.feature_count_val(), outside)]
    ring = tri + tri[:1]
    xs, ys, zs = [p[0] for p in tri], [p[1] for p in tri], [p[2] for p in tri]
    feat = {
        "geometry": [v for p in ring for v in p[:2]],
        "geometry_z": [p[2] for p in ring],
        "ring_lengths": [len(ring)],
        "type": 5,
        "tags": {"n": name},
        "minX": min(xs),
        "minY": min(ys),
        "minZ": min(zs),
        "maxX": max(xs),
        "maxY": max(ys),
        "maxZ": max(zs),
    }
    return [gen.add_feature(feat)], [{"n": name}]


def _obj_file(gen, folder: Path, name: str, outside: bool = False) -> tuple[list[int], list[dict]]:
    path = _obj3(folder, name, gen.feature_count_val(), outside)
    return [gen.add_obj_file(path, WORLD3, {"n": name})], [{"n": name}]


def _obj_files(
    gen, folder: Path, names: list[str], outside: frozenset = frozenset()
) -> tuple[list[int], list[dict]]:
    base = gen.feature_count_val()
    paths = [_obj3(folder, n, base + i, n in outside) for i, n in enumerate(names)]
    return gen.add_obj_files(paths, WORLD3, [{"n": n} for n in names]), [{"n": n} for n in names]


def _parquet_meshes(
    gen, folder: Path, names: list[str], outside: frozenset = frozenset()
) -> tuple[list[int], list[dict]]:
    folder.mkdir(parents=True, exist_ok=True)
    base = gen.feature_count_val()
    positions = [
        struct.pack("<9f", *(c for v in _place3(base + i, n in outside) for c in v))
        for i, n in enumerate(names)
    ]
    f = folder / f"{names[0]}.parquet"
    table = pa.table(
        {
            "positions": pa.array(positions, pa.binary()),
            "indices": pa.array([struct.pack("<3I", 0, 1, 2)] * len(names), pa.binary()),
            "name": pa.array(names, pa.string()),
        }
    )
    pq.write_table(table, f)
    count = gen.add_parquet_meshes(str(f), "positions", "indices", "name", "n", "meshes", WORLD3)
    return list(range(base, base + count)), [{"layer_type": "meshes", "n": n} for n in names]


BATCH3 = {"add_obj_files": _obj_files, "add_parquet_meshes": _parquet_meshes}


def _rows3(gen, out: Path) -> dict[int, dict]:
    """feature id -> tags of every Parquet row of the deepest zoom."""
    gen.generate_parquet_native(str(out), WORLD3)
    rows = {}
    for f in sorted((out / f"zoom={ZOOM3}").rglob("*.parquet")):
        table = pq.read_table(f)
        for fid, tags in zip(
            table.column("feature_id").to_pylist(), table.column("tags").to_pylist()
        ):
            rows[fid] = dict(tags)
    return rows


def _key(tags: dict) -> str:
    return json.dumps(tags, sort_keys=True)


@pytest.mark.parametrize("batch", sorted(BATCH3))
def test_single_feature_calls_work_after_each_batch_call_3d(tmp_path, batch):
    gen = _gen3(tmp_path)
    add_batch = BATCH3[batch]
    calls = [_feature3(gen, "f0")]
    calls.append(add_batch(gen, tmp_path / "a", ["a0", "a1"]))
    calls.append(_feature3(gen, "f1"))
    calls.append(_obj_file(gen, tmp_path / "s", "s0"))
    calls.append(add_batch(gen, tmp_path / "b", ["b0", "b1"]))
    calls.append(_obj_file(gen, tmp_path / "s", "s1"))
    calls.append(_feature3(gen, "f2"))

    ids = [i for call_ids, _ in calls for i in call_ids]
    assert ids == list(range(9))  # consecutive, in call order
    assert gen.feature_count_val() == 9
    rows = _rows3(gen, tmp_path / "pq")
    assert sorted(rows) == ids
    # add_parquet_meshes gives its rows their ids in the order its threads reach them, so
    # each call's rows are compared as a set of tags
    for call_ids, call_tags in calls:
        assert sorted(_key(rows[i]) for i in call_ids) == sorted(_key(t) for t in call_tags)


@pytest.mark.parametrize("batch", sorted(BATCH3))
def test_dropped_features_are_counted_through_a_reopened_writer_3d(tmp_path, batch):
    # A batch call that drops two meshes, a single-feature call outside the bounds and one
    # inside (on the writer the batch call closed and the first of them opened again), then
    # the batch call again, dropping one.
    gen = _gen3(tmp_path)
    add_batch = BATCH3[batch]
    steps = [
        (lambda: add_batch(gen, tmp_path / "a", ["a0", "a1", "a2"], frozenset({"a0", "a2"}))),
        (lambda: _obj_file(gen, tmp_path / "s", "s0", outside=True)),
        (lambda: _feature3(gen, "f0")),
        (lambda: add_batch(gen, tmp_path / "b", ["b0", "b1"], frozenset({"b1"}))),
    ]
    dropped = {"a0", "a2", "s0", "b1"}
    counts, calls = [], []
    for step in steps:
        ids, tags = step()
        counts.append((gen.last_dropped_count(), gen.dropped_count()))
        calls.append((ids, [t for t in tags if t["n"] not in dropped]))
    # each call's own number, and the running total
    assert counts == [(2, 2), (1, 3), (0, 3), (1, 4)]
    returned = [i for call_ids, _ in calls for i in call_ids]
    assert returned == list(range(7))
    # the deepest zoom holds exactly the returned ids less the dropped ones; add_parquet_meshes
    # gives its rows their ids in the order its threads reach them, so each call's stored
    # features are compared by their tags
    rows = _rows3(gen, tmp_path / "pq")
    assert set(rows) <= set(returned)
    assert len(rows) == len(returned) - gen.dropped_count()
    for call_ids, kept in calls:
        assert sorted(_key(rows[i]) for i in call_ids if i in rows) == sorted(map(_key, kept))


def _generate3(gen, name: str, out: Path) -> None:
    calls = {
        "generate_pbf3": lambda: gen.generate_pbf3(str(out)),
        "generate_parquet_native": lambda: gen.generate_parquet_native(str(out), WORLD3),
        "generate_parquet_native_partitioned": lambda: gen.generate_parquet_native_partitioned(
            str(out), WORLD3
        ),
        "generate_3dtiles": lambda: gen.generate_3dtiles(str(out), WORLD3),
        "generate_neuroglancer": lambda: gen.generate_neuroglancer(str(out), WORLD3),
        "generate_neuroglancer_multilod": lambda: gen.generate_neuroglancer_multilod(
            str(out), WORLD3
        ),
        "generate_feature_pbf3": lambda: gen.generate_feature_pbf3(str(out), WORLD3),
        "_collect_parquet_data": lambda: gen._collect_parquet_data(WORLD3),
        "_init_parquet_stream": lambda: gen._init_parquet_stream(),
    }
    calls[name]()


GENERATE3 = [
    "generate_pbf3",
    "generate_parquet_native",
    "generate_parquet_native_partitioned",
    "generate_3dtiles",
    "generate_neuroglancer",
    "generate_neuroglancer_multilod",
    "generate_feature_pbf3",
    "_collect_parquet_data",
    "_init_parquet_stream",
]


def _refusal_run3(folder: Path, generate: str, refuse: bool) -> dict[int, dict]:
    """Ingest, generate, (refused calls), a batch call, and the Parquet rows after it."""
    gen = _gen3(folder)
    _feature3(gen, "f0")
    _obj_file(gen, folder / "in", "s0")
    _feature3(gen, "out", outside=True)  # dropped: in no tile
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    _generate3(gen, generate, folder / "first")
    if refuse:
        count = gen.feature_count_val()
        with pytest.raises(RuntimeError, match=REFUSED):
            _feature3(gen, "x0", outside=True)
        with pytest.raises(RuntimeError, match=REFUSED):
            _obj_file(gen, folder / "in", "x1", outside=True)
        assert gen.feature_count_val() == count
        assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)
    # a batch call is still taken after a generate call, as before
    assert _obj_files(gen, folder / "in", ["b0"])[0] == [3]
    return _rows3(gen, folder / "second")


@pytest.mark.parametrize("generate", GENERATE3)
def test_a_refused_single_feature_call_changes_nothing_3d(tmp_path, generate):
    refused = _refusal_run3(tmp_path / "a", generate, refuse=True)
    assert refused == _refusal_run3(tmp_path / "b", generate, refuse=False)
    assert refused == {0: {"n": "f0"}, 1: {"n": "s0"}, 3: {"n": "b0"}}


FAILURES = {
    # refused before anything is written
    "ids exhausted": (ValueError, "feature ids exhausted"),
    "tags of another length": (ValueError, "same length"),
    # after the ids were taken and tags were read, before any file is written
    "a tag value out of range": (OverflowError, None),
    "a tags item that is not a dict": (TypeError, None),
    "a run folder that cannot be opened": (OSError, None),
    # after fragment files were written
    "a fragment file that cannot be written": (OSError, "fatal write error"),
    "a run summary that cannot be written": (OSError, None),
}


@pytest.mark.parametrize("way", list(FAILURES))
def test_a_failed_add_obj_files_call_leaves_nothing(tmp_path, way):
    gen = _gen3(tmp_path)
    assert _obj_files(gen, tmp_path / "first", ["a0"])[0] == [0]
    frag = Path(gen._frag_dir())
    names = ["x0", "x1", "x2"]
    paths = [_obj3(tmp_path / "bad", n, 1 + i) for i, n in enumerate(names)]
    tags: list = [{"n": n} for n in names]
    run = tmp_path / "run"
    if way == "ids exhausted":
        gen._set_next_feature_id(LIMIT - 1)
    elif way == "tags of another length":
        tags = tags[:2]
    elif way == "a tag value out of range":
        tags[1] = {"n": 2**70}
    elif way == "a tags item that is not a dict":
        tags[1] = "x1"
    elif way == "a run folder that cannot be opened":
        gen._set_run_dir(str(run))  # not made yet
    count, dropped = gen.feature_count_val(), gen.dropped_count()
    listing = sorted(p.name for p in frag.glob("*.mjf"))
    # obstacles (folders where the call writes a file) go in after the listing is taken
    if way == "a fragment file that cannot be written":
        # the call's files are numbered on from the first call's: 1, 2 and 3
        (frag / "frag_00002.mjf").mkdir()
    elif way == "a run summary that cannot be written":
        (run / "run_summary.json").mkdir(parents=True)
        gen._set_run_dir(str(run))

    error, match = FAILURES[way]
    with pytest.raises(error, match=match):
        gen.add_obj_files(paths, WORLD3, tags)

    if way == "a fragment file that cannot be written":
        (frag / "frag_00002.mjf").rmdir()
    elif way == "a run summary that cannot be written":
        (run / "run_summary.json").rmdir()
    elif way == "a run folder that cannot be opened":
        run.mkdir()
    assert sorted(p.name for p in frag.glob("*.mjf")) == listing
    assert gen.feature_count_val() == count
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, dropped)

    # a good call then holds exactly its own features, with the ids that follow
    assert _obj_files(gen, tmp_path / "good", ["g0"])[0] == [count]
    assert _rows3(gen, tmp_path / "pq") == {0: {"n": "a0"}, count: {"n": "g0"}}


# ---------------------------------------------------------------------------
# Generators that do not mix the two kinds of call
# ---------------------------------------------------------------------------


def _names_after_each(gen, steps) -> list[list[str]]:
    """The names in the generator's fragment folder at the start and after each step."""
    frag = Path(gen._frag_dir())
    seen = [sorted(p.name for p in frag.iterdir())]
    for step in steps:
        step()
        seen.append(sorted(p.name for p in frag.iterdir()))
    return seen


def _listings(folder: str) -> dict[str, list[list[str]]]:
    """Fragment file names of a generator of each tiler fed only single-feature calls, and
    of one fed only batch calls, each ended by a generate call."""
    base = Path(folder)
    g2 = _gen2(base / "s2")
    single2 = _names_after_each(
        g2,
        [
            lambda: _feature2(g2, "f0"),
            lambda: _geojson(g2, ["g0", "g1"]),
            lambda: _feature2(g2, "f1"),
            lambda: g2.generate_parquet_native(str(base / "s2" / "pq"), WORLD2),
        ],
    )
    b2 = _gen2(base / "b2")
    batch2 = _names_after_each(
        b2,
        [
            lambda: _parquet_points(b2, base / "b2" / "in", ["p0", "p1"]),
            lambda: _parquet_polygons(b2, base / "b2" / "in", ["c0", "c1"]),
            lambda: _geojson_files(b2, base / "b2" / "in", ["j0", "j1"]),
            lambda: _parquet_points(b2, base / "b2" / "in", ["q0"]),
            lambda: b2.generate_parquet_native(str(base / "b2" / "pq"), WORLD2),
        ],
    )
    g3 = _gen3(base / "s3")
    single3 = _names_after_each(
        g3,
        [
            lambda: _feature3(g3, "f0"),
            lambda: _obj_file(g3, base / "s3" / "in", "s0"),
            lambda: _feature3(g3, "f1"),
            lambda: g3.generate_parquet_native(str(base / "s3" / "pq"), WORLD3),
        ],
    )
    b3 = _gen3(base / "b3")
    batch3 = _names_after_each(
        b3,
        [
            lambda: _obj_files(b3, base / "b3" / "a", ["a0", "a1"]),
            lambda: _parquet_meshes(b3, base / "b3" / "in", ["m0", "m1"]),
            lambda: _obj_files(b3, base / "b3" / "b", ["b0"]),
            lambda: _parquet_meshes(b3, base / "b3" / "in", ["n0"]),
            lambda: b3.generate_parquet_native(str(base / "b3" / "pq"), WORLD3),
        ],
    )
    return {"2d single": single2, "2d batch": batch2, "3d single": single3, "3d batch": batch3}


# Run in a process of its own with two worker threads: a batch call opens a fragment file
# per worker thread and one more, so the names of a batch call depend on the thread count.
_DRIVER = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from test_tiling_ingest_order import _listings\n"
    "print(json.dumps(_listings(sys.argv[2])))\n"
)


def _shards2(n: int) -> list[str]:
    return [f"shard_{i:03}.mf2d" for i in range(n)]


def _shards3(n: int) -> list[str]:
    return [f"shard_{i:03}.mjf" for i in range(n)]


def _frags3(n: int) -> list[str]:
    return [f"frag_{i:05}.mjf" for i in range(n)]


# The names the generators wrote before a single-feature call could follow a batch call
# (taken from a run of that code). A batch call opens three files here, one per worker
# thread and one more; add_obj_files opens one per input file instead.
PINNED = {
    "2d single": [_shards2(1)] * 5,
    "2d batch": [_shards2(1), _shards2(4), _shards2(7), _shards2(10), _shards2(13), _shards2(13)],
    "3d single": [_shards3(1)] * 5,
    "3d batch": [
        _shards3(1),
        _frags3(2) + _shards3(1),
        _frags3(2) + _shards3(4),
        _frags3(3) + _shards3(4),
        _frags3(3) + _shards3(7),
        _frags3(3) + _shards3(7),
    ],
}


def test_a_generator_that_does_not_mix_writes_the_same_fragment_files(tmp_path):
    env = {**os.environ, "RAYON_NUM_THREADS": "2"}
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, str(Path(__file__).parent), str(tmp_path)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(done.stdout.strip().splitlines()[-1]) == PINNED
