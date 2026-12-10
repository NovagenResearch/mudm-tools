"""Features that reach no tile at the deepest zoom of the 2D tiler (invented data).

A feature that is given an id but has no fragment at the generator's ``max_zoom`` is
dropped: it lies outside the bounds by more than the tile buffer, or it has a coordinate
that is not finite. It keeps its id and its place in what the ingest call returns. The
generator counts such features per call (``last_dropped_count``) and over its life
(``dropped_count``), and a batch call that dropped any says so in one line on stderr.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d import generate_pbf, read_pbf

WORLD = (0.0, 0.0, 1024.0, 1024.0)
MAX_ZOOM = 2
LIMIT = 2**53 - 1

# Ten points: two inside the bounds, eight outside them by various distances.
POINTS = [
    (10.0, 10.0),
    (-0.5, 10.0),
    (-1.9, 10.0),
    (-2.1, 10.0),
    (-50.0, 10.0),
    (500.0, -3.0),
    (1023.0, 1023.0),
    (1024.5, 500.0),
    (1030.0, 500.0),
    (500.0, 1100.0),
]
# A buffer of 2/256 of a tile is 2 units of WORLD at zoom 2 (a zoom-2 tile is 256 units wide).
BUFFER_2_UNITS = 2.0 / 256

LINE_TAIL = (
    "features are in no tile at zoom 2 (outside the bounds by more than the tile buffer, "
    "a coordinate that is not finite, or no coordinates); they keep their ids and are not "
    "stored"
)


def _gen(folder: Path, min_zoom: int, max_zoom: int = MAX_ZOOM, buffer: float = 0.0):
    return StreamingTileGenerator2D(
        min_zoom=min_zoom, max_zoom=max_zoom, buffer=buffer, temp_dir=str(folder / "frag")
    )


def _points_file(path: Path, points: list[tuple[float, float]], row_group: int | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "x": pa.array([x for x, _ in points], pa.float64()),
            "y": pa.array([y for _, y in points], pa.float64()),
            "name": pa.array([f"p{i}" for i in range(len(points))], pa.string()),
        }
    )
    pq.write_table(table, path, row_group_size=row_group)
    return path


def _add_points(gen, path: Path) -> int:
    return gen.add_parquet_points(str(path), "x", "y", "name", "gene", "pts", WORLD, 1.0)


def _ids_in_tiles(gen, out: Path, zoom: int = MAX_ZOOM) -> set[int]:
    generate_pbf(gen, str(out), WORLD, layer_name="layer")
    return {f["feature_id"] for f in read_pbf(str(out), WORLD, zoom=zoom)}


def _square(x0: float, y0: float, s: float = 50.0) -> list[tuple[float, float]]:
    return [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)]


# One polygon inside, one across the right edge, one wholly outside (beyond any buffer).
SQUARES = {
    "inside": _square(100.0, 100.0),
    "edge": _square(1000.0, 500.0),
    "out": _square(-200.0, 500.0),
}


def _collection(names: list[str]) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[list(p) for p in SQUARES[n] + SQUARES[n][:1]]],
                },
                "properties": {"name": n},
            }
            for n in names
        ],
    }


def _feature(points: list[tuple[float, float]], geom_type: int) -> dict:
    """A feature for ``add_feature``, in the [0, 1] square of WORLD."""
    xy = [v / WORLD[2] for p in points for v in p]
    xs, ys = xy[0::2], xy[1::2]
    feat = {
        "xy": xy,
        "geom_type": geom_type,
        "min_x": min(xs),
        "min_y": min(ys),
        "max_x": max(xs),
        "max_y": max(ys),
    }
    if geom_type == 3:
        feat["ring_lengths"] = [len(points)]
    return feat


@pytest.mark.parametrize(
    "buffer, dropped, ids",
    [(0.0, 8, {0, 6}), (BUFFER_2_UNITS, 5, {0, 1, 2, 6, 7})],
)
def test_points_outside_the_bounds_are_counted(tmp_path, buffer, dropped, ids):
    gen = _gen(tmp_path, min_zoom=1, buffer=buffer)
    assert _add_points(gen, _points_file(tmp_path / "pts.parquet", POINTS)) == 10
    assert gen.last_dropped_count() == dropped
    assert gen.dropped_count() == dropped
    assert gen.feature_count_val() == 10
    assert _ids_in_tiles(gen, tmp_path / "out") == ids
    assert len(POINTS) - len(ids) == dropped


@pytest.mark.parametrize(
    "buffer, dropped, ids",
    [(0.0, 8, {0, 6}), (BUFFER_2_UNITS, 5, {0, 1, 2, 6, 7})],
)
def test_the_count_does_not_depend_on_min_zoom(tmp_path, buffer, dropped, ids):
    # at min_zoom 0 the root tile keeps an unclipped copy of some outside points (ids divisible
    # by 4); that copy is not a place in the tile grid, so the points still count as dropped
    gen = _gen(tmp_path, min_zoom=0, buffer=buffer)
    assert _add_points(gen, _points_file(tmp_path / "pts.parquet", POINTS)) == 10
    assert gen.last_dropped_count() == dropped
    assert gen.dropped_count() == dropped
    assert _ids_in_tiles(gen, tmp_path / "out") == ids


def test_decimated_points_are_not_dropped(tmp_path):
    # 64 points inside, each at the centre of its own zoom-3 tile; most of them are thinned
    # out at the coarser zooms, which is by design and not a drop
    step = WORLD[2] / 8
    inside = [(step / 2 + step * (i % 8), step / 2 + step * (i // 8)) for i in range(64)]
    path = _points_file(tmp_path / "in.parquet", inside)
    gen = _gen(tmp_path / "a", min_zoom=0, max_zoom=4)
    assert _add_points(gen, path) == 64
    assert gen.last_dropped_count() == 0
    assert gen.dropped_count() == 0
    out = tmp_path / "a" / "out"
    assert _ids_in_tiles(gen, out, zoom=4) == set(range(64))
    assert {f["feature_id"] for f in read_pbf(str(out), WORLD, zoom=0)} == {0, 16, 32, 48}

    for max_zoom in range(5):
        for min_zoom in range(max_zoom + 1):
            gen = _gen(tmp_path / f"z{min_zoom}-{max_zoom}", min_zoom=min_zoom, max_zoom=max_zoom)
            assert _add_points(gen, path) == 64
            assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 0), (min_zoom, max_zoom)


def test_a_point_on_the_far_edge_is_stored(tmp_path):
    gen = _gen(tmp_path, min_zoom=1)
    corners = _points_file(tmp_path / "pts.parquet", [(1024.0, 1024.0), (0.0, 0.0)])
    assert _add_points(gen, corners) == 2
    ids = _ids_in_tiles(gen, tmp_path / "out")
    assert ids == {0, 1}
    assert gen.last_dropped_count() == 2 - len(ids) == 0
    assert gen.dropped_count() == 0


def test_two_calls_add_up_and_ids_keep_their_places(tmp_path):
    gen = _gen(tmp_path, min_zoom=1)
    path = _points_file(tmp_path / "pts.parquet", POINTS)
    assert _add_points(gen, path) == 10
    assert (gen.last_dropped_count(), gen.dropped_count()) == (8, 8)
    assert _add_points(gen, path) == 10
    assert (gen.last_dropped_count(), gen.dropped_count()) == (8, 16)
    assert gen.feature_count_val() == 20
    assert _ids_in_tiles(gen, tmp_path / "out") == {0, 6, 10, 16}


def test_the_count_is_exact_over_batches_and_threads(tmp_path):
    # points: 1,030 rows in row groups of 100, read in several batches and clipped in parallel
    gen = _gen(tmp_path / "p", min_zoom=1)
    many = _points_file(tmp_path / "many.parquet", POINTS * 103, row_group=100)
    assert _add_points(gen, many) == 1030
    assert (gen.last_dropped_count(), gen.dropped_count()) == (8 * 103, 8 * 103)
    stored = {i for i in range(1030) if i % 10 in (0, 6)}
    assert _ids_in_tiles(gen, tmp_path / "p" / "out") == stored

    # polygons: 300 closed squares of 5 rows each; every third one is outside, and the one
    # whose rows cross the first batch boundary (rows 1,020-1,024, polygon 204) is one of them
    cells, xs, ys = [], [], []
    for i in range(300):
        x0 = -200.0 if i % 3 == 0 else 10.0 + (i % 30) * 30
        y0 = 10.0 + (i // 30) * 30
        for x, y in _square(x0, y0, 20.0) + [(x0, y0)]:
            cells.append(f"c{i}")
            xs.append(x)
            ys.append(y)
    path = tmp_path / "cells.parquet"
    pq.write_table(pa.table({"cell_id": cells, "vx": xs, "vy": ys}), path)
    gen = _gen(tmp_path / "g", min_zoom=1)
    assert gen.add_parquet_polygons(str(path), "cell_id", "vx", "vy", "cells", WORLD) == 300
    assert (gen.last_dropped_count(), gen.dropped_count()) == (100, 100)
    assert _ids_in_tiles(gen, tmp_path / "g" / "out") == {i for i in range(300) if i % 3}


def _polygons_file(path: Path, names: list[str]) -> Path:
    cells, xs, ys = [], [], []
    for n in names:
        for x, y in SQUARES[n]:
            cells.append(n)
            xs.append(x)
            ys.append(y)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"cell_id": cells, "vx": xs, "vy": ys}), path)
    return path


@pytest.mark.parametrize("min_zoom", [0, 1])
@pytest.mark.parametrize("path", ["parquet_polygons", "geojson", "geojson_files", "feature"])
def test_polygons_outside_the_bounds_are_counted(tmp_path, path, min_zoom):
    gen = _gen(tmp_path, min_zoom=min_zoom)
    names = ["inside", "edge", "out"]
    if path == "parquet_polygons":
        file = _polygons_file(tmp_path / "in" / "cells.parquet", names)
        assert gen.add_parquet_polygons(str(file), "cell_id", "vx", "vy", "cells", WORLD) == 3
    elif path == "geojson":
        assert gen.add_geojson(json.dumps(_collection(names)), WORLD) == [0, 1, 2]
    elif path == "geojson_files":
        files = []
        for i, part in enumerate((["inside", "edge"], ["out"])):
            f = tmp_path / "in" / f"{i}.geojson"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_collection(part)))
            files.append(str(f))
        assert gen.add_geojson_files(files, WORLD) == [0, 1, 2]
    else:
        seen = []
        for i, n in enumerate(names):
            assert gen.add_feature(_feature(SQUARES[n], 3)) == i
            seen.append(gen.last_dropped_count())
        assert seen == [0, 0, 1]
    assert gen.last_dropped_count() == 1
    assert gen.dropped_count() == 1
    assert gen.feature_count_val() == 3
    # the polygon across the edge keeps its part inside; the one outside is in no tile there
    assert _ids_in_tiles(gen, tmp_path / "out") == {0, 1}


@pytest.mark.parametrize("min_zoom", [0, 1])
def test_a_coordinate_that_is_not_finite_is_counted(tmp_path, min_zoom):
    points = [(10.0, 10.0), (math.nan, 10.0), (10.0, math.nan), (math.inf, 10.0), (20.0, 20.0)]
    gen = _gen(tmp_path, min_zoom=min_zoom)
    assert _add_points(gen, _points_file(tmp_path / "pts.parquet", points)) == 5
    assert gen.last_dropped_count() == 3
    assert gen.dropped_count() == 3
    assert _ids_in_tiles(gen, tmp_path / "out") == {0, 4}


def test_a_feature_without_coordinates_is_counted(tmp_path):
    # add_feature with no coordinates and a box inside the bounds: it gets an id, and the
    # clip, which accepts it whole by its box, gives it fragments without coordinates; it
    # is in no tile and has no Parquet row
    gen = _gen(tmp_path / "a", min_zoom=1)
    seen = []
    for geom_type in (1, 2, 3):
        box = {"min_x": 0.1, "min_y": 0.1, "max_x": 0.12, "max_y": 0.12}
        assert gen.add_feature({"xy": [], "geom_type": geom_type, **box}) == len(seen)
        seen.append(gen.last_dropped_count())
    assert gen.add_feature(_feature([(500.0, 500.0)], 1)) == 3
    assert seen == [1, 1, 1]
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 3)
    assert _ids_in_tiles(gen, tmp_path / "a" / "out") == {3}
    gen.generate_parquet_native(str(tmp_path / "a" / "pq"), WORLD, True, "zstd")
    parts = (tmp_path / "a" / "pq" / f"zoom={MAX_ZOOM}").rglob("*.parquet")
    assert {f for p in parts for f in pq.read_table(p).column("feature_id").to_pylist()} == {3}

    # add_geojson refuses such a feature: it gets no id and is not in the returned list
    gen = _gen(tmp_path / "b", min_zoom=1)
    empty = [
        {"type": "Feature", "geometry": {"type": t, "coordinates": []}, "properties": {}}
        for t in ("Point", "LineString", "Polygon")
    ]
    collection = {
        "type": "FeatureCollection",
        "features": empty + _collection(["inside"])["features"],
    }
    assert gen.add_geojson(json.dumps(collection), WORLD) == [0]
    assert (gen.last_dropped_count(), gen.feature_count_val()) == (0, 1)


def test_the_line_is_printed_once_per_batch_call(tmp_path, capfd):
    gen = _gen(tmp_path / "a", min_zoom=1)
    _add_points(gen, _points_file(tmp_path / "pts.parquet", POINTS))
    err = capfd.readouterr().err
    assert err == f"[ingest] WARNING: layer 'pts': 8 of 10 {LINE_TAIL}\n"

    # a call that dropped nothing says nothing
    _add_points(gen, _points_file(tmp_path / "in.parquet", [(10.0, 10.0), (20.0, 20.0)]))
    assert capfd.readouterr().err == ""
    assert gen.last_dropped_count() == 0

    # a call that knows no layer name says the same without it
    geo = _gen(tmp_path / "b", min_zoom=1)
    geo.add_geojson(json.dumps(_collection(["inside", "edge", "out"])), WORLD)
    assert capfd.readouterr().err == f"[ingest] WARNING: 1 of 3 {LINE_TAIL}\n"

    # one feature at a time: counted, not said (a loop would print a line per feature)
    one = _gen(tmp_path / "c", min_zoom=1)
    one.add_feature(_feature([(-50.0, 10.0)], 1))
    assert one.last_dropped_count() == 1
    assert capfd.readouterr().err == ""


def test_a_failed_call_leaves_the_total_as_it_was(tmp_path):
    exhausted = re.escape("feature ids exhausted: ")
    path = _points_file(tmp_path / "pts.parquet", POINTS)

    # refused before anything is written
    gen = _gen(tmp_path / "a", min_zoom=1)
    _add_points(gen, path)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (8, 8)
    gen._set_next_feature_id(LIMIT - 1)
    with pytest.raises(ValueError, match=exhausted):
        _add_points(gen, path)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 8)

    # refused part-way: the first batch of 1,024 rows (with dropped points) is written, the
    # second does not fit below the limit
    big = POINTS * 103  # 1,030 rows: one batch of 1,024 and one of 6
    gen = _gen(tmp_path / "b", min_zoom=1)
    gen._set_next_feature_id(LIMIT - 1024 - 2)
    with pytest.raises(ValueError, match=exhausted):
        _add_points(gen, _points_file(tmp_path / "big.parquet", big, row_group=1024))
    assert gen.feature_count_val() == LIMIT - 2  # the first batch was taken
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 0)

    # one feature at a time: a feature that fails after its id was taken
    gen = _gen(tmp_path / "c", min_zoom=1)
    gen.add_feature(_feature([(-50.0, 10.0)], 1))
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    with pytest.raises(TypeError):
        gen.add_feature({**_feature([(-50.0, 10.0)], 1), "xy": "not a list"})
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)

    # a GeoJSON call that cannot be read
    gen = _gen(tmp_path / "d", min_zoom=1)
    gen.add_geojson(json.dumps(_collection(["out"])), WORLD)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (1, 1)
    with pytest.raises(ValueError, match="Invalid JSON"):
        gen.add_geojson("not json", WORLD)
    assert (gen.last_dropped_count(), gen.dropped_count()) == (0, 1)


def _geojson_input(tmp_path: Path, names: list[str]) -> Path:
    f = tmp_path / "in.geojson"
    f.write_text(json.dumps(_collection(names)))
    return f


def test_the_geojson_converter_declares_the_stored_count(tmp_path, capsys):
    from mudm_tools.converters.geojson import GeoJsonConverter

    config = {"temp_dir": str(tmp_path / "t"), "max_zoom": 2, "bounds": WORLD}
    result = GeoJsonConverter().convert(
        str(_geojson_input(tmp_path, ["inside", "edge", "out"])), str(tmp_path / "o1"), config
    )
    assert result["feature_count"] == 2
    assert result["dropped_count"] == 1
    out = capsys.readouterr().out
    assert "\n  1 of 3 features are in no tile at the deepest zoom and are not stored\n" in out

    clean = tmp_path / "clean"
    clean.mkdir()
    result = GeoJsonConverter().convert(
        str(_geojson_input(clean, ["inside", "edge"])), str(tmp_path / "o2"), config
    )
    assert result["feature_count"] == 2
    assert "dropped_count" not in result
    assert "not stored" not in capsys.readouterr().out
