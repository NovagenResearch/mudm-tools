"""Integer tags on points read from Parquet by the 2D tiler (invented data).

``add_parquet_points(..., int_tags=[(column, tag_name, scale), ...])`` gives each point the
property ``tag_name`` with the integer ``round(value / scale)`` (half away from zero) of the
row's value in ``column``. A null, NaN or infinite value, or a result outside the range of a
64-bit integer, leaves that tag off that point. In vector tiles the tag is an integer property;
in the feature table it is the integer as decimal text. Without ``int_tags`` the call writes the
fragment records and outputs it always wrote.
"""

from __future__ import annotations

import datetime
import decimal
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mapbox_vector_tile.Mapbox import vector_tile_pb2

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d.parquet_writer import generate_parquet

WORLD = (0.0, 0.0, 1024.0, 1024.0)
MAX_ZOOM = 2
LIMIT = 2**53 - 1
I64_MIN, I64_MAX = -(2**63), 2**63 - 1
_OMIT = object()

# A point's fragment record without int tags (magic MF2B): magic 4, id 8, tile z/x/y and
# property code 4 each, geometry type 1, vertex count 4, one x/y pair 8, ring count 4, end 4.
POINT_RECORD = 49
# Fragment2D::estimate_bytes() of a point without int tags.
POINT_ESTIMATE = 81


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _points(path: Path, n: int, row_group_size: int | None = None, **columns) -> Path:
    """``n`` points in a small box of WORLD, named GENE_A/B/C, plus the given columns."""
    table = {
        "x": pa.array([100.0 + (i * 37) % 800 for i in range(n)], pa.float32()),
        "y": pa.array([100.0 + (i * 53) % 800 for i in range(n)], pa.float32()),
        "name": pa.array([f"GENE_{'ABC'[i % 3]}" for i in range(n)]),
    }
    table.update(columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(table), path, row_group_size=row_group_size)
    return path


def _polygons(path: Path) -> Path:
    """Three small squares, vertex per row."""
    ids, xs, ys = [], [], []
    for c in range(3):
        x, y = 150.0 + 300 * c, 500.0
        for vx, vy in [(x, y), (x + 40, y), (x + 40, y + 40), (x, y + 40), (x, y)]:
            ids.append(f"cell-{c}")
            xs.append(vx)
            ys.append(vy)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"cell_id": ids, "vx": pa.array(xs), "vy": pa.array(ys)}), path)
    return path


def _geojson(points: list[tuple[float, float, dict]]) -> str:
    feats = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [x, y]}, "properties": p}
        for x, y, p in points
    ]
    feats.append(
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[120.0, 130.0], [610.0, 720.0]]},
            "properties": {"label": "path"},
        }
    )
    return json.dumps({"type": "FeatureCollection", "features": feats})


def _quantize(value: float | None, scale: float) -> int | None:
    """round(value / scale), half away from zero; None where the tag is left off."""
    if value is None:
        return None
    q = value / scale
    if math.isnan(q) or math.isinf(q):
        return None
    n = math.floor(abs(q))
    if abs(q) - n >= 0.5:
        n += 1
    n = -n if q < 0 else n
    return n if I64_MIN <= n <= I64_MAX else None


# ---------------------------------------------------------------------------
# Generator and outputs
# ---------------------------------------------------------------------------


def _gen(folder: Path, min_zoom: int = 0, max_zoom: int = MAX_ZOOM, buffer: float = 0.0):
    return StreamingTileGenerator2D(
        min_zoom=min_zoom, max_zoom=max_zoom, buffer=buffer, temp_dir=str(folder / "frag")
    )


def _add(gen, path: Path, int_tags=_OMIT, layer: str = "spots", prop_name: str = "gene") -> int:
    args = (str(path), "x", "y", "name", prop_name, layer, WORLD, 1.0)
    if int_tags is _OMIT:
        return gen.add_parquet_points(*args)
    return gen.add_parquet_points(*args, int_tags=int_tags)


def _mvt(pbf_dir: Path) -> dict:
    """``{(z, x, y): {fid: (geom_type, geometry, {key: (value field, value)})}}`` of every tile."""
    tiles = {}
    for f in sorted(pbf_dir.glob("*/*/*.pbf")):
        tile = vector_tile_pb2.tile()
        tile.ParseFromString(f.read_bytes())
        feats = {}
        for layer in tile.layers:
            for feat in layer.features:
                tags = {}
                for k, v in zip(feat.tags[0::2], feat.tags[1::2]):
                    ((field, value),) = layer.values[v].ListFields()
                    tags[layer.keys[k]] = (field.name, value)
                feats[feat.id] = (feat.type, tuple(feat.geometry), tags)
        tiles[(int(f.parent.parent.name), int(f.parent.name), int(f.stem))] = feats
    return tiles


def _table(folder: Path) -> dict:
    """``{(zoom, tile_x, tile_y, fid): [(key, value), ...]}`` of every feature-table row."""
    rows = {}
    for part in sorted(folder.glob("zoom=*/*.parquet")):
        zoom = int(part.parent.name.split("=", 1)[1])
        for r in pq.ParquetFile(part).read().to_pylist():
            rows[(zoom, r["tile_x"], r["tile_y"], r["feature_id"])] = list(r["tags"])
    return rows


def _generate(gen, folder: Path, max_batch_bytes: int = 2_000_000_000) -> tuple[dict, dict]:
    gen.generate_pbf(
        str(folder / "pbf"), WORLD, layer_name="spots", max_batch_bytes=max_batch_bytes
    )
    gen.generate_parquet_native_partitioned(
        str(folder / "table"), WORLD, max_batch_bytes=max_batch_bytes
    )
    return _mvt(folder / "pbf"), _table(folder / "table")


def _tags_at(tiles: dict, zoom: int) -> dict:
    """``{fid: {key: (value field, value)}}`` of the features at ``zoom``."""
    return {
        fid: feat[2]
        for (z, _, _), feats in tiles.items()
        if z == zoom
        for fid, feat in feats.items()
    }


def _records(gen) -> list[bytes]:
    """Every fragment record in the generator's shard files, decompressed (layout of
    ``rust/src/fragment2d.rs``)."""
    records = []
    for path in sorted(Path(gen._frag_dir()).glob("*.mf2d")):
        if path.stat().st_size == 0:  # the open single-feature writer's file
            continue
        data = pa.CompressedInputStream(pa.OSFile(str(path)), "zstd").read()
        pos = 0
        while data[pos : pos + 4] != b"TEND":
            start, magic = pos, data[pos : pos + 4]
            assert magic in (b"MF2B", b"MF2I"), magic
            pos += 4 + 8 + 16 + 1
            (n_verts,) = struct.unpack_from("<I", data, pos)
            pos += 4 + 8 * n_verts
            (n_rings,) = struct.unpack_from("<I", data, pos)
            pos += 4 + 4 * n_rings
            if magic == b"MF2I":
                (n_ints,) = struct.unpack_from("<I", data, pos)
                pos += 4
                for _ in range(n_ints):
                    pos += 1 + 8 * data[pos]
            assert data[pos : pos + 4] == b"2END"
            pos += 4
            records.append(data[start:pos])
    return records


# ---------------------------------------------------------------------------
# Rule 1: column types
# ---------------------------------------------------------------------------

SIGNED = [pa.int8(), pa.int16(), pa.int32(), pa.int64()]
UNSIGNED = [pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64()]
FLOATS = [pa.float32(), pa.float64()]
# (type, values, scale, expected): negative values and exact halves (2.5 -> 3, -2.5 -> -3)
TYPE_CASES = (
    [(t, [0, 5, -5, 7, -7], 2.0, [0, 3, -3, 4, -4]) for t in SIGNED]
    + [(t, [0, 5, 7, 200], 2.0, [0, 3, 4, 100]) for t in UNSIGNED]
    + [(t, [1.25, -1.25, 0.75, -0.75, 0.25, 12.5], 0.5, [3, -3, 2, -2, 1, 25]) for t in FLOATS]
)


@pytest.mark.parametrize("dtype, values, scale, expected", TYPE_CASES, ids=lambda v: str(v))
def test_each_supported_column_type_gives_the_rounded_integer(
    tmp_path, dtype, values, scale, expected
):
    path = _points(tmp_path / "p.parquet", len(values), v=pa.array(values, dtype))
    gen = _gen(tmp_path)
    # int_tags is the last argument, after coord_scale
    n = gen.add_parquet_points(
        str(path), "x", "y", "name", "gene", "spots", WORLD, 1.0, [("v", "v", scale)]
    )
    assert n == len(values)
    tiles, table = _generate(gen, tmp_path)
    got = {fid: tags["v"] for fid, tags in _tags_at(tiles, MAX_ZOOM).items()}
    want = {i: ("uint_value" if e >= 0 else "sint_value", e) for i, e in enumerate(expected)}
    assert got == want
    rows = {k[3]: dict(v)["v"] for k, v in table.items() if k[0] == MAX_ZOOM}
    assert rows == {i: str(e) for i, e in enumerate(expected)}


UNSUPPORTED = [
    (pa.string(), "Utf8"),
    (pa.bool_(), "Boolean"),
    (pa.date32(), "Date32"),
    (pa.decimal128(6, 2), "Decimal128(6, 2)"),
    (pa.dictionary(pa.int32(), pa.string()), "Dictionary(Int32, Utf8)"),
]


@pytest.mark.parametrize("dtype, shown", UNSUPPORTED, ids=lambda v: str(v))
def test_another_column_type_is_refused_with_the_column_and_its_type(tmp_path, dtype, shown):
    sample = {
        "Utf8": ["a", "b"],
        "Boolean": [True, False],
        "Date32": [datetime.date(2020, 1, 1)] * 2,
        "Decimal128(6, 2)": [decimal.Decimal("1.25")] * 2,
        "Dictionary(Int32, Utf8)": ["a", "b"],
    }[shown]
    path = _points(tmp_path / "p.parquet", 2, depth=pa.array(sample).cast(dtype))
    gen = _gen(tmp_path)
    match = rf'int tag column "depth" has unsupported type {re.escape(shown)}$'
    with pytest.raises(ValueError, match=match):
        _add(gen, path, int_tags=[("depth", "z", 0.1)])
    assert gen.feature_count_val() == 0


# ---------------------------------------------------------------------------
# Rule 2: missing values
# ---------------------------------------------------------------------------


def test_a_missing_value_leaves_only_that_tag_off(tmp_path):
    nan, inf = float("nan"), float("inf")
    z = [1.0, None, nan, inf, -inf, 1e300, -2.5, 0.25]
    qv = [5, 6, None, 7, 8, I64_MAX, I64_MIN, None]
    path = _points(
        tmp_path / "p.parquet", len(z), z_um=pa.array(z, pa.float64()), qv=pa.array(qv, pa.int64())
    )
    gen = _gen(tmp_path)
    assert _add(gen, path, int_tags=[("z_um", "z", 0.1), ("qv", "qv", 1.0)]) == len(z)
    tiles, table = _generate(gen, tmp_path)
    # 1e300 / 0.1 is beyond a 64-bit integer; I64_MAX and I64_MIN with scale 1 are kept exactly
    want_z = [10, None, None, None, None, None, -25, 3]
    got = _tags_at(tiles, MAX_ZOOM)
    rows = {k[3]: v for k, v in table.items() if k[0] == MAX_ZOOM}
    assert sorted(got) == list(range(len(z)))  # every point is there
    for i in range(len(z)):
        want = [("layer_type", "spots"), ("gene", f"GENE_{'ABC'[i % 3]}")]
        want += [(k, str(v)) for k, v in (("z", want_z[i]), ("qv", qv[i])) if v is not None]
        assert rows[i] == want
        assert {k: str(v[1]) for k, v in got[i].items()} == dict(want)


def test_a_result_outside_a_64_bit_integer_leaves_the_tag_off(tmp_path):
    columns = {
        # float64, scale 1: 2^63 is outside, -2^63 inside
        "f": pa.array([2.0**63, -(2.0**63), 9.2e18, -9.3e18], pa.float64()),
        # uint64, scale 1: kept exactly up to 2^63 - 1
        "u": pa.array([2**64 - 1, 2**63, 2**63 - 1, 0], pa.uint64()),
        # int64, scale 0.5: 2^62 doubles to 2^63 (outside), -2^62 to -2^63 (inside)
        "i": pa.array([2**62, -(2**62), 3, -3], pa.int64()),
    }
    path = _points(tmp_path / "p.parquet", 4, **columns)
    gen = _gen(tmp_path)
    _add(gen, path, int_tags=[("f", "f", 1.0), ("u", "u", 1.0), ("i", "i", 0.5)])
    _, table = _generate(gen, tmp_path)
    rows = {k[3]: dict(v) for k, v in table.items() if k[0] == MAX_ZOOM}
    want = [
        {"i": None, "f": None, "u": None},
        {"f": str(I64_MIN), "u": None, "i": str(I64_MIN)},
        {"f": "9200000000000000000", "u": str(I64_MAX), "i": "6"},
        {"f": None, "u": "0", "i": "-6"},
    ]
    for fid, w in enumerate(want):
        assert {k: rows[fid].get(k) for k in w} == w


# ---------------------------------------------------------------------------
# Rule 3: refused before anything happens
# ---------------------------------------------------------------------------

ENTRY = r"must be a \(column, tag_name, scale\) tuple of \(str, str, number\)"
REFUSALS = [
    pytest.param(
        [("absent", "z", 0.1)], r'int tag column "absent" is not in the file', id="absent"
    ),
    pytest.param([("label", "z", 0.1)], r'"label" has unsupported type Utf8$', id="text-column"),
    pytest.param([("z_um", "z", 0.0)], r'scale 0 of tag "z" must be finite and above 0', id="0"),
    pytest.param([("z_um", "z", -0.1)], r'scale -0.1 of tag "z" must be', id="negative"),
    pytest.param([("z_um", "z", float("nan"))], r'scale NaN of tag "z" must be', id="nan"),
    pytest.param([("z_um", "z", float("inf"))], r'scale inf of tag "z" must be', id="inf"),
    pytest.param([("z_um", "", 0.1)], r"int_tags\[0\]: the tag name is empty", id="empty"),
    pytest.param(
        [("z_um", "layer_type", 0.1)], r'tag name "layer_type" is the key of the layer', id="layer"
    ),
    pytest.param([("z_um", "gene", 0.1)], r'tag name "gene" is prop_name', id="prop_name"),
    pytest.param(
        [("z_um", "z", 0.1), ("qv", "z", 1.0)],
        r'int_tags\[1\]: tag name "z" appears twice',
        id="twice",
    ),
    pytest.param([("z_um", "z")], rf"int_tags\[0\] {ENTRY}", id="pair"),
    pytest.param([("z_um", "z", 0.1, 1)], rf"int_tags\[0\] {ENTRY}", id="four"),
    pytest.param([["z_um", "z", 0.1]], rf"int_tags\[0\] {ENTRY}", id="list-entry"),
    pytest.param([(1, "z", 0.1)], rf"int_tags\[0\] {ENTRY}", id="int-column"),
    pytest.param([("z_um", None, 0.1)], rf"int_tags\[0\] {ENTRY}", id="none-name"),
    pytest.param([("z_um", "z", "0.1")], rf"int_tags\[0\] {ENTRY}", id="text-scale"),
    pytest.param([("z_um", "z", True)], rf"int_tags\[0\] {ENTRY}", id="bool-scale"),
    pytest.param([("qv", "qv", 1.0), "z_um"], rf"int_tags\[1\] {ENTRY}", id="second-entry"),
    pytest.param(("z_um", "z", 0.1), rf"int_tags\[0\] {ENTRY}", id="one-entry-unlisted"),
    pytest.param(
        "z_um", r"int_tags must be None or a list of \(column, tag_name, scale\)", id="str"
    ),
    pytest.param({"z_um": ("z", 0.1)}, r"int_tags must be None or a list of", id="dict"),
]


def _state(gen) -> tuple:
    """What a refused call must leave as it was, the fragment folder's files included."""
    files = sorted((str(p), p.stat().st_size) for p in Path(gen._frag_dir()).rglob("*"))
    return (
        gen.feature_count_val(),
        gen.dropped_count(),
        gen._point_record_count(),
        gen._registry_len(),
        files,
    )


def _calls_around_a_refusal(gen, folder: Path, refused=None):
    """A points call, a GeoJSON call that drops a feature (its writer stays open), the refused
    call if any, then a valid call with int tags."""
    path = _points(
        folder / "in" / "p.parquet",
        12,
        z_um=pa.array([0.5 * i for i in range(12)], pa.float32()),
        qv=pa.array(range(12), pa.int32()),
        label=pa.array(["a"] * 12),
    )
    _add(gen, path, int_tags=[("z_um", "z", 0.1)])
    gen.add_geojson(_geojson([(300.0, 300.0, {"z": 1}), (-900.0, 300.0, {"z": 2})]), WORLD)
    if refused is not None:
        int_tags, match = refused
        before = _state(gen)
        with pytest.raises(ValueError, match=match):
            _add(gen, path, int_tags=int_tags)
        assert _state(gen) == before
        assert gen.last_dropped_count() == 0
    assert _add(gen, path, int_tags=[("qv", "qv", 1.0)]) == 12


@pytest.mark.parametrize("int_tags, match", REFUSALS)
def test_a_refused_call_changes_nothing(tmp_path, int_tags, match):
    gen = _gen(tmp_path / "a")
    _calls_around_a_refusal(gen, tmp_path / "a", (int_tags, match))
    ref = _gen(tmp_path / "b")
    _calls_around_a_refusal(ref, tmp_path / "b")
    assert gen.dropped_count() == ref.dropped_count() == 1
    assert _generate(gen, tmp_path / "a") == _generate(ref, tmp_path / "b")


# ---------------------------------------------------------------------------
# Rule 4: outputs
# ---------------------------------------------------------------------------


def test_tiles_hold_an_integer_property_as_from_geojson_and_the_table_decimal_text(tmp_path):
    gen = _gen(tmp_path)
    geo = gen.add_geojson(_geojson([(300.0, 300.0, {"z": 123}), (700.0, 700.0, {"z": -4})]), WORLD)
    path = tmp_path / "p.parquet"
    pq.write_table(
        pa.table(
            {
                "x": pa.array([310.0, 710.0], pa.float32()),
                "y": pa.array([300.0, 700.0], pa.float32()),
                "name": ["GENE_A", "GENE_B"],
                "z_um": pa.array([12.3, -0.4], pa.float32()),
                "qv": pa.array([7, 0], pa.uint8()),
            }
        ),
        path,
    )
    start = gen.feature_count_val()
    _add(gen, path, int_tags=[("z_um", "z", 0.1), ("qv", "qv", 1.0)])
    tiles, table = _generate(gen, tmp_path)
    at = _tags_at(tiles, MAX_ZOOM)
    # the same value message as a GeoJSON integer property: uint_value, or sint_value below 0
    assert at[start]["z"] == at[geo[0]]["z"] == ("uint_value", 123)
    assert at[start + 1]["z"] == at[geo[1]]["z"] == ("sint_value", -4)
    assert (at[start]["qv"], at[start + 1]["qv"]) == (("uint_value", 7), ("uint_value", 0))
    # the feature table: the layer, the property, then the int tags in the order given
    rows = {k[3]: v for k, v in table.items() if k[0] == MAX_ZOOM}
    assert rows[start] == [("layer_type", "spots"), ("gene", "GENE_A"), ("z", "123"), ("qv", "7")]
    assert rows[start + 1] == [
        ("layer_type", "spots"),
        ("gene", "GENE_B"),
        ("z", "-4"),
        ("qv", "0"),
    ]
    # and the table written through Python
    generate_parquet(gen, tmp_path / "py.parquet", WORLD)
    py = pq.read_table(tmp_path / "py.parquet").to_pylist()
    py_rows = {r["feature_id"]: r["tags"] for r in py if r["zoom"] == MAX_ZOOM}
    assert (py_rows[start], py_rows[start + 1]) == (rows[start], rows[start + 1])


# ---------------------------------------------------------------------------
# Rule 5: without int_tags
# ---------------------------------------------------------------------------


def test_without_int_tags_the_records_and_outputs_are_those_of_a_call_without_the_argument(
    tmp_path,
):
    path = _points(
        tmp_path / "in" / "p.parquet", 300, z_um=pa.array([float(i) for i in range(300)])
    )
    runs = []
    for name, int_tags in [("omitted", _OMIT), ("none", None), ("empty", [])]:
        gen = _gen(tmp_path / name)
        _add(gen, path, int_tags=int_tags)
        records = _records(gen)
        # every record has the layout without int tags
        assert {(r[:4], len(r)) for r in records} == {(b"MF2B", POINT_RECORD)}
        _generate(gen, tmp_path / name)
        out = tmp_path / name
        files = {
            str(p.relative_to(out)): p.read_bytes()
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.parts[len(out.parts)] in ("pbf", "table")
        }
        runs.append((sorted(records), files))
    assert runs[0] == runs[1] == runs[2]


# ---------------------------------------------------------------------------
# Rule 6: mixed calls on one generator
# ---------------------------------------------------------------------------


def _mixed_inputs(folder: Path) -> dict:
    n = 24
    a = _points(
        folder / "a.parquet",
        n,
        z_um=pa.array([None if i % 5 == 0 else i * 0.37 - 3.0 for i in range(n)], pa.float32()),
        score=pa.array([i * 2.5 for i in range(n)], pa.float64()),
        plane=pa.array([i % 5 - 2 for i in range(n)], pa.int16()),
    )
    b = _points(folder / "b.parquet", 15)
    return {"a": a, "b": b, "cells": _polygons(folder / "cells.parquet")}


def _run_mixed(folder: Path, order: str, with_int_tags: bool) -> tuple[dict, dict, dict, set]:
    """The calls in ``order`` on one generator; returns the outputs, each feature's tags (as
    text) and the ids of the calls with int tags."""
    inp = _mixed_inputs(folder / "in")
    a = pq.read_table(inp["a"]).to_pydict()
    gen = _gen(folder)
    want: dict[int, dict] = {}
    int_ids: set[int] = set()

    def names(i):
        return f"GENE_{'ABC'[i % 3]}"

    for call in order:
        start = gen.feature_count_val()
        if call == "A":
            tags = [("z_um", "z", 0.1), ("score", "qv", 0.1)] if with_int_tags else None
            n = _add(gen, inp["a"], int_tags=tags)
            for i in range(n):
                want[start + i] = {"layer_type": "spots", "gene": names(i)}
                if with_int_tags:
                    for col, key, scale in tags:
                        v = _quantize(a[col][i], scale)
                        if v is not None:
                            want[start + i][key] = str(v)
            int_ids |= set(range(start, start + n))
        elif call == "B":
            n = _add(gen, inp["b"])
            want.update({start + i: {"layer_type": "spots", "gene": names(i)} for i in range(n)})
        elif call == "C":
            tags = [("plane", "p", 1.0)] if with_int_tags else None
            n = _add(gen, inp["a"], int_tags=tags, layer="beads", prop_name="marker")
            for i in range(n):
                want[start + i] = {"layer_type": "beads", "marker": names(i)}
                if with_int_tags:
                    want[start + i]["p"] = str(a["plane"][i])
            int_ids |= set(range(start, start + n))
        elif call == "G":
            ids = gen.add_geojson(
                _geojson([(200.0 + 40 * k, 300.0, {"z": 120 - 60 * k}) for k in range(4)]), WORLD
            )
            want.update({fid: {"z": str(120 - 60 * k)} for k, fid in enumerate(ids[:4])})
            want[ids[4]] = {"label": "path"}
        elif call == "P":
            n = gen.add_parquet_polygons(str(inp["cells"]), "cell_id", "vx", "vy", "cells", WORLD)
            want.update(
                {start + c: {"layer_type": "cells", "cell_id": f"cell-{c}"} for c in range(n)}
            )
    tiles, table = _generate(gen, folder)
    return tiles, table, want, int_ids


@pytest.mark.parametrize("order", ["GABPC", "CBAPG", "PCGBA", "BAC"])
def test_every_feature_keeps_exactly_its_own_tags_in_mixed_calls(tmp_path, order):
    tiles, table, want, int_ids = _run_mixed(tmp_path / "with", order, with_int_tags=True)
    seen = set()
    for feats in tiles.values():
        for fid, (_, _, tags) in feats.items():
            assert {k: str(v[1]) for k, v in tags.items()} == want[fid], fid
            seen.add(fid)
    for (_, _, _, fid), tags in table.items():
        assert dict(tags) == want[fid], fid
    assert seen == set(want)
    # the calls without int tags: the same tiles and rows as when no call has int tags
    tiles0, table0, _, _ = _run_mixed(tmp_path / "without", order, with_int_tags=False)
    assert tiles.keys() == tiles0.keys()
    for key, feats in tiles.items():
        assert feats.keys() == tiles0[key].keys()
        for fid, feat in feats.items():
            if fid not in int_ids:
                assert feat == tiles0[key][fid]
            else:  # same geometry, the int tags on top
                assert feat[:2] == tiles0[key][fid][:2]
    assert table.keys() == table0.keys()
    assert all(table[k] == table0[k] for k in table if k[3] not in int_ids)


# ---------------------------------------------------------------------------
# Rule 7: memory
# ---------------------------------------------------------------------------


def test_a_point_costs_its_integers_and_no_more(tmp_path):
    n = 200
    qv = [None if i % 4 == 0 else i for i in range(n)]
    variants = {
        "distinct": [float(i) for i in range(n)],  # a value of its own per point
        "same": [5.0] * n,
    }
    measured = {}
    for name in ["none", *variants]:
        columns = {"qv": pa.array(qv, pa.int32())}
        if name != "none":
            columns["z_um"] = pa.array(variants[name], pa.float32())
        path = _points(tmp_path / "in" / f"{name}.parquet", n, **columns)
        gen = _gen(tmp_path / name)
        tags = None if name == "none" else [("z_um", "z", 0.1), ("qv", "qv", 1.0)]
        _add(gen, path, int_tags=tags)
        records = sorted(_records(gen), key=lambda r: r[4:24])  # by id and tile
        # one record for the call, none per point
        assert (gen._point_record_count(), gen._registry_len()) == (1, 0)
        gen._reset_peak_resident_frag_bytes()
        gen.generate_pbf(str(tmp_path / name / "pbf"), WORLD)  # one read of the whole layer
        measured[name] = (records, gen._get_peak_resident_frag_bytes())
    base, base_est = measured["none"]
    assert base_est == len(base) * POINT_ESTIMATE
    for name in variants:
        records, est = measured[name]
        assert len(records) == len(base)
        for r, b in zip(records, base):
            fid = struct.unpack_from("<Q", r, 4)[0]
            present = 1 + (qv[fid] is not None)
            # the record without int tags, then the count, a flag per tag and the integers
            assert r[:4] == b"MF2I" and b[:4] == b"MF2B"
            assert r[4:45] == b[4:45]  # same id, tile, property code and geometry
            assert len(r) == POINT_RECORD + 4 + 2 + 8 * present
        # the estimate counts the two tags' slots (16 bytes each) and their box, whatever the
        # values: no dictionary of values
        assert est == base_est + len(records) * (16 + 2 * 16)


# ---------------------------------------------------------------------------
# Rule 8: everything else unchanged
# ---------------------------------------------------------------------------


def test_ids_thinning_and_dropped_features_do_not_depend_on_int_tags(tmp_path, capfd):
    n = 2500
    x = [
        None if i % 9 == 4 else (5000.0 if i % 13 == 0 else 100.0 + (i * 37) % 800)
        for i in range(n)
    ]
    path = _points(
        tmp_path / "in" / "p.parquet",
        n,
        row_group_size=600,
        x=pa.array(x, pa.float32()),
        # missing values on rows that are kept, so a row without its int tag still counts
        z_um=pa.array(
            [
                None if i % 11 == 5 else (float("nan") if i % 17 == 8 else (i % 300) * 0.1)
                for i in range(n)
            ],
            pa.float32(),
        ),
    )
    seen = {}
    for name, tags in [("without", None), ("with", [("z_um", "z", 0.1)])]:
        gen = _gen(tmp_path / name)
        count = _add(gen, path, int_tags=tags)
        state = (count, gen.feature_count_val(), gen.last_dropped_count(), gen.dropped_count())
        err = capfd.readouterr().err
        tiles, table = _generate(gen, tmp_path / name)
        geometry = {
            (key, fid): feat[:2] for key, feats in tiles.items() for fid, feat in feats.items()
        }
        rows = {k: [kv for kv in v if kv[0] != "z"] for k, v in table.items()}
        seen[name] = (state, err, geometry, rows)
    assert seen["with"] == seen["without"]
    state, err, geometry, _ = seen["with"]
    kept = n - len([i for i in range(n) if i % 9 == 4])
    assert state[:2] == (kept, kept) and state[2] > 0
    assert f"layer 'spots': {state[2]} of {kept} features are in no tile at zoom 2" in err
    # thinning: zoom 0 holds the ids that are multiples of 4 (inside the bounds)
    assert {fid for (key, fid) in geometry if key[0] == 0} <= set(range(0, kept, 4))


def test_a_call_after_generate_is_taken_and_a_failed_one_makes_the_generator_unusable(tmp_path):
    path = _points(tmp_path / "in" / "p.parquet", 8, z_um=pa.array([1.0] * 8))
    gen = _gen(tmp_path / "a")
    _add(gen, path, int_tags=[("z_um", "z", 0.1)])
    gen.generate_pbf(str(tmp_path / "a" / "first"), WORLD)
    # single-feature calls are refused after a generate call; a batch call is still taken
    with pytest.raises(RuntimeError, match="^Cannot add features after generate$"):
        gen.add_geojson(_geojson([]), WORLD)
    assert _add(gen, path, int_tags=[("z_um", "zz", 0.5)]) == 8
    tiles, _ = _generate(gen, tmp_path / "a")
    assert _tags_at(tiles, MAX_ZOOM)[8]["zz"] == ("uint_value", 2)

    # a call that fails after it wrote fragments: the first batch of 1,024 rows fits below
    # the limit on ids, the second does not
    gen = _gen(tmp_path / "b")
    gen._set_next_feature_id(LIMIT - 1024 - 2)
    many = _points(tmp_path / "in" / "many.parquet", 1030, z_um=pa.array([1.0] * 1030))
    with pytest.raises(ValueError, match="feature ids exhausted"):
        _add(gen, many, int_tags=[("z_um", "z", 0.1)])
    # unusable: refused before the int tags are looked at
    with pytest.raises(RuntimeError, match="unusable after a failed ingest"):
        _add(gen, path, int_tags=[("z_um", "layer_type", 0.1)])
    with pytest.raises(RuntimeError, match="unusable after a failed ingest"):
        gen.generate_pbf(str(tmp_path / "b" / "pbf"), WORLD)


# ---------------------------------------------------------------------------
# Zooms, tiles, batches and the bounded paths
# ---------------------------------------------------------------------------


def test_a_point_carries_the_same_integer_in_every_tile_and_zoom_it_is_in(tmp_path):
    n = 64
    z = np.arange(n, dtype=np.float32) * np.float32(1.3) - np.float32(20.0)
    path = _points(tmp_path / "p.parquet", n, z_um=pa.array(z))
    gen = _gen(tmp_path, max_zoom=3, buffer=0.05)
    _add(gen, path, int_tags=[("z_um", "z", 0.1)])
    tiles, table = _generate(gen, tmp_path)
    want = {i: _quantize(float(z[i]), 0.1) for i in range(n)}
    places: dict[int, list] = {}
    for (zoom, x, y), feats in tiles.items():
        for fid, (_, _, tags) in feats.items():
            assert tags["z"][1] == want[fid], (zoom, x, y, fid)
            places.setdefault(fid, []).append(zoom)
    for (zoom, _, _, fid), tags in table.items():
        assert dict(tags)["z"] == str(want[fid])
    # a point in two tiles of one zoom (the buffer), and points at every zoom
    assert any(len(zooms) > len(set(zooms)) for zooms in places.values())
    assert all(set(places[fid]) == {0, 1, 2, 3} for fid in range(0, n, 8))


def test_a_point_kept_by_thinning_at_a_low_zoom_carries_its_tags(tmp_path):
    n = 40
    path = _points(
        tmp_path / "p.parquet",
        n,
        z_um=pa.array([i * 0.5 for i in range(n)], pa.float64()),
        plane=pa.array([i % 3 for i in range(n)], pa.int8()),
    )
    gen = _gen(tmp_path)
    _add(gen, path, int_tags=[("z_um", "z", 0.1), ("plane", "plane", 1.0)])
    tiles, table = _generate(gen, tmp_path)
    at0 = _tags_at(tiles, 0)
    assert sorted(at0) == list(range(0, n, 4))  # one point in four at zoom 0
    for fid, tags in at0.items():
        assert (tags["z"][1], tags["plane"][1]) == (fid * 5, fid % 3)
    rows0 = {k[3]: dict(v) for k, v in table.items() if k[0] == 0}
    assert {fid: (r["z"], r["plane"]) for fid, r in rows0.items()} == {
        fid: (str(fid * 5), str(fid % 3)) for fid in at0
    }


def _batched(folder: Path) -> tuple[Path, list[int]]:
    """3,000 rows in row groups of 700 (the tiler reads batches of 1,024), x null in one row of
    seven: returns the file and, per id, the row it comes from."""
    n = 3000
    x = [None if i % 7 == 3 else 100.0 + (i * 37) % 800 for i in range(n)]
    path = _points(
        folder / "batched.parquet",
        n,
        row_group_size=700,
        x=pa.array(x, pa.float32()),
        row=pa.array(range(n), pa.int32()),
        score=pa.array([(i % 50) * 0.5 - 12.5 for i in range(n)], pa.float32()),
    )
    return path, [i for i in range(n) if i % 7 != 3]


TAGS_TWO_TYPES = [("row", "row", 1.0), ("score", "qv", 0.5)]


def test_values_stay_with_their_rows_across_record_batches(tmp_path):
    path, rows_of = _batched(tmp_path / "in")
    gen = _gen(tmp_path)
    assert _add(gen, path, int_tags=TAGS_TWO_TYPES) == len(rows_of)
    tiles, _ = _generate(gen, tmp_path)
    got = {fid: (t["row"][1], t["qv"][1]) for fid, t in _tags_at(tiles, MAX_ZOOM).items()}
    # an int32 and a float32 column together; ids past 1,024 come from later batches
    assert got == {fid: (r, r % 50 - 25) for fid, r in enumerate(rows_of)}


def test_the_bounded_paths_carry_the_tags(tmp_path):
    path, rows_of = _batched(tmp_path / "in")
    whole = _gen(tmp_path / "whole")
    _add(whole, path, int_tags=TAGS_TWO_TYPES)
    want = _generate(whole, tmp_path / "whole")
    rows = {k[3]: dict(v) for k, v in want[1].items() if k[0] == MAX_ZOOM}
    assert rows == {
        fid: {
            "layer_type": "spots",
            "gene": f"GENE_{'ABC'[r % 3]}",
            "row": str(r),
            "qv": str(r % 50 - 25),
        }
        for fid, r in enumerate(rows_of)
    }
    # many small shard files, buckets of tiles and chunks of shards
    bounded = _gen(tmp_path / "bounded")
    bounded._set_shard_rotate_bytes(4_000)
    _add(bounded, path, int_tags=TAGS_TWO_TYPES)
    assert bounded._shard_count() > 20
    # the largest tile (zoom 0, one point in four) is about 83 kB of estimate
    got = _generate(bounded, tmp_path / "bounded", max_batch_bytes=200_000)
    assert bounded._last_bucket_count() > 1
    assert got == want
    # the table written through Python holds the same tags
    generate_parquet(bounded, tmp_path / "py.parquet", WORLD, batch_size=500)
    py = pq.read_table(tmp_path / "py.parquet").to_pylist()
    table = want[1]
    assert {(r["zoom"], r["tile_x"], r["tile_y"], r["feature_id"]): r["tags"] for r in py} == table
