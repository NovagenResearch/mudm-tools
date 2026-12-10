"""Bounded memory in the 2D tiling generator: point layers keep one record per
ingest call (a dictionary of the property's values), not a tag entry per point,
and the tags every output gives are the same as before."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d.pbf_writer import generate_pbf
from tiling2d_canon import (
    BUFFER,
    MAX_ZOOM,
    MIN_ZOOM,
    WORLD,
    canon_rows,
    canon_tiles,
    points_table,
    polygons_table,
)


def _gen(folder: Path) -> StreamingTileGenerator2D:
    return StreamingTileGenerator2D(
        min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER, temp_dir=str(folder / "frag")
    )


def _add_points(gen, path, prop_name="gene_name", layer="transcripts", prop_col="feature_name"):
    return gen.add_parquet_points(
        str(path), "x_location", "y_location", prop_col, prop_name, layer, WORLD, 1.0
    )


def _outputs(gen, folder: Path) -> tuple[dict, list]:
    pbf_dir = folder / "pbf"
    parquet_dir = folder / "parquet"
    generate_pbf(gen, pbf_dir, WORLD, simplify=True, layer_name="layer")
    gen.generate_parquet_native_partitioned(str(parquet_dir), WORLD, simplify=True)
    return canon_tiles(pbf_dir, WORLD), canon_rows(parquet_dir)


def _value(i: int, null_every: int = 11) -> str | None:
    """The property value ``points_table`` writes for row ``i``."""
    return None if i % null_every == 0 else f"g{i % 7}"


def _point_tags(layer: str, prop_name: str, value: str | None) -> list[list[str]]:
    tags = [["layer_type", layer]]
    if value is not None:
        tags.append([prop_name, value])
    return tags


def _tile_tags(tiles: dict) -> dict[int, set]:
    """Feature id -> the distinct (sorted) tag lists it has in the tiles."""
    seen: dict[int, set] = {}
    for feats in tiles.values():
        for fid, _gt, _sha, _rl, tags in feats:
            seen.setdefault(fid, set()).add(tuple(tuple(kv) for kv in tags))
    return seen


def _row_tags(rows: list) -> dict[int, set]:
    """Feature id -> the distinct tag lists (stored order) it has in the rows."""
    seen: dict[int, set] = {}
    for r in rows:
        seen.setdefault(r[3], set()).add(tuple(tuple(kv) for kv in r[8]))
    return seen


def _assert_tags(tiles: dict, rows: list, expected: dict[int, list[list[str]]]) -> None:
    """Every feature in the tiles and rows has exactly its expected tags (rows in order)."""
    tile_tags = _tile_tags(tiles)
    row_tags = _row_tags(rows)
    assert tile_tags and row_tags
    for fid, tags in tile_tags.items():
        assert tags == {tuple(tuple(kv) for kv in sorted(expected[fid]))}, fid
    for fid, tags in row_tags.items():
        assert tags == {tuple(tuple(kv) for kv in expected[fid])}, fid


def _points_with_values(path: Path, n: int, value_of) -> Path:
    """``points_table``'s coordinates with the property column ``value_of(i)``."""
    table = pq.read_table(points_table(path, n=n))
    table = table.set_column(2, "feature_name", pa.array([value_of(i) for i in range(n)], pa.string()))
    pq.write_table(table, path, row_group_size=3_000)
    return path


def test_point_ingest_keeps_nothing_per_point(tmp_path):
    gen = _gen(tmp_path)
    n = gen.add_parquet_points(
        str(points_table(tmp_path / "p.parquet")),
        "x_location", "y_location", "feature_name", "gene_name", "transcripts", WORLD, 1.0,
    )
    assert n == 20_000 and gen._registry_len() == 0 and gen._point_record_count() == 1
    assert gen.feature_count_val() == 20_000


def test_point_tags_are_today_s(tmp_path):
    gen = _gen(tmp_path)
    _add_points(gen, points_table(tmp_path / "p.parquet"))
    assert gen._registry_len() == 0  # the tags below come through the point record
    tiles, rows = _outputs(gen, tmp_path)

    # no null coordinates: feature id i is row i
    expected = {i: _point_tags("transcripts", "gene_name", _value(i)) for i in range(20_000)}
    _assert_tags(tiles, rows, expected)

    tile_tags = _tile_tags(tiles)
    assert tile_tags[3] == {(("gene_name", "g3"), ("layer_type", "transcripts"))}
    assert tile_tags[0] == {(("layer_type", "transcripts"),)}  # a null value: layer_type only
    row_tags = _row_tags(rows)
    assert row_tags[3] == {(("layer_type", "transcripts"), ("gene_name", "g3"))}
    assert row_tags[0] == {(("layer_type", "transcripts"),)}

    # the coarse-zoom rule still keeps a point by its id
    for key, feats in tiles.items():
        zoom = int(key.split("/")[0])
        assert all(f[0] % (1 << (MAX_ZOOM - zoom)) == 0 for f in feats), key


@pytest.mark.parametrize("case", ["missing", "all_null"])
def test_missing_property_column_gives_layer_type_only(tmp_path, case):
    if case == "missing":
        path = points_table(tmp_path / "p.parquet", with_prop=False)
    else:
        path = points_table(tmp_path / "p.parquet", prop_null_every=1)
    gen = _gen(tmp_path)
    assert _add_points(gen, path) == 20_000
    assert gen._registry_len() == 0 and gen._point_record_count() == 1
    tiles, rows = _outputs(gen, tmp_path)
    _assert_tags(tiles, rows, {i: [["layer_type", "transcripts"]] for i in range(20_000)})


def test_two_point_calls_resolve_through_their_own_record(tmp_path):
    gen = _gen(tmp_path)
    first = points_table(tmp_path / "in" / "a.parquet", n=6_000)
    # the same values first seen in another order, so the two dictionaries differ
    second = _points_with_values(
        tmp_path / "in" / "b.parquet", 6_000, lambda i: None if i % 11 == 0 else f"g{6 - i % 7}"
    )
    assert _add_points(gen, first, prop_name="gene_name", layer="transcripts") == 6_000
    assert _add_points(gen, second, prop_name="marker", layer="spots") == 6_000
    assert gen._registry_len() == 0 and gen._point_record_count() == 2

    tiles, rows = _outputs(gen, tmp_path)
    expected = {i: _point_tags("transcripts", "gene_name", _value(i)) for i in range(6_000)}
    for j in range(6_000):
        value = None if j % 11 == 0 else f"g{6 - j % 7}"
        expected[6_000 + j] = _point_tags("spots", "marker", value)
    _assert_tags(tiles, rows, expected)
    assert {fid for fid in _row_tags(rows)} & set(range(6_000, 12_000))  # the second call reached the output


@pytest.mark.parametrize("arrow_type", [pa.binary(), pa.large_string()], ids=str)
def test_binary_and_large_string_property_columns_give_the_string_column_s_tags(tmp_path, arrow_type):
    string_path = points_table(tmp_path / "in" / "string.parquet", n=6_000)
    table = pq.read_table(string_path)
    values = table.column("feature_name").to_pylist()
    as_type = [v.encode() if v is not None and arrow_type == pa.binary() else v for v in values]
    other = tmp_path / "in" / "other.parquet"
    pq.write_table(table.set_column(2, "feature_name", pa.array(as_type, arrow_type)), other,
                   row_group_size=3_000)
    assert pq.read_schema(other).field("feature_name").type == arrow_type

    want_gen = _gen(tmp_path / "string")
    got_gen = _gen(tmp_path / "other")
    assert _add_points(want_gen, string_path) == _add_points(got_gen, other) == 6_000
    want = _outputs(want_gen, tmp_path / "string")
    got = _outputs(got_gen, tmp_path / "other")
    assert got == want
    _assert_tags(*got, {i: _point_tags("transcripts", "gene_name", _value(i)) for i in range(6_000)})


def test_a_call_without_points_leaves_no_record(tmp_path):
    gen = _gen(tmp_path)
    first = points_table(tmp_path / "in" / "a.parquet", n=3_000)
    empty = points_table(tmp_path / "in" / "empty.parquet", n=0)
    second = points_table(tmp_path / "in" / "b.parquet", n=3_000)
    assert _add_points(gen, first, prop_name="gene_name") == 3_000
    assert _add_points(gen, empty, prop_name="unused", layer="nothing") == 0
    assert gen._point_record_count() == 1
    assert _add_points(gen, second, prop_name="marker") == 3_000
    assert gen._point_record_count() == 2

    tiles, rows = _outputs(gen, tmp_path)
    expected = {i: _point_tags("transcripts", "gene_name", _value(i)) for i in range(3_000)}
    expected.update({3_000 + j: _point_tags("transcripts", "marker", _value(j)) for j in range(3_000)})
    _assert_tags(tiles, rows, expected)


def test_points_after_polygons_resolve_both(tmp_path):
    gen = _gen(tmp_path)
    assert gen.add_parquet_polygons(
        str(polygons_table(tmp_path / "in" / "cells.parquet")),
        "cell_id", "vertex_x", "vertex_y", "cells", WORLD, 1.0,
    ) == 400
    assert _add_points(gen, points_table(tmp_path / "in" / "p.parquet", n=4_000)) == 4_000
    assert gen._registry_len() == 400 and gen._point_record_count() == 1

    tiles, rows = _outputs(gen, tmp_path)
    expected = {c: [["layer_type", "cells"], ["cell_id", f"cell-{c:05d}"]] for c in range(400)}
    expected.update({400 + i: _point_tags("transcripts", "gene_name", _value(i)) for i in range(4_000)})
    _assert_tags(tiles, rows, expected)


def test_python_dict_path_tags_unchanged(tmp_path):
    gen = _gen(tmp_path)
    _add_points(gen, points_table(tmp_path / "p.parquet"))
    assert gen._registry_len() == 0  # the tags below come through the point record
    # a gate on the property: the dict path has never applied it
    gen.set_tag_min_zoom("gene_name", MAX_ZOOM)
    data = gen._collect_parquet_data(WORLD, True)

    assert data["row_count"] == len(data["feature_id"]) > 20_000
    coarse = 0
    for zoom, fid, tags in zip(data["zoom"], data["feature_id"], data["tags"]):
        want = [("layer_type", "transcripts")]
        if _value(fid) is not None:
            want.append(("gene_name", _value(fid)))
        assert [tuple(t) for t in tags] == want, (zoom, fid)
        coarse += zoom < MAX_ZOOM and _value(fid) is not None
    assert coarse > 0  # rows below the gate's zoom do carry the gated property


def test_the_tag_gate_applies_to_point_tags_in_tiles_and_rows(tmp_path):
    gen = _gen(tmp_path)
    _add_points(gen, points_table(tmp_path / "p.parquet"))
    assert gen._registry_len() == 0  # the tags below come through the point record
    gen.set_tag_min_zoom("gene_name", 3)
    tiles, rows = _outputs(gen, tmp_path)

    for key, feats in tiles.items():
        zoom = int(key.split("/")[0])
        for fid, _gt, _sha, _rl, tags in feats:
            value = _value(fid) if zoom >= 3 else None
            assert tags == sorted(_point_tags("transcripts", "gene_name", value)), (key, fid)
    for r in rows:
        value = _value(r[3]) if r[0] >= 3 else None
        assert r[8] == _point_tags("transcripts", "gene_name", value), r[:4]


def test_attach_tags_by_id_raises_on_a_generator_with_points(tmp_path):
    gen = _gen(tmp_path)
    _add_points(gen, points_table(tmp_path / "p.parquet", n=1_000))
    with pytest.raises(ValueError, match="point"):
        gen.attach_tags_by_id("gene_name", {"g1": [("extra", "1")]})


def test_polygons_still_use_the_registry(tmp_path):
    gen = _gen(tmp_path)
    n = gen.add_parquet_polygons(
        str(polygons_table(tmp_path / "in" / "cells.parquet")),
        "cell_id", "vertex_x", "vertex_y", "cells", WORLD, 1.0,
    )
    assert n == 400 and gen._registry_len() == 400 and gen._point_record_count() == 0

    assert gen.attach_tags_by_id("cell_id", {"cell-00007": [("extra", "seven")]}) == 1
    tiles, rows = _outputs(gen, tmp_path)
    expected = {c: [["layer_type", "cells"], ["cell_id", f"cell-{c:05d}"]] for c in range(400)}
    expected[7].append(["extra", "seven"])
    _assert_tags(tiles, rows, expected)


# ---------------------------------------------------------------------------
# Vector tiles in bounded memory: a layer over the budget is routed into
# buckets of whole tiles, encoded one bucket at a time
# ---------------------------------------------------------------------------

import gc
import json
import os
import re
import subprocess
import sys

# Fragment2D::estimate_bytes() of a point: the u64 feature id (8), four u32
# and a u8 (17), two Vec headers (48), one x,y pair of f32 (8).
POINT_FRAG_BYTES = 81


def _tile_bytes(d) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*.pbf"))}


def _points_gen(folder: Path, n: int = 20_000) -> StreamingTileGenerator2D:
    gen = _gen(folder)
    assert _add_points(gen, points_table(folder / "in" / "p.parquet", n=n)) == n
    return gen


def _pbf(gen, out: Path, budget) -> int:
    return generate_pbf(gen, out, WORLD, layer_name="layer", max_batch_bytes=budget)


def test_bucketed_tiles_are_byte_identical_to_the_single_read(tmp_path):
    one_gen = _points_gen(tmp_path / "one")
    n_one = _pbf(one_gen, tmp_path / "one" / "pbf", None)
    assert one_gen._last_bucket_count() == 1

    many_gen = _points_gen(tmp_path / "many")
    n_many = _pbf(many_gen, tmp_path / "many" / "pbf", 200_000)
    assert many_gen._last_bucket_count() > 4

    one = _tile_bytes(tmp_path / "one" / "pbf")
    many = _tile_bytes(tmp_path / "many" / "pbf")
    assert n_one == n_many == len(one) == 341
    assert one == many
    meta = [json.loads((tmp_path / d / "pbf" / "metadata.json").read_text()) for d in ("one", "many")]
    assert meta[0] == meta[1]


_DRIVER = """
import sys
from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d.pbf_writer import generate_pbf

src, frag, out, budget = sys.argv[1:5]
gen = StreamingTileGenerator2D(min_zoom={min_zoom!r}, max_zoom={max_zoom!r}, buffer={buffer!r}, temp_dir=frag)
gen.add_parquet_points(
    src, "x_location", "y_location", "feature_name", "gene_name", "transcripts", {world!r}, 1.0
)
generate_pbf(gen, out, {world!r}, layer_name="layer",
             max_batch_bytes=None if budget == "None" else int(budget))
print(gen._last_bucket_count())
"""


@pytest.mark.parametrize("budget", [None, 200_000])
def test_tiles_are_byte_identical_across_runs_and_thread_counts(tmp_path, budget):
    src = points_table(tmp_path / "in" / "p.parquet")
    driver = tmp_path / "driver.py"
    driver.write_text(
        _DRIVER.format(min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER, world=WORLD)
    )

    def run(name: str, threads: int | None) -> tuple[int, dict]:
        env = dict(os.environ)
        env.pop("RAYON_NUM_THREADS", None)
        if threads is not None:
            env["RAYON_NUM_THREADS"] = str(threads)
        done = subprocess.run(
            [sys.executable, str(driver), str(src), str(tmp_path / name / "frag"),
             str(tmp_path / name / "pbf"), str(budget)],
            env=env, check=True, capture_output=True, text=True,
        )
        return int(done.stdout.split()[-1]), _tile_bytes(tmp_path / name / "pbf")

    runs = [run("t1", 1), run("t2", 2), run("t2b", 2), run("tall", None)]
    ks = {k for k, _ in runs}
    assert len(ks) == 1 and (ks == {1}) == (budget is None), ks
    first = runs[0][1]
    assert len(first) == 341
    for k, tiles in runs[1:]:
        assert tiles == first


def test_peak_resident_fragments_follow_the_budget_not_the_layer(tmp_path):
    whole = _points_gen(tmp_path / "whole")
    whole._reset_peak_resident_frag_bytes()
    _pbf(whole, tmp_path / "whole" / "pbf", None)
    assert whole._last_bucket_count() == 1
    layer = whole._get_peak_resident_frag_bytes()  # one read holds the whole layer
    # every fragment of the layer is one point feature in the tiles
    n_features = sum(len(f) for f in canon_tiles(tmp_path / "whole" / "pbf", WORLD).values())
    assert layer == n_features * POINT_FRAG_BYTES

    bounded = _points_gen(tmp_path / "bounded")
    bounded._reset_peak_resident_frag_bytes()
    _pbf(bounded, tmp_path / "bounded" / "pbf", 200_000)
    assert bounded._last_bucket_count() > 4
    peak = bounded._get_peak_resident_frag_bytes()

    assert layer > 10 * 200_000
    assert 0 < peak < 4 * 200_000


def _write_points(path: Path, xy: list[tuple[float, float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "x_location": pa.array([x for x, _ in xy], pa.float32()),
            "y_location": pa.array([y for _, y in xy], pa.float32()),
            "feature_name": pa.array([f"g{i}" for i in range(len(xy))], pa.string()),
        }),
        path,
    )
    return path


def test_empty_buckets_are_skipped(tmp_path):
    # one zoom (no coarse-zoom rule) and no buffer: two fragments in each of three tiles
    six = [(100, 100), (200, 200), (600, 100), (700, 200), (100, 600), (200, 700)]
    path = _write_points(tmp_path / "in" / "six.parquet", six)

    def run(name: str, budget):
        gen = StreamingTileGenerator2D(min_zoom=1, max_zoom=1, buffer=0.0,
                                       temp_dir=str(tmp_path / name / "frag"))
        assert _add_points(gen, path) == 6
        n = generate_pbf(gen, tmp_path / name / "pbf", WORLD, layer_name="layer",
                         max_batch_bytes=budget)
        return gen._last_bucket_count(), n

    # above the largest tile's resident bytes, so no ceiling error, and small
    # enough for more buckets than tiles: some buckets are empty
    k, n = run("tiny", 2 * POINT_FRAG_BYTES + 6)
    assert k > 3
    assert n == 3
    tiles = canon_tiles(tmp_path / "tiny" / "pbf", WORLD)
    assert sorted(tiles) == ["1/0/0", "1/0/1", "1/1/0"]
    assert sorted(sorted(f[0] for f in feats) for feats in tiles.values()) == [[0, 1], [2, 3], [4, 5]]
    meta = json.loads((tmp_path / "tiny" / "pbf" / "metadata.json").read_text())
    assert meta["tile_count"] == 3

    assert run("whole", None) == (1, 3)
    assert _tile_bytes(tmp_path / "tiny" / "pbf") == _tile_bytes(tmp_path / "whole" / "pbf")


def _one_tile_gen(tmp_path: Path, n: int = 5_000) -> StreamingTileGenerator2D:
    """``n`` points inside the max-zoom tile 4/0/0 of WORLD (62.5 a side), away
    from its edges; one zoom, so that tile is the only one."""
    xy = [(10.0 + (i % 100) * 0.4, 10.0 + (i // 100) * 0.8) for i in range(n)]
    path = _write_points(tmp_path / "in" / "one_tile.parquet", xy)
    gen = StreamingTileGenerator2D(min_zoom=MAX_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER,
                                   temp_dir=str(tmp_path / "frag"))
    assert _add_points(gen, path) == n
    return gen


def test_a_tile_over_the_budget_raises_ceiling_floor(tmp_path):
    gen = _one_tile_gen(tmp_path)
    with pytest.raises(MemoryError) as err:
        _pbf(gen, tmp_path / "pbf", 10_000)
    assert gen._last_bucket_count() > 1
    msg = str(err.value)
    assert "ceiling_floor" in msg
    resident = 5_000 * POINT_FRAG_BYTES
    assert msg.startswith(f"ceiling_floor: tile 4/0/0 resident {resident} bytes exceeds memory ceiling 10000 bytes")
    # and what to do
    assert msg.endswith("; raise max_batch_bytes, or raise min_zoom for a dense layer")
    assert not _tile_bytes(tmp_path / "pbf")

    # the same layer under a budget that holds the tile: one read, no check, the tile
    assert _pbf(gen, tmp_path / "pbf2", None) == 1
    assert gen._last_bucket_count() == 1


def test_no_bucket_files_after_success_or_failure(tmp_path):
    ok = _points_gen(tmp_path / "ok")
    _pbf(ok, tmp_path / "ok" / "pbf", 200_000)
    assert ok._last_bucket_count() > 1
    assert Path(ok._frag_dir()).is_dir()  # the shards stay while the generator lives
    assert not (Path(ok._frag_dir()) / "buckets").exists()

    # a tile over the budget
    over = _one_tile_gen(tmp_path / "over")
    with pytest.raises(MemoryError):
        _pbf(over, tmp_path / "over" / "pbf", 10_000)
    assert over._last_bucket_count() > 1
    assert not (Path(over._frag_dir()) / "buckets").exists()

    # a read error during routing: a shard that is not a fragment file
    bad = _points_gen(tmp_path / "bad")
    (Path(bad._frag_dir()) / "shard_999.mf2d").write_bytes(b"not a fragment file")
    with pytest.raises(OSError):
        _pbf(bad, tmp_path / "bad" / "pbf", 200_000)
    assert bad._last_bucket_count() > 1
    assert not (Path(bad._frag_dir()) / "buckets").exists()


def test_dropping_the_generator_removes_its_fragment_folder(tmp_path):
    gen = _points_gen(tmp_path, n=2_000)
    other = _points_gen(tmp_path / "other", n=2_000)
    _pbf(gen, tmp_path / "pbf", 20_000)  # a bucketed run, so buckets existed once
    assert gen._last_bucket_count() > 1
    d = Path(gen._frag_dir())
    assert d.is_dir() and list(d.glob("*.mf2d"))

    del gen
    gc.collect()
    assert not d.exists()
    # another generator's folder is untouched
    assert Path(other._frag_dir()).is_dir() and list(Path(other._frag_dir()).glob("*.mf2d"))


def test_wrapper_passes_max_batch_bytes(tmp_path):
    gen = _points_gen(tmp_path)
    generate_pbf(gen, tmp_path / "pbf", WORLD, max_batch_bytes=200_000)
    assert gen._last_bucket_count() > 1
    generate_pbf(gen, tmp_path / "pbf_default", WORLD)
    assert gen._last_bucket_count() == 1
    assert _tile_bytes(tmp_path / "pbf") == _tile_bytes(tmp_path / "pbf_default")


def test_routing_prints_one_line_with_the_bucket_count(tmp_path, capfd):
    gen = _points_gen(tmp_path)
    layer = _layer_estimate(gen, tmp_path)  # one read: no line
    assert not [line for line in capfd.readouterr().err.splitlines() if line.startswith("[pbf]")]

    _pbf(gen, tmp_path / "pbf", 200_000)
    k = gen._last_bucket_count()
    lines = [line for line in capfd.readouterr().err.splitlines() if line.startswith("[pbf]")]
    assert k > 1 and len(lines) == 1, lines
    assert "WARNING" not in lines[0]
    # the layer's estimate, the budget, K and the shard groups the pass read
    assert f"into {k} buckets" in lines[0] and "200000-byte budget" in lines[0]
    assert f"layer estimate {layer} bytes" in lines[0]
    assert int(re.search(r"(\d+) shard groups", lines[0]).group(1)) >= 1


def test_bucket_cap_binds_with_one_warning_line(tmp_path, capfd):
    # many small tiles at one zoom: the ideal bucket count passes the cap
    # while no tile reaches the budget
    gen = StreamingTileGenerator2D(min_zoom=6, max_zoom=6, buffer=BUFFER,
                                   temp_dir=str(tmp_path / "frag"))
    assert _add_points(gen, points_table(tmp_path / "in" / "p.parquet")) == 20_000
    capfd.readouterr()
    n_capped = _pbf(gen, tmp_path / "capped", 3_000)
    err = capfd.readouterr().err
    # the fixed cap (512 open files, a group's reader among them) or a lower
    # open-file limit binds, whichever this process has
    k = gen._last_bucket_count()
    assert 1 < k < 512
    warnings = [line for line in err.splitlines() if "WARNING" in line]
    assert len(warnings) == 1, err
    assert re.search(r"budget", warnings[0]) and f"uses {k}," in warnings[0]
    assert "fixed cap of 512" in warnings[0] or "open-file limit" in warnings[0]

    n_whole = _pbf(gen, tmp_path / "whole", None)
    assert "WARNING" not in capfd.readouterr().err
    assert n_capped == n_whole > 512
    assert _tile_bytes(tmp_path / "capped") == _tile_bytes(tmp_path / "whole")


_LOW_LIMIT_DRIVER = """
import json
import resource
import sys

soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (128, hard))

from mudm_tools._rs import StreamingTileGenerator2D
from mudm_tools.tiling2d.pbf_writer import generate_pbf

src, folder = sys.argv[1:3]
result = dict()
for name, budget in (("whole", None), ("capped", 3_000), ("moderate", 200_000)):
    gen = StreamingTileGenerator2D(min_zoom=6, max_zoom=6, buffer={buffer!r},
                                   temp_dir=folder + "/frag_" + name)
    gen.add_parquet_points(
        src, "x_location", "y_location", "feature_name", "gene_name", "transcripts", {world!r}, 1.0
    )
    n = generate_pbf(gen, folder + "/" + name, {world!r}, layer_name="layer", max_batch_bytes=budget)
    result[name] = [gen._last_bucket_count(), n]
print(json.dumps(result))
"""


def test_a_low_open_file_limit_caps_the_buckets(tmp_path):
    resource = pytest.importorskip("resource")
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 128:
        pytest.skip("the hard open-file limit is below 128")
    src = points_table(tmp_path / "in" / "p.parquet")
    driver = tmp_path / "driver.py"
    driver.write_text(_LOW_LIMIT_DRIVER.format(buffer=BUFFER, world=WORLD))

    # 64 threads whatever the machine has: 64 groups of K writers each would
    # need far more than the 128 files the child may open
    env = dict(os.environ, RAYON_NUM_THREADS="64")
    done = subprocess.run(
        [sys.executable, str(driver), str(src), str(tmp_path)],
        env=env, check=True, capture_output=True, text=True,
    )
    result = json.loads(done.stdout.splitlines()[-1])
    (k_whole, n_whole), (k_capped, n_capped), (k_mod, n_mod) = (
        result["whole"], result["capped"], result["moderate"]
    )

    assert k_whole == 1
    assert 1 < k_capped < 128 and 1 < k_mod < 128
    assert k_mod * 64 > 4 * 128  # one group per thread would not fit
    assert k_capped > k_mod  # the tiny budget wants more buckets; the limit cut them
    warnings = [line for line in done.stderr.splitlines() if "WARNING" in line]
    assert len(warnings) == 1, done.stderr
    assert "open-file limit of 128" in warnings[0] and "ulimit" in warnings[0]

    whole = _tile_bytes(tmp_path / "whole")
    assert n_whole == n_capped == n_mod == len(whole) > 512
    assert _tile_bytes(tmp_path / "capped") == whole
    assert _tile_bytes(tmp_path / "moderate") == whole


# ---------------------------------------------------------------------------
# Parquet in bounded memory: the ingest writes shard files of bounded size (by
# the fragments' estimate) and the partitioned Parquet step reads them in
# chunks counted by that estimate
# ---------------------------------------------------------------------------

# A rotate limit no test layer reaches: one shard file per writer, as before.
ROTATE_OFF = 2**62


def _rotating_points_gen(folder: Path, rotate: int, n: int = 20_000) -> StreamingTileGenerator2D:
    gen = _gen(folder)
    gen._set_shard_rotate_bytes(rotate)
    assert _add_points(gen, points_table(folder / "in" / "p.parquet", n=n)) == n
    return gen


def _shard_files(gen) -> list[Path]:
    return sorted(Path(gen._frag_dir()).glob("*.mf2d"))


def _layer_estimate(gen, folder: Path) -> int:
    """The layer's tracked estimate: what the whole read of ``generate_pbf`` holds.
    Writes the tiles to ``folder / "pbf_whole"``."""
    gen._reset_peak_resident_frag_bytes()
    _pbf(gen, folder / "pbf_whole", None)
    assert gen._last_bucket_count() == 1
    return gen._get_peak_resident_frag_bytes()


def _part_bytes(d) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*.parquet"))}


def _least_point_shards(layer: int, limit: int) -> int:
    """The fewest shard files a point layer of tracked estimate ``layer`` fills at
    rotate limit ``limit``, whatever the thread count: a file takes point
    fragments until it has passed the limit, ceil(limit / POINT_FRAG_BYTES) of them, and only
    a writer's last file holds fewer."""
    assert layer % POINT_FRAG_BYTES == 0
    per_file = -(-limit // POINT_FRAG_BYTES)
    return -(-(layer // POINT_FRAG_BYTES) // per_file)


def _feature_collection(seed: int, n: int) -> dict:
    """``n`` invented features inside WORLD: polygons, lines and points by turns."""
    feats = []
    for i in range(n):
        cx = 20 + ((i * 7919 + seed * 31) % 9600) / 10
        cy = 20 + ((i * 104729 + seed * 17) % 9600) / 10
        r = 2 + i % 9
        if i % 3 == 0:
            ring = [[cx - r, cy - r], [cx, cy - r], [cx + r, cy - r], [cx + r, cy],
                    [cx + r, cy + r], [cx, cy + r], [cx - r, cy + r], [cx - r, cy], [cx - r, cy - r]]
            geom = {"type": "Polygon", "coordinates": [ring]}
        elif i % 3 == 1:
            geom = {"type": "LineString", "coordinates": [[cx - r, cy], [cx, cy + r], [cx + r, cy]]}
        else:
            geom = {"type": "Point", "coordinates": [cx, cy]}
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"name": f"f{seed}-{i}", "rank": i % 5}})
    return {"type": "FeatureCollection", "features": feats}


def _ingest(gen, kind: str, folder: Path) -> None:
    """One ingest call of ``kind``: one of the three per-thread writer paths, or
    ``geojson``, which goes through the generator's own writer."""
    inp = folder / "in"
    if kind == "points":
        assert _add_points(gen, points_table(inp / "p.parquet")) == 20_000
    elif kind == "polygons":
        assert gen.add_parquet_polygons(
            str(polygons_table(inp / "cells.parquet")),
            "cell_id", "vertex_x", "vertex_y", "cells", WORLD, 1.0,
        ) == 400
    elif kind == "geojson_files":
        inp.mkdir(parents=True, exist_ok=True)
        paths = []
        for i in range(6):
            path = inp / f"f{i}.geojson"
            path.write_text(json.dumps(_feature_collection(i, 150)))
            paths.append(str(path))
        assert len(gen.add_geojson_files(paths, WORLD)) == 900
    else:
        assert len(gen.add_geojson(json.dumps(_feature_collection(0, 300)), WORLD)) == 300


_ROTATE_DRIVER = """
import sys
from mudm_tools._rs import StreamingTileGenerator2D

src, folder, rotate = sys.argv[1], sys.argv[2], int(sys.argv[3])
gen = StreamingTileGenerator2D(min_zoom={min_zoom!r}, max_zoom={max_zoom!r}, buffer={buffer!r},
                               temp_dir=folder + "/frag")
gen._set_shard_rotate_bytes(rotate)
gen.add_parquet_points(
    src, "x_location", "y_location", "feature_name", "gene_name", "transcripts", {world!r}, 1.0
)
gen.generate_parquet_native_partitioned(folder + "/parquet", {world!r}, simplify=True)
print(gen._shard_count())
"""


def _rotate_in_child(tmp_path: Path, src: Path, name: str, rotate: int, threads: int = 2) -> tuple[int, Path]:
    """Ingest ``src`` and write its Parquet in a fresh process with a pool of
    ``threads``; returns the shard count and the Parquet folder."""
    driver = tmp_path / "rotate_driver.py"
    driver.write_text(
        _ROTATE_DRIVER.format(min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER, world=WORLD)
    )
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    done = subprocess.run(
        [sys.executable, str(driver), str(src), str(tmp_path / name), str(rotate)],
        env=env, check=True, capture_output=True, text=True,
    )
    return int(done.stdout.split()[-1]), tmp_path / name / "parquet"


def test_a_large_ingest_rotates_shard_files(tmp_path):
    # about 5,000: a whole number of point fragments, so that a full file holds
    # exactly the limit
    limit = 62 * POINT_FRAG_BYTES
    off = _rotating_points_gen(tmp_path / "off", ROTATE_OFF)
    on = _rotating_points_gen(tmp_path / "on", limit)
    # every shard file on disk is one the generator recorded with its estimate
    assert off._shard_count() == len(_shard_files(off))
    assert on._shard_count() == len(_shard_files(on))

    layer = _layer_estimate(on, tmp_path / "on")
    # the layer's total still counts every fragment, over all the files
    assert layer == _layer_estimate(off, tmp_path / "off") > 100 * limit
    # a floor no thread count changes (here also the estimate over the limit,
    # rounded down)
    least = _least_point_shards(layer, limit)
    assert least >= layer // limit
    assert on._shard_count() >= max(least, off._shard_count())

    # in a pool of 2 threads the unrotated ingest has one file per writer
    # (threads + 1) and the constructor's: 4
    src = tmp_path / "on" / "in" / "p.parquet"
    n_off, _ = _rotate_in_child(tmp_path, src, "t2_off", ROTATE_OFF)
    n_on, _ = _rotate_in_child(tmp_path, src, "t2_on", limit)
    assert n_off == 4
    assert n_on >= least > n_off


@pytest.mark.parametrize("kind", ["points", "polygons", "geojson_files", "geojson"])
def test_rotation_changes_no_row_and_no_tile(tmp_path, kind):
    off = _gen(tmp_path / "off")
    off._set_shard_rotate_bytes(ROTATE_OFF)
    _ingest(off, kind, tmp_path / "off")
    n_off = off._shard_count()
    layer = _layer_estimate(off, tmp_path / "off")
    # a quarter of an even split of the layer over the unrotated files: the
    # writer that holds the most passes it, whatever the thread count
    limit = max(1, layer // (4 * n_off))

    on = _gen(tmp_path / "on")
    on._set_shard_rotate_bytes(limit)
    _ingest(on, kind, tmp_path / "on")
    assert on._shard_count() == len(_shard_files(on)) > n_off
    assert _layer_estimate(on, tmp_path / "on") == layer
    tiles = _tile_bytes(tmp_path / "off" / "pbf_whole")
    assert tiles and _tile_bytes(tmp_path / "on" / "pbf_whole") == tiles
    # the bucket path reads the rotated files too
    _pbf(on, tmp_path / "on" / "pbf_buckets", layer // 2)
    assert on._last_bucket_count() > 1
    assert _tile_bytes(tmp_path / "on" / "pbf_buckets") == tiles

    for gen, name in ((off, "off"), (on, "on")):
        gen.generate_parquet_native_partitioned(str(tmp_path / name / "parquet"), WORLD, simplify=True)
    rows = canon_rows(tmp_path / "off" / "parquet")
    assert rows and canon_rows(tmp_path / "on" / "parquet") == rows


def test_one_chunk_gives_the_same_parts_byte_for_byte(tmp_path):
    limit = 50_000
    off = _rotating_points_gen(tmp_path / "off", ROTATE_OFF)
    on = _rotating_points_gen(tmp_path / "on", limit)
    layer = _layer_estimate(off, tmp_path / "off")
    assert on._shard_count() >= _least_point_shards(layer, limit) > 10

    off.generate_parquet_native_partitioned(str(tmp_path / "off" / "parquet"), WORLD, simplify=True)
    on._reset_peak_resident_frag_bytes()
    on.generate_parquet_native_partitioned(str(tmp_path / "on" / "parquet"), WORLD, simplify=True)
    # the default budget holds the layer: one chunk, holding every fragment
    assert on._get_peak_resident_frag_bytes() == layer

    want = _part_bytes(tmp_path / "off" / "parquet")
    assert len(want) > 1
    assert _part_bytes(tmp_path / "on" / "parquet") == want
    # and from rotated files written by a pool of 2 threads
    _n, parquet_dir = _rotate_in_child(tmp_path, tmp_path / "on" / "in" / "p.parquet", "t2", limit)
    assert _part_bytes(parquet_dir) == want


_CHUNK_DRIVER = """
import sys
from mudm_tools._rs import StreamingTileGenerator2D

src, folder, rotate, budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
gen = StreamingTileGenerator2D(min_zoom={min_zoom!r}, max_zoom={max_zoom!r}, buffer={buffer!r},
                               temp_dir=folder + "/frag")
gen._set_shard_rotate_bytes(rotate)
gen.add_parquet_points(
    src, "x_location", "y_location", "feature_name", "gene_name", "transcripts", {world!r}, 1.0
)
gen._reset_peak_resident_frag_bytes()
gen.generate_parquet_native_partitioned(folder + "/parquet", {world!r}, simplify=True,
                                        max_batch_bytes=budget)
print(gen._shard_count(), gen._get_peak_resident_frag_bytes())
"""


def test_small_budget_holds_a_few_shards_at_a_time(tmp_path):
    limit, budget = 50_000, 200_000
    off = _rotating_points_gen(tmp_path / "off", ROTATE_OFF)
    layer = _layer_estimate(off, tmp_path / "off")
    assert layer > 10 * budget
    off.generate_parquet_native_partitioned(str(tmp_path / "off" / "parquet"), WORLD, simplify=True)

    # in a pool of 2 threads, so that only rotation makes the shard files
    # small: without it the ingest leaves 4 files, one a third of the layer or more
    driver = tmp_path / "chunk_driver.py"
    driver.write_text(
        _CHUNK_DRIVER.format(min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM, buffer=BUFFER, world=WORLD)
    )
    done = subprocess.run(
        [sys.executable, str(driver), str(tmp_path / "off" / "in" / "p.parquet"),
         str(tmp_path / "t2"), str(limit), str(budget)],
        env=dict(os.environ, RAYON_NUM_THREADS="2"), check=True, capture_output=True, text=True,
    )
    n_shards, peak = (int(v) for v in done.stdout.split()[-2:])
    assert n_shards >= _least_point_shards(layer, limit) > 4
    # every shard holds less than the limit plus one fragment, under a third of
    # the budget, so a chunk takes whole shards while three times its estimate
    # fits the budget; no chunk holds the layer, so more than one was read
    assert 0 < 3 * peak <= budget
    assert peak < layer
    assert canon_rows(tmp_path / "t2" / "parquet") == canon_rows(tmp_path / "off" / "parquet")


def test_estimates_count_every_file_over_several_calls(tmp_path):
    # four ingest calls through all four writer kinds, each rotating, to past
    # shard_999, where the names no longer sort in the order they were written
    gen = _gen(tmp_path)
    gen._set_shard_rotate_bytes(3_000)
    for kind in ("geojson", "points", "polygons", "geojson_files"):  # the generator's own writer first
        _ingest(gen, kind, tmp_path / kind)
    files = _shard_files(gen)
    assert gen._shard_count() == len(files) > 1_000
    assert Path(gen._frag_dir()) / "shard_1000.mf2d" in files

    layer = _layer_estimate(gen, tmp_path)  # the tracked total
    gen._reset_peak_resident_frag_bytes()
    gen.generate_parquet_native_partitioned(str(tmp_path / "parquet"), WORLD, simplify=True)
    # one chunk, counted from the fragments read back from every file
    assert gen._get_peak_resident_frag_bytes() == layer

    # chunks and buckets of those files change no row and no tile
    budget = 1_000_000
    gen._reset_peak_resident_frag_bytes()
    gen.generate_parquet_native_partitioned(
        str(tmp_path / "parquet_chunks"), WORLD, simplify=True, max_batch_bytes=budget
    )
    assert 0 < 3 * gen._get_peak_resident_frag_bytes() <= budget < layer
    assert canon_rows(tmp_path / "parquet_chunks") == canon_rows(tmp_path / "parquet")
    _pbf(gen, tmp_path / "pbf_buckets", budget)
    assert gen._last_bucket_count() > 1
    assert _tile_bytes(tmp_path / "pbf_buckets") == _tile_bytes(tmp_path / "pbf_whole")
    assert _shard_files(gen) == files


# ---------------------------------------------------------------------------
# The fragment folder is the generator's own; a failed ingest is final
# ---------------------------------------------------------------------------

import shutil

_CELLS = [["layer_type", "cells"]]


def _add_cells(gen, path: Path, ring_col=None) -> int:
    return gen.add_parquet_polygons(
        str(path), "cell_id", "vertex_x", "vertex_y", "cells", WORLD, 1.0, ring_col=ring_col
    )


def _cell_tags(n: int) -> dict[int, list[list[str]]]:
    return {c: _CELLS + [["cell_id", f"cell-{c:05d}"]] for c in range(n)}


def test_a_left_over_fragment_folder_is_never_adopted(tmp_path):
    # complete shard files holding fragments, as a killed process leaves them
    stale = _points_gen(tmp_path / "stale", n=2_000)
    stale_shards = _shard_files(stale)
    assert stale_shards

    # every name a generator of this process could take next without a nonce:
    # `microjson_frags2d_<pid>_<generator number>`, the numbers after a probe's
    base = tmp_path / "frag"
    probe = _gen(tmp_path)
    pid, number = Path(probe._frag_dir()).name.split("_")[2:4]
    del probe
    gc.collect()
    left = [base / f"microjson_frags2d_{pid}_{int(number) + i}" for i in range(1, 9)]
    for d in left:
        d.mkdir(parents=True)
        for i, shard in enumerate(stale_shards):
            shutil.copyfile(shard, d / f"shard_{900 + i}.mf2d")
    left_names = sorted(p.name for p in left[0].glob("*.mf2d"))

    gen = _gen(tmp_path)
    d = Path(gen._frag_dir())
    assert d.parent == base and d not in left
    assert re.fullmatch(rf"microjson_frags2d_{pid}_\d+_[0-9a-f]+", d.name), d.name
    assert [p.name for p in d.glob("*.mf2d")] == ["shard_000.mf2d"]  # its own first file only

    # its output holds its own features only: the same as in a folder of its own
    cells = polygons_table(tmp_path / "in" / "cells.parquet", n_cells=100)
    assert _add_cells(gen, cells) == 100
    ref = _gen(tmp_path / "ref")
    assert _add_cells(ref, cells) == 100
    tiles, rows = _outputs(gen, tmp_path / "out")
    assert (tiles, rows) == _outputs(ref, tmp_path / "ref")
    _assert_tags(tiles, rows, _cell_tags(100))

    # removing its folder leaves the others as they were
    del gen
    gc.collect()
    assert not d.exists()
    assert all(sorted(p.name for p in e.glob("*.mf2d")) == left_names for e in left)


def _first_id_returns_at_the_end(path: Path) -> Path:
    """``polygons_table``'s 400 cells (3,600 rows), then two more rows of the
    first cell: not one run of rows per id, which the reader's last batch shows,
    after the batches before it were written."""
    table = pq.read_table(polygons_table(path))
    pq.write_table(pa.concat_tables([table, table.slice(0, 2)]), path)
    return path


def _usable_check_calls(gen, folder: Path) -> dict:
    """One call of every ingest and every generate method."""
    points = points_table(folder / "in" / "p.parquet", n=1_000)
    cells = polygons_table(folder / "in" / "cells.parquet", n_cells=20)
    geojson = json.dumps(_feature_collection(0, 30))
    (folder / "in" / "f.geojson").write_text(geojson)
    out = folder / "out"
    return {
        "add_parquet_points": lambda: _add_points(gen, points),
        "add_parquet_polygons": lambda: _add_cells(gen, cells),
        "add_geojson": lambda: gen.add_geojson(geojson, WORLD),
        "add_geojson_files": lambda: gen.add_geojson_files([str(folder / "in" / "f.geojson")], WORLD),
        "add_feature": lambda: gen.add_feature(
            {"xy": [0.5, 0.5], "geom_type": 1, "min_x": 0.5, "min_y": 0.5, "max_x": 0.5, "max_y": 0.5}
        ),
        "generate_pbf": lambda: _pbf(gen, out / "pbf", None),
        "generate_parquet_native": lambda: gen.generate_parquet_native(str(out / "pq1"), WORLD),
        "generate_parquet_native_partitioned": lambda: gen.generate_parquet_native_partitioned(
            str(out / "pq2"), WORLD
        ),
        "generate_all": lambda: gen.generate_all(str(out / "pbf3"), str(out / "pq3"), WORLD),
        "_collect_parquet_data": lambda: gen._collect_parquet_data(WORLD),
        "_init_parquet_stream": lambda: gen._init_parquet_stream(),
    }


def test_a_failed_ingest_makes_the_generator_unusable(tmp_path):
    bad = _first_id_returns_at_the_end(tmp_path / "in" / "bad.parquet")
    good = polygons_table(tmp_path / "in" / "cells.parquet")
    gen = _gen(tmp_path / "failed")
    with pytest.raises(ValueError, match="not consecutive") as first:
        _add_cells(gen, bad)

    # the corrected table into the same generator: refused, as is every later
    # call, since the failed call's fragments are in its folder
    with pytest.raises(RuntimeError) as retry:
        _add_cells(gen, good)
    msg = str(retry.value)
    assert "unusable after a failed ingest" in msg
    assert str(first.value) in msg  # quotes the first failure
    assert "create a new" in msg.lower()
    for name, call in _usable_check_calls(gen, tmp_path / "calls").items():
        with pytest.raises(RuntimeError, match="unusable after a failed ingest") as later:
            call()
        assert str(first.value) in str(later.value), name

    # dropping it still removes its folder (the tracebacks hold it too)
    d = Path(gen._frag_dir())
    del gen, call, first, retry, later
    gc.collect()
    assert not d.exists()

    # a new generator with the corrected table: every cell once
    fresh = _gen(tmp_path / "fresh")
    assert _add_cells(fresh, good) == 400
    tiles, rows = _outputs(fresh, tmp_path / "fresh")
    _assert_tags(tiles, rows, _cell_tags(400))
    assert len(_row_tags(rows)) == 400


def test_an_error_before_any_write_leaves_the_generator_usable(tmp_path):
    path = polygons_table(tmp_path / "in" / "cells.parquet", ring_col=True)
    table = pq.read_table(path)
    i = table.schema.get_field_index("label_id")
    pq.write_table(table.set_column(i, "label_id", table.column("label_id").cast(pa.float32())), path)

    gen = _gen(tmp_path / "gen")
    with pytest.raises(ValueError, match="unsupported type"):
        _add_cells(gen, path, ring_col="label_id")
    # the same generator takes the table without the ring column, as a new one does
    assert _add_cells(gen, path) == 400
    ref = _gen(tmp_path / "ref")
    assert _add_cells(ref, path) == 400
    tiles, rows = _outputs(gen, tmp_path / "gen")
    assert (tiles, rows) == _outputs(ref, tmp_path / "ref")
    _assert_tags(tiles, rows, _cell_tags(400))


@pytest.mark.parametrize("kind", ["points", "polygons", "geojson_files", "geojson"])
def test_a_failed_fragment_write_is_an_oserror_and_final(tmp_path, kind):
    # a rotate limit at which the ingest fills about 2,000 shard files
    probe = _gen(tmp_path / "probe")
    probe._set_shard_rotate_bytes(ROTATE_OFF)
    _ingest(probe, kind, tmp_path / "probe")
    limit = max(1, _layer_estimate(probe, tmp_path / "probe") // 2_000)

    gen = _gen(tmp_path / "gen")
    gen._set_shard_rotate_bytes(limit)
    # a folder where the 500th shard file is to go: creating that file fails
    # part way through the call, after the call's first files were written
    # (its writers take the ids up to the thread count plus one at its start)
    blocked = Path(gen._frag_dir()) / "shard_500.mf2d"
    blocked.mkdir()
    with pytest.raises(OSError) as err:
        _ingest(gen, kind, tmp_path / "gen")
    assert "shard_500.mf2d" in str(err.value)  # the file, then the cause
    assert len(_shard_files(gen)) > 100

    with pytest.raises(RuntimeError, match="unusable after a failed ingest") as later:
        _ingest(gen, kind, tmp_path / "gen")
    assert "shard_500.mf2d" in str(later.value)
    with pytest.raises(RuntimeError, match="unusable after a failed ingest"):
        _pbf(gen, tmp_path / "pbf", None)
