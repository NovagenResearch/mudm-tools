"""Tests for the OME-Zarr volume writer, reader and describer (invented data)."""

from __future__ import annotations

import json
from math import ceil

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from mudm_tools.tiling3d import (  # noqa: E402
    OME_ZARR_MEDIA_TYPE,
    describe_ome_zarr,
    read_ome_zarr_level,
    write_ome_zarr_volume,
)
from mudm_tools.tiling3d.volume_tiles import downsample, max_zoom_for  # noqa: E402

BRICK = (32, 32, 32)
STORE = "volume/volume.ome.zarr"


@pytest.fixture
def cubes():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (30, 70, 100), dtype=np.uint8)
    a[:, :, :32] = 0
    return a, (255 - a).astype(np.uint8)


@pytest.fixture
def written(tmp_path, cubes):
    a, b = cubes
    ds = tmp_path / "ds"
    assets = write_ome_zarr_volume(
        ds, {"alpha": a, "beta": b}, windows={"alpha": (0, 1), "beta": (0, 2)},
        spacing=(0.9, 0.9, 2.0), brick=BRICK,
    )
    return ds, assets


def _attrs(ds):
    return json.loads((ds / STORE / "zarr.json").read_text())["attributes"]


def test_store_is_ome_zarr_0_5(written):
    ds, _ = written
    attrs = _attrs(ds)
    ome = attrs["ome"]
    assert ome["version"] == "0.5"
    ms = ome["multiscales"][0]
    assert [a["name"] for a in ms["axes"]] == ["c", "z", "y", "x"]
    assert [a["type"] for a in ms["axes"]] == ["channel", "space", "space", "space"]
    assert [a.get("unit") for a in ms["axes"]] == [None, "millimeter", "millimeter", "millimeter"]
    k = max_zoom_for((100, 70, 30), BRICK)
    assert len(ms["datasets"]) == k + 1
    for i, d in enumerate(ms["datasets"]):
        assert d["path"] == str(i)
        sc, tr = d["coordinateTransformations"]
        assert sc["type"] == "scale" and tr["type"] == "translation"
        assert sc["scale"] == pytest.approx([1, 2.0 * 2**i, 0.9 * 2**i, 0.9 * 2**i])
        assert tr["translation"] == pytest.approx(
            [0, 2.0 * (2**i - 1) / 2, 0.9 * (2**i - 1) / 2, 0.9 * (2**i - 1) / 2]
        )
    assert ms["type"] == "mean"
    assert ms["name"] == "volume"
    ch = ome["omero"]["channels"]
    assert ch[0]["label"] == "alpha" and ch[0]["color"] == "ffffff" and ch[0]["active"] is True
    assert ch[0]["window"] == {"min": 0, "max": 255, "start": 0, "end": 255}
    assert ch[1]["color"] == "00ffff" and ch[1]["active"] is False
    assert attrs["mudm"]["ranges"] == "mudm/ranges"


def test_levels_match_the_brick_pyramid(written, cubes):
    ds, assets = written
    k = max_zoom_for((100, 70, 30), BRICK)
    root = zarr.open_group(ds / STORE, mode="r")
    for c, cube in enumerate(cubes):
        levels = {k: cube}
        for z in range(k - 1, -1, -1):
            levels[z] = downsample(levels[z + 1])
        for zoom in range(k + 1):
            got = read_ome_zarr_level(ds, assets[c], zoom)
            assert np.array_equal(got, levels[zoom])
    for i in range(k + 1):
        arr = root[str(i)]
        n = levels[k - i].shape
        assert arr.shape == (2,) + n
        chunk = (1,) + tuple(min(32, s) for s in n)
        assert arr.chunks == chunk
        assert arr.shards == (1,) + tuple(ceil(s / 32) * min(32, s) for s in n)


def test_ranges_hold_each_chunks_min_and_max(written, cubes):
    ds, assets = written
    k = max_zoom_for((100, 70, 30), BRICK)
    for i in range(k + 1):
        zoom = k - i
        r = zarr.open_array(ds / STORE / "mudm" / "ranges" / str(i), mode="r")[...]
        for c in range(2):
            level = read_ome_zarr_level(ds, assets[c], zoom)
            cz, cy, cx = (min(32, s) for s in level.shape)
            gz, gy, gx = (ceil(s / m) for s, m in zip(level.shape, (cz, cy, cx)))
            assert r.shape == (2, gz, gy, gx, 2) and r.dtype == np.uint8
            for z in range(gz):
                for y in range(gy):
                    for x in range(gx):
                        sub = level[z * cz:(z + 1) * cz, y * cy:(y + 1) * cy, x * cx:(x + 1) * cx]
                        assert r[c, z, y, x].tolist() == [sub.min(), sub.max()]


def test_assets_describe_the_channels(written):
    _, assets = written
    assert len(assets) == 2
    for i, a in enumerate(assets):
        assert a["role"] == "raster"
        assert a["href"] == "volume/volume.ome.zarr"
        assert a["media_type"] == OME_ZARR_MEDIA_TYPE
        assert a["mudm:channel_index"] == i
        assert a["is_default"] is (i == 0)
    assert [a["channel"] for a in assets] == ["alpha", "beta"]
    assert [a["title"] for a in assets] == ["alpha", "beta"]
    assert assets[0]["mudm:window"] == [0.0, 1.0]
    assert assets[1]["mudm:window"] == [0.0, 2.0]


def test_unsharded_store_writes_a_file_per_chunk(tmp_path, cubes):
    # zarr-python leaves all-fill chunks unwritten, so use a cube without zeros
    a = np.maximum(cubes[0], 1)
    kw = dict(windows={"alpha": (0, 1)}, spacing=(1, 1, 1), brick=BRICK)
    ds1, ds2 = tmp_path / "u", tmp_path / "s"
    write_ome_zarr_volume(ds1, {"alpha": a}, shard=False, **kw)
    write_ome_zarr_volume(ds2, {"alpha": a}, shard=True, **kw)
    files = [p for p in (ds1 / STORE / "0" / "c" / "0").rglob("*") if p.is_file()]
    assert len(files) == ceil(30 / 32) * ceil(70 / 32) * ceil(100 / 32)
    files = [p for p in (ds2 / STORE / "0" / "c").rglob("*") if p.is_file()]
    assert [p.relative_to(ds2 / STORE / "0" / "c").as_posix() for p in files] == ["0/0/0/0"]


def _mean_down(cube):
    pad = [(0, n % 2) for n in cube.shape]
    c = np.pad(cube, pad, mode="edge")
    z, y, x = (n // 2 for n in c.shape)
    sums = c.reshape(z, 2, y, 2, x, 2).sum(axis=(1, 3, 5), dtype=np.uint32)
    return np.rint(sums / 8.0).astype(np.uint16)


def test_uint16_keeps_its_values_and_window(tmp_path):
    rng = np.random.default_rng(3)
    w = rng.integers(60000, 65536, (20, 40, 50), dtype=np.uint16)
    w[:8, :8, :8] = np.linspace(300, 511, 512).astype(np.uint16).reshape(8, 8, 8)
    ds = tmp_path / "ds"
    # numpy scalars are accepted for the window
    assets = write_ome_zarr_volume(
        ds, {"w": w}, windows={"w": (np.uint16(100), np.int64(4000))}, spacing=(1, 1, 1), brick=BRICK
    )
    k = max_zoom_for((50, 40, 20), BRICK)
    levels = {k: w}
    for z in range(k - 1, -1, -1):
        levels[z] = _mean_down(levels[z + 1])
    for zoom in range(k + 1):
        got = read_ome_zarr_level(ds, assets[0], zoom)
        assert got.dtype == np.uint16 and np.array_equal(got, levels[zoom])
    win = _attrs(ds)["ome"]["omero"]["channels"][0]["window"]
    assert win == {"min": 0, "max": 65535, "start": 100.0, "end": 4000.0}
    assert assets[0]["mudm:window"] == [100.0, 4000.0]
    r = zarr.open_array(ds / STORE / "mudm" / "ranges" / "0", mode="r")[...]
    sub = w[:32, :32, :32]
    assert r[0, 0, 0, 0].tolist() == [int(sub.min()) // 256, int(sub.max()) // 256]
    corner = w[:8, :8, :8]
    assert int(corner.max()) == 511 and int(corner.max()) // 256 == 1  # floor, not rounding
    small = tmp_path / "small"
    write_ome_zarr_volume(
        small, {"w": np.full((4, 4, 4), 511, np.uint16)}, windows={"w": (0, 600)}, spacing=(1, 1, 1)
    )
    r = zarr.open_array(small / STORE / "mudm" / "ranges" / "0", mode="r")[...]
    assert r[0, 0, 0, 0].tolist() == [1, 1]


@pytest.mark.parametrize("bad", [(float("nan"), 1), (5, 5), (4000, 100), (0, float("inf"))])
def test_bad_window_raises_before_the_folder_changes(tmp_path, bad):
    ds = tmp_path / "ds"
    keep = ds / "volume" / "volume.ome.zarr"
    keep.mkdir(parents=True)
    (keep / "marker.txt").write_text("keep")
    with pytest.raises(ValueError, match="window"):
        write_ome_zarr_volume(
            ds, {"w": np.ones((4, 4, 4), np.uint16)}, windows={"w": bad}, spacing=(1, 1, 1)
        )
    assert (keep / "marker.txt").read_text() == "keep"


def test_equal_window_is_accepted_for_uint8(tmp_path):
    (asset,) = write_ome_zarr_volume(
        tmp_path / "ds", {"w": np.ones((4, 4, 4), np.uint8)}, windows={"w": (7.0, 7.0)}, spacing=(1, 1, 1)
    )
    assert asset["mudm:window"] == [7.0, 7.0]


def test_all_zero_only_channel_has_its_ranges_chunks(tmp_path):
    ds = tmp_path / "ds"
    write_ome_zarr_volume(
        ds, {"zero": np.zeros((30, 70, 100), np.uint8)}, windows={"zero": (0, 1)}, spacing=(1, 1, 1), brick=BRICK
    )
    k = max_zoom_for((100, 70, 30), BRICK)
    for i in range(k + 1):
        assert (ds / STORE / "mudm" / "ranges" / str(i) / "c" / "0" / "0" / "0" / "0" / "0").is_file()


def test_all_zero_channel_still_has_its_ranges_chunks(tmp_path, cubes):
    ds = tmp_path / "ds"
    write_ome_zarr_volume(
        ds, {"zero": np.zeros_like(cubes[0]), "alpha": cubes[0]},
        windows={"zero": (0, 1), "alpha": (0, 1)}, spacing=(1, 1, 1), brick=BRICK,
    )
    k = max_zoom_for((100, 70, 30), BRICK)
    for i in range(k + 1):
        assert (ds / STORE / "mudm" / "ranges" / str(i) / "c" / "0" / "0" / "0" / "0" / "0").is_file()


def _rank_store(tmp_path, name, shape, axes):
    g = zarr.open_group(tmp_path / name, mode="w")
    arr = g.create_array("0", shape=shape, chunks=shape, dtype="uint8", dimension_names=[a["name"] for a in axes])
    data = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
    arr[...] = data
    g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": axes, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(shape)}]}]}]}
    return data


def test_read_level_on_rank_5_and_rank_3_stores(tmp_path):
    sp = [{"name": n, "type": "space"} for n in "zyx"]
    ch = {"name": "c", "type": "channel"}
    tm = {"name": "t", "type": "time"}
    data = _rank_store(tmp_path, "r5", (1, 2, 3, 4, 5), [tm, ch] + sp)
    d = describe_ome_zarr(tmp_path / "r5", "r5")
    for i, asset in enumerate(d["assets"]):
        got = read_ome_zarr_level(tmp_path, asset, 0)
        assert np.array_equal(got, data[0, i])
    data3 = _rank_store(tmp_path, "r3", (3, 4, 5), sp)
    (asset,) = describe_ome_zarr(tmp_path / "r3", "r3")["assets"]
    assert np.array_equal(read_ome_zarr_level(tmp_path, asset, 0), data3)
    assert np.array_equal(read_ome_zarr_level(tmp_path, {**asset, "mudm:channel_index": 1}, 0), data3)
    _rank_store(tmp_path, "t2", (2, 1, 3, 4, 5), [tm, ch] + sp)
    with pytest.raises(ValueError, match="time axis"):
        read_ome_zarr_level(tmp_path, {"href": "t2"}, 0)


def test_rejects_bad_channels(tmp_path):
    ok = np.zeros((4, 4, 4), np.uint8)
    kw = dict(spacing=(1, 1, 1))
    d = tmp_path / "d"
    with pytest.raises(ValueError):
        write_ome_zarr_volume(d, {"a": ok, "b": np.zeros((4, 4, 5), np.uint8)}, windows={"a": (0, 1), "b": (0, 1)}, **kw)
    with pytest.raises(ValueError):
        write_ome_zarr_volume(d, {"a": ok, "b": ok.astype(np.uint16)}, windows={"a": (0, 1), "b": (0, 1)}, **kw)
    with pytest.raises(ValueError):
        write_ome_zarr_volume(d, {"a": ok.astype(np.float32)}, windows={"a": (0, 1)}, **kw)
    with pytest.raises(ValueError):
        write_ome_zarr_volume(d, {"a/b": ok}, windows={"a/b": (0, 1)}, **kw)
    with pytest.raises(ValueError):
        write_ome_zarr_volume(d, {"a": ok}, windows={}, **kw)


def test_compress_false_writes_bytes_codec_only(tmp_path, cubes):
    a, _ = cubes
    ds = tmp_path / "ds"
    write_ome_zarr_volume(
        ds, {"alpha": a}, windows={"alpha": (0, 1)}, spacing=(1, 1, 1), brick=BRICK, compress=False
    )
    meta = json.loads((ds / STORE / "0" / "zarr.json").read_text())
    (sharding,) = meta["codecs"]
    assert sharding["name"] == "sharding_indexed"
    assert sharding["configuration"]["codecs"] == [{"name": "bytes"}]


def test_describe_ome_zarr_reads_the_written_store(written):
    ds, _ = written
    d = describe_ome_zarr(ds / STORE, STORE)
    assert [a["channel"] for a in d["assets"]] == ["alpha", "beta"]
    assert all(a["href"] == STORE and a["media_type"] == OME_ZARR_MEDIA_TYPE for a in d["assets"])
    assert d["multiscale"]["transformationMatrix"] == [
        [0.9, 0, 0, 0], [0, 0.9, 0, 0], [0, 0, 2.0, 0], [0, 0, 0, 1]
    ]
    assert d["multiscale"]["axes"][0]["name"] == "x"
    assert d["volume_size_vx"] == [100, 70, 30]
    assert d["bounds3d"] == pytest.approx(
        [-0.5 * 0.9, -0.5 * 0.9, -0.5 * 2.0, 99.5 * 0.9, 69.5 * 0.9, 29.5 * 2.0]
    )


def _hand(tmp_path, name, shape, axes, *, ms_extra=None, zarr_format=3):
    g = zarr.open_group(tmp_path / name, mode="w", zarr_format=zarr_format)
    if zarr_format == 3:
        g.create_array("0", shape=shape, chunks=shape, dtype="uint8")
        ms = {
            "axes": axes,
            "datasets": [{"path": "0", "coordinateTransformations": [
                {"type": "scale", "scale": [1, 2, 1, 1][-len(shape):]},
                {"type": "translation", "translation": [0, 5, 6, 7][-len(shape):]},
            ]}],
        }
        ms.update(ms_extra or {})
        g.attrs["ome"] = {"version": "0.5", "multiscales": [ms]}
    return tmp_path / name


def test_describe_ome_zarr_composes_transforms(tmp_path):
    sp = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
    axes = [{"name": "c", "type": "channel"}] + sp
    p = _hand(tmp_path, "a", (1, 4, 4, 4), axes, ms_extra={"coordinateTransformations": [
        {"type": "scale", "scale": [1, 2, 2, 2]}, {"type": "translation", "translation": [0, 1, 1, 1]}]})
    d = describe_ome_zarr(p, "a")
    m = d["multiscale"]["transformationMatrix"]
    assert [m[0][0], m[1][1], m[2][2]] == [2, 2, 4]
    assert [m[0][3], m[1][3], m[2][3]] == [15, 13, 11]
    assert d["multiscale"]["axes"][0]["unit"] == "micrometer"

    p3 = _hand(tmp_path, "b", (4, 4, 4), sp)
    d3 = describe_ome_zarr(p3, "b")
    assert [a["channel"] for a in d3["assets"]] == ["c0"]
    assert d3["assets"][0]["mudm:channel_index"] == 0

    p5 = _hand(tmp_path, "c", (1, 1, 4, 4, 4), [{"name": "t", "type": "time"}] + axes)
    # rank-5 with a time axis of size 1 loads (scale vector lengths differ, so rewrite it)
    meta = json.loads((p5 / "zarr.json").read_text())
    meta["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"] = [
        {"type": "scale", "scale": [1, 1, 2, 1, 1]}]
    (p5 / "zarr.json").write_text(json.dumps(meta))
    assert len(describe_ome_zarr(p5, "c")["assets"]) == 1

    pt = _hand(tmp_path, "d", (2, 1, 4, 4, 4), [{"name": "t", "type": "time"}] + axes)
    with pytest.raises(ValueError):
        describe_ome_zarr(pt, "d")

    p2 = _hand(tmp_path, "e", (4, 4, 4), sp, zarr_format=2)
    with pytest.raises(ValueError):
        describe_ome_zarr(p2, "e")


def test_describe_ome_zarr_units_by_position_and_unique_channel_names(tmp_path):
    # Space axes named otherwise than z, y, x keep their units (taken by position), and a repeated omero label
    # becomes unique by the channel's index, so every asset names its own channel.
    axes = [{"name": "ch", "type": "channel"}, {"name": "depth", "type": "space", "unit": "micrometer"},
            {"name": "row", "type": "space", "unit": "nanometer"}, {"name": "col", "type": "space", "unit": "millimeter"}]
    p = _hand(tmp_path, "g", (4, 3, 4, 5), axes)
    meta = json.loads((p / "zarr.json").read_text())
    meta["attributes"]["ome"]["omero"] = {"channels": [{"label": "dapi"}, {"label": "dapi"}, {"label": "gfp"}, {"label": "dapi"}]}
    (p / "zarr.json").write_text(json.dumps(meta))
    d = describe_ome_zarr(p, "g")
    assert [(a["name"], a.get("unit")) for a in d["multiscale"]["axes"]] == [
        ("x", "millimeter"), ("y", "nanometer"), ("z", "micrometer")]
    assert [a["channel"] for a in d["assets"]] == ["dapi", "dapi-1", "gfp", "dapi-3"]
    assert [a["title"] for a in d["assets"]] == ["dapi", "dapi-1", "gfp", "dapi-3"]
    assert [a["mudm:channel_index"] for a in d["assets"]] == [0, 1, 2, 3]
