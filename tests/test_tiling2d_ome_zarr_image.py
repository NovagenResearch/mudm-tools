"""Tests for the OME-Zarr 2D image writer and readers (invented data)."""

from __future__ import annotations

import json
import shutil
import sys
import tracemalloc
from math import ceil

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from mudm_tools.tiling2d import (  # noqa: E402
    describe_ome_zarr_image,
    link_ome_zarr_image,
    open_ome_tiff,
    open_zarr_image,
    read_ome_zarr_region,
    write_ome_zarr_image,
)
from mudm_tools.tiling2d.ome_zarr_image import _image_meta, _level_shapes, _mean2  # noqa: E402
from mudm_tools.tiling3d.ome_zarr import OME_ZARR_MEDIA_TYPE, OMERO_COLORS  # noqa: E402

STORE = "raster/image.ome.zarr"
UM = 0.5
ROWS, COLS = 1301, 777
CHUNK, SHARD_CHUNKS = 64, 4
MIB = 1024 * 1024


def _ref_mean2(a: np.ndarray) -> np.ndarray:
    """Reference 2x2 mean over the last two axes, written independently of the writer."""
    pad = [(0, 0)] * (a.ndim - 2) + [(0, a.shape[-2] % 2), (0, a.shape[-1] % 2)]
    p = np.pad(a, pad, mode="edge")
    r, c = p.shape[-2] // 2, p.shape[-1] // 2
    lead = p.shape[:-2]
    if a.dtype == np.float32:
        q = p.astype(np.float64).reshape(lead + (r, 2, c, 2))
        return (q.sum(axis=(-3, -1)) / 4.0).astype(np.float32)
    s = p.reshape(lead + (r, 2, c, 2)).sum(axis=(-3, -1), dtype=np.uint32)
    return np.rint(s / 4.0).astype(a.dtype)


def _image():
    rng = np.random.default_rng(11)
    alpha = rng.integers(0, 4000, (ROWS, COLS), dtype=np.uint16)
    yy, xx = np.mgrid[0:ROWS, 0:COLS]
    beta = ((yy * 37 + xx * 11) % 9000 + rng.integers(0, 50, (ROWS, COLS))).astype(np.uint16)
    beta[:40] = 0
    zero = np.zeros((ROWS, COLS), np.uint16)
    return {"alpha": alpha, "beta": beta, "zero": zero}


@pytest.fixture(scope="module")
def image():
    return _image()


@pytest.fixture(scope="module")
def written(tmp_path_factory, image):
    ds = tmp_path_factory.mktemp("ds")
    assets = write_ome_zarr_image(
        ds,
        image,
        um_per_px=UM,
        windows={"alpha": (100, 3000)},
        colors={"zero": "ff8800"},
        default="beta",
        chunk=CHUNK,
        shard_chunks=SHARD_CHUNKS,
    )
    return ds, assets


def _group(ds, store=STORE):
    return json.loads((ds / store / "zarr.json").read_text())


def _array_meta(ds, i, store=STORE):
    return json.loads((ds / store / str(i) / "zarr.json").read_text())


def _files(path):
    return [p for p in path.rglob("*") if p.is_file()]


def _plane(n, value=7):
    return np.full((n, n), value, np.uint16)


def test_store_is_ome_zarr_0_5(written):
    ds, _ = written
    group = _group(ds)
    assert group["zarr_format"] == 3 and group["node_type"] == "group"
    ome = group["attributes"]["ome"]
    assert ome["version"] == "0.5"
    (ms,) = ome["multiscales"]
    assert [a["name"] for a in ms["axes"]] == ["c", "y", "x"]
    assert [a["type"] for a in ms["axes"]] == ["channel", "space", "space"]
    assert [a.get("unit") for a in ms["axes"]] == [None, "micrometer", "micrometer"]
    assert ms["type"] == "mean"
    assert ms["name"] == "image"
    assert ms["metadata"]["method"]
    assert len(ms["datasets"]) == len(_level_shapes(ROWS, COLS, CHUNK))
    for i, d in enumerate(ms["datasets"]):
        assert d["path"] == str(i)
        sc, tr = d["coordinateTransformations"]
        assert sc["type"] == "scale" and tr["type"] == "translation"
        assert sc["scale"] == pytest.approx([1, UM * 2**i, UM * 2**i])
        assert tr["translation"] == pytest.approx([0, UM * (2**i - 1) / 2, UM * (2**i - 1) / 2])
    channels = ome["omero"]["channels"]
    assert [c["label"] for c in channels] == ["alpha", "beta", "zero"]
    assert [c["active"] for c in channels] == [False, True, False]
    assert [c["color"] for c in channels] == [OMERO_COLORS[1], "ffffff", "ff8800"]
    for c in channels:
        assert set(c["window"]) == {"min", "max", "start", "end"}


def test_array_metadata(written):
    ds, _ = written
    meta = _array_meta(ds, 0)
    assert meta["zarr_format"] == 3 and meta["node_type"] == "array"
    assert meta["shape"] == [3, ROWS, COLS]
    assert meta["data_type"] == "uint16"
    assert meta["dimension_names"] == ["c", "y", "x"]
    assert meta["fill_value"] == 0
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [1, 256, 256]
    assert meta["chunk_key_encoding"]["configuration"]["separator"] == "/"
    (sharding,) = meta["codecs"]
    assert sharding["name"] == "sharding_indexed"
    conf = sharding["configuration"]
    assert conf["chunk_shape"] == [1, 64, 64]
    inner = conf["codecs"]
    assert [c["name"] for c in inner] == ["bytes", "blosc"]
    assert inner[0].get("configuration", {}).get("endian", "little") == "little"
    blosc = inner[1]["configuration"]
    assert blosc["cname"] == "zstd" and blosc["clevel"] == 5 and blosc["shuffle"] == "shuffle"
    assert [c["name"] for c in conf["index_codecs"]] == ["bytes", "crc32c"]
    assert conf["index_location"] == "start"


def test_levels_are_the_2x2_mean(written, image):
    ds, _ = written
    shapes = _level_shapes(ROWS, COLS, CHUNK)
    assert shapes == [(1301, 777), (651, 389), (326, 195), (163, 98), (82, 49), (41, 25)]
    root = zarr.open_group(ds / STORE, mode="r")
    assert sorted(k for k in root.array_keys()) == sorted(str(i) for i in range(len(shapes)))
    levels = [np.asarray(root[str(i)][...]) for i in range(len(shapes))]
    assert np.array_equal(levels[0], np.stack(list(image.values())))
    for i, (r, c) in enumerate(shapes):
        assert levels[i].shape == (3, r, c) and levels[i].dtype == np.uint16
    for i in range(len(shapes) - 1):
        assert np.array_equal(levels[i + 1], _ref_mean2(levels[i])), f"dataset {i + 1}"
    assert max(levels[-1].shape[1:]) <= CHUNK
    last = root[str(len(shapes) - 1)]
    assert last.shards == last.chunks == (1, 41, 25)
    # the helper itself rounds halves to even as np.rint does, over every remainder of the sum
    sums = np.concatenate([np.arange(0, 1024), np.arange(4 * 65535 - 1024, 4 * 65535 + 1)])
    quads = np.zeros((2, 2 * sums.size), np.uint16)
    rest = sums.copy()
    for k in range(4):
        part = np.minimum(rest, 65535)
        quads[k // 2, k % 2 :: 2] = part
        rest -= part
    assert np.array_equal(_mean2(quads)[0], np.rint(sums / 4.0).astype(np.uint16))


def test_shard_files_all_exist(written):
    ds, _ = written
    root = zarr.open_group(ds / STORE, mode="r")
    for i, (r, c) in enumerate(_level_shapes(ROWS, COLS, CHUNK)):
        arr = root[str(i)]
        _, sr, sc = arr.shards
        grid = ceil(r / sr) * ceil(c / sc)
        assert len(_files(ds / STORE / str(i) / "c")) == 3 * grid, f"dataset {i}"
        assert len(_files(ds / STORE / str(i) / "c" / "2")) == grid, (
            f"all-zero channel, dataset {i}"
        )


def test_small_image_is_one_level(tmp_path):
    rng = np.random.default_rng(5)
    a = rng.integers(0, 65536, (100, 70), dtype=np.uint16)
    b = rng.integers(0, 65536, (100, 70), dtype=np.uint16)
    ds = tmp_path / "ds"
    assets = write_ome_zarr_image(ds, {"a": a, "b": b}, um_per_px=1.0)
    assert len(_group(ds)["attributes"]["ome"]["multiscales"][0]["datasets"]) == 1
    meta = _array_meta(ds, 0)
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [1, 100, 70]
    assert meta["codecs"][0]["configuration"]["chunk_shape"] == [1, 100, 70]
    assert not (ds / STORE / "1").exists()
    assert len(_files(ds / STORE / "0" / "c")) == 2
    root = zarr.open_group(ds / STORE, mode="r")
    assert np.array_equal(root["0"][0], a) and np.array_equal(root["0"][1], b)
    assert [x["is_default"] for x in assets] == [True, False]
    assert [x["max_zoom"] for x in assets] == [0, 0]


def test_uint8_and_float32_keep_their_values(tmp_path):
    rng = np.random.default_rng(9)
    u8 = rng.integers(0, 256, (301, 201), dtype=np.uint8)
    u8[0, 0], u8[0, 1] = 0, 255
    ds8 = tmp_path / "u8"
    write_ome_zarr_image(ds8, {"u": u8}, um_per_px=1.0, chunk=64, shard_chunks=2)
    root = zarr.open_group(ds8 / STORE, mode="r")
    assert root["0"].dtype == np.uint8
    assert np.array_equal(root["0"][0], u8)
    assert np.array_equal(root["1"][0], _ref_mean2(u8))

    f = rng.normal(0, 1000, (301, 201)).astype(np.float32)
    f[5, 6] = -0.0
    f[7, 8] = np.float32(1e-40)  # subnormal
    f[9, 10] = np.float32(3e38)
    f[10, 11] = np.nan
    f[300, 200] = np.nan  # the last pixel on two odd sides, repeated by the padding
    dsf = tmp_path / "f"
    write_ome_zarr_image(dsf, {"f": f}, um_per_px=1.0, chunk=64, shard_chunks=2)
    root = zarr.open_group(dsf / STORE, mode="r")
    got = root["0"][0]
    assert got.dtype == np.float32
    # every bit, NaN and -0.0 included
    assert np.array_equal(got.view(np.uint32), f.view(np.uint32))
    level1 = root["1"][0]
    assert level1.dtype == np.float32
    # float32 sums of values near 1,000 carry rounding errors of about 1e-4
    np.testing.assert_allclose(level1, _ref_mean2(f), rtol=1e-6, atol=1e-3, equal_nan=True)
    assert np.argwhere(np.isnan(level1)).tolist() == [[5, 5], [150, 100]]
    # each NaN stays in the one pixel that covers it, down to the coarsest level
    nan_at = [[5, 5], [150, 100]]
    for i in range(2, len(_level_shapes(301, 201, 64))):
        nan_at = [[y // 2, x // 2] for y, x in nan_at]
        assert np.argwhere(np.isnan(root[str(i)][0])).tolist() == nan_at, f"dataset {i}"


def test_stack(tmp_path):
    rng = np.random.default_rng(13)
    a = rng.integers(0, 65536, (5, 300, 200), dtype=np.uint16)
    b = rng.integers(0, 65536, (5, 300, 200), dtype=np.uint16)
    ds = tmp_path / "ds"
    write_ome_zarr_image(
        ds, {"a": a, "b": b}, um_per_px=UM, z_spacing_um=2.0, chunk=64, shard_chunks=2
    )
    meta = _array_meta(ds, 0)
    assert meta["shape"] == [2, 5, 300, 200]
    assert meta["dimension_names"] == ["c", "z", "y", "x"]
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [1, 1, 128, 128]
    assert meta["codecs"][0]["configuration"]["chunk_shape"] == [1, 1, 64, 64]
    (ms,) = _group(ds)["attributes"]["ome"]["multiscales"]
    assert [a["name"] for a in ms["axes"]] == ["c", "z", "y", "x"]
    assert [a["type"] for a in ms["axes"]] == ["channel", "space", "space", "space"]
    assert [a.get("unit") for a in ms["axes"]] == [None] + ["micrometer"] * 3
    shapes = _level_shapes(300, 200, 64)
    assert len(ms["datasets"]) == len(shapes)
    for i, d in enumerate(ms["datasets"]):
        sc, tr = d["coordinateTransformations"]
        assert sc["scale"] == pytest.approx([1, 2.0, UM * 2**i, UM * 2**i])
        assert tr["translation"] == pytest.approx([0, 0, UM * (2**i - 1) / 2, UM * (2**i - 1) / 2])
    root = zarr.open_group(ds / STORE, mode="r")
    level = np.stack([a, b])
    assert np.array_equal(root["0"][...], level)
    for i, (r, c) in enumerate(shapes[1:], start=1):
        level = _ref_mean2(level)
        got = root[str(i)][...]
        assert got.shape == (2, 5, r, c)
        assert np.array_equal(got, level), f"dataset {i}"
        _, _, sr, sc = root[str(i)].shards
        assert len(_files(ds / STORE / str(i) / "c")) == 2 * 5 * ceil(r / sr) * ceil(c / sc)


def test_unsharded(tmp_path):
    rng = np.random.default_rng(17)
    a = rng.integers(0, 65536, (300, 200), dtype=np.uint16)
    zero = np.zeros((300, 200), np.uint16)
    ds = tmp_path / "ds"
    write_ome_zarr_image(ds, {"a": a, "zero": zero}, um_per_px=1.0, chunk=64, shard_chunks=None)
    meta = _array_meta(ds, 0)
    assert "sharding_indexed" not in [c["name"] for c in meta["codecs"]]
    assert [c["name"] for c in meta["codecs"]] == ["bytes", "blosc"]
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [1, 64, 64]
    root = zarr.open_group(ds / STORE, mode="r")
    level = np.stack([a, zero])
    for i, (r, c) in enumerate(_level_shapes(300, 200, 64)):
        cr, cc = min(64, r), min(64, c)
        assert root[str(i)].shards is None
        assert len(_files(ds / STORE / str(i) / "c")) == 2 * ceil(r / cr) * ceil(c / cc)
        assert np.array_equal(root[str(i)][...], level), f"dataset {i}"
        level = _ref_mean2(level)


def test_codecs(tmp_path):
    rng = np.random.default_rng(19)
    a = rng.integers(0, 65536, (130, 90), dtype=np.uint16)
    kw = dict(um_per_px=1.0, chunk=64, shard_chunks=2)
    write_ome_zarr_image(tmp_path / "g", {"a": a}, codec="gzip", **kw)
    inner = _array_meta(tmp_path / "g", 0)["codecs"][0]["configuration"]["codecs"]
    assert [c["name"] for c in inner] == ["bytes", "gzip"]
    assert inner[1]["configuration"]["level"] == 6
    write_ome_zarr_image(tmp_path / "n", {"a": a}, codec=None, **kw)
    inner = _array_meta(tmp_path / "n", 0)["codecs"][0]["configuration"]["codecs"]
    assert [c["name"] for c in inner] == ["bytes"]
    for d in ("g", "n"):
        assert np.array_equal(zarr.open_group(tmp_path / d / STORE, mode="r")["0"][0], a)
    write_ome_zarr_image(tmp_path / "ug", {"a": a}, codec="gzip", **{**kw, "shard_chunks": None})
    codecs = _array_meta(tmp_path / "ug", 0)["codecs"]
    assert [c["name"] for c in codecs] == ["bytes", "gzip"]
    with pytest.raises(ValueError, match="codec"):
        write_ome_zarr_image(tmp_path / "x", {"a": a}, codec="lz4", **kw)
    assert not (tmp_path / "x").exists()


def _assert_inside(w):
    """A window has end above start and lies inside min..max."""
    assert w["min"] <= w["start"] < w["end"] <= w["max"], w


def test_windows(tmp_path, written, image):
    ds, assets = written
    channels = _group(ds)["attributes"]["ome"]["omero"]["channels"]
    win = {c["label"]: c["window"] for c in channels}
    by_name = {a["channel"]: a for a in assets}
    # a given window, uint16
    assert win["alpha"] == {"min": 0, "max": 65535, "start": 100.0, "end": 3000.0}
    assert by_name["alpha"]["mudm:window"] == [100.0, 3000.0]
    # computed: the image is below 2,048 pixels a side, so from dataset 0
    beta = image["beta"]
    lo, hi = np.percentile(beta[beta != 0], [1, 99.9])
    assert (win["beta"]["start"], win["beta"]["end"]) == pytest.approx((lo, hi))
    assert (win["beta"]["min"], win["beta"]["max"]) == (0, 65535)
    assert by_name["beta"]["mudm:window"] == pytest.approx([lo, hi])
    # all zero: the data type's range
    assert win["zero"] == {"min": 0, "max": 65535, "start": 0, "end": 65535}
    assert by_name["zero"]["mudm:window"] == [0, 65535]

    # an image of 2,600 rows: the coarsest dataset with a side of at least 1,024 is dataset 1 (1,300 rows)
    rng = np.random.default_rng(23)
    f = rng.normal(50, 20, (2600, 300)).astype(np.float32)
    f[:100] = 0
    f[200:210, 10:20] = np.nan
    u = rng.integers(0, 3000, (2600, 300), dtype=np.uint16)
    zf = np.zeros((2600, 300), np.float32)
    big = tmp_path / "big"
    big_assets = write_ome_zarr_image(
        big, {"f": f, "zf": zf}, um_per_px=1.0, chunk=256, shard_chunks=2
    )
    assert _level_shapes(2600, 300, 256)[1] == (1300, 150)
    level = zarr.open_group(big / STORE, mode="r")["1"][0]
    vals = level[(level != 0) & ~np.isnan(level)]
    lo, hi = np.percentile(vals, [1, 99.9])
    channels = _group(big)["attributes"]["ome"]["omero"]["channels"]
    wf, wz = channels[0]["window"], channels[1]["window"]
    assert (wf["start"], wf["end"]) == pytest.approx((lo, hi))
    assert (wf["min"], wf["max"]) == pytest.approx((np.nanmin(level), np.nanmax(level)))
    assert big_assets[0]["mudm:window"] == pytest.approx([lo, hi])
    assert (wz["start"], wz["end"]) == (0, 1)
    assert (wz["min"], wz["max"]) == (0, 1)  # no spread to show: the fallback, as for start/end
    assert big_assets[1]["mudm:window"] == [0, 1]
    for w in (*win.values(), wf, wz):
        _assert_inside(w)
    write_ome_zarr_image(big, {"u": u}, um_per_px=1.0, chunk=256, shard_chunks=2)
    level = zarr.open_group(big / STORE, mode="r")["1"][0]
    lo, hi = np.percentile(level[level != 0], [1, 99.9])
    wu = _group(big)["attributes"]["ome"]["omero"]["channels"][0]["window"]
    assert (wu["start"], wu["end"]) == pytest.approx((lo, hi))
    assert (wu["min"], wu["max"]) == (0, 65535)

    # a given window, float32
    g = tmp_path / "given"
    (asset,) = write_ome_zarr_image(g, {"f": f[:300]}, um_per_px=1.0, windows={"f": (-5, 120.5)})
    wg = _group(g)["attributes"]["ome"]["omero"]["channels"][0]["window"]
    assert (wg["start"], wg["end"]) == (-5.0, 120.5)
    assert asset["mudm:window"] == [-5.0, 120.5]
    _assert_inside(wg)

    # uint8: omero start/end are 0..255 whatever is given; a given window stays in the asset only
    u8 = rng.integers(0, 200, (300, 200), dtype=np.uint8)
    for given in (None, {"u": (10, 2000)}):
        d = tmp_path / ("u8" if given is None else "u8given")
        (asset,) = write_ome_zarr_image(d, {"u": u8}, um_per_px=1.0, windows=given)
        w8 = _group(d)["attributes"]["ome"]["omero"]["channels"][0]["window"]
        assert w8 == {"min": 0, "max": 255, "start": 0, "end": 255}
        _assert_inside(w8)
        if given is None:
            assert "mudm:window" not in asset
        else:
            assert asset["mudm:window"] == [10.0, 2000.0]


def test_uint8_channels_are_shown_unstretched(tmp_path):
    rng = np.random.default_rng(31)
    rgb = {n: rng.integers(20, 200, (90, 70), dtype=np.uint8) for n in ("r", "g", "b")}
    windows = {"r": (0, 255), "g": (30, 180), "b": (5, 250)}
    for given in (None, windows):
        d = tmp_path / ("plain" if given is None else "given")
        write_ome_zarr_image(d, rgb, um_per_px=1.0, windows=given)
        channels = _group(d)["attributes"]["ome"]["omero"]["channels"]
        assert [c["window"]["start"] for c in channels] == [0, 0, 0]
        assert [c["window"]["end"] for c in channels] == [255, 255, 255]


def test_float32_flat_channels_get_a_window_inside_their_range(tmp_path):
    shape = (300, 200)
    low = np.zeros(shape, np.float32)
    low[:, 100:] = 0.25
    channels = {
        "zero": np.zeros(shape, np.float32),
        "flat": np.full(shape, 5.0, np.float32),
        "low": low,
        "nan": np.full(shape, np.nan, np.float32),
    }
    ds = tmp_path / "ds"
    assets = write_ome_zarr_image(ds, channels, um_per_px=1.0)
    win = {c["label"]: c["window"] for c in _group(ds)["attributes"]["ome"]["omero"]["channels"]}
    fallback = {"min": 0, "max": 1, "start": 0, "end": 1}
    # all zero: no non-zero pixel for percentiles, and the minimum equals the maximum (0)
    assert win["zero"] == fallback
    # constant 5.0: the percentiles have no spread (5..5), so start/end are 0..1; the minimum
    # equals the maximum (5), so min/max are 0..1 too
    assert win["flat"] == fallback
    # zeros and 0.25: start/end 0..1 as for the constant; the range 0..0.25 is widened to 0..1
    assert win["low"] == fallback
    # no finite pixel at all
    assert win["nan"] == fallback
    assert [a["mudm:window"] for a in assets] == [[0, 1]] * 4
    for w in win.values():
        _assert_inside(w)

    # a given window beyond the range widens min/max to contain it
    g = tmp_path / "given"
    write_ome_zarr_image(g, {"flat": channels["flat"]}, um_per_px=1.0, windows={"flat": (2, 8)})
    w = _group(g)["attributes"]["ome"]["omero"]["channels"][0]["window"]
    assert w == {"min": 0, "max": 8.0, "start": 2.0, "end": 8.0}
    u = tmp_path / "u16"
    write_ome_zarr_image(u, {"u": _plane(8)}, um_per_px=1.0, windows={"u": (-10, 70000)})
    w = _group(u)["attributes"]["ome"]["omero"]["channels"][0]["window"]
    assert w == {"min": -10.0, "max": 70000.0, "start": -10.0, "end": 70000.0}


def _sampled(count):
    """The slices a stack's window is computed from: up to 8, evenly spaced, first and last included."""
    used = np.unique(np.linspace(0, count - 1, min(count, 8)).round().astype(int))
    assert len(used) == min(count, 8) and used[0] == 0 and used[-1] == count - 1
    return used


def _banded_stack(rng, count):
    """Slice z holds values in z * 1,000 + 1..999 (and a zero border), so a window tells its slices."""
    stack = np.stack([z * 1000 + rng.integers(1, 1000, (64, 48)) for z in range(count)])
    stack = stack.astype(np.uint16)
    stack[:, :8] = 0
    return stack


def test_stack_window_comes_from_at_most_8_slices(tmp_path):
    rng = np.random.default_rng(37)
    assert _sampled(20).tolist() == [0, 3, 5, 8, 11, 14, 16, 19]
    for count in (20, 8, 3):
        stack = _banded_stack(rng, count)
        ds = tmp_path / f"s{count}"
        (asset,) = write_ome_zarr_image(ds, {"a": stack}, um_per_px=1.0, z_spacing_um=1.0)
        sample = stack[_sampled(count)]
        lo, hi = np.percentile(sample[sample != 0], [1, 99.9])
        w = _group(ds)["attributes"]["ome"]["omero"]["channels"][0]["window"]
        assert (w["start"], w["end"]) == pytest.approx((lo, hi)), f"{count} slices"
        assert asset["mudm:window"] == pytest.approx([lo, hi])
        if count > 8:  # all slices would give another window
            lo_all, hi_all = np.percentile(stack[stack != 0], [1, 99.9])
            assert abs(lo_all - lo) > 50 and abs(hi_all - hi) > 5


def test_stack_window_reads_only_the_sampled_slices(tmp_path, monkeypatch):
    from zarr.storage import LocalStore

    read = []
    real_get = LocalStore.get

    async def get(self, key, *args, **kwargs):
        read.append(key)
        return await real_get(self, key, *args, **kwargs)

    monkeypatch.setattr(LocalStore, "get", get)
    rng = np.random.default_rng(41)
    sources = [_RecordingSource(_banded_stack(rng, 20)) for _ in range(2)]
    # one level (64 x 48), so chunks are read back from the store only for the windows
    write_ome_zarr_image(
        tmp_path / "ds", {"a": sources[0], "b": sources[1]}, um_per_px=1.0, z_spacing_um=1.0
    )
    keys = [k.split("/") for k in read if k.startswith("0/c/")]  # 0/c/<c>/<z>/<y>/<x>
    used = _sampled(20).tolist()
    assert sorted({(int(k[2]), int(k[3])) for k in keys}) == [(c, z) for c in (0, 1) for z in used]
    for s in sources:  # every slice once while writing, none for the windows
        assert s.requests == [(64, 48)] * 20


def test_assets(written):
    _, assets = written
    assert [a["channel"] for a in assets] == ["alpha", "beta", "zero"]
    for i, a in enumerate(assets):
        assert a["role"] == "raster"
        assert a["href"] == "raster/image.ome.zarr"
        assert a["media_type"] == OME_ZARR_MEDIA_TYPE
        assert a["title"] == a["channel"]
        assert a["is_default"] is (a["channel"] == "beta")
        assert a["image_size_px"] == [777, 1301]
        assert a["max_zoom"] == ceil(np.log2(1301 / 256)) == 3
        assert a["mudm:channel_index"] == i
    assert [a["mudm:color"] for a in assets] == [OMERO_COLORS[1], "ffffff", "ff8800"]
    assert all("mudm:window" in a for a in assets)


def test_assets_colors_follow_the_palette(tmp_path):
    names = [f"c{i}" for i in range(9)]
    assets = write_ome_zarr_image(
        tmp_path / "ds",
        {n: _plane(8) for n in names},
        um_per_px=1.0,
        subdir="img",
        store_name="x.ome.zarr",
    )
    others = OMERO_COLORS[1:]
    assert [a["mudm:color"] for a in assets] == ["ffffff"] + [
        others[k % len(others)] for k in range(8)
    ]
    assert [a["href"] for a in assets] == ["img/x.ome.zarr"] * 9
    assert all("mudm:window" in a for a in assets)  # uint16: computed
    assert [a["max_zoom"] for a in assets] == [0] * 9
    (asset,) = write_ome_zarr_image(tmp_path / "w", {"w": _plane(1025)}, um_per_px=1.0)
    assert asset["max_zoom"] == 3


ABSOLUTE = "<an absolute folder beside the dataset>"  # replaced in the test by a tmp_path folder

BAD = {
    "no channels": dict(channels={}),
    "name not path-safe": dict(channels={"Bad name": _plane(8)}),
    "name with a slash": dict(channels={"a/b": _plane(8)}),
    "shapes differ": dict(channels={"a": _plane(8), "b": _plane(9)}),
    "types differ": dict(channels={"a": _plane(8), "b": _plane(8).astype(np.uint8)}),
    "int32": dict(channels={"a": _plane(8).astype(np.int32)}),
    "float64": dict(channels={"a": _plane(8).astype(np.float64)}),
    "1-D": dict(channels={"a": np.zeros(8, np.uint16)}),
    "4-D": dict(channels={"a": np.zeros((2, 2, 8, 8), np.uint16)}),
    "empty axis": dict(channels={"a": np.zeros((0, 8), np.uint16)}),
    "um_per_px zero": dict(um_per_px=0),
    "um_per_px negative": dict(um_per_px=-1.0),
    "um_per_px nan": dict(um_per_px=float("nan")),
    "stack without z spacing": dict(channels={"a": np.zeros((3, 8, 8), np.uint16)}),
    "plane with z spacing": dict(z_spacing_um=2.0),
    "z spacing zero": dict(channels={"a": np.zeros((3, 8, 8), np.uint16)}, z_spacing_um=0),
    "chunk zero": dict(chunk=0),
    "shard_chunks zero": dict(shard_chunks=0),
    "default not a channel": dict(default="b"),
    "color too short": dict(colors={"a": "fff"}),
    "color not hex": dict(colors={"a": "zzzzzz"}),
    "color for no channel": dict(colors={"b": "ffffff"}),
    "window nan": dict(windows={"a": (float("nan"), 1)}),
    "window infinite": dict(windows={"a": (0, float("inf"))}),
    "window equal": dict(windows={"a": (5, 5)}),
    "window reversed": dict(windows={"a": (4000, 100)}),
    "window three numbers": dict(windows={"a": (1, 2, 3)}),
    "window not numbers": dict(windows={"a": ("low", "high")}),
    "window for no channel": dict(windows={"b": (0, 1)}),
    "codec unknown": dict(codec="lzw"),
    "workers zero": dict(workers=0),
    "store_name empty": dict(store_name=""),
    "store_name dot": dict(store_name="."),
    "store_name dot-dot": dict(store_name=".."),
    "store_name with a separator": dict(store_name="x/image.ome.zarr"),
    "store_name absolute": dict(store_name="/image.ome.zarr"),
    "subdir empty": dict(subdir=""),
    "subdir dot": dict(subdir="."),
    "subdir dot-dot": dict(subdir=".."),
    "subdir climbing out": dict(subdir="a/../.."),
    "subdir empty segment": dict(subdir="raster//full"),
    "subdir with a backslash": dict(subdir="raster\\full"),
    "subdir absolute": dict(subdir=ABSOLUTE),
}


@pytest.mark.parametrize("case", list(BAD))
def test_bad_input_raises_before_the_folder_changes(tmp_path, case):
    ds = tmp_path / "ds"
    keep = ds / STORE
    keep.mkdir(parents=True)
    (keep / "marker.txt").write_text("keep")
    kw = {"channels": {"a": _plane(8)}, "um_per_px": 1.0, **BAD[case]}
    if kw.get("subdir") == ABSOLUTE:
        kw["subdir"] = str(tmp_path / "elsewhere")
    channels = kw.pop("channels")
    with pytest.raises(ValueError):
        write_ome_zarr_image(ds, channels, **kw)
    assert (keep / "marker.txt").read_text() == "keep"
    # nothing changed, inside the dataset folder or beside it
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "ds",
        "ds/raster",
        f"ds/{STORE}",
        f"ds/{STORE}/marker.txt",
    ]


def test_store_outside_the_dataset_folder_is_refused(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    (tmp_path / "outside").mkdir()
    (ds / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="subdir and store_name"):
        write_ome_zarr_image(ds, {"a": _plane(8)}, um_per_px=1.0, subdir="link")
    assert list((tmp_path / "outside").iterdir()) == []


def test_nested_subdir(tmp_path):
    a = np.arange(60 * 40, dtype=np.uint16).reshape(60, 40)
    ds = tmp_path / "ds"
    (asset,) = write_ome_zarr_image(ds, {"a": a}, um_per_px=1.0, subdir="raster/full")
    assert asset["href"] == "raster/full/image.ome.zarr"
    root = zarr.open_group(ds / asset["href"], mode="r")
    assert np.array_equal(root["0"][0], a)


class _RetypedSource:
    """A plane that declares uint16 but whose regions come back as int32."""

    shape = (40, 30)
    dtype = np.dtype(np.uint16)

    def __getitem__(self, key):
        return np.full(self.shape, 70000, np.int32)[key]  # would wrap to 4,464 if cast


def test_source_region_of_another_type_raises(tmp_path):
    with pytest.raises(ValueError, match="channel odd: .*int32.*uint16"):
        write_ome_zarr_image(
            tmp_path / "ds", {"good": _plane(40)[:, :30], "odd": _RetypedSource()}, um_per_px=1.0
        )


def test_store_folder_is_replaced(tmp_path):
    ds = tmp_path / "ds"
    rng = np.random.default_rng(29)
    first = {n: rng.integers(0, 65536, (200, 130), dtype=np.uint16) for n in ("a", "b")}
    write_ome_zarr_image(ds, first, um_per_px=1.0, chunk=64, shard_chunks=2)
    assert (ds / STORE / "2").exists()
    (ds / STORE / "stray.txt").write_text("old")
    second = rng.integers(0, 65536, (50, 40), dtype=np.uint16)
    write_ome_zarr_image(ds, {"c": second}, um_per_px=1.0, chunk=64, shard_chunks=2)
    assert sorted(p.name for p in (ds / STORE).iterdir()) == ["0", "zarr.json"]
    root = zarr.open_group(ds / STORE, mode="r")
    assert root["0"].shape == (1, 50, 40)
    assert np.array_equal(root["0"][0], second)
    assert [c["label"] for c in root.attrs["ome"]["omero"]["channels"]] == ["c"]


def test_only_a_store_or_an_empty_folder_is_replaced(tmp_path):
    ds = tmp_path / "ds"
    tiles = ds / "raster" / "nuclei"
    (tiles / "0" / "0").mkdir(parents=True)
    (tiles / "0" / "0" / "0.png").write_bytes(b"tile")
    before = sorted(str(p) for p in ds.rglob("*"))
    with pytest.raises(ValueError, match="nuclei"):
        write_ome_zarr_image(ds, {"a": _plane(40)}, um_per_px=1.0, store_name="nuclei")
    assert sorted(str(p) for p in ds.rglob("*")) == before
    assert (tiles / "0" / "0" / "0.png").read_bytes() == b"tile"

    # a file in the way is refused too, and kept
    (ds / "raster" / "image.ome.zarr").write_text("not a store")
    with pytest.raises(ValueError, match=r"image\.ome\.zarr"):
        write_ome_zarr_image(ds, {"a": _plane(40)}, um_per_px=1.0)
    assert (ds / "raster" / "image.ome.zarr").read_text() == "not a store"
    (ds / "raster" / "image.ome.zarr").unlink()

    # an empty folder is replaced, and so is a previous store (also one of Zarr v2)
    (ds / "raster" / "image.ome.zarr").mkdir()
    write_ome_zarr_image(ds, {"a": _plane(40)}, um_per_px=1.0)
    assert (ds / STORE / "zarr.json").is_file()
    shutil.rmtree(ds / STORE)
    zarr.open_group(ds / STORE, mode="w", zarr_format=2)
    write_ome_zarr_image(ds, {"a": _plane(40)}, um_per_px=1.0)
    assert (ds / STORE / "zarr.json").is_file() and not (ds / STORE / ".zgroup").exists()


class _RecordingSource:
    """A plane that records every region it is asked for."""

    def __init__(self, data: np.ndarray):
        self._data = data
        self.shape = data.shape
        self.dtype = data.dtype
        self.requests: list[tuple[int, int]] = []

    def __getitem__(self, key):
        part = self._data[key]
        self.requests.append(part.shape)
        return part


def test_lazy_source_is_read_in_regions_of_at_most_one_shard(tmp_path):
    rng = np.random.default_rng(31)
    data = rng.integers(0, 65536, (700, 500), dtype=np.uint16)
    sources = [_RecordingSource(data), _RecordingSource(data[::-1].copy())]
    ds = tmp_path / "ds"
    write_ome_zarr_image(
        ds, {"a": sources[0], "b": sources[1]}, um_per_px=1.0, chunk=64, shard_chunks=2
    )
    shard = 64 * 2
    for s in sources:
        assert s.requests
        assert all(len(r) == 2 and r[0] <= shard and r[1] <= shard for r in s.requests)
        assert len(s.requests) == ceil(700 / shard) * ceil(500 / shard)  # each region once
        assert sum(r[0] * r[1] for r in s.requests) == 700 * 500
    root = zarr.open_group(ds / STORE, mode="r")
    assert np.array_equal(root["0"][0], data)
    assert np.array_equal(root["0"][1], data[::-1])


class _GeneratedSource:
    """A uint16 plane whose values are computed from the region asked for; nothing is held."""

    def __init__(self, rows: int, columns: int, seed: int):
        self.shape = (rows, columns)
        self.dtype = np.dtype(np.uint16)
        self._seed = np.uint16(seed)

    def __getitem__(self, key):
        ys, xs = key
        r = np.arange(ys.start, ys.stop, dtype=np.uint16)
        c = np.arange(xs.start, xs.stop, dtype=np.uint16)
        return (r[:, None] * np.uint16(31)) ^ (c[None, :] * np.uint16(17) + self._seed)


def test_memory_is_bounded_by_shards_not_by_the_image(tmp_path):
    kw = dict(um_per_px=1.0, chunk=256, shard_chunks=4)
    # warm-up outside the measurement: zarr's event loop, codec pipeline and imports
    write_ome_zarr_image(tmp_path / "warm", {"w": _GeneratedSource(600, 600, 1)}, **kw)
    sources = {"a": _GeneratedSource(8192, 4096, 3), "b": _GeneratedSource(8192, 4096, 5)}
    shard_bytes = 1024 * 1024 * 2
    assert shard_bytes == 2 * MIB
    tracemalloc.start()
    try:
        write_ome_zarr_image(tmp_path / "ds", sources, **kw)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 10 * shard_bytes, f"peak {peak / MIB:.1f} MiB"
    root = zarr.open_group(tmp_path / "ds" / STORE, mode="r")
    assert np.array_equal(root["0"][1, 5000:5010, 3000:3020], sources["b"][5000:5010, 3000:3020])
    assert root["5"].shape == (2, 256, 128)


def test_workers_give_the_same_store(tmp_path, image):
    channels = {"alpha": image["alpha"], "beta": image["beta"]}
    kw = dict(um_per_px=UM, chunk=CHUNK, shard_chunks=2)
    a1 = write_ome_zarr_image(tmp_path / "one", channels, workers=1, **kw)
    a4 = write_ome_zarr_image(tmp_path / "four", channels, workers=4, **kw)
    assert a1 == a4
    assert _group(tmp_path / "one") == _group(tmp_path / "four")
    one = zarr.open_group(tmp_path / "one" / STORE, mode="r")
    four = zarr.open_group(tmp_path / "four" / STORE, mode="r")
    for i in range(len(_level_shapes(ROWS, COLS, CHUNK))):
        assert np.array_equal(one[str(i)][...], four[str(i)][...]), f"dataset {i}"


# --- readers ---------------------------------------------------------------------------------

FOREIGN_LABELS = ["Nuclei", "Marker A"]


def _foreign_levels(rows=150, columns=100, factor=2):
    """Two invented uint16 levels (2, rows, columns); level 1 takes every ``factor``-th pixel."""
    rng = np.random.default_rng(47)
    level0 = rng.integers(0, 65536, (2, rows, columns), dtype=np.uint16)
    return [level0, level0[:, ::factor, ::factor].copy()]


def _foreign(
    path, levels, *, zarr_format, orders=("F", "C"), unit="nanometer", scale=500.0, factor=2
):
    """An OME-Zarr image as another tool might write it: 0.4 on Zarr v2, or 0.5 on Zarr v3.

    Datasets ``s0`` and ``s1`` (chunks of 1 x 32 x 32 pixels), the second ``factor`` times coarser,
    with an OMERO block; on Zarr v2 the arrays have the memory ``orders`` given.
    """
    root = zarr.open_group(path, mode="w", zarr_format=zarr_format)
    datasets = []
    for i, level in enumerate(levels):
        kw = {"order": orders[i]} if zarr_format == 2 else {}
        arr = root.create_array(
            f"s{i}", shape=level.shape, dtype=level.dtype, chunks=(1, 32, 32), **kw
        )
        arr[...] = level
        f = factor**i
        s, t = scale * f, scale * (f - 1) / 2
        datasets.append(
            {
                "path": f"s{i}",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, s, s]},
                    {"type": "translation", "translation": [0.0, t, t]},
                ],
            }
        )
    space = {"type": "space", **({"unit": unit} if unit else {})}
    axes = [{"name": "c", "type": "channel"}, {"name": "y", **space}, {"name": "x", **space}]
    multiscale = {"name": "foreign", "axes": axes, "datasets": datasets}
    channels = [
        {"label": "Nuclei", "color": "0000FF", "active": True},
        {"label": "Marker A", "color": "00FF00", "active": False},
    ]
    for c, (start, end) in zip(channels, [(200, 9000), (50, 4000)]):
        c["window"] = {"min": 0, "max": 65535, "start": start, "end": end}
    attrs = {"multiscales": [multiscale], "omero": {"channels": channels}}
    if zarr_format == 2:
        multiscale["version"] = "0.4"
        root.attrs.update(attrs)
    else:
        root.attrs["ome"] = {"version": "0.5", **attrs}
    return path


def test_describe_a_written_store(tmp_path, written):
    ds, assets = written
    d = describe_ome_zarr_image(ds / STORE, STORE)
    assert d["assets"] == assets
    assert d["image_size_px"] == [COLS, ROWS]
    assert d["max_zoom"] == 3
    assert d["um_per_px"] == UM
    assert d["bounds"] == [0, 0, COLS * UM, ROWS * UM]
    assert d["origin_um"] == [0, 0]
    assert d["slice_count"] is None and d["z_spacing_um"] is None
    # href is copied as passed
    other = describe_ome_zarr_image(ds / STORE, "/stores/image.ome.zarr")
    assert other["assets"] == [{**a, "href": "/stores/image.ome.zarr"} for a in assets]

    rng = np.random.default_rng(43)
    u8 = {n: rng.integers(0, 256, (130, 90), dtype=np.uint8) for n in ("u", "v")}
    f32 = {n: rng.normal(0, 100, (130, 90)).astype(np.float32) for n in ("f", "g")}
    stack = {n: rng.integers(0, 65536, (5, 130, 90), dtype=np.uint16) for n in ("s", "t")}
    cases = {
        "u8": (u8, {}),
        "f32": (f32, {"windows": {"f": (-50, 75.5)}, "default": "g"}),
        "stack": (stack, {"z_spacing_um": 2.0}),
    }
    for key, (channels, kw) in cases.items():
        folder = tmp_path / key
        expected = write_ome_zarr_image(
            folder, channels, um_per_px=0.25, chunk=64, shard_chunks=2, **kw
        )
        got = describe_ome_zarr_image(folder / STORE, STORE)
        assert got["assets"] == expected, key
        assert got["image_size_px"] == [90, 130] and got["max_zoom"] == 0
        assert got["um_per_px"] == 0.25
        assert got["bounds"] == [0, 0, 90 * 0.25, 130 * 0.25]
        assert got["origin_um"] == [0, 0]
        if key == "stack":
            assert got["slice_count"] == 5 and got["z_spacing_um"] == 2.0
        else:
            assert got["slice_count"] is None and got["z_spacing_um"] is None
        if key == "u8":
            assert all("mudm:window" not in a for a in got["assets"])


def test_describe_reads_plain_json(tmp_path, written, monkeypatch):
    ds, assets = written
    v2 = _foreign(tmp_path / "v2.ome.zarr", _foreign_levels(), zarr_format=2)
    monkeypatch.setitem(sys.modules, "zarr", None)
    with pytest.raises(ImportError):
        import zarr as _  # noqa: F401
    assert describe_ome_zarr_image(ds / STORE, STORE)["assets"] == assets
    assert [a["channel"] for a in describe_ome_zarr_image(v2, "v2")["assets"]] == FOREIGN_LABELS


def _axes(letters, unit="micrometer"):
    kinds = {"t": "time", "c": "channel"}
    out = []
    for a in letters:
        axis = {"name": a, "type": kinds.get(a, "space")}
        if axis["type"] == "space" and unit is not None:
            axis["unit"] = unit
        out.append(axis)
    return out


def _hand(path, axes, shape, *, scale=None, translation=None, omero=None, dtype="uint16"):
    """A Zarr v3 OME-Zarr image group of plain JSON files, with no chunk at all."""
    path.mkdir(parents=True)
    transforms = [{"type": "scale", "scale": scale or [1.0] * len(shape)}]
    if translation is not None:
        transforms.append({"type": "translation", "translation": translation})
    ms = {"axes": axes, "datasets": [{"path": "0", "coordinateTransformations": transforms}]}
    ome = {"version": "0.5", "multiscales": [ms]}
    if omero is not None:
        ome["omero"] = {"channels": omero}
    group = {"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}}
    (path / "zarr.json").write_text(json.dumps(group))
    (path / "0").mkdir()
    array = {"zarr_format": 3, "node_type": "array", "shape": shape, "data_type": dtype}
    (path / "0" / "zarr.json").write_text(json.dumps(array))
    return path


def test_describe_hand_written_groups(tmp_path):
    def describe(name, *args, **kw):
        return describe_ome_zarr_image(_hand(tmp_path / name, *args, **kw), "h")

    # a level-0 translation is reported, not applied
    d = describe("shift", _axes("cyx"), [2, 40, 60], scale=[1, 0.25, 0.25], translation=[0, 3, 5])
    assert d["origin_um"] == [5.0, 3.0]
    assert d["bounds"] == [0, 0, 60 * 0.25, 40 * 0.25]
    assert d["um_per_px"] == 0.25 and d["image_size_px"] == [60, 40]

    # other units, converted to micrometres
    nm = describe(
        "nm",
        _axes("cyx", "nanometer"),
        [1, 40, 60],
        scale=[1, 250, 250],
        translation=[0, 1000, 2000],
    )
    assert nm["um_per_px"] == pytest.approx(0.25)
    assert nm["bounds"] == pytest.approx([0, 0, 15, 10])
    assert nm["origin_um"] == pytest.approx([2, 1])
    mm = describe("mm", _axes("cyx", "millimeter"), [1, 40, 60], scale=[1, 0.00025, 0.00025])
    assert mm["um_per_px"] == pytest.approx(0.25)
    assert mm["bounds"] == pytest.approx([0, 0, 15, 10])

    # no unit: listed, but without a pixel size
    none = describe("none", _axes("cyx", None), [2, 40, 60], scale=[1, 0.25, 0.25])
    assert none["um_per_px"] is None and none["bounds"] is None and none["origin_um"] is None
    assert len(none["assets"]) == 2 and none["image_size_px"] == [60, 40]

    # a time axis and a z axis of size 1 are ignored
    t1 = describe("t1", _axes("tcyx"), [1, 2, 40, 60])
    assert len(t1["assets"]) == 2 and t1["image_size_px"] == [60, 40]
    z1 = describe("z1", _axes("czyx"), [2, 1, 40, 60], scale=[1, 2.0, 0.5, 0.5])
    assert len(z1["assets"]) == 2 and z1["image_size_px"] == [60, 40]
    assert z1["slice_count"] is None and z1["z_spacing_um"] is None
    z4 = describe("z4", _axes("czyx"), [1, 4, 40, 60], scale=[1, 2.0, 0.5, 0.5])
    assert z4["slice_count"] == 4 and z4["z_spacing_um"] == 2.0
    tz = describe("tz", _axes("tczyx"), [1, 3, 4, 40, 60], scale=[1, 1, 2.0, 0.5, 0.5])
    assert len(tz["assets"]) == 3 and tz["slice_count"] == 4

    # rank 2: one unnamed channel; no omero: c0, c1, ... with the palette and no window
    (only,) = describe("yx", _axes("yx"), [40, 60])["assets"]
    assert only == {
        "role": "raster",
        "href": "h",
        "media_type": OME_ZARR_MEDIA_TYPE,
        "channel": "c0",
        "title": "c0",
        "is_default": True,
        "image_size_px": [60, 40],
        "max_zoom": 0,
        "mudm:channel_index": 0,
        "mudm:color": "ffffff",
    }
    bare = describe("bare", _axes("cyx"), [3, 40, 60])["assets"]
    assert [a["channel"] for a in bare] == ["c0", "c1", "c2"]
    assert [a["mudm:color"] for a in bare] == list(OMERO_COLORS[:3])
    assert [a["is_default"] for a in bare] == [True, False, False]
    assert all("mudm:window" not in a for a in bare)

    # an omero block that covers some channels: labels, colours, the active one as default
    omero = [
        {"label": "dna", "color": "FF0000"},
        {"active": True, "window": {"start": 5, "end": 900}},
    ]
    part = describe("part", _axes("cyx"), [3, 40, 60], omero=omero)["assets"]
    assert [a["channel"] for a in part] == ["dna", "c1", "c2"]
    assert [a["is_default"] for a in part] == [False, True, False]
    # channel 2 is the second of the channels other than the default: the palette's second colour
    assert [a["mudm:color"] for a in part] == ["ff0000", "ffffff", OMERO_COLORS[2]]
    assert [a.get("mudm:window") for a in part] == [None, [5, 900], None]
    u8 = describe("u8", _axes("cyx"), [2, 40, 60], omero=omero, dtype="uint8")["assets"]
    assert all("mudm:window" not in a for a in u8)

    refused = {
        "unit 'inch'": (_axes("cyx", "inch"), [1, 40, 60], [1, 0.25, 0.25]),
        "unequal x and y": (_axes("cyx"), [1, 40, 60], [1, 0.25, 0.5]),
        "time axis": (_axes("tcyx"), [2, 1, 40, 60], None),
        "rank 1": (_axes("x"), [60], None),
        "rank 6": (_axes("tczyx") + _axes("y"), [1, 1, 1, 1, 40, 60], None),
        "order": (_axes("cxy"), [1, 60, 40], None),
        "axis 'q'": ([{"name": "q", "type": "space"}] + _axes("yx"), [3, 40, 60], None),
    }
    for match, (axes, shape, scale) in refused.items():
        with pytest.raises(ValueError, match=match):
            describe(match.replace("'", "").replace(" ", "-"), axes, shape, scale=scale)

    # not an image group
    no_ms = tmp_path / "no-multiscales"
    no_ms.mkdir()
    group = {"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5"}}}
    (no_ms / "zarr.json").write_text(json.dumps(group))
    with pytest.raises(ValueError, match="multiscales"):
        describe_ome_zarr_image(no_ms, "h")
    v2 = tmp_path / "v2-no-multiscales"
    v2.mkdir()
    (v2 / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    with pytest.raises(ValueError, match="multiscales"):
        describe_ome_zarr_image(v2, "h")
    with pytest.raises(ValueError, match="not an OME-Zarr image group"):
        describe_ome_zarr_image(tmp_path / "missing", "h")


def test_describe_a_zarr_v2_store(tmp_path):
    levels = _foreign_levels()
    v2 = _foreign(tmp_path / "v2.ome.zarr", levels, zarr_format=2)
    v3 = _foreign(tmp_path / "v3.ome.zarr", levels, zarr_format=3)
    assert (v2 / ".zattrs").is_file() and not (v2 / "zarr.json").exists()
    assert json.loads((v2 / "s0" / ".zarray").read_text())["dtype"] == "<u2"
    d = describe_ome_zarr_image(v2, "img.ome.zarr")
    assert d == describe_ome_zarr_image(v3, "img.ome.zarr")
    assert [a["channel"] for a in d["assets"]] == FOREIGN_LABELS
    assert [a["is_default"] for a in d["assets"]] == [True, False]
    assert [a["mudm:window"] for a in d["assets"]] == [[200, 9000], [50, 4000]]
    assert [a["mudm:color"] for a in d["assets"]] == ["0000ff", "00ff00"]
    assert [a["mudm:channel_index"] for a in d["assets"]] == [0, 1]
    assert d["image_size_px"] == [100, 150] and d["max_zoom"] == 0
    assert d["um_per_px"] == pytest.approx(0.5)
    assert d["bounds"] == pytest.approx([0, 0, 50, 75])
    assert d["origin_um"] == [0, 0]
    assert d["slice_count"] is None and d["z_spacing_um"] is None

    meta = _image_meta(v2)
    assert meta["zarr_format"] == 2 and meta["dtype"] == "uint16"
    assert [(s["path"], s["shape"]) for s in meta["datasets"]] == [
        ("s0", [2, 150, 100]),
        ("s1", [2, 75, 50]),
    ]
    assert meta["datasets"][1]["scale"] == [1.0, 1000.0, 1000.0]
    assert meta["datasets"][1]["translation"] == [0.0, 250.0, 250.0]
    assert [a["name"] for a in meta["axes"]] == ["c", "y", "x"]
    assert [c["label"] for c in meta["omero"]] == FOREIGN_LABELS
    assert {**_image_meta(v3), "zarr_format": 2} == meta


def test_read_region_matches_the_source(tmp_path, written, image):
    ds, assets = written
    root = zarr.open_group(ds / STORE, mode="r")
    for asset in assets:
        i, source = asset["mudm:channel_index"], image[asset["channel"]]
        got = read_ome_zarr_region(ds, asset, rows=slice(100, 300), columns=slice(50, 400))
        assert got.dtype == np.uint16 and got.shape == (200, 350)
        assert np.array_equal(got, source[100:300, 50:400])
        assert np.array_equal(read_ome_zarr_region(ds, asset), source)
        coarser = read_ome_zarr_region(
            ds, asset, level=2, rows=slice(10, 90), columns=slice(5, 150)
        )
        assert coarser.dtype == np.uint16
        assert np.array_equal(coarser, root["2"][i, 10:90, 5:150])
        coarsest = read_ome_zarr_region(ds, asset, level=5)
        assert coarsest.shape == (41, 25) and np.array_equal(coarsest, root["5"][i])

    rng = np.random.default_rng(53)
    stack = {n: rng.integers(0, 65536, (5, 130, 90), dtype=np.uint16) for n in ("a", "b")}
    st = tmp_path / "stack"
    stack_assets = write_ome_zarr_image(
        st, stack, um_per_px=1.0, z_spacing_um=2.0, chunk=64, shard_chunks=2
    )
    stack_root = zarr.open_group(st / STORE, mode="r")
    for asset in stack_assets:
        i, source = asset["mudm:channel_index"], stack[asset["channel"]]
        for z in (0, 3, 4):
            got = read_ome_zarr_region(st, asset, z=z, rows=slice(7, 120), columns=slice(60, 90))
            assert np.array_equal(got, source[z, 7:120, 60:90])
            coarser = read_ome_zarr_region(st, asset, level=1, z=z)
            assert np.array_equal(coarser, stack_root["1"][i, z])

    f = rng.normal(0, 1000, (130, 90)).astype(np.float32)
    f[3, 4], f[5, 6] = np.nan, -0.0
    (fa,) = write_ome_zarr_image(tmp_path / "f", {"f": f}, um_per_px=1.0, chunk=64, shard_chunks=2)
    got = read_ome_zarr_region(tmp_path / "f", fa)
    assert got.dtype == np.float32
    assert np.array_equal(got.view(np.uint32), f.view(np.uint32))  # every bit, NaN and -0.0


def test_read_region_by_bounds_um(tmp_path):
    rng = np.random.default_rng(59)
    source = {n: rng.integers(0, 65536, (300, 200), dtype=np.uint16) for n in ("a", "b")}
    ds = tmp_path / "ds"
    assets = write_ome_zarr_image(ds, source, um_per_px=0.25, chunk=64, shard_chunks=2)
    root = zarr.open_group(ds / STORE, mode="r")
    box = (10.3, 20.2, 60.7, 80.1)
    # the descriptor gives 0.5 um per pixel (its scale before mudm:um_per_px); the store's 0.25 is not used
    descriptors = [
        {
            "multiscale": {"coordinateTransformations": [{"type": "scale", "scale": [0.5, 0.5]}]},
            "mudm:um_per_px": 9.0,
        },
        {"mudm:um_per_px": 0.5},
    ]
    for descriptor in descriptors:
        (ds / "tilejson.json").write_text(json.dumps(descriptor))
        for asset in assets:
            i, src = asset["mudm:channel_index"], source[asset["channel"]]
            # level 0, 0.5 um a pixel: columns floor(20.6) .. ceil(121.4), rows floor(40.4) .. ceil(160.2)
            got = read_ome_zarr_region(ds, asset, bounds_um=box)
            assert np.array_equal(got, src[40:161, 20:122])
            pixels = read_ome_zarr_region(ds, asset, rows=slice(40, 161), columns=slice(20, 122))
            assert np.array_equal(got, pixels)
            # level 1, 1.0 um a pixel: columns 10 .. 61, rows 20 .. 81
            got = read_ome_zarr_region(ds, asset, level=1, bounds_um=box)
            assert np.array_equal(got, root["1"][i, 20:81, 10:61])
            pixels = read_ome_zarr_region(
                ds, asset, level=1, rows=slice(20, 81), columns=slice(10, 61)
            )
            assert np.array_equal(got, pixels)

    # without a descriptor, the store's 0.25 um a pixel: columns 41 .. 243, rows 80 .. 321, clamped
    (ds / "tilejson.json").unlink()
    got = read_ome_zarr_region(ds, assets[1], bounds_um=box)
    assert np.array_equal(got, source["b"][80:300, 41:200])
    for kw in ({"rows": slice(0, 10)}, {"columns": slice(0, 10)}):
        with pytest.raises(ValueError, match="bounds_um"):
            read_ome_zarr_region(ds, assets[0], bounds_um=box, **kw)

    # a level three times coarser: the factor is the ratio of the scales, not 2 ** level
    levels = _foreign_levels(factor=3)
    _foreign(
        tmp_path / "f3.ome.zarr", levels, zarr_format=3, unit="micrometer", scale=0.5, factor=3
    )
    asset = {"href": "f3.ome.zarr", "mudm:channel_index": 1}
    # 1.5 um a pixel: columns floor(2.07) .. ceil(9.93), rows floor(1.07) .. ceil(6.07)
    got = read_ome_zarr_region(tmp_path, asset, level=1, bounds_um=(3.1, 1.6, 14.9, 9.1))
    assert np.array_equal(got, levels[1][1, 1:7, 2:10])

    # a level that reduces y and x differently: rows use the y factor, columns the x factor
    base = _foreign_levels()[0]
    aniso = [base, base[:, ::2, ::4].copy()]
    store = _foreign(
        tmp_path / "aniso.ome.zarr", aniso, zarr_format=3, unit="micrometer", scale=0.5
    )
    group = zarr.open_group(store, mode="r+")
    ome = group.attrs.asdict()["ome"]
    ome["multiscales"][0]["datasets"][1]["coordinateTransformations"][0]["scale"] = [1.0, 1.0, 2.0]
    group.attrs["ome"] = ome
    asset = {"href": "aniso.ome.zarr", "mudm:channel_index": 0}
    # level 1 is 1.0 um a row and 2.0 um a column: columns floor(2.05) .. ceil(10), rows 3 .. 32
    got = read_ome_zarr_region(tmp_path, asset, level=1, bounds_um=(4.1, 3.2, 20.0, 31.5))
    assert np.array_equal(got, aniso[1][0, 3:32, 2:10])

    # no unit and no descriptor: no pixel size to place bounds_um
    nounit = tmp_path / "nounit"
    _foreign(nounit / "img.ome.zarr", levels, zarr_format=3, unit=None, scale=1.0, factor=3)
    asset = {"href": "img.ome.zarr", "mudm:channel_index": 0}
    with pytest.raises(ValueError, match="pixel size"):
        read_ome_zarr_region(nounit, asset, bounds_um=box)
    (nounit / "tilejson.json").write_text(json.dumps({"mudm:um_per_px": 0.5}))
    got = read_ome_zarr_region(nounit, asset, bounds_um=box)
    assert np.array_equal(got, levels[0][0, 40:150, 20:100])


def test_read_region_leaving_the_image(tmp_path, written, image):
    ds, assets = written
    asset = assets[0]
    src = image[asset["channel"]]
    part = read_ome_zarr_region(ds, asset, rows=slice(1250, 1400))
    assert part.shape == (51, COLS) and np.array_equal(part, src[1250:])
    # left of the image: clamped, not counted from the end
    assert np.array_equal(read_ome_zarr_region(ds, asset, columns=slice(-30, 20)), src[:, :20])
    assert read_ome_zarr_region(ds, asset, rows=slice(2000, 2100)).shape == (0, COLS)
    assert read_ome_zarr_region(ds, asset, columns=slice(800, 900)).shape == (ROWS, 0)
    # bounds_um with the store's 0.5 um a pixel (no descriptor in the folder)
    assert np.array_equal(
        read_ome_zarr_region(ds, asset, bounds_um=(-10, -10, 5, 5)), src[:10, :10]
    )
    assert read_ome_zarr_region(ds, asset, bounds_um=(-100, -100, -50, -50)).shape == (0, 0)
    assert read_ome_zarr_region(ds, asset, bounds_um=(1000, 0, 1100, 10)).shape == (20, 0)

    n_levels = len(_level_shapes(ROWS, COLS, CHUNK))
    bad = {
        "level": [dict(level=n_levels), dict(level=-1)],
        "z": [dict(z=1), dict(z=-1)],
        "step": [dict(rows=slice(0, 10, 2))],
        "bounds_um": [dict(bounds_um=(5, 5, 1, 1)), dict(bounds_um=(0, 0, float("nan"), 1))],
    }
    for match, cases in bad.items():
        for kw in cases:
            with pytest.raises(ValueError, match=match):
                read_ome_zarr_region(ds, asset, **kw)
    with pytest.raises(ValueError, match="channel"):
        read_ome_zarr_region(ds, {**asset, "mudm:channel_index": 3})
    # no channel index: refused when the store has several channels, channel 0 when it has one
    bare = {k: v for k, v in asset.items() if k != "mudm:channel_index"}
    with pytest.raises(ValueError, match="no mudm:channel_index and the store has 3 channels"):
        read_ome_zarr_region(ds, bare)
    (single,) = write_ome_zarr_image(
        tmp_path / "one", {"only": src[:50, :40]}, um_per_px=1.0, chunk=64, shard_chunks=2
    )
    bare = {k: v for k, v in single.items() if k != "mudm:channel_index"}
    assert np.array_equal(read_ome_zarr_region(tmp_path / "one", bare), src[:50, :40])

    (stack_asset,) = write_ome_zarr_image(
        tmp_path / "s", {"a": np.ones((5, 20, 30), np.uint16)}, um_per_px=1.0, z_spacing_um=1.0
    )
    assert read_ome_zarr_region(tmp_path / "s", stack_asset, z=4).shape == (20, 30)
    with pytest.raises(ValueError, match="z"):
        read_ome_zarr_region(tmp_path / "s", stack_asset, z=5)


def test_read_region_of_a_v2_store_in_place(tmp_path):
    levels = _foreign_levels()
    store = _foreign(tmp_path / "v2.ome.zarr", levels, zarr_format=2, orders=("F", "C"))
    assert json.loads((store / "s0" / ".zarray").read_text())["order"] == "F"
    assert json.loads((store / "s1" / ".zarray").read_text())["order"] == "C"
    for index in range(2):
        asset = {"href": "v2.ome.zarr", "mudm:channel_index": index}
        for level in range(2):
            got = read_ome_zarr_region(tmp_path, asset, level=level)
            assert got.dtype == np.uint16
            assert np.array_equal(got, levels[level][index]), f"channel {index}, level {level}"
        part = read_ome_zarr_region(tmp_path, asset, rows=slice(33, 97), columns=slice(5, 71))
        assert np.array_equal(part, levels[0][index, 33:97, 5:71])


def _layout_store(path, letters, data, omero=None):
    """A one-level Zarr v3 OME-Zarr image with the axes ``letters``, 0.5 um a pixel."""
    root = zarr.open_group(path, mode="w")
    root.create_array("0", shape=data.shape, dtype=data.dtype, chunks=data.shape)[...] = data
    scale = {"type": "scale", "scale": [1.0 if a in "tc" else 0.5 for a in letters]}
    ms = {"axes": _axes(letters), "datasets": [{"path": "0", "coordinateTransformations": [scale]}]}
    root.attrs["ome"] = {"version": "0.5", "multiscales": [ms]}
    if omero is not None:
        root.attrs["ome"] = {**root.attrs["ome"], "omero": {"channels": omero}}
    return path


def test_read_region_and_open_foreign_layouts(tmp_path):
    rng = np.random.default_rng(79)
    # rank 2: one unnamed channel, no omero
    plane = rng.integers(0, 65536, (40, 60), dtype=np.uint16)
    _layout_store(tmp_path / "yx.ome.zarr", "yx", plane)
    got = read_ome_zarr_region(tmp_path, {"href": "yx.ome.zarr"}, rows=slice(5, 20))
    assert np.array_equal(got, plane[5:20])
    channels, meta = open_zarr_image(tmp_path / "yx.ome.zarr")
    assert list(channels) == ["c0"] and np.array_equal(channels["c0"][:, 3:9], plane[:, 3:9])

    # a time axis and a slice axis of size 1; labels that become the same path-safe name
    tczyx = rng.integers(0, 65536, (1, 2, 1, 40, 60), dtype=np.uint16)
    omero = [{"label": "A b"}, {"label": "a-b"}]
    _layout_store(tmp_path / "t1z1.ome.zarr", "tczyx", tczyx, omero=omero)
    for c in range(2):
        asset = {"href": "t1z1.ome.zarr", "mudm:channel_index": c}
        got = read_ome_zarr_region(tmp_path, asset, columns=slice(10, 30))
        assert np.array_equal(got, tczyx[0, c, 0, :, 10:30])
    channels, meta = open_zarr_image(tmp_path / "t1z1.ome.zarr")
    assert list(channels) == ["a-b", "a-b-1"] and meta["names"] == ["A b", "a-b"]
    assert channels["a-b-1"].shape == (40, 60)  # the slice axis of size 1 is not the view's
    assert np.array_equal(channels["a-b-1"][2:4, 5:7], tczyx[0, 1, 0, 2:4, 5:7])

    # a stack behind a time axis of size 1
    tzyx = rng.integers(0, 65536, (1, 3, 40, 60), dtype=np.uint16)
    _layout_store(tmp_path / "tz.ome.zarr", "tzyx", tzyx)
    assert np.array_equal(read_ome_zarr_region(tmp_path, {"href": "tz.ome.zarr"}, z=2), tzyx[0, 2])
    channels, meta = open_zarr_image(tmp_path / "tz.ome.zarr")
    assert channels["c0"].shape == (3, 40, 60) and meta["z_spacing_um"] == 0.5
    assert np.array_equal(channels["c0"][1, 3:8, 2:4], tzyx[0, 1, 3:8, 2:4])

    # refused: a time axis above 1
    _layout_store(tmp_path / "t2.ome.zarr", "tyx", np.zeros((2, 40, 60), np.uint16))
    with pytest.raises(ValueError, match="time axis"):
        read_ome_zarr_region(tmp_path, {"href": "t2.ome.zarr"})
    with pytest.raises(ValueError, match="time axis"):
        open_zarr_image(tmp_path / "t2.ome.zarr")


def test_open_zarr_image_converts_another_store(tmp_path):
    rng = np.random.default_rng(61)
    source = {n: rng.integers(0, 65536, (300, 200), dtype=np.uint16) for n in ("a", "b")}
    write_ome_zarr_image(
        tmp_path / "g", source, um_per_px=0.25, codec="gzip", chunk=64, shard_chunks=2
    )
    channels, meta = open_zarr_image(tmp_path / "g" / STORE)
    assert list(channels) == ["a", "b"]
    assert meta == {"um_per_px": 0.25, "z_spacing_um": None, "names": ["a", "b"]}
    assert all(c.shape == (300, 200) and c.dtype == np.uint16 for c in channels.values())
    out = tmp_path / "out"
    write_ome_zarr_image(
        out, channels, um_per_px=meta["um_per_px"], chunk=64, shard_chunks=2, workers=2
    )
    level0 = zarr.open_group(out / STORE, mode="r")["0"][...]
    assert np.array_equal(level0, np.stack([source["a"], source["b"]]))

    # Zarr v2 stores with dataset 0 in F and in C order; the keys are path-safe, meta keeps the names
    levels = _foreign_levels()
    for orders in (("F", "C"), ("C", "F")):
        path = _foreign(tmp_path / f"v2{orders[0]}.ome.zarr", levels, zarr_format=2, orders=orders)
        channels, meta = open_zarr_image(path)
        assert list(channels) == ["nuclei", "marker-a"]
        assert meta["names"] == FOREIGN_LABELS
        assert meta["um_per_px"] == pytest.approx(0.5) and meta["z_spacing_um"] is None
        out = tmp_path / f"out{orders[0]}"
        write_ome_zarr_image(out, channels, um_per_px=meta["um_per_px"])
        level0 = zarr.open_group(out / STORE, mode="r")["0"][...]
        assert np.array_equal(level0, levels[0]), orders

    # a stack
    stack = {"a": rng.integers(0, 65536, (4, 70, 50), dtype=np.uint16)}
    write_ome_zarr_image(tmp_path / "st", stack, um_per_px=0.5, z_spacing_um=3.0, codec=None)
    channels, meta = open_zarr_image(tmp_path / "st" / STORE)
    assert meta == {"um_per_px": 0.5, "z_spacing_um": 3.0, "names": ["a"]}
    assert channels["a"].shape == (4, 70, 50)
    assert np.array_equal(channels["a"][2, 10:20, 5:9], stack["a"][2, 10:20, 5:9])


def test_open_zarr_image_reads_only_the_chunks_asked_for(tmp_path, monkeypatch):
    from zarr.storage import LocalStore

    path = tmp_path / "big.ome.zarr"
    root = zarr.open_group(path, mode="w")
    # 2 x 16,384 x 16,384 uint16, 1 GiB if read whole; one chunk holds data
    arr = root.create_array(
        "0", shape=(2, 16384, 16384), dtype=np.uint16, chunks=(1, 256, 256), fill_value=0
    )
    block = np.random.default_rng(67).integers(1, 65536, (256, 256), dtype=np.uint16)
    arr[1, 512:768, 256:512] = block
    scale = {"type": "scale", "scale": [1.0, 0.5, 0.5]}
    ms = {"axes": _axes("cyx"), "datasets": [{"path": "0", "coordinateTransformations": [scale]}]}
    root.attrs["ome"] = {"version": "0.5", "multiscales": [ms]}

    read = []
    real_get = LocalStore.get

    async def get(self, key, *args, **kwargs):
        read.append(key)
        return await real_get(self, key, *args, **kwargs)

    monkeypatch.setattr(LocalStore, "get", get)
    channels, meta = open_zarr_image(path)
    assert list(channels) == ["c0", "c1"] and channels["c1"].shape == (16384, 16384)
    assert meta == {"um_per_px": 0.5, "z_spacing_um": None, "names": ["c0", "c1"]}
    assert [k for k in read if "/c/" in k] == []  # opening reads metadata only
    part = channels["c1"][600:610, 300:320]
    assert np.array_equal(part, block[88:98, 44:64])
    assert [k for k in read if "/c/" in k] == ["0/c/1/2/1"]


def test_open_ome_tiff(tmp_path, monkeypatch):
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(71)
    data = rng.integers(0, 65536, (3, 300, 200), dtype=np.uint16)
    ome = {
        "axes": "CYX",
        "PhysicalSizeX": 650,
        "PhysicalSizeXUnit": "nm",
        "PhysicalSizeY": 650,
        "PhysicalSizeYUnit": "nm",
        "Channel": {"Name": ["Nuclei", "Marker A", "Marker B"]},
    }
    layouts = {"contiguous": {}, "tiled": {"tile": (64, 64), "compression": "zlib"}}
    for layout, kw in layouts.items():
        path = tmp_path / f"{layout}.ome.tif"
        tifffile.imwrite(path, data, ome=True, photometric="minisblack", metadata=ome, **kw)
        channels, meta = open_ome_tiff(path)
        assert list(channels) == ["nuclei", "marker-a", "marker-b"]
        assert meta["names"] == ["Nuclei", "Marker A", "Marker B"]
        assert meta["um_per_px"] == pytest.approx(0.65) and meta["z_spacing_um"] is None
        for i, view in enumerate(channels.values()):
            assert view.shape == (300, 200) and view.dtype == np.uint16
            assert np.array_equal(view[10:50, 20:70], data[i, 10:50, 20:70])
            assert np.array_equal(view[:, :], data[i])
        out = tmp_path / f"out-{layout}"
        write_ome_zarr_image(out, channels, um_per_px=meta["um_per_px"], chunk=64, workers=2)
        assert np.array_equal(zarr.open_group(out / STORE, mode="r")["0"][...], data), layout

    # a stack whose slice axis comes before the channel axis, without channel names
    stack = rng.integers(0, 65536, (4, 2, 60, 50), dtype=np.uint16)
    sizes = {"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5, "PhysicalSizeZ": 2.0}
    path = tmp_path / "stack.ome.tif"
    tifffile.imwrite(path, stack, ome=True, metadata={"axes": "ZCYX", **sizes})
    channels, meta = open_ome_tiff(path)
    assert meta == {"um_per_px": 0.5, "z_spacing_um": 2.0, "names": ["c0", "c1"]}
    assert channels["c1"].shape == (4, 60, 50)
    assert np.array_equal(channels["c1"][2, 5:9, 3:7], stack[2, 1, 5:9, 3:7])

    # three single-channel files of one size, without OME-XML
    planes = [rng.integers(0, 256, (60, 50), dtype=np.uint8) for _ in range(3)]
    paths = []
    for i, plane in enumerate(planes):
        paths.append(tmp_path / f"plane{i}.tif")
        tifffile.imwrite(paths[-1], plane)
    channels, meta = open_ome_tiff(paths)
    assert list(channels) == ["c0", "c1", "c2"]
    assert meta == {"um_per_px": None, "z_spacing_um": None, "names": ["c0", "c1", "c2"]}
    for view, plane in zip(channels.values(), planes):
        assert view.dtype == np.uint8 and np.array_equal(view[5:40, 7:9], plane[5:40, 7:9])

    tifffile.imwrite(tmp_path / "odd.tif", np.zeros((61, 50), np.uint8))
    with pytest.raises(ValueError, match="size"):
        open_ome_tiff([paths[0], tmp_path / "odd.tif"])
    unequal = {"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.6}
    tifffile.imwrite(tmp_path / "unequal.ome.tif", planes[0], ome=True, metadata=unequal)
    with pytest.raises(ValueError, match="unequal"):
        open_ome_tiff(tmp_path / "unequal.ome.tif")

    monkeypatch.setitem(sys.modules, "tifffile", None)
    with pytest.raises(ImportError, match="xenium"):
        open_ome_tiff(paths)


def test_open_ome_tiff_reads_regions_not_pages(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    plane = np.random.default_rng(73).integers(0, 65536, (4096, 4096), dtype=np.uint16)
    assert plane.nbytes == 32 * MIB
    for layout, kw in {"contiguous": {}, "tiled": {"tile": (256, 256)}}.items():
        path = tmp_path / f"{layout}.ome.tif"
        tifffile.imwrite(path, plane, ome=True, photometric="minisblack", **kw)
        channels, _ = open_ome_tiff(path)
        (view,) = channels.values()
        view[0:10, 0:10]  # warm-up outside the measurement
        tracemalloc.start()
        try:
            part = view[1000:1100, 2000:2100]
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert np.array_equal(part, plane[1000:1100, 2000:2100])
        assert peak < 4 * MIB, f"{layout}: peak {peak / MIB:.1f} MiB"


def _tile_asset(channel, size, *, default=False):
    return {
        "role": "raster",
        "href": f"raster/{channel}/{{z}}/{{x}}/{{y}}.png",
        "media_type": "image/png",
        "channel": channel,
        "title": channel,
        "is_default": default,
        "image_size_px": size,
        "max_zoom": 3,
    }


def _dataset(tmp_path, written, assets):
    """A dataset folder holding the written store and a descriptor with ``assets``."""
    ds, _ = written
    out = tmp_path / "dataset"
    shutil.copytree(ds / "raster", out / "raster")
    descriptor = {"name": "demo", "tilejson": "3.0.0", "assets": assets}
    (out / "tilejson.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    return out


def _listed(ds):
    return json.loads((ds / "tilejson.json").read_text())["assets"]


SIZE = [COLS, ROWS]


def test_link_inserts_after_the_tile_assets(tmp_path, written):
    vector = {"role": "vector", "href": "vectors/{z}/{x}/{y}.pbf", "media_type": "x"}
    tiles = [_tile_asset("one", SIZE, default=True), _tile_asset("two", SIZE)]
    tail = {"role": "gene_list", "href": "gene_list.json", "media_type": "application/json"}
    ds = _dataset(tmp_path, written, [vector, *tiles, tail])
    linked = link_ome_zarr_image(ds, STORE)
    assert linked == written[1]
    assert _listed(ds) == [vector, *tiles, *linked, tail]
    assert all(a["href"] == STORE for a in linked)
    first_default = next(a for a in _listed(ds) if a["role"] == "raster" and a["is_default"])
    assert first_default == tiles[0]


def test_link_first_puts_them_before(tmp_path, written):
    vector = {"role": "vector", "href": "vectors/{z}/{x}/{y}.pbf", "media_type": "x"}
    tiles = [_tile_asset("one", SIZE, default=True), _tile_asset("two", SIZE)]
    ds = _dataset(tmp_path, written, [vector, *tiles])
    linked = link_ome_zarr_image(ds, STORE, first=True)
    assert _listed(ds) == [vector, *linked, *tiles]


def test_link_twice_changes_nothing(tmp_path, written):
    tile = _tile_asset("one", SIZE, default=True)
    ds = _dataset(tmp_path, written, [tile])
    first = link_ome_zarr_image(ds, STORE)
    assert _listed(ds) == [tile, *first]
    text = (ds / "tilejson.json").read_text()
    again = link_ome_zarr_image(ds, STORE)
    assert (ds / "tilejson.json").read_text() == text
    assert again == first
    assert text.endswith("\n") and not text.endswith("\n\n")
    link_ome_zarr_image(ds, STORE, first=True)  # moving it is a change of order only
    assert _listed(ds) == [*first, tile]


def test_link_does_not_write_when_the_content_is_the_same(tmp_path, written):
    ds = _dataset(tmp_path, written, [_tile_asset("one", SIZE, default=True)])
    link_ome_zarr_image(ds, STORE)
    path = ds / "tilejson.json"
    path.write_text(json.dumps(json.loads(path.read_text())))  # same JSON, other layout
    compact = path.read_text()
    link_ome_zarr_image(ds, STORE)
    assert path.read_text() == compact


def test_link_refuses_a_size_mismatch(tmp_path, written):
    ds = _dataset(tmp_path, written, [_tile_asset("one", [COLS, ROWS + 1], default=True)])
    before = (ds / "tilejson.json").read_text()
    with pytest.raises(ValueError, match="image_size_px"):
        link_ome_zarr_image(ds, STORE)
    assert (ds / "tilejson.json").read_text() == before


def test_link_ignores_tile_assets_without_a_size(tmp_path, written):
    bare = {k: v for k, v in _tile_asset("one", SIZE).items() if k != "image_size_px"}
    ds = _dataset(tmp_path, written, [bare])
    link_ome_zarr_image(ds, STORE)
    assert len(_listed(ds)) == 1 + len(written[1])


def test_link_without_a_descriptor(tmp_path, written):
    ds = _dataset(tmp_path, written, [])
    (ds / "tilejson.json").unlink()
    with pytest.raises(ValueError, match="tilejson.json"):
        link_ome_zarr_image(ds, STORE)


def test_link_into_a_dataset_without_raster_assets(tmp_path, written):
    vector = {"role": "vector", "href": "vectors/{z}/{x}/{y}.pbf", "media_type": "x"}
    ds = _dataset(tmp_path, written, [vector])
    linked = link_ome_zarr_image(ds, STORE)
    assert _listed(ds) == [vector, *linked]
    ds2 = _dataset(tmp_path / "again", written, [vector])
    linked = link_ome_zarr_image(ds2, STORE, first=True)
    assert _listed(ds2) == [vector, *linked]


@pytest.mark.parametrize(
    "href", ["/abs/image.ome.zarr", "a\\b", "raster/../image", "", "raster//x", "./x"]
)
def test_link_refuses_a_bad_href(tmp_path, written, href):
    ds = _dataset(tmp_path, written, [])
    before = (ds / "tilejson.json").read_text()
    with pytest.raises(ValueError):
        link_ome_zarr_image(ds, href)
    assert (ds / "tilejson.json").read_text() == before


def test_link_keeps_other_stores(tmp_path, written):
    other = {**written[1][0], "href": "raster/other.ome.zarr"}
    ds = _dataset(tmp_path, written, [other])
    linked = link_ome_zarr_image(ds, STORE)
    assert _listed(ds) == [other, *linked]
