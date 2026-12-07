"""The 2D viewer's OME-Zarr image reader, pure modules: chunk decoding (ZarrDecode.js) and image
geometry and shading (ZarrImage.js), checked against stores written by zarr-python and by the
tiling writer (invented data)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

VIEWERS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers"
JS = VIEWERS / "viewer2d" / "js"
STORE = "raster/image.ome.zarr"


def test_zarr_volume_is_the_3d_viewers_file():
    assert (JS / "ZarrVolume.js").read_bytes() == (
        VIEWERS / "viewer3d" / "js" / "ZarrVolume.js"
    ).read_bytes()


def test_the_decoder_is_the_3d_viewers_file_too():
    """The two viewers read the same codecs through byte-identical copies of the decoder and the zstd reader."""
    for name in ("ZarrDecode.js", "vendor/fzstd.mjs", "vendor/fzstd.LICENSE"):
        assert (JS / name).read_bytes() == (VIEWERS / "viewer3d" / "js" / name).read_bytes(), name


def test_the_zstd_reader_ships_with_its_licence():
    assert (JS / "vendor" / "fzstd.mjs").is_file()
    licence = JS / "vendor" / "fzstd.LICENSE"
    assert licence.is_file()
    assert "MIT License" in licence.read_text()


# --- fixtures ---------------------------------------------------------------------------------------------


def _grey(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The viewer's window mapping, written for the test: floor(x + 0.5) (not rint), clamped, NaN to 0."""
    v = values.astype(np.float64)
    if hi <= lo:
        out = np.where(v > lo, 255, 0)
    else:
        with np.errstate(invalid="ignore"):
            x = np.floor((v - lo) / (hi - lo) * 255 + 0.5)
        out = np.where(np.isnan(x), 0, np.clip(x, 0, 255))
    return out.astype(np.uint8)


def _chunk_cases():
    """(name, array, codec description, zarr codec) for every chunk decoder case."""
    from zarr.codecs import BloscCodec, GzipCodec, ZstdCodec

    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:512, 0:512]
    gradient = (yy * 90 + xx * 40 + rng.integers(0, 30, (512, 512))).astype(np.uint16)
    noise = rng.integers(0, 65536, (512, 512), dtype=np.uint16)
    zero = np.zeros((512, 512), np.uint16)
    floats = (np.sin(yy / 37.0) * np.cos(xx / 53.0)).astype(np.float32)
    bytes8 = ((yy * 3 + xx) % 251).astype(np.uint8)
    small = gradient[:300, :77].copy()
    arrays = {
        "grad16": gradient,
        "noise16": noise,
        "zero16": zero,
        "float32": floats,
        "uint8": bytes8,
        "small16": small,
    }
    cases = []
    for name, array in arrays.items():
        for inner in ("zstd", "lz4"):
            cases.append(
                (
                    f"{name}-{inner}",
                    array,
                    {"kind": "blosc", "inner": inner, "shuffle": "shuffle"},
                    BloscCodec(cname=inner, clevel=5, shuffle="shuffle"),
                )
            )
    for label, cname, shuffle in (
        ("lz4hc", "lz4hc", "shuffle"),
        ("noshuffle", "zstd", "noshuffle"),
        ("bitshuffle", "zstd", "bitshuffle"),
        ("zlib", "zlib", "shuffle"),
    ):
        cases.append(
            (
                f"grad16-{label}",
                gradient,
                {"kind": "blosc", "inner": cname, "shuffle": shuffle},
                BloscCodec(cname=cname, clevel=5, shuffle=shuffle),
            )
        )
    for label, codec in (
        ("zstd0", ZstdCodec(level=0)),
        ("zstd19", ZstdCodec(level=19)),
        ("zstd3crc", ZstdCodec(level=3, checksum=True)),
    ):
        cases.append((f"grad16-{label}", gradient, {"kind": "zstd"}, codec))
    cases.append(("grad16-gzip", gradient, {"kind": "gzip"}, GzipCodec(level=6)))
    return cases


def _write_chunk_cases(root: Path) -> None:
    import zarr

    folder = root / "chunks"
    folder.mkdir()
    cases = []
    for name, array, description, codec in _chunk_cases():
        store = root / "scratch" / name
        group = zarr.open_group(store, mode="w")
        arr = group.create_array(
            "a",
            shape=array.shape,
            chunks=array.shape,
            dtype=array.dtype,
            compressors=codec,
            fill_value=0,
            config={"write_empty_chunks": True},  # the all-zero chunk is written too
        )
        arr[...] = array
        stored = (store / "a" / "c" / "0" / "0").read_bytes()
        (folder / f"{name}.bin").write_bytes(stored)
        (folder / f"{name}.raw").write_bytes(np.ascontiguousarray(array).tobytes())
        if description.get("shuffle") == "bitshuffle":
            assert stored[2] & 0x4 and not stored[2] & 0x2, (
                "the bit-shuffle case must be a real bit-shuffled frame"
            )
        cases.append(
            {"name": name, "dtype": str(array.dtype), "shape": list(array.shape), **description}
        )
    shutil.rmtree(root / "scratch")
    (folder / "cases.json").write_text(json.dumps(cases))


def _image(rng, rows, columns, dtype=np.uint16):
    yy, xx = np.mgrid[0:rows, 0:columns]
    return ((yy * 37 + xx * 11) % 9000 + rng.integers(0, 50, (rows, columns))).astype(dtype)


def _ome_attrs(axes, scales, omero=None):
    return {
        "ome": {
            "version": "0.5",
            "multiscales": [
                {
                    "axes": axes,
                    "datasets": [
                        {
                            "path": str(i),
                            "coordinateTransformations": [{"type": "scale", "scale": s}],
                        }
                        for i, s in enumerate(scales)
                    ],
                }
            ],
            **({"omero": omero} if omero else {}),
        }
    }


def _write_stores(root: Path) -> dict:
    import zarr
    from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec, ZstdCodec

    from mudm_tools.tiling2d import write_ome_zarr_image

    stores_dir = root / "stores"
    expected = root / "expected"
    stores_dir.mkdir()
    expected.mkdir()
    rng = np.random.default_rng(21)
    info: dict = {}

    def written(name, channels, **kw):
        ds = stores_dir / name
        assets = write_ome_zarr_image(ds, channels, chunk=64, **kw)
        info[name] = {"dir": f"stores/{name}/{STORE}", "assets": assets}
        return ds / STORE, assets

    # plain: three uint16 channels of 1300 x 900, shards of 4 x 4 chunks; gzip: the same with gzip.
    channels = {
        "alpha": _image(rng, 900, 1300),
        "beta": _image(rng, 900, 1300),
        "gamma": _image(rng, 900, 1300),
    }
    plain, assets = written(
        "plain", channels, um_per_px=0.5, windows={"alpha": (100, 3000)}, shard_chunks=4
    )
    written(
        "gzip",
        channels,
        um_per_px=0.5,
        windows={"alpha": (100, 3000)},
        shard_chunks=4,
        codec="gzip",
    )
    group = zarr.open_group(plain, mode="r")
    paths = [d["path"] for d in group.attrs["ome"]["multiscales"][0]["datasets"]]
    shapes = [list(group[p].shape) for p in paths]
    omero = group.attrs["ome"]["omero"]["channels"]
    tiles = []
    for side, zoom, picks in (
        (64, 3, [(0, 0), (20, 0), (0, 14), (10, 7), (20, 14)]),
        (64, 1, [(0, 0), (5, 3), (2, 1)]),
        (128, 3, [(0, 0), (5, 3), (10, 7), (10, 0)]),
        (128, 1, [(1, 1), (2, 1)]),
    ):
        level = 3 - zoom
        for x, y in picks:
            for channel in (0, 1):
                asset = assets[channel]
                lo, hi = (
                    asset["mudm:window"]
                    if "mudm:window" in asset
                    else (omero[channel]["window"]["start"], omero[channel]["window"]["end"])
                )
                region = np.asarray(
                    group[str(level)][channel, y * side : (y + 1) * side, x * side : (x + 1) * side]
                )
                tiles.append(
                    {
                        "zoom": zoom,
                        "tile": side,
                        "x": x,
                        "y": y,
                        "channel": channel,
                        "w": region.shape[1],
                        "h": region.shape[0],
                        "values": region.ravel().tolist(),
                        "grey": _grey(region, lo, hi).ravel().tolist(),
                    }
                )
    pixels = []
    for level, col, row in (
        (0, 0, 0),
        (0, 1299, 899),
        (0, 777, 555),
        (1, 800, 301),
        (2, 1100, 640),
        (2, 3, 897),
    ):
        f = 2**level
        value = int(group[str(level)][1, row // f, col // f])
        pixels.append({"zoom": 3 - level, "channel": 1, "col": col, "row": row, "value": value})
    (expected / "plain.json").write_text(
        json.dumps({"shapes": shapes, "tiles": tiles, "pixels": pixels})
    )

    # stack: two channels, three slices of 200 x 150.
    cube = {
        "p": rng.integers(0, 4000, (3, 150, 200), dtype=np.uint16),
        "q": rng.integers(0, 4000, (3, 150, 200), dtype=np.uint16),
    }
    written("stack", cube, um_per_px=0.5, z_spacing_um=2.0)
    (expected / "stack_s2c1.raw").write_bytes(np.ascontiguousarray(cube["q"][2]).tobytes())
    (expected / "plain_c0.raw").write_bytes(np.ascontiguousarray(channels["alpha"]).tobytes())
    # zero: one channel with values, one that is all zero.
    plane = _image(rng, 150, 200)
    written(
        "zero",
        {"a": plane, "z": np.zeros_like(plane)},
        um_per_px=0.5,
        windows={"a": (0, 4000), "z": (0, 1)},
        shard_chunks=4,
    )
    (expected / "zero_a.raw").write_bytes(np.ascontiguousarray(plane).tobytes())
    # rgb: three uint8 channels.
    written(
        "rgb", {n: _image(rng, 200, 300, np.uint8) for n in ("red", "green", "blue")}, um_per_px=0.5
    )
    # float: one float32 channel with a block of NaN.
    yy, xx = np.mgrid[0:400, 0:600]
    values = ((np.sin(yy / 31.0) + np.cos(xx / 47.0)) * 0.25 + 0.5).astype(np.float32)
    values[100:160, 200:300] = np.nan
    float_dir, float_assets = written(
        "float", {"f": values}, um_per_px=0.5, windows={"f": (0.0, 1.0)}
    )
    group = zarr.open_group(float_dir, mode="r")
    fin = np.asarray(group["0"][0])
    lo, hi = float_assets[0]["mudm:window"]
    (expected / "float.json").write_text(
        json.dumps(
            {
                "window": [lo, hi],
                "width": fin.shape[1],
                "height": fin.shape[0],
                "tile": [
                    {
                        "zoom": float_assets[0]["max_zoom"],
                        "tile": 64,
                        "x": x,
                        "y": y,
                        "grey": _grey(fin[y * 64 : (y + 1) * 64, x * 64 : (x + 1) * 64], lo, hi)
                        .ravel()
                        .tolist(),
                        "w": min(64, fin.shape[1] - x * 64),
                        "h": min(64, fin.shape[0] - y * 64),
                    }
                    for x, y in ((3, 1), (0, 0), (4, 2))
                ],
            }
        )
    )

    # foreign: zarr-python directly, chunks 48 x 80, unsharded, zstd, factor-4 steps (zoom 4, 2, 0), one chunk file deleted.
    foreign = stores_dir / "foreign" / STORE
    g = zarr.open_group(foreign, mode="w")
    sizes = [(700, 1000), (175, 250), (44, 63)]
    axes = [
        {"name": "c", "type": "channel"},
        {"name": "y", "type": "space"},
        {"name": "x", "type": "space"},
    ]
    g.attrs.update(_ome_attrs(axes, [[1, 4**i, 4**i] for i in range(3)]))
    for i, (r, c) in enumerate(sizes):
        arr = g.create_array(
            str(i),
            shape=(1, r, c),
            chunks=(1, 48, 80),
            dtype="uint16",
            compressors=ZstdCodec(level=3),
            fill_value=0,
            dimension_names=["c", "y", "x"],
        )
        arr[...] = _image(rng, r, c)[None]
    (foreign / "0" / "c" / "0" / "1" / "1").unlink()
    for i in range(3):
        (expected / f"foreign{i}.raw").write_bytes(np.ascontiguousarray(g[str(i)][0]).tobytes())
    info["foreign"] = {
        "dir": f"stores/foreign/{STORE}",
        "assets": [{"image_size_px": [1000, 700], "max_zoom": 4}],
        "sizes": sizes,
    }

    # end: a sharded array whose shard index ends the file.
    end = stores_dir / "end" / STORE
    g = zarr.open_group(end, mode="w")
    g.attrs.update(_ome_attrs(axes, [[1, 1, 1]]))
    sharding = ShardingCodec(
        chunk_shape=(1, 64, 64),
        codecs=[BytesCodec(), BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")],
        index_location="end",
    )
    arr = g.create_array(
        "0",
        shape=(1, 300, 200),
        chunks=(1, 128, 128),
        serializer=sharding,
        dtype="uint16",
        compressors=None,
        fill_value=0,
        dimension_names=["c", "y", "x"],
    )
    arr[...] = _image(rng, 300, 200)[None]
    (expected / "end.raw").write_bytes(np.ascontiguousarray(arr[0]).tobytes())
    info["end"] = {
        "dir": f"stores/end/{STORE}",
        "assets": [{"image_size_px": [200, 300], "max_zoom": 0}],
    }

    # v2: a Zarr v2 group.
    v2 = stores_dir / "v2" / STORE
    zarr.open_group(v2, mode="w", zarr_format=2)
    info["v2"] = {
        "dir": f"stores/v2/{STORE}",
        "assets": [{"image_size_px": [10, 10], "max_zoom": 0}],
    }
    return info


def _write_fixtures(root: Path) -> None:
    pytest.importorskip("zarr")
    root.mkdir(parents=True, exist_ok=True)
    _write_chunk_cases(root)
    info = _write_stores(root)
    (root / "stores.json").write_text(json.dumps(info))


def _node_tests(tmp_path, test_file: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    pytest.importorskip("zarr")
    root = tmp_path / "fixtures"
    _write_fixtures(root)
    r = subprocess.run(
        [node, "--test", str(JS / test_file)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "MUDM_ZARR_FIXTURES": str(root)},
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_zarr_decode_unit_tests(tmp_path):
    _node_tests(tmp_path, "ZarrDecode.test.mjs")


def test_zarr_image_unit_tests(tmp_path):
    _node_tests(tmp_path, "ZarrImage.test.mjs")


def test_zarr_store_unit_tests(tmp_path):
    _node_tests(tmp_path, "ZarrStore.test.mjs")
