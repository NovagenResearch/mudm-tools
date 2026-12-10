"""3D viewer: the OME-Zarr reader (ZarrVolume.js) and the volume layer's store path (VolumeLayer.js), run in
JavaScriptCore over stores the Python writer produces (invented data).

The test writes uncompressed stores (so the harness needs no gunzip) into tmp_path: sharded and unsharded
uint8 stores with an odd-sized two-channel cube (one channel all zero), a uint16 store with a narrow window,
copies without the ranges companion and with a chunk file deleted, hand-written rank-3, rank-5 and time-2
groups, a hand-written sharded group with its index at the start of each shard (big-endian, no checksum),
fill value 7 and a region never written, a Zarr v2 group and one gzip store (only its metadata is parsed). It dumps every level as the bytes the
viewer should show and runs ``tests/jsc/zarr_harness.js``, which prints one ``PASS <name>`` or ``FAIL <name>``
line per check. Skipped without the jsc binary or zarr.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from math import ceil
from pathlib import Path

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from mudm_tools.tiling3d import (  # noqa: E402
    OME_ZARR_MEDIA_TYPE,
    describe_ome_zarr,
    read_ome_zarr_level,
    write_ome_zarr_volume,
)

JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
HARNESS = Path(__file__).resolve().parent / "jsc" / "zarr_harness.js"
JS_DIR = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d" / "js"
STORE = "volume/volume.ome.zarr"
BRICK = (32, 32, 32)
WINDOW16 = (100.0, 4000.0)
# Voxel index (column, row, slice) to world: anisotropic spacing and an offset, so placement errors show.
MATRIX = [[0.9, 0, 0, 1.0], [0, 0.9, 0, 2.0], [0, 0, 2.0, 3.0], [0, 0, 0, 1]]

# The checks the harness must report as passed (the plan's review focus and the spec's test list).
REQUIRED = (
    "level table sharded",
    "a store's fill value fills its unwritten chunks and shards",
    "a shard index at the start of the file is read by a prefix range",
    "a store's zoom 0, chosen, refills after the threshold drops during its preview",
    "a load disposed while its store opens sets nothing",
    "level table plain",
    "level table wide",
    "ranges sharded",
    "ranges wide",
    "assemble sharded",
    "assemble plain",
    "assemble wide",
    "odd-sized levels equal the Python read-back (padded edge chunks)",
    "sharded store: shard files read by ranges only, one suffix request per shard index",
    "foreign store: every chunk fetched, nothing skipped",
    "foreign store: setSkipBelow neither refills nor throws",
    "sentinel chunks are left out of every run",
    "all-zero channel without shard files loads all zero",
    "unsharded store without its ranges file: every chunk fetched",
    "a deleted chunk file leaves its region at the fill value",
    "uint16 narrow window: a chunk with max at the window top is not skipped",
    "rank 3 store loads",
    "rank 5 store with a time axis of 1 loads",
    "time axis of 2 is refused",
    "loadTexture lands the preview, then the chosen level",
    "affineOf places each level as the bricks' levelMatrix",
    "shard runs read only the wanted chunks",
    "a lowered threshold refills the skipped chunks",
    "a volume listed as bricks, then a store, draws the bricks",
    "a volume listed as a store, then bricks, draws the store",
    "a coarsest level above the level budget is refused",
    "a coarsest level above the texture size is refused",
    "a Zarr v2 store is refused",
    "a blosc store with zlib inside is refused when it is opened",
    "a gzip store's array parses with gzip",
    "arrays name their compressor: none, gzip, blosc, zstd",
    "blosc and zstd stores (a chunk file each) load to the source voxels",
    "sharded blosc, lz4, zstd stores load to the source voxels and to their uncompressed twin",
    "compressed sharded stores through a host that ignores Range: one whole-file request per shard, same voxels",
    "a host that ignores Range: a later load fetches each shard once, for all its runs",
    "a 403 on a shard or chunk file is the fill value, with one warning per store",
    "a 403 on a level's zarr.json stays an error",
    "a blosc frame the decoder refuses fails with the decoder's message",
    "parseShardIndex maps the sentinel to an empty entry",
    "chooseLevel picks the finest level within the budget",
)


def _display16(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The viewer's window mapping: round((v - lo) / (hi - lo) * 255) half up, clamped to 0..255."""
    x = np.floor((v.astype(np.float64) - lo) / (hi - lo) * 255 + 0.5)
    return np.clip(x, 0, 255).astype(np.uint8)


def _expected_levels(cube_shape: tuple[int, int, int], spacing, levels: int) -> list[dict]:
    """The level table by the writer's rule, zoom 0 (coarsest) first."""
    out = []
    nz, ny, nx = cube_shape
    dims = [(nx, ny, nz)]
    for _ in range(levels - 1):
        x, y, z = dims[-1]
        dims.append((ceil(x / 2), ceil(y / 2), ceil(z / 2)))
    for i, (x, y, z) in enumerate(dims):   # dataset i, finest first
        chunk = [min(BRICK[0], x), min(BRICK[1], y), min(BRICK[2], z)]
        shard = [ceil(n / c) * c for n, c in zip((x, y, z), chunk)]
        f = 2**i
        out.append({"dims": [x, y, z], "chunk": chunk, "shard": shard, "scale": [f, f, f], "offset": [(f - 1) / 2] * 3})
    return out[::-1]


def _dump(root: Path, store: str, channel: str, zoom: int, level: np.ndarray, ranges: np.ndarray | None = None) -> None:
    folder = root / "raw" / store / channel
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{zoom}.raw").write_bytes(np.ascontiguousarray(level, dtype=np.uint8).tobytes())
    if ranges is not None:
        (folder / f"{zoom}.ranges").write_bytes(np.ascontiguousarray(ranges, dtype=np.uint8).tobytes())


def _ranges_of(ds: Path, channel_index: int, zoom: int, k: int) -> np.ndarray:
    group = zarr.open_group(ds / STORE, mode="r")
    return np.asarray(group["mudm"]["ranges"][str(k - zoom)][channel_index])


def _hand_store(root: Path, name: str, shape: tuple[int, ...], chunks: tuple[int, ...], axes: list[dict],
                compressors=None) -> np.ndarray:
    g = zarr.open_group(root / name, mode="w")
    arr = g.create_array("0", shape=shape, chunks=chunks, dtype="uint8", compressors=compressors, fill_value=0,
                         dimension_names=[a["name"] for a in axes])
    data = (np.arange(int(np.prod(shape))) % 251 + 1).astype(np.uint8).reshape(shape)
    arr[...] = data
    g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": axes, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(shape)}]}]}]}
    return data


def _fixtures(root: Path) -> None:
    rng = np.random.default_rng(11)
    alpha = rng.integers(0, 256, (40, 70, 100), dtype=np.uint8)   # slices, rows, columns: no axis a brick multiple
    alpha[:, :, :32] = 0                                            # chunks zarr-python never writes
    alpha[:, :, 32:64] = (alpha[:, :, 32:64].astype(np.uint16) * 100 // 255).astype(np.uint8)   # chunks under 150
    zero = np.zeros_like(alpha)                                     # a channel with no shard file at all
    spacing = (0.9, 0.9, 2.0)
    stores: dict[str, dict] = {}

    def write(name: str, channels: dict, windows: dict, **kw) -> list[dict]:
        ds = root / name
        assets = write_ome_zarr_volume(ds, channels, windows=windows, spacing=spacing, brick=BRICK, compress=False, **kw)
        for a in assets:
            a["href"] = f"{name}/{a['href']}"
        return assets

    for name, shard in (("sharded", True), ("plain", False)):
        assets = write(name, {"alpha": alpha, "zero": zero}, {"alpha": (0, 1), "zero": (0, 1)}, shard=shard)
        k = len(_expected_levels(alpha.shape, spacing, 3)) - 1
        for c, a in enumerate(assets):
            local = {**a, "href": STORE}
            for zoom in range(k + 1):
                level = read_ome_zarr_level(root / name, local, zoom)
                _dump(root, name, a["channel"], zoom, level, _ranges_of(root / name, c, zoom, k))
        stores[name] = {"assets": assets, "levels": _expected_levels(alpha.shape, spacing, k + 1), "maxZoom": k}
    assert stores["plain"]["maxZoom"] == 2   # three levels: 100x70x40, 50x35x20, 25x18x10

    # uint16 under a narrow window: chunks whose max is 4000 (the window's top), 300, 100 (shows as 0) and 0.
    wide = np.zeros((40, 70, 100), np.uint16)
    wide[0:32, 0:32, 32:64] = np.linspace(0, 4000, 32 * 32 * 32).round().astype(np.uint16).reshape(32, 32, 32)
    wide[0:32, 0:32, 64:96] = 300
    wide[32:40, 32:64, 0:32] = 100
    assets = write("wide", {"wide": wide}, {"wide": WINDOW16})
    for zoom in range(3):
        level = read_ome_zarr_level(root / "wide", {**assets[0], "href": STORE}, zoom)
        q = _ranges_of(root / "wide", 0, zoom, 2).astype(np.int64)
        shown = np.stack([_display16(256 * q[..., 0], *WINDOW16), _display16(256 * q[..., 1] + 255, *WINDOW16)], axis=-1)
        _dump(root, "wide", "wide", zoom, _display16(level, *WINDOW16), shown)
    assert int(wide[0:32, 0:32, 32:64].max()) == 4000 and 4000 // 256 == 15
    stores["wide"] = {"assets": assets, "levels": _expected_levels(wide.shape, spacing, 3), "maxZoom": 2}

    # Copies: a foreign store (no ranges group, no mudm attribute), an unsharded one whose ranges files answer 404,
    # and an unsharded one with a chunk file of real data deleted (its region must stay at the fill value 0).
    for src, dst in (("sharded", "foreign"), ("plain", "foreign-plain"), ("plain", "missing")):
        shutil.copytree(root / src, root / dst)
        stores[dst] = {**stores[src], "assets": [{**a, "href": a["href"].replace(f"{src}/", f"{dst}/", 1)}
                                                 for a in stores[src]["assets"]]}
        for ch in ("alpha", "zero"):
            shutil.copytree(root / "raw" / src / ch, root / "raw" / dst / ch)
    for name in ("foreign", "foreign-plain"):
        shutil.rmtree(root / name / STORE / "mudm")
    group = root / "foreign" / STORE / "zarr.json"
    meta = json.loads(group.read_text())
    del meta["attributes"]["mudm"]
    group.write_text(json.dumps(meta))
    deleted = root / "missing" / STORE / "0" / "c" / "0" / "1" / "1" / "2"   # alpha, finest level, chunk (x 2, y 1, d 1)
    assert deleted.is_file()
    deleted.unlink()
    level = np.fromfile(root / "raw" / "missing" / "alpha" / "2.raw", np.uint8).reshape(40, 70, 100)
    assert level[32:40, 32:64, 64:96].any()
    level[32:40, 32:64, 64:96] = 0
    _dump(root, "missing", "alpha", 2, level)

    # Hand-written groups: rank 3 (no channel axis), rank 5 with a time axis of 1, rank 5 with a time axis of 2.
    space = [{"name": n, "type": "space"} for n in "zyx"]
    channel = {"name": "c", "type": "channel"}
    time = {"name": "t", "type": "time"}
    r3 = _hand_store(root, "r3", (5, 6, 7), (2, 4, 4), space)
    r5 = _hand_store(root, "r5", (1, 2, 5, 6, 7), (1, 1, 2, 4, 4), [time, channel] + space)
    _hand_store(root, "t2", (2, 1, 5, 6, 7), (1, 1, 2, 4, 4), [time, channel] + space)
    for name, data in (("r3", r3), ("r5", r5)):
        described = describe_ome_zarr(root / name, name)
        for i, a in enumerate(described["assets"]):
            _dump(root, name, a["channel"], 0, data if data.ndim == 3 else data[0, i])
        stores[name] = {"assets": described["assets"], "maxZoom": 0}
    # Compressed stores the layer decodes through ZarrDecode.js: unsharded uint8 (a chunk file each), and sharded
    # uint16 (byte shuffle means something there) with every inner codec; "sraw" is their uncompressed twin.
    # Each is dumped as the bytes the viewer shows. gzip needs the browser's DecompressionStream, which
    # JavaScriptCore lacks; a gzip store's metadata is parsed below and its voxels are checked in the browser.
    for name, codec in (("blosc", zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")), ("zstd", zarr.codecs.ZstdCodec(level=3))):
        data = _hand_store(root, name, (5, 6, 7), (2, 4, 4), space, compressors=codec)
        (asset,) = describe_ome_zarr(root / name, name)["assets"]
        _dump(root, name, asset["channel"], 0, data)
        stores[name] = {"assets": [asset], "maxZoom": 0}
    codecs = {
        "sblosc": zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="shuffle"),
        "slz4": zarr.codecs.BloscCodec(cname="lz4", clevel=5, shuffle="noshuffle"),
        "szstd": zarr.codecs.ZstdCodec(level=3),
        "sraw": None,
    }
    for name, codec in codecs.items():
        shape = (20, 40, 50)
        data = ((np.arange(int(np.prod(shape))) * 7) % 4001).astype(np.uint16).reshape(shape)
        data[0:8, 0:16, 0:16] = 0     # an inner chunk equal to the fill value: not stored
        data[16:20, 32:40, 32:50] = 0   # a whole shard equal to the fill value: no shard file
        g = zarr.open_group(root / name, mode="w")
        arr = g.create_array("0", shape=shape, chunks=(8, 16, 16), shards=(16, 32, 32), dtype="uint16", compressors=codec,
                             fill_value=0, dimension_names=["z", "y", "x"])
        arr[...] = data
        g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": space, "datasets": [
            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * 3}]}]}],
            "omero": {"channels": [{"label": name, "window": {"start": 200.0, "end": 3800.0}}]}}
        (asset,) = describe_ome_zarr(root / name, name)["assets"]
        lo, hi = asset["mudm:window"]
        shown = _display16(data, lo, hi)
        _dump(root, name, asset["channel"], 0, shown)
        # The same voxels with the first shard (z 0..16, y 0..32, x 0..32) answering 403: its chunks are the fill value.
        shown[0:16, 0:32, 0:32] = _display16(np.zeros(1, np.uint16), lo, hi)[0]
        _dump(root, name + "-forbidden", asset["channel"], 0, shown)
        stores[name] = {"assets": [asset], "maxZoom": 0}
        if name != "sraw":
            assert (root / name / "0" / "c" / "0" / "0" / "0").is_file() and not (root / name / "0" / "c" / "1" / "1" / "1").exists()
    # The unsharded stores with the chunk (0, 0, 0) answering 403: its region (z 0..2, y 0..4, x 0..4) is the fill value.
    for name in ("blosc", "zstd"):
        shown = np.fromfile(root / "raw" / name / stores[name]["assets"][0]["channel"] / "0.raw", np.uint8).reshape(5, 6, 7)
        shown[0:2, 0:4, 0:4] = 0
        _dump(root, name + "-forbidden", stores[name]["assets"][0]["channel"], 0, shown)
    # A blosc store with the header of one chunk file damaged (cbytes beyond the file): the decoder refuses it.
    shutil.copytree(root / "blosc", root / "badblosc")
    damaged = root / "badblosc" / "0" / "c" / "0" / "0" / "0"
    frame = bytearray(damaged.read_bytes())
    frame[12:16] = b"\xff\xff\xff\xff"
    damaged.write_bytes(bytes(frame))
    stores["badblosc"] = stores["blosc"] | {"assets": [{**a, "href": "badblosc"} for a in stores["blosc"]["assets"]]}
    # A blosc store with zlib inside: the parser refuses it when the store is opened, before any chunk is asked.
    _hand_store(root, "zlibblosc", (5, 6, 7), (2, 4, 4), space,
                compressors=zarr.codecs.BloscCodec(cname="zlib", clevel=5, shuffle="shuffle"))
    (asset,) = describe_ome_zarr(root / "zlibblosc", "zlibblosc")["assets"]
    stores["zlibblosc"] = {"assets": [asset], "maxZoom": 0}
    stores["t2"] ={"assets": [{"role": "raster", "href": "t2", "media_type": OME_ZARR_MEDIA_TYPE, "channel": "c0"}]}

    # Sharded with the index at the start of each shard (big-endian, no crc32c) and fill value 7; only part of it
    # is written, so some inner chunks are sentinels in their shard and some shards have no file at all.
    g = zarr.open_group(root / "fill7", mode="w")
    sharding = zarr.codecs.ShardingCodec(chunk_shape=(1, 8, 8, 8), codecs=[zarr.codecs.BytesCodec()],
                                         index_codecs=[zarr.codecs.BytesCodec(endian="big")], index_location="start")
    arr = g.create_array("0", shape=(1, 20, 24, 28), chunks=(1, 16, 16, 16), serializer=sharding, dtype="uint8",
                         compressors=None, fill_value=7, dimension_names=["c", "z", "y", "x"])
    arr[0, 0:6, :, 0:14] = rng.integers(0, 256, (6, 24, 14), dtype=np.uint8)
    g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": [channel] + space, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0, 1.0]}]}]}]}
    meta = json.loads((root / "fill7" / "0" / "zarr.json").read_text())["codecs"][0]["configuration"]
    assert meta["index_location"] == "start" and meta["index_codecs"] == [{"name": "bytes", "configuration": {"endian": "big"}}]
    written = sorted(p.relative_to(root / "fill7" / "0").as_posix() for p in (root / "fill7" / "0" / "c").rglob("*") if p.is_file())
    assert written == ["c/0/0/0/0", "c/0/0/1/0"], written   # the other six shards were never written
    (asset,) = describe_ome_zarr(root / "fill7", "fill7")["assets"]
    _dump(root, "fill7", asset["channel"], 0, np.asarray(arr[0]))
    stores["fill7"] = {"assets": [asset], "maxZoom": 0, "shards": 8, "indexBytes": 16 * 8}

    (root / "v2").mkdir()
    (root / "v2" / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    stores["v2"] = {"assets": [{"role": "raster", "href": "v2", "media_type": OME_ZARR_MEDIA_TYPE, "channel": "c0"}]}
    write_ome_zarr_volume(root / "gzip", {"alpha": alpha[:8, :8, :8]}, windows={"alpha": (0, 1)}, spacing=spacing)

    fixtures = {
        "matrix": MATRIX,
        "stores": stores,
        "missing": {"brick": [2, 1, 1], "zoom": 2},
        "wide": {"keep": [1, 0, 0], "skip": [0, 1, 1], "zoom": 2, "threshold": 20},
    }
    (root / "fixtures.json").write_text(json.dumps(fixtures))


@pytest.mark.skipif(not JSC.exists(), reason="JavaScriptCore's jsc is not available")
def test_zarr_volume_in_jsc(tmp_path):
    root = tmp_path / "fx"
    root.mkdir()
    _fixtures(root)
    proc = subprocess.run([str(JSC), str(HARNESS), "--", str(JS_DIR), str(root)],
                          capture_output=True, text=True, timeout=300)
    lines = proc.stdout.splitlines()
    failed = [line for line in lines if line.startswith("FAIL") or line.startswith("HARNESS ERROR")]
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not failed, "\n".join(failed) + "\n" + proc.stderr
    passed = {line[len("PASS "):] for line in lines if line.startswith("PASS ")}
    missing = [name for name in REQUIRED if name not in passed]
    assert not missing, f"checks not reported as passed: {missing}\n{proc.stdout}"
