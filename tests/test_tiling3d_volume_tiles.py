import gzip
import numpy as np
import pytest
from mudm_tools.tiling3d import volume_tiles as vt

SIZE = (100, 70, 30)          # columns, rows, slices
SHAPE = SIZE[::-1]            # (slices, rows, columns)
BRICK = (32, 32, 32)

def _cube(seed):
    return np.random.default_rng(seed).integers(0, 256, size=SHAPE, dtype=np.uint8)

def _reference_downsample(cube):
    pad = [(0, s % 2) for s in cube.shape]
    c = np.pad(cube, pad, mode="edge").astype(np.float64)
    z, y, x = (s // 2 for s in c.shape)
    return np.rint(c.reshape(z, 2, y, 2, x, 2).mean(axis=(1, 3, 5))).astype(np.uint8)

def test_zoom_rule():
    assert vt.max_zoom_for(SIZE, BRICK) == 2
    assert vt.level_size(SIZE, 2, 2) == (100, 70, 30)
    assert vt.level_size(SIZE, 2, 1) == (50, 35, 15)
    assert vt.level_size(SIZE, 2, 0) == (25, 18, 8)
    assert vt.max_zoom_for((10, 8, 6), BRICK) == 0

def test_downsample_matches_reference():
    cube = _cube(1)
    np.testing.assert_array_equal(vt.downsample(cube), _reference_downsample(cube))
    np.testing.assert_array_equal(vt.downsample(vt.downsample(cube)), _reference_downsample(_reference_downsample(cube)))

def test_level_matrix():
    m = [[0.9, 0, 0, -115.0], [0, 0.9, 0, -115.0], [0, 0, 2.0, -40.0], [0, 0, 0, 1]]
    got = np.asarray(vt.level_matrix(m, 1))
    # level voxel 0 is centred at full-resolution index 0.5 on every axis
    np.testing.assert_allclose(got @ [0, 0, 0, 1], np.asarray(m) @ [0.5, 0.5, 0.5, 1])
    np.testing.assert_allclose(vt.level_matrix(m, 0), m)

def test_write_assets_layout_and_range(tmp_path):
    a, b = _cube(2), _cube(3)
    assets = vt.write_volume_tiles(tmp_path, {"alpha": a, "beta": b}, windows={"alpha": (0, 10), "beta": (5, 20)}, brick=BRICK)
    assert [x["channel"] for x in assets] == ["alpha", "beta"]
    first = assets[0]
    assert first["role"] == "raster" and first["media_type"] == vt.BRICKS_MEDIA_TYPE
    assert first["href"] == "volume/alpha/{z}/{x}/{y}/{d}.bin.gz" and first["mudm:range"] == "volume/alpha/{z}/range.bin"
    assert first["volume_size_vx"] == [100, 70, 30] and first["max_zoom"] == 2 and first["tile_size"] == [32, 32, 32]
    assert first["is_default"] is True and assets[1]["is_default"] is False and first["mudm:window"] == [0, 10]
    assert "file" not in first
    # brick counts per zoom: 4x3x1, 2x2x1, 1
    assert len(list((tmp_path / "volume/alpha/2").rglob("*.bin.gz"))) == 12
    assert len(list((tmp_path / "volume/alpha/1").rglob("*.bin.gz"))) == 4
    assert len(list((tmp_path / "volume/alpha/0").rglob("*.bin.gz"))) == 1
    # the cropped edge brick (3, 2, 0) at zoom 2 holds 4 x 6 x 30 voxels
    raw = gzip.decompress((tmp_path / "volume/alpha/2/3/2/0.bin.gz").read_bytes())
    assert len(raw) == 4 * 6 * 30
    np.testing.assert_array_equal(np.frombuffer(raw, np.uint8).reshape(30, 6, 4), a[:, 64:70, 96:100])
    rng = (tmp_path / "volume/alpha/2/range.bin").read_bytes()
    assert len(rng) == 2 * 12
    assert rng[0] == int(a[:32, :32, :32].min()) and rng[1] == int(a[:32, :32, :32].max())

def test_read_levels_round_trip(tmp_path):
    a = _cube(4)
    [asset] = vt.write_volume_tiles(tmp_path, {"alpha": a}, windows={"alpha": (0, 1)}, brick=BRICK)
    np.testing.assert_array_equal(vt.read_volume_level(tmp_path, asset, 2), a)
    np.testing.assert_array_equal(vt.read_volume_level(tmp_path, asset, 1), _reference_downsample(a))
    np.testing.assert_array_equal(vt.read_volume_level(tmp_path, asset, 0), _reference_downsample(_reference_downsample(a)))

def test_tiny_volume_is_one_brick(tmp_path):
    a = np.random.default_rng(5).integers(0, 256, size=(6, 8, 10), dtype=np.uint8)
    [asset] = vt.write_volume_tiles(tmp_path, {"alpha": a}, windows={"alpha": (0, 1)}, brick=BRICK)
    assert asset["max_zoom"] == 0 and asset["volume_size_vx"] == [10, 8, 6]
    assert len(list((tmp_path / "volume/alpha").rglob("*.bin.gz"))) == 1
    assert (tmp_path / "volume/alpha/0/range.bin").read_bytes() == bytes([int(a.min()), int(a.max())])

def test_zero_channel_range(tmp_path):
    [asset] = vt.write_volume_tiles(tmp_path, {"alpha": np.zeros(SHAPE, np.uint8)}, windows={"alpha": (0, 1)}, brick=BRICK)
    assert set((tmp_path / "volume/alpha/2/range.bin").read_bytes()) == {0}
    assert asset["max_zoom"] == 2

def test_truncated_brick_raises(tmp_path):
    [asset] = vt.write_volume_tiles(tmp_path, {"alpha": _cube(6)}, windows={"alpha": (0, 1)}, brick=BRICK)
    path = tmp_path / "volume/alpha/2/0/0/0.bin.gz"
    path.write_bytes(gzip.compress(b"\x00" * 10))
    with pytest.raises(ValueError, match="brick 2/0/0/0"):
        vt.read_volume_level(tmp_path, asset, 2)

def test_errors(tmp_path):
    with pytest.raises(ValueError, match="differ in shape"):
        vt.write_volume_tiles(tmp_path, {"a": _cube(7), "b": np.zeros((3, 3, 3), np.uint8)}, windows={"a": (0, 1), "b": (0, 1)})
    with pytest.raises(ValueError, match="path-safe"):
        vt.write_volume_tiles(tmp_path, {"Bad Name": _cube(8)}, windows={"Bad Name": (0, 1)})
    with pytest.raises(ValueError, match="no channels"):
        vt.write_volume_tiles(tmp_path, {}, windows={})
    with pytest.raises(ValueError, match="no window for a channel"):
        vt.write_volume_tiles(tmp_path, {"a": _cube(7)}, windows={})
    with pytest.raises(ValueError, match="brick sizes must be positive"):
        vt.write_volume_tiles(tmp_path, {"a": _cube(7)}, windows={"a": (0, 1)}, brick=(0, 8, 8))
    [tiny] = vt.write_volume_tiles(tmp_path, {"a": np.zeros((2, 2, 2), np.uint8)}, windows={"a": (0, 1)}, brick=BRICK)
    with pytest.raises(ValueError, match="zoom out of range"):
        vt.read_volume_level(tmp_path, tiny, 1)

def test_volume_matrix_prefers_the_asset():
    d = {"multiscale": {"transformationMatrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}}
    own = {"multiscale": {"transformationMatrix": [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]}}
    assert vt.volume_matrix(d, own)[0][0] == 2
    assert vt.volume_matrix(d, {})[0][0] == 1
    with pytest.raises(KeyError):
        vt.volume_matrix({}, {})

def test_subdir_for_a_stack(tmp_path):
    [asset] = vt.write_volume_tiles(tmp_path, {"alpha": _cube(9)}, windows={"alpha": (0, 1)}, brick=BRICK, subdir="volume/stack-a")
    assert asset["href"].startswith("volume/stack-a/alpha/") and (tmp_path / "volume/stack-a/alpha/0/range.bin").is_file()


# --- single-file layout: one shard per channel and level ---------------------------------------

def _write_pair(tmp_path):
    cubes = {"alpha": _cube(10), "beta": _cube(11)}
    windows = {"alpha": (0, 10), "beta": (5, 20)}
    plain = tmp_path / "plain"
    shard = tmp_path / "shard"
    a = vt.write_volume_tiles(plain, cubes, windows=windows, brick=BRICK)
    b = vt.write_volume_tiles(shard, cubes, windows=windows, brick=BRICK, shard=True)
    return plain, shard, a, b


def test_shard_round_trip(tmp_path):
    plain, shard, a, b = _write_pair(tmp_path)
    for pa, sa in zip(a, b):
        name = sa["channel"]
        assert sa["href"] == f"volume/{name}/{{z}}.shard"
        assert sa["media_type"] == vt.SHARD_MEDIA_TYPE == "application/vnd.mudm.volume-shard"
        assert "mudm:range" not in sa
        assert {k: v for k, v in sa.items() if k not in ("href", "media_type")} == {
            k: v for k, v in pa.items() if k not in ("href", "media_type", "mudm:range")
        }
        assert not list((shard / "volume" / name).rglob("*.bin.gz"))
        assert not list((shard / "volume" / name).rglob("range.bin"))
        for zoom in range(sa["max_zoom"] + 1):
            assert (shard / "volume" / name / f"{zoom}.shard").is_file()
            np.testing.assert_array_equal(
                vt.read_volume_level(shard, sa, zoom), vt.read_volume_level(plain, pa, zoom)
            )
            grid, entries = vt.read_shard(shard / "volume" / name / f"{zoom}.shard")
            rng = (plain / "volume" / name / str(zoom) / "range.bin").read_bytes()
            assert len(entries) == grid[0] * grid[1] * grid[2] == len(rng) // 2
            assert [(e[2], e[3]) for e in entries] == [(rng[2 * i], rng[2 * i + 1]) for i in range(len(entries))]
            # offsets are absolute and bricks follow the directory in order
            assert entries[0][0] == 24 + 14 * len(entries)
            for prev, nxt in zip(entries, entries[1:]):
                assert nxt[0] == prev[0] + prev[1]


def test_pack_and_unpack_volume(tmp_path):
    import json

    cubes = {"alpha": _cube(12), "beta": _cube(13)}
    assets = vt.write_volume_tiles(tmp_path, cubes, windows={"alpha": (0, 1), "beta": (0, 2)}, brick=BRICK)
    (tmp_path / "tilejson3d.json").write_text(json.dumps({"name": "x", "assets": assets}, indent=2))

    def snapshot():
        return {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()}

    before = snapshot()
    written = vt.pack_volume(tmp_path)
    assert written and all(w.endswith(".shard") or w.endswith("tilejson3d.json") for w in written)
    after = snapshot()
    assert not [k for k in after if k.endswith(".bin.gz") or k.endswith("range.bin")]
    assert sorted(k for k in after if k.endswith(".shard")) == sorted(
        f"volume/{n}/{z}.shard" for n in cubes for z in range(assets[0]["max_zoom"] + 1)
    )
    assert not [p for p in (tmp_path / "volume").rglob("*") if p.is_dir() and not any(p.iterdir())]
    desc = json.loads((tmp_path / "tilejson3d.json").read_text())
    assert all(a["media_type"] == vt.SHARD_MEDIA_TYPE and "mudm:range" not in a for a in desc["assets"])
    for a, cube in zip(desc["assets"], cubes.values()):
        np.testing.assert_array_equal(vt.read_volume_level(tmp_path, a, a["max_zoom"]), cube)
    assert vt.pack_volume(tmp_path) == []
    assert snapshot() == after

    assert vt.unpack_volume(tmp_path)
    assert snapshot() == before
    assert vt.unpack_volume(tmp_path) == []


def test_read_shard_rejects_wrong_magic(tmp_path):
    _, shard, _, b = _write_pair(tmp_path)
    path = shard / "volume" / "alpha" / "0.shard"
    data = bytearray(path.read_bytes())
    data[0:8] = b"notashrd"
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="not a shard"):
        vt.read_shard(path)
    data[0:8] = vt.SHARD_MAGIC
    data[8] = 9
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="not a shard"):
        vt.read_shard(path)


def test_read_volume_level_rejects_wrong_grid(tmp_path):
    _, shard, _, b = _write_pair(tmp_path)
    asset = dict(b[0])
    asset["tile_size"] = [16, 32, 32]   # a different grid than the one the shards were written with
    with pytest.raises(ValueError, match="shard .* has the wrong grid"):
        vt.read_volume_level(shard, asset, 2)


def test_read_shard_zero_length_entry_leaves_zeros(tmp_path):
    import struct

    _, shard, _, b = _write_pair(tmp_path)
    path = shard / "volume" / "alpha" / "2.shard"
    data = bytearray(path.read_bytes())
    off, length, lo, hi = struct.unpack_from("<QIBB", data, 24)   # the first entry
    struct.pack_into("<QIBB", data, 24, off, 0, lo, hi)
    path.write_bytes(bytes(data))
    got = vt.read_volume_level(shard, b[0], 2)
    np.testing.assert_array_equal(got[:32, :32, :32], 0)
    np.testing.assert_array_equal(got[:, :, 32:], _cube(10)[:, :, 32:])


def test_pack_cli(tmp_path, capsys):
    import json
    from mudm_tools import pack

    assets = vt.write_volume_tiles(tmp_path, {"alpha": _cube(14)}, windows={"alpha": (0, 1)}, brick=BRICK)
    (tmp_path / "tilejson3d.json").write_text(json.dumps({"assets": assets}))
    assert pack.main(["--3d", str(tmp_path)]) == 0
    assert capsys.readouterr().out == f"packed: {tmp_path}\n"
    assert pack.main(["--3d", str(tmp_path)]) == 0
    assert capsys.readouterr().out == f"unchanged: {tmp_path}\n"
    assert pack.main(["--3d", "--unpack", str(tmp_path)]) == 0
    assert capsys.readouterr().out == f"unpacked: {tmp_path}\n"


def test_pack_leaves_absolute_assets_alone(tmp_path):
    import json

    assets = [{**a, "href": "/tiles/other/" + a["href"], "mudm:range": "/tiles/other/" + a["mudm:range"]}
              for a in vt.write_volume_tiles(tmp_path / "src", {"alpha": _cube(15)}, windows={"alpha": (0, 1)}, brick=BRICK)]
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "tilejson3d.json").write_text(json.dumps({"assets": assets}))
    before = (scene / "tilejson3d.json").read_bytes()
    assert vt.pack_volume(scene) == [] and vt.unpack_volume(scene) == []
    assert (scene / "tilejson3d.json").read_bytes() == before
