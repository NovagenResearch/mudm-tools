"""PMTiles archives for 2D tile pyramids: writer, reader, pack and unpack."""

import json
from pathlib import Path

import pytest
from pmtiles.tile import Compression, TileType

from mudm_tools.pack import main as pack_main
from mudm_tools.tiling2d import (
    PMTILES_MEDIA_TYPE,
    archive_header,
    pack_dataset,
    read_archive_tile,
    unpack_dataset,
    write_archive,
)

VECTOR_TYPE = "application/vnd.mapbox-vector-tile"


def _tiles(tree: Path, ext: str, zooms=(0, 1)) -> dict[tuple[int, int, int], bytes]:
    made = {}
    for z in zooms:
        for x in range(2**z):
            for y in range(2**z):
                data = f"tile-{z}-{x}-{y}".encode() * 3
                path = tree / str(z) / str(x) / f"{y}{ext}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                made[(z, x, y)] = data
    return made


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_write_archive_round_trip(tmp_path):
    made = _tiles(tmp_path / "tree", ".png")
    archive = tmp_path / "out.pmtiles"
    assert write_archive(tmp_path / "tree", archive, tile_type=TileType.PNG, name="demo") == len(made)
    for (z, x, y), data in made.items():
        assert read_archive_tile(archive, z, x, y) == data
    assert read_archive_tile(archive, 5, 0, 0) is None
    header = archive_header(archive)
    assert header["tile_type"] == TileType.PNG
    assert header["tile_compression"] == Compression.NONE
    assert (header["min_zoom"], header["max_zoom"]) == (0, 1)
    assert header["version"] == 3 and header["clustered"] is True
    assert (header["min_lon_e7"], header["min_lat_e7"]) == (-1800000000, -850000000)
    assert (header["max_lon_e7"], header["max_lat_e7"]) == (1800000000, 850000000)
    assert (header["center_zoom"], header["center_lon_e7"], header["center_lat_e7"]) == (0, 0, 0)


def test_vector_archive_carries_layers(tmp_path):
    from pmtiles.reader import MmapSource, Reader

    _tiles(tmp_path / "v", ".pbf", zooms=(0,))
    layers = [{"id": "regions", "minzoom": 0, "maxzoom": 0}]
    archive = tmp_path / "v.pmtiles"
    write_archive(tmp_path / "v", archive, tile_type=TileType.MVT, vector_layers=layers, name="v")
    assert archive_header(archive)["tile_type"] == TileType.MVT
    with open(archive, "rb") as handle:
        meta = Reader(MmapSource(handle)).metadata()
    assert meta["vector_layers"] == layers
    assert meta["type"] == "overlay"


def test_mixed_extensions_refused(tmp_path):
    _tiles(tmp_path / "t", ".png", zooms=(0,))
    (tmp_path / "t" / "0" / "0" / "1.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="mixed tile formats"):
        write_archive(tmp_path / "t", tmp_path / "a.pmtiles", tile_type=TileType.PNG)


def test_empty_tree_refused(tmp_path):
    (tmp_path / "t").mkdir()
    with pytest.raises(ValueError, match="no tiles"):
        write_archive(tmp_path / "t", tmp_path / "a.pmtiles", tile_type=TileType.PNG)


def _dataset(folder: Path) -> Path:
    _tiles(folder / "raster", ".jpg")
    _tiles(folder / "vectors", ".pbf")
    layers = [{"id": "regions", "minzoom": 0, "maxzoom": 1}]
    descriptor = {
        "name": "demo",
        "assets": [
            {"role": "raster", "href": "raster/{z}/{x}/{y}.jpg", "max_zoom": 1, "title": "image"},
            {"role": "vector", "href": "vectors/{z}/{x}/{y}.pbf", "media_type": VECTOR_TYPE},
        ],
        "vector_layers": layers,
    }
    (folder / "tilejson.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    meta = {"name": "demo", "rasters": [{"path": "raster/{z}/{x}/{y}.jpg"}], "vectors": {"path": "vectors/{z}/{x}/{y}.pbf"}}
    (folder / "metadata.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return folder


def test_pack_and_unpack_dataset(tmp_path):
    folder = _dataset(tmp_path / "d")
    before = _snapshot(folder)
    assert sorted(pack_dataset(folder)) == ["raster.pmtiles", "vectors.pmtiles"]
    assert (folder / "raster.pmtiles").is_file() and (folder / "vectors.pmtiles").is_file()
    assert not (folder / "raster").exists() and not (folder / "vectors").exists()
    assets = json.loads((folder / "tilejson.json").read_text())["assets"]
    assert [a["href"] for a in assets] == ["raster.pmtiles", "vectors.pmtiles"]
    assert all(a["media_type"] == PMTILES_MEDIA_TYPE for a in assets)
    assert [a["mudm:tree"] for a in assets] == ["raster/{z}/{x}/{y}.jpg", "vectors/{z}/{x}/{y}.pbf"]
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["rasters"][0]["path"] == "raster.pmtiles" and meta["vectors"]["path"] == "vectors.pmtiles"
    from pmtiles.reader import MmapSource, Reader

    with open(folder / "vectors.pmtiles", "rb") as handle:
        assert Reader(MmapSource(handle)).metadata()["vector_layers"][0]["id"] == "regions"
    assert pack_dataset(folder) == []
    assert sorted(unpack_dataset(folder)) == ["raster", "vectors"]
    assert _snapshot(folder) == before
    assert unpack_dataset(folder) == []


def test_pack_keeps_tree_when_asked(tmp_path):
    folder = _dataset(tmp_path / "d")
    pack_dataset(folder, keep_tree=True)
    assert (folder / "raster" / "0" / "0" / "0.jpg").is_file()
    assert (folder / "raster.pmtiles").is_file()


def test_pack_relinks_archive_without_tree(tmp_path):
    folder = _dataset(tmp_path / "d")
    pack_dataset(folder)
    descriptor = json.loads((folder / "tilejson.json").read_text())
    for asset in descriptor["assets"]:
        asset["href"] = asset.pop("mudm:tree")
        if asset["role"] == "raster":
            asset.pop("media_type", None)
    (folder / "tilejson.json").write_text(json.dumps(descriptor))
    assert sorted(pack_dataset(folder)) == ["raster.pmtiles", "vectors.pmtiles"]  # relinked, nothing written
    assets = json.loads((folder / "tilejson.json").read_text())["assets"]
    assert assets[0]["href"] == "raster.pmtiles" and assets[0]["media_type"] == PMTILES_MEDIA_TYPE


def _stack(folder: Path) -> Path:
    for name in ("z000", "z001"):
        _tiles(folder / "raster" / "chan" / name, ".png", zooms=(0,))
    descriptor = {"name": "s", "assets": [{"role": "raster", "href": "raster/chan/{d}/{z}/{x}/{y}.png"}]}
    (folder / "tilejson.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    return folder


def test_pack_skips_stacks_unless_asked(tmp_path):
    folder = _stack(tmp_path / "s")
    before = _snapshot(folder)
    assert pack_dataset(folder) == []
    assert _snapshot(folder) == before
    assert sorted(pack_dataset(folder, stacks=True)) == ["raster/chan/z000.pmtiles", "raster/chan/z001.pmtiles"]
    asset = json.loads((folder / "tilejson.json").read_text())["assets"][0]
    assert asset["href"] == "raster/chan/{d}.pmtiles"
    assert asset["mudm:tree"] == "raster/chan/{d}/{z}/{x}/{y}.png"
    assert not (folder / "raster" / "chan" / "z000").exists()
    assert sorted(unpack_dataset(folder)) == ["raster/chan/z000", "raster/chan/z001"]
    assert _snapshot(folder) == before
    assert (folder / "raster" / "chan" / "z001" / "0" / "0" / "0.png").is_file()


def test_pack_cli_2d(tmp_path, capsys):
    folder = _dataset(tmp_path / "d")
    assert pack_main(["--2d", str(folder)]) == 0
    assert capsys.readouterr().out == f"packed: {folder}\n"
    assert pack_main(["--2d", str(folder)]) == 0
    assert capsys.readouterr().out == f"unchanged: {folder}\n"
    assert pack_main(["--2d", "--unpack", str(folder)]) == 0
    assert capsys.readouterr().out == f"unpacked: {folder}\n"
    assert pack_main(["--2d", str(tmp_path / "missing")]) == 1
    assert capsys.readouterr().out == f"failed: {tmp_path / 'missing'} FileNotFoundError\n"


def test_unpack_restores_jpeg_extension(tmp_path):
    folder = tmp_path / "d"
    _tiles(folder / "raster", ".jpeg", zooms=(0,))
    descriptor = {"name": "j", "assets": [{"role": "raster", "href": "raster/{z}/{x}/{y}.jpeg"}]}
    (folder / "tilejson.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    before = _snapshot(folder)
    assert pack_dataset(folder) == ["raster.pmtiles"]
    assert unpack_dataset(folder) == ["raster"]
    assert _snapshot(folder) == before


def test_unknown_tile_format_refused(tmp_path):
    folder = tmp_path / "d"
    _tiles(folder / "raster", ".webp", zooms=(0,))
    descriptor = {"name": "w", "assets": [{"role": "raster", "href": "raster/{z}/{x}/{y}.webp"}]}
    (folder / "tilejson.json").write_text(json.dumps(descriptor), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown tile format"):
        pack_dataset(folder)


def test_failed_pack_keeps_every_tree_and_the_descriptor(tmp_path):
    folder = _dataset(tmp_path / "d")
    (folder / "vectors" / "0" / "0" / "1.png").write_bytes(b"x")  # a second format: the vector asset fails
    before = _snapshot(folder)
    with pytest.raises(ValueError, match="mixed tile formats"):
        pack_dataset(folder)
    assert not list(folder.glob("*.tmp"))
    after = _snapshot(folder)
    assert all(after[name] == data for name, data in before.items())  # nothing lost or changed
    assert (folder / "raster" / "0" / "0" / "0.jpg").is_file()
    assert json.loads((folder / "tilejson.json").read_text())["assets"][0]["href"] == "raster/{z}/{x}/{y}.jpg"


def test_pack_cli_rejects_flags_that_do_not_apply(tmp_path):
    with pytest.raises(SystemExit):
        pack_main(["--3d", "--keep-tree", str(tmp_path)])
    with pytest.raises(SystemExit):
        pack_main(["--2d", "--3d", str(tmp_path)])


def test_pack_removes_only_the_packed_tiles(tmp_path):
    folder = _dataset(tmp_path / "d")
    (folder / "vectors" / "metadata.json").write_text('{"a": 1}', encoding="utf-8")
    pack_dataset(folder)
    assert not (folder / "raster").exists()
    assert sorted(p.name for p in (folder / "vectors").rglob("*") if p.is_file()) == ["metadata.json"]
    assert not (folder / "vectors" / "0").exists()


def test_pack_keeps_extension_case(tmp_path):
    folder = tmp_path / "d"
    _tiles(folder / "raster", ".JPG", zooms=(0,))
    descriptor = {"name": "j", "assets": [{"role": "raster", "href": "raster/{z}/{x}/{y}.JPG"}]}
    (folder / "tilejson.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    before = _snapshot(folder)
    assert pack_dataset(folder) == ["raster.pmtiles"]
    assert unpack_dataset(folder) == ["raster"]
    assert _snapshot(folder) == before


def test_pack_stack_of_vectors_carries_layers_and_singular_raster_path(tmp_path):
    from pmtiles.reader import MmapSource, Reader

    folder = tmp_path / "v"
    _tiles(folder / "vectors" / "z000", ".pbf", zooms=(0,))
    layers = [{"id": "regions", "minzoom": 0, "maxzoom": 0}]
    descriptor = {
        "name": "v",
        "assets": [{"role": "vector", "href": "vectors/{d}/{z}/{x}/{y}.pbf"}],
        "vector_layers": layers,
    }
    (folder / "tilejson.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    pack_dataset(folder, stacks=True)
    with open(folder / "vectors" / "z000.pmtiles", "rb") as handle:
        assert Reader(MmapSource(handle)).metadata()["vector_layers"][0]["id"] == "regions"
    folder2 = _dataset(tmp_path / "r")
    meta = {"raster": {"path": "raster/{z}/{x}/{y}.jpg"}}
    (folder2 / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    pack_dataset(folder2)
    assert json.loads((folder2 / "metadata.json").read_text())["raster"]["path"] == "raster.pmtiles"


def test_pack_cli_3d_reports_failures_and_goes_on(tmp_path, capsys):
    bare = tmp_path / "bare"
    bare.mkdir()
    assert pack_main(["--3d", str(bare)]) == 1
    assert capsys.readouterr().out.startswith(f"failed: {bare} ")
