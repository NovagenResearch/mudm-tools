"""PMTiles archives for 2D tile pyramids.

A pyramid on disk is one file per tile (``raster/{z}/{x}/{y}.png``, ``vectors/{z}/{x}/{y}.pbf``).
``write_archive`` packs one pyramid into a single PMTiles v3 archive that a client reads by HTTP
byte ranges; ``pack_dataset`` does it for every raster and vector asset of a dataset folder and
rewrites the descriptor, ``unpack_dataset`` restores the trees.

Vector tiles are stored gzip-compressed and the archive's header says so (``tile_compression``): a
range response is not compressed on the way, so the tile has to be. Image tiles (PNG, JPEG) are
compressed already and are stored as they are. A reader goes by the header: ``read_archive_tile``
and ``unpack_dataset`` give back the tile as the tree held it, from either kind of archive.
"""

from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path
from typing import Any

from pmtiles.reader import MmapSource, Reader, all_tiles
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer

PMTILES_MEDIA_TYPE = "application/vnd.pmtiles"
VECTOR_MEDIA_TYPE = "application/vnd.mapbox-vector-tile"
TILE_TYPES = {".png": TileType.PNG, ".jpg": TileType.JPEG, ".jpeg": TileType.JPEG, ".pbf": TileType.MVT}

DESCRIPTOR_FILE = "tilejson.json"
METADATA_FILE = "metadata.json"
TREE_KEY = "mudm:tree"
# zlib's own default level: on vector tiles a higher one gains next to nothing for more time.
_GZIP_LEVEL = 6
_GZIP_MAGIC = b"\x1f\x8b"
_TAIL = re.compile(r"/\{z\}/\{x\}/\{y\}(\.[A-Za-z0-9]+)$")
_SLICE = re.compile(r"z\d+")


def _tile_files(tree: Path) -> list[tuple[int, int, int, Path]]:
    found = []
    for path in tree.glob("*/*/*"):
        if not path.is_file():
            continue
        try:
            found.append((int(path.parent.parent.name), int(path.parent.name), int(path.stem), path))
        except ValueError:
            continue
    return found


def write_archive(
    tree: Path,
    archive: Path,
    *,
    tile_type: TileType,
    vector_layers: list[dict] | None = None,
    name: str = "",
) -> int:
    """Pack the ``<z>/<x>/<y>.<ext>`` tree into the PMTiles archive; returns the tile count.

    One extension only (``ValueError("mixed tile formats")``); an empty tree raises
    ``ValueError("no tiles")``. Tiles are written in tile-id order, so the archive is clustered.

    A vector tile (``TileType.MVT``) is stored gzip-compressed, with ``tile_compression`` ``GZIP`` in
    the header; the same tiles give the same archive bytes with one zlib build. A vector tile that
    is gzip-compressed in the tree already is a ``ValueError`` naming it, and no archive is left.
    Any other tile is stored as its file is, with ``tile_compression`` ``NONE``.
    """
    files = _tile_files(Path(tree))
    if not files:
        raise ValueError("no tiles")
    if len({path.suffix.lower() for *_, path in files}) > 1:
        raise ValueError("mixed tile formats")
    files.sort(key=lambda item: zxy_to_tileid(item[0], item[1], item[2]))
    compress = tile_type == TileType.MVT
    header = {
        "version": 3,
        "tile_type": tile_type,
        "tile_compression": Compression.GZIP if compress else Compression.NONE,
        "min_lon_e7": -1800000000,
        "min_lat_e7": -850000000,
        "max_lon_e7": 1800000000,
        "max_lat_e7": 850000000,
        "center_zoom": 0,
        "center_lon_e7": 0,
        "center_lat_e7": 0,
    }
    metadata: dict[str, Any] = {"name": name, "type": "overlay"}
    if tile_type == TileType.MVT:
        metadata["vector_layers"] = vector_layers or []
    try:
        with open(archive, "wb") as handle:
            writer = Writer(handle)
            for z, x, y, path in files:
                data = path.read_bytes()
                if compress:
                    if data[:2] == _GZIP_MAGIC:
                        raise ValueError(f"vector tile is already gzip-compressed: {path}")
                    # no time stamp in the gzip header: equal tiles stay equal, and are stored once
                    data = gzip.compress(data, compresslevel=_GZIP_LEVEL, mtime=0)
                writer.write_tile(zxy_to_tileid(z, x, y), data)
            writer.finalize(header, metadata)
    except BaseException:
        Path(archive).unlink(missing_ok=True)  # not a half-written archive
        raise
    return len(files)


def _plain(data: bytes, header: dict) -> bytes:
    """A stored tile as the tree held it, by the ``tile_compression`` of the archive's header."""
    compression = header["tile_compression"]
    if compression == Compression.GZIP:
        return gzip.decompress(data)
    if compression in (Compression.NONE, Compression.UNKNOWN):
        return bytes(data)
    raise ValueError(f"unsupported tile compression: {compression.name}")


def read_archive_tile(archive: Path, z: int, x: int, y: int) -> bytes | None:
    """Tile ``z/x/y`` as the tree held it, or ``None`` when the archive has none.

    A tile the archive stores gzip-compressed is returned decompressed. An archive with another
    tile compression (Brotli, Zstandard: not written here) is a ``ValueError``.
    """
    with open(archive, "rb") as handle:
        reader = Reader(MmapSource(handle))
        data = reader.get(z, x, y)
        return None if data is None else _plain(data, reader.header())


def archive_header(archive: Path) -> dict:
    """The archive's header as the ``pmtiles`` package's dict."""
    with open(archive, "rb") as handle:
        return Reader(MmapSource(handle)).header()


def _unpack_archive(archive: Path, tree: Path, ext: str) -> None:
    """Write the archive's tiles as ``tree/<z>/<x>/<y><ext>``."""
    with open(archive, "rb") as handle:
        source = MmapSource(handle)
        header = Reader(source).header()
        for (z, x, y), data in all_tiles(source):
            target = tree / str(z) / str(x) / f"{y}{ext}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_plain(data, header))


def _split(template: str) -> tuple[str, str] | None:
    """``(root, extension)`` of a template ending ``/{z}/{x}/{y}.<ext>``, else ``None``."""
    match = _TAIL.search(template)
    if not match:
        return None
    return template[: match.start()], match.group(1)


def _slice_names(prefix: Path, suffix: str) -> list[str]:
    """Names ``z<digits>`` of the slice folders (``suffix`` empty) or archives (``.pmtiles``) in ``prefix``."""
    if not prefix.is_dir():
        return []
    names = []
    for path in prefix.iterdir():
        if suffix:
            stem = path.name[: -len(suffix)] if path.name.endswith(suffix) and path.is_file() else ""
        else:
            stem = path.name if path.is_dir() else ""
        if _SLICE.fullmatch(stem):
            names.append(stem)
    return sorted(names)


def _prune(folder: Path, stop: Path) -> None:
    while folder != stop and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
        folder = folder.parent


def _remove_tiles(files: list[Path], stop: Path) -> None:
    """Delete the packed tile files, then the folders that became empty (other files stay)."""
    for path in files:
        path.unlink(missing_ok=True)
    for folder in sorted({path.parent for path in files}, key=lambda f: len(f.parts), reverse=True):
        _prune(folder, stop)


def _pack_one(tree: Path, archive: Path, ext: str, layers: list[dict] | None, name: str) -> None:
    """Write the archive beside its final place, then rename it in; the tree is the caller's to remove."""
    tmp = archive.with_name(archive.name + ".tmp")
    archive.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_archive(
            tree, tmp, tile_type=TILE_TYPES[ext.lower()], vector_layers=layers if ext.lower() == ".pbf" else None, name=name
        )
        os.replace(tmp, archive)
    finally:
        if tmp.exists():
            tmp.unlink()


def pack_dataset(
    dataset_dir: Path,
    *,
    keep_tree: bool = False,
    stacks: bool = False,
    roles: tuple[str, ...] = ("raster", "vector"),
) -> list[str]:
    """Pack the dataset's raster and vector pyramids into PMTiles archives; returns the archives
    written or relinked.

    Every asset with role ``raster`` or ``vector`` whose ``href`` ends in ``/{z}/{x}/{y}.<ext>`` is
    packed: its href becomes the archive path, ``media_type`` ``PMTILES_MEDIA_TYPE`` and ``mudm:tree``
    the template it replaced. A template with ``{d}`` is a stack, packed (one archive per slice
    folder) only with ``stacks``. An asset whose tree is gone but whose archive exists is relinked
    without writing (its archives are returned too). The descriptor is written before any tree is
    removed, so an error leaves every tree in place. Trees are removed unless ``keep_tree``; ``[]``
    when nothing changed. ``roles`` limits the assets considered.
    """
    dataset = Path(dataset_dir)
    descriptor_path = dataset / DESCRIPTOR_FILE
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    layers = descriptor.get("vector_layers")
    written: list[str] = []
    packed_files: list[Path] = []
    renames: dict[str, str] = {}
    for asset in descriptor.get("assets", []):
        if asset.get("role") not in roles or TREE_KEY in asset:
            continue
        split = _split(str(asset.get("href", "")))
        if split is None:
            continue
        root, ext = split
        if ext.lower() not in TILE_TYPES:
            raise ValueError("unknown tile format")
        template = asset["href"]
        if "{d}" in root:
            if not stacks or not root.endswith("/{d}"):
                continue
            prefix = dataset / root[: -len("/{d}")]
            names = _slice_names(prefix, "")
            archived = _slice_names(prefix, ".pmtiles")
            if not names and not archived:
                continue
            for n in names:
                _pack_one(prefix / n, prefix / f"{n}.pmtiles", ext, layers if asset["role"] == "vector" else None, dataset.name)
                packed_files.extend(p for *_, p in _tile_files(prefix / n))
            for n in sorted(set(names) | set(archived)):
                written.append((prefix / f"{n}.pmtiles").relative_to(dataset).as_posix())
        else:
            tree = dataset / root
            archive = dataset / f"{root}.pmtiles"
            if tree.is_dir():
                _pack_one(tree, archive, ext, layers if asset["role"] == "vector" else None, dataset.name)
                packed_files.extend(p for *_, p in _tile_files(tree))
            elif not archive.is_file():
                continue
            written.append(archive.relative_to(dataset).as_posix())
        new_href = f"{root}.pmtiles"
        renames[template] = new_href
        asset["href"] = new_href
        asset["media_type"] = PMTILES_MEDIA_TYPE
        asset[TREE_KEY] = template
    if not renames:
        return []
    _write_json(descriptor_path, descriptor, indent=2)
    _rewrite_metadata(dataset / METADATA_FILE, renames)
    if not keep_tree:
        _remove_tiles(packed_files, dataset)
    return written


def _write_json(path: Path, data: Any, indent: int | None) -> None:
    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")


def _rewrite_metadata(path: Path, renames: dict[str, str]) -> None:
    """Swap old paths for new in ``rasters[i].path``, ``raster.path`` and ``vectors.path`` of ``metadata.json``."""
    if not path.is_file() or not renames:
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    entries = [e for e in meta.get("rasters", []) if isinstance(e, dict)]
    if isinstance(meta.get("raster"), dict):
        entries.append(meta["raster"])
    if isinstance(meta.get("vectors"), dict):
        entries.append(meta["vectors"])
    touched = False
    for entry in entries:
        if entry.get("path") in renames:
            entry["path"] = renames[entry["path"]]
            touched = True
    if touched:
        _write_json(path, meta, indent=None)


def unpack_dataset(dataset_dir: Path) -> list[str]:
    """The inverse of ``pack_dataset`` through ``mudm:tree``; returns the trees restored.

    The descriptor is rewritten before the archives are removed. An asset whose archives are
    missing is pointed back at its template all the same (nothing is restored for it, so it is
    not in the result).
    """
    dataset = Path(dataset_dir)
    descriptor_path = dataset / DESCRIPTOR_FILE
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    restored: list[str] = []
    gone: list[Path] = []
    renames: dict[str, str] = {}
    for asset in descriptor.get("assets", []):
        template = asset.get(TREE_KEY)
        split = _split(template) if template else None
        if split is None:
            continue
        root, ext = split
        archived = asset["href"]
        if "{d}" in root:
            prefix = dataset / root[: -len("/{d}")]
            for name in _slice_names(prefix, ".pmtiles"):
                _unpack_archive(prefix / f"{name}.pmtiles", prefix / name, ext)
                gone.append(prefix / f"{name}.pmtiles")
                restored.append((prefix / name).relative_to(dataset).as_posix())
        else:
            archive = dataset / archived
            if archive.is_file():
                _unpack_archive(archive, dataset / root, ext)
                gone.append(archive)
                restored.append(root)
        renames[archived] = template
        asset["href"] = template
        del asset[TREE_KEY]
        if asset.get("role") == "vector":
            asset["media_type"] = VECTOR_MEDIA_TYPE
        else:
            asset.pop("media_type", None)
    if not renames:
        return []
    _write_json(descriptor_path, descriptor, indent=2)
    _rewrite_metadata(dataset / METADATA_FILE, renames)
    for archive in gone:
        archive.unlink()
    return restored
