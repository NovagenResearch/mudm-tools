"""Multiscale brick writer and reader for 3D raster volumes.

A volume is a uint8 cube shaped ``(slices, rows, columns)``. The writer cuts it
into bricks and builds a pyramid of levels, one per zoom.

Layout, under ``<dataset_dir>/<subdir>/<channel>/``:

* ``<z>/<x>/<y>/<d>.bin.gz``: one brick, where ``z`` is the zoom and ``x``,
  ``y``, ``d`` count bricks along columns, rows and slices. Brick bytes are
  uint8, column fastest, then row, then slice, cropped at the volume edges, and
  compressed with gzip level 6.
* ``<z>/range.bin``: two bytes (min, max) per brick of that level, bricks
  ordered x fastest, then y, then d.

Zoom rule: the highest zoom ``max_zoom`` is the full resolution; each lower zoom
halves every axis (rounding up, odd axes padded by repeating the last voxel,
2x2x2 mean). ``max_zoom`` is the smallest ``k`` for which the level at zoom 0,
``ceil(size / 2**k)``, fits in one brick on every axis.

Brick rule: brick ``(x, y, d)`` of a level is
``cube[d*bz:(d+1)*bz, y*by:(y+1)*by, x*bx:(x+1)*bx]``.

Single-file layout (``shard=True``, or ``pack_volume``): one file per channel and
level, ``<channel>/<z>.shard``, read by HTTP byte ranges. It holds, in order, a
24-byte header (``SHARD_HEADER``: magic ``mudmshrd``, version 1, three reserved
zero bytes, then the brick grid ``gx``, ``gy``, ``gd``), a directory of one
14-byte entry per brick (``SHARD_ENTRY``: offset from the file start, length,
min, max; bricks ordered x fastest, then y, then d, as ``range.bin``) and then
the same gzip streams as the per-file layout, in the same order. A length of 0
means the brick is not stored and is all zero. The asset's media type is
``SHARD_MEDIA_TYPE``, its ``href`` is ``<subdir>/<channel>/{z}.shard`` and it has
no ``mudm:range``.

Memory: the writer holds the full cube and one downsampled copy of it at a
time: about one and a quarter times the cube while a level is downsampled,
plus a padded copy when an axis is odd. There is no streaming.
"""

from __future__ import annotations

import gzip
import json
import re
import struct
from math import ceil
from pathlib import Path

import numpy as np

BRICKS_MEDIA_TYPE: str = "application/vnd.mudm.volume-bricks"
SHARD_MEDIA_TYPE: str = "application/vnd.mudm.volume-shard"
SHARD_MAGIC: bytes = b"mudmshrd"
SHARD_VERSION: int = 1
SHARD_HEADER = struct.Struct("<8sB3xIII")  # magic, version, 3 reserved bytes, gx, gy, gd
SHARD_ENTRY = struct.Struct("<QIBB")  # offset from the file start, length, min, max
DEFAULT_BRICK: tuple[int, int, int] = (64, 64, 64)

_NAME = re.compile(r"[a-z0-9-]+")


def max_zoom_for(size: tuple[int, int, int], brick: tuple[int, int, int]) -> int:
    """Return the smallest zoom count so the coarsest level fits one brick.

    ``size`` and ``brick`` are ``(columns, rows, slices)``; integer arithmetic.
    """
    k = 0
    while any(-(-size[i] // (2**k)) > brick[i] for i in range(3)):
        k += 1
    return k


def level_size(size: tuple[int, int, int], max_zoom: int, zoom: int) -> tuple[int, int, int]:
    """Return ``(columns, rows, slices)`` of the level at ``zoom``."""
    f = 2 ** (max_zoom - zoom)
    return (ceil(size[0] / f), ceil(size[1] / f), ceil(size[2] / f))


def downsample(cube: np.ndarray) -> np.ndarray:
    """Halve every axis of a ``(slices, rows, columns)`` uint8 cube.

    Odd axes are padded by repeating the last voxel; each output voxel is the
    rounded mean of a 2x2x2 block.
    """
    pad = [(0, s % 2) for s in cube.shape]
    c = np.pad(cube, pad, mode="edge") if any(p[1] for p in pad) else cube
    z, y, x = (s // 2 for s in c.shape)
    s = c.reshape(z, 2, y, 2, x, 2).sum(axis=(1, 3, 5), dtype=np.uint16)
    return np.rint(s / np.float32(8)).astype(np.uint8)


def level_matrix(matrix: list[list[float]], levels_down: int) -> list[list[float]]:
    """Return the voxel-to-world matrix of a level ``levels_down`` below full."""
    s = float(2**levels_down)
    h = (s - 1.0) / 2.0
    scale = np.array(
        [[s, 0, 0, h], [0, s, 0, h], [0, 0, s, h], [0, 0, 0, 1]], dtype=np.float64
    )
    return (np.asarray(matrix, dtype=np.float64) @ scale).tolist()


def _grid(size: tuple[int, int, int], brick: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        ceil(size[0] / brick[0]),
        ceil(size[1] / brick[1]),
        ceil(size[2] / brick[2]),
    )


def _shard_bytes(grid: tuple[int, int, int], packed: list[bytes], ranges: bytes) -> bytes:
    """One shard: header, directory (offset, length, min, max per brick) and the gzip streams in order."""
    out = bytearray(SHARD_HEADER.pack(SHARD_MAGIC, SHARD_VERSION, *grid))
    offset = SHARD_HEADER.size + SHARD_ENTRY.size * len(packed)
    for i, data in enumerate(packed):
        out += SHARD_ENTRY.pack(offset, len(data), ranges[2 * i], ranges[2 * i + 1])
        offset += len(data)
    for data in packed:
        out += data
    return bytes(out)


def _write_level(
    cube: np.ndarray,
    channel_dir: Path,
    zoom: int,
    brick: tuple[int, int, int],
    *,
    shard: bool = False,
) -> None:
    bx, by, bz = brick
    slices, rows, cols = cube.shape
    gx, gy, gd = _grid((cols, rows, slices), brick)
    ranges = bytearray()
    packed: list[bytes] = []
    for d in range(gd):
        for y in range(gy):
            for x in range(gx):
                sub = cube[d * bz : (d + 1) * bz, y * by : (y + 1) * by, x * bx : (x + 1) * bx]
                data = gzip.compress(np.ascontiguousarray(sub).tobytes(), compresslevel=6, mtime=0)
                if shard:
                    packed.append(data)
                else:
                    path = channel_dir / str(zoom) / str(x) / str(y) / f"{d}.bin.gz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                ranges += bytes([int(sub.min()), int(sub.max())])
    if not shard:
        (channel_dir / str(zoom) / "range.bin").write_bytes(bytes(ranges))
        return
    channel_dir.mkdir(parents=True, exist_ok=True)
    (channel_dir / f"{zoom}.shard").write_bytes(_shard_bytes((gx, gy, gd), packed, bytes(ranges)))


def write_volume_tiles(
    dataset_dir: Path,
    channels: dict[str, np.ndarray],
    *,
    windows: dict[str, tuple[float, float]],
    brick: tuple[int, int, int] = DEFAULT_BRICK,
    subdir: str = "volume",
    shard: bool = False,
) -> list[dict]:
    """Write every channel's bricks and ranges; return one asset dict each.

    With ``shard`` each channel and level is one ``<zoom>.shard`` file instead of
    brick files and a ``range.bin`` (see the module docstring).

    ``channels`` maps path-safe names to uint8 cubes of equal
    ``(slices, rows, columns)`` shape. ``windows`` gives each channel's display
    window, recorded as ``mudm:window``.
    """
    if not channels:
        raise ValueError("no channels")
    if any(not _NAME.fullmatch(name) for name in channels):
        raise ValueError("channel name not path-safe")
    if not set(channels) <= set(windows):
        raise ValueError("no window for a channel")
    if min(brick) < 1:
        raise ValueError("brick sizes must be positive")
    shapes = {tuple(np.shape(c)) for c in channels.values()}
    if len(shapes) != 1:
        raise ValueError("channels differ in shape")
    if any(c.dtype != np.uint8 for c in channels.values()):
        raise ValueError("channels must be uint8")
    (shape,) = shapes
    if len(shape) != 3 or 0 in shape:
        raise ValueError("channels must be 3-D with every axis at least one voxel")

    brick = (int(brick[0]), int(brick[1]), int(brick[2]))
    size = (shape[2], shape[1], shape[0])
    max_zoom = max_zoom_for(size, brick)
    assets: list[dict] = []
    for index, (name, cube) in enumerate(channels.items()):
        channel_dir = Path(dataset_dir) / subdir / name
        low, high = windows[name]
        level = cube
        for zoom in range(max_zoom, -1, -1):
            _write_level(level, channel_dir, zoom, brick, shard=shard)
            if zoom > 0:
                level = downsample(level)
        asset = {
            "role": "raster",
            "href": f"{subdir}/{name}/{{z}}.shard" if shard else f"{subdir}/{name}/{{z}}/{{x}}/{{y}}/{{d}}.bin.gz",
            "media_type": SHARD_MEDIA_TYPE if shard else BRICKS_MEDIA_TYPE,
            "channel": name,
            "title": name,
            "is_default": index == 0,
            "volume_size_vx": list(size),
            "max_zoom": max_zoom,
            "tile_size": list(brick),
        }
        if not shard:
            asset["mudm:range"] = f"{subdir}/{name}/{{z}}/range.bin"
        asset["mudm:window"] = [float(low), float(high)]
        assets.append(asset)
    return assets


def read_volume_level(dataset_dir: Path, asset: dict, zoom: int) -> np.ndarray:
    """Read one level of an asset back as a ``(slices, rows, columns)`` cube."""
    if not 0 <= zoom <= asset["max_zoom"]:
        raise ValueError("zoom out of range")
    sx, sy, sz = asset["volume_size_vx"]
    size = (int(sx), int(sy), int(sz))
    tx, ty, tz = asset["tile_size"]
    brick = (int(tx), int(ty), int(tz))
    cols, rows, slices = level_size(size, asset["max_zoom"], zoom)
    bx, by, bz = brick
    gx, gy, gd = _grid((cols, rows, slices), brick)
    out = np.zeros((slices, rows, cols), dtype=np.uint8)
    entries = None
    if asset.get("media_type") == SHARD_MEDIA_TYPE:
        path = Path(dataset_dir) / asset["href"].format(z=zoom)
        grid, entries = read_shard(path)
        if grid != (gx, gy, gd):
            raise ValueError(f"shard {zoom} has the wrong grid")
        blob = path.read_bytes()
    for d in range(gd):
        for y in range(gy):
            for x in range(gx):
                z0, y0, x0 = d * bz, y * by, x * bx
                ez, ey, ex = min(z0 + bz, slices), min(y0 + by, rows), min(x0 + bx, cols)
                shape = (ez - z0, ey - y0, ex - x0)
                if entries is not None:
                    offset, length, _lo, _hi = entries[(d * gy + y) * gx + x]
                    if length == 0:
                        continue  # not stored: all zero
                    raw = gzip.decompress(blob[offset : offset + length])
                else:
                    rel = asset["href"].format(z=zoom, x=x, y=y, d=d)
                    raw = gzip.decompress((Path(dataset_dir) / rel).read_bytes())
                if len(raw) != shape[0] * shape[1] * shape[2]:
                    raise ValueError(f"brick {zoom}/{x}/{y}/{d} has the wrong size")
                out[z0:ez, y0:ey, x0:ex] = np.frombuffer(raw, np.uint8).reshape(shape)
    return out


def read_shard(path: Path) -> tuple[tuple[int, int, int], list[tuple[int, int, int, int]]]:
    """Read a shard's header and directory: the brick grid and ``(offset, length, min, max)`` entries."""
    with open(path, "rb") as f:
        head = f.read(SHARD_HEADER.size)
        if len(head) != SHARD_HEADER.size:
            raise ValueError("not a shard")
        magic, version, gx, gy, gd = SHARD_HEADER.unpack(head)
        if magic != SHARD_MAGIC or version != SHARD_VERSION:
            raise ValueError("not a shard")
        n = gx * gy * gd
        body = f.read(SHARD_ENTRY.size * n)
    if len(body) != SHARD_ENTRY.size * n:
        raise ValueError("not a shard")
    entries = [SHARD_ENTRY.unpack_from(body, SHARD_ENTRY.size * i) for i in range(n)]
    return (gx, gy, gd), entries


def _volume_assets(descriptor: dict, media_type: str) -> list[dict]:
    return [
        a
        for a in descriptor.get("assets", [])
        if a.get("role") == "raster"
        and a.get("media_type") == media_type
        and not str(a.get("href", "")).startswith("/")
        and "://" not in str(a.get("href", ""))
    ]


def _subdir_of(asset: dict) -> str:
    return asset["href"].split("/{z}")[0]  # "<subdir>/<channel>"


def _remove_empty_dirs(root: Path) -> None:
    for p in sorted((q for q in root.rglob("*") if q.is_dir()), key=lambda q: len(q.parts), reverse=True):
        if not any(p.iterdir()):
            p.rmdir()


def pack_volume(dataset_dir: Path, *, descriptor_name: str = "tilejson3d.json") -> list[str]:
    """Convert every bricks asset of the descriptor to shards, in place.

    Deletes the brick files, ``range.bin`` files and emptied folders, rewrites the
    assets and the descriptor, and returns the written paths (the shards, then the
    descriptor). A descriptor with no bricks asset returns ``[]`` and changes nothing.
    """
    root = Path(dataset_dir)
    desc_path = root / descriptor_name
    descriptor = json.loads(desc_path.read_text())
    targets = _volume_assets(descriptor, BRICKS_MEDIA_TYPE)
    if not targets:
        return []
    written: list[str] = []
    old: list[Path] = []  # deleted only after the descriptor is rewritten
    for asset in targets:
        channel_rel = _subdir_of(asset)
        size = tuple(int(v) for v in asset["volume_size_vx"])
        brick = tuple(int(v) for v in asset["tile_size"])
        for zoom in range(asset["max_zoom"] + 1):
            cols, rows, slices = level_size(size, asset["max_zoom"], zoom)
            gx, gy, gd = _grid((cols, rows, slices), brick)
            ranges = (root / asset["mudm:range"].format(z=zoom)).read_bytes()
            packed = []
            for d in range(gd):
                for y in range(gy):
                    for x in range(gx):
                        packed.append((root / asset["href"].format(z=zoom, x=x, y=y, d=d)).read_bytes())
            out = _shard_bytes((gx, gy, gd), packed, ranges)
            target = root / f"{channel_rel}/{zoom}.shard"
            target.write_bytes(out)
            old.extend(root / asset["href"].format(z=zoom, x=x, y=y, d=d) for d in range(gd) for y in range(gy) for x in range(gx))
            old.append(root / asset["mudm:range"].format(z=zoom))
            written.append(str(target))
    for asset in targets:
        asset["href"] = f"{_subdir_of(asset)}/{{z}}.shard"
        asset["media_type"] = SHARD_MEDIA_TYPE
        asset.pop("mudm:range", None)
    desc_path.write_text(json.dumps(descriptor, indent=2))
    written.append(str(desc_path))
    for path in old:
        path.unlink()
    for asset in targets:
        _remove_empty_dirs(root / _subdir_of(asset))
    return written


def unpack_volume(dataset_dir: Path, *, descriptor_name: str = "tilejson3d.json") -> list[str]:
    """Convert every shard asset of the descriptor back to bricks, in place.

    The reverse of ``pack_volume``: writes brick files and ``range.bin``, deletes
    the shards, restores ``mudm:range`` and returns the written paths. A zero-length
    entry is written as an all-zero brick.
    """
    root = Path(dataset_dir)
    desc_path = root / descriptor_name
    descriptor = json.loads(desc_path.read_text())
    targets = _volume_assets(descriptor, SHARD_MEDIA_TYPE)
    if not targets:
        return []
    written: list[str] = []
    old: list[Path] = []  # deleted only after the descriptor is rewritten
    for asset in targets:
        channel_rel = _subdir_of(asset)
        size = tuple(int(v) for v in asset["volume_size_vx"])
        brick = tuple(int(v) for v in asset["tile_size"])
        for zoom in range(asset["max_zoom"] + 1):
            shard_path = root / asset["href"].format(z=zoom)
            grid, entries = read_shard(shard_path)
            cols, rows, slices = level_size(size, asset["max_zoom"], zoom)
            gx, gy, gd = _grid((cols, rows, slices), brick)
            if grid != (gx, gy, gd):
                raise ValueError(f"shard {zoom} has the wrong grid")
            blob = shard_path.read_bytes()
            ranges = bytearray()
            for d in range(gd):
                for y in range(gy):
                    for x in range(gx):
                        offset, length, lo, hi = entries[(d * gy + y) * gx + x]
                        if length:
                            data = blob[offset : offset + length]
                        else:
                            shape = (
                                min((d + 1) * brick[2], slices) - d * brick[2],
                                min((y + 1) * brick[1], rows) - y * brick[1],
                                min((x + 1) * brick[0], cols) - x * brick[0],
                            )
                            data = gzip.compress(bytes(shape[0] * shape[1] * shape[2]), compresslevel=6, mtime=0)
                        target = root / f"{channel_rel}/{zoom}/{x}/{y}/{d}.bin.gz"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                        written.append(str(target))
                        ranges += bytes([lo, hi])
            range_path = root / f"{channel_rel}/{zoom}/range.bin"
            range_path.write_bytes(bytes(ranges))
            written.append(str(range_path))
            old.append(shard_path)
    for asset in targets:
        sub = _subdir_of(asset)
        asset["href"] = f"{sub}/{{z}}/{{x}}/{{y}}/{{d}}.bin.gz"
        asset["media_type"] = BRICKS_MEDIA_TYPE
        items = list(asset.items())
        asset.clear()
        for key, value in items:
            if key == "mudm:window":  # the writer's order: mudm:range sits before mudm:window
                asset["mudm:range"] = f"{sub}/{{z}}/range.bin"
            asset[key] = value
        asset.setdefault("mudm:range", f"{sub}/{{z}}/range.bin")
    desc_path.write_text(json.dumps(descriptor, indent=2))
    written.append(str(desc_path))
    for path in old:
        path.unlink()
    return written


def volume_matrix(descriptor: dict, asset: dict) -> list[list[float]]:
    """Return the full-resolution voxel-to-world matrix; ``KeyError`` if absent."""
    own = asset.get("multiscale")
    if own and "transformationMatrix" in own:
        return own["transformationMatrix"]
    return descriptor["multiscale"]["transformationMatrix"]
