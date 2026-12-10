"""OME-Zarr 0.5 volumes: writer, level reader and descriptor reader.

The store lives under ``<dataset>/<subdir>/<store_name>/`` (defaults
``volume/volume.ome.zarr/``)::

    zarr.json                    group: attributes.ome (version, multiscales, omero), attributes.mudm
    0/zarr.json, 0/c/<c>/0/0/0   dataset "0": the finest level, array (C, nz, ny, nx), one shard per channel
    <k>/...                      dataset "<k>": the coarsest level, one chunk (zoom 0 of the bricks)
    mudm/ranges/<i>/...          per dataset: uint8 (C, gz, gy, gx, 2), min and max of each inner chunk

The pyramid is the brick writer's (rounded 2x2x2 mean, odd axes padded by
repeating the last voxel); dataset ``i`` is zoom ``max_zoom - i``. Arrays are
Zarr v3 with dimension names ``c, z, y, x``, an inner chunk equal to the brick
clamped to the level, and, with ``shard``, one shard per channel and level.
The ranges companion holds each inner chunk's min and max (uint16 values
divided by 256) so a viewer can skip empty chunks; a foreign store has none.

Writing and reading levels need the ``zarr`` extra; :func:`describe_ome_zarr`
reads plain JSON.
"""

from __future__ import annotations

import json
import re
import shutil
import math
from math import ceil
from pathlib import Path

import numpy as np

from .volume_tiles import DEFAULT_BRICK, _NAME, downsample, max_zoom_for

OME_ZARR_MEDIA_TYPE = "application/vnd.ome.zarr"
RANGES_PATH = "mudm/ranges"
OMERO_COLORS = ("ffffff", "00ffff", "ff00ff", "ffff00", "00ff00", "ff0000", "0000ff")

_COLOR = re.compile(r"[0-9a-fA-F]{6}")
_DESCRIPTION = "mean of 2x2x2 blocks of the finer level, odd axes padded by repeating the last voxel"


def _zarr():
    try:
        import zarr
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("OME-Zarr reading and writing need the zarr extra: uv sync --extra zarr") from exc
    return zarr


def _downsample(cube: np.ndarray) -> np.ndarray:
    """Halve every axis of a uint8 or uint16 cube (the brick writer's rule)."""
    if cube.dtype == np.uint8:
        return downsample(cube)
    pad = [(0, s % 2) for s in cube.shape]
    c = np.pad(cube, pad, mode="edge") if any(p[1] for p in pad) else cube
    z, y, x = (s // 2 for s in c.shape)
    s = c.reshape(z, 2, y, 2, x, 2).sum(axis=(1, 3, 5), dtype=np.uint32)
    return np.rint(s / np.float64(8)).astype(np.uint16)


def write_ome_zarr_volume(
    dataset_dir: Path,
    channels: dict[str, np.ndarray],
    *,
    windows: dict[str, tuple[float, float]],
    spacing: tuple[float, float, float],
    unit: str = "millimeter",
    brick: tuple[int, int, int] = DEFAULT_BRICK,
    subdir: str = "volume",
    store_name: str = "volume.ome.zarr",
    shard: bool = True,
    colors: dict[str, str] | None = None,
    name: str | None = None,
    compress: bool = True,
) -> list[dict]:
    """Write the channels as one OME-Zarr 0.5 store; return one asset dict each.

    ``channels`` maps path-safe names to uint8 or uint16 cubes of equal
    ``(slices, rows, columns)`` shape and type. ``windows`` gives each channel's
    window (uint8: the input range mapped onto 0..255; uint16: stored units).
    ``spacing`` is ``(column, row, slice)`` voxel extents in ``unit``. The
    store folder is replaced if it exists. ``compress=False`` writes the
    ``bytes`` codec only.
    """
    if not channels:
        raise ValueError("no channels")
    if any(not _NAME.fullmatch(n) for n in channels):
        raise ValueError("channel name not path-safe")
    if not set(channels) <= set(windows):
        raise ValueError("no window for a channel")
    if min(brick) < 1:
        raise ValueError("brick sizes must be positive")
    shapes = {tuple(np.shape(c)) for c in channels.values()}
    if len(shapes) != 1:
        raise ValueError("channels differ in shape")
    dtypes = {np.asarray(c).dtype for c in channels.values()}
    if len(dtypes) != 1:
        raise ValueError("channels differ in data type")
    (dtype,) = dtypes
    if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError("channels must be uint8 or uint16")
    (shape,) = shapes
    if len(shape) != 3 or 0 in shape:
        raise ValueError("channels must be 3-D with every axis at least one voxel")
    if len(spacing) != 3 or min(spacing) <= 0:
        raise ValueError("spacing must be three positive numbers")
    names = list(channels)
    fwin: dict[str, tuple[float, float]] = {}
    for n in names:
        try:
            low, high = float(windows[n][0]), float(windows[n][1])
        except (TypeError, ValueError, IndexError):
            raise ValueError(f"window of {n} must be two numbers") from None
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(f"window of {n} must be two finite numbers")
        if dtype == np.uint16 and not high > low:
            raise ValueError(f"window of {n} must have high above low")
        fwin[n] = (low, high)
    palette = dict(colors or {})
    if any(not _COLOR.fullmatch(c) for c in palette.values()):
        raise ValueError("colors must be rrggbb")

    zarr = _zarr()
    brick = (int(brick[0]), int(brick[1]), int(brick[2]))
    size = (shape[2], shape[1], shape[0])
    max_zoom = max_zoom_for(size, brick)
    sx, sy, sz = (float(v) for v in spacing)
    n_channels = len(names)

    store = Path(dataset_dir) / subdir / store_name
    if store.exists():
        shutil.rmtree(store)
    store.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(store, mode="w")
    ranges_group = root.create_group("mudm").create_group("ranges")
    compressors = zarr.codecs.GzipCodec(level=6) if compress else None

    levels = {max_zoom: [np.asarray(channels[n]) for n in names]}
    for zoom in range(max_zoom - 1, -1, -1):
        levels[zoom] = [_downsample(c) for c in levels[zoom + 1]]

    datasets = []
    for i in range(max_zoom + 1):
        cubes = levels[max_zoom - i]
        nz, ny, nx = cubes[0].shape
        chunk = (min(brick[2], nz), min(brick[1], ny), min(brick[0], nx))
        grid = (ceil(nz / chunk[0]), ceil(ny / chunk[1]), ceil(nx / chunk[2]))
        shards = (1,) + tuple(g * c for g, c in zip(grid, chunk)) if shard else None
        arr = root.create_array(
            str(i),
            shape=(n_channels, nz, ny, nx),
            chunks=(1,) + chunk,
            shards=shards,
            dtype=dtype,
            compressors=compressors,
            fill_value=0,
            dimension_names=["c", "z", "y", "x"],
        )
        ranges = np.zeros((n_channels,) + grid + (2,), dtype=np.uint8)
        div = 256 if dtype == np.uint16 else 1
        for c, cube in enumerate(cubes):
            arr[c] = cube
            for gz in range(grid[0]):
                for gy in range(grid[1]):
                    for gx in range(grid[2]):
                        sub = cube[
                            gz * chunk[0]:(gz + 1) * chunk[0],
                            gy * chunk[1]:(gy + 1) * chunk[1],
                            gx * chunk[2]:(gx + 1) * chunk[2],
                        ]
                        ranges[c, gz, gy, gx] = (int(sub.min()) // div, int(sub.max()) // div)
        r = ranges_group.create_array(
            str(i),
            shape=ranges.shape,
            chunks=ranges.shape,
            dtype=np.uint8,
            compressors=None,
            fill_value=0,
            dimension_names=["c", "z", "y", "x", "minmax"],
            config={"write_empty_chunks": True},
        )
        r[...] = ranges
        f = 2**i
        h = (f - 1) / 2
        datasets.append({
            "path": str(i),
            "coordinateTransformations": [
                {"type": "scale", "scale": [1, sz * f, sy * f, sx * f]},
                {"type": "translation", "translation": [0, sz * h, sy * h, sx * h]},
            ],
        })

    full = (0, 255) if dtype == np.uint8 else (0, 65535)
    omero = []
    for index, n in enumerate(names):
        low, high = fwin[n]
        if dtype == np.uint8:
            start, end = 0, 255
        else:
            start, end = low, high
        omero.append({
            "label": n,
            "color": palette.get(n, OMERO_COLORS[index % len(OMERO_COLORS)]),
            "active": index == 0,
            "window": {"min": full[0], "max": full[1], "start": start, "end": end},
        })
    axes = [{"name": "c", "type": "channel"}] + [
        {"name": a, "type": "space", "unit": unit} for a in "zyx"
    ]
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [{
            "name": name if name is not None else store_name.removesuffix(".ome.zarr"),
            "axes": axes,
            "datasets": datasets,
            "type": "mean",
            "metadata": {"description": _DESCRIPTION, "method": "mudm_tools.tiling3d.downsample"},
        }],
        "omero": {"channels": omero},
    }
    root.attrs["mudm"] = {"ranges": RANGES_PATH}

    assets = []
    for index, n in enumerate(names):
        low, high = fwin[n]
        assets.append({
            "role": "raster",
            "href": f"{subdir}/{store_name}",
            "media_type": OME_ZARR_MEDIA_TYPE,
            "channel": n,
            "title": n,
            "is_default": index == 0,
            "mudm:channel_index": index,
            "mudm:window": [low, high],
        })
    return assets


def _check_rank(shape: list[int]) -> None:
    rank = len(shape)
    if not 3 <= rank <= 5:
        raise ValueError(f"unsupported rank {rank}: expected 3 to 5 axes")
    if rank == 5 and shape[0] != 1:
        raise ValueError("a time axis of size above 1 is not supported")


def read_ome_zarr_level(dataset_dir: Path, asset: dict, zoom: int) -> np.ndarray:
    """Return the asset's channel at ``zoom`` as ``(slices, rows, columns)``.

    Zoom ``max_zoom`` is the finest level (dataset "0"), zoom 0 the coarsest.
    """
    zarr = _zarr()
    root = zarr.open_group(Path(dataset_dir) / asset["href"].rstrip("/"), mode="r")
    paths = [d["path"] for d in root.attrs["ome"]["multiscales"][0]["datasets"]]
    if not 0 <= zoom < len(paths):
        raise ValueError(f"zoom {zoom} out of range 0..{len(paths) - 1}")
    arr = root[paths[len(paths) - 1 - zoom]]
    shape = [int(v) for v in arr.shape]
    _check_rank(shape)
    index = int(asset.get("mudm:channel_index", 0))
    if arr.ndim == 3:
        return np.asarray(arr[...])
    n_channels = shape[-4]
    if not 0 <= index < n_channels:
        raise ValueError(f"channel index {index} out of range 0..{n_channels - 1}")
    return np.asarray(arr[(0,) * (arr.ndim - 4) + (index,)])


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError("not an OME-Zarr image group") from None


def describe_ome_zarr(group_dir: Path, href: str) -> dict:
    """Return the descriptor parts for an OME-Zarr 0.5 image group.

    ``{"assets", "multiscale", "volume_size_vx", "bounds3d"}``; ``href`` is
    copied into the assets unchanged. Reads plain JSON; writes nothing.
    Raises ``ValueError`` for a group without ``ome.multiscales``, a Zarr v2
    store, a time axis of size above 1 or a rank outside 3..5.
    """
    group_dir = Path(group_dir)
    if not (group_dir / "zarr.json").exists():
        if (group_dir / ".zgroup").exists():
            raise ValueError("OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)")
        raise ValueError("not an OME-Zarr image group")
    meta = _read_json(group_dir / "zarr.json")
    if meta.get("zarr_format") != 3:
        raise ValueError("OME-Zarr on Zarr v2 is not supported (only 0.5 on Zarr v3)")
    ome = (meta.get("attributes") or {}).get("ome")
    if not ome or not ome.get("multiscales"):
        raise ValueError("not an OME-Zarr image group")
    ms = ome["multiscales"][0]
    datasets = ms.get("datasets") or []
    if not datasets:
        raise ValueError("the store has no levels")
    array = _read_json(group_dir / datasets[0]["path"] / "zarr.json")
    shape = [int(v) for v in array["shape"]]
    rank = len(shape)
    _check_rank(shape)
    n_channels = shape[1] if rank == 5 else shape[0] if rank == 4 else 1
    nz, ny, nx = shape[-3:]

    def transform(kind: str, key: str, transforms: list[dict], default: float) -> list[float]:
        for t in transforms:
            if t.get("type") == kind:
                return [float(v) for v in t[key]][-3:]
        return [default] * 3

    own = datasets[0].get("coordinateTransformations") or []
    s = transform("scale", "scale", own, 1.0)
    t = transform("translation", "translation", own, 0.0)
    top = ms.get("coordinateTransformations") or []
    big_s = transform("scale", "scale", top, 1.0)
    big_t = transform("translation", "translation", top, 0.0)
    s2 = [big_s[i] * s[i] for i in range(3)]
    t2 = [big_s[i] * t[i] + big_t[i] for i in range(3)]  # (z, y, x)
    sz, sy, sx = s2
    tz, ty, tx = t2
    matrix = [[sx, 0, 0, tx], [0, sy, 0, ty], [0, 0, sz, tz], [0, 0, 0, 1]]

    # The last three axes are slice, row and column (z, y, x) whatever their names: units by position.
    space = list(ms.get("axes") or [])[-3:]
    axes = []
    for label, back in (("x", 1), ("y", 2), ("z", 3)):
        axis = {"name": label, "type": "space"}
        entry = space[-back] if len(space) >= back else None
        unit = entry.get("unit") if isinstance(entry, dict) else None
        if unit:
            axis["unit"] = unit
        axes.append(axis)

    omero = (ome.get("omero") or {}).get("channels") or []
    assets = []
    seen: set[str] = set()
    for i in range(n_channels):
        entry = omero[i] if i < len(omero) else {}
        label = entry.get("label") or f"c{i}"
        if label in seen:  # channels are named by their labels: a repeated one gets its index
            label = f"{label}-{i}"
        seen.add(label)
        asset = {
            "role": "raster",
            "href": href,
            "media_type": OME_ZARR_MEDIA_TYPE,
            "channel": label,
            "title": label,
            "is_default": i == 0,
            "mudm:channel_index": i,
        }
        w = entry.get("window") or {}
        if "start" in w and "end" in w:
            asset["mudm:window"] = [float(w["start"]), float(w["end"])]
        assets.append(asset)

    lo = [-0.5 * sx + tx, -0.5 * sy + ty, -0.5 * sz + tz]
    hi = [(nx - 0.5) * sx + tx, (ny - 0.5) * sy + ty, (nz - 0.5) * sz + tz]
    return {
        "assets": assets,
        "multiscale": {"axes": axes, "transformationMatrix": matrix},
        "volume_size_vx": [nx, ny, nz],
        "bounds3d": lo + hi,
    }
