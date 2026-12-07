"""OME-Zarr stores for 2D images: the writer (OME-Zarr 0.5) and the readers.

The store lives under ``<dataset>/<subdir>/<store_name>/`` (defaults
``raster/image.ome.zarr/``)::

    zarr.json                      group: attributes.ome (version, multiscales, omero)
    0/zarr.json, 0/c/<c>/<Y>/<X>   dataset "0": the finest level, array (C, rows, columns), one file per shard
    1/...                          dataset "1": half the rows and columns
    <k>/...                        the coarsest level: both image axes fit one chunk

A stack is one array ``(C, Z, rows, columns)`` with keys ``c/<c>/<z>/<Y>/<X>``; its pyramid
reduces rows and columns only. Each level is the 2x2 mean of the finer one (integers rounded
half to even, odd sides padded by repeating the last pixel); dataset ``i`` is map zoom
``max_zoom - i``. Arrays are Zarr v3 in the source's data type (``uint8``, ``uint16`` or
``float32``), with an inner chunk of one channel (and slice) by ``chunk`` x ``chunk`` pixels
clamped to the level, shards of ``shard_chunks`` x ``shard_chunks`` inner chunks clamped to the
level with the shard index at the start of the file, and every shard file written, also an
all-zero one. No stored value is changed.

The readers take any OME-Zarr image zarr-python opens (0.4 on Zarr v2, 0.5 on Zarr v3): axes
``[t] [c] [z] y x`` by name, a time axis of size 1, a slice axis of size 1 ignored.
:func:`describe_ome_zarr_image` reads plain JSON and returns the descriptor parts;
:func:`read_ome_zarr_region` returns stored values of one channel for a region of one level;
:func:`open_zarr_image` and :func:`open_ome_tiff` return lazily read channels for the writer.

Writing, region reading and the openers need the ``zarr`` extra; :func:`open_ome_tiff` needs
``tifffile`` too.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import product
from math import ceil
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np

from ..tiling3d.ome_zarr import _COLOR, OME_ZARR_MEDIA_TYPE, OMERO_COLORS, _zarr
from ..tiling3d.volume_tiles import _NAME
from .pmtiles_archive import DESCRIPTOR_FILE, _write_json

ArrayLike = Any
"""A NumPy array or anything with ``shape``, ``dtype`` and basic slicing that returns NumPy."""

_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32))
_CODECS = ("blosc", "gzip", None)
_TILE = 256  # map tile side in pixels, for max_zoom
_WINDOW_SIDE = 1024  # computed windows come from the coarsest level with a side at least this long
_PERCENTILES = (1.0, 99.9)
_SAMPLE_SLICES = 8  # a stack's computed windows come from at most this many slices
_DESCRIPTION = (
    "mean of 2x2 blocks of the finer level over rows and columns, odd sides padded by repeating "
    "the last pixel; integers rounded half to even"
)


def _level_shapes(rows: int, columns: int, chunk: int) -> list[tuple[int, int]]:
    """Return ``(rows, columns)`` of every level, finest first; the last has both sides <= ``chunk``."""
    shapes = [(rows, columns)]
    while max(shapes[-1]) > chunk:
        r, c = shapes[-1]
        shapes.append(((r + 1) // 2, (c + 1) // 2))
    return shapes


def _mean2(block: np.ndarray) -> np.ndarray:
    """Halve the last two axes: the mean of each 2x2 block, odd sides padded by repeating the last pixel.

    Integers give ``np.rint(sum / 4)`` (halves to even) with the sum in ``uint32``, computed
    without a floating-point copy; ``float32`` gives the mean in ``float32``, so a NaN spoils
    its own block only.
    """
    rows, columns = block.shape[-2:]
    if rows % 2 or columns % 2:
        pad = [(0, 0)] * (block.ndim - 2) + [(0, rows % 2), (0, columns % 2)]
        block = np.pad(block, pad, mode="edge")
    *lead, rows, columns = block.shape
    quads = block.reshape(*lead, rows // 2, 2, columns // 2, 2)
    if block.dtype.kind == "f":
        return quads.mean(axis=(-3, -1), dtype=block.dtype)
    total = quads.sum(axis=(-3, -1), dtype=np.uint32)
    # (total + 1 + (total // 4) % 2) // 4 rounds total / 4 to the nearest integer, halves to even
    odd = total >> 2
    odd &= 1
    total += odd
    del odd
    total += 1
    total >>= 2
    return total.astype(block.dtype)


def _max_zoom(rows: int, columns: int) -> int:
    """``max(0, ceil(log2(max(columns, rows) / 256)))`` in integers."""
    side, zoom = max(rows, columns), 0
    while _TILE << zoom < side:
        zoom += 1
    return zoom


def _auto_color(index: int, first: int) -> str:
    """White for the default channel ``first``, the rest of the OMERO palette in order for the others."""
    others = OMERO_COLORS[1:]
    return OMERO_COLORS[0] if index == first else others[(index - (index > first)) % len(others)]


def _positive(value: Any, what: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a positive number") from None
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a positive number")
    return v


def _count(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{what} must be a positive integer")
    return int(value)


def _window(name: str, window: Any) -> tuple[float, float]:
    try:
        low, high = (float(v) for v in window)
    except (TypeError, ValueError):
        raise ValueError(f"window of {name} must be two numbers") from None
    if not (math.isfinite(low) and math.isfinite(high) and high > low):
        raise ValueError(f"window of {name} must be two finite numbers with high above low")
    return low, high


def _folder(value: Any, what: str, *, nested: bool) -> str:
    """Check a relative folder name: one segment, or (``nested``) segments joined by ``/``."""
    if not isinstance(value, str) or not value or "\\" in value or Path(value).is_absolute():
        raise ValueError(f"{what} must be a non-empty relative name, got {value!r}")
    parts = value.split("/")
    if (len(parts) > 1 and not nested) or any(p in ("", ".", "..") for p in parts):
        kind = "segments joined by '/'" if nested else "a single path segment"
        raise ValueError(f"{what} must be {kind}, none empty, '.' or '..', got {value!r}")
    return value


def _sources(channels: Mapping[str, ArrayLike]) -> tuple[list[str], list[Any], np.dtype, tuple]:
    """Check the channels; return names, sources, the data type and the common shape."""
    if not channels:
        raise ValueError("no channels")
    names = list(channels)
    if any(not isinstance(n, str) or not _NAME.fullmatch(n) for n in names):
        raise ValueError("channel names must be path-safe: lower-case letters, digits and '-'")
    sources = [
        c if hasattr(c, "shape") and hasattr(c, "dtype") else np.asarray(c)
        for c in channels.values()
    ]
    shapes = {tuple(int(v) for v in s.shape) for s in sources}
    if len(shapes) != 1:
        raise ValueError("channels differ in shape")
    dtypes = {np.dtype(s.dtype).newbyteorder("=") for s in sources}
    if len(dtypes) != 1:
        raise ValueError("channels differ in data type")
    (dtype,) = dtypes
    if dtype not in _DTYPES:
        raise ValueError("channels must be uint8, uint16 or float32")
    (shape,) = shapes
    if len(shape) not in (2, 3) or 0 in shape:
        raise ValueError(
            "channels must be planes (rows, columns) or stacks (slices, rows, columns) "
            "with every axis at least one pixel"
        )
    return names, sources, dtype, shape


def _run(work: Callable[[tuple], None], units: Iterable[tuple], workers: int) -> None:
    """Call ``work`` on every unit, in up to ``workers`` threads with a bounded queue."""
    if workers == 1:
        for unit in units:
            work(unit)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: set = set()
        for unit in units:
            pending.add(pool.submit(work, unit))
            if len(pending) >= 2 * workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
        for f in pending:
            f.result()


def _fill(
    arr: Any, finer: Any, names: list[str], sources: list[Any], dtype: np.dtype, workers: int
) -> None:
    """Write every shard (every chunk when unsharded) of one level, each with one assignment.

    Dataset 0 is sliced from the sources; a region of another data type than the source
    declares raises ``ValueError`` instead of being cast. A shard of a coarser level is the
    ``_mean2`` of the region of ``finer`` it covers, read back from the store one inner chunk
    row of the shard at a time (zarr-python's read of a whole four-shard region takes about
    three times its size).
    """
    *lead, rows, columns = arr.shape
    stack = len(lead) == 2
    bh, bw = (arr.shards or arr.chunks)[-2:]
    strip = arr.chunks[-2]

    def one(unit: tuple) -> None:
        ch, z, by, bx = unit
        r0, c0 = by * bh, bx * bw
        rs, cs = slice(r0, min(r0 + bh, rows)), slice(c0, min(c0 + bw, columns))
        at = (ch, z) if stack else (ch,)
        if finer is None:
            part = np.asarray(sources[ch][at[1:] + (rs, cs)])
            if part.dtype.newbyteorder("=") != dtype:
                raise ValueError(
                    f"channel {names[ch]}: a region came back as {part.dtype}, "
                    f"not the declared {dtype}"
                )
            part = np.asarray(part, dtype=dtype)  # byte order only
        else:
            fr, fc = finer.shape[-2:]
            fcs = slice(2 * cs.start, min(2 * cs.stop, fc))
            part = np.empty((rs.stop - rs.start, cs.stop - cs.start), dtype)
            for s in range(rs.start, rs.stop, strip):
                e = min(s + strip, rs.stop)
                part[s - r0 : e - r0] = _mean2(finer[at + (slice(2 * s, min(2 * e, fr)), fcs)])
        arr[at + (rs, cs)] = part

    units = product(
        range(lead[0]),
        range(lead[1] if stack else 1),
        range(ceil(rows / bh)),
        range(ceil(columns / bw)),
    )
    _run(one, units, workers)


def _sample_slices(count: int) -> list[int]:
    """Return the slices a stack's window is computed from: all, or 8 evenly spaced.

    With more than 8 slices, slice ``k`` of the sample is ``k * (count - 1) / 7`` rounded to
    the nearest integer (never a tie, 7 being odd), so the first and the last are included.
    """
    if count <= _SAMPLE_SLICES:
        return list(range(count))
    steps = _SAMPLE_SLICES - 1
    return [(k * (count - 1) + steps // 2) // steps for k in range(_SAMPLE_SLICES)]


def _measure(
    arr: Any, index: int, dtype: np.dtype
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the computed window ``(start, end)`` and the range ``(min, max)`` of one channel.

    The window is the 1st and 99.9th percentile of the non-zero, finite pixels, else (none, or
    no spread) the data type's range (``float32``: 0..1). The range is the data type's
    (``float32``: the finite minimum and maximum, else, when they are equal or there is no
    finite pixel, 0..1). A stack is read one slice at a time and only the slices of
    ``_sample_slices``, so memory does not grow with the slice count.
    """
    floating = dtype.kind == "f"
    slices = _sample_slices(arr.shape[1]) if arr.ndim == 4 else [None]
    kept, low, high = [], math.inf, -math.inf
    for z in slices:
        plane = np.asarray(arr[(index,) if z is None else (index, z)])
        keep = plane != 0
        if floating:
            finite = np.isfinite(plane)
            low = min(low, float(np.min(plane, where=finite, initial=math.inf)))
            high = max(high, float(np.max(plane, where=finite, initial=-math.inf)))
            keep &= finite
        kept.append(plane[keep])
        del plane, keep
    values = np.concatenate(kept)
    if floating:
        fallback = (0.0, 1.0)
        span = (low, high) if low < high else fallback
    else:
        info = np.iinfo(dtype)
        fallback = span = (int(info.min), int(info.max))
    if values.size:
        start, end = (float(v) for v in np.percentile(values, _PERCENTILES))
        if end > start:
            return (start, end), span
    return fallback, span


def write_ome_zarr_image(
    dataset_dir: Path,
    channels: Mapping[str, ArrayLike],
    *,
    um_per_px: float,
    z_spacing_um: float | None = None,
    windows: Mapping[str, tuple[float, float]] | None = None,
    colors: Mapping[str, str] | None = None,
    default: str | None = None,
    chunk: int = 512,
    shard_chunks: int | None = 16,
    subdir: str = "raster",
    store_name: str = "image.ome.zarr",
    name: str | None = None,
    codec: str | None = "blosc",
    workers: int = 1,
) -> list[dict]:
    """Write the channels as one OME-Zarr 0.5 image store; return one asset dict each, in order.

    ``channels`` maps path-safe names to planes ``(rows, columns)`` or stacks ``(slices, rows,
    columns)`` of one shape and data type (``uint8``, ``uint16`` or ``float32``): NumPy arrays
    or lazy sources with ``shape``, ``dtype`` and basic slicing. The writer asks a source only
    for regions of at most one shard, each once, and never holds a level: memory is a small
    multiple of one shard per worker. ``um_per_px`` is the pixel size; ``z_spacing_um`` the
    slice spacing, required for stacks and refused for planes.

    ``windows`` gives display windows in stored units; a channel without one gets the 1st and
    99.9th percentile of the non-zero pixels of the coarsest level with a side of at least
    1,024 pixels, for a stack from at most 8 slices of that level, evenly spaced with the first
    and the last included (all slices when there are 8 or fewer). The ``omero`` ``min`` and
    ``max`` are widened where needed so the window always lies inside them. A ``uint8``
    channel is shown as stored: its ``omero`` window is ``start`` 0, ``end`` 255 (``min`` 0,
    ``max`` 255) and no percentile is computed; a window given for it is the informative input
    range that was mapped onto 0..255 and stays in the returned asset only (``mudm:window``). ``colors`` gives
    ``rrggbb`` colours; absent: white for ``default`` (else the first channel) and the OMERO
    palette in order for the others.

    ``chunk`` is the inner chunk side, ``shard_chunks`` the inner chunks per shard side
    (``None``: unsharded), ``codec`` ``"blosc"`` (zstd, level 5, byte shuffle), ``"gzip"``
    (level 6) or ``None`` (bytes only). With ``workers > 1`` the shards of a level are written
    in threads; sources must then be safe to slice from several threads. The arguments are
    checked before the folder is touched; a source region of another data type, or any failure
    mid-write, leaves a partial store in place of the old one. An existing store at that path
    is replaced; any other non-empty folder there (and any file) is refused with ``ValueError``
    and left as it is.
    """
    names, sources, dtype, shape = _sources(channels)
    stack = len(shape) == 3
    um_per_px = _positive(um_per_px, "um_per_px")
    if stack:
        if z_spacing_um is None:
            raise ValueError("a stack needs z_spacing_um")
        z_spacing_um = _positive(z_spacing_um, "z_spacing_um")
    elif z_spacing_um is not None:
        raise ValueError("z_spacing_um is for stacks only")
    chunk = _count(chunk, "chunk")
    if shard_chunks is not None:
        shard_chunks = _count(shard_chunks, "shard_chunks")
    workers = _count(workers, "workers")
    if codec not in _CODECS:
        raise ValueError(f"unknown codec {codec!r}: expected 'blosc', 'gzip' or None")
    if default is None:
        default = names[0]
    elif default not in names:
        raise ValueError(f"default {default!r} is not a channel")
    given = dict(windows or {})
    if not set(given) <= set(names):
        raise ValueError("windows name a channel that is not given")
    given = {n: _window(n, w) for n, w in given.items()}
    palette = dict(colors or {})
    if not set(palette) <= set(names):
        raise ValueError("colors name a channel that is not given")
    if any(not isinstance(c, str) or not _COLOR.fullmatch(c) for c in palette.values()):
        raise ValueError("colors must be rrggbb")
    store = Path(dataset_dir) / _folder(subdir, "subdir", nested=True)
    store /= _folder(store_name, "store_name", nested=False)
    if Path(dataset_dir).resolve() not in store.resolve().parents:
        raise ValueError(f"subdir and store_name must lead inside {dataset_dir}, not to {store}")
    if store.is_file():
        raise ValueError(f"{store} exists and is not a Zarr store: it is not replaced")
    if store.is_dir() and any(store.iterdir()):
        if not any((store / m).is_file() for m in ("zarr.json", ".zgroup", ".zattrs")):
            raise ValueError(f"{store} is a folder that is not a Zarr store: it is not replaced")

    zarr = _zarr()
    from zarr.codecs import BloscCodec, BytesCodec, Crc32cCodec, GzipCodec, ShardingCodec

    compressor = {
        "blosc": BloscCodec(cname="zstd", clevel=5, shuffle="shuffle"),
        "gzip": GzipCodec(level=6),
        None: None,
    }[codec]
    rows, columns = shape[-2:]
    head = (1, 1) if stack else (1,)  # one channel (and slice) per chunk
    dims = ["c", "z", "y", "x"] if stack else ["c", "y", "x"]
    levels = _level_shapes(rows, columns, chunk)

    if store.exists():
        shutil.rmtree(store)
    store.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(store, mode="w")

    arrays: list[Any] = []
    for i, (r, c) in enumerate(levels):
        inner = (min(chunk, r), min(chunk, c))
        if shard_chunks is None:
            layout: dict[str, Any] = {"chunks": head + inner, "compressors": compressor}
        else:
            outer = (
                min(shard_chunks, ceil(r / inner[0])) * inner[0],
                min(shard_chunks, ceil(c / inner[1])) * inner[1],
            )
            layout = {
                "chunks": head + outer,
                "serializer": ShardingCodec(
                    chunk_shape=head + inner,
                    codecs=[BytesCodec()] + ([compressor] if compressor is not None else []),
                    index_codecs=[BytesCodec(), Crc32cCodec()],
                    index_location="start",
                ),
                "compressors": None,
            }
        arr = root.create_array(
            str(i),
            shape=(len(names), *shape[:-2], r, c),
            dtype=dtype,
            fill_value=0,
            dimension_names=dims,
            filters=None,
            config={"write_empty_chunks": True},
            **layout,
        )
        _fill(arr, arrays[-1] if arrays else None, names, sources, dtype, workers)
        arrays.append(arr)

    window_level = max((i for i, s in enumerate(levels) if max(s) >= _WINDOW_SIDE), default=0)
    max_zoom = _max_zoom(rows, columns)
    first = names.index(default)
    omero, assets = [], []
    for index, n in enumerate(names):
        own = given.get(n)
        if dtype == np.uint8:
            span = start_end = (0, 255)  # already mapped onto 0..255: shown as stored
        elif dtype == np.uint16 and own is not None:
            span, start_end = (0, 65535), own  # nothing to read
        else:
            computed, span = _measure(arrays[window_level], index, dtype)
            start_end = computed if own is None else own
        asset_window = own if dtype == np.uint8 else start_end
        color = palette.get(n, _auto_color(index, first)).lower()
        (start, end) = start_end
        low, high = min(span[0], start), max(span[1], end)  # the window lies inside min..max
        window = {"min": low, "max": high, "start": start, "end": end}
        omero.append({"label": n, "color": color, "active": index == first, "window": window})
        asset = {
            "role": "raster",
            "href": f"{subdir}/{store_name}",
            "media_type": OME_ZARR_MEDIA_TYPE,
            "channel": n,
            "title": n,
            "is_default": n == default,
            "image_size_px": [columns, rows],
            "max_zoom": max_zoom,
            "mudm:channel_index": index,
        }
        if asset_window is not None:
            asset["mudm:window"] = [asset_window[0], asset_window[1]]
        asset["mudm:color"] = color
        assets.append(asset)

    z_scale, z_shift = ([z_spacing_um], [0]) if stack else ([], [])
    datasets = []
    for i in range(len(levels)):
        s = um_per_px * 2**i
        t = um_per_px * (2**i - 1) / 2
        scale = {"type": "scale", "scale": [1, *z_scale, s, s]}
        shift = {"type": "translation", "translation": [0, *z_shift, t, t]}
        datasets.append({"path": str(i), "coordinateTransformations": [scale, shift]})
    axes = [{"name": "c", "type": "channel"}] + [
        {"name": a, "type": "space", "unit": "micrometer"} for a in ("zyx" if stack else "yx")
    ]
    multiscale = {
        "name": name if name is not None else store_name.removesuffix(".ome.zarr"),
        "axes": axes,
        "datasets": datasets,
        "type": "mean",
        "metadata": {"description": _DESCRIPTION, "method": f"{__name__}._mean2"},
    }
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [multiscale],
        "omero": {"channels": omero},
    }
    return assets


# --- readers ---------------------------------------------------------------------------------

_UM_PER_UNIT = {
    "micrometer": 1.0,
    "nanometer": 1e-3,
    "millimeter": 1e3,
    "centimeter": 1e4,
    "meter": 1e6,
}
_OME_XML_UNITS = {
    "µm": "micrometer",  # the micro sign, as the OME schema writes it
    "μm": "micrometer",  # the Greek mu
    "nm": "nanometer",
    "mm": "millimeter",
    "cm": "centimeter",
    "m": "meter",
}
_ROLE_ORDER = "tczyx"
_TIFF_ROLES = {"T": "t", "C": "c", "Z": "z", "Y": "y", "X": "x"}
_URL = re.compile(r"https?://", re.IGNORECASE)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(f"{path} is missing") from None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from None


def _compose(transforms: Any, scale: list[float], shift: list[float]) -> tuple[list, list]:
    """Apply OME-NGFF ``scale`` and ``translation`` transforms, in order, after ``scale``/``shift``."""
    n = len(scale)
    for t in transforms or []:
        kind = t.get("type") if isinstance(t, dict) else None
        if kind not in ("scale", "translation"):
            continue
        values = t.get(kind)
        if not isinstance(values, list) or len(values) != n or not all(map(_number, values)):
            raise ValueError(f"a {kind} must list {n} finite numbers, got {values!r}")
        if kind == "scale":
            scale = [s * v for s, v in zip(scale, values)]
            shift = [s * v for s, v in zip(shift, values)]
        else:
            shift = [s + v for s, v in zip(shift, values)]
    return scale, shift


def _parse_meta(zarr_format: int, ome: Any, array: Callable[[str], tuple[Any, Any]]) -> dict:
    """Build ``_image_meta``'s result from the OME attributes and a ``path -> (shape, dtype)`` lookup."""
    multiscales = ome.get("multiscales") if isinstance(ome, dict) else None
    if not isinstance(multiscales, list) or not multiscales or not isinstance(multiscales[0], dict):
        raise ValueError("not an OME-Zarr image: the group has no multiscales metadata")
    ms = multiscales[0]
    entries = ms.get("datasets")
    if not isinstance(entries, list) or not entries:
        raise ValueError("the multiscale lists no datasets")
    datasets, dtypes = [], []
    for entry in entries:
        path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path, str) or not path:
            raise ValueError(f"a dataset without a path: {entry!r}")
        shape, dtype = array(path)
        if not isinstance(shape, (list, tuple)) or not all(map(_integer, shape)):
            raise ValueError(f"dataset {path}: the array has no valid shape: {shape!r}")
        shape = [int(v) for v in shape]
        rank = len(shape)
        scale, shift = _compose(entry.get("coordinateTransformations"), [1.0] * rank, [0.0] * rank)
        scale, shift = _compose(ms.get("coordinateTransformations"), scale, shift)
        datasets.append({"path": path, "scale": scale, "translation": shift, "shape": shape})
        dtypes.append(dtype)
    try:
        dtype = np.dtype(dtypes[0]).name
    except TypeError:
        raise ValueError(f"unsupported data type {dtypes[0]!r}") from None
    omero = ome.get("omero")
    channels = omero.get("channels") if isinstance(omero, dict) else None
    return {
        "zarr_format": zarr_format,
        "axes": ms.get("axes"),
        "datasets": datasets,
        "omero": channels if isinstance(channels, list) else [],
        "dtype": dtype,
    }


def _image_meta(group_dir: Path) -> dict:
    """Read an OME-Zarr image group's metadata from its JSON files; zarr-python is not used.

    Zarr v3 (OME-Zarr 0.5): ``zarr.json`` (``attributes.ome``) and each dataset's ``zarr.json``;
    Zarr v2 (0.4): ``.zattrs`` and each dataset's ``.zarray``. Returns ``{"zarr_format",
    "axes", "datasets": [{"path", "scale", "translation", "shape"}], "omero", "dtype"}``: each
    dataset's scale and translation composed with the multiscale's own, ``omero`` the channel
    list (empty without one), ``dtype`` level 0's NumPy name.
    """
    group_dir = Path(group_dir)
    if (group_dir / "zarr.json").is_file():
        group = _json(group_dir / "zarr.json")
        if not isinstance(group, dict) or group.get("zarr_format") != 3:
            raise ValueError(f"{group_dir / 'zarr.json'} is not Zarr v3 group metadata")
        attributes = group.get("attributes") or {}

        def array_v3(path: str) -> tuple[Any, Any]:
            meta = _json(group_dir / path / "zarr.json")
            return meta.get("shape"), meta.get("data_type")

        return _parse_meta(3, attributes.get("ome"), array_v3)
    if (group_dir / ".zattrs").is_file() or (group_dir / ".zgroup").is_file():
        attrs = _json(group_dir / ".zattrs") if (group_dir / ".zattrs").is_file() else {}

        def array_v2(path: str) -> tuple[Any, Any]:
            meta = _json(group_dir / path / ".zarray")
            return meta.get("shape"), meta.get("dtype")

        return _parse_meta(2, attrs, array_v2)
    raise ValueError(
        f"{group_dir} is not an OME-Zarr image group: no zarr.json, .zattrs or .zgroup"
    )


def _open_group(location: str | Path) -> Any:
    """Open a group read-only with zarr-python: an ``http(s)`` URL as it is, else a local folder."""
    zarr = _zarr()
    if isinstance(location, str) and _URL.match(location):
        return zarr.open_group(location, mode="r")
    return zarr.open_group(Path(location), mode="r")


def _group_meta(root: Any) -> dict:
    """``_image_meta``'s result for a group opened with zarr-python."""
    zarr_format = root.metadata.zarr_format
    attrs = root.attrs.asdict()

    def array(path: str) -> tuple[Any, Any]:
        node = root[path]
        return node.shape, node.dtype

    return _parse_meta(zarr_format, attrs.get("ome") if zarr_format == 3 else attrs, array)


def _roles(axes: Any, shape: list[int]) -> list[str]:
    """Name each axis ``t``, ``c``, ``z``, ``y`` or ``x`` from the axes metadata; refuse other layouts."""
    rank = len(shape)
    if not 2 <= rank <= 5:
        raise ValueError(f"unsupported rank {rank}: expected 2 to 5 axes")
    if (
        not isinstance(axes, list)
        or len(axes) != rank
        or not all(isinstance(a, dict) for a in axes)
    ):
        raise ValueError(f"the axes metadata does not describe {rank} axes: {axes!r}")
    roles = []
    for axis in axes:
        name, kind = axis.get("name"), axis.get("type")
        role = name if name in tuple(_ROLE_ORDER) else {"time": "t", "channel": "c"}.get(kind)
        if role is None:
            raise ValueError(f"unsupported axis {name!r} of type {kind!r}: expected t, c, z, y, x")
        roles.append(role)
    order = [_ROLE_ORDER.index(r) for r in roles]
    if order != sorted(set(order)) or roles[-2:] != ["y", "x"]:
        raise ValueError(
            f"axes {''.join(roles)!r} are not in the order t, c, z, y, x (each at most once, "
            "y and x last)"
        )
    if "t" in roles and shape[roles.index("t")] != 1:
        raise ValueError("a time axis of size above 1 is not supported")
    return roles


def _unit(axis: dict) -> float | None:
    """Micrometres per unit of a space axis; ``None`` when it has no unit."""
    unit = axis.get("unit")
    if unit is None:
        return None
    if not isinstance(unit, str) or unit not in _UM_PER_UNIT:
        raise ValueError(
            f"unit {unit!r} of axis {axis.get('name')!r} cannot be converted to micrometres: "
            f"expected {', '.join(_UM_PER_UNIT)}"
        )
    return _UM_PER_UNIT[unit]


def _frame(meta: dict) -> dict:
    """Interpret the metadata in the 2D frame: axis roles, sizes and lengths in micrometres.

    Returns ``{"roles", "channels", "rows", "columns", "slices", "um_per_px", "origin_um",
    "z_spacing_um", "factors", "row_factors"}``; ``slices`` is ``None`` for a plane (also with a
    slice axis of size 1), the lengths are ``None`` when the axes have no unit, ``factors[i]`` is
    dataset ``i``'s ``x`` scale over level 0's and ``row_factors[i]`` its ``y`` scale over level
    0's.
    """
    datasets = meta["datasets"]
    shape = datasets[0]["shape"]
    roles = _roles(meta["axes"], shape)
    if any(len(d["shape"]) != len(shape) for d in datasets):
        raise ValueError("the datasets differ in rank")
    axis = dict(zip(roles, meta["axes"]))
    size = dict(zip(roles, shape))
    y, x = roles.index("y"), roles.index("x")
    for d in datasets:
        if not (d["scale"][y] > 0 and d["scale"][x] > 0):
            raise ValueError(f"dataset {d['path']}: the y and x scales must be positive")
    scale, shift = datasets[0]["scale"], datasets[0]["translation"]
    uy, ux = _unit(axis["y"]), _unit(axis["x"])
    if (uy is None) != (ux is None):
        raise ValueError("one of the y and x axes has a unit and the other has none")
    sy, sx = scale[y] * (uy or 1.0), scale[x] * (ux or 1.0)
    if not math.isclose(sy, sx, rel_tol=1e-9):
        raise ValueError(f"unequal x and y scales ({sx} and {sy}): the 2D frame has one pixel size")
    slices = size.get("z", 1)
    z_spacing = None
    if slices > 1:
        z = roles.index("z")
        if not scale[z] > 0:
            raise ValueError("the z scale must be positive")
        uz = _unit(axis["z"])
        z_spacing = None if uz is None else scale[z] * uz
    known = ux is not None
    return {
        "roles": roles,
        "channels": size.get("c", 1),
        "rows": size["y"],
        "columns": size["x"],
        "slices": slices if slices > 1 else None,
        "um_per_px": sx if known else None,
        "origin_um": [shift[x] * ux, shift[y] * uy] if known else None,
        "z_spacing_um": z_spacing,
        "factors": [d["scale"][x] / scale[x] for d in datasets],
        "row_factors": [d["scale"][y] / scale[y] for d in datasets],
    }


def _labels(found: Sequence[Any]) -> list[str]:
    """Channel names: the names found, else ``c0``, ``c1``, ...; a repeated name gets its index."""
    labels: list[str] = []
    for i, name in enumerate(found):
        label = name if isinstance(name, str) and name else f"c{i}"
        while label in labels:
            label = f"{label}-{i}"
        labels.append(label)
    return labels


def _path_safe(labels: Sequence[str]) -> list[str]:
    """Writer-ready channel names: lower case, every run of other characters one ``-``."""
    keys: list[str] = []
    for i, label in enumerate(labels):
        key = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or f"c{i}"
        while key in keys:
            key = f"{key}-{i}"
        keys.append(key)
    return keys


def _omero_entries(omero: list, count: int) -> list[dict]:
    return [omero[i] if i < len(omero) and isinstance(omero[i], dict) else {} for i in range(count)]


def describe_ome_zarr_image(group_dir: Path, href: str) -> dict:
    """Return the descriptor parts for an OME-Zarr image group; reads plain JSON, writes nothing.

    ``{"assets", "image_size_px": [columns, rows], "max_zoom", "um_per_px", "bounds": [0, 0,
    w_um, h_um], "slice_count", "z_spacing_um", "origin_um": [x, y]}``. One asset per channel
    with ``href`` as passed: named by the ``omero`` label (else ``c0``, ``c1``, ...), the
    ``active`` channels as defaults (none active: the first), the ``omero`` colour (else white
    for the first default and the OMERO palette in order for the others), and, except for
    ``uint8`` stores, ``mudm:window`` from the ``omero`` window's ``start`` and ``end``.

    ``um_per_px`` is level 0's ``x`` scale in micrometres; ``origin_um`` level 0's translation,
    reported and not applied to ``bounds``. Axes without a unit give ``None`` for the lengths;
    ``slice_count`` and ``z_spacing_um`` are ``None`` for a plane. Raises ``ValueError`` for a
    group without multiscales, a rank outside 2..5, axes other than ``[t] [c] [z] y x``, a time
    axis of size above 1, unequal ``x`` and ``y`` scales, or a unit not convertible to
    micrometres.
    """
    meta = _image_meta(group_dir)
    frame = _frame(meta)
    rows, columns = frame["rows"], frame["columns"]
    max_zoom = _max_zoom(rows, columns)
    entries = _omero_entries(meta["omero"], frame["channels"])
    labels = _labels([e.get("label") for e in entries])
    defaults = [i for i, e in enumerate(entries) if e.get("active") is True] or [0]
    assets = []
    for i, (entry, label) in enumerate(zip(entries, labels)):
        asset = {
            "role": "raster",
            "href": href,
            "media_type": OME_ZARR_MEDIA_TYPE,
            "channel": label,
            "title": label,
            "is_default": i in defaults,
            "image_size_px": [columns, rows],
            "max_zoom": max_zoom,
            "mudm:channel_index": i,
        }
        window = entry.get("window")
        if (
            meta["dtype"] != "uint8"
            and isinstance(window, dict)
            and _number(window.get("start"))
            and _number(window.get("end"))
        ):
            asset["mudm:window"] = [window["start"], window["end"]]
        color = entry.get("color")
        own = isinstance(color, str) and _COLOR.fullmatch(color)
        asset["mudm:color"] = color.lower() if own else _auto_color(i, defaults[0])
        assets.append(asset)
    um = frame["um_per_px"]
    return {
        "assets": assets,
        "image_size_px": [columns, rows],
        "max_zoom": max_zoom,
        "um_per_px": um,
        "bounds": None if um is None else [0, 0, columns * um, rows * um],
        "slice_count": frame["slices"],
        "z_spacing_um": frame["z_spacing_um"],
        "origin_um": frame["origin_um"],
    }


class _ChannelView:
    """One channel of an image array, read lazily: a plane ``(rows, columns)`` or a stack.

    ``roles`` names the axes of ``array`` (``t``, ``c``, ``z``, ``y``, ``x``, with ``z``, ``y``
    and ``x`` in that order); ``fixed`` holds the axes taken at one index (time, the channel, a
    slice axis of size 1). The others are the view's: ``(slices, rows, columns)`` or ``(rows,
    columns)``. Slicing reads through ``array``'s own (zarr-python's, or a memory map's), so a
    region costs memory in proportion to the region; it comes back in native byte order and as a
    copy, never as a view of a file. ``keep`` is held as long as the view lives (a ``_Closer``).
    """

    def __init__(self, array: Any, roles: Sequence[str], fixed: Mapping[str, int], keep=None):
        self._array, self._roles, self._keep = array, list(roles), keep
        self._fixed = {r: v for r, v in fixed.items() if r in self._roles}
        self._free = [r for r in self._roles if r not in self._fixed]
        self.shape = tuple(int(n) for n, r in zip(array.shape, self._roles) if r in self._free)
        self.dtype = np.dtype(array.dtype).newbyteorder("=")

    def __getitem__(self, key: Any) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        if len(key) > len(self._free):
            raise IndexError(f"{len(key)} indices for a view of {len(self._free)} axes")
        given = dict(zip(self._free, key))
        index = tuple(self._fixed.get(r, given.get(r, slice(None))) for r in self._roles)
        part = self._array[index]
        if isinstance(part, np.memmap):
            return np.array(part, dtype=self.dtype)  # a copy, not a view of the file
        return np.asarray(part, dtype=self.dtype)


def link_ome_zarr_image(dataset_dir: Path, href: str, *, first: bool = False) -> list[dict]:
    """List the OME-Zarr image store at ``dataset_dir / href`` in the dataset's descriptor.

    ``href`` is the store's path relative to ``dataset_dir``, written to the assets as given.
    The store's raster assets (see ``describe_ome_zarr_image``) are inserted directly after the
    last raster asset, or before the first one with ``first=True``; with no raster asset they go
    at the end. No existing asset is changed, and the ``is_default`` marks of the store's assets
    are kept. Assets already listed with this ``href`` and the store media type are replaced,
    so linking twice changes nothing; the descriptor is rewritten (indent 2) only when its
    content changes. Returns the store's assets.

    Raises ``ValueError`` for an unusable ``href``, a dataset without a descriptor, a
    descriptor that is not an object, or whose ``assets`` is not a list, or a tile raster asset whose ``image_size_px`` is not
    the store's; the descriptor is not touched then.
    """
    _folder(href, "href", nested=True)
    dataset = Path(dataset_dir)
    path = dataset / DESCRIPTOR_FILE
    if not path.is_file():
        raise ValueError(f"{dataset} has no {DESCRIPTOR_FILE}")
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    existing = descriptor.get("assets", []) if isinstance(descriptor, dict) else None
    if not isinstance(existing, list):
        raise ValueError(f"{path} must be a JSON object with an 'assets' list")
    found = describe_ome_zarr_image(dataset / href, href)
    store = found["assets"]

    def is_raster(a: Any) -> bool:
        return isinstance(a, dict) and a.get("role") == "raster"

    def is_store(a: Any) -> bool:
        return isinstance(a, dict) and a.get("media_type") == OME_ZARR_MEDIA_TYPE

    kept = [a for a in existing if not (is_store(a) and a.get("href") == href)]
    for a in kept:
        size = a.get("image_size_px") if is_raster(a) and not is_store(a) else None
        if size is not None and list(size) != found["image_size_px"]:
            raise ValueError(
                f"{path}: raster asset {a.get('channel')!r} has image_size_px {size}, "
                f"the store at {href!r} has {found['image_size_px']}"
            )
    rasters = [i for i, a in enumerate(kept) if is_raster(a)]
    at = (rasters[0] if first else rasters[-1] + 1) if rasters else len(kept)
    updated = {**descriptor, "assets": kept[:at] + store + kept[at:]}
    if updated != descriptor:
        _write_json(path, updated, indent=2)
    return store


def _clamp(part: Any, size: int, what: str) -> slice:
    """Clamp a pixel range to ``0..size``; ``None`` ends are the image's, negative ones lie outside."""
    if not isinstance(part, slice) or part.step not in (None, 1):
        raise ValueError(f"{what} must be a slice with step 1, got {part!r}")
    start = 0 if part.start is None else part.start
    stop = size if part.stop is None else part.stop
    if not (_integer(start) and _integer(stop)):
        raise ValueError(f"{what} must have integer ends, got {part!r}")
    start = min(max(int(start), 0), size)
    return slice(start, min(max(int(stop), start), size))


def _descriptor_um_per_px(dataset_dir: Path, frame: dict) -> float:
    """The dataset's pixel size as the 2D viewer reads its descriptor, else the store's level 0.

    One difference: with neither a ``scale`` nor ``mudm:um_per_px`` in the descriptor the store's
    own scale is used (the viewer assumes 1 micrometre a pixel).
    """
    path = Path(dataset_dir) / DESCRIPTOR_FILE
    if path.is_file():
        descriptor = _json(path)
        transforms = (descriptor.get("multiscale") or {}).get("coordinateTransformations") or []
        scales = [t for t in transforms if isinstance(t, dict) and t.get("type") == "scale"]
        if scales and scales[0].get("scale"):  # the first scale transform, as the viewer takes it
            return _positive(scales[0]["scale"][0], f"the scale in {path}")
        if descriptor.get("mudm:um_per_px") is not None:
            return _positive(descriptor["mudm:um_per_px"], f"mudm:um_per_px in {path}")
    if frame["um_per_px"] is None:
        raise ValueError(
            f"bounds_um needs a pixel size: there is none in {path} and the store's axes have no unit"
        )
    return frame["um_per_px"]


def read_ome_zarr_region(
    dataset_dir: Path,
    asset: dict,
    *,
    level: int = 0,
    rows: slice = slice(None),
    columns: slice = slice(None),
    bounds_um: tuple[float, float, float, float] | None = None,
    z: int = 0,
) -> np.ndarray:
    """Return the stored values of the asset's channel for a region of one level: ``(rows, columns)``.

    The store is ``dataset_dir / asset["href"]``, or the ``href`` itself when it is an
    ``http(s)`` URL; the channel is ``mudm:channel_index``, which may be left out only when the
    store has one channel (0); it is not inferred from the asset's position. ``level`` is the index of
    the store's dataset (0 the finest), ``z`` the slice of a stack (0 for a plane). The region is
    given in pixels of that level, as ``rows`` and ``columns`` slices with step 1 (``None`` ends
    are the image's; a negative end lies outside the image, it does not count from the end), or as
    ``bounds_um = (xmin, ymin, xmax, ymax)`` in the descriptor's micrometre frame: pixels
    ``floor(min / (s * f)) .. ceil(max / (s * f))`` with ``s`` the dataset's pixel size (from
    the dataset's ``tilejson.json`` as the 2D viewer reads it, else the store's level 0: with
    neither a ``scale`` nor ``mudm:um_per_px`` in the descriptor the store's own scale is used,
    where the viewer assumes 1 micrometre a pixel) and ``f`` the level's scale over level 0's,
    along ``y`` for rows and along ``x`` for columns. A region partly outside the level is clamped to
    it; one fully outside gives an empty axis. The values are read through zarr-python, in the
    stored data type (native byte order). Raises ``ValueError`` for a ``level``, ``z`` or channel
    out of range, or ``bounds_um`` given with ``rows`` or ``columns``.
    """
    if bounds_um is not None and (rows != slice(None) or columns != slice(None)):
        raise ValueError("bounds_um was given with rows or columns: give one or the other")
    href = asset["href"]
    root = _open_group(href if _URL.match(href) else Path(dataset_dir) / href)
    meta = _group_meta(root)
    frame = _frame(meta)
    datasets = meta["datasets"]
    if not (_integer(level) and 0 <= level < len(datasets)):
        raise ValueError(f"level {level!r} out of range 0..{len(datasets) - 1}")
    index = asset.get("mudm:channel_index")
    if index is None:
        if frame["channels"] > 1:
            raise ValueError(
                f"the asset names no mudm:channel_index and the store has {frame['channels']} channels"
            )
        index = 0
    if not (_integer(index) and 0 <= index < frame["channels"]):
        raise ValueError(f"channel index {index!r} out of range 0..{frame['channels'] - 1}")
    slices = frame["slices"] or 1
    if not (_integer(z) and 0 <= z < slices):
        raise ValueError(f"z {z!r} out of range 0..{slices - 1}")
    roles = frame["roles"]
    shape = datasets[level]["shape"]
    if bounds_um is not None:
        try:
            xmin, ymin, xmax, ymax = (float(v) for v in bounds_um)
        except (TypeError, ValueError):
            raise ValueError("bounds_um must be four numbers: xmin, ymin, xmax, ymax") from None
        if not all(map(math.isfinite, (xmin, ymin, xmax, ymax))) or xmax < xmin or ymax < ymin:
            raise ValueError(f"bounds_um must be finite with min <= max, got {bounds_um!r}")
        um_per_px = _descriptor_um_per_px(dataset_dir, frame)
        pixel_y, pixel_x = (um_per_px * f[level] for f in (frame["row_factors"], frame["factors"]))
        rows = slice(math.floor(ymin / pixel_y), math.ceil(ymax / pixel_y))
        columns = slice(math.floor(xmin / pixel_x), math.ceil(xmax / pixel_x))
    region = (
        _clamp(rows, shape[roles.index("y")], "rows"),
        _clamp(columns, shape[roles.index("x")], "columns"),
    )
    view = _ChannelView(root[datasets[level]["path"]], roles, {"t": 0, "c": index, "z": z})
    return view[region]


def open_zarr_image(group_dir: Path) -> tuple[dict[str, ArrayLike], dict]:
    """Open an OME-Zarr image's finest level as lazily read channels, for the writer.

    Any store zarr-python reads (0.4 on Zarr v2, 0.5 on Zarr v3, any codec or memory order);
    values are read through zarr-python only, a region at a time. Returns ``({name: view},
    {"um_per_px", "z_spacing_um", "names"})``: a view per channel with ``shape`` (``(rows,
    columns)`` or ``(slices, rows, columns)``), ``dtype`` and slicing, safe to slice from several
    threads; the keys are path-safe forms of ``names`` (the ``omero`` labels, else ``c0``,
    ``c1``, ...); the lengths in micrometres are ``None`` when the axes have no unit. The axes are
    checked as by :func:`describe_ome_zarr_image`.
    """
    root = _open_group(group_dir)
    meta = _group_meta(root)
    frame = _frame(meta)
    array = root[meta["datasets"][0]["path"]]
    fixed = {"t": 0} if frame["slices"] is not None else {"t": 0, "z": 0}
    entries = _omero_entries(meta["omero"], frame["channels"])
    names = _labels([e.get("label") for e in entries])
    channels = {
        key: _ChannelView(array, frame["roles"], {**fixed, "c": i})
        for i, key in enumerate(_path_safe(names))
    }
    return channels, {
        "um_per_px": frame["um_per_px"],
        "z_spacing_um": frame["z_spacing_um"],
        "names": names,
    }


def _ome_pixels(xml: str | None, path: Path) -> tuple[list[Any], float | None, float | None]:
    """Channel names, pixel size and slice spacing (micrometres) from a file's OME-XML."""
    pixels = ElementTree.fromstring(xml).find("{*}Image/{*}Pixels") if xml else None
    if pixels is None:
        return [], None, None
    names = [c.get("Name") for c in pixels.findall("{*}Channel")]

    def size(axis: str) -> float | None:
        value = pixels.get(f"PhysicalSize{axis}")
        if value is None:
            return None
        unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
        if unit not in _OME_XML_UNITS:
            raise ValueError(
                f"{path}: PhysicalSize{axis}Unit {unit!r} cannot be converted to micrometres"
            )
        factor = _UM_PER_UNIT[_OME_XML_UNITS[unit]]
        return _positive(value, f"PhysicalSize{axis} in {path}") * factor

    x, y = size("X"), size("Y")
    if x is not None and y is not None and not math.isclose(x, y, rel_tol=1e-9):
        raise ValueError(f"{path}: unequal x and y pixel sizes ({x} and {y} micrometres)")
    return names, x if x is not None else y, size("Z")


class _Closer:
    """Closes ``file`` once nothing refers to this object; the views of one file share it."""

    def __init__(self, file: Any):
        weakref.finalize(self, file.close)


def _open_tiff(tifffile: Any, path: Path) -> tuple[Any, list[str], Any, str | None]:
    """The full-resolution series of one TIFF: ``(array, roles, _Closer or None, OME-XML)``."""
    tf = tifffile.TiffFile(path)
    keep = None
    try:
        series = tf.series[0]  # a pyramid inside the file is ignored: its levels are not read
        axes = series.axes
        if axes[-2:] != "YX" or len(set(axes)) != len(axes) or not set(axes) <= set(_TIFF_ROLES):
            raise ValueError(f"{path}: unsupported axes {axes!r}: expected T, C and Z before Y, X")
        if "T" in axes and series.shape[axes.index("T")] != 1:
            raise ValueError(f"{path}: a time axis of size above 1 is not supported")
        roles = [_TIFF_ROLES[a] for a in axes]
        if series.dataoffset is not None:
            # contiguous and uncompressed: a memory map reads only the pages a region touches
            array = tifffile.memmap(path, series=0, level=0, mode="r")
        else:
            # tiles or strips: tifffile's Zarr view decodes only the segments a region touches
            array = _zarr().open_array(series.aszarr(level=0), mode="r")
            keep = _Closer(tf)
        return array, roles, keep, tf.ome_metadata
    finally:
        if keep is None:
            tf.close()


def open_ome_tiff(paths: Path | Sequence[Path]) -> tuple[dict[str, ArrayLike], dict]:
    """Open one multi-channel OME-TIFF, or several single-channel TIFFs of one size, lazily.

    Returns ``({name: view}, {"um_per_px", "z_spacing_um", "names"})`` as
    :func:`open_zarr_image` does: ``names`` from the OME-XML (else ``c0``, ``c1``, ...), the
    keys their path-safe forms, the pixel size and slice spacing from the OME-XML in micrometres
    (``None`` without one). Only the full-resolution series is read. A contiguous, uncompressed
    series is memory-mapped; a tiled or compressed one is read through tifffile's Zarr view (which
    needs the ``zarr`` extra) one tile or strip at a time; either way a region read costs memory
    in proportion to the region (for strips: to the rows it covers). The files stay open while a
    view lives. Raises ``ValueError`` when the files differ in size or pixel size, when one of
    several files holds more than one channel, for axes other than ``[T] [C] [Z] Y X`` with a
    time axis of size 1, or for unequal ``x`` and ``y`` pixel sizes.
    """
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError(
            "OME-TIFF reading needs tifffile: uv sync --extra xenium (or pip install tifffile)"
        ) from exc
    files = [Path(paths)] if isinstance(paths, (str, os.PathLike)) else [Path(p) for p in paths]
    if not files:
        raise ValueError("no files")
    views, found, sizes = [], [], set()
    for path in files:
        array, roles, keep, xml = _open_tiff(tifffile, path)
        names, um_per_px, z_spacing_um = _ome_pixels(xml, path)
        size = dict(zip(roles, array.shape))
        count = size.get("c", 1)
        if len(files) > 1 and count != 1:
            raise ValueError(f"{path}: holds {count} channels; several files must hold one each")
        stack = size.get("z", 1) > 1
        sizes.add((um_per_px, z_spacing_um if stack else None))
        fixed = {"t": 0} if stack else {"t": 0, "z": 0}
        for c in range(count):
            views.append(_ChannelView(array, roles, {**fixed, "c": c}, keep))
            found.append(names[c] if c < len(names) else None)
    shapes = {v.shape for v in views}
    if len(shapes) != 1:
        raise ValueError(f"the files differ in size: {sorted(shapes)}")
    if len(sizes) != 1:
        raise ValueError(
            f"the files differ in pixel size or slice spacing: {sorted(sizes, key=str)}"
        )
    ((um_per_px, z_spacing_um),) = sizes
    labels = _labels(found)
    channels = dict(zip(_path_safe(labels), views))
    return channels, {"um_per_px": um_per_px, "z_spacing_um": z_spacing_um, "names": labels}
