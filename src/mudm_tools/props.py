"""Property guard for the Rust tiling ingest.

The ingest keeps only native ``str``, ``int`` and ``float`` values and silently
drops lists, dicts, ``numpy`` scalars and ``None``. Booleans would be read as
numbers by colour-by in the viewer, so they become ``"yes"``/``"no"``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


def _scalar(key: str, value: Any) -> str | int | float:
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, np.generic):
        value = value.item()
        if isinstance(value, bool):
            return "yes" if value else "no"
    if isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"property {key!r}: non-finite value {value!r} cannot be stored")
        return value
    raise TypeError(f"property {key!r}: unsupported type {type(value).__name__}")


def guard_properties(props: Mapping[str, Any]) -> dict[str, str | int | float]:
    """Return ``props`` reduced to native str/int/float values.

    - ``None`` drops the key (as the Rust ingest does).
    - bool / ``numpy.bool_`` become ``"yes"`` / ``"no"``.
    - numpy scalars become native Python values.
    - a flat list or tuple of scalars is joined with ``"; "``.
    - NaN and +-inf raise ``ValueError``; other types raise ``TypeError``,
      both naming the offending key.
    """
    out: dict[str, str | int | float] = {}
    for key, value in props.items():
        if not isinstance(key, str):
            raise TypeError(f"property key {key!r} must be str, got {type(key).__name__}")
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            parts = []
            for item in value:
                if item is None or isinstance(item, (list, tuple, Mapping, set, frozenset)):
                    raise TypeError(f"property {key!r}: unsupported list item {type(item).__name__}")
                parts.append(str(_scalar(key, item)))
            out[key] = "; ".join(parts)
        else:
            out[key] = _scalar(key, value)
    return out
