"""Resolve placement rules to anchor points on the mannequin's visible surface.

A rule names a region type, a landmark, an offset along the region's axis (positive runs from the
segment ``start`` toward its ``end``), an azimuth around that axis and a side. The axis point is
cast outward along the azimuth direction through the blurred indicator field until the field
crosses 0.5; that crossing is the anchor, and the normal is the negative field gradient there.

Azimuth: 0 deg is anterior (-y), 90 deg lateral (+x for left and midline, -x for right), both
projected perpendicular to the axis.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .mannequin import Mannequin

_MAX_RAY_MM = 400.0
_STEP_FRAC = 0.25
_LEVEL = 0.5
_SIDES_OF = {"both": ("left", "right"), "one_side_per_subject": ("left",), "midline": ("midline",)}


class PlacementError(ValueError):
    """A rule cannot be resolved to a surface point in the expected region."""


@dataclass(frozen=True)
class PlacementRule:
    region_type: str
    landmark: str
    axial_offset_mm: float
    azimuth_deg: float
    side: str  # "both", "one_side_per_subject" or "midline"
    extent_mm: float | None = None


@dataclass
class Anchor:
    region_id: str
    side: str  # "left", "right" or "midline"
    position: np.ndarray  # (x, y, z) mm on the 0.5 iso-surface of the field
    normal: np.ndarray  # unit, outward
    axis_point: np.ndarray
    axis_dir: np.ndarray  # unit, start -> end of the region's segment


_GRADIENTS: weakref.WeakKeyDictionary[Mannequin, tuple[np.ndarray, ...]] = weakref.WeakKeyDictionary()


def _gradient(m: Mannequin) -> tuple[np.ndarray, ...]:
    """Field gradient components (d/dz, d/dy, d/dx) per mm, computed once per mannequin."""
    g = _GRADIENTS.get(m)
    if g is None:
        g = tuple(np.gradient(m.field, *m.spacing_mm))
        _GRADIENTS[m] = g
    return g


def _sample(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Trilinear samples at (3, N) continuous (z, y, x) indices; zero outside the grid."""
    return ndi.map_coordinates(arr, idx, order=1, mode="constant", cval=0.0)


def _perp_unit(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    w = v - (v @ axis) * axis
    n = np.linalg.norm(w)
    if n < 1e-9:
        raise ValueError("direction parallel to the axis")
    return w / n


def _resolve_side(m: Mannequin, rule: PlacementRule, side: str) -> Anchor:
    seg = m.segments.get((rule.region_type, side))
    if seg is None:
        raise PlacementError(f"{rule}: region type {rule.region_type!r} has no {side!r} segment")
    region_id = rule.region_type if side == "midline" else f"{rule.region_type}_{side}"

    name = f"{rule.landmark}_{side}"
    if name not in m.landmarks:
        name = rule.landmark
    if name not in m.landmarks:
        raise PlacementError(f"{rule}: unknown landmark {rule.landmark!r}")

    axis_dir = np.asarray(seg.end, dtype=float) - np.asarray(seg.start, dtype=float)
    axis_dir = axis_dir / np.linalg.norm(axis_dir)
    axis_point = np.asarray(m.landmarks[name], dtype=float) + rule.axial_offset_mm * axis_dir

    anterior = _perp_unit(np.array([0.0, -1.0, 0.0]), axis_dir)
    lateral = _perp_unit(np.array([-1.0 if side == "right" else 1.0, 0.0, 0.0]), axis_dir)
    theta = np.radians(rule.azimuth_deg)
    direction = np.cos(theta) * anterior + np.sin(theta) * lateral
    direction /= np.linalg.norm(direction)

    if _field_at(m, axis_point) < _LEVEL:
        raise PlacementError(f"{rule}: the axis point {np.round(axis_point, 1)} lies outside the body")

    step = _STEP_FRAC * min(m.spacing_mm)
    t = np.arange(0.0, _MAX_RAY_MM + step, step)
    pts = axis_point + t[:, None] * direction
    f = _sample(m.field, m.world_to_index(pts).T)
    cross = np.nonzero((f[:-1] >= _LEVEL) & (f[1:] < _LEVEL))[0]
    if not cross.size:
        raise PlacementError(f"{rule}: no surface along the ray")
    i = int(cross[0])
    t_hit = t[i] + step * (f[i] - _LEVEL) / (f[i] - f[i + 1])
    position = axis_point + t_hit * direction

    idx = m.world_to_index(position).reshape(3, 1)
    gz, gy, gx = (float(_sample(g, idx)[0]) for g in _gradient(m))
    grad = -np.array([gx, gy, gz])
    norm = np.linalg.norm(grad)
    if norm < 1e-12:
        raise PlacementError(f"{rule}: the field is flat at the surface point")
    normal = grad / norm

    found = m.region_at(position - normal * min(m.spacing_mm))
    if found is None or found.region_id != region_id:
        got = "outside the body" if found is None else found.region_id
        raise PlacementError(f"{rule}: expected region {region_id}, found {got}")
    return Anchor(region_id, side, position, normal, axis_point.copy(), axis_dir.copy())


def _field_at(m: Mannequin, p: np.ndarray) -> float:
    return float(_sample(m.field, m.world_to_index(p).reshape(3, 1))[0])


def resolve(m: Mannequin, rule: PlacementRule) -> list[Anchor]:
    """Anchors for ``rule``: [left, right] for ``both``, [left] for ``one_side_per_subject``,
    [midline] for ``midline``. Raises ``PlacementError`` if a ray misses the surface or lands in
    another region."""
    sides = _SIDES_OF.get(rule.side)
    if sides is None:
        raise PlacementError(f"{rule}: side must be one of {sorted(_SIDES_OF)}, got {rule.side!r}")
    return [_resolve_side(m, rule, s) for s in sides]
