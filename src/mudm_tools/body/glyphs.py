"""Closed triangle-mesh glyphs for site markers on the mannequin.

The viewer draws points and lines as 1-px primitives, so every glyph is a watertight triangle
mesh: a sphere for a point site, a ring hugging the body cross-section for a scan slice, and two
rings joined by a bar for a scan coverage. Every function returns ``(verts (N, 3) float64 mm,
faces (M, 3) int64)``; vertices are (x, y, z).
"""

from __future__ import annotations

import numpy as np

from mudm_tools.gltf.mesh_builder import _icosphere

from .mannequin import Mannequin
from .markers import Anchor, PlacementError, _perp_unit, _sample

_LEVEL = 0.5
_GRID_MM = 1.0
_HALF_EXTENT_MM = 150.0
_BAR_GAP_MM = 6.0
_STEP_MM = 1.0
_MAX_REACH_MM = 400.0


def point_glyph(anchor: Anchor, radius_mm: float = 12.0, proud_mm: float = 4.0):
    """Icosphere centred ``proud_mm`` outside the surface along the anchor normal."""
    centre = np.asarray(anchor.position, float) + proud_mm * np.asarray(anchor.normal, float)
    verts, _normals, faces = _icosphere(centre, radius_mm, subdivisions=2)
    return verts.astype(np.float64), faces.astype(np.int64)


def _basis(axis_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seed = np.array([0.0, 0.0, 1.0]) if abs(axis_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _perp_unit(seed, axis_dir)
    v = np.cross(axis_dir, u)
    return u, v / np.linalg.norm(v)


def _encloses(poly: np.ndarray, pt: np.ndarray) -> bool:
    """Even-odd ray cast of ``pt`` against the closed 2D polygon ``poly`` (K, 2)."""
    x, y = pt
    a, b = poly, np.roll(poly, -1, axis=0)
    straddle = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(straddle & (x < xi)) % 2)


def _shoelace(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def cross_section_loop(m: Mannequin, axis_point, axis_dir, offset_mm: float = 1.0) -> np.ndarray:
    """Closed loop (K, 3) around the body cross-section that encloses ``axis_point``.

    The field is sampled on a 1 mm grid (300 x 300 mm) in the plane through ``axis_point``
    perpendicular to ``axis_dir``; the 0.5 contour is moved ``offset_mm`` outward.
    """
    from skimage import measure

    axis_point = np.asarray(axis_point, float)
    axis_dir = np.asarray(axis_dir, float)
    axis_dir = axis_dir / np.linalg.norm(axis_dir)
    u, v = _basis(axis_dir)

    grid_span = float(max(np.array(m.field.shape) * np.array(m.spacing_mm)))
    half, best, saw_open = _HALF_EXTENT_MM, None, False
    while True:
        g = np.arange(-half, half + _GRID_MM, _GRID_MM)
        gu, gv = np.meshgrid(g, g, indexing="ij")
        pts = axis_point + gu[..., None] * u + gv[..., None] * v
        f = _sample(m.field, m.world_to_index(pts.reshape(-1, 3)).T).reshape(gu.shape)
        saw_open = False
        for c in measure.find_contours(f, _LEVEL):
            if len(c) < 4:
                continue
            if not np.allclose(c[0], c[-1]):
                saw_open = True
                continue
            poly = c[:-1] * _GRID_MM - half  # (u, v) in mm
            if _encloses(poly, np.zeros(2)):
                area = abs(_shoelace(poly))
                if best is None or area > best[0]:
                    best = (area, poly)
        if best is not None or not saw_open or half >= grid_span:
            break
        half = min(2.0 * half, grid_span)  # the cross-section may be wider than the window
    if best is None:
        where = np.round(axis_point, 1)
        if saw_open:
            raise PlacementError(
                f"the cross-section at {where} is not closed within the {2 * half:.0f} mm sampling window"
            )
        raise PlacementError(f"no cross-section encloses the axis point {where}: it lies outside the body")
    poly = best[1]
    _check_single_region(m, axis_point, axis_dir, u, v, poly)

    # Outward 2D normals, independent of winding: rotate the tangent, flip for clockwise loops.
    t = np.roll(poly, -1, axis=0) - np.roll(poly, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    if _shoelace(poly) < 0:
        n = -n
    poly = poly + offset_mm * n
    return axis_point + poly[:, :1] * u + poly[:, 1:] * v


def _check_single_region(m, axis_point, axis_dir, u, v, poly) -> None:
    """Raise if the cross-section's interior mostly belongs to a region type other than the axis point's."""
    here = m.region_at(axis_point)
    if here is None:
        return
    c = poly.mean(axis=0)
    inward = c + 0.9 * (poly - c)
    pts = axis_point + inward[:, :1] * u + inward[:, 1:] * v
    types = [r.region_type if (r := m.region_at(p)) else None for p in pts[:: max(1, len(pts) // 64)]]
    other = sum(t is not None and t != here.region_type for t in types)
    if other > 0.25 * len(types):
        raise PlacementError(
            f"the cross-section at {np.round(axis_point, 1)} merges with another region "
            f"(not a single {here.region_type})"
        )


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def ring_tube(loop: np.ndarray, tube_diameter_mm: float = 5.0, segments: int = 8):
    """Watertight tube along the closed ``loop`` (K, 3); the last ring wraps to the first."""
    loop = np.asarray(loop, float)
    k = len(loop)
    binorm = np.linalg.svd(loop - loop.mean(axis=0), full_matrices=False)[2][-1]
    tang = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    norm = np.cross(binorm, tang)
    norm /= np.linalg.norm(norm, axis=1, keepdims=True) + 1e-12

    r = tube_diameter_mm / 2.0
    ang = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.cos(ang)[None, :, None] * norm[:, None, :] + np.sin(ang)[None, :, None] * binorm
    verts = (loop[:, None, :] + r * ring).reshape(-1, 3)

    i = np.arange(k)[:, None]
    j = np.arange(segments)[None, :]
    a = (i * segments + j).ravel()
    b = (((i + 1) % k) * segments + j).ravel()
    c = (((i + 1) % k) * segments + (j + 1) % segments).ravel()
    d = (i * segments + (j + 1) % segments).ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int64)
    if _signed_volume(verts, faces) < 0:
        faces = faces[:, ::-1].copy()
    return verts, faces


def slice_glyph(m: Mannequin, anchor: Anchor, offset_mm: float = 1.0, tube_diameter_mm: float = 5.0):
    """One ring around the body at the anchor's axis point."""
    loop = cross_section_loop(m, anchor.axis_point, anchor.axis_dir, offset_mm)
    return ring_tube(loop, tube_diameter_mm)


def _box(p0: np.ndarray, p1: np.ndarray, e1: np.ndarray, e2: np.ndarray, half: float):
    """Closed box along p0 -> p1 with square cross-section of side 2*half spanned by e1, e2."""
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    verts = np.array([p + s1 * half * e1 + s2 * half * e2 for p in (p0, p1) for s1, s2 in corners])
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    faces = np.array([t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))], dtype=np.int64)
    if _signed_volume(verts, faces) < 0:
        faces = faces[:, ::-1].copy()
    return verts, faces


def _lateral_reach(m: Mannequin, axis_point, axis_dir, lateral, extent_mm: float) -> float:
    """Largest distance from the axis to the surface along ``lateral`` over stations on the span."""
    n = max(2, int(np.ceil(abs(extent_mm) / 10.0)) + 1)
    base = axis_point + np.linspace(0.0, extent_mm, n)[:, None] * axis_dir
    step = _STEP_MM
    t = np.arange(0.0, _MAX_REACH_MM, step)
    pts = base[:, None, :] + t[None, :, None] * lateral
    f = _sample(m.field, m.world_to_index(pts.reshape(-1, 3)).T).reshape(n, len(t))
    outside = f < _LEVEL
    first = np.where(outside.any(axis=1), outside.argmax(axis=1), len(t) - 1)
    return float(t[first].max())


def coverage_glyph(
    m: Mannequin,
    anchor: Anchor,
    extent_mm: float,
    offset_mm: float = 1.0,
    tube_diameter_mm: float = 5.0,
    bar_mm: float = 4.0,
):
    """Rings at the axis point and ``extent_mm`` along the axis, joined by a bar on the lateral side."""
    axis_point = np.asarray(anchor.axis_point, float)
    axis_dir = np.asarray(anchor.axis_dir, float)
    far = axis_point + extent_mm * axis_dir
    if float(_sample(m.field, m.world_to_index(far).reshape(3, 1))[0]) < _LEVEL:
        raise PlacementError(f"coverage extent {extent_mm} mm ends outside the body at {np.round(far, 1)}")

    loops = [cross_section_loop(m, p, axis_dir, offset_mm) for p in (axis_point, far)]
    parts = [ring_tube(loop, tube_diameter_mm) for loop in loops]

    lateral = _perp_unit(np.array([-1.0 if anchor.side == "right" else 1.0, 0.0, 0.0]), axis_dir)
    reach = _lateral_reach(m, axis_point, axis_dir, lateral, extent_mm)
    p0 = axis_point + (reach + _BAR_GAP_MM + bar_mm / 2.0) * lateral
    third = np.cross(axis_dir, lateral)
    third = third / np.linalg.norm(third)
    p1 = p0 + extent_mm * axis_dir
    parts.append(_box(p0, p1, lateral, third, bar_mm / 2.0))
    # Short radial stubs join each ring's lateral extreme to the bar.
    for loop, base in zip(loops, (axis_point, far)):
        edge = loop[int(np.argmax((loop - base) @ lateral))]
        bar_pt = base + (reach + _BAR_GAP_MM + bar_mm / 2.0) * lateral
        parts.append(_box(edge, bar_pt, axis_dir, third, bar_mm / 2.0))

    offs = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    verts = np.concatenate([v for v, _ in parts])
    faces = np.concatenate([f + o for (_, f), o in zip(parts, offs)])
    return verts, faces
