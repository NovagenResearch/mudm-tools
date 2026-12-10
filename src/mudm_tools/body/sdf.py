"""Signed-distance primitives for the procedural body model.

All functions take points ``p`` of shape (N, 3) and return distances of shape
(N,), negative inside. Units are whatever the caller uses (mm in this package).
"""

from __future__ import annotations

import numpy as np


def tapered_capsule(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    r_a: float,
    r_b: float,
    ellipticity: float = 1.0,
    minor_dir: np.ndarray | None = None,
) -> np.ndarray:
    """Round cone from ``a`` (radius ``r_a``) to ``b`` (radius ``r_b``).

    With ``ellipticity != 1`` the cross-section is squeezed: coordinates along
    ``minor_dir`` are divided by ``ellipticity`` before evaluation, so the minor
    radius is ``ellipticity`` times the major one. Distances away from the zero
    level are then approximate, which is fine for surface extraction.
    """
    p = np.asarray(p, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if ellipticity != 1.0:
        if minor_dir is None:
            raise ValueError("minor_dir is required when ellipticity != 1")
        if ellipticity <= 0:
            raise ValueError("ellipticity must be > 0")
        m = np.asarray(minor_dir, dtype=float)
        m = m / np.linalg.norm(m)
        rel = p - a
        along = rel @ m
        p = a + rel + np.outer(along * (1.0 / ellipticity - 1.0), m)

    ba = b - a
    l2 = float(ba @ ba)
    rr = float(r_a - r_b)
    a2 = l2 - rr * rr
    if l2 <= 0 or a2 <= 0:
        raise ValueError("capsule ends must be distinct and one end must not swallow the other")
    il2 = 1.0 / l2

    pa = p - a
    y = pa @ ba
    z = y - l2
    w = pa * l2 - np.outer(y, ba)
    x2 = np.einsum("ij,ij->i", w, w)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2

    cap_b = np.sign(z) * a2 * z2 > k
    cap_a = ~cap_b & (np.sign(y) * a2 * y2 < k)
    d_b = np.sqrt(x2 + z2) * il2 - r_b
    d_a = np.sqrt(x2 + y2) * il2 - r_a
    d_side = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r_a
    return np.where(cap_b, d_b, np.where(cap_a, d_a, d_side))


def ellipsoid(p: np.ndarray, center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Approximate ellipsoid SDF (exact zero level, first-order distance)."""
    q = (np.asarray(p, dtype=float) - np.asarray(center, dtype=float)) / np.asarray(radii, dtype=float)
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / np.asarray(radii, dtype=float), axis=1)
    safe = np.where(k1 == 0, 1.0, k1)
    d = k0 * (k0 - 1.0) / safe
    # at the exact centre the gradient is undefined; use the smallest radius
    return np.where(k1 == 0, -float(np.min(radii)), d)


def smooth_union(d1: np.ndarray, d2: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum; equals ``min`` where ``|d1 - d2| >= k``."""
    d1 = np.asarray(d1, dtype=float)
    d2 = np.asarray(d2, dtype=float)
    if k <= 0:
        return np.minimum(d1, d2)
    h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h)
