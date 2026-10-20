import numpy as np

from mudm_tools.body.sdf import ellipsoid, smooth_union, tapered_capsule


def _p(*pts):
    return np.array(pts, dtype=float)


def test_capsule_values():
    a, b = np.array([0, 0, 0.0]), np.array([0, 0, 100.0])
    d = tapered_capsule(_p((0, 0, 50), (15, 0, 50), (0, 0, 115)), a, b, 10.0, 10.0)
    np.testing.assert_allclose(d, [-10, 5, 5], atol=1e-9)


def test_tapered_capsule_radii_at_ends():
    a, b = np.array([0, 0, 0.0]), np.array([0, 0, 100.0])
    d = tapered_capsule(_p((0, 0, -20), (0, 0, 120)), a, b, 10.0, 5.0)
    np.testing.assert_allclose(d, [10, 15], atol=1e-6)


def test_ellipticity_scales_minor_axis():
    a, b = np.array([0, 0, 0.0]), np.array([0, 0, 100.0])
    d = tapered_capsule(_p((0, 3, 50), (0, 20, 50)), a, b, 10.0, 10.0,
                        ellipticity=0.5, minor_dir=np.array([0, 1.0, 0]))
    assert d[0] < 0 < d[1]
    # zero level lies at the half radius along the minor direction
    z = tapered_capsule(_p((0, 5, 50)), a, b, 10.0, 10.0,
                        ellipticity=0.5, minor_dir=np.array([0, 1.0, 0]))
    assert abs(z[0]) < 1e-6


def test_ellipsoid_sphere():
    d = ellipsoid(_p((15, 0, 0), (0, 0, 0)), np.zeros(3), (10, 10, 10))
    np.testing.assert_allclose(d, [5, -10], atol=1e-6)


def test_ellipsoid_zero_level():
    d = ellipsoid(_p((20, 0, 0), (0, 10, 0), (0, 0, 5)), np.zeros(3), (20, 10, 5))
    np.testing.assert_allclose(d, 0.0, atol=1e-9)


def test_smooth_union():
    rng = np.random.default_rng(0)
    d1, d2 = rng.uniform(-5, 5, 200), rng.uniform(-5, 5, 200)
    u = smooth_union(d1, d2, 2.0)
    assert np.all(u <= np.minimum(d1, d2) + 1e-12)
    far = np.abs(d1 - d2) >= 2.0
    np.testing.assert_allclose(u[far], np.minimum(d1, d2)[far])
