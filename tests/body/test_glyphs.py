from collections import Counter

import numpy as np
import pytest

pytest.importorskip("skimage")

from mudm_tools.body.glyphs import (  # noqa: E402
    coverage_glyph,
    cross_section_loop,
    point_glyph,
    slice_glyph,
)
from mudm_tools.body.mannequin import Mannequin, build_mannequin  # noqa: E402
from mudm_tools.body.markers import PlacementError, PlacementRule, _sample, resolve  # noqa: E402


@pytest.fixture(scope="module")
def m() -> Mannequin:
    return build_mannequin(voxel_mm=8.0)


def _rule(**kw) -> PlacementRule:
    base = dict(region_type="lower_leg", landmark="knee", axial_offset_mm=100.0, azimuth_deg=0.0, side="both")
    base.update(kw)
    return PlacementRule(**base)


def _field(m, pts):
    return _sample(m.field, m.world_to_index(np.atleast_2d(pts)).T)


def _assert_watertight(verts, faces):
    assert verts.shape[1] == 3 and faces.shape[1] == 3
    assert faces.min() >= 0 and faces.max() < len(verts)
    edges = Counter()
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edges[frozenset((int(a), int(b)))] += 1
    assert set(edges.values()) == {2}


def test_all_glyphs_watertight(m):
    for a in resolve(m, _rule()):
        _assert_watertight(*point_glyph(a))
        _assert_watertight(*slice_glyph(m, a))
        _assert_watertight(*coverage_glyph(m, a, extent_mm=100.0))


def test_ring_hugs_surface(m):
    for a in resolve(m, _rule()):
        loop = cross_section_loop(m, a.axis_point, a.axis_dir)
        assert np.all(_field(m, loop) < 0.5)
        # a leg cross-section is convex: the radial direction from the centroid is the outward normal
        d = loop - loop.mean(axis=0)
        d -= np.outer(d @ a.axis_dir, a.axis_dir)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        assert np.all(_field(m, loop - 2.0 * d) >= 0.5)


def test_left_ring_only_left_leg(m):
    left = resolve(m, _rule())[0]
    loop = cross_section_loop(m, left.axis_point, left.axis_dir)
    assert np.all(loop[:, 0] > 0)


def test_point_glyph_radius(m):
    a = resolve(m, _rule())[0]
    verts, _ = point_glyph(a)
    r = np.linalg.norm(verts - verts.mean(axis=0), axis=1)
    assert np.all(np.abs(r - 12.0) <= 0.5)


def test_coverage_extent_outside_body_raises(m):
    a = resolve(m, _rule())[0]
    with pytest.raises(PlacementError, match="5000"):
        coverage_glyph(m, a, extent_mm=5000.0)


def _split_coverage(m, a, extent):
    verts, faces = coverage_glyph(m, a, extent_mm=extent)
    n_ring = [len(cross_section_loop(m, p, a.axis_dir)) * 8 for p in (a.axis_point, a.axis_point + extent * a.axis_dir)]
    return verts, faces, n_ring


@pytest.mark.parametrize("extent", [60.0, 150.0])
def test_bar_clear_of_body_along_span(m, extent):
    for a in resolve(m, _rule()):
        verts, _, n = _split_coverage(m, a, extent)
        n = sum(n)
        bar = verts[n : n + 8]
        c0, c1 = bar[:4].mean(axis=0), bar[4:].mean(axis=0)
        line = c0 + np.linspace(0, 1, 60)[:, None] * (c1 - c0)
        assert np.all(_field(m, line) < 0.3)


def test_stubs_join_rings_and_bar(m):
    for a in resolve(m, _rule()):
        verts, _, n = _split_coverage(m, a, 100.0)
        n = sum(n)
        bar = verts[n : n + 8]
        bar_c = [bar[:4].mean(axis=0), bar[4:].mean(axis=0)]
        far = a.axis_point + 100.0 * a.axis_dir
        for k, (stub0, base) in enumerate(zip((n + 8, n + 16), (a.axis_point, far))):
            stub = verts[stub0 : stub0 + 8]
            start, end = stub[:4].mean(axis=0), stub[4:].mean(axis=0)
            loop = cross_section_loop(m, base, a.axis_dir)
            assert np.linalg.norm(loop - start, axis=1).min() <= 0.5
            assert np.linalg.norm(end - bar_c[k]) <= 0.5


@pytest.mark.parametrize("scale", [1.0, 1.1])
def test_chest_slice_resolves(scale):
    from mudm_tools.body.params import ANSUR2_FEMALE_MEAN as P

    v = P.values_mm
    mm = build_mannequin(
        P.with_overrides(chest_breadth=v["chest_breadth"] * scale, hip_breadth=v["hip_breadth"] * scale),
        voxel_mm=8.0,
    )
    for region, lm, off in (("chest", "neck_base", 160.0), ("chest", "neck_base", 200.0), ("pelvis", "iliocristale", 90.0)):
        a = resolve(mm, PlacementRule(region, lm, off, 0.0, "midline"))[0]
        loop = cross_section_loop(mm, a.axis_point, a.axis_dir)
        assert np.all(_field(mm, loop) < 0.5)
        _assert_watertight(*slice_glyph(mm, a))


def test_slice_merging_with_arms_raises_clearly(m):
    # at shoulder height the trunk section is fused with the arms: say so instead of "not closed"
    a = resolve(m, PlacementRule("chest", "neck_base", 80.0, 0.0, "midline"))[0]
    with pytest.raises(PlacementError, match="merges with another region"):
        cross_section_loop(m, a.axis_point, a.axis_dir)
