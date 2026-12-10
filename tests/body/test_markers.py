import numpy as np
import pytest
from scipy import ndimage as ndi

from mudm_tools.body.mannequin import Mannequin, build_mannequin
from mudm_tools.body.markers import Anchor, PlacementError, PlacementRule, resolve

VOXEL = 8.0


@pytest.fixture(scope="module")
def m() -> Mannequin:
    return build_mannequin(voxel_mm=VOXEL)


def _field_at(m: Mannequin, p) -> float:
    idx = m.world_to_index(p).reshape(3, 1)
    return float(ndi.map_coordinates(m.field, idx, order=1)[0])


def _rule(**kw) -> PlacementRule:
    base = dict(region_type="thigh", landmark="hip", axial_offset_mm=120.0,
                azimuth_deg=270.0, side="both")
    base.update(kw)
    return PlacementRule(**base)


def test_anchor_on_blurred_surface(m):
    for a in resolve(m, _rule()):
        assert isinstance(a, Anchor)
        assert _field_at(m, a.position) == pytest.approx(0.5, abs=0.02)


def test_normal_points_outward(m):
    for rule in (_rule(), _rule(azimuth_deg=0.0), _rule(azimuth_deg=90.0)):
        for a in resolve(m, rule):
            assert np.linalg.norm(a.normal) == pytest.approx(1.0)
            assert a.normal @ (a.position - a.axis_point) > 0


def test_both_sides_mirror(m):
    left, right = resolve(m, _rule())
    assert (left.side, right.side) == ("left", "right")
    assert (left.region_id, right.region_id) == ("thigh_left", "thigh_right")
    assert left.position[0] > 0 > right.position[0]
    assert abs(left.position[0] + right.position[0]) < 8
    assert abs(left.position[1] - right.position[1]) < 8
    assert abs(left.position[2] - right.position[2]) < 8


def test_one_side_is_left(m):
    (a,) = resolve(m, _rule(side="one_side_per_subject"))
    assert a.side == "left" and a.position[0] > 0


def test_midline_anterior(m):
    (a,) = resolve(m, PlacementRule("abdomen", "costal_margin", 60.0, 0.0, "midline"))
    assert a.side == "midline" and a.region_id == "abdomen"
    assert a.position[1] < 0


def test_inputs_not_mutated(m):
    before = {k: v.copy() for k, v in m.landmarks.items()}
    seg = {k: (s.start.copy(), s.end.copy()) for k, s in m.segments.items()}
    a, _ = resolve(m, _rule())
    a.axis_point += 1.0
    a.axis_dir += 1.0
    for k, v in before.items():
        assert np.array_equal(m.landmarks[k], v)
    for k, (s0, s1) in seg.items():
        assert np.array_equal(m.segments[k].start, s0) and np.array_equal(m.segments[k].end, s1)


def test_wrong_region_raises(m):
    with pytest.raises(PlacementError, match="forearm"):
        resolve(m, _rule(region_type="forearm", landmark="knee", axial_offset_mm=0.0))


def test_offset_past_segment_raises(m):
    rule = PlacementRule("lower_leg", "knee", 2000.0, 0.0, "both")
    with pytest.raises(PlacementError, match="lower_leg"):
        resolve(m, rule)


def test_unknown_landmark_and_bad_side_raise(m):
    with pytest.raises(PlacementError, match="nowhere"):
        resolve(m, _rule(landmark="nowhere"))
    with pytest.raises(PlacementError, match="no .left. segment"):
        resolve(m, _rule(region_type="abdomen", landmark="costal_margin", side="both"))
    with pytest.raises(PlacementError, match="side"):
        resolve(m, _rule(side="sideways"))
