import numpy as np
import pytest
from scipy import ndimage as ndi

from mudm_tools.body.mannequin import REGIONS, Mannequin, build_mannequin, default_smooth_sigma
from mudm_tools.body.params import ANSUR2_FEMALE_MEAN

P = ANSUR2_FEMALE_MEAN.values_mm
VOXEL = 8.0
CROSS = ndi.generate_binary_structure(3, 1)  # 6-connectivity

ORDER = [
    "head", "neck", "chest", "abdomen", "pelvis",
    "upper_arm_left", "upper_arm_right", "forearm_left", "forearm_right",
    "hand_left", "hand_right", "thigh_left", "thigh_right",
    "lower_leg_left", "lower_leg_right", "foot_left", "foot_right",
]


@pytest.fixture(scope="module")
def m() -> Mannequin:
    return build_mannequin(voxel_mm=VOXEL)


def test_default_blur_is_8_mm(m):
    # 2.0 voxels at the default 4 mm (removes terracing rings), 1.0 voxel at 8 mm (keeps thin parts)
    assert default_smooth_sigma(4.0) == 2.0
    assert default_smooth_sigma(8.0) == 1.0
    assert m.smooth_sigma == 1.0
    assert build_mannequin(voxel_mm=VOXEL, smooth_sigma=1.5).smooth_sigma == 1.5


def _z_centres(m: Mannequin) -> np.ndarray:
    return m.origin_mm[2] + np.arange(m.labels.shape[0]) * m.spacing_mm[0]


def _x_centres(m: Mannequin) -> np.ndarray:
    return m.origin_mm[0] + np.arange(m.labels.shape[2]) * m.spacing_mm[2]


def _grown(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_dilation(mask, structure=CROSS)


def test_region_table():
    assert [r.region_id for r in REGIONS] == ORDER
    assert [r.label for r in REGIONS] == list(range(1, 18))
    by_id = {r.region_id: r for r in REGIONS}
    assert by_id["thigh_left"].display_name == "Thigh (left)"
    assert by_id["upper_arm_right"].display_name == "Upper arm (right)"
    assert by_id["lower_leg_left"].display_name == "Lower leg (left)"
    assert by_id["pelvis"].display_name == "Pelvis"
    assert by_id["thigh_right"].uberon == "UBERON:0000376"
    assert by_id["head"].uberon == "UBERON:0000033"
    assert by_id["foot_left"].laterality == "left"
    assert by_id["abdomen"].laterality == "midline"
    assert by_id["forearm_right"].region_type == "forearm"


def test_landmarks_and_segments(m):
    shared = ["stature", "skull_base", "neck_base", "costal_margin", "iliocristale", "crotch"]
    paired = ["shoulder", "elbow", "wrist", "hip", "trochanterion", "knee", "ankle"]
    expected = set(shared) | {f"{n}_{s}" for n in paired for s in ("left", "right")}
    assert set(m.landmarks) == expected
    for name in paired:
        left, right = m.landmarks[f"{name}_left"], m.landmarks[f"{name}_right"]
        assert left[0] > 0 > right[0]
        np.testing.assert_allclose(left * [-1, 1, 1], right)
    assert len(m.segments) == 17
    for r in REGIONS:
        seg = m.segments[(r.region_type, r.laterality)]
        assert seg.region_type == r.region_type and seg.side == r.laterality
    # start is the upper (proximal) cut, end the lower (distal) one
    keys = [("head", "midline"), ("chest", "midline"), ("pelvis", "midline"), ("thigh", "left")]
    for key in keys:
        assert m.segments[key].start[2] > m.segments[key].end[2]
    np.testing.assert_allclose(m.segments[("thigh", "left")].start, m.landmarks["hip_left"])
    np.testing.assert_allclose(m.segments[("forearm", "right")].end, m.landmarks["wrist_right"])


def test_seventeen_labels_each_one_piece(m):
    assert m.labels.dtype == np.uint8
    assert set(np.unique(m.labels)) - {0} == set(range(1, 18))
    for k in range(1, 18):
        _, n = ndi.label(m.labels == k)
        assert n == 1, f"{REGIONS[k - 1].region_id}: {n} pieces"


def test_heights_within_one_voxel(m):
    z = _z_centres(m)
    head_z = z[np.nonzero(m.labels == 1)[0]]
    assert abs(head_z.max() - P["stature"]) <= VOXEL
    mid = np.abs(_x_centres(m)) < VOXEL  # the column(s) at x ≈ 0
    pelvis_z = z[np.nonzero(m.labels[:, :, mid] == 5)[0]]
    assert abs(pelvis_z.min() - P["crotch_height"]) <= VOXEL
    assert m.landmarks["knee_left"][2] == pytest.approx(P["tibiale_height"])


def test_left_right_mirror(m):
    nx = m.labels.shape[2]
    assert m.origin_mm[0] == pytest.approx(-(nx - 1) / 2 * m.spacing_mm[2])  # symmetric grid
    swap = np.arange(256, dtype=np.uint8)
    for left in range(6, 18, 2):
        swap[left], swap[left + 1] = left + 1, left
    mirrored = swap[m.labels[:, :, ::-1]]
    body = (m.labels > 0) | (mirrored > 0)
    assert np.mean(mirrored[body] == m.labels[body]) >= 0.99


def test_inner_thighs_apart(m):
    assert not np.any(_grown(m.labels == 12) & (m.labels == 13))
    # a real gap: nothing of the body in the mid-sagittal column(s) below the crotch
    z = _z_centres(m)
    mid = np.abs(_x_centres(m)) < VOXEL
    below = z < P["crotch_height"] - VOXEL
    assert not np.any(m.labels[below][:, :, mid] > 0)


def test_arms_apart_from_trunk(m):
    below = _z_centres(m) < P["axilla_height"] - 40
    arm = np.isin(m.labels, (6, 7)) & below[:, None, None]
    assert arm.any()
    assert not np.any(_grown(arm) & np.isin(m.labels, (3, 4)))


def test_no_unlabelled_voxel_inside(m):
    zyx = np.indices(m.labels.shape).reshape(3, -1).T
    inside = (m.sdf(m.index_to_world(zyx)) < 0).reshape(m.labels.shape)
    assert inside.any()
    assert np.array_equal(inside, m.labels > 0)


def test_index_world_round_trip(m):
    zyx = np.array([[0, 0, 0], [3, 5, 7], [10, 2, 1]], dtype=float)
    np.testing.assert_allclose(m.world_to_index(m.index_to_world(zyx)), zyx)
    np.testing.assert_allclose(m.index_to_world(np.zeros(3)), m.origin_mm)


def test_region_at(m):
    seg = m.segments[("thigh", "left")]
    region = m.region_at((seg.start + seg.end) / 2)
    assert region is not None and region.region_id == "thigh_left"
    assert m.region_at(np.array([0.0, 0.0, P["stature"] + 500])) is None
    below_costal = m.landmarks["costal_margin"] - [0.0, 0.0, 2 * VOXEL]
    assert m.region_at(below_costal).region_id == "abdomen"
    above_costal = m.landmarks["costal_margin"] + [0.0, 0.0, 2 * VOXEL]
    assert m.region_at(above_costal).region_id == "chest"


def test_field_is_blurred_indicator(m):
    assert m.field.dtype == np.float32 and m.field.shape == m.labels.shape
    expected = ndi.gaussian_filter((m.labels > 0).astype(np.float32), m.smooth_sigma)
    np.testing.assert_allclose(m.field, expected, atol=1e-6)


def check_segment_axes(m: Mannequin) -> None:
    """Every segment axis runs inside the body and inside its own region (fractions 0.1-0.9);
    the field there is above the 0.5 level that marker rays start from."""
    vox = m.spacing_mm[0]
    for (region_type, side), seg in m.segments.items():
        expected = region_type if side == "midline" else f"{region_type}_{side}"
        for f in np.linspace(0.1, 0.9, 9):
            p = seg.start + f * (seg.end - seg.start)
            d = float(m.sdf(p)[0])
            assert d < -vox / 2, f"{expected} at {f:.1f}: sdf {d:.1f}"
            field = ndi.map_coordinates(m.field, m.world_to_index(p)[:, None], order=1)[0]
            assert field > 0.5, f"{expected} at {f:.1f}: field {field:.2f}"
            region = m.region_at(p)
            found = region.region_id if region else None
            assert found == expected, f"{expected} at {f:.1f}: region {found}"


def test_segment_axes_run_inside_their_region(m):
    check_segment_axes(m)


def test_landmark_mutation_does_not_change_sdf():
    mm = build_mannequin(voxel_mm=VOXEL)
    pt = np.array([[100.0, 0.0, 900.0]])
    before = mm.sdf(pt).copy()
    for arr in mm.landmarks.values():
        arr += 500.0
    assert np.array_equal(mm.sdf(pt), before)
