"""Procedural stylised mannequin: a labelled voxel volume with landmarks, segment axes and field.

The body is a generic adult dress form in an A-pose: a featureless ellipsoid head, a trunk lofted
through hip, waist and chest ellipses, tapered elliptical capsules for the limbs, mitten-paddle
hands and wedge feet, joined by a smooth union (``blend_mm``). Seventeen regions (``REGIONS``) are
cut by planes at anatomical places, never by the nearest shape.

Frame: mm; +x is the subject's left, +y posterior, +z superior; the origin is on the floor in the
mid-sagittal plane. Volumes are indexed (z, y, x); points, landmarks and segment ends are (x, y, z).

Derived positions (joint centres, cut heights, section shapes) are the named ratios below, each with
its source or assumption. They give a stylised figure, not anatomical measurements.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dc_field

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from .params import ANSUR2_FEMALE_MEAN, ParameterSet
from .sdf import ellipsoid, smooth_union, tapered_capsule

# --- Head and neck -------------------------------------------------------------
HEAD_HEIGHT_FRAC = 0.130  # vertex to chin, of stature (Drillis & Contini chin at 0.870 H; Winter)
NECK_BASE_ABOVE_ACROMION_FRAC = 0.0135  # of stature; assumption: the neck meets the trunk a little
#   above the acromion, between suprasternale (front) and cervicale (back)
# The skull base is not a ratio: it is the height where the neck cylinder meets the head ellipsoid.

# --- Shoulders and arms --------------------------------------------------------
SHOULDER_DROP_FRAC = 0.025  # shoulder joint centre below acromion height, of stature; approximate
SHOULDER_X_FRAC = 0.48  # shoulder joint |x| / biacromial breadth (acromion tip at 0.5); approximate
ELBOW_TO_BICEPS = 0.85  # elbow radius / biceps radius; approximate proportion
FOREARM_ELLIPTICITY = 0.8  # forearm thickness / width (palms face the body); approximate proportion
HAND_THICKNESS_FRAC = 0.38  # mitten thickness / hand breadth; approximate proportion
HAND_TIP_FRAC = 0.8  # mitten radius at the fingertips / at the knuckles; stylised

# --- Trunk ---------------------------------------------------------------------
COSTAL_MARGIN_FRAC = 0.40  # lower costal margin: this fraction of the iliac-crest-to-axilla height
#   above the crest; assumption from typical adult proportions
# The waist section sits midway between iliac crest and costal margin, the chest (bust) section
# midway between costal margin and axilla.
CROTCH_SECTION = (0.92, 0.75)  # trunk section at the crotch / hip section (breadth, depth)
PELVIS_BACK_SHIFT_FRAC = 0.06  # hip and crotch sections moved posterior by this fraction of buttock
#   depth, so the seat sits behind the thighs and the front meets them flush; stylised
AXILLA_SECTION = (1.0, 0.92)  # trunk section at the axilla / chest section (breadth, depth)
DOME_TOP_ABOVE_NECK_BASE_FRAC = 0.015  # top of the trunk's upper dome above the neck base, of H
TRUNK_RIM_ROUND_MM = 30.0  # rounding of the trunk's bottom rim (the crotch itself stays flat)

# --- Hips and legs -------------------------------------------------------------
HIP_JOINT_X_FRAC = 0.29  # hip joint centre |x| / hip breadth (centres ~180 mm apart); assumption
# The hip joint centre is at trochanterion height (surface anatomy: the tip of the greater
# trochanter is level with the centre of the femoral head), so ``trochanterion_*`` and ``hip_*``
# coincide with these ratios.
HIP_CREASE_RISE_FRAC = 0.02  # lateral end of the hip crease above trochanterion, of stature
THIGH_ELLIPTICITY = 0.8  # thigh width / depth; stylised so the inner thighs stay apart
KNEE_TO_CALF = 0.92  # knee radius / calf radius; approximate proportion
CALF_LEVEL_FRAC = 0.30  # greatest calf girth, fraction of the knee-to-ankle length below the knee

# --- Feet ----------------------------------------------------------------------
HEEL_BEHIND_ANKLE_FRAC = 0.22  # heel back behind the ankle centre, of foot length; approximate
FOOT_BREADTH_FRAC = 0.38  # forefoot breadth / foot length; approximate proportion
HEEL_BREADTH_FRAC = 0.26  # heel breadth / foot length; approximate proportion
INSTEP_CLEARANCE_FRAC = 0.5  # wedge top above the ankle centre, in ankle radii, so the ankle-to-toe
#   axis runs inside the foot; stylised
TOE_HEIGHT_FRAC = 0.09  # wedge height at the toe tip / foot length; stylised
FOOT_EDGE_ROUND_MM = 10.0  # rounding of the wedge's upper edges; stylised

_PAD_VOXELS = 3  # empty voxels kept around the body on every side
_CHUNK_POINTS = 1 << 20  # points per z-slab evaluation (bounds peak memory)

# --- Regions -------------------------------------------------------------------
_REGION_TYPES = {  # region_type: (UBERON CURIE, display name)
    "head": ("UBERON:0000033", "Head"),
    "neck": ("UBERON:0000974", "Neck"),
    "chest": ("UBERON:0000915", "Chest"),
    "abdomen": ("UBERON:0000916", "Abdomen"),
    "pelvis": ("UBERON:0002355", "Pelvis"),
    "upper_arm": ("UBERON:0003822", "Upper arm"),
    "forearm": ("UBERON:0002386", "Forearm"),
    "hand": ("UBERON:0002398", "Hand"),
    "thigh": ("UBERON:0000376", "Thigh"),
    "lower_leg": ("UBERON:0003823", "Lower leg"),
    "foot": ("UBERON:0002387", "Foot"),
}
_MIDLINE_TYPES = ("head", "neck", "chest", "abdomen", "pelvis")
_PAIRED_TYPES = ("upper_arm", "forearm", "hand", "thigh", "lower_leg", "foot")
_SIDES = (("left", 1.0), ("right", -1.0))


@dataclass(frozen=True)
class Region:
    label: int
    region_id: str
    region_type: str
    laterality: str  # "left", "right" or "midline"
    uberon: str  # CURIE
    display_name: str


def _make_regions() -> tuple[Region, ...]:
    out: list[Region] = []
    for t in _MIDLINE_TYPES:
        uberon, name = _REGION_TYPES[t]
        out.append(Region(len(out) + 1, t, t, "midline", uberon, name))
    for t in _PAIRED_TYPES:
        uberon, name = _REGION_TYPES[t]
        for side, _ in _SIDES:
            out.append(Region(len(out) + 1, f"{t}_{side}", t, side, uberon, f"{name} ({side})"))
    return tuple(out)


REGIONS: tuple[Region, ...] = _make_regions()
_LABEL = {(r.region_type, r.laterality): r.label for r in REGIONS}


@dataclass(eq=False)
class Segment:
    """Axis of one region: ``start`` is the upper or proximal cut, ``end`` the lower or distal."""

    region_type: str
    side: str  # "left", "right" or "midline"
    start: np.ndarray
    end: np.ndarray


@dataclass(frozen=True, eq=False)
class _Part:
    """One shape primitive: a vectorised SDF over (N, 3) points and a conservative bounding box."""

    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    lo: np.ndarray
    hi: np.ndarray


# A group is one midline part or a (left, right) pair; pairs are blended first so the union is
# exactly mirror-symmetric whatever the order of the smooth unions.
_Group = tuple[_Part, ...]


def _union(groups: tuple[_Group, ...], p: np.ndarray, k: float) -> np.ndarray:
    d = None
    for group in groups:
        dg = group[0].fn(p)
        for part in group[1:]:
            dg = smooth_union(dg, part.fn(p), k)
        d = dg if d is None else smooth_union(d, dg, k)
    return d


@dataclass(eq=False)
class Mannequin:
    """The labelled volume and its geometry, as built by ``build_mannequin``.

    Landmarks and segment ends are (x, y, z) mm; paired landmarks carry ``_left``/``_right``.
    Segments are keyed by (region_type, side). ``parts`` holds the shape primitives behind ``sdf``.
    """

    labels: np.ndarray  # uint8, (z, y, x); 0 outside, else ``Region.label``
    spacing_mm: tuple[float, float, float]  # (z, y, x)
    origin_mm: np.ndarray  # (x, y, z) of voxel (0, 0, 0)
    field: np.ndarray  # float32 blurred whole-body indicator, (z, y, x)
    smooth_sigma: float
    landmarks: dict[str, np.ndarray]
    segments: dict[tuple[str, str], Segment]
    params: ParameterSet
    blend_mm: float = 20.0
    parts: tuple[_Group, ...] = dc_field(default=(), repr=False)

    @property
    def _spacing_xyz(self) -> np.ndarray:
        return np.asarray(self.spacing_mm[::-1], dtype=float)

    def world_to_index(self, xyz) -> np.ndarray:
        """(..., 3) world (x, y, z) mm -> continuous (z, y, x) voxel indices."""
        xyz = np.asarray(xyz, dtype=float)
        return ((xyz - self.origin_mm) / self._spacing_xyz)[..., ::-1]

    def index_to_world(self, zyx) -> np.ndarray:
        """(..., 3) (z, y, x) voxel indices -> world (x, y, z) mm."""
        zyx = np.asarray(zyx, dtype=float)
        return self.origin_mm + zyx[..., ::-1] * self._spacing_xyz

    def region_at(self, xyz) -> Region | None:
        """Region of the voxel nearest to one world point, or None outside the body or grid."""
        idx = np.rint(self.world_to_index(np.asarray(xyz, dtype=float).reshape(3))).astype(int)
        if np.any(idx < 0) or np.any(idx >= self.labels.shape):
            return None
        label = int(self.labels[tuple(idx)])
        return REGIONS[label - 1] if label else None

    def sdf(self, xyz) -> np.ndarray:
        """Signed distance (mm, negative inside) of the smooth union at (N, 3) world points."""
        return _union(self.parts, np.asarray(xyz, dtype=float).reshape(-1, 3), self.blend_mm)


# --- Geometry helpers ------------------------------------------------------------


def _ellipse_major(circumference: float, ellipticity: float) -> float:
    """Major semi-axis of an ellipse with this perimeter and minor/major ratio (Ramanujan II)."""
    h = ((1.0 - ellipticity) / (1.0 + ellipticity)) ** 2
    ramanujan = 1.0 + 3 * h / (10 + math.sqrt(4 - 3 * h))
    return circumference / (math.pi * (1.0 + ellipticity) * ramanujan)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _perp(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """``v`` made perpendicular to ``axis`` and normalised."""
    u = _unit(axis)
    return _unit(v - (v @ u) * u)


def _on_axis(top: np.ndarray, bottom: np.ndarray, z: float) -> np.ndarray:
    """The point at height ``z`` on the line through ``top`` and ``bottom``."""
    point = top + (bottom - top) * (top[2] - z) / (top[2] - bottom[2])
    point[2] = z
    return point


def _smax(d1: np.ndarray, d2: np.ndarray, k: float) -> np.ndarray:
    return -smooth_union(-d1, -d2, k)


def _capsule(name, a, b, r_a, r_b, ellipticity=1.0, minor_dir=None) -> _Part:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    r = max(r_a, r_b)

    def fn(p):
        return tapered_capsule(p, a, b, r_a, r_b, ellipticity, minor_dir)

    return _Part(name, fn, np.minimum(a, b) - r, np.maximum(a, b) + r)


def _ellipsoid(name, center, radii) -> _Part:
    c, r = np.asarray(center, dtype=float), np.asarray(radii, dtype=float)

    def fn(p):
        return ellipsoid(p, c, r)

    return _Part(name, fn, c - r, c + r)


def _trunk(levels: np.ndarray, dome_top: float) -> _Part:
    """Ellipse sections through ``levels`` rows (z, half-breadth, half-depth, centre y), flat at the
    bottom, closed above the last level by a half-ellipsoid dome reaching ``dome_top``."""
    z_lv, a_lv, b_lv, y_lv = levels.T
    fa, fb, fy = (PchipInterpolator(z_lv, col) for col in (a_lv, b_lv, y_lv))
    z0, z4 = z_lv[0], z_lv[-1]
    dome_c = np.array([0.0, y_lv[-1], z4])
    dome_r = np.array([a_lv[-1], b_lv[-1], dome_top - z4])

    def fn(p):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        zc = np.clip(z, z0, z4)
        a, b = fa(zc), fb(zc)
        qx, qy = x / a, (y - fy(zc)) / b
        k0 = np.hypot(qx, qy)
        k1 = np.hypot(qx / a, qy / b)
        d_xy = np.where(k1 > 0, k0 * (k0 - 1.0) / np.where(k1 > 0, k1, 1.0), -np.minimum(a, b))
        d_low = _smax(d_xy, z0 - z, TRUNK_RIM_ROUND_MM)
        return np.where(z >= z4, ellipsoid(p, dome_c, dome_r), d_low)

    r = np.array([a_lv.max(), b_lv.max() + np.abs(y_lv).max()])
    return _Part("trunk", fn, np.array([-r[0], -r[1], z0]), np.array([r[0], r[1], dome_top]))


def _foot(name, ankle_x, length, h_instep) -> _Part:
    """Wedge: a heel-to-toe footprint (round cone in plan) between the floor and a top that slopes
    from ``h_instep`` above the ankle centre (y = 0) down to the toes and stays level behind the
    ankle. The toes point to -y (anterior)."""
    y_heel = HEEL_BEHIND_ANKLE_FRAC * length
    y_toe = y_heel - length
    r_heel, r_toe = HEEL_BREADTH_FRAC * length / 2, FOOT_BREADTH_FRAC * length / 2
    h_toe = TOE_HEIGHT_FRAC * length
    a = np.array([ankle_x, y_heel - r_heel, 0.0])
    b = np.array([ankle_x, y_toe + r_toe, 0.0])
    slope = (h_instep - h_toe) / -y_toe
    cos_t = 1.0 / math.hypot(1.0, slope)

    def fn(p):
        flat = p * [1.0, 1.0, 0.0]
        d_plan = tapered_capsule(flat, a, b, r_heel, r_toe)
        d_slope = (p[:, 2] - (h_toe + slope * (p[:, 1] - y_toe))) * cos_t
        d_top = _smax(d_slope, p[:, 2] - h_instep, FOOT_EDGE_ROUND_MM)
        return np.maximum(_smax(d_plan, d_top, FOOT_EDGE_ROUND_MM), -p[:, 2])

    return _Part(name, fn, np.array([ankle_x - r_toe, y_toe, 0.0]),
                 np.array([ankle_x + r_toe, y_heel, h_instep]))


# --- Layout: landmarks, segments, parts and cut planes ---------------------------


@dataclass(eq=False)
class _Cuts:
    """Cut planes of one side (normals point to the distal side)."""

    shoulder_pt: np.ndarray
    shoulder_n: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    arm_dir: np.ndarray
    crease_pt: np.ndarray
    crease_n: np.ndarray  # points up; "below the crease" is a negative distance
    knee: np.ndarray
    ankle: np.ndarray
    leg_dir: np.ndarray


@dataclass(eq=False)
class _Layout:
    landmarks: dict[str, np.ndarray]
    segments: dict[tuple[str, str], Segment]
    groups: tuple[_Group, ...]
    cuts: dict[str, _Cuts]
    z_cuts: tuple[float, float, float, float]  # iliocristale, costal margin, neck base, skull base


def _layout(v, arm_abduction_deg: float, stance_half_width_mm: float) -> _Layout:
    stature = v["stature"]
    two_pi = 2 * math.pi

    # Head and neck
    head_h = HEAD_HEIGHT_FRAC * stature
    head_r = np.array([v["head_breadth"] / 2, v["head_length"] / 2, head_h / 2])
    head_c = np.array([0.0, 0.0, stature - head_r[2]])
    r_neck = v["neck_circumference"] / two_pi
    z_neck_base = v["acromion_height"] + NECK_BASE_ABOVE_ACROMION_FRAC * stature
    meet = [head_c[2] - head_r[2] * math.sqrt(max(0.0, 1 - (r_neck / r) ** 2)) for r in head_r[:2]]
    z_skull_base = float(np.mean(meet))

    # Trunk levels
    crest, axilla, troch = v["iliocristale_height"], v["axilla_height"], v["trochanterion_height"]
    z_costal = crest + COSTAL_MARGIN_FRAC * (axilla - crest)
    hip = (v["hip_breadth"] / 2, v["buttock_depth"] / 2)
    chest = (v["chest_breadth"] / 2, v["chest_depth"] / 2)
    seat_y = PELVIS_BACK_SHIFT_FRAC * v["buttock_depth"]
    levels = np.array([  # z, half-breadth, half-depth, centre y
        (v["crotch_height"], hip[0] * CROTCH_SECTION[0], hip[1] * CROTCH_SECTION[1], seat_y),
        (troch, hip[0], hip[1], seat_y),
        ((crest + z_costal) / 2, v["waist_breadth"] / 2, v["waist_depth"] / 2, 0.0),
        ((z_costal + axilla) / 2, chest[0], chest[1], 0.0),
        (axilla, chest[0] * AXILLA_SECTION[0], chest[1] * AXILLA_SECTION[1], 0.0),
    ])
    dome_top = z_neck_base + DOME_TOP_ABOVE_NECK_BASE_FRAC * stature
    if not z_neck_base < z_skull_base < stature:
        raise ValueError(
            f"neck base ({z_neck_base:.1f}) must lie below the skull base ({z_skull_base:.1f}): "
            "check acromion_height, neck_circumference and the head measures"
        )

    landmarks: dict[str, np.ndarray] = {
        name: np.array([0.0, 0.0, z])
        for name, z in [
            ("stature", stature), ("skull_base", z_skull_base), ("neck_base", z_neck_base),
            ("costal_margin", z_costal), ("iliocristale", crest), ("crotch", v["crotch_height"]),
        ]
    }
    segments: dict[tuple[str, str], Segment] = {}
    chain = ["stature", "skull_base", "neck_base", "costal_margin", "iliocristale", "crotch"]
    for t, upper, lower in zip(_MIDLINE_TYPES, chain, chain[1:]):
        start, end = landmarks[upper].copy(), landmarks[lower].copy()
        segments[(t, "midline")] = Segment(t, "midline", start, end)

    groups: list[_Group] = [
        (_trunk(levels, dome_top),),
        (_capsule("neck", [0, 0, z_neck_base - r_neck], head_c, r_neck, r_neck),),
        (_ellipsoid("head", head_c, head_r),),
    ]

    # Paired limbs, built for the left side and mirrored in x for the right
    theta = math.radians(arm_abduction_deg)
    sz = v["acromion_height"] - SHOULDER_DROP_FRAC * stature
    sx = SHOULDER_X_FRAC * v["biacromial_breadth"]
    r_yoke = v["acromion_height"] - sz
    r_ua = v["biceps_circumference"] / two_pi
    r_fa = _ellipse_major(v["forearm_circumference"], FOREARM_ELLIPTICITY)
    r_wr = _ellipse_major(v["wrist_circumference"], FOREARM_ELLIPTICITY)
    r_hand = v["hand_breadth"] / 2
    hip_z = troch
    hip_x = HIP_JOINT_X_FRAC * v["hip_breadth"]
    ankle_z = v["lateral_malleolus_height"]
    r_thigh = _ellipse_major(v["thigh_circumference"], THIGH_ELLIPTICITY)
    r_calf = v["calf_circumference"] / two_pi
    r_knee = KNEE_TO_CALF * r_calf
    r_ankle = v["ankle_circumference"] / two_pi
    h_instep = ankle_z + INSTEP_CLEARANCE_FRAC * r_ankle
    y_toe = HEEL_BEHIND_ANKLE_FRAC * v["foot_length"] - v["foot_length"]
    toe_tip_z = TOE_HEIGHT_FRAC * v["foot_length"] / 2

    sided: dict[str, dict[str, _Part]] = {}
    cuts: dict[str, _Cuts] = {}
    for side, sgn in _SIDES:
        arm_dir = np.array([sgn * math.sin(theta), 0.0, -math.cos(theta)])
        flat_dir = np.array([sgn * math.cos(theta), 0.0, math.sin(theta)])  # thin side of hand
        shoulder = np.array([sgn * sx, 0.0, sz])
        elbow = shoulder + v["shoulder_elbow_length"] * arm_dir
        wrist = elbow + v["radiale_stylion_length"] * arm_dir
        hand_tip = wrist + v["hand_length"] * arm_dir
        hip_c = np.array([sgn * hip_x, 0.0, hip_z])
        ankle = np.array([sgn * stance_half_width_mm, 0.0, ankle_z])
        leg = ankle - hip_c
        knee = _on_axis(hip_c, ankle, v["tibiale_height"])
        calf = knee + CALF_LEVEL_FRAC * (ankle - knee)
        toe_tip = np.array([ankle[0], y_toe, toe_tip_z])
        thigh_minor = _perp(np.array([1.0, 0.0, 0.0]), leg)

        sided[side] = {
            "yoke": _capsule(f"yoke_{side}", [0, 0, z_neck_base], shoulder, r_yoke, r_yoke),
            "upper_arm": _capsule(
                f"upper_arm_{side}", shoulder, elbow, r_ua, ELBOW_TO_BICEPS * r_ua
            ),
            "forearm": _capsule(
                f"forearm_{side}", elbow, wrist, r_fa, r_wr, FOREARM_ELLIPTICITY, flat_dir
            ),
            "hand": _capsule(
                f"hand_{side}", wrist, hand_tip - HAND_TIP_FRAC * r_hand * arm_dir,
                r_hand, HAND_TIP_FRAC * r_hand, HAND_THICKNESS_FRAC, flat_dir,
            ),
            "thigh": _capsule(
                f"thigh_{side}", hip_c, knee, r_thigh, r_knee, THIGH_ELLIPTICITY, thigh_minor
            ),
            "knee_calf": _capsule(f"knee_calf_{side}", knee, calf, r_knee, r_calf),
            "calf_ankle": _capsule(f"calf_ankle_{side}", calf, ankle, r_calf, r_ankle),
            "foot": _foot(f"foot_{side}", ankle[0], v["foot_length"], h_instep),
        }

        # Shoulder cut: through the axilla on the trunk wall, bisecting the angle between the wall
        # and the arm, so the arm (with the cap of the shoulder) lies beyond it and the trunk below
        # the axilla does not. Hip crease: from crotch height at the midline, rising laterally to
        # above the trochanterion at the hip breadth; it contains the y axis.
        half = theta / 2
        crease_med = np.array([0.0, 0.0, v["crotch_height"]])
        rise = np.array([sgn * hip[0], 0.0, troch + HIP_CREASE_RISE_FRAC * stature]) - crease_med
        cuts[side] = _Cuts(
            shoulder_pt=np.array([sgn * chest[0] * AXILLA_SECTION[0], 0.0, axilla]),
            shoulder_n=np.array([sgn * math.cos(half), 0.0, math.sin(half)]),
            elbow=elbow, wrist=wrist, arm_dir=arm_dir,
            crease_pt=crease_med, crease_n=_unit(np.array([-rise[2], 0.0, rise[0]]) * sgn),
            knee=knee, ankle=ankle, leg_dir=_unit(ankle - knee),
        )

        trochanterion = _on_axis(hip_c, ankle, troch)
        for name, point in [("shoulder", shoulder), ("elbow", elbow), ("wrist", wrist),
                            ("hip", hip_c), ("trochanterion", trochanterion),
                            ("knee", knee), ("ankle", ankle)]:
            landmarks[f"{name}_{side}"] = point
        for t, start, end in [("upper_arm", shoulder, elbow), ("forearm", elbow, wrist),
                              ("hand", wrist, hand_tip), ("thigh", hip_c, knee),
                              ("lower_leg", knee, ankle), ("foot", ankle, toe_tip)]:
            segments[(t, side)] = Segment(t, side, start.copy(), end.copy())

    for name in sided["left"]:
        groups.append((sided["left"][name], sided["right"][name]))
    z_cuts = (crest, z_costal, z_neck_base, z_skull_base)
    return _Layout(landmarks, segments, tuple(groups), cuts, z_cuts)


def _label_points(p: np.ndarray, inside: np.ndarray, lay: _Layout) -> np.ndarray:
    """Labels for (N, 3) points: arms, then legs, then the trunk by height."""
    lab = np.zeros(len(p), dtype=np.uint8)
    x, z = p[:, 0], p[:, 2]
    neck_base = lay.z_cuts[2]
    for side, sgn in _SIDES:
        c = lay.cuts[side]
        on_side = inside & (sgn * x > 0)  # the x = 0 column stays midline
        # arms never reach above the neck base, whatever the abduction tilts the shoulder cut to
        arm = on_side & (z < neck_base) & ((p - c.shoulder_pt) @ c.shoulder_n > 0)
        forearm = arm & ((p - c.elbow) @ c.arm_dir > 0)
        hand = forearm & ((p - c.wrist) @ c.arm_dir > 0)
        lab[arm] = _LABEL[("upper_arm", side)]
        lab[forearm] = _LABEL[("forearm", side)]
        lab[hand] = _LABEL[("hand", side)]
        leg = on_side & ~arm & ((p - c.crease_pt) @ c.crease_n < 0)
        lower = leg & ((p - c.knee) @ c.leg_dir > 0)
        foot = lower & ((p - c.ankle) @ c.leg_dir > 0)
        lab[leg] = _LABEL[("thigh", side)]
        lab[lower] = _LABEL[("lower_leg", side)]
        lab[foot] = _LABEL[("foot", side)]
    trunk = np.full(len(p), _LABEL[("pelvis", "midline")], dtype=np.uint8)
    for z_cut, t in zip(lay.z_cuts, ("abdomen", "chest", "neck", "head")):
        trunk[z >= z_cut] = _LABEL[(t, "midline")]
    rest = inside & (lab == 0)
    lab[rest] = trunk[rest]
    return lab


DEFAULT_BLUR_MM = 8.0  # default surface blur; 2 voxels at 4 mm removes the marching-cubes terracing rings


def default_smooth_sigma(voxel_mm: float) -> float:
    """Default ``smooth_sigma`` (voxels) for ``voxel_mm``: ``DEFAULT_BLUR_MM`` expressed in voxels."""
    return DEFAULT_BLUR_MM / float(voxel_mm)


def build_mannequin(
    params: ParameterSet = ANSUR2_FEMALE_MEAN,
    *,
    voxel_mm: float = 4.0,
    smooth_sigma: float | None = None,
    arm_abduction_deg: float = 25.0,
    stance_half_width_mm: float = 110.0,
    blend_mm: float = 20.0,
) -> Mannequin:
    """Build the labelled mannequin volume for ``params`` (mm).

    ``voxel_mm`` is the isotropic grid step (4 mm for real builds, 8 mm in tests). Voxel centres lie
    on multiples of ``voxel_mm`` with a column at x = 0, so the grid is symmetric about the
    mid-sagittal plane; it spans the body plus 3 empty voxels on every side. ``smooth_sigma`` (in
    voxels) blurs the whole-body indicator into ``field``; the default is ``default_smooth_sigma``
    (8 mm, i.e. 2.0 voxels at 4 mm and 1.0 at 8 mm). ``arm_abduction_deg`` opens the arms from
    the vertical; at the default 25 degrees they clear the chest below the axilla, at 20 degrees an
    8 mm grid already splits the upper-arm label and at 15 degrees the arms fuse with the chest.
    ``stance_half_width_mm`` is the |x| of each ankle joint centre. ``blend_mm`` is the smooth-union
    radius that joins the parts.

    Derived measures in ``ANSUR2_FEMALE_MEAN`` (breadths, girths, segment lengths) are absolute mm
    values: overriding ``stature`` alone does not rescale them. Override them together for a
    differently sized figure.
    """
    params.validate()
    if not 0 < arm_abduction_deg < 90:
        raise ValueError(f"arm_abduction_deg must be in (0, 90), got {arm_abduction_deg}")
    for key, val in [("voxel_mm", voxel_mm), ("stance_half_width_mm", stance_half_width_mm)]:
        if not val > 0:
            raise ValueError(f"{key} must be > 0, got {val}")
    if smooth_sigma is None:
        smooth_sigma = default_smooth_sigma(voxel_mm)
    if not (blend_mm >= 0 and smooth_sigma >= 0):
        raise ValueError("blend_mm and smooth_sigma must be >= 0")

    lay = _layout(params.values_mm, arm_abduction_deg, stance_half_width_mm)
    s = float(voxel_mm)

    # Lattice indices covering every part (plus the blend bulge and the padding)
    parts = [part for group in lay.groups for part in group]
    lo = np.min([part.lo for part in parts], axis=0) - blend_mm / 4
    hi = np.max([part.hi for part in parts], axis=0) + blend_mm / 4
    i_lo = np.floor(lo / s).astype(int) - _PAD_VOXELS - 1
    i_hi = np.ceil(hi / s).astype(int) + _PAD_VOXELS + 1
    nx_half = int(max(-i_lo[0], i_hi[0]))
    i_lo[0], i_hi[0] = -nx_half, nx_half
    xs, ys, zs = (np.arange(i_lo[a], i_hi[a] + 1) * s for a in range(3))

    labels = np.zeros((len(zs), len(ys), len(xs)), dtype=np.uint8)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    plane = np.stack([xx.ravel(), yy.ravel()], axis=1)
    step = max(1, _CHUNK_POINTS // plane.shape[0])
    for z0 in range(0, len(zs), step):
        zc = zs[z0:z0 + step]
        p = np.empty((len(zc) * plane.shape[0], 3))
        p[:, :2] = np.tile(plane, (len(zc), 1))
        p[:, 2] = np.repeat(zc, plane.shape[0])
        inside = _union(lay.groups, p, blend_mm) < 0
        labels[z0:z0 + len(zc)] = _label_points(p, inside, lay).reshape(len(zc), len(ys), len(xs))

    # Crop to the body plus the padding, keeping x symmetric
    occ = np.nonzero(labels)
    if not occ[0].size:
        raise ValueError("the parameter set produced an empty body")
    z_a, z_b = occ[0].min() - _PAD_VOXELS, occ[0].max() + _PAD_VOXELS + 1
    y_a, y_b = occ[1].min() - _PAD_VOXELS, occ[1].max() + _PAD_VOXELS + 1
    half = int(np.max(np.abs(occ[2] - nx_half))) + _PAD_VOXELS
    if min(z_a, y_a, nx_half - half) < 0 or z_b > len(zs) or y_b > len(ys):
        raise RuntimeError("the body reaches the edge of the evaluation grid")  # bbox bug guard
    labels = np.ascontiguousarray(labels[z_a:z_b, y_a:y_b, nx_half - half:nx_half + half + 1])
    origin = np.array([-half * s, ys[y_a], zs[z_a]])

    field = ndi.gaussian_filter((labels > 0).astype(np.float32), smooth_sigma)
    return Mannequin(
        labels=labels,
        spacing_mm=(s, s, s),
        origin_mm=origin,
        field=field,
        smooth_sigma=float(smooth_sigma),
        landmarks={k: v.copy() for k, v in lay.landmarks.items()},
        segments=lay.segments,
        params=params,
        blend_mm=float(blend_mm),
        parts=lay.groups,
    )
