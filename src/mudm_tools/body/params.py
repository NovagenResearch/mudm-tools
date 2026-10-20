"""Body parameter set for the procedural mannequin (all values in mm).

``ANSUR2_FEMALE_MEAN`` holds the measures a stylised standing mannequin needs.

Sources and status
------------------
* Ten values are ANSUR II female means (public release, US Army;
  https://www.openlab.psu.edu/ansur2/): stature, crotch_height, tibiale_height,
  lateral_malleolus_height, iliocristale_height, trochanterion_height,
  acromion_height, axilla_height, calf_circumference, ankle_circumference.
* All other values are approximate derived proportions, not measured means:
  segment lengths use the Drillis & Contini ratios as tabulated in D. A.
  Winter, "Biomechanics and Motor Control of Human Movement" (fraction of
  stature); breadths and girths are named ratios of stature or of the known
  calf/ankle circumferences. Replace them with ANSUR II means when the public
  female CSV is available (the download link returned a placeholder page on
  2026-10-19). Each derived value is a named constant below.
* Licence status: ANSUR II public release databases (US Army); terms not
  re-verified 2026-10-19.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

# --- ANSUR II female means (mm) ---------------------------------------------
STATURE = 1628.5
CALF_CIRC = 373.3
ANKLE_CIRC = 215.7

# --- Segment lengths: Winter (Drillis & Contini), fraction of stature --------
UPPER_ARM_FRAC = 0.186  # shoulder to elbow
FOREARM_FRAC = 0.146  # elbow to wrist (radiale-stylion approximated by it)
HAND_LENGTH_FRAC = 0.108  # wrist to fingertip
FOOT_LENGTH_FRAC = 0.152  # heel to toe

# --- Breadths and depths: approximate ratios of stature ----------------------
BIACROMIAL_FRAC = 0.22  # approximate proportion
HIP_BREADTH_FRAC = 0.191  # Winter hip width
CHEST_BREADTH_FRAC = 0.18  # approximate proportion
CHEST_DEPTH_FRAC = 0.145  # approximate proportion
WAIST_BREADTH_FRAC = 0.165  # approximate proportion
WAIST_DEPTH_FRAC = 0.125  # approximate proportion
BUTTOCK_DEPTH_FRAC = 0.155  # approximate proportion
HEAD_LENGTH_FRAC = 0.115  # approximate proportion
HEAD_BREADTH_FRAC = 0.09  # approximate proportion
HAND_BREADTH_FRAC = 0.045  # approximate proportion

# --- Circumferences: ratios of stature or of the ANSUR calf/ankle values -----
CHEST_CIRC_FRAC = 0.55  # of stature, approximate proportion
WAIST_CIRC_FRAC = 0.47  # of stature, approximate proportion
HEAD_CIRC_FRAC = 0.335  # of stature, approximate proportion
THIGH_TO_CALF = 1.5  # thigh girth / calf girth, approximate proportion
BICEPS_TO_CALF = 0.75  # approximate proportion
FOREARM_TO_CALF = 0.70  # approximate proportion
WRIST_TO_ANKLE = 0.75  # approximate proportion
NECK_TO_ANKLE = 1.5  # approximate proportion

# Strictly decreasing height order checked by ``validate``.
_HEIGHT_ORDER = (
    "stature",
    "acromion_height",
    "axilla_height",
    "iliocristale_height",
    "trochanterion_height",
    "crotch_height",
    "tibiale_height",
    "lateral_malleolus_height",
)


@dataclass(frozen=True)
class ParameterSet:
    name: str
    values_mm: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values_mm", MappingProxyType(dict(self.values_mm)))

    def with_overrides(self, **mm: float) -> ParameterSet:
        unknown = sorted(set(mm) - set(self.values_mm))
        if unknown:
            raise KeyError(f"unknown parameter(s): {', '.join(unknown)}")
        return replace(self, values_mm={**self.values_mm, **{k: float(v) for k, v in mm.items()}})

    def validate(self) -> None:
        """Raise ``ValueError`` naming the offending key for degenerate values."""
        for key, v in self.values_mm.items():
            if not math.isfinite(v):
                raise ValueError(f"parameter {key} must be finite, got {v}")
            if not v > 0:  # also catches NaN
                raise ValueError(f"parameter {key} must be > 0, got {v}")
        for upper, lower in zip(_HEIGHT_ORDER, _HEIGHT_ORDER[1:]):
            if not self.values_mm[upper] > self.values_mm[lower]:
                raise ValueError(
                    f"{lower} ({self.values_mm[lower]}) must be below {upper} ({self.values_mm[upper]})"
                )

    def digest(self) -> str:
        payload = json.dumps(
            {"name": self.name, "values_mm": dict(self.values_mm)}, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()


ANSUR2_FEMALE_MEAN = ParameterSet(
    name="ansur2-female-mean",
    values_mm={
        # ANSUR II female means
        "stature": STATURE,
        "crotch_height": 782.3,
        "tibiale_height": 437.8,
        "lateral_malleolus_height": 62.7,
        "iliocristale_height": 995.7,
        "trochanterion_height": 845.4,
        "acromion_height": 1335.1,
        "axilla_height": 1239.0,
        "calf_circumference": CALF_CIRC,
        "ankle_circumference": ANKLE_CIRC,
        # derived proportions (see module docstring)
        "biacromial_breadth": BIACROMIAL_FRAC * STATURE,
        "hip_breadth": HIP_BREADTH_FRAC * STATURE,
        "chest_circumference": CHEST_CIRC_FRAC * STATURE,
        "chest_depth": CHEST_DEPTH_FRAC * STATURE,
        "chest_breadth": CHEST_BREADTH_FRAC * STATURE,
        "waist_circumference": WAIST_CIRC_FRAC * STATURE,
        "waist_depth": WAIST_DEPTH_FRAC * STATURE,
        "waist_breadth": WAIST_BREADTH_FRAC * STATURE,
        "buttock_depth": BUTTOCK_DEPTH_FRAC * STATURE,
        "thigh_circumference": THIGH_TO_CALF * CALF_CIRC,
        "biceps_circumference": BICEPS_TO_CALF * CALF_CIRC,
        "forearm_circumference": FOREARM_TO_CALF * CALF_CIRC,
        "wrist_circumference": WRIST_TO_ANKLE * ANKLE_CIRC,
        "neck_circumference": NECK_TO_ANKLE * ANKLE_CIRC,
        "head_circumference": HEAD_CIRC_FRAC * STATURE,
        "head_length": HEAD_LENGTH_FRAC * STATURE,
        "head_breadth": HEAD_BREADTH_FRAC * STATURE,
        "foot_length": FOOT_LENGTH_FRAC * STATURE,
        "hand_length": HAND_LENGTH_FRAC * STATURE,
        "hand_breadth": HAND_BREADTH_FRAC * STATURE,
        "shoulder_elbow_length": UPPER_ARM_FRAC * STATURE,
        "radiale_stylion_length": FOREARM_FRAC * STATURE,
    },
)
