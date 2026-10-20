import pytest

from mudm_tools.body.params import ANSUR2_FEMALE_MEAN

SPEC = {
    "stature": 1628.5,
    "crotch_height": 782.3,
    "tibiale_height": 437.8,
    "lateral_malleolus_height": 62.7,
    "iliocristale_height": 995.7,
    "trochanterion_height": 845.4,
    "acromion_height": 1335.1,
    "axilla_height": 1239.0,
    "calf_circumference": 373.3,
    "ankle_circumference": 215.7,
}

DERIVED = [
    "biacromial_breadth", "hip_breadth", "chest_circumference", "chest_depth",
    "chest_breadth", "waist_circumference", "waist_depth", "waist_breadth",
    "buttock_depth", "thigh_circumference", "biceps_circumference",
    "forearm_circumference", "wrist_circumference", "neck_circumference",
    "head_circumference", "head_length", "head_breadth", "foot_length",
    "hand_length", "hand_breadth", "shoulder_elbow_length",
    "radiale_stylion_length",
]


def test_spec_values():
    for k, v in SPEC.items():
        assert ANSUR2_FEMALE_MEAN.values_mm[k] == v


def test_derived_keys_present_and_valid():
    for k in DERIVED:
        assert ANSUR2_FEMALE_MEAN.values_mm[k] > 0
    ANSUR2_FEMALE_MEAN.validate()


def test_validate_rejects_order():
    with pytest.raises(ValueError, match="crotch_height"):
        ANSUR2_FEMALE_MEAN.with_overrides(crotch_height=1000.0).validate()


def test_validate_rejects_nonpositive():
    with pytest.raises(ValueError, match="stature"):
        ANSUR2_FEMALE_MEAN.with_overrides(stature=0.0).validate()


def test_digest_changes_with_override():
    other = ANSUR2_FEMALE_MEAN.with_overrides(stature=1700.0)
    assert other.digest() != ANSUR2_FEMALE_MEAN.digest()
    assert ANSUR2_FEMALE_MEAN.digest() == ANSUR2_FEMALE_MEAN.digest()
    assert len(ANSUR2_FEMALE_MEAN.digest()) == 64


def test_with_overrides_rejects_unknown_key():
    with pytest.raises(KeyError, match="no_such"):
        ANSUR2_FEMALE_MEAN.with_overrides(no_such=1.0)


def test_validate_rejects_infinite():
    with pytest.raises(ValueError, match="stature"):
        ANSUR2_FEMALE_MEAN.with_overrides(stature=float("inf")).validate()
