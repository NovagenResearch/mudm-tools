"""Property guard: only native str/int/float may reach the Rust tiling ingest."""

import numpy as np
import pytest

from mudm_tools.props import guard_properties


@pytest.mark.parametrize(
    "value, expected",
    [
        ("a", "a"),
        (3, 3),
        (2.5, 2.5),
        (True, "yes"),
        (False, "no"),
        (np.bool_(False), "no"),
        (np.bool_(True), "yes"),
        (["a", 2, np.int64(3), True], "a; 2; 3; yes"),
    ],
)
def test_conversion(value, expected):
    out = guard_properties({"k": value})
    assert out == {"k": expected}
    assert type(out["k"]) is type(expected)


def test_numpy_scalars_become_native():
    out = guard_properties({"i": np.int64(7), "f": np.float32(1.5)})
    assert out == {"i": 7, "f": 1.5}
    assert type(out["i"]) is int
    assert type(out["f"]) is float


def test_none_is_dropped():
    assert guard_properties({"a": None, "b": 1}) == {"b": 1}


@pytest.mark.parametrize("value", [{"a": 1}, {1, 2}, object(), [[1]]])
def test_unsupported_type_raises_with_key(value):
    with pytest.raises(TypeError, match="'x'"):
        guard_properties({"x": value})


def test_non_string_key_raises():
    with pytest.raises(TypeError):
        guard_properties({1: "a"})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_raises_with_key(value):
    with pytest.raises(ValueError, match="'x'"):
        guard_properties({"x": value})


def test_non_finite_inside_list_raises():
    with pytest.raises(ValueError, match="'x'"):
        guard_properties({"x": [1.0, float("nan")]})
