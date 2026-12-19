import math

import pytest

from litellm.router_utils.model_group_pricing import _cost_fields, _cost_value


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0, 0.0),
        (0.0025, 0.0025),
        ("0.0025", 0.0025),
        ("nan", None),
        ("inf", None),
        ("-inf", None),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        (10**400, None),
        (True, None),
        (False, None),
        ("not-a-number", None),
        (None, None),
    ],
    ids=[
        "int-zero",
        "finite-float",
        "finite-str",
        "str-nan",
        "str-inf",
        "str-neg-inf",
        "float-nan",
        "float-inf",
        "float-neg-inf",
        "huge-int-overflow",
        "bool-true",
        "bool-false",
        "invalid-str",
        "none",
    ],
)
def test_cost_value_rejects_non_finite_and_invalid_values(raw: object, expected: float | None) -> None:
    assert _cost_value(raw) == expected


def test_cost_fields_drops_non_finite_inputs_and_overflowed_uplifts() -> None:
    fields = {
        "input_cost_per_token": 0.01,
        "output_cost_per_token": float("nan"),
        "cache_read_input_token_cost": float("inf"),
        "input_cost_per_image": float("-inf"),
        "huge_cost_per_token": 1e308,
        "max_input_tokens": 42,
    }
    costs = _cost_fields(fields, token_uplift=10.0)
    assert list(costs.keys()) == ["input_cost_per_token"]
    assert math.isclose(costs["input_cost_per_token"], 0.1)
