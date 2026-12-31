"""Tests for the PTU whole-cost level: which requests the reserved capacity's flat cost already covers."""

import pytest

import litellm
from litellm.cost.shared.ptu import is_covered_by_ptu
from litellm.litellm_core_utils.litellm_logging import Logging

_VALID = {
    "team_id": "team-alpha",
    "ptu_count": 100,
    "cost_per_ptu_per_hour": 0.02,
    "ptu_effective_from": "2026-01-01T00:00:00Z",
}
_SHARED = {**{k: v for k, v in _VALID.items() if k != "team_id"}, "ptu_shares": {"team-a": 60, "team-b": 40}}


@pytest.fixture
def ptu_attribution(monkeypatch):
    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True")


def test_no_request_is_covered_while_the_feature_is_off(monkeypatch):
    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "")

    assert is_covered_by_ptu(_VALID, None, None) is False


@pytest.mark.parametrize(
    ("model_info", "response_headers"),
    [(_VALID, None), (_VALID, {"x-ms-is-spilled-over": "false"}), (_SHARED, None)],
    ids=["no-headers", "not-spilled-over", "split-reservation"],
)
def test_a_request_the_reservation_serves_is_covered(ptu_attribution, model_info, response_headers):
    assert is_covered_by_ptu(model_info, response_headers, None) is True


@pytest.mark.parametrize(
    ("response_headers", "additional_headers"),
    [
        ({"x-ms-is-spilled-over": "True"}, None),
        (None, {"llm_provider-x-ms-is-spilled-over": "true"}),
    ],
    ids=["raw-headers", "processed-headers"],
)
def test_a_request_azure_spilled_onto_pay_as_you_go_is_not_covered(
    ptu_attribution, response_headers, additional_headers
):
    assert is_covered_by_ptu(_VALID, response_headers, additional_headers) is False


def test_a_reservation_missing_its_start_covers_nothing(ptu_attribution):
    assert is_covered_by_ptu({k: v for k, v in _VALID.items() if k != "ptu_effective_from"}, None, None) is False


@pytest.mark.parametrize(
    ("response_headers", "expected_cost"),
    [({}, 0.0), ({"x-ms-is-spilled-over": "true"}, 1000 * 5e-06 + 100 * 2e-05)],
    ids=["reserved-capacity-covers-it", "spillover-bills-per-token"],
)
def test_completion_cost_skips_per_token_pricing_only_for_a_call_the_reservation_serves(
    ptu_attribution, response_headers, expected_cost
):
    logging_obj = Logging(
        model="gpt-4o-ptu",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="ptu-call",
        function_id="ptu-call",
    )
    logging_obj.litellm_params = {"metadata": {"model_info": _VALID}}
    logging_obj.model_call_details["response_headers"] = response_headers
    response = litellm.ModelResponse(
        model="gpt-4o-ptu",
        usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
    )

    cost = litellm.completion_cost(
        completion_response=response,
        model="gpt-4o-ptu",
        custom_llm_provider="azure",
        custom_cost_per_token={"input_cost_per_token": 5e-06, "output_cost_per_token": 2e-05},
        litellm_logging_obj=logging_obj,
    )

    assert cost == pytest.approx(expected_cost)
