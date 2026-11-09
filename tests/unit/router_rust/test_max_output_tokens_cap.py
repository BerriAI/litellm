"""
Unit tests for per-deployment litellm_params.max_output_tokens_cap.

The cap only lowers output-token budgets the caller already requested; smaller
caller budgets win, and requests without any budget field are left alone (a
default budget belongs in the router's default_litellm_params). The ceiling
covers every representation the budget rode in on: int and float budgets, and a
budget repeated in extra_body (the OpenAI SDK merges extra_body over the
top-level fields).
"""

import pytest

from litellm.router_python_host import PythonHost
from litellm.router_rust.invoke.shaping import (
    Shaping,
    apply_max_output_tokens_cap_to_request,
    update_kwargs_with_deployment,
)
from litellm.types.router import LiteLLM_Params

MODEL_LIST = [
    {
        "model_name": "capped-model",
        "litellm_params": {
            "model": "openai/capped-model",
            "api_base": "http://localhost:9911/v1",
            "api_key": "sk-not-real",
            "max_output_tokens_cap": 500,
        },
    },
    {
        "model_name": "uncapped-model",
        "litellm_params": {
            "model": "openai/uncapped-model",
            "api_base": "http://localhost:9911/v1",
            "api_key": "sk-not-real",
        },
    },
]

BUDGET_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def _deployment(model_name: str) -> dict:
    for entry in MODEL_LIST:
        if entry["model_name"] == model_name:
            return entry
    raise ValueError(model_name)


def _apply_capped(kwargs: dict) -> dict:
    apply_max_output_tokens_cap_to_request(deployment=_deployment("capped-model"), kwargs=kwargs)
    return kwargs


@pytest.mark.parametrize("field", BUDGET_FIELDS)
def test_cap_lowers_oversized_budget(field):
    kwargs = _apply_capped({field: 999_999})
    assert kwargs[field] == 500


@pytest.mark.parametrize("field", BUDGET_FIELDS)
def test_cap_keeps_smaller_budget(field):
    kwargs = _apply_capped({field: 200})
    assert kwargs[field] == 200


def test_cap_lowers_every_oversized_budget_in_one_request():
    kwargs = _apply_capped(
        {
            "max_tokens": 999_999,
            "max_completion_tokens": 50_000,
            "max_output_tokens": 10_000,
        }
    )
    assert kwargs["max_tokens"] == 500
    assert kwargs["max_completion_tokens"] == 500
    assert kwargs["max_output_tokens"] == 500


def test_request_without_budget_is_untouched():
    kwargs = _apply_capped({"messages": [{"role": "user", "content": "hi"}]})
    assert "max_tokens" not in kwargs
    assert "max_completion_tokens" not in kwargs
    assert "max_output_tokens" not in kwargs


def test_uncapped_deployment_is_untouched():
    kwargs = {"max_tokens": 999_999}
    apply_max_output_tokens_cap_to_request(deployment=_deployment("uncapped-model"), kwargs=kwargs)
    assert kwargs["max_tokens"] == 999_999


def test_the_cap_field_itself_never_rides_the_provider_params():
    # the ceiling is router-internal: once the deployment params carrying it are
    # merged into a call, it must be filtered out of the provider payload the
    # way every other owned deployment option (tpm, rpm, ...) is
    from litellm.utils import get_non_default_completion_params

    filtered = get_non_default_completion_params({"provider_knob": 1, "max_output_tokens_cap": 500})
    assert filtered == {"provider_knob": 1}


def test_non_int_cap_values_are_ignored():
    for bad_cap in ("500", 500.0, True, 0, -1, None):
        deployment = {
            "model_name": "capped-model",
            "litellm_params": {"model": "openai/capped-model", "max_output_tokens_cap": bad_cap},
        }
        kwargs = {"max_tokens": 999_999}
        apply_max_output_tokens_cap_to_request(deployment=deployment, kwargs=kwargs)
        assert kwargs["max_tokens"] == 999_999, bad_cap


def test_pydantic_deployment_params_are_supported():
    # the shaping stage reads deployment params as plain mappings (as_dict
    # refuses pydantic models), so a pydantic-validated record reaches it dumped
    deployment = {
        "model_name": "capped-model",
        "litellm_params": LiteLLM_Params(
            model="openai/capped-model",
            api_base="http://localhost:9911/v1",
            api_key="sk-not-real",
            max_output_tokens_cap=500,
        ).model_dump(exclude_none=True),
    }
    kwargs = {"max_tokens": 999_999}
    apply_max_output_tokens_cap_to_request(deployment=deployment, kwargs=kwargs)
    assert kwargs["max_tokens"] == 500


@pytest.mark.parametrize("field", BUDGET_FIELDS)
def test_cap_lowers_oversized_float_budget(field):
    # a float budget converts to an int downstream (e.g. the Anthropic adapter),
    # so the integer-only check of the first revision let 999_999.0 through
    kwargs = _apply_capped({field: 999_999.0})
    assert kwargs[field] == 500


@pytest.mark.parametrize("field", BUDGET_FIELDS)
def test_cap_keeps_smaller_float_budget(field):
    kwargs = _apply_capped({field: 200.0})
    assert kwargs[field] == 200.0


def test_bool_budgets_are_ignored():
    kwargs = _apply_capped({"max_tokens": True})
    assert kwargs["max_tokens"] is True


@pytest.mark.parametrize("field", BUDGET_FIELDS)
def test_cap_lowers_oversized_budget_in_extra_body(field):
    # the OpenAI SDK merges extra_body over the top-level fields, so a budget
    # hidden there would override the clamped top-level value at the provider
    kwargs = _apply_capped({field: 999_999, "extra_body": {field: 999_999}})
    assert kwargs[field] == 500
    assert kwargs["extra_body"][field] == 500


@pytest.mark.parametrize("field", BUDGET_FIELDS)
def test_cap_lowers_oversized_float_budget_in_extra_body(field):
    kwargs = _apply_capped({"extra_body": {field: 999_999.0}})
    assert kwargs["extra_body"][field] == 500


def test_cap_keeps_smaller_budget_in_extra_body():
    kwargs = _apply_capped({"max_tokens": 200, "extra_body": {"max_tokens": 200}})
    assert kwargs["max_tokens"] == 200
    assert kwargs["extra_body"]["max_tokens"] == 200


def test_extra_body_without_a_budget_is_untouched():
    kwargs = _apply_capped({"max_tokens": 999_999, "extra_body": {"top_k": 5}})
    assert kwargs["max_tokens"] == 500
    assert kwargs["extra_body"] == {"top_k": 5}


def test_non_mapping_extra_body_is_ignored():
    kwargs = _apply_capped({"max_tokens": 999_999, "extra_body": "not-a-mapping"})
    assert kwargs["max_tokens"] == 500
    assert kwargs["extra_body"] == "not-a-mapping"


def test_extra_body_asdict_cannot_parse_is_left_as_is():
    # non-str keys: as_dict refuses the shape, so the caller's extra_body must
    # survive untouched rather than be replaced by an empty dict
    kwargs = _apply_capped({"max_tokens": 999_999, "extra_body": {1: 2}})
    assert kwargs["max_tokens"] == 500
    assert kwargs["extra_body"] == {1: 2}


def _shaping(default_litellm_params: dict | None = None) -> Shaping:
    return Shaping(
        default_litellm_params=default_litellm_params or {},
        timeout=None,
        explicit_timeout=None,
        request_timeout=None,
        stream_timeout=None,
        cache_responses=False,
        host=PythonHost(),
    )


def test_cap_applies_after_default_litellm_params_at_deployment_time():
    """
    End to end through update_kwargs_with_deployment: a default max_tokens from
    default_litellm_params must also be clamped, so the cap is a hard ceiling for
    every path that adds a budget.
    """
    shaping = _shaping({"max_tokens": 999_999})
    kwargs = {
        "model": "capped-model",
        "messages": [{"role": "user", "content": "hi"}],
    }
    update_kwargs_with_deployment(shaping, _deployment("capped-model"), kwargs, usage=None)
    assert kwargs["max_tokens"] == 500  # default applied, then capped


def test_cap_covers_extra_body_at_deployment_time():
    """
    End to end through update_kwargs_with_deployment: a budget repeated in
    extra_body rides along to the provider merge, so the ceiling must clamp it
    there too, not just on the top-level field.
    """
    shaping = _shaping()
    kwargs = {
        "model": "capped-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 999_999,
        "extra_body": {"max_tokens": 999_999},
    }
    update_kwargs_with_deployment(shaping, _deployment("capped-model"), kwargs, usage=None)
    assert kwargs["max_tokens"] == 500
    assert kwargs["extra_body"]["max_tokens"] == 500
