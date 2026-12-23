"""What a role sees of one guardrail."""

from datetime import datetime, timezone
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from litellm.proxy.guardrails.role_rules import guardrail_for_role
from litellm.types.guardrails import BaseLitellmParams

CREATED: Final = datetime(2026, 1, 2, tzinfo=timezone.utc)
STORED: Final = {
    "guardrail_id": "g-1",
    "guardrail_name": "pii",
    "created_at": CREATED,
    "updated_at": CREATED,
    "team_id": "team-1",
    "litellm_params": {
        "guardrail": "generic_guardrail_api",
        "mode": "pre_call",
        "default_on": True,
        "api_base": "https://guard.example.com?key=hidden-marker",
        "api_key": "hidden-marker",
        "headers": {"X-Token": "hidden-marker"},
        "blocked_words": None,
    },
    "guardrail_info": {
        "description": "Checks for personal data",
        "params": [{"name": "score", "type": "float"}],
        "team_guardrail": True,
        "submitted_by_email": "hidden-marker@example.com",
        "note": "hidden-marker",
    },
}


def test_a_role_sees_what_the_guardrail_is_and_no_setting_of_it() -> None:
    assert guardrail_for_role(STORED) == {
        "guardrail_id": "g-1",
        "guardrail_name": "pii",
        "created_at": CREATED,
        "updated_at": CREATED,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "default_on": True,
            "api_base": "[hidden]",
            "api_key": "[hidden]",
            "headers": "[hidden]",
        },
        "guardrail_info": {
            "description": "Checks for personal data",
            "params": [{"name": "score", "type": "float"}],
            "team_guardrail": True,
        },
    }


def test_a_default_on_that_is_not_a_flag_is_left_out_of_a_typed_answer() -> None:
    unchecked: Final = {**STORED, "litellm_params": {"mode": "pre_call", "default_on": "hidden-marker"}}

    assert guardrail_for_role(unchecked, omit_hidden=True)["litellm_params"] == {"mode": "pre_call"}
    assert guardrail_for_role(unchecked)["litellm_params"] == {"mode": "pre_call", "default_on": "[hidden]"}


def test_a_reviewer_also_sees_the_address() -> None:
    seen: Final = guardrail_for_role(STORED, reviewing=True)["litellm_params"]
    assert seen["api_base"] == "https://guard.example.com?[hidden]"
    assert (seen["api_key"], seen["headers"]) == ("[hidden]", "[hidden]")


@pytest.mark.parametrize(
    "stored, shown",
    [
        ("https://guard.example.com/v1/check", "https://guard.example.com/v1/check"),
        ("http://guard.example.com:8080/v1?token=marker&x=1#marker", "http://guard.example.com:8080/v1?[hidden]"),
        ("https://user:marker@guard.example.com/v1", "https://guard.example.com/v1"),
        ("https://user:mar/ker@guard.example.com/v1", "[hidden]"),
        ("https://[::1]:9000/v1", "https://[::1]:9000/v1"),
        ("guard.example.com?token=marker", "[hidden]"),
        ("https://[marker", "[hidden]"),
        ({"marker": 1}, "[hidden]"),
    ],
)
def test_a_reviewer_sees_the_host_and_path_and_no_part_that_can_carry_a_key(stored: object, shown: str) -> None:
    seen: Final = guardrail_for_role({"litellm_params": {"api_base": stored}}, reviewing=True)
    assert seen["litellm_params"] == {"api_base": shown}


@pytest.mark.parametrize("stored", [True, False, "true", "false", "yes", 1, 0])
def test_a_typed_answer_reads_default_on_as_the_gateway_does(stored: object) -> None:
    seen: Final = guardrail_for_role({"litellm_params": {"default_on": stored}}, omit_hidden=True)
    assert seen["litellm_params"] == {"default_on": BaseLitellmParams.model_validate({"default_on": stored}).default_on}


def test_hidden_settings_can_be_left_out_for_an_answer_with_typed_settings() -> None:
    stored: Final = {
        "guardrail_name": "pii",
        "litellm_params": {
            "guardrail": "presidio",
            "mode": "pre_call",
            "default_on": "yes please",
            "mcp_block_behavior": "raise",
        },
    }
    seen: Final = guardrail_for_role(stored, omit_hidden=True)["litellm_params"]
    assert seen == {"guardrail": "presidio", "mode": "pre_call"}
    assert BaseLitellmParams.model_validate(seen).mcp_block_behavior is None


def test_a_row_with_no_settings_has_none() -> None:
    seen: Final = guardrail_for_role({"guardrail_name": "bare", "litellm_params": None, "guardrail_info": "text"})
    assert (seen["litellm_params"], seen["guardrail_info"]) == ({}, {})


@settings(deadline=None)
@given(
    params=st.dictionaries(st.text(), st.text(min_size=1).map("zq{}".format)),
    info=st.dictionaries(st.text(), st.text(min_size=1).map("zq{}".format)),
    reviewing=st.booleans(),
    omit_hidden=st.booleans(),
)
def test_no_unnamed_setting_is_ever_shown(
    params: dict[str, str], info: dict[str, str], reviewing: bool, omit_hidden: bool
) -> None:
    seen: Final = guardrail_for_role(
        {"litellm_params": params, "guardrail_info": info}, reviewing=reviewing, omit_hidden=omit_hidden
    )
    shown: Final = {"guardrail", "mode", "default_on"} | ({"api_base"} if reviewing else set())
    assert all(value == "[hidden]" for name, value in seen["litellm_params"].items() if name not in shown)
    assert all(name in {"description", "params", "team_guardrail"} for name in seen["guardrail_info"])
