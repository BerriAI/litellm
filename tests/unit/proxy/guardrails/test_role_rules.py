from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy.guardrails.role_rules import (
    HIDDEN,
    create_needs,
    decide_needs,
    guardrail_for_role,
    info_for_role,
    params_for_role,
    shown_params,
)
from litellm.proxy.management.roles.authorize import Needs, NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.management.roles.permissions import Permission
from litellm.types.guardrails import LitellmParams, SupportedGuardrailIntegrations

ADMIN: Final = NeedsProxyAdmin()
CREATE: Final = NeedsPermissions(frozenset({Permission.GUARDRAIL_CREATE}))
APPROVE: Final = NeedsPermissions(frozenset({Permission.GUARDRAIL_APPROVE}))
FILTER: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call"}
RUNS_INSIDE: Final = {"hide-secrets", "litellm_content_filter", "tool_permission", "block_code_execution"}
ROLE_MAY_SET: Final = {
    "action",
    "blocked_languages",
    "blocked_words",
    "categories",
    "confidence_threshold",
    "default_action",
    "default_on",
    "detect_execution_intent",
    "end_session_after_n_fails",
    "experimental_use_latest_role_message_only",
    "keyword_redaction_tag",
    "logging_only_continue_on_input_failure",
    "logging_only_scope",
    "mask_request_content",
    "mask_response_content",
    "mcp_block_behavior",
    "mode",
    "on_disallowed_action",
    "on_violation",
    "only_scan_new_messages",
    "pattern_redaction_format",
    "patterns",
    "realtime_violation_message",
    "rules",
    "scan_only_tool_results",
    "scan_tool_calls_as_text",
    "scan_tool_descriptions_as_text",
    "severity_threshold",
    "skip_system_message_in_guardrail",
    "skip_tool_message_in_guardrail",
    "stream_scope",
    "violation_message_template",
}


def _create(params: object, **fields: object) -> Needs:
    return create_needs({"guardrail_name": "g", "litellm_params": params, **fields})


def test_only_guardrails_that_run_inside_the_gateway_can_be_created() -> None:
    allowed: Final = {
        each.value
        for each in SupportedGuardrailIntegrations
        if _create({"guardrail": each.value, "mode": "pre_call"}) == CREATE
    }
    assert allowed == RUNS_INSIDE
    for other in ("my_module.Guardrail", None, 7):
        assert _create({"guardrail": other, "mode": "pre_call"}) == ADMIN
    assert _create(None) == ADMIN


def test_settings_left_empty_by_the_form_do_not_count_on_create() -> None:
    assert _create(LitellmParams(**FILTER, api_base=None)) == CREATE
    assert _create({**FILTER, "api_base": None}) == CREATE


@given(
    name=st.sampled_from(sorted(ROLE_MAY_SET)),
    wrap=st.sampled_from([lambda v: v, lambda v: [v], lambda v: {"a": v}, lambda v: [{"a": [v]}], lambda v: f" {v}"]),
)
def test_a_setting_never_reads_the_gateways_environment(name: str, wrap: object) -> None:
    value: Final = wrap("os.environ/DATABASE_URL")
    assert _create({**FILTER, name: value}) == ADMIN


def test_the_environment_is_not_read_through_the_info_either() -> None:
    info: Final = {"description": "os.environ/DATABASE_URL"}
    assert _create(FILTER, guardrail_info=info) == ADMIN


@pytest.mark.parametrize("extra", ["category_file", "a_key_from_a_newer_release"])
def test_a_category_names_no_file(extra: str) -> None:
    plain: Final = {"category": "bias", "enabled": True, "action": "BLOCK", "severity_threshold": "high"}
    assert _create({**FILTER, "categories": [plain]}) == CREATE
    assert _create({**FILTER, "categories": [{**plain, extra: "/etc/passwd"}]}) == ADMIN


def test_a_field_outside_the_settings_needs_an_admin() -> None:
    assert _create(FILTER, guardrail_info={"description": "d"}) == CREATE
    assert _create(FILTER, guardrail_id="chosen") == ADMIN


REMOTE: Final = {"guardrail": "generic_guardrail_api", "api_base": "https://guard.example.com"}


@pytest.mark.parametrize("submitted_by", [None, "", "reviewer"])
@pytest.mark.parametrize("approving", [True, False])
def test_nobody_decides_their_own_or_an_unknown_persons_submission(submitted_by: object, approving: bool) -> None:
    assert decide_needs(REMOTE, submitted_by, "reviewer", approving=approving) == ADMIN
    assert decide_needs(REMOTE, "someone", "reviewer", approving=approving) == APPROVE


@pytest.mark.parametrize("params", [{"guardrail": "my_module.G"}, {**REMOTE, "api_key": "os.environ/OPENAI_API_KEY"}])
def test_a_submission_that_reaches_into_the_gateway_is_approved_only_by_an_admin(params: dict[str, object]) -> None:
    assert decide_needs(params, "someone", "reviewer", approving=True) == ADMIN
    assert decide_needs(params, "someone", "reviewer", approving=False) == APPROVE


def test_a_guardrail_is_shown_with_every_setting_named_and_almost_none_told() -> None:
    shown: Final = guardrail_for_role(
        {
            "guardrail_id": "g1",
            "guardrail_name": "g",
            "litellm_params": {**REMOTE, "mode": "pre_call", "api_key": "canary", "default_on": None},
            "guardrail_info": {"description": "d", "submitted_by_email": "canary"},
            "team_id": "canary",
        }
    )
    assert shown == {
        "guardrail_id": "g1",
        "guardrail_name": "g",
        "created_at": None,
        "updated_at": None,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": HIDDEN,
            "api_key": HIDDEN,
        },
        "guardrail_info": {"description": "d"},
    }


@pytest.mark.parametrize(
    "default_on, shown", [(True, {"default_on": True}), (False, {"default_on": False}), ("maybe", {})]
)
def test_a_default_that_is_not_a_yes_or_no_is_left_out(default_on: object, shown: dict[str, object]) -> None:
    assert shown_params({**FILTER, "default_on": default_on}) == {**FILTER, **shown}


def test_a_reviewer_is_also_shown_what_they_asked_for_by_name() -> None:
    assert params_for_role(REMOTE, ("api_base",)) == REMOTE
    assert info_for_role(None) == {}
