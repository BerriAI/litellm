"""What a role sees of one guardrail, and what it takes to change one."""

import asyncio
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import litellm
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.guardrails.guardrail_hooks.tool_permission import ToolPermissionGuardrail
from litellm.proxy.guardrails.guardrail_registry import guardrail_class_registry
from litellm.proxy.guardrails.role_rules import (
    create_needs,
    decide_needs,
    guardrail_for_role,
    patch_needs,
)
from litellm.proxy.management.roles.permissions import Needs, NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.types.guardrails import BaseLitellmParams, LitellmParams, SupportedGuardrailIntegrations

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
        },
        "guardrail_info": {
            "description": "Checks for personal data",
            "params": [{"name": "score", "type": "float"}],
            "team_guardrail": True,
        },
    }


def test_a_default_on_that_is_not_a_flag_is_left_out() -> None:
    unchecked: Final = {**STORED, "litellm_params": {"mode": "pre_call", "default_on": "hidden-marker"}}

    assert guardrail_for_role(unchecked)["litellm_params"] == {"mode": "pre_call"}


def test_a_reviewer_also_sees_an_address_with_nothing_to_hide() -> None:
    plain: Final = {
        **STORED,
        "litellm_params": {"api_base": "https://guard.example.com/v1", "api_key": "hidden-marker"},
    }

    assert guardrail_for_role(plain, reviewing=True)["litellm_params"] == {"api_base": "https://guard.example.com/v1"}


@pytest.mark.parametrize(
    "stored",
    ["https://guard.example.com/v1/check", "http://guard.example.com:8080/v1", "https://[::1]:9000/v1"],
)
def test_a_reviewer_sees_an_address_that_holds_no_key(stored: str) -> None:
    seen: Final = guardrail_for_role({"litellm_params": {"api_base": stored}}, reviewing=True)
    assert seen["litellm_params"] == {"api_base": stored}


UNSHOWN_ADDRESSES: Final = (
    "http://guard.example.com:8080/v1?token=marker&x=1",
    "https://guard.example.com/v1#marker",
    "https://user:marker@guard.example.com/v1",
    "https://user:mar/ker@guard.example.com/v1",
    "guard.example.com?token=marker",
    "https://[marker",
    {"marker": 1},
)


@pytest.mark.parametrize("stored", UNSHOWN_ADDRESSES)
def test_an_address_that_may_hold_a_key_is_left_out_and_takes_an_admin_to_approve(stored: object) -> None:
    params: Final = {"guardrail": "generic_guardrail_api", "api_base": stored}

    assert "api_base" not in guardrail_for_role({"litellm_params": params}, reviewing=True)["litellm_params"]
    asked: Final = {"in_team": False, "approving": True, "every_team": False}
    assert decide_needs(params, "someone", "reviewer", **asked) == NeedsProxyAdmin()


@pytest.mark.parametrize("stored", [True, False, "true", "false", "yes", 1, 0])
def test_an_answer_reads_default_on_as_the_gateway_does(stored: object) -> None:
    seen: Final = guardrail_for_role({"litellm_params": {"default_on": stored}})
    assert seen["litellm_params"] == {"default_on": BaseLitellmParams.model_validate({"default_on": stored}).default_on}


def test_a_row_with_no_settings_has_none() -> None:
    seen: Final = guardrail_for_role({"guardrail_name": "bare", "litellm_params": None, "guardrail_info": "text"})
    assert (seen["litellm_params"], seen["guardrail_info"]) == ({}, {})


@settings(deadline=None)
@given(
    params=st.dictionaries(st.text(), st.text(min_size=1).map("zq{}".format)),
    info=st.dictionaries(st.text(), st.text(min_size=1).map("zq{}".format)),
    reviewing=st.booleans(),
)
def test_no_unnamed_setting_is_ever_shown(params: dict[str, str], info: dict[str, str], reviewing: bool) -> None:
    seen: Final = guardrail_for_role({"litellm_params": params, "guardrail_info": info}, reviewing=reviewing)
    shown: Final = {"guardrail", "mode", "default_on"} | ({"api_base"} if reviewing else set())
    assert seen["litellm_params"].keys() <= shown
    assert all(name in {"description", "params", "team_guardrail"} for name in seen["guardrail_info"])


ADMIN: Final = NeedsProxyAdmin()
CREATE: Final = NeedsPermissions(frozenset({Permission.GUARDRAIL_CREATE}))
UPDATE: Final = NeedsPermissions(frozenset({Permission.GUARDRAIL_UPDATE}))
APPROVE: Final = NeedsPermissions(
    frozenset({Permission.GUARDRAIL_SUBMISSION_READ, Permission.GUARDRAIL_SUBMISSION_APPROVE})
)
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


def _patch(
    sent: dict[str, object],
    *,
    stored: str = "bedrock",
    status: object = "active",
    info: object = None,
    renames: bool = False,
) -> Needs:
    return patch_needs(sent, info, {"guardrail": stored}, status, renames=renames)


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


@pytest.mark.parametrize("kind", [{}, [], 7, None])
def test_a_type_that_is_not_text_needs_an_admin(kind: object) -> None:
    assert _create({"guardrail": kind, "mode": "pre_call"}) == ADMIN
    assert patch_needs({}, None, {"guardrail": kind}, None, renames=False) == ADMIN
    assert (
        decide_needs({"guardrail": kind}, "someone", "reviewer", in_team=False, approving=True, every_team=False)
        == ADMIN
    )


def test_a_role_sets_exactly_these_settings() -> None:
    names: Final = LitellmParams.model_fields.keys() | ROLE_MAY_SET
    assert {name for name in names if _patch({name: None}) == UPDATE} == ROLE_MAY_SET
    assert {name for name in names - {"guardrail"} if _create({**FILTER, name: []}) == CREATE} == ROLE_MAY_SET


def test_settings_left_empty_by_the_form_do_not_count_on_create() -> None:
    assert _create(LitellmParams(**FILTER, api_base=None)) == CREATE
    assert _create({**FILTER, "api_base": None}) == CREATE
    assert _patch({"api_base": None}) == ADMIN


@given(
    name=st.sampled_from(sorted(ROLE_MAY_SET)),
    wrap=st.sampled_from([lambda v: v, lambda v: [v], lambda v: {"a": v}, lambda v: [{"a": [v]}], lambda v: f" {v}"]),
)
def test_a_setting_never_reads_the_gateways_environment(name: str, wrap: object) -> None:
    value: Final = wrap("os.environ/DATABASE_URL")
    assert _patch({name: value}) == ADMIN
    assert _create({**FILTER, name: value}) == ADMIN


def test_the_environment_is_not_read_through_the_info_either() -> None:
    info: Final = {"description": "os.environ/DATABASE_URL"}
    assert _create(FILTER, guardrail_info=info) == ADMIN
    assert _patch({"default_on": True}, info=info) == ADMIN


@pytest.mark.parametrize("extra", ["category_file", "a_key_from_a_newer_release"])
def test_a_category_names_no_file(extra: str) -> None:
    plain: Final = {"category": "bias", "enabled": True, "action": "BLOCK", "severity_threshold": "high"}
    assert _create({**FILTER, "categories": [plain]}) == CREATE
    assert _create({**FILTER, "categories": [{**plain, extra: "/etc/passwd"}]}) == ADMIN
    assert _patch({"categories": ["/etc/passwd"]}) == ADMIN


@pytest.mark.parametrize(
    "params",
    [
        {"patterns": [{"pattern_type": "regex", "pattern": "(a+)+$", "action": "BLOCK"}]},
        {"rules": [{"id": "r", "tool_name": "(a+)+$", "decision": "deny"}]},
        {"rules": [{"id": "r", "tool_type": "f.*.*.*x", "decision": "deny"}]},
        {"rules": [{"id": "r", "tool_name": "get", "allowed_param_patterns": {"q": "a"}, "decision": "allow"}]},
        {"blocked_words": [{"keyword": "a*a*a*a*b", "action": "BLOCK"}]},
    ],
    ids=["pattern", "tool_name", "tool_type", "argument", "wildcards"],
)
def test_an_expression_of_the_callers_own_needs_an_admin(params: dict[str, object]) -> None:
    assert _create({**FILTER, **params}) == ADMIN


@pytest.mark.parametrize(
    "params",
    [
        {"patterns": [{"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "MASK"}]},
        {"rules": [{"id": "r", "tool_name": "^mcp__github.get_issue$", "tool_type": "function", "decision": "deny"}]},
        {"blocked_words": [{"keyword": "f*c*k*", "action": "BLOCK"}]},
    ],
    ids=["prebuilt", "plain_names", "few_wildcards"],
)
def test_patterns_that_cannot_backtrack_far_stay_open_to_a_role(params: dict[str, object]) -> None:
    assert _create({**FILTER, **params}) == CREATE


PLAIN_TEMPLATES: Final = [
    "this violates our org policy, we don't support executing {tool_name} commands",
    "{default_message} (rule {rule_id})",
    "use {{braces}} freely",
    "no names at all",
    "",
    None,
]
UNSAFE_TEMPLATES: Final = [
    "{tool_name:>4000000000}",
    "{tool_name:{rule_id}}",
    "{tool_name!r}",
    "{tool_name.__class__}",
    "{tool_name[0]}",
    "{0}",
    "{}",
    "{tool_name",
    "}",
    "x" * 1001,
    ["{tool_name}"],
]


@pytest.mark.parametrize("template", PLAIN_TEMPLATES)
def test_an_ordinary_message_template_stays_open_to_a_role(template: str | None) -> None:
    params: Final = {"violation_message_template": template}
    assert (_create({**FILTER, **params}), _patch(params)) == (CREATE, UPDATE)


@pytest.mark.parametrize("name", ["violation_message_template", "pattern_redaction_format"])
@pytest.mark.parametrize("template", UNSAFE_TEMPLATES, ids=lambda template: str(template)[:30])
def test_a_template_that_does_more_than_fill_in_names_needs_an_admin(name: str, template: object) -> None:
    assert (_create({**FILTER, name: template}), _patch({name: template})) == (ADMIN, ADMIN)


@pytest.mark.parametrize("length, needs", [(1000, UPDATE), (1001, ADMIN)])
def test_a_message_template_has_a_longest_length(length: int, needs: Needs) -> None:
    assert _patch({"violation_message_template": "x" * length}) == needs


@pytest.mark.parametrize("length, needs", [(100, UPDATE), (101, ADMIN)])
def test_a_redaction_format_has_a_longest_length(length: int, needs: Needs) -> None:
    assert _patch({"pattern_redaction_format": "x" * length}) == needs


FIELDS: Final = st.sampled_from(
    [
        "{tool_name}",
        "{rule_id}",
        "{tool_name:>99999}",
        "{tool_name:{rule_id}}",
        "{rule_id!r:>99999}",
        "{{",
        "}}",
        "{",
        "}",
    ]
)


@given(st.lists(FIELDS | st.text("ab:!.[]>0", max_size=5), max_size=8).map("".join))
def test_a_template_a_role_may_save_only_ever_holds_its_own_text_and_the_names(template: str) -> None:
    context: Final = {"tool_name": "delete_repo", "rule_id": "99999"}
    guardrail: Final = ToolPermissionGuardrail(
        guardrail_name="g", rules=[], default_action="deny", violation_message_template=template
    )
    rendered: Final = guardrail.render_violation_message(default="refused", context=context)
    filled_in: Final = template.count("{") * len("delete_repo")
    assert _patch({"violation_message_template": template}) == ADMIN or len(rendered) <= max(
        len("refused"), len(template) + filled_in
    )


def _masking(*words: str) -> dict[str, object]:
    return {"blocked_words": [{"keyword": word, "action": "MASK"} for word in words]}


def test_masking_any_part_of_the_mask_itself_needs_an_admin() -> None:
    mask: Final = ContentFilterGuardrail.KEYWORD_REDACTION_STR
    spans: Final = itertools.combinations(range(len(mask) + 1), 2)
    parts: Final = {mask[start:end] for start, end in spans}
    assert {part for part in parts if _patch(_masking(part)) != ADMIN} == set()


@pytest.mark.parametrize("word", ["e", "", "*", "a*", "][", "d][k", "\u212a"])
def test_masking_a_word_that_can_match_the_mask_needs_an_admin(word: str) -> None:
    assert _create({**FILTER, **_masking(word)}) == ADMIN
    assert _patch(_masking("ordinary", word)) == ADMIN
    assert _patch({"blocked_words": [{"keyword": word}]}) == ADMIN
    assert _create({**FILTER, "blocked_words": [{"keyword": word, "action": "BLOCK"}]}) == CREATE


@pytest.mark.parametrize("word", ["weed", "crack", "attack", "dead", "f*ck", "Project X", "[internal]", "s*"])
def test_masking_an_ordinary_word_stays_open_to_a_role(word: str) -> None:
    assert (_create({**FILTER, **_masking(word)}), _patch(_masking(word))) == (CREATE, UPDATE)


@given(
    words=st.lists(st.text("edkcrat[]*xs", max_size=4), min_size=1, max_size=6, unique=True),
    text=st.text("edkcrat[] xs", max_size=20),
)
def test_words_a_role_may_mask_never_grow_the_text_more_than_once_a_character(words: list[str], text: str) -> None:
    allowed: Final = [word for word in words if _patch(_masking(word)) == UPDATE]
    content_filter: Final = ContentFilterGuardrail(guardrail_name="g", **_masking(*allowed))
    answer: Final = asyncio.run(
        content_filter.apply_guardrail(inputs={"texts": [text]}, request_data={}, input_type="request")
    )
    assert len(answer["texts"][0]) <= len(text) * len(ContentFilterGuardrail.KEYWORD_REDACTION_STR)


def test_every_filter_in_the_policy_templates_keeps_an_allowed_format_and_words() -> None:
    templates: Final = json.loads((Path(litellm.__file__).parent / "policy_templates_backup.json").read_text())
    definitions: Final = itertools.chain.from_iterable(each.get("guardrailDefinitions", []) for each in templates)
    saved: Final = [guardrail["litellm_params"] for guardrail in definitions]
    settings: Final = [
        {name: params[name] for name in ("pattern_redaction_format", "blocked_words") if name in params}
        for params in saved
    ]
    assert sum(map(len, settings)) > 0
    assert [each for each in settings if _patch(each) != UPDATE] == []


def test_a_field_outside_the_settings_needs_an_admin() -> None:
    assert _create(FILTER, guardrail_info={"description": "d"}) == CREATE
    assert _create(FILTER, guardrail_id="chosen") == ADMIN


@pytest.mark.parametrize(
    "status, needs", [("active", UPDATE), (None, UPDATE), ("pending_review", ADMIN), ("rejected", ADMIN)]
)
def test_only_a_guardrail_in_use_can_be_patched(status: object, needs: Needs) -> None:
    assert _patch({"default_on": False}, status=status) == needs


def test_a_role_never_renames_a_guardrail() -> None:
    assert (_patch({"default_on": True}), _patch({"default_on": True}, renames=True)) == (UPDATE, ADMIN)


def test_an_operators_own_class_is_patched_only_by_an_admin() -> None:
    assert _patch({"default_on": False}, stored="my_module.Guardrail") == ADMIN


REMOTE: Final = {"guardrail": "generic_guardrail_api", "api_base": "https://guard.example.com"}


@pytest.mark.parametrize("submitted_by", [None, "", "reviewer"])
@pytest.mark.parametrize("approving", [True, False])
def test_nobody_decides_their_own_or_an_unknown_persons_submission(submitted_by: object, approving: bool) -> None:
    assert decide_needs(REMOTE, submitted_by, "reviewer", in_team=False, approving=approving, every_team=False) == ADMIN
    assert decide_needs(REMOTE, "someone", "reviewer", in_team=False, approving=approving, every_team=False) == APPROVE


def test_a_submission_that_will_run_for_every_team_is_an_admins_to_approve() -> None:
    assert decide_needs(REMOTE, "someone", "reviewer", in_team=False, approving=True, every_team=True) == ADMIN
    assert decide_needs(REMOTE, "someone", "reviewer", in_team=False, approving=False, every_team=True) == APPROVE


@pytest.mark.parametrize("caller_id", [None, ""])
@pytest.mark.parametrize("approving", [True, False])
def test_a_caller_nobody_can_name_decides_nothing(caller_id: str | None, approving: bool) -> None:
    assert decide_needs(REMOTE, "someone", caller_id, in_team=False, approving=approving, every_team=False) == ADMIN


@pytest.mark.parametrize(
    "params",
    [
        {"guardrail": "my_module.G"},
        {**REMOTE, "api_key": "os.environ/OPENAI_API_KEY"},
        {**REMOTE, "violation_message_template": "{tool_name:>4000000000}"},
        {**REMOTE, "blocked_words": [{"keyword": "e", "action": "MASK"}]},
        {**REMOTE, "patterns": [{"pattern_type": "regex", "pattern": "(a+)+$", "action": "BLOCK"}]},
    ],
)
def test_a_submission_that_can_harm_the_gateway_is_approved_only_by_an_admin(params: dict[str, object]) -> None:
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=True, every_team=False) == ADMIN
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=False, every_team=False) == APPROVE


@pytest.mark.parametrize("approving", [True, False])
def test_a_member_of_the_submitting_team_cannot_decide_its_submission(approving: bool) -> None:
    assert decide_needs(REMOTE, "someone", "reviewer", in_team=True, approving=approving, every_team=False) == ADMIN


@pytest.mark.parametrize(
    "credential",
    [
        "api_key",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_web_identity_token",
        "client_secret",
        "credentials",
        "auth_token",
        "akto_api_key",
        "singulr_api_key",
        "tracker_api_key",
        "headers",
        "custom_headers",
        "a_setting_nobody_has_classified",
    ],
)
def test_a_credential_or_unclassified_setting_needs_an_admin(credential: str) -> None:
    params: Final = LitellmParams(**FILTER, **{credential: {"x": "v"} if "headers" in credential else "v"})
    assert _create(params) == ADMIN
    assert _patch({credential: "v"}) == ADMIN


@pytest.mark.parametrize(
    "tag, word", [("<sssssssssss>", "s"), ("<sssssssssss>", "s*s"), ("[GONE BY POLICY]", "policy")]
)
def test_a_word_that_matches_the_tag_an_admin_chose_needs_an_admin(tag: str, word: str) -> None:
    stored: Final = {"guardrail": "litellm_content_filter", "keyword_redaction_tag": tag}
    assert patch_needs(_masking(word), None, stored, "active", renames=False) == ADMIN
    assert patch_needs(_masking("unrelated"), None, stored, "active", renames=False) == UPDATE


@pytest.mark.parametrize("word", ["keyword", "redacted", "e*d"])
def test_a_saved_tag_does_not_free_words_that_match_the_default_one(word: str) -> None:
    """The running filter writes the default tag, whatever tag is saved."""
    stored: Final = {"guardrail": "litellm_content_filter", "keyword_redaction_tag": "[GONE BY POLICY]"}
    assert patch_needs(_masking(word), None, stored, "active", renames=False) == ADMIN


@pytest.mark.parametrize(
    "unsafe",
    [
        {"categories": [{"category": "bias", "category_file": "/etc/passwd"}]},
        {"categories": ["/etc/passwd"]},
        {"keyword_redaction_tag": "x" * 5000},
        {"blocked_words_file": "/etc/passwd"},
        {"custom_code": "def apply_guardrail(inputs, request_data, input_type):\n    return allow()"},
    ],
    ids=["category_file", "category_path", "redaction_tag", "words_file", "code"],
)
def test_a_reviewer_cannot_approve_a_file_read_or_a_tag_of_their_own(unsafe: dict[str, object]) -> None:
    params: Final = {**REMOTE, **unsafe}
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=True, every_team=False) == ADMIN
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=False, every_team=False) == APPROVE


@pytest.mark.parametrize("length, needs", [(200, UPDATE), (201, ADMIN)])
def test_a_rule_id_has_a_longest_length(length: int, needs: Needs) -> None:
    """A message template may repeat ``{rule_id}`` many times, once for every refused tool call."""
    rules: Final = {"rules": [{"id": "r" * length, "tool_name": "get", "decision": "deny"}]}
    assert _patch(rules) == needs
    assert _create({**FILTER, **rules}) == (CREATE if needs == UPDATE else ADMIN)


SECRET: Final = "canary-credential"


def _every_setting_of(kind: str) -> dict[str, object]:
    config: Final = guardrail_class_registry[kind].get_config_model()
    names: Final = LitellmParams.model_fields.keys() | (config.model_fields.keys() if config else set())
    return {**{name: SECRET for name in names}, "guardrail": kind, "mode": "pre_call", "default_on": True}


@pytest.mark.parametrize("kind", sorted(guardrail_class_registry))
def test_no_view_of_any_guardrail_type_tells_a_credential(kind: str) -> None:
    info: Final = {"description": "d", "api_key": SECRET, "submitted_by_email": SECRET}
    guardrail: Final = {"litellm_params": _every_setting_of(kind), "guardrail_info": info, "api_key": SECRET}
    assert SECRET not in repr(guardrail_for_role(guardrail))
    reviewed: Final = guardrail_for_role(guardrail, reviewing=True)["litellm_params"]
    assert isinstance(reviewed, dict)
    assert {name for name, value in reviewed.items() if value == SECRET} == set()
    assert "api_base" not in reviewed  # text that is not an address could be anything


_SENT_VALUES: Final = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.sampled_from(["", "fail_open", "fail_closed", "pre_call", "https://guard.example.com", "zqvalue"]),
    st.lists(st.just("x-custom-auth"), max_size=2),
    st.dictionaries(st.just("name"), st.just("zqvalue"), max_size=1),
)
_SETTING_NAMES: Final = sorted({*LitellmParams.model_fields, "extra_headers", "zqunknown"})


@settings(deadline=None, max_examples=500)
@given(extra=st.dictionaries(st.sampled_from(_SETTING_NAMES), _SENT_VALUES, max_size=4))
def test_a_role_approves_only_what_it_was_shown(extra: dict[str, object]) -> None:
    params: Final = {**REMOTE, **extra}
    if decide_needs(params, "someone", "reviewer", in_team=False, approving=True, every_team=False) != APPROVE:
        return
    seen: Final = guardrail_for_role({"litellm_params": params}, reviewing=True)["litellm_params"]
    in_force: Final = {
        name
        for name, value in params.items()
        if value is not None
        and (name not in LitellmParams.model_fields or value != LitellmParams.model_fields[name].get_default())
    }
    assert in_force <= {*seen, "api_key"}


@pytest.mark.parametrize(
    "name", sorted({*LitellmParams.model_fields, "zqunknown"} - {*REMOTE, "api_key", "mode", "default_on"})
)
def test_any_one_setting_a_reviewer_is_not_shown_takes_an_admin_to_approve(name: str) -> None:
    params: Final = {**REMOTE, name: ["zqvalue"]}
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=True, every_team=False) == ADMIN
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=False, every_team=False) == APPROVE


def test_a_setting_left_at_its_default_and_the_submitters_key_do_not_need_an_admin() -> None:
    defaults: Final = {name: field.get_default() for name, field in LitellmParams.model_fields.items()}
    params: Final = {**defaults, **REMOTE, "mode": "pre_call", "api_key": "zqvalue"}
    assert decide_needs(params, "someone", "reviewer", in_team=False, approving=True, every_team=False) == APPROVE


@pytest.mark.parametrize("name", ["submitted_by_user_id", "note", "zqunknown"])
def test_a_role_writes_no_info_it_is_not_shown(name: str) -> None:
    def needs(info: dict[str, object]) -> Needs:
        return patch_needs({}, info, FILTER, "active", renames=False)

    assert needs({name: "zqvalue"}) == ADMIN
    assert needs({"description": "d", "params": [], "team_guardrail": True}) == UPDATE
