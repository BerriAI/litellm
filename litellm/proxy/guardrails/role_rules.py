"""What a role may do to a guardrail, and what it sees of one. Anything not listed needs a proxy admin. No I/O."""

from collections.abc import Iterable, Mapping
from typing import Final

from pydantic import BaseModel

from litellm.proxy.management.roles.authorize import Needs, NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management.roles.untyped import is_list, is_mapping
from litellm.types.guardrails import SupportedGuardrailIntegrations

HIDDEN: Final = "[hidden]"
_ENVIRONMENT_REFERENCE: Final = "os.environ/"
_BUILT_IN: Final = frozenset(integration.value for integration in SupportedGuardrailIntegrations)

# These check text inside the gateway: no address, no credential, no file, no code.
_LOCAL_TYPES: Final = frozenset(
    {
        SupportedGuardrailIntegrations.HIDE_SECRETS.value,
        SupportedGuardrailIntegrations.LITELLM_CONTENT_FILTER.value,
        SupportedGuardrailIntegrations.TOOL_PERMISSION.value,
        SupportedGuardrailIntegrations.BLOCK_CODE_EXECUTION.value,
    }
)
_BEHAVIOR: Final = frozenset(
    {
        "mode",
        "default_on",
        "stream_scope",
        "logging_only_scope",
        "logging_only_continue_on_input_failure",
        "mcp_block_behavior",
        "experimental_use_latest_role_message_only",
        "only_scan_new_messages",
        "skip_system_message_in_guardrail",
        "skip_tool_message_in_guardrail",
        "scan_only_tool_results",
        "scan_tool_descriptions_as_text",
        "scan_tool_calls_as_text",
        "mask_request_content",
        "mask_response_content",
        "violation_message_template",
        "end_session_after_n_fails",
        "on_violation",
        "realtime_violation_message",
        "patterns",
        "blocked_words",
        "categories",
        "severity_threshold",
        "pattern_redaction_format",
        "keyword_redaction_tag",
        "rules",
        "default_action",
        "on_disallowed_action",
        "blocked_languages",
        "action",
        "confidence_threshold",
        "detect_execution_intent",
    }
)
_CATEGORY_KEYS: Final = frozenset({"category", "enabled", "action", "severity_threshold"})
_WRITABLE: Final = frozenset({"guardrail_name", "litellm_params", "guardrail_info"})
_SHOWN_PARAMS: Final = frozenset({"guardrail", "mode", "default_on"})
_SHOWN_INFO: Final = frozenset({"description", "params", "team_guardrail"})


def _names_a_gateway_variable(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().startswith(_ENVIRONMENT_REFERENCE)
    if is_mapping(value):
        return any(map(_names_a_gateway_variable, value.values()))
    return is_list(value) and any(map(_names_a_gateway_variable, value))


def _reads_a_file(params: Mapping[str, object]) -> bool:
    categories: Final = params.get("categories")
    return is_list(categories) and any(
        not is_mapping(category) or not category.keys() <= _CATEGORY_KEYS for category in categories
    )


def _only_behavior(params: Mapping[str, object], listed: frozenset[str]) -> bool:
    return params.keys() <= listed and not _reads_a_file(params) and not _names_a_gateway_variable(params)


def as_fields(value: object) -> Mapping[str, object]:
    """The settings a caller sent or a row holds. One sent as null is kept: it clears what is stored."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)
    return {str(key): item for key, item in value.items()} if is_mapping(value) else {}


def create_needs(guardrail: Mapping[str, object]) -> Needs:
    sent: Final = as_fields(guardrail.get("litellm_params"))
    params: Final = {name: value for name, value in sent.items() if value is not None}
    allowed: Final = (
        guardrail.keys() <= _WRITABLE
        and params.get("guardrail") in _LOCAL_TYPES
        and _only_behavior(params, _BEHAVIOR | {"guardrail"})
        and not _names_a_gateway_variable(guardrail.get("guardrail_info"))
    )
    return NeedsPermissions(frozenset({Permission.GUARDRAIL_CREATE})) if allowed else NeedsProxyAdmin()


def patch_needs(
    sent_params: Mapping[str, object], sent_info: object, stored: Mapping[str, object], status: object, *, renames: bool
) -> Needs:
    """``stored`` is the guardrail's saved settings. A custom class is the operator's code, so it stays theirs.

    Keys and teams select a guardrail by name, so a new name would switch it off for them without an error.
    """
    allowed: Final = (
        not renames
        and status in (None, "active")
        and stored.get("guardrail") in _BUILT_IN
        and _only_behavior(sent_params, _BEHAVIOR)
        and not _names_a_gateway_variable(sent_info)
    )
    return NeedsPermissions(frozenset({Permission.GUARDRAIL_UPDATE})) if allowed else NeedsProxyAdmin()


def decide_needs(
    params: Mapping[str, object], submitted_by: object, caller_id: str | None, *, approving: bool
) -> Needs:
    """Nobody decides their own submission, and an unknown submitter could be the reviewer."""
    own: Final = not submitted_by or submitted_by == caller_id
    reaches_the_gateway: Final = params.get("guardrail") not in _BUILT_IN or _names_a_gateway_variable(params)
    if own or (approving and reaches_the_gateway):
        return NeedsProxyAdmin()
    return NeedsPermissions(frozenset({Permission.GUARDRAIL_APPROVE}))


def shown_params(params: Mapping[str, object]) -> Mapping[str, object]:
    """A team's submission is saved unchecked, so its ``default_on`` may be text, which the answer cannot hold."""
    shown: Final = {name: value for name, value in params.items() if name in _SHOWN_PARAMS and value is not None}
    return {name: value for name, value in shown.items() if name != "default_on" or isinstance(value, bool)}


def params_for_role(params: Mapping[str, object], also_shown: Iterable[str] = ()) -> Mapping[str, object]:
    shown: Final = _SHOWN_PARAMS.union(also_shown)
    return {name: value if name in shown else HIDDEN for name, value in params.items() if value is not None}


def info_for_role(info: object) -> Mapping[str, object]:
    return {name: value for name, value in as_fields(info).items() if name in _SHOWN_INFO}


def guardrail_for_role(guardrail: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **{name: guardrail.get(name) for name in ("guardrail_id", "guardrail_name", "created_at", "updated_at")},
        "litellm_params": params_for_role(as_fields(guardrail.get("litellm_params"))),
        "guardrail_info": info_for_role(guardrail.get("guardrail_info")),
    }
