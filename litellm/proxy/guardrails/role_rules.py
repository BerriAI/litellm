"""What a role may do to a guardrail, and what it sees of one. Anything not listed needs a proxy admin. No I/O."""

import re
import string
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.untyped import as_fields, is_list, is_mapping
from litellm.proxy.management.roles.permissions import Needs, NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.types.guardrails import LitellmParams, SupportedGuardrailIntegrations

_SHOWN_PARAMS: Final = frozenset({"guardrail", "mode", "default_on"})
# A reviewer judges where a submitted guardrail sends each request.
_SHOWN_PARAMS_TO_REVIEWER: Final = _SHOWN_PARAMS | {"api_base"}
_SHOWN_INFO: Final = frozenset({"description", "params", "team_guardrail"})
_FLAG: Final = TypeAdapter(bool)
# Approved without being shown: the submitter's own credential, sent only to the address the reviewer is shown.
_APPROVED_UNSEEN: Final = frozenset({"api_key"})
_DEFAULTS: Final[Mapping[str, object]] = MappingProxyType(
    {name: field.get_default(call_default_factory=True) for name, field in LitellmParams.model_fields.items()}
)


def _flag(value: object) -> bool | None:
    """How the gateway reads ``default_on``. A team's submission is saved unchecked, so it may be any text."""
    try:
        return _FLAG.validate_python(value)
    except ValidationError:
        return None


def _destination(address: object) -> str | None:
    """The address a reviewer judges, or None when part of it can carry a key."""
    try:
        parts: Final = urlsplit(str(address))
        named: Final = bool(parts.scheme and parts.hostname)
    except ValueError:
        return None
    # A login holding an unescaped "/", "?" or "#" ends the host early, which leaves its "@" in a later part.
    plain: Final = named and not (parts.query or parts.fragment) and "@" not in f"{parts.netloc}{parts.path}"
    return str(address) if plain else None


def _shown_value(name: str, value: object) -> object:
    """``value`` as a role reads it, or None when it is left out."""
    if name == "api_base":
        return _destination(value)
    if name == "default_on":
        return _flag(value)
    return value


def _changed(sent: Mapping[str, object], stored: Mapping[str, object], shown: frozenset[str]) -> Mapping[str, object]:
    """``sent`` without what repeats a value a role reads. A hidden one is never left out, or the answer to a guess at
    it would confirm the guess.
    """
    return {
        name: value
        for name, value in sent.items()
        if not (name in shown and name in stored and value in (stored[name], _shown_value(name, stored[name])))
    }


def changed_params(sent: Mapping[str, object], stored: Mapping[str, object]) -> Mapping[str, object]:
    return _changed(sent, stored, _SHOWN_PARAMS)


def changed_info(sent: Mapping[str, object], stored: Mapping[str, object]) -> Mapping[str, object]:
    return _changed(sent, stored, _SHOWN_INFO)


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
# No quantifier, group or choice, so matching takes time in line with the text.
_PLAIN_TOOL_PATTERN: Final = re.compile(r"\^?[\w\-:/.]*\$?")
# Each "*" in a blocked word doubles the ways a near miss is retried.
_MAX_WILDCARDS: Final = 3
# Settings filled in with str.format(), and the longest text each may hold. A long one is copied for every match.
_TEMPLATES: Final[Mapping[str, int]] = MappingProxyType(
    {"violation_message_template": 1000, "pattern_redaction_format": 100}
)
# What the content filter leaves in place of a masked word, in lower case.
_MASK: Final = "[keyword_redacted]"
# A message template may repeat ``{rule_id}``, and one is filled in for every tool call a rule refuses.
_LONGEST_RULE_ID: Final = 200
_WRITABLE: Final = frozenset({"guardrail_name", "litellm_params", "guardrail_info"})


def _is_one_of(kind: object, kinds: frozenset[str]) -> bool:
    return isinstance(kind, str) and kind in kinds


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


def _entries(value: object) -> Sequence[object]:
    return value if is_list(value) else ()


def _is_plain(pattern: object) -> bool:
    return pattern is None or (isinstance(pattern, str) and _PLAIN_TOOL_PATTERN.fullmatch(pattern.strip()) is not None)


def _can_stall_a_worker(params: Mapping[str, object]) -> bool:
    """Matching runs on every request with no time limit, so an expression of the caller's own needs an admin."""
    return (
        any(
            not is_mapping(entry) or entry.get("pattern_type") != "prebuilt"
            for entry in _entries(params.get("patterns"))
        )
        or any(
            not is_mapping(rule)
            or bool(rule.get("allowed_param_patterns"))
            or not (_is_plain(rule.get("tool_name")) and _is_plain(rule.get("tool_type")))
            for rule in _entries(params.get("rules"))
        )
        or any(
            is_mapping(word) and str(word.get("keyword")).count("*") > _MAX_WILDCARDS
            for word in _entries(params.get("blocked_words"))
        )
    )


def _is_plain_template(template: object, longest: int) -> bool:
    """A width such as ``{tool_name:>4000000000}`` builds text of that size, so only bare names may be filled in."""
    if not isinstance(template, str):
        return not template
    try:
        fields: Final = tuple(string.Formatter().parse(template))
    except ValueError:
        return False
    return len(template) <= longest and all(
        name is None or (name.isidentifier() and not spec and conversion is None)
        for _, name, spec, conversion in fields
    )


def _matches_a_mask(word: object, masks: tuple[str, ...]) -> bool:
    """Words are masked one after another, so one found in an earlier word's mask multiplies the text each time."""
    if not is_mapping(word) or word.get("action") == "BLOCK":
        return False
    keyword: Final = str(word.get("keyword")).lower()
    wild: Final = not set(keyword).isdisjoint("*[]")
    return any(not set(keyword) - set(mask) - {"*"} and (wild or keyword in mask) for mask in masks)


def _can_fill_memory(params: Mapping[str, object], masks: tuple[str, ...]) -> bool:
    return (
        any(not _is_plain_template(params.get(name), longest) for name, longest in _TEMPLATES.items())
        or any(_matches_a_mask(word, masks) for word in _entries(params.get("blocked_words")))
        or any(
            is_mapping(rule) and len(str(rule.get("id"))) > _LONGEST_RULE_ID for rule in _entries(params.get("rules"))
        )
    )


def _only_behavior(params: Mapping[str, object], listed: frozenset[str], masks: tuple[str, ...] = (_MASK,)) -> bool:
    return (
        params.keys() <= listed
        and not _reads_a_file(params)
        and not _names_a_gateway_variable(params)
        and not _can_stall_a_worker(params)
        and not _can_fill_memory(params, masks)
    )


def create_needs(guardrail: Mapping[str, object]) -> Needs:
    sent: Final = as_fields(guardrail.get("litellm_params"))
    params: Final = {name: value for name, value in sent.items() if value is not None}
    allowed: Final = (
        guardrail.keys() <= _WRITABLE
        and _is_one_of(params.get("guardrail"), _LOCAL_TYPES)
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
    # A saved tag may differ from the default one the running filter writes, so words are checked against both.
    masks: Final = (_MASK, str(stored.get("keyword_redaction_tag") or _MASK).lower())
    allowed: Final = (
        not renames
        and status in (None, "active")
        and _is_one_of(stored.get("guardrail"), _BUILT_IN)
        and _only_behavior(sent_params, _BEHAVIOR, masks)
        # A role is not shown the other keys, so it does not write them either.
        and as_fields(sent_info).keys() <= _SHOWN_INFO
        and not _names_a_gateway_variable(sent_info)
    )
    return NeedsPermissions(frozenset({Permission.GUARDRAIL_UPDATE})) if allowed else NeedsProxyAdmin()


def decide_needs(
    params: Mapping[str, object],
    submitted_by: object,
    caller_id: str | None,
    *,
    in_team: bool,
    approving: bool,
    every_team: bool,
) -> Needs:
    """Nobody decides their own submission. An unknown submitter or caller, or anyone in the submitting team, could be
    the same person. ``caller_id`` is the caller's user ID as it is on the key, so None for a key that has no user.
    """
    own: Final = not submitted_by or not caller_id or submitted_by == caller_id or in_team
    # A reviewer approves only what they were shown, so any other setting in force is an admin's to approve.
    needs_an_admin: Final = (
        every_team
        or not _is_one_of(params.get("guardrail"), _BUILT_IN)
        or _names_a_gateway_variable(params)
        or bool(_set_unseen(params))
    )
    if own or (approving and needs_an_admin):
        return NeedsProxyAdmin()
    # Deciding takes the time the submission was last changed, which only reading it gives.
    return NeedsPermissions(frozenset({Permission.GUARDRAIL_SUBMISSION_READ, Permission.GUARDRAIL_SUBMISSION_APPROVE}))


def _set_unseen(params: Mapping[str, object]) -> frozenset[str]:
    """Settings away from their default that a reviewer is not shown."""
    shown: Final = _params_for_role(params, _SHOWN_PARAMS_TO_REVIEWER).keys() | _APPROVED_UNSEEN
    return frozenset(
        name
        for name, value in params.items()
        if name not in shown and value is not None and value != _DEFAULTS.get(name)
    )


def _params_for_role(params: Mapping[str, object], shown: frozenset[str]) -> Mapping[str, object]:
    seen: Final = {
        name: _shown_value(name, value) for name, value in params.items() if name in shown and value is not None
    }
    return {name: value for name, value in seen.items() if value is not None}


def guardrail_for_role(guardrail: Mapping[str, object], *, reviewing: bool = False) -> Mapping[str, object]:
    """``guardrail`` without its settings, so nothing read can be sent back in place of a stored value. ``reviewing``
    also shows where it sends requests.
    """
    shown: Final = _SHOWN_PARAMS_TO_REVIEWER if reviewing else _SHOWN_PARAMS
    info: Final = as_fields(guardrail.get("guardrail_info"))
    return {
        **{name: guardrail.get(name) for name in ("guardrail_id", "guardrail_name", "created_at", "updated_at")},
        "litellm_params": _params_for_role(as_fields(guardrail.get("litellm_params")), shown),
        "guardrail_info": {name: value for name, value in info.items() if name in _SHOWN_INFO},
    }
