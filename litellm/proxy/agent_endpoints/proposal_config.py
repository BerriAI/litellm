from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.a2a.agent_card import normalize_protocol_version
from litellm.proxy.agent_endpoints.agent_revision import (
    MAX_SNAPSHOT_NESTING_DEPTH,
    FrozenJsonValue,
    ManagedAgentSnapshot,
    Refused,
    check_proposal_size,
)
from litellm.proxy.agent_endpoints.revision_policy import (
    DestinationValidator,
    Projection,
    check_destinations,
    is_protected,
)
from litellm.types.agents import AgentCard

FORBIDDEN_PROPOSAL_FIELDS: Final = frozenset(
    "kill_switch enabled execution_mode identity_managed identity access_group_ids agent_access_groups "
    "object_permission object_permission_id rpm_limit tpm_limit session_rpm_limit session_tpm_limit "
    "version spend agent_id created_by updated_by".split()
)
_EDITABLE: Final = frozenset(("agent_card_params", "litellm_params", "static_headers", "extra_headers"))
_CARD: Final = TypeAdapter(AgentCard)
_MAP: Final = TypeAdapter(dict[str, object])
_ARRAY: Final = TypeAdapter(list[object])
_CARD_FIELDS: Final = frozenset(AgentCard.__annotations__) | {"supportedInterfaces"}
_CARD_REQUIRED: Final = frozenset(
    "name description version capabilities defaultInputModes defaultOutputModes skills".split()
)
_TEXT: Final = frozenset(
    "model custom_llm_provider api_base api_key api_version base_url client_id client_secret workspace_url scope "
    "aws_region_name aws_access_key_id aws_secret_access_key aws_session_token aws_role_name vertex_project "
    "vertex_location vertex_credentials cp4d_host instance_id wxo_agent_id username auth_mode thread_id "
    "agent_card_path a2a_protocol_version".split()
)
_NUMBERS: Final = frozenset(
    "cost_per_query cost_per_second input_cost_per_second output_cost_per_second input_cost_per_token "
    "output_cost_per_token input_cost_per_character output_cost_per_character input_cost_per_query "
    "cache_read_input_token_cost cache_creation_input_token_cost timeout temperature top_p".split()
)
_INTS: Final = frozenset(("max_tokens", "max_retries"))
_BOOLS: Final = frozenset(("drop_params", "stream", "require_trace_id_on_calls_to_agent"))
_MAPS: Final = frozenset(("extra_body", "custom_inputs", "extra_headers", "databricks_oauth"))
_PARAMS: Final = _TEXT | _NUMBERS | _INTS | _BOOLS | _MAPS | {"guardrails"}
_OAUTH: Final = frozenset("client_id client_secret workspace_url scope".split())


class _Invalid(Exception):
    def __init__(self, path: str, code: str = "invalid_field") -> None:
        self.refusal: Final = Refused(400, code, "Check the proposed field and submit again.", path)


def _check_keys(data: Mapping[str, object], allowed: frozenset[str], forbidden: frozenset[str], path: str = "") -> None:
    if extra := data.keys() - allowed:
        key: Final = min(extra)
        raise _Invalid(path + key, "forbidden_field" if key in forbidden else "unknown_field")


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or "\x00" in value or value.strip().startswith(("os.environ/", "oidc/", "aws_kms/")):
        raise _Invalid(path)
    if value == REDACTED_BY_LITELM_STRING:
        raise _Invalid(path, "unresolved_redaction_marker")
    return value


def _merge(
    value: object,
    previous: FrozenJsonValue,
    path: str,
    *,
    protected: bool = False,
    depth: int = 0,
    replace_map: bool = False,
) -> FrozenJsonValue:
    if depth > MAX_SNAPSHOT_NESTING_DEPTH:
        raise _Invalid(path)
    if isinstance(value, Mapping):
        old: Final[Projection] = previous if isinstance(previous, Mapping) else {}
        raw: Final = _MAP.validate_python(value, strict=True)
        keep: Final[Projection] = {} if replace_map else {k: v for k, v in old.items() if k not in raw}
        return {
            **keep,
            **{
                _text(key, path): _merge(
                    item,
                    old.get(key),
                    f"{path}.{key}",
                    depth=depth + 1,
                    protected=protected or is_protected(key) or key == "auth_mode",
                    replace_map=replace_map,
                )
                for key, item in raw.items()
                if item is not None
            },
        }
    if isinstance(value, list):
        items: Final = previous if isinstance(previous, tuple) else ()
        return tuple(
            _merge(
                item,
                items[index] if index < len(items) else None,
                f"{path}[{index}]",
                protected=protected,
                depth=depth + 1,
                replace_map=True,
            )
            for index, item in enumerate(_ARRAY.validate_python(value))
        )
    if isinstance(value, str):
        if value == REDACTED_BY_LITELM_STRING and protected and previous not in (None, value):
            return previous
        return _text(value, path)
    if value is None or isinstance(value, (int, float)):
        return value
    raise _Invalid(path)


def _validate_card(value: object, live: ManagedAgentSnapshot | None) -> None:
    if value is None and live is None:
        return
    if not isinstance(value, Mapping) or (live is not None and not live.agent_card_params):
        raise _Invalid("agent_card_params")
    card: Final = _MAP.validate_python(value, strict=True)
    allowed: Final = _CARD_FIELDS if live is None else frozenset(("description", "url", "skills"))
    _check_keys(card, allowed, _CARD_FIELDS, "agent_card_params.")
    if not card:
        raise _Invalid("agent_card_params", "empty_change")
    if live is None and (not _CARD_REQUIRED.issubset(card) or not {"url", "supportedInterfaces"}.intersection(card)):
        raise _Invalid("agent_card_params")
    if "protocolVersion" in card and normalize_protocol_version(card["protocolVersion"]) is None:
        raise _Invalid("agent_card_params.protocolVersion")
    if "supportedInterfaces" in card:
        interfaces: Final = _ARRAY.validate_python(card["supportedInterfaces"], strict=True)
        for item in interfaces:
            interface = _MAP.validate_python(item, strict=True)
            if not isinstance(interface.get("url"), str) or interface.keys() - {
                "url",
                "protocolVersion",
                "protocolBinding",
                "tenant",
            }:
                raise _Invalid("agent_card_params.supportedInterfaces")
    try:
        checked: Final = _CARD.validate_python(card, strict=True)
    except ValidationError as exc:
        raise _Invalid("agent_card_params") from exc
    for key, child in checked.items():
        if child != card[key]:
            raise _Invalid(f"agent_card_params.{key}", "unknown_field")


def _strings(value: object, path: str) -> None:
    for item in _ARRAY.validate_python(value, strict=True):
        if not _text(item, path).strip():
            raise _Invalid(path)


def _validate_params(value: object) -> None:
    params: Final = _MAP.validate_python(value, strict=True)
    _check_keys(params, _PARAMS, frozenset(("identity", "make_public", "is_public")), "litellm_params.")
    for key, item in params.items():
        field = f"litellm_params.{key}"
        if item is None or (key in _TEXT and isinstance(item, str)):
            continue
        if key in _BOOLS and type(item) is bool:
            continue
        if key in _INTS and type(item) is int and item >= 0:
            continue
        if key in _NUMBERS and isinstance(item, (int, float)):
            if isinstance(item, bool) or item < 0:
                raise _Invalid(field)
            continue
        if key == "guardrails":
            _strings(item, field)
        elif key in _MAPS:
            entries = _MAP.validate_python(item, strict=True)
            if key == "databricks_oauth":
                _check_keys(entries, _OAUTH, frozenset(), field + ".")
            if key in {"extra_headers", "databricks_oauth"} and any(
                v is not None and not isinstance(v, str) for v in entries.values()
            ):
                raise _Invalid(field)
        else:
            raise _Invalid(field)


def _retained(old: FrozenJsonValue, new: FrozenJsonValue, protected: bool = False) -> bool:
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        return any(_retained(old[k], new[k], protected or is_protected(k)) for k in old.keys() & new.keys())
    if isinstance(old, tuple) and isinstance(new, tuple):
        return any(_retained(a, b, protected) for a, b in zip(old, new, strict=False))
    return protected and old is not None and old == new


def retained_secrets(live: ManagedAgentSnapshot | None, new: ManagedAgentSnapshot) -> bool:
    return live is not None and (
        _retained(live.static_headers, new.static_headers, True)
        or _retained(live.litellm_params, new.litellm_params)
        or _retained(live.agent_card_params, new.agent_card_params)
        or bool(set(map(str.lower, live.extra_headers or ())).intersection(map(str.lower, new.extra_headers or ())))
    )


def _prepare(
    live: ManagedAgentSnapshot | None, intent: Mapping[str, object], validate: DestinationValidator | None
) -> ManagedAgentSnapshot | Refused:
    if not intent:
        return Refused(400, "empty_change", "Provide at least one change.", "change")
    try:
        _check_keys(
            intent, _EDITABLE if live else _EDITABLE | {"agent_name"}, FORBIDDEN_PROPOSAL_FIELDS | {"agent_name"}
        )
        base: Final = live or ManagedAgentSnapshot(_text(intent.get("agent_name"), "agent_name"))
        if "agent_card_params" in intent:
            _validate_card(intent["agent_card_params"], live)
        if intent.get("litellm_params") is not None:
            _validate_params(intent["litellm_params"])
        if intent.get("extra_headers") is not None:
            _strings(intent["extra_headers"], "extra_headers")
        editable: Final[Projection] = {
            "static_headers": base.static_headers,
            "extra_headers": base.extra_headers,
            "agent_card_params": base.agent_card_params,
            "litellm_params": base.litellm_params,
        }
        changes: Final = {
            key: _merge(intent[key], editable[key], key, protected=key == "static_headers")
            for key in editable.keys() & intent.keys()
        }
        candidate: Final = replace(base, **changes)
        error: Final = check_destinations(
            live, candidate, carries_secrets=retained_secrets(live, candidate), validate=validate
        )
        return error or check_proposal_size(candidate) or candidate
    except _Invalid as exc:
        return exc.refusal
    except (TypeError, ValueError, OverflowError):
        return Refused(400, "invalid_field", "Invalid agent configuration.", "change")


def prepare_create(
    intent: Mapping[str, object], *, destination_validator: DestinationValidator | None = None
) -> ManagedAgentSnapshot | Refused:
    return _prepare(None, intent, destination_validator)


def prepare_edit(
    live_snapshot: ManagedAgentSnapshot,
    intent: Mapping[str, object],
    *,
    destination_validator: DestinationValidator | None = None,
) -> ManagedAgentSnapshot | Refused:
    return _prepare(live_snapshot, intent, destination_validator)
