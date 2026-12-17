import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from functools import reduce
from typing import Final, TypeAlias

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import validate_url
from litellm.llms.azure_ai.common_utils import AZURE_ENTRA_LITELLM_PARAM_KEYS
from litellm.proxy.agent_endpoints.identity import LEGACY_IDENTITY_MESSAGE, has_legacy_identity
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.types.agents import (
    AgentKillSwitchApiKeyAuth,
    AgentKillSwitchBasicAuth,
    AgentKillSwitchBearerAuth,
    AgentKillSwitchConfig,
    AgentObjectPermission,
    AgentResponse,
    PatchAgentRequest,
)
from litellm.types.proxy.agent_identity import (
    AgentIdentityBinding,
    EntraIdentityConfig,
    OktaIdentityConfig,
    identity_config_model,
)

PROPOSABLE_FIELDS: Final = frozenset(
    ("agent_name", "agent_card_params", "litellm_params", "static_headers", "extra_headers")
)
ADMIN_ONLY_FIELDS: Final = frozenset(
    (
        "identity",
        "enabled",
        "execution_mode",
        "kill_switch",
        "access_group_ids",
        "agent_access_groups",
        "object_permission",
        "tpm_limit",
        "rpm_limit",
        "session_tpm_limit",
        "session_rpm_limit",
    )
)
_WRITER_TYPES: Final = TypeAdapter(PatchAgentRequest)
OBJECT_PERMISSION: Final = TypeAdapter(AgentObjectPermission)
JsonPath: TypeAlias = tuple[str | int, ...]
_GATEWAY_CREDENTIAL_KEYS: Final = AZURE_ENTRA_LITELLM_PARAM_KEYS | {"custom_llm_provider", "litellm_credential_name"}
_CARD_URL: Final = ("agent_card_params", "url")
_CALLED_URLS: Final = (
    _CARD_URL,
    ("litellm_params", "api_base"),
    ("litellm_params", "databricks_oauth", "workspace_url"),
)
_ADMIN_ONLY_PARAMS: Final = (
    "Only a proxy admin can change litellm_params or the card url of an agent whose litellm_params use "
    "custom_llm_provider, litellm_credential_name, Azure Entra credentials, or os.environ/ references"
)


# interface-ok: the snapshot every agent version stores and every proposal is checked against
def agent_config(agent: AgentResponse, *, agent_access_groups: Sequence[str] = ()) -> SnapshotConfig:
    """The legacy groups live on the database row and have no public writer field."""
    fields: Final = agent.model_dump(
        mode="json",
        exclude={"object_permission"} if agent.object_permission is None else None,
        include={
            **dict.fromkeys(PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS, True),
            "object_permission": set(AgentObjectPermission.__annotations__),
        },
    )
    return _as_stored(
        {**fields, "identity": _identity_config(agent.identity), "agent_access_groups": list(agent_access_groups)}
    )


_ROW_OBJECT: Final = TypeAdapter(Mapping[str, object])
_SNAPSHOT: Final = TypeAdapter(SnapshotConfig)


def _only(row: Mapping[str, object], fields: Iterable[str]) -> Mapping[str, object]:
    return {key: row[key] for key in fields if key in row}


def _stored_identity(raw: object) -> Mapping[str, object] | None:
    if not isinstance(raw, Mapping):
        return None
    binding: Final = _ROW_OBJECT.validate_python(raw)
    if not binding.get("active"):
        return None
    if binding.get("provider") in ("microsoft_entra", "okta"):
        return _only(binding, identity_config_model(binding).model_fields)
    return _only(binding, EntraIdentityConfig.model_fields.keys() | OktaIdentityConfig.model_fields.keys())


def _stored_switch(raw: object) -> Mapping[str, object] | None:
    if not isinstance(raw, Mapping):
        return None
    switch: Final = _only(_ROW_OBJECT.validate_python(raw), AgentKillSwitchConfig.model_fields)
    if switch.get("auth") is None:
        return switch
    without_auth: Final = _only(switch, switch.keys() - {"auth"})
    if not isinstance(switch["auth"], Mapping):
        return without_auth
    auth: Final = _ROW_OBJECT.validate_python(switch["auth"])
    kind: Final = auth.get("type")
    if not isinstance(kind, str):
        return without_auth
    fields: Final = {
        "bearer": AgentKillSwitchBearerAuth.model_fields,
        "api_key": AgentKillSwitchApiKeyAuth.model_fields,
        "basic": AgentKillSwitchBasicAuth.model_fields,
    }
    known: Final = _only(auth, fields.get(kind, ("type",)))
    return {**without_auth, "auth": {key: value for key, value in known.items() if isinstance(value, str)}}


def unreadable_agent_config(row: Mapping[str, object]) -> SnapshotConfig:
    """History only. Keep newer values within known config fields, never the whole Prisma row."""
    permission: Final = row.get("object_permission")
    fields: Final = (PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS) - {"identity", "kill_switch", "object_permission"}
    config: Final = {
        **_only(row, fields),
        "identity": _stored_identity(row.get("identity")),
        "kill_switch": _stored_switch(row.get("kill_switch")),
        **(
            {"object_permission": _only(_ROW_OBJECT.validate_python(permission), AgentObjectPermission.__annotations__)}
            if isinstance(permission, Mapping)
            else {}
        ),
    }
    return _as_stored(_SNAPSHOT.validate_python(config))


def _as_stored(config: SnapshotConfig) -> SnapshotConfig:
    """The writer and Prisma round-trip nullable collections as empty containers."""
    return {
        **config,
        "static_headers": config.get("static_headers") or {},
        "litellm_params": config.get("litellm_params") or {},
        "extra_headers": config.get("extra_headers") or [],
        "access_group_ids": config.get("access_group_ids") or [],
    }


def _identity_config(binding: AgentIdentityBinding | None) -> JsonValue:
    if binding is None or not binding.active:
        return None
    model: Final = identity_config_model(binding.model_dump())
    return binding.model_dump(mode="json", include=set(model.model_fields))


NEW_AGENT_CONFIG: Final = agent_config(AgentResponse(agent_id="", agent_name="", agent_card_params={}))


def same_json(left: JsonValue, right: JsonValue) -> bool:
    """Compare JSON objects independent of key order, keeping booleans distinct from numbers."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def hidden_agent_changes(proposed: SnapshotConfig, live: SnapshotConfig) -> tuple[str, ...]:
    """Only disclose which settings differ. Both header maps can be null after redaction."""
    fields: Final = ("static_headers", "extra_headers", "identity", "kill_switch", "object_permission")
    return tuple(field for field in fields if not same_json(proposed.get(field), live.get(field)))


def unrestored_fields(
    stored: SnapshotConfig, written: SnapshotConfig, fields: Iterable[str] | None = None
) -> tuple[str, ...]:
    compared: Final = stored.keys() | written.keys() if fields is None else fields
    return tuple(sorted(field for field in compared if _stored_value(field, stored) != _stored_value(field, written)))


def _stored_value(field: str, config: SnapshotConfig) -> str:
    value: Final = config.get(field)
    if field == "object_permission" and value is not None:
        return json.dumps(OBJECT_PERMISSION.validate_python(value), sort_keys=True)
    return json.dumps(value, sort_keys=True)


# interface-ok: the one check every proposed agent change passes; validate_url resolves DNS, so call it off the loop
def apply_change(live: SnapshotConfig, change: Mapping[str, JsonValue]) -> SnapshotConfig | Refusal:
    """Merge a team's change onto the live config (NEW_AGENT_CONFIG for a create), or say why it is refused."""
    unknown: Final = sorted(change.keys() - PROPOSABLE_FIELDS - ADMIN_ONLY_FIELDS)
    if unknown:
        return Refusal(status_code=400, detail=f"Unknown agent fields: {', '.join(unknown)}")
    admin_only: Final = sorted(
        field for field in change.keys() & ADMIN_ONLY_FIELDS if not same_json(change[field], live.get(field))
    )
    if admin_only:
        return Refusal(status_code=400, detail=f"Only a proxy admin can change: {', '.join(admin_only)}")
    changed: Final = {
        field: change[field]
        for field in change.keys() & PROPOSABLE_FIELDS
        if not same_json(change[field], live.get(field))
    }
    try:
        _WRITER_TYPES.validate_python(changed, strict=True)
    except ValidationError as e:
        invalid: Final = sorted({str(error["loc"][0]) for error in e.errors()})
        return Refusal(status_code=400, detail=f"Invalid agent fields: {', '.join(invalid)}")
    params: Final = changed.get("litellm_params")
    if isinstance(params, dict) and has_legacy_identity(params):
        return Refusal(status_code=400, detail=LEGACY_IDENTITY_MESSAGE)
    merged: Final = {**live, **changed}
    moves_calls: Final = "litellm_params" in changed or _field(merged.get("agent_card_params"), "url") != _field(
        live.get("agent_card_params"), "url"
    )
    if (live is NEW_AGENT_CONFIG or "agent_name" in changed) and not merged.get("agent_name"):
        return Refusal(status_code=400, detail="agent_name is required")
    with_references: Final = sorted(field for field, value in changed.items() if _has_env_reference(value))
    if with_references:
        return Refusal(
            status_code=400, detail=f"{', '.join(with_references)} may not reference gateway environment variables"
        )
    url_refusal: Final = validate_changed_destinations(live, merged)
    if url_refusal is not None:
        return url_refusal
    merged_params: Final = merged.get("litellm_params")
    if moves_calls and (_GATEWAY_CREDENTIAL_KEYS & _set_keys(merged_params) or _has_env_reference(merged_params)):
        return Refusal(status_code=400, detail=_ADMIN_ONLY_PARAMS)
    return deepcopy(_as_stored(merged))


def validate_changed_destinations(live: SnapshotConfig, config: SnapshotConfig) -> Refusal | None:
    """Recheck replaced model settings. A card description edit keeps the existing destination."""
    card_url_changed: Final = _called_url(live, _CARD_URL) != _called_url(config, _CARD_URL)
    params_changed: Final = not same_json(live.get("litellm_params"), config.get("litellm_params"))
    refusals: Final = (
        _check_url(".".join(path), _called_url(config, path))
        for path in _CALLED_URLS
        if (card_url_changed if path == _CARD_URL else params_changed)
    )
    return next((refusal for refusal in refusals if refusal is not None), None)


def _check_url(field: str, url: JsonValue) -> Refusal | None:
    if url is None:
        return None
    if not isinstance(url, str):
        return Refusal(status_code=400, detail=f"{field} must be a string")
    try:
        validate_url(url)
    except ValueError as e:
        return Refusal(status_code=400, detail=f"{field}: {e}")
    return None


def _called_url(config: SnapshotConfig, path: tuple[str, ...]) -> JsonValue:
    url: Final = _at(config, path)
    return None if path == _CARD_URL and url == "" else url


def _at(config: SnapshotConfig, path: tuple[str, ...]) -> JsonValue:
    top: Final[JsonValue] = dict(config)
    return reduce(_field, path, top)


def _field(value: JsonValue, key: str) -> JsonValue:
    return value.get(key) if isinstance(value, dict) else None


def _set_keys(value: JsonValue) -> frozenset[str]:
    return frozenset(key for key, child in value.items() if child) if isinstance(value, dict) else frozenset()


def _has_env_reference(value: JsonValue) -> bool:
    return any(isinstance(leaf, str) and leaf.startswith("os.environ/") for _, leaf in json_leaves(value))


def json_leaves(value: JsonValue) -> Iterator[tuple[JsonPath, JsonValue]]:
    pending: Final[list[tuple[JsonPath, JsonValue]]] = [((), value)]  # mutable-ok: the walk's work list
    while pending:
        path, node = pending.pop()
        if isinstance(node, dict):
            pending.extend(((*path, key), child) for key, child in node.items())
        elif isinstance(node, list):
            pending.extend(((*path, index), child) for index, child in enumerate(node))
        else:
            yield path, node
