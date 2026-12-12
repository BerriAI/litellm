import json
from collections.abc import Iterator, Mapping
from functools import reduce
from typing import Final, TypeAlias

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import validate_url
from litellm.llms.azure_ai.common_utils import AZURE_ENTRA_LITELLM_PARAM_KEYS
from litellm.proxy.agent_endpoints.identity import LEGACY_IDENTITY_MESSAGE, has_legacy_identity
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.types.agents import AgentObjectPermission, AgentResponse, PatchAgentRequest
from litellm.types.proxy.agent_identity import AgentIdentityBinding, identity_config_model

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
        "object_permission",
        "tpm_limit",
        "rpm_limit",
        "session_tpm_limit",
        "session_rpm_limit",
    )
)
_WRITER_TYPES: Final = TypeAdapter(PatchAgentRequest)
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
def agent_config(agent: AgentResponse) -> SnapshotConfig:
    """Every field the agent writers accept, in the form they accept it; no usage or timestamps."""
    return {
        **agent.model_dump(
            mode="json",
            include={
                **dict.fromkeys(PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS, True),
                "object_permission": set(AgentObjectPermission.__annotations__),
            },
        ),
        "identity": _identity_config(agent.identity),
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
        _WRITER_TYPES.validate_python(changed)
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
    if not merged.get("agent_name"):
        return Refusal(status_code=400, detail="agent_name is required")
    with_new_references: Final = sorted(
        field for field, value in changed.items() if _env_references(value) - _env_references(live.get(field))
    )
    if with_new_references:
        return Refusal(
            status_code=400, detail=f"{', '.join(with_new_references)} may not reference gateway environment variables"
        )
    refusals: Final = (
        _check_url(".".join(path), _called_url(merged, path))
        for path in _CALLED_URLS
        if _called_url(merged, path) != _called_url(live, path)
    )
    url_refusal: Final = next((refusal for refusal in refusals if refusal is not None), None)
    if url_refusal is not None:
        return url_refusal
    merged_params: Final = merged.get("litellm_params")
    if moves_calls and (_GATEWAY_CREDENTIAL_KEYS & _set_keys(merged_params) or _env_references(merged_params)):
        return Refusal(status_code=400, detail=_ADMIN_ONLY_PARAMS)
    return merged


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


def _env_references(value: JsonValue) -> frozenset[tuple[JsonPath, str]]:
    return frozenset(
        (path, leaf) for path, leaf in json_leaves(value) if isinstance(leaf, str) and leaf.startswith("os.environ/")
    )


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
