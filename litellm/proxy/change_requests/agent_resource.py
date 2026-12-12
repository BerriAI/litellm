import asyncio
import json
from collections.abc import Iterator, Mapping
from typing import Final, TypeAlias

from fastapi import HTTPException
from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import (
    AGENT_INCLUDE,
    agent_version,
    agents_table,
    global_agent_registry,
    parse_agent_litellm_params,
    restore_redacted_litellm_params,
)
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
from litellm.proxy.agent_endpoints.endpoints import merged_agent_card, redact_sensitive_agent_fields
from litellm.proxy.change_requests.agent_config import (
    ADMIN_ONLY_FIELDS,
    NEW_AGENT_CONFIG,
    PROPOSABLE_FIELDS,
    JsonPath,
    apply_change,
    json_leaves,
)
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.proxy.change_requests.versions import Version
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentCard, AgentResponse

_Leaf: TypeAlias = tuple[JsonPath, str]
_CALL_FIELDS: Final = ("litellm_params", "static_headers", "extra_headers")
_MOVED_WITH_HIDDEN_VALUES: Final = (
    "A change to litellm_params, static_headers, extra_headers, or the card url must send the agent's credentials "
    "and headers again"
)
_AGENT_CARD: Final = TypeAdapter(AgentCard)
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


class AgentResource:
    def __init__(self, prisma_client: PrismaClient) -> None:
        self._prisma_client: Final = prisma_client

    async def read(self, caller: UserAPIKeyAuth, agent_id: str) -> Version | Refusal:
        if not await AgentRequestHandler.is_agent_allowed(agent_id=agent_id, user_api_key_auth=caller):
            return Refusal(
                status_code=403,
                detail=f"Agent '{agent_id}' is not allowed for your key/team. Contact proxy admin for access.",
            )
        row: Final = await agents_table(self._prisma_client, use_writer=True).find_unique(
            where={"agent_id": agent_id}, include=AGENT_INCLUDE
        )
        if row is None and global_agent_registry.get_agent_by_id(agent_id) is not None:
            return Refusal(status_code=400, detail=f"Agent {agent_id} is defined in config.yaml; change it there")
        live: Final = None if row is None else agent_version(row)
        return live or Refusal(status_code=404, detail=f"Agent with ID {agent_id} not found")

    async def validate(
        self, agent_id: str, live: Version | None, change: Mapping[str, JsonValue], request_base_url: str
    ) -> SnapshotConfig | Refusal:
        live_config: Final = live.config if live is not None else NEW_AGENT_CONFIG
        shown: Final[SnapshotConfig] = (
            {}
            if live is None
            else self.redact(agent_id, live.config, is_admin=False, request_base_url=request_base_url)
        )
        proposed: Final = _without_echoes(change, live_config, shown)
        card: Final = _merged_card(proposed, agent_id, live_config, _card_url(shown), request_base_url)
        if isinstance(card, Refusal):
            return card
        params: Final = proposed.get("litellm_params")
        restored: Final = (
            {}
            if not isinstance(params, dict)
            else {
                "litellm_params": _JSON_OBJECT.validate_python(
                    to_jsonable_python(
                        restore_redacted_litellm_params(
                            params, parse_agent_litellm_params(live_config.get("litellm_params"))
                        )
                    )
                )
            }
        )
        config: Final = await asyncio.to_thread(apply_change, live_config, {**proposed, **card, **restored})
        if isinstance(config, Refusal) or live is None:
            return config
        sent: Final = _exact(_call_leaves(proposed))
        kept: Final = (self._hidden(agent_id, live_config, request_base_url) & _reach(config)) - sent
        if kept and _reach(config) - kept != _reach(live_config) - kept:
            return Refusal(status_code=400, detail=_MOVED_WITH_HIDDEN_VALUES)
        return config

    def _hidden(self, agent_id: str, config: SnapshotConfig, request_base_url: str) -> frozenset[_Leaf]:
        shown: Final = self.redact(agent_id, config, is_admin=False, request_base_url=request_base_url)
        return _exact(_call_leaves(config)) - _exact(_call_leaves(shown))

    def redact(self, agent_id: str, config: SnapshotConfig, *, is_admin: bool, request_base_url: str) -> SnapshotConfig:
        agent: Final = AgentResponse.model_validate({**config, "agent_id": agent_id, "identity": None})
        shown: Final = redact_sensitive_agent_fields((agent,), is_admin=is_admin, request_base_url=request_base_url)[0]
        return {
            **shown.model_dump(mode="json", include=set(PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS)),
            "identity": config.get("identity") if is_admin else None,
        }


def _without_echoes(
    change: Mapping[str, JsonValue], live: SnapshotConfig, shown: SnapshotConfig
) -> Mapping[str, JsonValue]:
    return {field: value for field, value in change.items() if not _echoed_field(field, value, live, shown)}


def _echoed_field(field: str, value: JsonValue, live: SnapshotConfig, shown: SnapshotConfig) -> bool:
    if field not in shown:
        return False
    visible: Final = shown[field]
    if field == "litellm_params" and isinstance(value, dict) and isinstance(value.get("is_public"), bool):
        # The agent list adds this flag from public_agent_groups, independently of the stored params.
        params: Final = visible if isinstance(visible, dict) else {}
        return value == {**params, "is_public": value["is_public"]}
    return value == visible and visible != live.get(field)


def _merged_card(
    change: Mapping[str, JsonValue],
    agent_id: str,
    live: SnapshotConfig,
    shown_url: str | None,
    request_base_url: str,
) -> Mapping[str, JsonValue] | Refusal:
    if "agent_card_params" not in change:
        return {}
    card: Final = change["agent_card_params"]
    live_url: Final = _card_url(live)
    upstream: Final = (
        {**card, "url": live_url}
        if isinstance(card, dict) and live_url is not None and card.get("url") in (None, shown_url)
        else card
    )
    try:
        merged: Final = merged_agent_card(
            _AGENT_CARD.validate_python(upstream),
            agent_id=agent_id,
            request_base_url=request_base_url,
            agent_name=_name(change, live),
        )
    except ValidationError as e:
        return Refusal(status_code=400, detail=f"agent_card_params: {e.errors()[0]['msg']}")
    except HTTPException as e:
        return Refusal(status_code=e.status_code, detail=str(e.detail))
    return {"agent_card_params": _JSON_OBJECT.validate_python(merged)}


def _card_url(config: Mapping[str, JsonValue]) -> str | None:
    card: Final = config.get("agent_card_params")
    url: Final = card.get("url") if isinstance(card, dict) else None
    return url if isinstance(url, str) else None


def _reach(config: SnapshotConfig) -> frozenset[_Leaf]:
    return _exact(_call_leaves(config)) | {(("agent_card_params", "url"), json.dumps(_card_url(config)))}


def _call_leaves(config: Mapping[str, JsonValue]) -> Iterator[tuple[JsonPath, JsonValue]]:
    return json_leaves({field: config.get(field) for field in _CALL_FIELDS})


def _exact(leaves: Iterator[tuple[JsonPath, JsonValue]]) -> frozenset[_Leaf]:
    return frozenset((path, json.dumps(value)) for path, value in leaves)


def _name(change: Mapping[str, JsonValue], live: SnapshotConfig) -> str | None:
    name: Final = change.get("agent_name", live.get("agent_name"))
    return name if isinstance(name, str) else None
