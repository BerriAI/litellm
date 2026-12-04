from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, TypeAlias
from urllib.parse import quote

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler, RestrictedAgentAccess
from litellm.proxy.auth.connected_app_admission import ConnectedAdmissionError
from litellm.proxy.auth.connected_app_oauth import configured_issuer
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.table_repositories import AgentsRepository
from litellm.types.agents import AgentResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_Text: TypeAlias = Annotated[str, StringConstraints(min_length=1)]


class _WireObject(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _Part(_WireObject):
    kind: Literal["text"]
    text: _Text


class _Message(_WireObject):
    kind: Literal["message"]
    role: Literal["user"]
    messageId: _Text
    parts: Annotated[Sequence[_Part], Field(min_length=1)]


class _Params(_WireObject):
    message: _Message


class ConnectedSend(_WireObject):
    jsonrpc: Literal["2.0"]
    id: _Text | int
    method: Literal["message/send"]
    params: _Params


async def validate_connected_send(request: Request) -> ConnectedSend:
    if request.query_params:
        raise ConnectedAdmissionError("invalid_request", 400)
    try:
        return ConnectedSend.model_validate_json(await request.body())
    except ValidationError as exc:
        raise ConnectedAdmissionError("invalid_request", 400) from exc


async def connected_agents(auth: UserAPIKeyAuth, agent_id: str | None = None) -> tuple[AgentResponse, ...]:
    from litellm.proxy.proxy_server import prisma_client

    try:
        permission: Final = await MCPRequestHandler.key_object_permission_hydrated(auth)
        if auth.object_permission_id is not None and permission is None:
            raise ConnectedAdmissionError("gateway_policy_unavailable", 503)
        auth.apply_object_permission(permission)
        access: Final = await AgentRequestHandler.resolve_agent_access(auth)
        table: Final = AgentsRepository(prisma_client).table
        if isinstance(access, RestrictedAgentAccess):
            selected: Final = sorted(
                access.agent_ids if agent_id is None else access.agent_ids.intersection((agent_id,))
            )
            rows = (
                await find_many_in(table, "agent_id", selected, where={"enabled": True, "identity_managed": False})
                if selected
                else ()
            )
        elif agent_id is None:
            rows = await table.find_many(where={"enabled": True, "identity_managed": False})
        else:
            rows = await table.find_many(where={"enabled": True, "identity_managed": False, "agent_id": agent_id})
        agents: Final = tuple(
            AgentResponse.model_validate(row.model_dump()) for row in sorted(rows, key=lambda row: row.agent_id)
        )
    except ConnectedAdmissionError:
        raise
    except Exception as exc:
        raise ConnectedAdmissionError("gateway_policy_unavailable", 503) from exc
    return agents


async def connected_agent(auth: UserAPIKeyAuth, agent_id: str) -> AgentResponse:
    agents: Final = await connected_agents(auth, agent_id)
    if not agents:
        raise ConnectedAdmissionError("gateway_permission_denied", 403)
    return agents[0]


def _send_path(agent_id: str) -> str:
    return f"/a2a/{quote(agent_id, safe='')}"


def connected_agent_card(agent: AgentResponse) -> Mapping[str, object]:
    raw: Final[Mapping[str, object]] = agent.agent_card_params
    skill_items: Final = as_object_list(raw.get("skills")) or ()
    return {
        "protocolVersion": "0.3.0",
        "name": raw.get("name") or agent.agent_name,
        "description": raw.get("description") or "",
        "url": configured_issuer() + _send_path(agent.agent_id),
        "version": raw.get("version") or "",
        "capabilities": {"streaming": False, "pushNotifications": False, "stateTransitionHistory": False},
        "defaultInputModes": raw.get("defaultInputModes") or [],
        "defaultOutputModes": raw.get("defaultOutputModes") or [],
        "skills": [
            {
                key: val
                for key, val in skill.items()
                if key in {"id", "name", "description", "tags", "examples", "inputModes", "outputModes"}
            }
            for item in skill_items
            if (skill := as_str_mapping(item)) is not None
        ],
        "preferredTransport": "JSONRPC",
    }


def connected_agent_entry(agent: AgentResponse) -> Mapping[str, object]:
    card: Final = connected_agent_card(agent)
    return {
        "agent_id": agent.agent_id,
        "name": card["name"],
        "description": agent.agent_card_params.get("description"),
        "card_url": f"{_send_path(agent.agent_id)}/.well-known/agent-card.json",
        "capabilities": card["capabilities"],
        "skills": card["skills"],
    }


def connected_send_response(request_id: str | int, response: Mapping[str, object]) -> Mapping[str, object]:
    error: Final = as_str_mapping(response.get("error"))
    result: Final = as_str_mapping(response.get("result"))
    rpc: Final = {"jsonrpc": "2.0", "id": request_id}
    if error is not None and type(error.get("code")) is int:
        return {**rpc, "error": {"code": error["code"], "message": "Agent could not complete the request"}}
    if result is not None and result.get("kind") in ("task", "message"):
        return {**rpc, "result": dict(result)}
    return {**rpc, "error": {"code": -32603, "message": "Agent returned an invalid response"}}
