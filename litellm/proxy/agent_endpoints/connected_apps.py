from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, TypeAlias
from urllib.parse import quote

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy.auth.connected_app_admission import (
    ConnectedAdmissionError,
    ConnectedDecision,
    verify_connected_resource,
)
from litellm.proxy.auth.connected_app_oauth import configured_issuer, repository
from litellm.types.agents import AgentResponse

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


async def connected_agents(decision: ConnectedDecision, agent_id: str | None = None) -> tuple[AgentResponse, ...]:
    try:
        async with repository().transaction() as tx:
            rows: Final = await tx.query_raw(
                """WITH principal AS (
                       SELECT u.object_permission_id AS user_permission, t.object_permission_id AS team_permission,
                              t.access_group_ids, t.team_id
                       FROM "LiteLLM_UserTable" u LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = $2
                       WHERE u.user_id = $1
                   ),
                   grants AS (
                       SELECT up.agents AS user_agents, up.agent_access_groups AS user_groups,
                              tp.agents AS team_agents, tp.agent_access_groups AS team_groups,
                              ARRAY(SELECT unnest(g.access_agent_ids) FROM "LiteLLM_AccessGroupTable" g
                                    WHERE g.access_group_id = ANY(p.access_group_ids)
                                       OR p.team_id = ANY(g.assigned_team_ids)) AS unified_team_agents
                       FROM principal p
                       LEFT JOIN "LiteLLM_ObjectPermissionTable" up ON up.object_permission_id = p.user_permission
                       LEFT JOIN "LiteLLM_ObjectPermissionTable" tp ON tp.object_permission_id = p.team_permission
                   )
                   SELECT to_jsonb(a) AS agent
                   FROM "LiteLLM_AgentsTable" a CROSS JOIN grants g
                   CROSS JOIN LATERAL (
                       SELECT COALESCE(a.agent_id = ANY(g.user_agents)
                                  OR a.agent_access_groups && g.user_groups, false) AS user_allowed,
                              COALESCE(a.agent_id = ANY(g.team_agents)
                                  OR a.agent_access_groups && g.team_groups, false)
                                  OR a.agent_id = ANY(g.unified_team_agents) AS team_allowed,
                              COALESCE(cardinality(g.user_agents), 0)
                                  + COALESCE(cardinality(g.user_groups), 0) > 0 AS user_scoped,
                              COALESCE(cardinality(g.team_agents), 0) + COALESCE(cardinality(g.team_groups), 0)
                                  + COALESCE(cardinality(g.unified_team_agents), 0) > 0 AS team_scoped
                   ) access
                   WHERE ($3::text IS NULL OR a.agent_id = $3)
                     AND a.enabled AND NOT a.identity_managed
                     AND (access.user_allowed OR access.team_allowed)
                     AND (NOT access.user_scoped OR access.user_allowed)
                     AND (NOT access.team_scoped OR access.team_allowed)
                   ORDER BY a.agent_id""",
                decision.record["user_id"],
                decision.record["team_id"],
                agent_id,
            )
            agents: Final = tuple(AgentResponse.model_validate(row["agent"]) for row in rows)
    except Exception as exc:
        raise ConnectedAdmissionError("gateway_policy_unavailable", 503) from exc
    await verify_connected_resource(decision)
    return agents


async def connected_agent(decision: ConnectedDecision, agent_id: str) -> AgentResponse:
    agents: Final = await connected_agents(decision, agent_id)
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
