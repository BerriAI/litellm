import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, TypeAlias

import httpx
import psycopg
from pydantic import ValidationError

from litellm.a2a_protocol.litellm_completion_bridge.handler import bridge_model_name
from litellm.llms.azure_ai.common_utils import foundry_project_root
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.agents import AgentResponse

from .contracts import Source
from .database import Connection


@dataclass(frozen=True, slots=True)
class Unreadable:
    params: Mapping[str, object]


Target: TypeAlias = Mapping[str, object] | Unreadable
Targets: TypeAlias = Mapping[str, Target]


async def registrations(db: Connection) -> Targets | None:
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry, parse_agent_litellm_params

    try:
        async with db.transaction():
            rows: Final = await (
                await db.execute(
                    """SELECT a.*, to_jsonb(i) AS identity FROM "LiteLLM_AgentsTable" a
                    LEFT JOIN "LiteLLM_AgentIdentity" i USING (agent_id)"""
                )
            ).fetchall()
    except psycopg.Error:
        return None
    targets: Final = dict[str, Target]()
    for row in rows:
        try:
            agent = AgentResponse.model_validate(row)
        except ValidationError:
            targets[str(row["agent_name"])] = Unreadable(parse_agent_litellm_params(row.get("litellm_params")))
        else:
            targets[agent.agent_name] = agent.litellm_params or {}
    for entry in global_agent_registry.config_agents:
        alias = entry.get("agent_name")
        if alias and entry.get("agent_card_params") and alias not in targets:
            targets[alias] = parse_agent_litellm_params(entry.get("litellm_params"))
    return targets


def _match(source: Source, external_id: str, params: Mapping[str, object]) -> bool | None:
    configured: Final = params.get("model")
    if configured is None:
        return False
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(configured, str) or (provider is not None and not isinstance(provider, str)):
        return None
    model: Final = bridge_model_name(params)
    if source.provider == "aws_agentcore":
        if not model.startswith("bedrock/agentcore/"):
            return False
        arn: Final = model.removeprefix("bedrock/agentcore/")
        return arn == external_id if arn.startswith("arn:") else None
    if source.provider == "azure_foundry":
        if not model.startswith("azure_ai/agents/"):
            return False
        name: Final = model.split("/", 2)[2].partition(":")[0]
        if name.startswith("asst_") or name != external_id.removeprefix(source.scope + "/"):
            return False
        try:
            base: Final = httpx.URL(str(params.get("api_base")))
        except httpx.InvalidURL:
            return None
        account: Final = re.fullmatch(r"([\w-]+)\.services\.ai\.azure\.com", base.host)
        root: Final = foundry_project_root(base)
        if not account or (base.scheme, base.port) != ("https", None) or len(root) != 3:
            return None
        scope: Final = f"azure_foundry/{account[1]}/{root[2]}"
        if scope != source.scope and scope.lower() == source.quota:
            return None
        return scope == source.scope
    if not model.startswith("vertex_ai/agent_engine/"):
        return False
    target: Final = model.split("/", 2)[2]
    match: Final = re.fullmatch(r"projects/([^/]+)/locations/([^/]+)/reasoningEngines/(\d+)", target)
    project: Final = match[1] if match else params.get("vertex_project") or params.get("vertex_ai_project")
    location: Final = match[2] if match else VertexBase.explicit_vertex_ai_location(params)
    engine: Final = match[3] if match else target
    if engine != external_id.split("/")[-1]:
        return False
    if not location or not project:
        return None
    if str(project) not in (source.project_number, source.project):
        return False if str(project).isdigit() else None
    return location == source.region


def registration(source: Source, external_id: str, targets: Targets | None, fresh: bool) -> str:
    if targets is None:
        return "Unknown. Registration lookup unavailable"
    aliases: Final = list[str]()
    unresolved = False  # rebind-ok: any ambiguous alias rules out a negative result
    for alias, target in targets.items():
        if isinstance(target, Unreadable):
            if not target.params or _match(source, external_id, target.params) is not False:
                unresolved = True
            continue
        matched = _match(source, external_id, target)
        if matched:
            aliases.append(_label(alias, target))
        elif matched is None:
            unresolved = True
    if aliases:
        return "Registered as " + ", ".join(sorted(aliases))
    if unresolved:
        return "Unknown. Unresolved registration"
    return "No matching registration" if fresh else "Unknown. Stale source"


def _label(alias: str, params: Mapping[str, object]) -> str:
    model: Final = bridge_model_name(params)
    version: Final = model.partition(":")[2]
    if model.startswith("azure_ai/agents/") and version:
        return f"{alias} (version {version})"
    return alias
