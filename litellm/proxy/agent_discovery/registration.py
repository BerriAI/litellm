import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, TypeAlias
from urllib.parse import unquote, urlsplit

import httpx
import psycopg
from pydantic import ValidationError

from litellm.a2a_protocol.litellm_completion_bridge.handler import bridge_model_name
from litellm.llms.azure_ai.common_utils import FOUNDRY_ROUTE_SUFFIX, foundry_project_root
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.agents import AgentResponse

from .contracts import DiscoverySource
from .database import Connection


@dataclass(frozen=True, slots=True)
class Target:
    params: Mapping[str, object]
    card_url: object = None
    readable: bool = True

    @property
    def api_base(self) -> object:
        # The A2A bridge pins an explicit api_base ahead of the card URL.
        return self.params.get("api_base", self.card_url)


Targets: TypeAlias = Mapping[str, Target]


def _database_target(row: Mapping[str, object]) -> Target:
    from litellm.proxy.agent_endpoints.agent_registry import parse_agent_litellm_params

    try:
        agent: Final = AgentResponse.model_validate(row)
    except ValidationError:
        card: Final = parse_agent_litellm_params(row.get("agent_card_params"))
        return Target(parse_agent_litellm_params(row.get("litellm_params")), card.get("url"), readable=False)
    return Target(agent.litellm_params or {}, agent.agent_card_params.get("url"))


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
    # The registry uses the first configured name unless the database owns it.
    configured: Final = {
        alias: Target(parse_agent_litellm_params(entry.get("litellm_params")), card.get("url"))
        for entry in reversed(global_agent_registry.config_agents)
        if (alias := entry.get("agent_name")) and (card := entry.get("agent_card_params"))
    }
    return {**configured, **{str(row["agent_name"]): _database_target(row) for row in rows}}


def _foundry_scope(source: DiscoverySource, endpoint: object) -> bool | None:
    if not isinstance(endpoint, str):
        return None
    try:
        base: Final = httpx.URL(endpoint)
        raw: Final = urlsplit(endpoint)
    except (httpx.InvalidURL, ValueError):
        return None
    if base.scheme != "https" or raw.netloc.lower() != base.host or "#" in endpoint:
        return None
    account: Final = re.fullmatch(r"([\w-]+)\.services\.ai\.azure\.com", base.host)
    root: Final = foundry_project_root(base)
    if not account or len(root) != 3:
        return None
    if raw.path != base.path or not FOUNDRY_ROUTE_SUFFIX.fullmatch(raw.path.removesuffix("/")):
        return None
    try:
        target: Final = DiscoverySource.model_validate(
            {**source.model_dump(), "account": account[1], "project": root[2]}
        )
    except ValidationError:
        return None
    if target.scope != source.scope and target.quota == source.quota:
        return None
    return target.scope == source.scope


_MODEL_PREFIX: Final = {
    "aws_agentcore": "bedrock/agentcore/",
    "azure_foundry": "azure_ai/agents/",
    "vertex_ai": "vertex_ai/agent_engine/",
}


def _url_may_match(source: DiscoverySource, external_id: str, endpoint: object) -> bool:
    url: Final = unquote(str(endpoint or ""))
    if source.provider == "azure_foundry":
        host: Final = rf"(?<![\w.-]){source.account}\.(?:[\w-]+\.)*azure\.com"
        return re.search(host, url, re.IGNORECASE) is not None
    parts: Final = 2 if source.provider == "vertex_ai" else 1
    return "/".join(external_id.split("/")[-parts:]) in url


def _match(source: DiscoverySource, external_id: str, target: Target) -> bool | None:
    params: Final = target.params
    configured: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(configured, str | None) or not isinstance(provider, str | None):
        return None
    model: Final = bridge_model_name(params)
    named: Final = model.startswith(_MODEL_PREFIX[source.provider])
    matched: Final = _model_match(source, external_id, model, target) if named else False
    if named and provider:
        return matched
    if matched is not False:
        return None
    # LiteLLM ignores the model and calls the card URL when no provider is set. A URL proves no match, but can hide one.
    urls: Final = (target.card_url, params.get("api_base"))
    return None if any(_url_may_match(source, external_id, url) for url in urls) else False


def _model_match(source: DiscoverySource, external_id: str, model: str, registered: Target) -> bool | None:
    params: Final = registered.params
    if source.provider == "aws_agentcore":
        arn: Final = model.removeprefix("bedrock/agentcore/")
        if arn == external_id:
            return True
        # A longer ARN can name one endpoint of this runtime.
        return False if arn.startswith("arn:") and not arn.startswith(external_id) else None
    if source.provider == "azure_foundry":
        name: Final = model.split("/", 2)[2].partition(":")[0]
        if name.startswith("asst_") or name != external_id.removeprefix(source.scope + "/"):
            return False
        return _foundry_scope(source, registered.api_base)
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


def _alias(source: DiscoverySource, external_id: str, alias: str, target: Target) -> str | None:
    """Empty rules the alias out. None means we cannot rule it out."""
    matched: Final = _match(source, external_id, target)
    if not target.readable:
        return "" if target.params.get("model") and matched is False else None
    return _label(alias, target.params) if matched else None if matched is None else ""


def registration(source: DiscoverySource, external_id: str, targets: Targets | None, fresh: bool) -> str:
    if targets is None:
        return "Unknown. Registration lookup unavailable"
    results: Final = tuple(_alias(source, external_id, alias, target) for alias, target in targets.items())
    aliases: Final = sorted(alias for alias in results if alias)
    if aliases:
        return "Registered as " + ", ".join(aliases)
    if None in results:
        return "Unknown. Unresolved registration"
    return "No matching registration" if fresh else "Unknown. Stale source"


def _label(alias: str, params: Mapping[str, object]) -> str:
    model: Final = bridge_model_name(params)
    version: Final = model.partition(":")[2]
    if model.startswith("azure_ai/agents/") and version:
        return f"{alias} (version {version})"
    return alias
