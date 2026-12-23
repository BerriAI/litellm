import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias
from urllib.parse import unquote, urlsplit

import httpx
import psycopg
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.a2a_protocol.litellm_completion_bridge.handler import bridge_model_name
from litellm.llms.azure_ai.common_utils import FOUNDRY_ROUTE_SUFFIX, foundry_project_root
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.agents import AgentResponse

from .contracts import VERTEX_ENGINE_ID, DiscoverySource
from .records import Connection


@dataclass(frozen=True, slots=True)
class Target:
    params: Mapping[str, object]
    card_url: object = None
    readable: bool = True

    @property
    def api_base(self) -> object:
        # completion() lets base_url replace api_base, which the A2A bridge pins ahead of the card URL.
        base_url: Final = self.params.get("base_url")
        return base_url if base_url is not None else self.params.get("api_base", self.card_url)


Targets: TypeAlias = Mapping[str, Target]


class RegisteredAgent(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    version: str | None


class Registration(BaseModel):
    """Which LiteLLM agents call a listed cloud agent. `agents` also names those that could not be ruled out."""

    model_config = ConfigDict(frozen=True)
    status: Literal["registered", "not_registered", "unknown"]
    agents: tuple[RegisteredAgent, ...]
    reason: Literal["lookup_unavailable", "unresolved_registration", "stale_source"] | None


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


def _plain_https(endpoint: object) -> httpx.URL | None:
    """The URL, if it is https to a bare host and its path reads the same before and after parsing."""
    if not isinstance(endpoint, str):
        return None
    try:
        base: Final = httpx.URL(endpoint)
        raw: Final = urlsplit(endpoint)
        # Decoded on each read, and malformed punycode raises only here.
        host: Final = base.host
    except (httpx.InvalidURL, ValueError):
        return None
    if base.scheme != "https" or raw.netloc.lower() != host or "#" in endpoint:
        return None
    return base if (raw.path or "/") == base.path else None


def _foundry_scope(source: DiscoverySource, endpoint: object) -> bool | None:
    base: Final = _plain_https(endpoint)
    if base is None:
        return None
    account: Final = re.fullmatch(r"([\w-]+)\.services\.ai\.azure\.com", base.host)
    root: Final = foundry_project_root(base)
    if not account or len(root) != 3:
        return None
    if not FOUNDRY_ROUTE_SUFFIX.fullmatch(base.path.removesuffix("/")):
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


def _calls_something_else(
    source: DiscoverySource, external_id: str, params: Mapping[str, object], endpoint: object
) -> bool:
    """Whether a URL on the source's Azure account certainly does not reach this Foundry agent."""
    url: Final = _plain_https(endpoint)
    if url is None:
        return False
    segments: Final = tuple(url.path.removesuffix("/").split("/")[1:])
    if any(not re.fullmatch(r"[\w.-]+", segment) or segment in (".", "..") for segment in segments):
        return False
    named: Final = frozenset({"projects", "agents", "applications"})
    if url.host == f"{source.account}.services.ai.azure.com":
        match segments:
            case ("api", "projects", project, "agents", agent, "endpoint", "protocols", _, *rest) if not (
                named & {segment.lower() for segment in rest}
            ):
                # Names that differ only in case may be one name.
                name: Final = external_id.removeprefix(source.scope + "/")
                return (project.lower(), agent.lower()) != (str(source.project).lower(), name.lower())
            case _:
                return False
    # An Azure OpenAI resource has no project agents, unless the request itself names one.
    names_an_agent: Final = "agents/" in str(params.get("model")) or any(
        params.get(key) is not None for key in ("agent", "agent_reference", "extra_body")
    )
    return (
        url.host == f"{source.account}.openai.azure.com"
        and not names_an_agent
        and segments[:1] in ((), ("openai",))
        and not named & {segment.lower() for segment in segments}
    )


def _url_may_match(source: DiscoverySource, external_id: str, params: Mapping[str, object], endpoint: object) -> bool:
    url: Final = unquote(str(endpoint or ""))
    if source.provider == "azure_foundry":
        host: Final = rf"(?<![\w.-]){source.account}\.(?:[\w-]+\.)*azure\.com"
        if re.search(host, url, re.IGNORECASE) is None:
            return False
        return not _calls_something_else(source, external_id, params, endpoint)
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
    urls: Final = (target.card_url, params.get("api_base"), params.get("base_url"))
    return None if any(_url_may_match(source, external_id, params, url) for url in urls) else False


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
    match: Final = re.fullmatch(rf"projects/([^/]+)/locations/([^/]+)/reasoningEngines/({VERTEX_ENGINE_ID})", target)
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


def _verdict(source: DiscoverySource, external_id: str, target: Target) -> bool | None:
    """None means we cannot rule the agent out."""
    matched: Final = _match(source, external_id, target)
    if not target.readable:
        return False if target.params.get("model") and matched is False else None
    return matched


def registration(source: DiscoverySource, external_id: str, targets: Targets | None, fresh: bool) -> Registration:
    if targets is None:
        return Registration(status="unknown", agents=(), reason="lookup_unavailable")
    verdicts: Final = {alias: _verdict(source, external_id, target) for alias, target in sorted(targets.items())}
    matched: Final = tuple(_pinned(alias, targets[alias].params) for alias, verdict in verdicts.items() if verdict)
    if matched:
        return Registration(status="registered", agents=matched, reason=None)
    unresolved: Final = tuple(
        RegisteredAgent(name=alias, version=None) for alias, verdict in verdicts.items() if verdict is None
    )
    if unresolved:
        return Registration(status="unknown", agents=unresolved, reason="unresolved_registration")
    if not fresh:
        return Registration(status="unknown", agents=(), reason="stale_source")
    return Registration(status="not_registered", agents=(), reason=None)


def _pinned(alias: str, params: Mapping[str, object]) -> RegisteredAgent:
    model: Final = bridge_model_name(params)
    version: Final = model.partition(":")[2] if model.startswith("azure_ai/agents/") else ""
    return RegisteredAgent(name=alias, version=version or None)
