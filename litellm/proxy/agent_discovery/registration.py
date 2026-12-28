import re
from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from urllib.parse import unquote, urlsplit

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.a2a_protocol.litellm_completion_bridge.handler import bridge_model_name
from litellm.litellm_core_utils.url_utils import validated_url_host
from litellm.llms.azure_ai.common_utils import FOUNDRY_ROUTE_SUFFIX, foundry_project_root
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.proxy.agent_endpoints.agent_fields import SECRET_REFERENCES

from .contracts import VERTEX_ENGINE_ID, DiscoverySource
from .targets import Models, Target, Targets, registrations

__all__: Final = ("Models", "RegisteredAgent", "Registration", "Target", "Targets", "registration", "registrations")
Kind: TypeAlias = Literal["agent", "model"]
_NO_MODELS: Final[Models] = MappingProxyType({})


class RegisteredAgent(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    version: str | None
    kind: Kind = "agent"


class Registration(BaseModel):
    """Which LiteLLM agents and models call a listed cloud agent. `agents` also names those not ruled out."""

    model_config = ConfigDict(frozen=True)
    status: Literal["registered", "not_registered", "unknown"]
    agents: tuple[RegisteredAgent, ...]
    reason: Literal["lookup_unavailable", "unresolved_registration", "stale_source"] | None


def _plain_https(endpoint: object) -> httpx.URL | None:
    """The URL, if it is https to a bare host and its path reads the same before and after parsing."""
    if not isinstance(endpoint, str):
        return None
    try:
        base: Final = httpx.URL(endpoint)
        raw: Final = urlsplit(endpoint)
        host: Final = validated_url_host(base)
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


_PROVIDERS: Final = {
    "aws_agentcore": ("bedrock",),
    "azure_foundry": ("azure", "azure_ai"),
    "vertex_ai": ("vertex_ai",),
}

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
    # An Azure OpenAI resource has no project agents, unless the model names one.
    return (
        url.host == f"{source.account}.openai.azure.com"
        and "agents/" not in str(params.get("model"))
        and segments[:1] in ((), ("openai",))
        and not named & {segment.lower() for segment in segments}
    )


def _account_host(source: DiscoverySource) -> str:
    return rf"(?<![\w.-]){source.account}\.(?:[\w-]+\.)*azure\.com"


def _mentions(source: DiscoverySource, external_id: str) -> Callable[[str], bool]:
    """Whether lowercased text names this cloud agent: its own name or id, and for Foundry its account's host."""
    name: Final = external_id.split("/")[-1].lower()
    foundry: Final = source.provider == "azure_foundry"
    needles: Final = (name, f"{source.account}.") if foundry else (name,)
    host: Final = (_account_host(source),) if foundry else ()
    pattern: Final = re.compile("|".join((rf"(?<![\w-]){re.escape(name)}(?![\w-])", *host)))
    # Most agents name neither, which a substring check settles without the regex.
    return lambda text: any(needle in text for needle in needles) and pattern.search(text) is not None


def _may_be_sent_to(source: DiscoverySource, mentions: Callable[[str], bool], target: Target) -> bool:
    """Whether something other than the model and address we compared may take a call to this cloud agent."""
    # A Vertex fallback can move the call to our project or location while keeping the model's engine id.
    moved: Final = source.provider == "vertex_ai" and bool(target.redirects)
    if mentions(target.redirects) or (moved and mentions(str(target.params.get("model")).lower())):
        return True
    # What cannot be followed counts only for agents that call this kind of cloud.
    params: Final = target.params
    provider: Final = params.get("custom_llm_provider") or str(params.get("model") or "").rpartition("/")[0]
    foreign: Final = bool(provider) and str(provider).split("/")[0] not in _PROVIDERS[source.provider]
    if foreign and not str(provider).startswith(SECRET_REFERENCES):
        return False
    return target.opaque


def _url_may_match(source: DiscoverySource, external_id: str, params: Mapping[str, object], endpoint: object) -> bool:
    url: Final = unquote(str(endpoint or ""))
    if source.provider == "azure_foundry":
        # The substring check settles most addresses without the regex.
        if (
            str(source.account).lower() not in url.lower()
            or re.search(_account_host(source), url, re.IGNORECASE) is None
        ):
            return False
        return not _calls_something_else(source, external_id, params, endpoint)
    parts: Final = 2 if source.provider == "vertex_ai" else 1
    return "/".join(external_id.split("/")[-parts:]) in url


def _match(source: DiscoverySource, external_id: str, mentions: Callable[[str], bool], target: Target) -> bool | None:
    matched: Final = _direct_match(source, external_id, target)
    return None if matched is False and _may_be_sent_to(source, mentions, target) else matched


def _calls_agent(source: DiscoverySource, external_id: str, model: str, target: Target) -> bool:
    """Whether a model such as `responses/agents/<name>` may send this Foundry agent's name to its project."""
    path: Final = f"/{model.lower()}/"
    name: Final = external_id.removeprefix(source.scope + "/").lower()
    if f"/agents/{name}/" not in path and f"/agents/{name}:" not in path:
        return False
    return _foundry_scope(source, target.api_base) is not False


def _direct_match(source: DiscoverySource, external_id: str, target: Target) -> bool | None:
    params: Final = target.params
    configured: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(configured, str | None) or not isinstance(provider, str | None):
        return None
    model: Final = bridge_model_name(params)
    named: Final = model.startswith(_MODEL_PREFIX[source.provider])
    matched: Final = _model_match(source, external_id, model, target) if named else False
    if not named and source.provider == "azure_foundry" and _calls_agent(source, external_id, model, target):
        return None
    if named and provider:
        return matched
    if matched is not False:
        return None
    # LiteLLM ignores the model and calls the card URL when no provider is set. A URL proves no match, but can hide one.
    urls: Final = (target.card_url, params.get("api_base"), params.get("base_url"))
    return None if any(_url_may_match(source, external_id, params, url) for url in urls if url) else False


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


def _verdict(source: DiscoverySource, external_id: str, mentions: Callable[[str], bool], target: Target) -> bool | None:
    """None means we cannot rule the agent out."""
    matched: Final = _match(source, external_id, mentions, target)
    if not target.readable:
        return False if target.params.get("model") and matched is False else None
    return matched


def _entries(targets: Targets, models: Models) -> Iterator[tuple[Kind, str, tuple[Target, ...]]]:
    """Agents, then models. They may share a name, so each is judged under its own kind."""
    for alias, target in sorted(targets.items()):
        yield "agent", alias, (target,)
    for name, deployments in sorted(models.items()):
        yield "model", name, deployments


def registration(
    source: DiscoverySource, external_id: str, targets: Targets | None, fresh: bool, models: Models = _NO_MODELS
) -> Registration:
    if targets is None:
        return Registration(status="unknown", agents=(), reason="lookup_unavailable")
    mentions: Final = _mentions(source, external_id)
    verdicts: Final[tuple[tuple[Kind, str, tuple[tuple[bool | None, Target], ...]], ...]] = tuple(
        (kind, name, tuple((_verdict(source, external_id, mentions, target), target) for target in deployments))
        for kind, name, deployments in _entries(targets, models)
    )
    matched: Final = tuple(
        _pinned(kind, name, calling)
        for kind, name, judged in verdicts
        if (calling := tuple(target for verdict, target in judged if verdict))
    )
    if matched:
        return Registration(status="registered", agents=matched, reason=None)
    unresolved: Final = tuple(
        RegisteredAgent(name=name, version=None, kind=kind)
        for kind, name, judged in verdicts
        if any(verdict is None for verdict, _ in judged)
    )
    if unresolved:
        return Registration(status="unknown", agents=unresolved, reason="unresolved_registration")
    if not fresh:
        return Registration(status="unknown", agents=(), reason="stale_source")
    return Registration(status="not_registered", agents=(), reason=None)


def _pinned(kind: Kind, name: str, calling: tuple[Target, ...]) -> RegisteredAgent:
    models: Final = tuple(bridge_model_name(target.params) for target in calling)
    versions: Final = frozenset(
        model.partition(":")[2] if model.startswith("azure_ai/agents/") else "" for model in models
    )
    # Deployments under one name that pin different versions have no single version to show.
    version: Final = next(iter(versions)) if len(versions) == 1 else ""
    return RegisteredAgent(name=name, version=version or None, kind=kind)
