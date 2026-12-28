"""Where a registered LiteLLM agent's calls can go, worked out once per agent."""

import weakref
from collections.abc import Iterator, Mapping
from dataclasses import InitVar, dataclass, field
from functools import lru_cache
from itertools import groupby
from operator import itemgetter
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import unquote

import psycopg
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.a2a_protocol.litellm_completion_bridge.handler import bridge_model_name
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo
from litellm.llms.bedrock.common_utils import BedrockModelInfo
from litellm.llms.vertex_ai.common_utils import VertexAIModelRoute, get_vertex_ai_model_route
from litellm.proxy.agent_endpoints.agent_fields import SECRET_REFERENCES
from litellm.router_config import detached
from litellm.types.agents import AgentResponse

from .records import Connection

if TYPE_CHECKING:
    from litellm import Router

# Params that can send a call somewhere other than the model and address an agent names.
_REDIRECTS: Final = (
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
    "context_window_fallback_dict",
    "model_list",
    "deployment_id",
    "agent",
    "agent_reference",
    "extra_body",
    "aws_bedrock_runtime_endpoint",
    "agent_card_path",
)
_ADDRESSING: Final = (
    "model",
    "custom_llm_provider",
    "api_base",
    "base_url",
    "vertex_project",
    "vertex_ai_project",
    "vertex_location",
    "vertex_ai_location",
)
# What a call takes from a named credential that decides where it goes, never a key.
_FROM_CREDENTIAL: Final = frozenset((*_ADDRESSING, *_REDIRECTS, "prompt_id"))
Credentials: TypeAlias = Mapping[str, Mapping[str, object]]
_NO_CREDENTIALS: Final[Credentials] = MappingProxyType({})
_MAPPING: Final = TypeAdapter(Mapping[object, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])


def _walk(value: object) -> Iterator[Mapping[object, object] | str]:
    """Every mapping, key and value held anywhere in `value`."""
    # A stack, because params can nest deeper than Python recurses.
    pending: Final = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            params = _MAPPING.validate_python(item)
            yield params
            yield from map(str, params)
            pending.extend(params.values())
        elif isinstance(item, list | tuple):
            pending.extend(_ITEMS.validate_python(item))
        elif item is not None:
            yield str(item)


def _credential(params: Mapping[object, object], credentials: Credentials) -> Mapping[str, object] | None:
    """What the credential `params` names holds, or None if this replica does not have it."""
    name: Final = params.get("litellm_credential_name")
    if not isinstance(name, str) or not name:
        return {}
    stored: Final = credentials.get(name)
    if stored is None:
        return None
    return {key: item for key, item in stored.items() if key in _FROM_CREDENTIAL}


@dataclass(frozen=True, slots=True)
class Target:
    """A LiteLLM agent as a call to it would be made."""

    params: Mapping[str, object]  # with what its credential fills in
    card_url: object = None
    readable: bool = True
    credentials: InitVar[Credentials] = _NO_CREDENTIALS
    redirects: str = field(init=False)  # lowercased text that may name another place a call goes
    opaque: bool = field(init=False)  # whether something here cannot be followed

    def __post_init__(self, credentials: Credentials) -> None:
        # Without a provider the agent is called at its card URL, and no credential is read.
        provider: Final = self.params.get("custom_llm_provider")
        known: Final = credentials if provider else _NO_CREDENTIALS
        own: Final[Mapping[str, object] | None] = (
            _credential(_MAPPING.validate_python(self.params), known) if provider else {}
        )
        # completion() takes from a credential every key a call leaves out or sends as None or empty. The bridge
        # always sends a model and the agent's api_base or card URL, and leaves custom_llm_provider out, so a
        # credential's provider wins.
        sent: Final = {
            **{key: item for key, item in self.params.items() if key != "custom_llm_provider"},
            "api_base": self.params.get("api_base", self.card_url),
        }
        filled: Final = {
            key: item for key, item in (own or {}).items() if key != "model" and is_blank_credential(sent.get(key))
        }
        params: Final = {**self.params, **filled}
        # A `responses/` model reads the credential a second time, after completion() has used up some of these
        # keys, so what the agent's own value beat here can still be sent. Search it too.
        again: Final = tuple(own[key] for key in (*_REDIRECTS, "base_url") if own and key in own and key not in filled)
        nodes: Final = tuple(_walk((*(params.get(key) for key in _REDIRECTS), *again)))
        # A credential named in there is read once, so credentials that name each other end.
        named: Final = tuple(_credential(node, known) for node in nodes if isinstance(node, Mapping))
        held: Final = tuple(tuple(stored.values()) for stored in named if stored)
        texts: Final = tuple(node for node in (*nodes, *_walk(held)) if isinstance(node, str))
        addressing: Final = _walk(tuple(params.get(key) for key in _ADDRESSING))
        opaque: Final = (
            own is None
            or None in named
            or params.get("prompt_id") is not None
            or any(isinstance(text, str) and text.startswith(SECRET_REFERENCES) for text in (*addressing, *texts))
        )
        object.__setattr__(self, "params", params)
        # Joined so that each cloud agent searches it once. A newline cannot be part of a name.
        object.__setattr__(self, "redirects", "\n".join(map(unquote, texts)).lower())
        object.__setattr__(self, "opaque", opaque)

    @property
    def api_base(self) -> object:
        # completion() lets base_url replace api_base, which the A2A bridge pins ahead of the card URL.
        base_url: Final = self.params.get("base_url")
        return base_url if base_url is not None else self.params.get("api_base", self.card_url)


Targets: TypeAlias = Mapping[str, Target]
# Deployments by the model name a caller asks for, which several of them may share.
Models: TypeAlias = Mapping[str, tuple[Target, ...]]


class _ModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)
    team_public_model_name: str | None = None


class _Deployment(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())
    model_name: str
    litellm_params: Mapping[str, object]
    model_info: _ModelInfo | None = None


_DEPLOYMENT: Final = TypeAdapter(_Deployment)


def _saved_credentials() -> Credentials:
    # The first credential of a name is the one a call uses.
    return {item.credential_name: item.credential_values for item in reversed(litellm.credential_list)}


def _keeping_provider(params: Mapping[str, object], credentials: Credentials) -> Credentials:
    """`credentials` as a deployment's call reads them: the provider it names itself is not replaced."""
    name: Final = params.get("litellm_credential_name")
    if not params.get("custom_llm_provider") or not isinstance(name, str) or name not in credentials:
        return credentials
    held: Final = {key: item for key, item in credentials[name].items() if key != "custom_llm_provider"}
    return {**credentials, name: held}


def _calls_cloud_agent(provider: str, model: str, params: Mapping[str, object]) -> bool:
    """Whether completion() sends this provider's model to a cloud agent."""
    if provider == "azure_ai":
        return AzureFoundryModelInfo.get_azure_ai_route(model) == "agents"
    if provider == "bedrock":
        return BedrockModelInfo.get_bedrock_route(model) == "agentcore"
    return provider == "vertex_ai" and get_vertex_ai_model_route(model, params) == VertexAIModelRoute.AGENT_ENGINE


_Picked: TypeAlias = tuple[str, str, Mapping[str, object]]  # public name, provider, litellm_params


def _picked(entry: object) -> _Picked | None:
    """A deployment that calls a cloud agent, or None for any other model."""
    try:
        deployment: Final = _DEPLOYMENT.validate_python(entry)
    except ValidationError:
        return None
    provider, _, model = bridge_model_name(deployment.litellm_params).partition("/")
    if not _calls_cloud_agent(provider, model, deployment.litellm_params):
        return None
    name: Final = (deployment.model_info and deployment.model_info.team_public_model_name) or deployment.model_name
    # Nested params of a live entry write back to its router, so a plain copy is kept.
    return name, provider, {key: detached(value) for key, value in deployment.litellm_params.items()}


@lru_cache(maxsize=1)
def _cloud_deployments(ref: "weakref.ref[Router]", version: int) -> tuple[_Picked, ...]:
    """Walks every deployment once per router version. The weak reference lets a replaced router go."""
    router: Final = ref()
    entries: Final = _ITEMS.validate_python(router.registry().all()) if router else ()
    return tuple(picked for entry in entries if (picked := _picked(entry)) is not None)


def _model_target(picked: _Picked, credentials: Credentials) -> tuple[str, Target]:
    name, provider, own = picked
    # A match needs the provider named, and a model may name it only in its prefix.
    params: Final = {**own, "custom_llm_provider": own.get("custom_llm_provider") or provider}
    return name, Target(params, credentials=_keeping_provider(own, credentials))


def model_deployments(router: "Router | None") -> Models:
    """The router's deployments that call a cloud agent, from config.yaml and the database alike."""
    if router is None:
        return {}
    # Saved credentials change without a new router version, so targets are built on every read.
    credentials: Final = _saved_credentials()
    picked: Final = _cloud_deployments(weakref.ref(router), router.registry().version)
    found: Final = tuple(_model_target(deployment, credentials) for deployment in picked)
    return {
        name: tuple(target for _, target in group)
        for name, group in groupby(sorted(found, key=itemgetter(0)), key=itemgetter(0))
    }


def _database_target(row: Mapping[str, object], credentials: Credentials) -> Target:
    from litellm.proxy.agent_endpoints.agent_registry import parse_agent_litellm_params

    try:
        agent: Final = AgentResponse.model_validate(row)
    except ValidationError:
        card: Final = parse_agent_litellm_params(row.get("agent_card_params"))
        params: Final = parse_agent_litellm_params(row.get("litellm_params"))
        return Target(params, card.get("url"), readable=False, credentials=credentials)
    return Target(agent.litellm_params or {}, agent.agent_card_params.get("url"), credentials=credentials)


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
    # One read for every listed agent.
    credentials: Final = _saved_credentials()
    # The registry uses the first configured name unless the database owns it.
    configured: Final = {
        alias: Target(parse_agent_litellm_params(entry.get("litellm_params")), card.get("url"), credentials=credentials)
        for entry in reversed(global_agent_registry.config_agents)
        if (alias := entry.get("agent_name")) and (card := entry.get("agent_card_params"))
    }
    return {**configured, **{str(row["agent_name"]): _database_target(row, credentials) for row in rows}}
