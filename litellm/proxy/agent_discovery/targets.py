"""Where a registered LiteLLM agent's calls can go, worked out once per agent."""

from collections.abc import Iterator, Mapping
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Final, TypeAlias
from urllib.parse import unquote

import psycopg
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.proxy.agent_endpoints.agent_fields import SECRET_REFERENCES
from litellm.types.agents import AgentResponse

from .records import Connection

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
    # One read for every listed agent. The first credential of a name is the one a call uses.
    credentials: Final = {item.credential_name: item.credential_values for item in reversed(litellm.credential_list)}
    # The registry uses the first configured name unless the database owns it.
    configured: Final = {
        alias: Target(parse_agent_litellm_params(entry.get("litellm_params")), card.get("url"), credentials=credentials)
        for entry in reversed(global_agent_registry.config_agents)
        if (alias := entry.get("agent_name")) and (card := entry.get("agent_card_params"))
    }
    return {**configured, **{str(row["agent_name"]): _database_target(row, credentials) for row in rows}}
