from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Protocol, TypeAlias

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm.types.agents import AgentResponse
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.agent_identity import (
    AgentIdentityBinding,
    AgentIdentityFailure,
    AgentStamp,
    ManagedAgentContext,
    is_okta_custom_issuer,
)

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_JWTAuth

_SCOPES: Final = TypeAdapter(list[str], config=ConfigDict(strict=True))
_DISABLED: Final = AgentIdentityFailure(message="Agent is disabled or no longer bound to an identity")


@dataclass(frozen=True, slots=True)
class OktaIssuer:
    org: str
    accepts_access_tokens: bool


def okta_issuers(litellm_jwtauth: "LiteLLM_JWTAuth") -> Mapping[str, OktaIssuer]:
    first_by_issuer: Final = {item.issuer: item for item in reversed(litellm_jwtauth.issuers or ())}
    return MappingProxyType(
        {
            item.issuer: OktaIssuer(item.okta_org, is_okta_custom_issuer(item.issuer))
            for item in first_by_issuer.values()
            if item.agent_identity_provider == "okta" and item.okta_org
        }
    )


@dataclass(frozen=True, slots=True)
class DelegatedPerson:
    user_id: str
    original_user_id: str | None


class PersonLookup(Protocol):
    def __call__(self, claims: Mapping[str, object], /) -> Awaitable[DelegatedPerson | AgentIdentityFailure | None]: ...


@dataclass(frozen=True, slots=True)
class OktaAgents:
    issuers: Mapping[str, OktaIssuer]
    person: PersonLookup


class BindingLookup(Protocol):
    def __call__(
        self, org: str, client_id: str, /, *, check_retired: bool
    ) -> Awaitable[AgentResponse | AgentIdentityFailure | None]: ...


@dataclass(frozen=True, slots=True)
class ClientCredentials:
    client: str


@dataclass(frozen=True, slots=True)
class Person:
    client: str
    uid: str


@dataclass(frozen=True, slots=True)
class Actor:
    client: str
    uid: str
    actor: str | None
    chain: tuple[str, ...]


OktaToken: TypeAlias = ClientCredentials | Person | Actor
_MAX_ACTORS: Final = 5


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


class _ActClaim(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    sub: Annotated[str, Field(min_length=1, pattern=r"\S")]
    act: object = None


def _act_claim(value: object) -> _ActClaim | None:
    try:
        return _ActClaim.model_validate(value)
    except ValidationError:
        return None


def _actor_chain(act: object) -> tuple[str, ...]:
    actors: tuple[str, ...] = ()  # rebind-ok: accumulate bounded actor chain
    node: object = act  # rebind-ok: advance through nested act claims
    for _ in range(_MAX_ACTORS):
        claim = _act_claim(node)
        if claim is None:
            break
        actors = (*actors, claim.sub)
        node = claim.act
    return actors


def okta_token(claims: Mapping[str, object]) -> OktaToken | None:
    client: Final = _text(claims.get("cid"))
    uid: Final = _text(claims.get("uid"))
    if client is not None and uid is not None and "act" in claims:
        chain: Final = _actor_chain(claims.get("act"))
        return Actor(client, uid, chain[0] if chain else None, chain)
    if client is not None and uid is not None:
        return Person(client, uid)
    if client is not None and "uid" not in claims and claims.get("sub") == client:
        return ClientCredentials(client)
    return None


def _scope_failure(binding: AgentIdentityBinding, claims: Mapping[str, object]) -> AgentIdentityFailure | None:
    try:
        granted: Final = _SCOPES.validate_python(claims.get("scp", []))
    except ValidationError:
        return AgentIdentityFailure(message="Invalid scope claim")
    if not frozenset(binding.required_scopes).issubset(granted):
        return AgentIdentityFailure(message="Token lacks the required scopes")
    return None


def _bound_identity(agent: AgentResponse) -> AgentIdentityBinding | None:
    binding: Final = agent.identity if agent.identity_managed and agent.enabled else None
    return binding if binding is not None and binding.active else None


def _binding_identifiers(binding: AgentIdentityBinding) -> frozenset[str]:
    return (
        frozenset((binding.client_id, binding.workload_principal_id))
        if binding.workload_principal_id is not None
        else frozenset((binding.client_id,))
    )


def _active_binding(
    agent: AgentResponse, claims: Mapping[str, object], client: str
) -> AgentIdentityBinding | AgentIdentityFailure:
    binding: Final = _bound_identity(agent)
    if binding is None:
        return _DISABLED
    if claims.get("iss") != binding.issuer or client not in _binding_identifiers(binding):
        return AgentIdentityFailure(message="Token does not match the registered Okta application")
    return binding


def _autonomous(
    agent: AgentResponse, claims: Mapping[str, object], client: str
) -> ManagedAgentContext | AgentIdentityFailure:
    binding: Final = _active_binding(agent, claims, client)
    if isinstance(binding, AgentIdentityFailure):
        return binding
    if agent.execution_mode == "delegated":
        return AgentIdentityFailure(message="Agent is not enabled for this execution mode")
    scope_failure: Final = _scope_failure(binding, claims)
    if scope_failure is not None:
        return scope_failure
    return ManagedAgentContext(
        agent_id=agent.agent_id, binding_revision=binding.revision, mode="autonomous", subject_oid=client
    )


async def _delegated(
    agent: AgentResponse,
    binding: AgentIdentityBinding,
    claims: Mapping[str, object],
    uid: str,
    person: PersonLookup,
    chain: tuple[str, ...] = (),
) -> ManagedAgentContext | AgentIdentityFailure | None:
    scope_failure: Final = _scope_failure(binding, claims)
    if scope_failure is not None:
        return scope_failure
    found: Final = await person(claims)
    if found is None or isinstance(found, AgentIdentityFailure):
        return found
    return ManagedAgentContext(
        agent_id=agent.agent_id,
        binding_revision=binding.revision,
        mode="delegated",
        user_id=found.user_id,
        original_user_id=found.original_user_id,
        subject_oid=uid,
        actor_chain=chain,
    )


async def _delegated_agent(
    lookup: BindingLookup, org: str, client_id: str, *, check_retired: bool = False
) -> AgentResponse | AgentIdentityFailure | None:
    bound: Final = await lookup(org, client_id, check_retired=check_retired)
    if isinstance(bound, AgentIdentityFailure):
        return bound
    return None if bound is None or bound.execution_mode == "autonomous" else bound


async def _person_token(
    claims: Mapping[str, object],
    issuer: OktaIssuer,
    lookup: BindingLookup,
    person: PersonLookup,
    client: str,
    uid: str,
    chain: tuple[str, ...] = (),
) -> ManagedAgentContext | AgentIdentityFailure | None:
    agent: Final = await _delegated_agent(lookup, issuer.org, client)
    if agent is None or isinstance(agent, AgentIdentityFailure):
        return agent
    binding: Final = _active_binding(agent, claims, client)
    if isinstance(binding, AgentIdentityFailure):
        return binding
    return await _delegated(agent, binding, claims, uid, person, chain)


async def _actor_token(
    claims: Mapping[str, object], issuer: OktaIssuer, lookup: BindingLookup, person: PersonLookup, token: Actor
) -> ManagedAgentContext | AgentIdentityFailure | None:
    if token.actor is None:
        bound: Final = await _delegated_agent(lookup, issuer.org, token.client)
        if bound is None or isinstance(bound, AgentIdentityFailure):
            return bound
        client_binding: Final = _active_binding(bound, claims, token.client)
        if isinstance(client_binding, AgentIdentityFailure):
            return client_binding
        return AgentIdentityFailure(message="Invalid actor claim")
    agent: Final = await lookup(issuer.org, token.actor, check_retired=True)
    if isinstance(agent, AgentIdentityFailure):
        return agent
    if agent is None:
        return await _person_token(claims, issuer, lookup, person, token.client, token.uid, token.chain)
    if agent.execution_mode == "autonomous":
        if token.actor == token.client:
            return None
        return AgentIdentityFailure(message="Agent is not enabled for this execution mode")
    actor_binding: Final = _active_binding(agent, claims, token.actor)
    if isinstance(actor_binding, AgentIdentityFailure):
        return actor_binding
    if token.client not in _binding_identifiers(actor_binding):
        return AgentIdentityFailure(message="Token actor does not match its client")
    return await _delegated(agent, actor_binding, claims, token.uid, person, token.chain)


async def resolve_okta_claims(
    claims: Mapping[str, object], issuer: OktaIssuer, lookup: BindingLookup, person: PersonLookup
) -> ManagedAgentContext | AgentIdentityFailure | None:
    if not issuer.accepts_access_tokens:
        return None
    token: Final = okta_token(claims)
    match token:
        case ClientCredentials(client=client):
            agent: Final = await lookup(issuer.org, client, check_retired=True)
            if agent is None or isinstance(agent, AgentIdentityFailure):
                return agent
            return _autonomous(agent, claims, client)
        case Person(client=client, uid=uid):
            return await _person_token(claims, issuer, lookup, person, client, uid)
        case Actor():
            return await _actor_token(claims, issuer, lookup, person, token)
        case None:
            return None


class AgentGrants(Protocol):
    def __call__(self, user_id: str, team_id: str | None, /) -> Awaitable[frozenset[str]]: ...


class RecordAuthentication(Protocol):
    def __call__(self, context: ManagedAgentContext, /) -> Awaitable[AgentIdentityFailure | None]: ...


class AgentLoader(Protocol):
    def __call__(self, agent_id: str, /) -> Awaitable[AgentResponse | AgentIdentityFailure | None]: ...


@dataclass(frozen=True, slots=True)
class IdJagAgents:
    issuers: Mapping[str, OktaIssuer]
    lookup: BindingLookup
    grants: AgentGrants
    record: RecordAuthentication


def _id_jag_scope_failure(binding: AgentIdentityBinding, claims: Mapping[str, object]) -> AgentIdentityFailure | None:
    if not binding.required_scopes:
        return None
    raw_scope: Final = claims.get("scope")
    granted: Final = frozenset(raw_scope.split()) if isinstance(raw_scope, str) else frozenset[str]()
    if not frozenset(binding.required_scopes).issubset(granted):
        return AgentIdentityFailure(message="Token lacks the required scopes")
    return None


async def _resolve_id_jag_agent(
    claims: Mapping[str, object], client_id: str, issuer: OktaIssuer, lookup: BindingLookup
) -> tuple[AgentResponse | AgentIdentityFailure | None, str]:
    if "act" in claims:
        top: Final = _act_claim(claims["act"])
        if top is None:
            return AgentIdentityFailure(message="Invalid actor claim"), client_id
        actor_bound: Final = await lookup(issuer.org, top.sub, check_retired=True)
        if isinstance(actor_bound, AgentIdentityFailure):
            return actor_bound, top.sub
        if actor_bound is not None:
            if actor_bound.execution_mode == "autonomous":
                return AgentIdentityFailure(message="Agent is not enabled for this execution mode"), top.sub
            return actor_bound, top.sub
    return await _delegated_agent(lookup, issuer.org, client_id, check_retired=True), client_id


async def id_jag_agent(
    claims: Mapping[str, object], client_id: str, user_id: str, team_id: str | None, agents: IdJagAgents
) -> AgentStamp | AgentIdentityFailure | None:
    issuer: Final = agents.issuers.get(str(claims.get("iss")))
    if issuer is None:
        return None
    agent, matched_id = await _resolve_id_jag_agent(claims, client_id, issuer, agents.lookup)
    if agent is None or isinstance(agent, AgentIdentityFailure):
        return agent
    binding: Final = _bound_identity(agent)
    if binding is None:
        return AgentIdentityFailure(message=f"agent {agent.agent_id} is disabled")
    if (binding.provider, binding.tenant_id) != ("okta", issuer.org) or matched_id not in _binding_identifiers(binding):
        return AgentIdentityFailure(message="Agent binding changed; redeem a new assertion")
    scope_failure: Final = _id_jag_scope_failure(binding, claims)
    if scope_failure is not None:
        return scope_failure
    if agent.agent_id not in await agents.grants(user_id, team_id):
        return AgentIdentityFailure(message=f"user {user_id} has no grant for agent {agent.agent_id}")
    recorded: Final = await agents.record(
        ManagedAgentContext(
            agent_id=agent.agent_id, binding_revision=binding.revision, mode="delegated", user_id=user_id
        )
    )
    if recorded is not None:
        return recorded
    return AgentStamp(agent_id=agent.agent_id, binding_revision=binding.revision)


async def stamped_agent_context(
    load: AgentLoader, agent_id: str, revision: str, user_id: str | None
) -> ManagedAgentContext | AgentIdentityFailure:
    agent: Final = await load(agent_id)
    if isinstance(agent, AgentIdentityFailure):
        return agent
    if agent is None:
        return AgentIdentityFailure(message="Agent no longer exists")
    binding: Final = _bound_identity(agent)
    if binding is None:
        return AgentIdentityFailure(message="Agent execution is disabled")
    if binding.revision != revision:
        return AgentIdentityFailure(message="Agent binding changed; redeem a new assertion")
    if agent.execution_mode == "autonomous":
        return AgentIdentityFailure(message="Agent is not enabled for this execution mode")
    return ManagedAgentContext(agent_id=agent.agent_id, binding_revision=revision, mode="delegated", user_id=user_id)
