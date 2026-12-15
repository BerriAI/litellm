from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._internal_context import with_service_target
from litellm.proxy.agent_endpoints.managed_identity import classify_agent_subject
from litellm.proxy.agent_endpoints.okta_identity import OktaAgents, resolve_okta_claims
from litellm.proxy.agent_endpoints.spiffe_identity import resolve_spiffe_claims
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache, get_management_object_ttl
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.table_repositories import (
    AgentIdentityRepository,
    AgentsRepository,
    RetiredAgentIdentityRepository,
    RetiredAgentRepository,
    VerifiedSubjectRepository,
)
from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import (
    AgentIdentityFailure,
    ManagedAgentContext,
    MicrosoftInteractiveSubject,
    VerifiedHumanSubject,
)

_AGENT_IDENTITIES_TARGET: Final = "agent_identities"
_UNBOUND_CLIENT: Final = "__litellm_unbound_agent_client__"
_UNBOUND_CLIENT_TTL_SECONDS: Final = 30


async def evict_cached_bindings(cache: UserApiKeyCache, keys: Iterable[tuple[str, str, str]]) -> None:
    wire_keys: Final = tuple(AuthObject.agent_identity(*identity).key for identity in keys)
    await evict_and_broadcast(wire_keys, cache)


if TYPE_CHECKING:
    from prisma.models import LiteLLM_VerifiedSubject
    from prisma.types import (
        LiteLLM_AgentIdentityWhereUniqueInput,
        LiteLLM_AgentsTableInclude,
        LiteLLM_AgentsTableWhereUniqueInput,
        LiteLLM_RetiredAgentWhereUniqueInput,
        LiteLLM_VerifiedSubjectCreateInput,
        LiteLLM_VerifiedSubjectUpsertInput,
        LiteLLM_VerifiedSubjectWhereUniqueInput,
    )


class AgentIdentityStore:
    @classmethod
    def from_client(cls, client: object, *, cache: UserApiKeyCache | None = None) -> "AgentIdentityStore":
        return cls(
            AgentsRepository(client, use_writer=True),
            AgentIdentityRepository(client, use_writer=True),
            VerifiedSubjectRepository(client, use_writer=True),
            RetiredAgentIdentityRepository(client, use_writer=True),
            RetiredAgentRepository(client, use_writer=True),
            cache=cache,
        )

    def __init__(
        self,
        agents: AgentsRepository,
        identities: AgentIdentityRepository,
        humans: VerifiedSubjectRepository,
        retired: RetiredAgentIdentityRepository | None = None,
        retired_agents: RetiredAgentRepository | None = None,
        *,
        cache: UserApiKeyCache | None = None,
    ) -> None:
        self.agents = agents
        self.identities = identities
        self.humans = humans
        self.retired = retired
        self.retired_agents = retired_agents
        self.cache = cache

    async def agent(self, agent_id: str) -> AgentResponse | AgentIdentityFailure | None:
        try:
            where: Final[LiteLLM_AgentsTableWhereUniqueInput] = {"agent_id": agent_id}
            include: Final[LiteLLM_AgentsTableInclude] = {
                "identity": True,
                "object_permission": True,
            }
            row: Final = await self.agents.table.find_unique(where=where, include=include)
            if row is None:
                return None
            return AgentResponse.model_validate(row.model_dump())
        except Exception:
            return AgentIdentityFailure(code="policy_unavailable", message="Agent policy could not be loaded")

    async def unbound_client(self, where: "LiteLLM_AgentIdentityWhereUniqueInput") -> AgentIdentityFailure | None:
        if self.retired is not None:
            try:
                retired: Final = await self.retired.table.find_unique(where=where)
            except Exception:
                return AgentIdentityFailure(
                    code="policy_unavailable", message="Retired agent identity could not be checked"
                )
            if retired is not None:
                return AgentIdentityFailure(message="This agent identity binding has been retired")
        return None

    async def _find_identity_agent_id(
        self,
        provider: str,
        tenant_id: str,
        client_id: str,
        where: "LiteLLM_AgentIdentityWhereUniqueInput",
    ) -> str | None:
        primary: Final = await self.identities.table.find_unique(where=where)
        if primary is not None:
            return primary.agent_id
        if provider != "okta" or not client_id.startswith("wlp"):
            return None
        workload_where: Final[LiteLLM_AgentIdentityWhereUniqueInput] = {
            "provider_tenant_id_workload_principal_id": {
                "provider": provider,
                "tenant_id": tenant_id,
                "workload_principal_id": client_id,
            }
        }
        workload_row: Final = await self.identities.table.find_unique(where=workload_where)
        return workload_row.agent_id if workload_row is not None else None

    @with_service_target(_AGENT_IDENTITIES_TARGET)
    async def _bound_agent_id(
        self, provider: str, tenant_id: str, client_id: str, *, check_retired: bool = True
    ) -> str | AgentIdentityFailure | None:
        cache_key: Final = AuthObject.agent_identity(provider, tenant_id, client_id)
        cached: Final[object] = await self.cache.async_get_cache(key=cache_key) if self.cache is not None else None
        if cached == _UNBOUND_CLIENT:
            if not check_retired:
                return None
        elif isinstance(cached, str):
            return cached
        shares_entra_miss: Final = provider == "microsoft_entra" and self.cache is not None and self.cache.has_redis
        known_unbound: Final = shares_entra_miss and cached == _UNBOUND_CLIENT
        lease: Final = await self.cache.lease(cache_key) if self.cache is not None and not known_unbound else None
        where: Final[LiteLLM_AgentIdentityWhereUniqueInput] = {
            "provider_tenant_id_client_id": {
                "provider": provider,
                "tenant_id": tenant_id,
                "client_id": client_id,
            }
        }
        try:
            agent_id: Final = await self._find_identity_agent_id(provider, tenant_id, client_id, where)
        except Exception:
            return AgentIdentityFailure(code="policy_unavailable", message="Agent identity could not be loaded")
        if agent_id is None:
            caches_miss: Final = shares_entra_miss or not check_retired
            if self.cache is not None and lease is not None and caches_miss:
                _ = await self.cache.async_set_leased(lease, _UNBOUND_CLIENT, _UNBOUND_CLIENT_TTL_SECONDS)
            return await self.unbound_client(where) if check_retired else None
        if self.cache is not None and lease is not None:
            _ = await self.cache.async_set_leased(lease, agent_id, get_management_object_ttl(self.cache))
        return agent_id

    async def _bound_agent(
        self, provider: str, tenant_id: str, client_id: str, *, check_retired: bool
    ) -> AgentResponse | AgentIdentityFailure | None:
        agent_id: Final = await self._bound_agent_id(provider, tenant_id, client_id, check_retired=check_retired)
        if agent_id is None or isinstance(agent_id, AgentIdentityFailure):
            return agent_id
        agent: Final = await self.agent(agent_id)
        if agent is None:
            return AgentIdentityFailure(message="Agent is disabled or no longer bound to an identity")
        return agent

    async def okta_agent(
        self, org: str, client_id: str, /, *, check_retired: bool
    ) -> AgentResponse | AgentIdentityFailure | None:
        return await self._bound_agent("okta", org, client_id, check_retired=check_retired)

    async def spiffe_agent(self, trust_domain: str, spiffe_id: str, /) -> AgentResponse | AgentIdentityFailure | None:
        return await self._bound_agent("spiffe", trust_domain, spiffe_id, check_retired=True)

    async def resolve_verified_claims(
        self,
        claims: Mapping[str, object],
        okta: OktaAgents | None = None,
        spiffe: Mapping[str, str] = MappingProxyType({}),
    ) -> ManagedAgentContext | AgentIdentityFailure | None:
        issuer: Final = claims.get("iss")
        if isinstance(issuer, str) and issuer in spiffe:
            return await resolve_spiffe_claims(claims, spiffe[issuer], self.spiffe_agent)
        if okta is not None and isinstance(issuer, str) and issuer in okta.issuers:
            return await resolve_okta_claims(claims, okta.issuers[issuer], self.okta_agent, okta.person)
        tenant: Final = claims.get("tid")
        client: Final = claims.get("azp")
        if not isinstance(issuer, str) or not isinstance(tenant, str) or not isinstance(client, str):
            return None
        agent_id: Final = await self._bound_agent_id("microsoft_entra", tenant, client)
        if agent_id is None or isinstance(agent_id, AgentIdentityFailure):
            return agent_id
        agent: Final = await self.agent(agent_id)
        if isinstance(agent, AgentIdentityFailure):
            return agent
        if (
            agent is None
            or not agent.identity_managed
            or not agent.enabled
            or agent.identity is None
            or not agent.identity.active
        ):
            return AgentIdentityFailure(message="Agent is disabled or no longer bound to an identity")
        subject: Final = classify_agent_subject(agent.identity, claims, agent.execution_mode)
        if isinstance(subject, AgentIdentityFailure):
            return subject
        if subject.kind == "application":
            return ManagedAgentContext(
                agent_id=agent.agent_id,
                binding_revision=agent.identity.revision,
                mode=subject.mode,
                subject_oid=subject.oid,
            )
        proven: Final = await self.subject(issuer, tenant, claims.get("oid"))
        if isinstance(proven, AgentIdentityFailure):
            return proven
        human: Final = (
            VerifiedHumanSubject.model_validate(proven.model_dump())
            if proven is not None
            and proven.kind == "human"
            and proven.verified_via == "sso_interactive"
            and proven.user_id is not None
            else None
        )
        if human is None:
            return AgentIdentityFailure(message="The delegated user must first sign in through trusted Microsoft SSO")
        return ManagedAgentContext(
            agent_id=agent.agent_id,
            binding_revision=agent.identity.revision,
            mode=subject.mode,
            user_id=human.user_id,
            subject_oid=subject.oid,
        )

    async def subject(
        self, issuer: str, tenant_id: str, oid: object
    ) -> "LiteLLM_VerifiedSubject | AgentIdentityFailure | None":
        if not isinstance(oid, str):
            return None
        try:
            where: Final[LiteLLM_VerifiedSubjectWhereUniqueInput] = {
                "issuer_tenant_id_oid": {"issuer": issuer, "tenant_id": tenant_id, "oid": oid}
            }
            return await self.humans.table.find_unique(where=where)
        except Exception:
            return AgentIdentityFailure(code="policy_unavailable", message="Subject classification is unavailable")

    async def retired_agent(self, agent_id: str) -> bool | AgentIdentityFailure:
        if self.retired_agents is None:
            return AgentIdentityFailure(code="policy_unavailable", message="Agent history is unavailable")
        try:
            where: Final[LiteLLM_RetiredAgentWhereUniqueInput] = {"original_agent_id": agent_id}
            return await self.retired_agents.table.find_unique(where=where) is not None
        except Exception:
            return AgentIdentityFailure(code="policy_unavailable", message="Agent history is unavailable")

    async def record_authentication(self, context: ManagedAgentContext) -> AgentIdentityFailure | None:
        try:
            if context.binding_revision is None:
                return AgentIdentityFailure(message="Agent authentication requires a binding revision")
            if not await self.identities.record_authentication(context.agent_id, context.binding_revision):
                return AgentIdentityFailure(message="Agent identity changed during authentication; retry")
            return None
        except Exception:
            return AgentIdentityFailure(code="policy_unavailable", message="Agent authentication could not be recorded")

    async def enroll_interactive_human(
        self,
        subject: MicrosoftInteractiveSubject,
        user_id: str,
    ) -> AgentIdentityFailure | None:
        try:
            where: Final[LiteLLM_VerifiedSubjectWhereUniqueInput] = {
                "issuer_tenant_id_oid": {"issuer": subject.issuer, "tenant_id": subject.tenant_id, "oid": subject.oid}
            }
            create_data: Final[LiteLLM_VerifiedSubjectCreateInput] = {
                "issuer": subject.issuer,
                "tenant_id": subject.tenant_id,
                "oid": subject.oid,
                "user_id": user_id,
                "verified_via": "sso_interactive",
            }
            data: Final[LiteLLM_VerifiedSubjectUpsertInput] = {"create": create_data, "update": {}}
            row: Final = await self.humans.table.upsert(where=where, data=data)
            if row.kind != "human" or row.user_id != user_id or row.verified_via != "sso_interactive":
                return AgentIdentityFailure(message="Microsoft subject is already bound to another local identity")
            return None
        except Exception:
            return AgentIdentityFailure(
                code="policy_unavailable", message="Microsoft subject enrollment is unavailable"
            )


async def resolve_managed_agent(
    claims: Mapping[str, object],
    client: object,
    *,
    cache: UserApiKeyCache | None = None,
    okta: OktaAgents | None = None,
    spiffe: Mapping[str, str] = MappingProxyType({}),
) -> ManagedAgentContext | None:
    from litellm.proxy.agent_endpoints.managed_identity import raise_identity_failure

    if client is None:
        if claims.get("iss") in spiffe:
            raise_identity_failure(
                AgentIdentityFailure(code="policy_unavailable", message="Managed agent policy requires a database")
            )
        return None
    result: Final = await AgentIdentityStore.from_client(client, cache=cache).resolve_verified_claims(
        claims, okta, spiffe
    )
    if isinstance(result, AgentIdentityFailure):
        raise_identity_failure(result)
    return result
