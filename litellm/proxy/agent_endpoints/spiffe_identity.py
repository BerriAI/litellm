from collections.abc import Awaitable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import AgentIdentityFailure, ManagedAgentContext

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_JWTAuth

_DISABLED: Final = AgentIdentityFailure(message="Agent is disabled or no longer bound to an identity")
_UNBOUND: Final = AgentIdentityFailure(message="This SPIFFE ID is not bound to a managed agent")


def spiffe_issuers(litellm_jwtauth: "LiteLLM_JWTAuth") -> Mapping[str, str]:
    first_by_issuer: Final = {item.issuer: item for item in reversed(litellm_jwtauth.issuers or ())}
    return MappingProxyType(
        {
            item.issuer: item.spiffe_trust_domain
            for item in first_by_issuer.values()
            if item.agent_identity_provider == "spiffe" and item.spiffe_trust_domain
        }
    )


class SpiffeBindingLookup(Protocol):
    def __call__(
        self, trust_domain: str, spiffe_id: str, /
    ) -> Awaitable[AgentResponse | AgentIdentityFailure | None]: ...


async def resolve_spiffe_claims(
    claims: Mapping[str, object], trust_domain: str, lookup: SpiffeBindingLookup
) -> ManagedAgentContext | AgentIdentityFailure:
    spiffe_id: Final = claims.get("sub")
    if not isinstance(spiffe_id, str) or not spiffe_id:
        return _UNBOUND
    agent: Final = await lookup(trust_domain, spiffe_id)
    if agent is None:
        return _UNBOUND
    if isinstance(agent, AgentIdentityFailure):
        return agent
    binding: Final = agent.identity if agent.identity_managed and agent.enabled else None
    if binding is None or not binding.active:
        return _DISABLED
    if (binding.provider, binding.issuer, binding.tenant_id, binding.client_id) != (
        "spiffe",
        claims.get("iss"),
        trust_domain,
        spiffe_id,
    ):
        return AgentIdentityFailure(message="Token does not match the registered SPIFFE workload")
    if agent.execution_mode == "delegated":
        return AgentIdentityFailure(message="Agent is not enabled for this execution mode")
    return ManagedAgentContext(
        agent_id=agent.agent_id, binding_revision=binding.revision, mode="autonomous", subject_oid=spiffe_id
    )
