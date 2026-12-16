from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import JWTIssuerConfig
from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import AgentExecutionMode, AgentIdentityBinding
from tests.unit.proxy.agent_endpoints.test_okta_identity import AUDIENCE, JWKS_URL, Gateway, gateway

__all__ = ("gateway",)

SPIRE: Final = "http://spire.example"
WORKLOAD: Final = "spiffe://poc.example/agents/research-bot"
SVID: Final = {"iss": SPIRE, "sub": WORKLOAD}


def spiffe_issuer(**overrides: object) -> JWTIssuerConfig:
    return JWTIssuerConfig.model_validate(
        {
            "issuer": SPIRE,
            "jwks_url": JWKS_URL,
            "audience": AUDIENCE,
            "spiffe_trust_domain": "poc.example",
            "agent_identity_provider": "spiffe",
            **overrides,
        }
    )


def spiffe_agent(
    *,
    mode: AgentExecutionMode = "autonomous",
    enabled: bool = True,
    active: bool = True,
    issuer: str = SPIRE,
    spiffe_id: str = WORKLOAD,
) -> AgentResponse:
    binding: Final = AgentIdentityBinding(
        agent_id="research-bot",
        active=active,
        provider="spiffe",
        issuer=issuer,
        tenant_id="poc.example",
        client_id=spiffe_id,
        required_scopes=(),
        revision="r1",
    )
    return AgentResponse(
        agent_id="research-bot",
        agent_name="research-bot",
        agent_card_params={},
        identity_managed=True,
        identity=binding,
        enabled=enabled,
        execution_mode=mode,
    )


def bind_by_full_key(gateway: Gateway, agent: AgentResponse) -> None:
    binding: Final = agent.identity
    assert binding is not None
    gateway.bind(agent)
    key: Final = {"provider": binding.provider, "tenant_id": binding.tenant_id, "client_id": binding.client_id}

    async def find_identity(where: Mapping[str, Mapping[str, str]]) -> AgentIdentityBinding | None:
        return binding if where.get("provider_tenant_id_client_id") == key else None

    gateway.client.writer_db.litellm_agentidentity.find_unique = AsyncMock(side_effect=find_identity)


@pytest.fixture
def spire(gateway: Gateway) -> Gateway:
    gateway.configure(issuers=[spiffe_issuer()])
    return gateway


@pytest.mark.asyncio
async def test_a_jwt_svid_bound_to_an_agent_authenticates_as_that_autonomous_agent(spire: Gateway) -> None:
    bind_by_full_key(spire, spiffe_agent())

    auth: Final = await spire.send(SVID)

    assert auth.agent_id == "research-bot"
    assert auth.managed_agent_context is not None
    assert auth.managed_agent_context.mode == "autonomous"
    assert auth.managed_agent_context.subject_oid == WORKLOAD
    assert auth.user_id is None
    assert auth.team_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent", "message"),
    [
        pytest.param(None, "This SPIFFE ID is not bound to a managed agent", id="unbound"),
        pytest.param(spiffe_agent(enabled=False), "Agent is disabled or no longer bound", id="disabled_agent"),
        pytest.param(spiffe_agent(active=False), "Agent is disabled or no longer bound", id="unbound_binding"),
        pytest.param(spiffe_agent(mode="delegated"), "not enabled for this execution mode", id="delegated_agent"),
        pytest.param(
            spiffe_agent(issuer="http://other-spire.example"),
            "Token does not match the registered SPIFFE workload",
            id="bound_through_another_issuer",
        ),
    ],
)
async def test_a_jwt_svid_without_a_usable_binding_is_refused(
    spire: Gateway, agent: AgentResponse | None, message: str
) -> None:
    if agent is not None:
        bind_by_full_key(spire, agent)

    outcome: Final = await spire.outcome(SVID)

    assert outcome[:2] == ("refused", "403")
    assert message in str(outcome[2])


@pytest.mark.asyncio
async def test_a_retired_spiffe_id_is_refused(spire: Gateway) -> None:
    spire.client.writer_db.litellm_retiredagentidentity.find_unique = AsyncMock(return_value=object())

    outcome: Final = await spire.outcome(SVID)

    assert outcome[:2] == ("refused", "403")
    assert "This agent identity binding has been retired" in str(outcome[2])


@pytest.mark.asyncio
async def test_a_jwt_svid_naming_another_trust_domains_agent_is_refused_before_any_binding_lookup(
    spire: Gateway,
) -> None:
    bind_by_full_key(spire, spiffe_agent(spiffe_id="spiffe://partner.example/agents/research-bot"))

    outcome: Final = await spire.outcome({**SVID, "sub": "spiffe://partner.example/agents/research-bot"})

    assert outcome[:2] == ("refused", "401")
    assert "not in the issuer's SPIFFE trust domain" in str(outcome[2])
    assert spire.lookups() == 0


@pytest.mark.asyncio
async def test_an_issuer_without_the_spiffe_provider_never_resolves_svids_to_agents(spire: Gateway) -> None:
    spire.configure(issuers=[spiffe_issuer(agent_identity_provider=None)])
    bind_by_full_key(spire, spiffe_agent())

    outcome: Final = await spire.outcome(SVID)

    assert outcome == ("admitted", None, None, None)
    assert spire.lookups() == 0


@pytest.mark.asyncio
async def test_a_jwt_svid_from_an_opted_in_issuer_is_refused_without_a_database(spire: Gateway) -> None:
    spire.monkeypatch.setattr(proxy_server, "prisma_client", None)

    outcome: Final = await spire.outcome(SVID)

    assert outcome[:2] == ("refused", "503")
    assert "Managed agent policy requires a database" in str(outcome[2])
