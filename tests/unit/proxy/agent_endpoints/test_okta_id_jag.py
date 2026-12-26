import logging
from collections.abc import Callable, Mapping
from typing import Final
from unittest.mock import AsyncMock

import jwt
import pytest

from litellm.proxy._types import IdJagRequestingApp, LiteLLM_UserTable, ProxyException
from litellm.proxy.auth.auth_checks import LITELLM_SESSION_TOKEN_PREFIX, ExperimentalUIJWTToken
from litellm.proxy.auth.jwt import ID_JAG_TYP
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_bearer_token
from litellm.proxy.mcp_server.gateway_dcr_flow import AssertionIdentity, SubjectIdentity, SubjectTokenRefusal
from litellm.proxy.mcp_server.id_jag_grant import (
    AssertionRedemption,
    IdJagPrerequisites,
    _proxy_agent_stamp,
    identity_from_id_jag,
)
from litellm.types.proxy.agent_identity import AgentStamp
from tests.unit.proxy.agent_endpoints.test_okta_identity import (
    APP,
    MARIA,
    ORG_SERVER,
    Gateway,
    _person,
    _request,
    _retired,
    gateway,
    okta_agent,
)
from tests.unit.proxy.rust_auth_stores import native_database_failure

NOW: Final = 1_800_000_000.0
AUDIENCE: Final = "https://gateway.example.com"
PREREQUISITES: Final = IdJagPrerequisites(
    jwt_auth_enabled=True,
    has_database=True,
    licensed=True,
    maps_jwts_to_virtual_keys=False,
    shared_replay_store=True,
    base_url=AUDIENCE,
    requesting_apps=(IdJagRequestingApp(client_id=APP),),
)
ASSERTION: Final = {
    "iss": ORG_SERVER,
    "sub": "00u1maria",
    "aud": AUDIENCE,
    "exp": NOW + 300,
    "iat": NOW - 5,
    "jti": "jti-1",
    "client_id": APP,
    "scope": "litellm:mcp",
}
__all__ = ("gateway",)


def _assertion_header(assertion: str) -> dict[str, str]:
    assert assertion == "fake-jwt"
    return {"typ": ID_JAG_TYP}


@pytest.fixture(autouse=True)
def stub_assertion_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jwt, "get_unverified_header", _assertion_header)


async def _verified(claims: Mapping[str, object]) -> Callable[..., object]:
    async def decode(assertion: str, audience: object, required: object) -> Mapping[str, object]:
        return claims

    return decode


async def _maria(claims: Mapping[str, object], team: str | None) -> SubjectIdentity:
    return SubjectIdentity(user_id=MARIA, team_id=team)


async def _redeem(claims: Mapping[str, object] = ASSERTION) -> AssertionIdentity | SubjectTokenRefusal:
    return await identity_from_id_jag(
        AssertionRedemption(
            assertion="fake-jwt",
            client_id=APP,
            client_secret=None,
            authorization_header=None,
            team_id=None,
            audiences=(AUDIENCE,),
            now=NOW,
            leeway_seconds=0,
        ),
        prerequisites=PREREQUISITES,
        decode=await _verified(claims),
        resolve_subject=_maria,
        stamp_agent=_proxy_agent_stamp,
    )


def _delegated(gateway: Gateway, **binding: object) -> None:
    gateway.bind(okta_agent(mode="delegated", **binding))
    _person(gateway)


@pytest.mark.asyncio
async def test_j7_an_assertion_from_a_delegated_app_is_stamped_with_its_agent(gateway: Gateway) -> None:
    _delegated(gateway)

    identity: Final = await _redeem()

    assert isinstance(identity, AssertionIdentity)
    assert (identity.user_id, identity.agent) == (MARIA, AgentStamp(agent_id="invoice-bot", binding_revision="r1"))


def _unbound(gateway: Gateway) -> None:
    _person(gateway)


def _autonomous_only(gateway: Gateway) -> None:
    gateway.bind(okta_agent())
    _person(gateway)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "claims", "looks_up"),
    [
        pytest.param(_delegated, {**ASSERTION, "iss": "https://other.example"}, False, id="j1_issuer_not_opted_in"),
        pytest.param(_unbound, ASSERTION, True, id="j3_no_binding"),
        pytest.param(_autonomous_only, ASSERTION, True, id="j3_autonomous_only"),
    ],
)
async def test_assertions_without_a_delegated_binding_redeem_exactly_as_today(
    gateway: Gateway, setup: Callable[[Gateway], None], claims: Mapping[str, object], looks_up: bool
) -> None:
    setup(gateway)

    identity: Final = await _redeem(claims)

    assert isinstance(identity, AssertionIdentity)
    assert identity.agent is None
    assert identity.model_dump(exclude={"agent"}) == (
        await identity_from_id_jag(
            AssertionRedemption(
                assertion="fake-jwt",
                client_id=APP,
                client_secret=None,
                authorization_header=None,
                team_id=None,
                audiences=(AUDIENCE,),
                now=NOW,
                leeway_seconds=0,
            ),
            prerequisites=PREREQUISITES,
            decode=await _verified(claims),
            resolve_subject=_maria,
        )
    ).model_dump(exclude={"agent"})
    assert (gateway.lookups() > 0) is looks_up


@pytest.mark.asyncio
async def test_id_jag_on_the_org_issuer_stamps_an_agent_in_both_mode(gateway: Gateway) -> None:
    agent: Final = okta_agent(mode="both")
    assert agent.identity is not None
    gateway.bind(agent.model_copy(update={"identity": agent.identity.model_copy(update={"issuer": ORG_SERVER})}))
    _person(gateway)

    identity: Final = await _redeem()

    assert isinstance(identity, AssertionIdentity)
    assert identity.user_id == MARIA
    assert identity.agent is not None and identity.agent.agent_id == "invoice-bot"


def _no_grant(gateway: Gateway) -> None:
    gateway.bind(okta_agent(mode="delegated"))
    _person(gateway, granted=False)


def _revision_moves(gateway: Gateway) -> None:
    _delegated(gateway)
    gateway.stores.agent_identity.current.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "logged"),
    [
        pytest.param(
            lambda gateway: _delegated(gateway, enabled=False), "agent invoice-bot is disabled", id="j4_disabled"
        ),
        pytest.param(
            lambda gateway: _delegated(gateway, active=False), "agent invoice-bot is disabled", id="j4_unbound"
        ),
        pytest.param(_no_grant, f"user {MARIA} has no grant for agent invoice-bot", id="j5_no_grant"),
        pytest.param(_revision_moves, "Agent identity changed during authentication", id="j6_revision_moved"),
    ],
)
async def test_agent_refusals_at_redemption_are_invalid_grant_with_the_reason_logged(
    gateway: Gateway, setup: Callable[[Gateway], None], logged: str, caplog: pytest.LogCaptureFixture
) -> None:
    setup(gateway)

    with caplog.at_level(logging.WARNING):
        refusal: Final = await _redeem()

    assert isinstance(refusal, SubjectTokenRefusal)
    assert refusal.error == "invalid_grant"
    assert logged in caplog.text


@pytest.mark.asyncio
async def test_j2_main_refusals_run_first_and_never_look_up_a_binding(gateway: Gateway) -> None:
    _delegated(gateway)

    refusal: Final = await _redeem({**ASSERTION, "scope": "openid"})

    assert isinstance(refusal, SubjectTokenRefusal)
    assert gateway.lookups() == 0


@pytest.mark.asyncio
async def test_a_binding_read_that_fails_at_redemption_is_retryable(gateway: Gateway) -> None:
    _delegated(gateway)
    gateway.client.writer_db.litellm_agentidentity.find_unique.side_effect = RuntimeError("db down")

    refusal: Final = await _redeem()

    assert isinstance(refusal, SubjectTokenRefusal)
    assert refusal.error == "temporarily_unavailable"


def _session(stamp: AgentStamp | None = AgentStamp(agent_id="invoice-bot", binding_revision="r1")) -> str:
    return ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        LiteLLM_UserTable(user_id=MARIA, user_email=MARIA, user_role="internal_user"), agent=stamp
    )


async def _send(session: str, route: str = "/v1/chat/completions") -> tuple[object, ...]:
    try:
        auth: Final = await user_api_key_auth(
            request=_request(route),
            api_key=f"Bearer {session}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            custom_litellm_key_header=None,
        )
    except ProxyException as refused:
        return ("refused", refused.code, refused.message)
    context: Final = auth.managed_agent_context
    return ("admitted", auth.agent_id, context.mode if context else None, auth.user_id)


@pytest.mark.asyncio
async def test_a_stamped_session_runs_as_the_delegated_agent_for_its_person(gateway: Gateway) -> None:
    agent: Final = okta_agent(mode="delegated")
    gateway.bind(agent.model_copy(update={"object_permission": {"models": ["gpt-test"]}}))
    _person(gateway)

    assert await _send(_session()) == ("admitted", "invoice-bot", "delegated", MARIA)


@pytest.mark.asyncio
async def test_an_unstamped_session_takes_todays_path(gateway: Gateway) -> None:
    _delegated(gateway)

    assert await _send(_session(None)) == ("admitted", None, None, MARIA)
    assert gateway.lookups() == 0


def _deleted(gateway: Gateway) -> None:
    _person(gateway)


def _moved(gateway: Gateway) -> None:
    agent: Final = okta_agent(mode="delegated")
    assert agent.identity is not None
    gateway.bind(agent.model_copy(update={"identity": agent.identity.model_copy(update={"revision": "r2"})}))
    _person(gateway)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "route", "message"),
    [
        pytest.param(_deleted, "/v1/chat/completions", "Agent no longer exists", id="j8_deleted"),
        pytest.param(
            lambda gateway: _delegated(gateway, enabled=False),
            "/v1/chat/completions",
            "Agent execution is disabled",
            id="j8_disabled",
        ),
        pytest.param(
            lambda gateway: _delegated(gateway, active=False),
            "/v1/chat/completions",
            "Agent execution is disabled",
            id="j8_unbound",
        ),
        pytest.param(_moved, "/v1/chat/completions", "Agent binding changed; redeem a new assertion", id="j8_rebound"),
        pytest.param(
            _autonomous_only,
            "/v1/chat/completions",
            "Agent is not enabled for this execution mode",
            id="j8_now_autonomous",
        ),
        pytest.param(
            _no_grant,
            "/v1/chat/completions",
            "The delegated user is not permitted to invoke this agent",
            id="j8_grant_revoked",
        ),
        pytest.param(
            _delegated,
            "/key/generate",
            "Agent identities can only access inference and agent discovery routes",
            id="j9",
        ),
    ],
)
async def test_a_stamped_session_rechecks_its_agent_on_every_request(
    gateway: Gateway, setup: Callable[[Gateway], None], route: str, message: str
) -> None:
    setup(gateway)

    outcome: Final = await _send(_session(), route)

    assert outcome[:2] == ("refused", "403")
    assert message in str(outcome[2])


@pytest.mark.asyncio
async def test_a_session_naming_a_managed_agent_without_a_revision_is_refused_never_served_as_the_person(
    gateway: Gateway,
) -> None:
    _delegated(gateway)
    stamped: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(_session())
    assert stamped is not None
    older_reader: Final = encrypt_bearer_token(
        stamped.model_copy(update={"agent_binding_revision": None}).model_dump_json(exclude_none=True),
        prefix=LITELLM_SESSION_TOKEN_PREFIX,
    )

    outcome: Final = await _send(older_reader)

    assert outcome[:2] == ("refused", "403")
    assert "bound identity provider token" in str(outcome[2])


@pytest.mark.asyncio
async def test_a_grant_lookup_that_cannot_finish_at_redemption_is_retryable(gateway: Gateway) -> None:
    _delegated(gateway)
    gateway.stores.user.rows[MARIA] = native_database_failure("unreachable")

    refusal: Final = await _redeem()

    assert isinstance(refusal, SubjectTokenRefusal)
    assert refusal.error == "temporarily_unavailable"


@pytest.mark.asyncio
async def test_a_redemption_with_no_database_is_never_stamped(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)

    assert await _proxy_agent_stamp(ASSERTION, APP, SubjectIdentity(user_id=MARIA)) is None


@pytest.mark.asyncio
async def test_a_stamped_session_whose_agent_cannot_be_read_is_retryable(gateway: Gateway) -> None:
    _delegated(gateway)
    gateway.client.writer_db.litellm_agentstable.find_unique.side_effect = RuntimeError("db down")

    outcome: Final = await _send(_session())

    assert outcome[:2] == ("refused", "503")


@pytest.mark.asyncio
async def test_redemption_checks_the_current_app_binding(gateway: Gateway) -> None:
    _delegated(gateway)
    gateway.bind(okta_agent(mode="delegated", client="replacement-client"))

    result: Final = await _redeem()

    assert isinstance(result, SubjectTokenRefusal)
    assert result.error == "invalid_grant"


@pytest.mark.asyncio
async def test_redemption_rejects_a_retired_app_binding(gateway: Gateway) -> None:
    _delegated(gateway)
    gateway.identities.clear()
    _retired(gateway)

    result: Final = await _redeem()

    assert isinstance(result, SubjectTokenRefusal)
    assert result.error == "invalid_grant"


@pytest.mark.asyncio
async def test_id_jag_redemption_rejects_missing_binding_required_scopes(gateway: Gateway) -> None:
    _delegated(gateway, scopes=("litellm:mcp", "litellm:llm"))

    refusal: Final = await _redeem(ASSERTION)

    assert isinstance(refusal, SubjectTokenRefusal)
    assert refusal.error == "invalid_grant"


@pytest.mark.asyncio
async def test_id_jag_redemption_allows_when_binding_required_scopes_present(gateway: Gateway) -> None:
    _delegated(gateway, scopes=("litellm:mcp", "litellm:llm"))

    result: Final = await _redeem({**ASSERTION, "scope": "litellm:mcp litellm:llm"})

    assert isinstance(result, AssertionIdentity)
    assert result.agent is not None and result.agent.agent_id == "invoice-bot"


@pytest.mark.asyncio
async def test_id_jag_resolves_act_sub_before_resource_client_id() -> None:
    from litellm.proxy.agent_endpoints.okta_identity import IdJagAgents, OktaIssuer, id_jag_agent
    from litellm.types.proxy.agent_identity import AgentStamp

    bound: Final = okta_agent(mode="delegated", client="0oa-agent-app")
    lookup: Final = AsyncMock(
        side_effect=lambda org, identifier, *, check_retired: bound if identifier == "0oa-agent-app" else None
    )

    async def grants(user_id: str, team_id: str | None, /) -> frozenset[str]:
        return frozenset({bound.agent_id})

    async def record(context: object, /) -> None:
        return None

    stamp: Final = await id_jag_agent(
        {"iss": ORG_SERVER, "act": {"sub": "0oa-agent-app"}},
        "litellm-portfolio-demo",
        MARIA,
        None,
        IdJagAgents({ORG_SERVER: OktaIssuer("acme", accepts_access_tokens=False)}, lookup, grants, record),
    )

    assert stamp == AgentStamp(agent_id=bound.agent_id, binding_revision=bound.identity.revision)
    assert [call.args[1] for call in lookup.call_args_list] == ["0oa-agent-app"]


@pytest.mark.asyncio
async def test_id_jag_resolves_act_sub_matching_workload_principal_id() -> None:
    from litellm.proxy.agent_endpoints.okta_identity import IdJagAgents, OktaIssuer, id_jag_agent
    from litellm.types.proxy.agent_identity import AgentStamp

    base: Final = okta_agent(mode="delegated", client="0oa-agent-app")
    assert base.identity is not None
    bound: Final = base.model_copy(
        update={"identity": base.identity.model_copy(update={"workload_principal_id": "wlp-agent-123"})}
    )

    async def lookup(org: str, identifier: str, /, *, check_retired: bool) -> object:
        return bound if identifier == "wlp-agent-123" else None

    async def grants(user_id: str, team_id: str | None, /) -> frozenset[str]:
        return frozenset({bound.agent_id})

    async def record(context: object, /) -> None:
        return None

    stamp: Final = await id_jag_agent(
        {"iss": ORG_SERVER, "act": {"sub": "wlp-agent-123"}},
        "litellm-portfolio-demo",
        MARIA,
        None,
        IdJagAgents({ORG_SERVER: OktaIssuer("acme", accepts_access_tokens=False)}, lookup, grants, record),
    )

    assert stamp == AgentStamp(agent_id=bound.agent_id, binding_revision=bound.identity.revision)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_act", ["not-a-dict", {}, {"sub": ""}, {"sub": 123}])
async def test_id_jag_malformed_act_fails_closed(bad_act: object) -> None:
    from litellm.proxy.agent_endpoints.okta_identity import IdJagAgents, OktaIssuer, id_jag_agent
    from litellm.types.proxy.agent_identity import AgentIdentityFailure

    async def lookup(org: str, identifier: str, /, *, check_retired: bool) -> None:
        return None

    async def grants(user_id: str, team_id: str | None, /) -> frozenset[str]:
        return frozenset()

    async def record(context: object, /) -> None:
        return None

    result: Final = await id_jag_agent(
        {"iss": ORG_SERVER, "act": bad_act},
        APP,
        MARIA,
        None,
        IdJagAgents({ORG_SERVER: OktaIssuer("acme", accepts_access_tokens=False)}, lookup, grants, record),
    )

    assert isinstance(result, AgentIdentityFailure)
    assert result.message == "Invalid actor claim"


@pytest.mark.asyncio
async def test_id_jag_falls_back_to_client_id_when_act_sub_is_unbound() -> None:
    from litellm.proxy.agent_endpoints.okta_identity import IdJagAgents, OktaIssuer, id_jag_agent
    from litellm.types.proxy.agent_identity import AgentStamp

    bound: Final = okta_agent(mode="delegated", client=APP)
    lookup: Final = AsyncMock(
        side_effect=lambda org, identifier, *, check_retired: bound if identifier == APP else None
    )

    async def grants(user_id: str, team_id: str | None, /) -> frozenset[str]:
        return frozenset({bound.agent_id})

    async def record(context: object, /) -> None:
        return None

    stamp: Final = await id_jag_agent(
        {"iss": ORG_SERVER, "act": {"sub": "unbound-actor"}},
        APP,
        MARIA,
        None,
        IdJagAgents({ORG_SERVER: OktaIssuer("acme", accepts_access_tokens=False)}, lookup, grants, record),
    )

    assert stamp == AgentStamp(agent_id=bound.agent_id, binding_revision=bound.identity.revision)
    assert [call.args[1] for call in lookup.call_args_list] == ["unbound-actor", APP]


@pytest.mark.asyncio
async def test_id_jag_autonomous_only_act_sub_does_not_fall_through_to_client_id() -> None:
    from litellm.proxy.agent_endpoints.okta_identity import IdJagAgents, OktaIssuer, id_jag_agent
    from litellm.types.proxy.agent_identity import AgentIdentityFailure

    auto_actor: Final = okta_agent(agent_id="auto-actor", mode="autonomous", client="0oa_auto_actor")
    del_client: Final = okta_agent(agent_id="del-client", mode="delegated", client=APP)
    lookup: Final = AsyncMock(
        side_effect=lambda org, identifier, *, check_retired: (
            auto_actor if identifier == "0oa_auto_actor" else del_client if identifier == APP else None
        )
    )

    async def grants(user_id: str, team_id: str | None, /) -> frozenset[str]:
        return frozenset({del_client.agent_id})

    async def record(context: object, /) -> None:
        return None

    result: Final = await id_jag_agent(
        {"iss": ORG_SERVER, "act": {"sub": "0oa_auto_actor"}},
        APP,
        MARIA,
        None,
        IdJagAgents({ORG_SERVER: OktaIssuer("acme", accepts_access_tokens=False)}, lookup, grants, record),
    )

    assert isinstance(result, AgentIdentityFailure)
    assert "not enabled for this execution mode" in result.message
    assert [call.args[1] for call in lookup.call_args_list] == ["0oa_auto_actor"]


@pytest.mark.asyncio
async def test_id_jag_rejects_whitespace_only_act_sub() -> None:
    from litellm.proxy.agent_endpoints.okta_identity import IdJagAgents, OktaIssuer, id_jag_agent
    from litellm.types.proxy.agent_identity import AgentIdentityFailure

    lookup: Final = AsyncMock(return_value=None)

    async def grants(user_id: str, team_id: str | None, /) -> frozenset[str]:
        return frozenset()

    async def record(context: object, /) -> None:
        return None

    result: Final = await id_jag_agent(
        {"iss": ORG_SERVER, "act": {"sub": "   "}},
        APP,
        MARIA,
        None,
        IdJagAgents({ORG_SERVER: OktaIssuer("acme", accepts_access_tokens=False)}, lookup, grants, record),
    )

    assert isinstance(result, AgentIdentityFailure)
    assert result.message == "Invalid actor claim"


@pytest.mark.asyncio
async def test_id_jag_with_custom_required_scopes_redeems_and_keeps_route_grant_narrow(gateway: Gateway) -> None:
    _delegated(gateway, scopes=("llm.invoke",))

    admitted: Final = await _redeem({**ASSERTION, "scope": "litellm:llm llm.invoke"})
    assert isinstance(admitted, AssertionIdentity)
    assert (admitted.scope, admitted.allowed_routes) == ("litellm:llm", ("llm_api_routes_without_mcp",))
    assert admitted.agent == AgentStamp(agent_id="invoice-bot", binding_revision="r1")

    missing_custom: Final = await _redeem({**ASSERTION, "scope": "litellm:llm"})
    assert isinstance(missing_custom, SubjectTokenRefusal)
    assert missing_custom.error == "invalid_grant"

    missing_route: Final = await _redeem({**ASSERTION, "scope": "llm.invoke"})
    assert isinstance(missing_route, SubjectTokenRefusal)
    assert missing_route.error == "invalid_scope"
