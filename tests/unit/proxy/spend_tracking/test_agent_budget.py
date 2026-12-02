from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from litellm import BudgetExceededError
from litellm.proxy._types import IdJagRequestingApp, LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_caller import (
    allows_caller_user_attribution,
    resolve_caller_user_attribution,
)
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_bearer_token
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    AssertionIdentity,
    MintedProxyCredential,
    SubjectIdentity,
    assertion_credential_response,
)
from litellm.proxy.mcp_server.id_jag_grant import AssertionRedemption, IdJagPrerequisites, identity_from_id_jag
from litellm.proxy.spend_tracking.agent_budget import (
    AgentBudgetStore,
    build_agent_budget_usage_map,
    resolve_request_agent_id,
)
from litellm.types.agents import AgentCaller


@pytest.mark.asyncio
async def test_id_jag_binds_requesting_app_agent_id() -> None:
    app: Final = IdJagRequestingApp(client_id="okta-strands-app", agent_id="code-gen-agent")
    prereqs: Final = IdJagPrerequisites(
        jwt_auth_enabled=True,
        has_database=True,
        licensed=True,
        maps_jwts_to_virtual_keys=False,
        shared_replay_store=True,
        base_url="https://gw.example.com",
        requesting_apps=(app,),
    )
    import base64
    import json

    header: Final = (
        base64.urlsafe_b64encode(json.dumps({"alg": "RS256", "typ": "oauth-id-jag+jwt"}).encode()).rstrip(b"=").decode()
    )
    payload: Final = base64.urlsafe_b64encode(json.dumps({"sub": "alice@company.com"}).encode()).rstrip(b"=").decode()
    redemption: Final = AssertionRedemption(
        assertion=f"{header}.{payload}.sig",
        client_id="okta-strands-app",
        client_secret=None,
        authorization_header=None,
        team_id="team-eng",
        audiences=("https://gw.example.com",),
        now=1_000.0,
        leeway_seconds=30,
    )

    async def fake_decode(_token: str, _aud: tuple[str, ...], _leeway: int = 0) -> dict[str, object]:
        return {
            "iss": "https://idp.example.com",
            "sub": "alice@company.com",
            "aud": "https://gw.example.com",
            "client_id": "okta-strands-app",
            "jti": "jti-123",
            "exp": 1_600.0,
            "scope": "litellm:llm",
        }

    async def fake_resolve(_claims: object, team_id: str | None) -> SubjectIdentity:
        return SubjectIdentity(user_id="alice@company.com", team_id=team_id)

    identity: Final = await identity_from_id_jag(
        redemption=redemption,
        prerequisites=prereqs,
        decode=fake_decode,
        resolve_subject=fake_resolve,
    )
    assert isinstance(identity, AssertionIdentity)
    assert identity.user_id == "alice@company.com"
    assert identity.team_id == "team-eng"
    assert identity.agent_id == "code-gen-agent"


def test_cli_jwt_token_round_trips_agent_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt-key-1234567890")
    token: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id="alice@company.com", user_role="internal_user", models=[]),
        team_id="team-eng",
        agent_id="code-gen-agent",
    )
    decrypted: Final = decrypt_bearer_token(token, prefix="litellm_login_")
    assert decrypted is not None
    parsed: Final = UserAPIKeyAuth.model_validate_json(decrypted)
    assert parsed.user_id == "alice@company.com"
    assert parsed.team_id == "team-eng"
    assert parsed.agent_id == "code-gen-agent"


def test_assertion_credential_response_includes_agent_id() -> None:
    minted: Final = MintedProxyCredential(
        key="sk-minted",
        expires_in=3600,
        user_id="alice@company.com",
        team_id="team-eng",
        agent_id="code-gen-agent",
    )
    response: Final = assertion_credential_response(minted, "litellm.llm")
    assert b'"agent_id":"code-gen-agent"' in response.body


@pytest.mark.asyncio
async def test_caller_user_attribution_requires_opt_in() -> None:
    base: Final = UserAPIKeyAuth(
        api_key="sk-agent",
        agent_id="code-gen-agent",
        metadata={},
    )
    base.agent_caller = AgentCaller(user_id="alice@company.com", team_id="team-eng")
    assert not allows_caller_user_attribution(base)
    resolved: Final = await resolve_caller_user_attribution(base)
    assert resolved is base
    assert resolved.user_id is None


@pytest.mark.asyncio
async def test_caller_user_attribution_binds_existing_user_without_mutating_cache() -> None:
    base: Final = UserAPIKeyAuth(
        api_key="sk-agent",
        agent_id="code-gen-agent",
        metadata={"allow_caller_user_attribution": True},
    )
    base.agent_caller = AgentCaller(user_id="alice@company.com", team_id="team-eng")
    alice: Final = LiteLLM_UserTable(user_id="alice@company.com", teams=["team-eng"])
    with patch(
        "litellm.proxy.agent_endpoints.auth.agent_caller.load_agent_caller_user",
        new=AsyncMock(return_value=alice),
    ):
        resolved: Final = await resolve_caller_user_attribution(base)
    assert resolved is not base
    assert base.user_id is None
    assert resolved.user_id == "alice@company.com"
    assert resolved.team_id == "team-eng"
    assert resolved.agent_id == "code-gen-agent"


@pytest.mark.asyncio
async def test_caller_user_attribution_rejects_unknown_user_and_non_member_team() -> None:
    base: Final = UserAPIKeyAuth(
        api_key="sk-agent",
        agent_id="code-gen-agent",
        metadata={"allow_caller_user_attribution": True},
    )
    base.agent_caller = AgentCaller(user_id="ghost@company.com", team_id="team-eng")
    with (
        patch(
            "litellm.proxy.agent_endpoints.auth.agent_caller.load_agent_caller_user",
            new=AsyncMock(return_value=None),
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        _ = await resolve_caller_user_attribution(base)
    assert exc_info.value.status_code == 403

    alice_other_team: Final = LiteLLM_UserTable(user_id="ghost@company.com", teams=["team-other"])
    with (
        patch(
            "litellm.proxy.agent_endpoints.auth.agent_caller.load_agent_caller_user",
            new=AsyncMock(return_value=alice_other_team),
        ),
        pytest.raises(HTTPException) as team_exc,
    ):
        _ = await resolve_caller_user_attribution(base)
    assert team_exc.value.status_code == 403


@dataclass
class _FakeTable:
    rows: dict[tuple[object, ...], SimpleNamespace] = field(default_factory=dict)

    async def find_unique(self, where: dict[str, object], **_kwargs: object) -> SimpleNamespace | None:
        if "agent_id" in where:
            return self.rows.get((where["agent_id"],))
        if "agent_name" in where:
            return next((r for r in self.rows.values() if getattr(r, "agent_name", None) == where["agent_name"]), None)
        if "team_id_agent_id" in where:
            k = where["team_id_agent_id"]
            assert isinstance(k, dict)
            return self.rows.get((k["team_id"], k["agent_id"]))
        if "team_id_user_id_agent_id" in where:
            k = where["team_id_user_id_agent_id"]
            assert isinstance(k, dict)
            return self.rows.get((k["team_id"], k["user_id"], k["agent_id"]))
        if "user_id_agent_id" in where:
            k = where["user_id_agent_id"]
            assert isinstance(k, dict)
            return self.rows.get((k["user_id"], k["agent_id"]))
        return None

    async def find_many(self, where: dict[str, object] | None = None, **_kwargs: object) -> list[SimpleNamespace]:
        rows = list(self.rows.values())
        if where and "agent_id" in where and isinstance(where["agent_id"], dict) and "in" in where["agent_id"]:
            allowed = set(where["agent_id"]["in"])
            rows = [r for r in rows if getattr(r, "agent_id", None) in allowed]
        return rows

    async def create(self, data: dict[str, object]) -> SimpleNamespace:
        row: Final = SimpleNamespace(
            agent_id=data["agent_id"],
            spend=data.get("spend", 0.0),
            max_budget=data.get("max_budget"),
            default_member_max_budget=data.get("default_member_max_budget"),
            budget_duration=data.get("budget_duration"),
            window_spend=0.0,
            window_end=None,
        )
        if "team" in data:
            team_conn = data["team"]
            assert isinstance(team_conn, dict)
            team_id = team_conn["connect"]["team_id"]
            self.rows[(team_id, data["agent_id"])] = row
        elif "membership" in data:
            mem_conn = data["membership"]
            assert isinstance(mem_conn, dict)
            composite = mem_conn["connect"]["user_id_team_id"]
            self.rows[(composite["team_id"], composite["user_id"], data["agent_id"])] = row
        elif "user" in data:
            user_conn = data["user"]
            assert isinstance(user_conn, dict)
            user_id = user_conn["connect"]["user_id"]
            self.rows[(user_id, data["agent_id"])] = row
        return row

    async def upsert(self, where: dict[str, object], data: dict[str, object]) -> SimpleNamespace:
        existing: Final = await self.find_unique(where)
        if existing is None:
            create_data = data["create"]
            assert isinstance(create_data, dict)
            return await self.create(create_data)
        update_data = data["update"]
        assert isinstance(update_data, dict)
        for key, value in update_data.items():
            setattr(existing, key, value)
        return existing

    async def update(self, where: dict[str, object], data: dict[str, object]) -> SimpleNamespace | None:
        row: Final = await self.find_unique(where)
        if row is None:
            return None
        spend_update = data.get("spend")
        if isinstance(spend_update, dict) and "increment" in spend_update:
            row.spend += float(spend_update["increment"])
        return row


def _fake_prisma(
    *,
    agents: _FakeTable | None = None,
    team_agent: _FakeTable | None = None,
    member_agent: _FakeTable | None = None,
    user_agent: _FakeTable | None = None,
) -> SimpleNamespace:
    db: Final = SimpleNamespace(
        litellm_agentstable=agents or _FakeTable(),
        litellm_teamagentspend=team_agent or _FakeTable(),
        litellm_teammemberagentspend=member_agent or _FakeTable(),
        litellm_useragentspend=user_agent or _FakeTable(),
        litellm_teammembership=_FakeTable(),
    )
    return SimpleNamespace(writer_db=db)


@pytest.mark.asyncio
async def test_agent_budget_store_enforces_global_team_member_and_user_limits() -> None:
    async def _fallback_spend(*, counter_key: str, fallback_spend: float, max_budget: float | None) -> float:
        return fallback_spend

    # 1. Agent global ceiling blocks
    agents_over: Final = _FakeTable(
        rows={
            ("ag-1",): SimpleNamespace(
                agent_id="ag-1",
                agent_name="code-gen-agent",
                spend=100.0,
                max_budget=100.0,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            )
        }
    )
    store_over: Final = AgentBudgetStore(_fake_prisma(agents=agents_over))  # type: ignore[arg-type]
    with (
        patch("litellm.proxy.proxy_server.get_current_spend", new=_fallback_spend),
        pytest.raises(BudgetExceededError) as exc,
    ):
        await store_over.check(agent_id="ag-1", team_id="team-eng", user_id="alice")
    assert exc.value.entity_type == "agent"

    # 2. Team default member limit blocks Alice even without explicit member override
    agents_ok: Final = _FakeTable(
        rows={
            ("ag-1",): SimpleNamespace(
                agent_id="ag-1",
                agent_name="code-gen-agent",
                spend=5.0,
                max_budget=500.0,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            )
        }
    )
    team_tbl: Final = _FakeTable(
        rows={
            ("team-eng", "ag-1"): SimpleNamespace(
                agent_id="ag-1",
                spend=10.0,
                max_budget=100.0,
                default_member_max_budget=5.0,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            )
        }
    )
    member_tbl: Final = _FakeTable(
        rows={
            ("team-eng", "alice", "ag-1"): SimpleNamespace(
                agent_id="ag-1",
                spend=5.5,
                max_budget=None,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            )
        }
    )
    store_member: Final = AgentBudgetStore(
        _fake_prisma(agents=agents_ok, team_agent=team_tbl, member_agent=member_tbl)  # type: ignore[arg-type]
    )
    with (
        patch("litellm.proxy.proxy_server.get_current_spend", new=_fallback_spend),
        pytest.raises(BudgetExceededError) as member_exc,
    ):
        await store_member.check(agent_id="ag-1", team_id="team-eng", user_id="alice")
    assert member_exc.value.entity_type == "team_member_agent"

    # 3. Record spend creates and increments all 3 scopes
    team_w: Final = _FakeTable()
    member_w: Final = _FakeTable()
    user_w: Final = _FakeTable()
    store_w: Final = AgentBudgetStore(
        _fake_prisma(agents=agents_ok, team_agent=team_w, member_agent=member_w, user_agent=user_w)  # type: ignore[arg-type]
    )
    with patch("litellm.proxy.proxy_server.redis_usage_cache", new=None):
        await store_w.record_spend(agent_id="ag-1", team_id="team-eng", user_id="alice", spend=0.25)
        await store_w.record_spend(agent_id="ag-1", team_id="team-eng", user_id="alice", spend=0.50)
    assert team_w.rows[("team-eng", "ag-1")].spend == pytest.approx(0.75)
    assert member_w.rows[("team-eng", "alice", "ag-1")].spend == pytest.approx(0.75)
    assert user_w.rows[("alice", "ag-1")].spend == pytest.approx(0.75)


def test_resolve_request_agent_id_precedence() -> None:
    assert resolve_request_agent_id("key-ag", "invoked-ag", {"x-litellm-agent-id": "hdr-ag"}) == "invoked-ag"
    assert resolve_request_agent_id("key-ag", None, {"x-litellm-agent-id": "hdr-ag"}) == "key-ag"
    assert resolve_request_agent_id(None, None, {"X-LiteLLM-Agent-Id": "hdr-ag"}) == "hdr-ag"
    assert resolve_request_agent_id(None, None, {}) is None


@pytest.mark.asyncio
async def test_search_agents_and_list_consumers_include_unregistered_shadow_agents() -> None:
    agents: Final = _FakeTable(
        {
            ("ag-1",): SimpleNamespace(
                agent_id="ag-1",
                agent_name="code-gen-agent",
                spend=1.25,
                max_budget=5.0,
                budget_duration="30d",
            )
        }
    )
    user_spend: Final = _FakeTable(
        {
            ("alice", "ag-1"): SimpleNamespace(
                user_id="alice",
                agent_id="ag-1",
                spend=1.25,
                max_budget=2.0,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            ),
            ("bob", "shadow-rag-agent"): SimpleNamespace(
                user_id="bob",
                agent_id="shadow-rag-agent",
                spend=0.40,
                max_budget=None,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            ),
        }
    )
    team_spend: Final = _FakeTable(
        {
            ("team-eng", "shadow-rag-agent"): SimpleNamespace(
                team_id="team-eng",
                agent_id="shadow-rag-agent",
                spend=0.40,
                max_budget=1.0,
                default_member_max_budget=0.5,
                budget_duration=None,
                window_spend=0.0,
                window_end=None,
            )
        }
    )
    store: Final = AgentBudgetStore(
        _fake_prisma(agents=agents, user_agent=user_spend, team_agent=team_spend)  # type: ignore[arg-type]
    )

    all_agents: Final = await store.search_agents(include_discovered=True)
    assert [a.agent_id for a in all_agents] == ["ag-1", "shadow-rag-agent"]
    assert all_agents[0].registered is True
    assert all_agents[1].registered is False
    assert all_agents[1].spend == pytest.approx(0.40)
    assert all_agents[1].user_count == 1
    assert all_agents[1].team_count == 1

    filtered: Final = await store.search_agents(search="shadow", include_discovered=True)
    assert [a.agent_id for a in filtered] == ["shadow-rag-agent"]

    registered_only: Final = await store.search_agents(include_discovered=False)
    assert [a.agent_id for a in registered_only] == ["ag-1"]

    consumers: Final = await store.list_consumers("shadow-rag-agent")
    assert consumers.registered is False
    assert consumers.spend == pytest.approx(0.40)
    assert [u.user_id for u in consumers.users] == ["bob"]
    assert [t.team_id for t in consumers.teams] == ["team-eng"]


@pytest.mark.asyncio
async def test_apply_agent_max_budget_and_wildcard_enforcement() -> None:
    team_agent: Final = _FakeTable()
    member_agent: Final = _FakeTable()
    user_agent: Final = _FakeTable()
    store: Final = AgentBudgetStore(
        _fake_prisma(
            team_agent=team_agent,
            member_agent=member_agent,
            user_agent=user_agent,
        )  # type: ignore[arg-type]
    )

    await store.apply_team_agent_max_budget(
        team_id="team-eng",
        agent_max_budget={"code-gen-agent": {"budget_limit": 100.0, "time_period": "30d"}},
        team_member_agent_max_budget={
            "code-gen-agent": {"budget_limit": 25.0, "time_period": "30d"},
            "*": {"budget_limit": 10.0, "time_period": "30d"},
        },
    )
    team_usage: Final = build_agent_budget_usage_map(await store.list_team("team-eng"))
    assert team_usage["code-gen-agent"]["max_budget"] == pytest.approx(100.0)
    assert team_usage["code-gen-agent"]["default_member_max_budget"] == pytest.approx(25.0)
    assert team_usage["*"]["default_member_max_budget"] == pytest.approx(10.0)

    # Seed spend on an unregistered shadow agent exceeding the '*' default member cap ($10)
    member_agent.rows[("team-eng", "alice", "unknown-shadow-agent")] = SimpleNamespace(
        team_id="team-eng",
        user_id="alice",
        agent_id="unknown-shadow-agent",
        spend=12.0,
        max_budget=None,
        budget_duration=None,
        window_spend=0.0,
        window_end=None,
    )
    with pytest.raises(BudgetExceededError):
        await store.check(agent_id="unknown-shadow-agent", team_id="team-eng", user_id="alice")

    # Member override raises Alice's cap on that shadow agent above spend -> allowed
    await store.apply_team_member_agent_max_budget(
        team_id="team-eng",
        user_id="alice",
        agent_max_budget={"unknown-shadow-agent": {"budget_limit": 50.0}},
    )
    await store.check(agent_id="unknown-shadow-agent", team_id="team-eng", user_id="alice")

    # User-level wildcard cap blocks any unregistered agent once user spend reaches it
    await store.apply_user_agent_max_budget(
        user_id="alice",
        agent_max_budget={"*": {"budget_limit": 5.0}},
    )
    user_agent.rows[("alice", "another-shadow-agent")] = SimpleNamespace(
        user_id="alice",
        agent_id="another-shadow-agent",
        spend=6.0,
        max_budget=None,
        budget_duration=None,
        window_spend=0.0,
        window_end=None,
    )
    with pytest.raises(BudgetExceededError):
        await store.check(agent_id="another-shadow-agent", team_id=None, user_id="alice")
