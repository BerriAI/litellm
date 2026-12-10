import math
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.exceptions import BudgetExceededError
from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    UI_TEAM_ID,
    LiteLLM_JWTAuth,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import PersonalKeyOwnerTeams, get_key_object
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker
from litellm.proxy.mcp_server.auth import auth_profile_grants
from litellm.proxy.mcp_server.auth.auth_profile_grants import caller_auth_profile_grants
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler, MCPServerAccess
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.agents import AgentResponse
from litellm.types.mcp_server.auth_profile_grants import ConflictingProfileGrant, ProfileGrants, UnreadableGrants
from litellm.types.proxy.agent_identity import ManagedAgentContext
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from tests.unit.proxy.rust_auth_stores import (
    FakeKeyStore,
    FakeTeamStore,
    RustAuthStores,
    RustStoreRows,
    install_rust_auth_stores,
)


def _permission(permission_id: str, grants: Mapping[str, str] | None = None) -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable(object_permission_id=permission_id, mcp_auth_profiles=grants)


def _caller(
    *,
    key: LiteLLM_ObjectPermissionTable | None = None,
    mode: Literal["autonomous", "delegated"] | None = None,
    team_id: str | None = "payments",
    admitted_subject: bool = False,
) -> UserAPIKeyAuth:
    managed: Final = (
        {}
        if mode is None
        else {
            "managed_agent_policy": AgentResponse(
                agent_id="agents-runner",
                agent_name="agents-runner",
                agent_card_params={},
                object_permission={"object_permission_id": "perm-agent"},
            ),
            "requires_fresh_policy": True,
        }
    )
    context: Final = (
        {}
        if mode is None
        else {
            "managed_agent_context": ManagedAgentContext(
                agent_id="agents-runner", mode=mode, user_id="reader" if mode == "delegated" else None
            )
        }
    )
    auth: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        team_id=team_id,
        agent_id=None if mode is None else "agents-runner",
        object_permission=key,
        object_permission_id=None if key is None else key.object_permission_id,
    )
    return auth.model_copy(update={"mcp_admitted_user_subject": admitted_subject, **managed, **context})


@pytest.fixture
def rust_permission_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    permissions: Final = {
        "perm-team": _permission("perm-team", TEAM),
        "perm-bots": _permission("perm-bots", {"tickets": "bots"}),
        "perm-key": KEY,
        "perm-agent": _permission("perm-agent", {"tickets": "agents"}),
    }
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(rows={"payments": {"team_id": "payments", "object_permission_id": "perm-team"}}),
            object_permission=RustStoreRows(
                reader={
                    **permissions,
                    "agent-current": _permission("agent-current", {"tickets": "retired"}),
                    "agent-deleted": _permission("agent-deleted", {"tickets": "retired"}),
                    "timeout": _permission("timeout", {"tickets": "retired"}),
                    "disconnected": _permission("disconnected", {"tickets": "retired"}),
                },
                writer={
                    **permissions,
                    "agent-current": _permission("agent-current", {"tickets": "bots"}),
                    "timeout": TimeoutError(),
                    "disconnected": RuntimeError("database disconnected"),
                },
            ),
        ),
    )
    agent_links: Final[Mapping[str, str | None]] = {
        "agents-runner": "perm-agent",
        "agents-bare": None,
        "agent-current": "agent-current",
        "agent-deleted": "agent-deleted",
        "agent-relinked": "agent-current",
        "agent-detached": None,
    }

    async def _find_agent(*, where: Mapping[str, str]) -> SimpleNamespace | None:
        agent_id: Final = where.get("agent_id", "")
        if agent_id not in agent_links:
            return None
        return SimpleNamespace(object_permission_id=agent_links[agent_id])

    prisma: Final = MagicMock()
    prisma.db.litellm_agentstable.find_unique = AsyncMock(side_effect=_find_agent)
    prisma.writer_db.litellm_agentstable.find_unique = AsyncMock(side_effect=_find_agent)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())


KEY: Final = _permission("perm-key", {"tickets": "bots"})
EMPTY: Final[Mapping[str, str]] = {}
TEAM: Final = {"tickets": "ops"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        pytest.param(_caller(), (TEAM,), id="a-single-team-grants-by-itself"),
        pytest.param(_caller(key=KEY), ({"tickets": "bots"}, TEAM), id="the-key-comes-before-the-team"),
        pytest.param(
            _caller(key=_permission("perm-empty")), (EMPTY, TEAM), id="a-key-without-grants-still-comes-before-the-team"
        ),
        pytest.param(
            _caller(key=KEY, mode="autonomous"),
            ({"tickets": "agents"}, {"tickets": "bots"}, TEAM),
            id="an-autonomous-agent-comes-before-the-key",
        ),
        pytest.param(
            _caller(key=KEY, mode="delegated"),
            (),
            id="a-delegated-agent-holds-no-carrier",
        ),
        pytest.param(_caller(key=KEY).model_copy(update={"is_session_token": True}), (TEAM,), id="session-team-only"),
        pytest.param(
            _caller(key=KEY, team_id=None), ({"tickets": "bots"},), id="a-key-without-a-team-has-no-team-step"
        ),
        pytest.param(
            _caller(key=KEY, team_id=UI_TEAM_ID), ({"tickets": "bots"},), id="the-dashboard-team-holds-no-carrier"
        ),
        pytest.param(_caller(key=KEY, team_id=""), ({"tickets": "bots"},), id="an-empty-team-id-holds-no-carrier"),
        pytest.param(
            _caller(key=_permission(""), team_id=None).model_copy(update={"object_permission_id": ""}),
            (),
            id="an-empty-key-permission-id-holds-no-carrier",
        ),
        pytest.param(
            _caller(key=KEY, admitted_subject=True),
            (),
            id="an-admitted-user-subject-skips-the-key-and-team-steps",
        ),
        pytest.param(None, (), id="no-caller-holds-no-carrier"),
    ],
)
async def test_grants_follow_the_most_specific_carrier_first(
    caller: UserAPIKeyAuth | None, expected: tuple[Mapping[str, str], ...]
) -> None:
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        pytest.param(
            UserAPIKeyAuth(api_key="hashed-key", object_permission_id="perm-bots"),
            ({"tickets": "bots"},),
            id="a-key-cached-without-its-row-is-hydrated-by-id",
        ),
        pytest.param(UserAPIKeyAuth(api_key="hashed-key"), (), id="a-key-without-a-row-grants-nothing"),
    ],
)
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_key_cached_without_its_permission_row_is_hydrated_by_id(
    caller: UserAPIKeyAuth, expected: tuple[Mapping[str, str], ...]
) -> None:
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_key_naming_a_permission_row_that_cannot_be_found_has_unreadable_grants() -> None:
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", object_permission_id="perm-missing")
    assert await caller_auth_profile_grants(caller) == UnreadableGrants()


@pytest.mark.asyncio
async def test_a_key_naming_a_permission_row_on_a_proxy_without_a_database_has_unreadable_grants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", object_permission_id="perm-missing")
    assert await caller_auth_profile_grants(caller) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize(("link", "expected"), [("perm-team", (TEAM,)), ("perm-missing", UnreadableGrants())])
async def test_a_team_cached_without_its_permission_reads_it_by_id(
    link: str, expected: tuple[Mapping[str, str], ...] | UnreadableGrants
) -> None:
    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.team("payments"), value=LiteLLM_TeamTableCachedObj(team_id="payments", object_permission_id=link)
    )
    assert await caller_auth_profile_grants(_caller()) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_team_with_an_empty_permission_id_holds_no_carrier() -> None:
    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.team("payments"), value=LiteLLM_TeamTableCachedObj(team_id="payments", object_permission_id="")
    )
    assert await caller_auth_profile_grants(_caller(key=KEY)) == ({"tickets": "bots"},)


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize(
    ("teams", "expected"), [(("payments",), (TEAM,)), (("payments", "payments"), (TEAM,)), (("payments", "design"), ())]
)
async def test_jwt_only_inherits_one_unambiguous_team(
    monkeypatch: pytest.MonkeyPatch, teams: tuple[str, ...], expected: tuple[Mapping[str, str], ...]
) -> None:
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", LiteLLM_JWTAuth(team_ids_jwt_field="groups"))
    caller: Final = _caller().model_copy(update={"jwt_claims": {"groups": list(teams)}})
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_jwt_without_team_claims_keeps_the_callers_team(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", LiteLLM_JWTAuth(team_ids_jwt_field="groups"))
    caller: Final = _caller().model_copy(update={"jwt_claims": {"sub": "reader"}})
    assert await caller_auth_profile_grants(caller) == (TEAM,)


@pytest.mark.asyncio
async def test_unreadable_agent_link_cannot_degrade_to_the_keys_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = MagicMock(**{"writer_db.litellm_agentstable.find_unique": AsyncMock(side_effect=ConnectionError)})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller: Final = _caller(key=KEY, team_id=None).model_copy(update={"agent_id": "agents-runner"})
    assert await caller_auth_profile_grants(caller) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_managed_agent_without_a_permission_holds_no_agent_grant() -> None:
    policy: Final = AgentResponse(agent_id="agents-bare", agent_name="agents-bare", agent_card_params={})
    caller: Final = _caller(key=KEY, mode="autonomous").model_copy(
        update={"agent_id": "agents-bare", "managed_agent_policy": policy}
    )
    assert await caller_auth_profile_grants(caller) == ({"tickets": "bots"}, TEAM)


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_scoped_permission_cannot_substitute_for_a_missing_key_permission() -> None:
    caller: Final = _caller(key=KEY).model_copy(update={"object_permission_id": "original"})
    assert await caller_auth_profile_grants(caller) == UnreadableGrants()


@pytest.mark.asyncio
async def test_a_validated_malformed_key_row_returns_unreadable_grants() -> None:
    row: Final = LiteLLM_ObjectPermissionTable.model_validate(
        {"object_permission_id": "perm-key", "mcp_auth_profiles": {"tickets": ["Build"]}}
    )
    assert row.mcp_auth_profiles is StoredProfileGrantError.UNREADABLE
    assert await caller_auth_profile_grants(_caller(key=row, team_id=None)) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current_agent", "expected"),
    [("original", ()), (None, UnreadableGrants()), ("new-agent", UnreadableGrants())],
)
async def test_a_key_rebound_to_another_agent_since_admission_has_unreadable_grants(
    monkeypatch: pytest.MonkeyPatch,
    current_agent: str | None,
    expected: tuple[Mapping[str, str], ...] | UnreadableGrants,
) -> None:
    caller: Final = UserAPIKeyAuth(api_key="fixture", agent_id="original")
    caller.via_virtual_key = True
    rows: Final = FakeKeyStore(
        rows={"fixture": {"token": "fixture", "agent_id": "original"}},
        writer={"fixture": {"token": "fixture", "agent_id": current_agent}},
    )
    install_rust_auth_stores(monkeypatch, RustAuthStores(key=rows))
    agents: Final = SimpleNamespace(find_unique=AsyncMock(return_value=None))
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(litellm_agentstable=agents))
    )
    refreshed: Final = await MCPRequestHandler.refresh_catalog_authority(caller)
    assert refreshed is not None and refreshed.agent_id == "original"
    assert await caller_auth_profile_grants(refreshed) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_team_cache_entry_without_the_grant_column_uses_the_saved_grant() -> None:
    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.team("payments"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="payments",
            object_permission_id="perm-team",
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="perm-team"),
        ),
    )
    assert await caller_auth_profile_grants(_caller()) == (TEAM,)


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("grants", [None, {}, {"tickets": "ops"}])
async def test_a_team_loaded_from_the_database_needs_one_permission_query(
    monkeypatch: pytest.MonkeyPatch, grants: Mapping[str, str] | None, fresh: bool
) -> None:
    rows: Final = RustStoreRows()
    rows.seed("perm-team", _permission("perm-team", grants))
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(rows={"payments": {"team_id": "payments", "object_permission_id": "perm-team"}}),
            object_permission=rows,
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller: Final = _caller().model_copy(update={"requires_fresh_policy": fresh})
    assert await caller_auth_profile_grants(caller) == (grants or {},)
    assert rows.lookups == [("perm-team", fresh)]


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [None, {}, {"tickets": "bots"}])
async def test_a_key_loaded_from_the_database_needs_one_permission_query(
    monkeypatch: pytest.MonkeyPatch, grants: Mapping[str, str] | None
) -> None:
    rows: Final = RustStoreRows()
    rows.seed("perm-key", _permission("perm-key", grants))
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            key=FakeKeyStore(rows={"hashed-key": {"token": "hashed-key", "object_permission_id": "perm-key"}}),
            object_permission=rows,
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller: Final = await get_key_object("hashed-key", proxy_server.prisma_client, proxy_server.user_api_key_cache)
    assert await caller_auth_profile_grants(caller.model_copy(update={"team_id": None})) == (grants or {},)
    assert rows.lookups == [("perm-key", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [None, {}, {"tickets": "bots"}])
async def test_a_grant_column_read_needs_only_one_writer_read(
    monkeypatch: pytest.MonkeyPatch, grants: Mapping[str, str] | None
) -> None:
    rows: Final = RustStoreRows(writer={"linked": _permission("linked", grants)})
    install_rust_auth_stores(monkeypatch, RustAuthStores(object_permission=rows))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    old: Final = LiteLLM_ObjectPermissionTable(object_permission_id="linked")
    await proxy_server.user_api_key_cache.async_set_cache(key=AuthObject.object_permission("linked"), value=old)
    caller: Final = _caller(key=old, team_id=None)
    assert await caller_auth_profile_grants(caller) == (grants or {},)
    assert await caller_auth_profile_grants(caller) == (grants or {},)
    assert rows.lookups == [("linked", True)]
    fresh: Final = caller.model_copy(update={"requires_fresh_policy": True})
    assert await caller_auth_profile_grants(fresh) == (grants or {},)
    assert rows.lookups == [("linked", True), ("linked", True)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param(None, (), id="a-config-agent-without-a-row-holds-no-carrier"),
        pytest.param(SimpleNamespace(object_permission_id=None), (), id="an-agent-linking-no-permission"),
        pytest.param(SimpleNamespace(object_permission_id="perm-team"), (TEAM,), id="an-agent-linking-a-permission"),
        pytest.param(SimpleNamespace(object_permission_id="perm-missing"), UnreadableGrants(), id="a-dangling-link"),
    ],
)
async def test_agent_grants_follow_the_current_link(
    monkeypatch: pytest.MonkeyPatch,
    row: SimpleNamespace | None,
    expected: tuple[Mapping[str, str], ...] | UnreadableGrants,
) -> None:
    table: Final = SimpleNamespace(find_unique=AsyncMock(return_value=row))
    db: Final = SimpleNamespace(litellm_agentstable=table)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db, writer_db=db))
    assert await caller_auth_profile_grants(UserAPIKeyAuth(agent_id="runner")) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_config_agent_without_a_row_keeps_the_keys_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = SimpleNamespace(find_unique=AsyncMock(return_value=None))
    db: Final = SimpleNamespace(litellm_agentstable=table)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db, writer_db=db))
    caller: Final = _caller(key=KEY, team_id=None).model_copy(update={"agent_id": "config-agent"})
    assert await caller_auth_profile_grants(caller) == ({"tickets": "bots"},)


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [None, {}, {"tickets": "Build"}])
async def test_catalog_refresh_and_grant_read_share_one_writer_permission(
    monkeypatch: pytest.MonkeyPatch, grants: Mapping[str, str] | None
) -> None:
    key: Final = FakeKeyStore(writer={"fixture": {"token": "fixture", "object_permission_id": "linked"}})
    rows: Final = RustStoreRows(writer={"linked": _permission("linked", grants)})
    install_rust_auth_stores(monkeypatch, RustAuthStores(key=key, object_permission=rows))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller: Final = UserAPIKeyAuth(api_key="fixture", object_permission_id="linked")
    caller.via_virtual_key = True

    refreshed: Final = await MCPRequestHandler.refresh_catalog_authority(caller)
    assert refreshed is not None
    assert await caller_auth_profile_grants(refreshed) == (grants or {},)
    assert key.lookups == [("fixture", True)]
    assert rows.lookups == [("linked", True)]

    rows.writer["linked"] = _permission("linked", TEAM)
    assert await caller_auth_profile_grants(refreshed) == (TEAM,)
    assert rows.lookups == [("linked", True), ("linked", True)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_agent_cache_sentinel_avoids_db_unless_fresh_policy_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.agent_object_permission("runner"), value="__agent_no_mcp_permission__"
    )
    replica: Final = AsyncMock(return_value=None)
    writer: Final = AsyncMock(return_value=SimpleNamespace(object_permission_id="perm-team"))
    prisma: Final = MagicMock(
        **{"db.litellm_agentstable.find_unique": replica, "writer_db.litellm_agentstable.find_unique": writer}
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    assert await caller_auth_profile_grants(UserAPIKeyAuth(agent_id="runner")) == ()
    replica.assert_not_awaited()
    writer.assert_not_awaited()
    fresh: Final = UserAPIKeyAuth(agent_id="runner").model_copy(update={"requires_fresh_policy": True})
    assert await caller_auth_profile_grants(fresh) == (TEAM,)
    writer.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_a_writer_timeout_reading_a_missing_grant_column_records_the_stall() -> None:
    caller: Final = _caller(key=LiteLLM_ObjectPermissionTable(object_permission_id="timeout"), team_id=None)
    db_lookup_stall_tracker.clear()
    try:
        assert await caller_auth_profile_grants(caller) == UnreadableGrants()
        assert db_lookup_stall_tracker.stalled_within(math.inf)
    finally:
        db_lookup_stall_tracker.clear()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize("link", ["timeout", "disconnected"])
async def test_fresh_key_permission_store_failure_returns_unreadable_grants(link: str) -> None:
    caller: Final = UserAPIKeyAuth(
        object_permission_id=link, object_permission=_permission(link, {"tickets": "retired"})
    )
    assert await caller_auth_profile_grants(caller) == ({"tickets": "retired"},)
    fresh: Final = caller.model_copy(update={"requires_fresh_policy": True})
    assert await caller_auth_profile_grants(fresh) == UnreadableGrants()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_an_agent_caches_its_link_on_normal_calls_and_reads_writer_when_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replica: Final = AsyncMock(return_value=SimpleNamespace(object_permission_id="perm-team"))
    writer: Final = AsyncMock(return_value=SimpleNamespace(object_permission_id="agent-current"))
    prisma: Final = MagicMock(
        **{"db.litellm_agentstable.find_unique": replica, "writer_db.litellm_agentstable.find_unique": writer}
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    normal: Final = UserAPIKeyAuth(agent_id="runner", team_id="payments", requires_fresh_policy=False)
    assert await caller_auth_profile_grants(normal) == (TEAM, TEAM)
    assert await caller_auth_profile_grants(normal) == (TEAM, TEAM)
    replica.assert_awaited_once()
    writer.assert_not_awaited()
    fresh: Final = normal.model_copy(update={"requires_fresh_policy": True})
    assert await caller_auth_profile_grants(fresh) == ({"tickets": "bots"}, TEAM)
    writer.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", [UserAPIKeyAuth(agent_id="runner"), UserAPIKeyAuth(team_id="payments")])
async def test_agents_and_teams_hold_no_grants_without_a_database(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    assert await caller_auth_profile_grants(caller) == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize("admitted_grants", [None, {"tickets": "retired"}])
@pytest.mark.parametrize(
    ("link", "expected"), [("agent-current", ({"tickets": "bots"},)), ("agent-deleted", UnreadableGrants())]
)
async def test_a_managed_agent_reads_its_permissions_current_grants(
    link: str, admitted_grants: Mapping[str, str] | None, expected: tuple[Mapping[str, str], ...] | UnreadableGrants
) -> None:
    stale: Final = _permission(link, {"tickets": "retired"})
    await proxy_server.user_api_key_cache.async_set_cache(key=AuthObject.object_permission(link), value=stale)
    admitted: Final = {
        "object_permission_id": link,
        **({} if admitted_grants is None else {"mcp_auth_profiles": admitted_grants}),
    }
    policy: Final = AgentResponse(agent_id=link, agent_name=link, agent_card_params={}, object_permission=admitted)
    caller: Final = UserAPIKeyAuth(agent_id=policy.agent_id).model_copy(
        update={"managed_agent_policy": policy, "requires_fresh_policy": True}
    )
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
@pytest.mark.parametrize(("agent_id", "expected"), [("agent-relinked", ({"tickets": "bots"},)), ("agent-detached", ())])
async def test_a_managed_agent_refreshes_a_relinked_or_detached_permission_row(
    agent_id: str, expected: tuple[Mapping[str, str], ...]
) -> None:
    policy: Final = AgentResponse(
        agent_id=agent_id,
        agent_name=agent_id,
        agent_card_params={},
        object_permission={"object_permission_id": "perm-agent", "mcp_auth_profiles": {"tickets": "agents"}},
    )
    caller: Final = UserAPIKeyAuth(agent_id=agent_id).model_copy(
        update={"managed_agent_policy": policy, "requires_fresh_policy": True}
    )
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_permission_rows")
async def test_returned_grants_are_read_only_copies() -> None:
    key: Final = _permission("perm-key", {"tickets": "bots"})
    grants: Final = await caller_auth_profile_grants(_caller(key=key, team_id=None))
    assert not isinstance(grants, UnreadableGrants)
    with pytest.raises(TypeError):
        grants[0]["tickets"] = "ops"  # pyright: ignore[reportIndexIssue]  # the mutation under test must fail
    assert key.mcp_auth_profiles == {"tickets": "bots"}


@pytest.mark.asyncio
async def test_a_malformed_stored_grant_stays_unreadable_through_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    malformed: Final = LiteLLM_ObjectPermissionTable.model_validate(
        {"object_permission_id": "linked", "mcp_auth_profiles": ["Build"]}
    )
    rows: Final = RustStoreRows(writer={"linked": malformed})
    install_rust_auth_stores(monkeypatch, RustAuthStores(object_permission=rows))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller: Final = _caller(key=LiteLLM_ObjectPermissionTable(object_permission_id="linked"), team_id=None)
    assert await caller_auth_profile_grants(caller) == UnreadableGrants()
    assert await caller_auth_profile_grants(caller) == UnreadableGrants()
    assert rows.lookups == [("linked", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [None, {}, {"tickets": "bots"}])
async def test_a_key_served_from_the_cache_needs_no_grant_query(
    monkeypatch: pytest.MonkeyPatch, grants: Mapping[str, str] | None
) -> None:
    rows: Final = RustStoreRows()
    rows.seed("perm-key", _permission("perm-key", grants))
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            key=FakeKeyStore(rows={"hashed-key": {"token": "hashed-key", "object_permission_id": "perm-key"}}),
            object_permission=rows,
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    _ = await get_key_object("hashed-key", proxy_server.prisma_client, proxy_server.user_api_key_cache)
    cached: Final = await get_key_object("hashed-key", proxy_server.prisma_client, proxy_server.user_api_key_cache)
    assert await caller_auth_profile_grants(cached.model_copy(update={"team_id": None})) == (grants or {},)
    assert rows.lookups == [("perm-key", False)]


def _owner_team(
    team_id: str,
    grants: Mapping[str, str] | None = None,
    *,
    permission_id: str | None = None,
    unreadable_permission: bool = False,
) -> LiteLLM_TeamTableCachedObj:
    perm_id: Final = permission_id or f"perm-{team_id}"
    perm: Final = None if unreadable_permission else _permission(perm_id, grants)
    return LiteLLM_TeamTableCachedObj(
        team_id=team_id,
        object_permission_id=perm_id if (grants is not None or unreadable_permission or permission_id) else None,
        object_permission=perm if (grants is not None or permission_id) else None,
    )


def _personal_caller(
    *,
    key: LiteLLM_ObjectPermissionTable | None = None,
    user_id: str = "owner-1",
) -> UserAPIKeyAuth:
    return _caller(key=key, team_id=None).model_copy(update={"user_id": user_id})


def _install_personal_key_teams(
    monkeypatch: pytest.MonkeyPatch,
    status: PersonalKeyOwnerTeams,
    *,
    enabled: bool = True,
    team_server_access: Mapping[str, MCPServerAccess] | None = None,
    key_access_group_servers: tuple[str, ...] = (),
) -> None:
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=object()))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", object())
    monkeypatch.setattr(auth_profile_grants, "personal_key_inherits_team_grants", lambda _caller: enabled)
    monkeypatch.setattr(
        auth_profile_grants,
        "personal_key_owner_teams_with_status",
        AsyncMock(return_value=status),
    )
    monkeypatch.setattr(
        auth_checks,
        "get_mcp_server_ids_from_access_groups",
        AsyncMock(return_value=list(key_access_group_servers)),
    )
    default_access: Final[dict[str, MCPServerAccess]] = {}  # mutable-ok: maps each fixture team to its granted servers
    for team in status.teams:
        perm = team.object_permission
        profiles = perm.mcp_auth_profiles if perm is not None and isinstance(perm.mcp_auth_profiles, Mapping) else {}
        default_access[team.team_id] = (
            MCPServerAccess(server_ids=tuple(profiles.keys()), scope="scoped")
            if profiles
            else MCPServerAccess(server_ids=(), scope="unscoped")
        )

    async def _access(
        source: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
        require_readable_team_policy: bool = False,
    ) -> MCPServerAccess:
        del keyless_source, require_readable_team_policy
        if source is None or source.team_id is None:
            return MCPServerAccess(server_ids=(), scope="unscoped")
        if team_server_access is None:
            return default_access.get(source.team_id, MCPServerAccess(server_ids=(), scope="unscoped"))
        return team_server_access.get(source.team_id, MCPServerAccess(server_ids=(), scope="scoped"))

    async def _team_policy(
        source: UserAPIKeyAuth | None = None,
        *,
        require_readable_policy: bool = False,
    ) -> list[str]:
        del require_readable_policy
        if source is None or source.team_id is None:
            return []
        access = (
            default_access.get(source.team_id, MCPServerAccess(server_ids=(), scope="unscoped"))
            if team_server_access is None
            else team_server_access.get(source.team_id, MCPServerAccess(server_ids=(), scope="scoped"))
        )
        return list(access.server_ids)

    monkeypatch.setattr(MCPRequestHandler, "_get_allowed_mcp_servers_for_policy", staticmethod(_team_policy))
    monkeypatch.setattr(MCPRequestHandler, "get_mcp_server_access", staticmethod(_access))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("teams", "team_server_access", "expected"),
    [
        pytest.param((), None, (), id="no-owner-teams"),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}),),
            None,
            ({"tickets": "bots"},),
            id="single-owner-team",
        ),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", {"wiki": "reader"})),
            {
                "t1": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
                "t2": MCPServerAccess(server_ids=("wiki",), scope="scoped"),
            },
            ({"tickets": "bots", "wiki": "reader"},),
            id="disjoint-servers-across-owner-teams",
        ),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", {"tickets": "BOTS"})),
            None,
            ({"tickets": "bots"},),
            id="unanimous-case-insensitive-agreement",
        ),
        pytest.param(
            (
                _owner_team("t1", {"tickets": "ops", "wiki": "reader"}),
                _owner_team("t2", {"tickets": "bots", "wiki": "reader"}),
            ),
            None,
            ({"tickets": ConflictingProfileGrant(("bots", "ops")), "wiki": "reader"},),
            id="conflicting-peer-teams-isolated-per-server",
        ),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", {"tickets": "default"})),
            None,
            ({"tickets": ConflictingProfileGrant(("bots", "default"))},),
            id="named-profile-vs-explicit-default-conflicts",
        ),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", None)),
            {
                "t1": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
                "t2": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
            },
            ({"tickets": ConflictingProfileGrant(("bots", "default"))},),
            id="named-profile-vs-implicit-default-peer-team-conflicts",
        ),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", None)),
            {
                "t1": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
                "t2": MCPServerAccess(server_ids=(), scope="unscoped"),
            },
            ({"tickets": "bots"},),
            id="unscoped-peer-team-without-profile-does-not-create-false-conflict",
        ),
        pytest.param(
            (_owner_team("t1", {"tickets": "bots"}),),
            {"t1": MCPServerAccess(server_ids=(), scope="unscoped")},
            (),
            id="unscoped-team-with-stale-profile-does-not-activate-on-open-server",
        ),
    ],
)
async def test_personal_key_inherits_owner_team_profile_grants(
    monkeypatch: pytest.MonkeyPatch,
    teams: tuple[LiteLLM_TeamTableCachedObj, ...],
    team_server_access: Mapping[str, MCPServerAccess] | None,
    expected: tuple[ProfileGrants, ...],
) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(teams=teams, unreadable=False, withheld=()),
        team_server_access=team_server_access,
    )

    assert await caller_auth_profile_grants(_personal_caller()) == expected


@pytest.mark.asyncio
async def test_personal_key_skips_owner_teams_when_feature_flag_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(teams=(_owner_team("t1", {"tickets": "bots"}),), unreadable=False, withheld=()),
        enabled=False,
    )

    assert await caller_auth_profile_grants(_personal_caller()) == ()


@pytest.mark.asyncio
async def test_personal_key_own_grant_outranks_inherited_owner_teams(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", {"tickets": "ops"})),
            unreadable=False,
            withheld=(),
        ),
    )
    key: Final = _permission("perm-key", {"tickets": "key-prof"})

    assert await caller_auth_profile_grants(_personal_caller(key=key)) == (
        {"tickets": "key-prof"},
        {"tickets": ConflictingProfileGrant(("bots", "ops"))},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        pytest.param(PersonalKeyOwnerTeams(teams=(), unreadable=True, withheld=()), id="owner-team-lookup-unreadable"),
        pytest.param(
            PersonalKeyOwnerTeams(
                teams=(_owner_team("t1", {"tickets": "bots"}), _owner_team("t2", unreadable_permission=True)),
                unreadable=False,
                withheld=(),
            ),
            id="one-owner-team-permission-unreadable",
        ),
    ],
)
async def test_personal_key_fails_closed_when_any_owner_team_grant_is_unreadable(
    monkeypatch: pytest.MonkeyPatch, status: PersonalKeyOwnerTeams
) -> None:
    _install_personal_key_teams(monkeypatch, status)

    assert await caller_auth_profile_grants(_personal_caller()) == UnreadableGrants()


@pytest.mark.asyncio
async def test_personal_key_ignores_profile_grants_from_teams_without_access_to_that_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(
                _owner_team("t1", {"tickets": "bots"}),
                _owner_team("t2", {"tickets": "team2-admin", "wiki": "reader"}),
            ),
            unreadable=False,
            withheld=(),
        ),
        team_server_access={
            "t1": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
            "t2": MCPServerAccess(server_ids=("wiki",), scope="scoped"),
        },
    )

    assert await caller_auth_profile_grants(_personal_caller()) == ({"tickets": "bots", "wiki": "reader"},)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_unreadable"),
    [
        pytest.param(RuntimeError("db down"), True, id="db-error-marks-unreadable"),
        pytest.param(UserNotFoundError(user_id="user-1"), False, id="missing-user-is-readable-empty"),
    ],
)
async def test_personal_key_owner_lookup_error_marks_status_unreadable(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected_unreadable: bool
) -> None:
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(side_effect=error))
    status: Final = await auth_checks.personal_key_owner_teams_with_status(
        valid_token=_personal_caller(),
        prisma_client=MagicMock(),
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
    )

    assert status.unreadable is expected_unreadable
    assert status.teams == ()


@pytest.mark.asyncio
async def test_personal_key_team_access_check_strips_key_access_groups_and_respects_org(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_sources: Final[list[UserAPIKeyAuth]] = []  # mutable-ok: records source copies passed to access lookup
    seen_keyless: Final[list[bool]] = []  # mutable-ok: records keyless_source flag passed to access lookup

    async def fake_access(
        auth: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
        require_readable_team_policy: bool = False,
    ) -> MCPServerAccess:
        del require_readable_team_policy
        assert auth is not None
        seen_sources.append(auth)
        seen_keyless.append(keyless_source)
        return MCPServerAccess(server_ids=("wiki",), scope="scoped")

    team_same_org: Final = _owner_team("t1", {"tickets": "admin", "wiki": "reader"})
    team_other_org: Final = LiteLLM_TeamTableCachedObj(
        team_id="t2",
        organization_id="org-b",
        object_permission_id="perm-t2",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-t2",
            mcp_auth_profiles={"tickets": "other-org"},
        ),
    )
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(teams=(team_same_org, team_other_org), unreadable=False, withheld=()),
    )
    monkeypatch.setattr(MCPRequestHandler, "get_mcp_server_access", staticmethod(fake_access))

    key_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-key",
        mcp_servers=["tickets"],
        mcp_auth_profiles=None,
    )
    caller: Final = _personal_caller(key=key_perm).model_copy(
        update={"org_id": "org-a", "access_group_ids": ["grp-tickets"]}
    )

    assert await caller_auth_profile_grants(caller) == ({}, {"wiki": "reader"})
    assert len(seen_sources) == 1
    assert seen_sources[0].team_id == "t1"
    assert seen_sources[0].access_group_ids is None
    assert seen_sources[0].object_permission_id == "perm-key"
    assert seen_keyless == [False]


@pytest.mark.asyncio
async def test_personal_key_access_group_on_same_server_conflicts_with_team_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(_owner_team("t1", {"tickets": "team-a-cred", "wiki": "reader"}),),
            unreadable=False,
            withheld=(),
        ),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets", "wiki"), scope="scoped")},
        key_access_group_servers=("tickets",),
    )

    caller: Final = _personal_caller().model_copy(update={"access_group_ids": ["grp-tickets"]})

    assert await caller_auth_profile_grants(caller) == (
        {"tickets": ConflictingProfileGrant(("default", "team-a-cred")), "wiki": "reader"},
    )


@pytest.mark.asyncio
async def test_personal_key_unreadable_access_group_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    strict_flags: Final[list[bool]] = []  # mutable-ok: records strict_errors passed to access-group lookup

    async def failing_groups(*, strict_errors: bool = False, **_kwargs: object) -> list[str]:
        strict_flags.append(strict_errors)
        raise RuntimeError("cache/db unavailable")

    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(_owner_team("t1", {"tickets": "team-a-cred"}),),
            unreadable=False,
            withheld=(),
        ),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets",), scope="scoped")},
    )
    monkeypatch.setattr(auth_checks, "get_mcp_server_ids_from_access_groups", failing_groups)

    caller: Final = _personal_caller().model_copy(update={"access_group_ids": ["grp-tickets"]})

    assert await caller_auth_profile_grants(caller) == UnreadableGrants()
    assert strict_flags == [True]


@pytest.mark.asyncio
async def test_personal_key_revoked_team_profile_not_activated_by_key_or_org_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(_owner_team("t1", {"tickets": "revoked-team-cred"}),),
            unreadable=False,
            withheld=(),
        ),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets",), scope="scoped")},
    )
    monkeypatch.setattr(
        MCPRequestHandler,
        "_get_allowed_mcp_servers_for_policy",
        staticmethod(AsyncMock(return_value=[])),
    )

    assert await caller_auth_profile_grants(_personal_caller()) == ()


@pytest.mark.asyncio
async def test_personal_key_peer_source_without_team_grant_conflicts_with_named_team_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(_owner_team("t1", {"tickets": "team-a-cred"}), _owner_team("t2", None)),
            unreadable=False,
            withheld=(),
        ),
        team_server_access={
            "t1": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
            "t2": MCPServerAccess(server_ids=("tickets",), scope="scoped"),
        },
    )

    async def team_policy(
        source: UserAPIKeyAuth | None = None,
        *,
        require_readable_policy: bool = False,
    ) -> list[str]:
        del require_readable_policy
        return ["tickets"] if source is not None and source.team_id == "t1" else []

    monkeypatch.setattr(MCPRequestHandler, "_get_allowed_mcp_servers_for_policy", staticmethod(team_policy))

    assert await caller_auth_profile_grants(_personal_caller()) == (
        {"tickets": ConflictingProfileGrant(("default", "team-a-cred"))},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_unreadable", "expected_team_ids"),
    [
        pytest.param(RuntimeError("membership db timeout"), True, ("t1",), id="budget-read-error-marks-unreadable"),
        pytest.param(
            BudgetExceededError(current_cost=10.0, max_budget=5.0),
            False,
            ("t1",),
            id="budget-exceeded-excludes-only-exceeded-team",
        ),
    ],
)
async def test_personal_key_team_budget_check_failure_vs_exceeded(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_unreadable: bool,
    expected_team_ids: tuple[str, ...],
) -> None:
    from litellm.proxy.auth import auth_checks

    t1: Final = _owner_team("t1", {"tickets": "team-a-cred"})
    t2: Final = _owner_team("t2", {"tickets": "team-b-cred"})
    owner: Final = LiteLLM_UserTable(user_id="user-1", teams=["t1", "t2"])

    async def fake_team_load(**kwargs: object) -> LiteLLM_TeamTableCachedObj:
        return t1 if kwargs["team_id"] == "t1" else t2

    async def fake_member_budget(**kwargs: object) -> None:
        team_obj: Final = kwargs["team_object"]
        if isinstance(team_obj, LiteLLM_TeamTableCachedObj) and team_obj.team_id == "t2":
            raise error

    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(return_value=owner))
    monkeypatch.setattr(auth_checks, "get_team_object", fake_team_load)
    monkeypatch.setattr(auth_checks, "team_max_budget_check", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_team_multi_budget_check", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", fake_member_budget)
    monkeypatch.setattr(auth_checks, "organization_max_budget_check", AsyncMock(return_value=None))

    status: Final = await auth_checks.personal_key_owner_teams_with_status(
        valid_token=_personal_caller(),
        prisma_client=MagicMock(),
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
    )

    assert status.unreadable is expected_unreadable
    assert tuple(team.team_id for team in status.teams) == expected_team_ids


@pytest.mark.asyncio
async def test_personal_key_nonexistent_access_group_does_not_block_inherited_team_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    real_get_group_servers: Final = auth_checks.get_mcp_server_ids_from_access_groups
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(
            teams=(_owner_team("t1", {"tickets": "team-a-cred"}),),
            unreadable=False,
            withheld=(),
        ),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets",), scope="scoped")},
    )
    monkeypatch.setattr(auth_checks, "get_mcp_server_ids_from_access_groups", real_get_group_servers)
    observed: Final[list[tuple[object, object]]] = []  # mutable-ok: records unreadable/missing policy

    async def fake_access_group_tables(
        *,
        unreadable: str = "skip",
        missing: str = "skip",
        **_kwargs: object,
    ) -> tuple[object, ...]:
        observed.append((unreadable, missing))
        if missing == "raise":
            raise LookupError("deleted-group")
        return ()

    monkeypatch.setattr(auth_checks, "get_access_group_tables", fake_access_group_tables)

    caller: Final = _personal_caller().model_copy(update={"access_group_ids": ["deleted-group"]})
    assert await caller_auth_profile_grants(caller) == ({"tickets": "team-a-cred"},)
    assert observed == [("raise", "skip")]


def _identity_expand(ids: list[str]) -> list[str]:
    return list(ids)


def _set_mcp_method(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    from types import SimpleNamespace

    from litellm.proxy.mcp_server import mcp_context

    monkeypatch.setattr(mcp_context, "get_active_mcp_request_ctx", lambda: SimpleNamespace(method=method))
    from litellm.proxy.mcp_server.auth import auth_profile_grants

    monkeypatch.setattr(auth_profile_grants, "get_active_mcp_request_ctx", lambda: SimpleNamespace(method=method))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_perm", "team_perm", "method", "expected"),
    [
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-tool-only",
                mcp_tool_permissions={"tickets": ["read_ticket"]},
                mcp_auth_profiles={},
            ),
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-server",
                mcp_servers=["tickets"],
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "resources/read",
            ({},),
            id="tool-only-key-refuses-inherited-on-resources-read",
        ),
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-tool-only",
                mcp_tool_permissions={"tickets": ["read_ticket"]},
                mcp_auth_profiles={},
            ),
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-server",
                mcp_servers=["tickets"],
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "prompts/get",
            ({},),
            id="tool-only-key-refuses-inherited-on-prompts-get",
        ),
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-empty-tools",
                mcp_tool_permissions={"tickets": []},
                mcp_auth_profiles={},
            ),
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-server",
                mcp_servers=["tickets"],
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "resources/read",
            ({},),
            id="empty-tool-list-key-refuses-inherited-on-resources-read",
        ),
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-toolset-only",
                mcp_toolsets=["ts-tickets"],
                mcp_auth_profiles={},
            ),
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-server",
                mcp_servers=["tickets"],
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "prompts/get",
            ({},),
            id="toolset-only-key-refuses-inherited-on-prompts-get",
        ),
        pytest.param(
            None,
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-tool-only",
                mcp_tool_permissions={"tickets": ["read_ticket"]},
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "resources/read",
            (),
            id="tool-only-team-refuses-inherited-on-resources-read",
        ),
        pytest.param(
            None,
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-toolset-only",
                mcp_toolsets=["ts-tickets"],
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "prompts/get",
            (),
            id="toolset-only-team-refuses-inherited-on-prompts-get",
        ),
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-tool-only",
                mcp_tool_permissions={"tickets": ["read_ticket"]},
                mcp_auth_profiles={},
            ),
            LiteLLM_ObjectPermissionTable(
                object_permission_id="team-server",
                mcp_servers=["tickets"],
                mcp_auth_profiles={"tickets": "team-a-cred"},
            ),
            "tools/call",
            ({}, {"tickets": "team-a-cred"}),
            id="tool-only-key-retains-inherited-on-tools-call",
        ),
    ],
)
async def test_personal_key_tool_only_grant_policy_on_non_tool_vs_tool_operations(
    monkeypatch: pytest.MonkeyPatch,
    key_perm: LiteLLM_ObjectPermissionTable | None,
    team_perm: LiteLLM_ObjectPermissionTable,
    method: str,
    expected: tuple[Mapping[str, str], ...],
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    team: Final = LiteLLM_TeamTableCachedObj(
        team_id="t1",
        object_permission_id=team_perm.object_permission_id,
        object_permission=team_perm,
    )
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(teams=(team,), unreadable=False, withheld=()),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets",), scope="scoped")},
    )
    monkeypatch.setattr(global_mcp_server_manager, "expand_permission_list", _identity_expand)
    _set_mcp_method(monkeypatch, method)

    caller: Final = (
        _personal_caller().model_copy(
            update={"object_permission_id": key_perm.object_permission_id, "object_permission": key_perm}
        )
        if key_perm is not None
        else _personal_caller()
    )
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["resources/read", "prompts/get"])
@pytest.mark.parametrize(
    "key_perm",
    [
        pytest.param(None, id="unrestricted-key-with-server-level-team"),
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-server-and-tools",
                mcp_servers=["tickets"],
                mcp_tool_permissions={"tickets": ["read_ticket"]},
                mcp_auth_profiles={},
            ),
            id="explicit-server-and-tool-key",
        ),
        pytest.param(
            LiteLLM_ObjectPermissionTable(
                object_permission_id="key-all-servers-and-tools",
                mcp_servers=["all-proxy-mcpservers"],
                mcp_tool_permissions={"tickets": ["read_ticket"]},
                mcp_auth_profiles={},
            ),
            id="all-proxy-servers-and-tool-key",
        ),
    ],
)
async def test_personal_key_server_level_grant_retains_inherited_profile_on_non_tool_operations(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    key_perm: LiteLLM_ObjectPermissionTable | None,
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    team_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="team-server",
        mcp_servers=["tickets"],
        mcp_auth_profiles={"tickets": "team-a-cred"},
    )
    team: Final = LiteLLM_TeamTableCachedObj(
        team_id="t1",
        object_permission_id=team_perm.object_permission_id,
        object_permission=team_perm,
    )
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(teams=(team,), unreadable=False, withheld=()),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets",), scope="scoped")},
    )
    monkeypatch.setattr(global_mcp_server_manager, "expand_permission_list", _identity_expand)
    _set_mcp_method(monkeypatch, method)

    caller: Final = (
        _personal_caller().model_copy(
            update={"object_permission_id": key_perm.object_permission_id, "object_permission": key_perm}
        )
        if key_perm is not None
        else _personal_caller()
    )
    expected: Final = ({}, {"tickets": "team-a-cred"}) if key_perm is not None else ({"tickets": "team-a-cred"},)
    assert await caller_auth_profile_grants(caller) == expected


@pytest.mark.asyncio
async def test_shared_grant_memo_isolates_tool_and_non_tool_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.auth_profile_selection import resolve_effective_server, shared_grant_memo
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.auth_profile import StaticAuthProfile
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    key_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="key-tool-only",
        mcp_tool_permissions={"tickets": ["read_ticket"]},
        mcp_auth_profiles={},
    )
    team_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="team-server",
        mcp_servers=["tickets"],
        mcp_auth_profiles={"tickets": "team-a-cred"},
    )
    team: Final = LiteLLM_TeamTableCachedObj(
        team_id="t1",
        object_permission_id=team_perm.object_permission_id,
        object_permission=team_perm,
    )
    _install_personal_key_teams(
        monkeypatch,
        PersonalKeyOwnerTeams(teams=(team,), unreadable=False, withheld=()),
        team_server_access={"t1": MCPServerAccess(server_ids=("tickets",), scope="scoped")},
    )
    monkeypatch.setattr(global_mcp_server_manager, "expand_permission_list", _identity_expand)

    caller: Final = _personal_caller().model_copy(
        update={"object_permission_id": key_perm.object_permission_id, "object_permission": key_perm}
    )
    server: Final = MCPServer(
        server_id="tickets",
        name="tickets",
        url="https://tickets.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.api_key,
        additional_auth=(
            StaticAuthProfile.model_validate(
                {"id": "team-a-cred", "auth_type": "api_key", "auth_value": "fake-team-cred"}
            ),
        ),
    )

    with shared_grant_memo():
        _set_mcp_method(monkeypatch, "tools/call")
        tool_view: Final = await resolve_effective_server(server, caller, preflight_token=False)
        assert isinstance(tool_view, MCPServer)
        assert tool_view.auth_profile_id == "team-a-cred"

        _set_mcp_method(monkeypatch, "resources/read")
        resource_view: Final = await resolve_effective_server(server, caller, preflight_token=False)
        assert isinstance(resource_view, MCPServer)
        assert resource_view.auth_profile_id is None
