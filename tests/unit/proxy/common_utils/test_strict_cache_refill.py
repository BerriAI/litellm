import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_TeamTable, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    _team_membership_inflight,
    get_access_group_tables,
    get_access_object,
    get_authorized_resources_from_key_access_groups,
    get_key_object,
    get_object_permission,
    get_team_membership,
    get_team_object,
    get_user_object,
)
from litellm.proxy.common_utils.strict_cache_refill import (
    release_strict_cache_refill,
    require_strict_cache_refill,
    strict_cache_refill,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler, UnloadableEntitlementError
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from tests.unit.proxy.rust_auth_stores import (
    FakeKeyStore,
    FakeTeamStore,
    FakeUserStore,
    RustAuthStores,
    install_rust_auth_stores,
)


@contextmanager
def strict_refill() -> Iterator[None]:
    token: Final = require_strict_cache_refill()
    try:
        yield
    finally:
        release_strict_cache_refill(token)


@pytest.fixture
def cache() -> UserApiKeyCache:
    return UserApiKeyCache(default_in_memory_ttl=600)


@pytest.fixture
def stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


def test_the_flag_is_off_unless_required_and_resets_on_release() -> None:
    assert not strict_cache_refill()
    with strict_refill():
        assert strict_cache_refill()
    assert not strict_cache_refill()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [True, False])
async def test_a_strict_cache_refill_reads_the_writer_and_fails_closed(
    cache: UserApiKeyCache, stores: RustAuthStores, missing: bool
) -> None:
    if not missing:
        stores.object_permission.seed("referenced", RuntimeError("unavailable"))
    with strict_refill():
        with pytest.raises(HTTPException if missing else RuntimeError):
            await get_object_permission("referenced", MagicMock(), cache)
    assert await get_object_permission("referenced", MagicMock(), cache) is None
    assert stores.object_permission.lookups == [("referenced", True), ("referenced", False)]


@pytest.mark.asyncio
async def test_a_user_ceiling_that_cannot_be_read_denies_under_a_strict_refill(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    stores: Final = install_rust_auth_stores(
        monkeypatch, RustAuthStores(user=FakeUserStore(rows={"someone": RuntimeError("unavailable")}))
    )
    with strict_refill():
        with pytest.raises(HTTPException) as denied:
            await MCPRequestHandler._user_object_permission_id("someone", MagicMock())
    assert denied.value.status_code == 503
    assert await MCPRequestHandler._user_object_permission_id("someone", MagicMock()) is None
    assert [writer for _, writer in stores.user.sign_ins] == [True, False]


def unreadable_client() -> MagicMock:
    failing: Final = AsyncMock(side_effect=RuntimeError("unavailable"))
    client: Final = MagicMock()
    for reader in (client.db, client.writer_db):
        reader.litellm_mcpservertable.find_many = failing
    return client


def serve_unreadable_database(
    monkeypatch: pytest.MonkeyPatch, cache: UserApiKeyCache, team: LiteLLM_TeamTable | Exception
) -> tuple[MagicMock, RustAuthStores]:
    stores: Final = install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"team": team})))
    stores.access_group.seed("group", RuntimeError("unavailable"))
    client: Final = unreadable_client()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    return client, stores


@pytest.fixture
def unreadable_database(cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client, _ = serve_unreadable_database(monkeypatch, cache, RuntimeError("unavailable"))
    return client


@pytest.mark.asyncio
async def test_unreadable_team_access_groups_deny_under_a_strict_refill(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, stores = serve_unreadable_database(
        monkeypatch, cache, LiteLLM_TeamTable(team_id="team", access_group_ids=["group"])
    )
    member: Final = UserAPIKeyAuth(api_key="team-key", team_id="team")
    assert await MCPRequestHandler._team_access_group_tools_for_server(member, "alpha") == ()
    with strict_refill():
        with pytest.raises(UnloadableEntitlementError):
            await MCPRequestHandler._team_access_group_tools_for_server(member, "alpha")
    assert [writer for group, writer in stores.access_group.lookups if group == "group"] == [False, True]


@pytest.mark.asyncio
async def test_an_unreadable_team_ceiling_is_not_cached_as_no_ceiling_under_a_strict_refill(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    ceiling_team: Final = LiteLLM_TeamTable(team_id="ceiling-team", object_permission_id="ceiling")
    stores: Final = install_rust_auth_stores(
        monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"ceiling-team": ceiling_team}))
    )
    stores.object_permission.seed("ceiling", RuntimeError("unavailable"))
    with strict_refill():
        with pytest.raises(HTTPException):
            await get_team_object(team_id="ceiling-team", prisma_client=MagicMock(), user_api_key_cache=cache)
    assert await cache.async_get_cache(AuthObject.team("ceiling-team")) is None
    assert stores.team.lookups == [("ceiling-team", True)]


@pytest.mark.asyncio
async def test_a_strict_refill_neither_joins_nor_displaces_a_membership_load_another_request_started(
    cache: UserApiKeyCache, stores: RustAuthStores
) -> None:
    shared: Final = LiteLLM_TeamMembership(user_id="member", team_id="shared-team")

    async def load_elsewhere() -> LiteLLM_TeamMembership:
        return shared

    inflight_key: Final = AuthObject.team_membership_reservation(user_id="member", team_id="shared-team")
    elsewhere: Final = asyncio.ensure_future(load_elsewhere())
    _team_membership_inflight[inflight_key] = elsewhere
    try:
        assert await get_team_membership("member", "shared-team", MagicMock(), cache) == shared
        with strict_refill():
            assert await get_team_membership("member", "shared-team", MagicMock(), cache) is None
        assert _team_membership_inflight.get(inflight_key) is elsewhere
    finally:
        _team_membership_inflight.pop(inflight_key, None)
    assert stores.team_membership.lookups == [("member", "shared-team", True)]


@pytest.mark.asyncio
async def test_a_strict_refill_reads_a_membership_this_worker_cached_as_missing_from_the_writer(
    cache: UserApiKeyCache, stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        stores.team_membership, "writer", {("member", "joined-team"): {"user_id": "member", "team_id": "joined-team"}}
    )

    async def joined() -> str | None:
        membership: Final = await get_team_membership("member", "joined-team", MagicMock(), cache)
        return None if membership is None else membership.team_id

    outside: Final = (await joined(), await joined())
    with strict_refill():
        inside: Final = await joined()
    reads: Final = tuple(writer for _, _, writer in stores.team_membership.lookups)
    assert (outside, inside, reads) == ((None, None), "joined-team", (False, True))


@pytest.mark.asyncio
async def test_unreadable_access_group_servers_fail_under_a_strict_refill(
    cache: UserApiKeyCache, unreadable_database: MagicMock
) -> None:
    assert await MCPRequestHandler._get_db_server_ids_for_access_groups(unreadable_database, ["group"]) == set()
    assert await MCPRequestHandler.get_mcp_servers_from_access_groups(["group"]) == []
    with strict_refill():
        with pytest.raises(RuntimeError):
            await MCPRequestHandler._get_db_server_ids_for_access_groups(unreadable_database, ["group"])
        with pytest.raises(RuntimeError):
            await MCPRequestHandler.get_mcp_servers_from_access_groups(["group"])


@pytest.mark.asyncio
async def test_an_unreadable_team_fails_under_a_strict_refill(
    cache: UserApiKeyCache, unreadable_database: MagicMock
) -> None:
    member: Final = UserAPIKeyAuth(api_key="team-key", team_id="team")
    assert await MCPRequestHandler._allowed_mcp_servers_for_single_team("team", member) == []
    with strict_refill():
        with pytest.raises(HTTPException):
            await MCPRequestHandler._allowed_mcp_servers_for_single_team("team", member)


@pytest.mark.asyncio
async def test_unreadable_key_access_groups_deny_under_a_strict_refill(
    cache: UserApiKeyCache, unreadable_database: MagicMock
) -> None:
    key: Final = UserAPIKeyAuth(api_key="group-key", access_group_ids=["group"])
    outside: Final = await MCPRequestHandler._key_access_group_tools_for_server(key, "alpha")
    assert outside.owned == () and not outside.owns_server
    with strict_refill():
        with pytest.raises(UnloadableEntitlementError):
            await MCPRequestHandler._key_access_group_tools_for_server(key, "alpha")


@pytest.mark.asyncio
async def test_unreadable_key_access_group_resources_deny_under_a_strict_refill(
    cache: UserApiKeyCache, unreadable_database: MagicMock
) -> None:
    key: Final = UserAPIKeyAuth(api_key="group-key", team_id="team", access_group_ids=["group"])
    outside: Final = await get_authorized_resources_from_key_access_groups(key, None, "access_model_names")
    with strict_refill():
        with pytest.raises(HTTPException) as inside:
            await get_authorized_resources_from_key_access_groups(key, None, "access_model_names")
    assert (outside, inside.value.status_code) == ([], 503)


@pytest.mark.asyncio
async def test_a_key_whose_permission_cannot_be_read_fails_under_a_strict_refill(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: Final = FakeKeyStore(
        rows={token: {"token": token, "object_permission_id": "permission"} for token in ("key-outside", "key-inside")}
    )
    stores: Final = install_rust_auth_stores(monkeypatch, RustAuthStores(key=keys))
    stores.object_permission.seed("permission", RuntimeError("unavailable"))
    assert (await get_key_object("key-outside", MagicMock(), cache)).object_permission_id == "permission"
    with strict_refill():
        with pytest.raises(RuntimeError):
            await get_key_object("key-inside", MagicMock(), cache)
    assert stores.key.lookups == [("key-outside", False), ("key-inside", True)]


@pytest.mark.asyncio
async def test_an_unreadable_access_group_raises_under_a_strict_refill_and_is_skipped_outside_one(
    cache: UserApiKeyCache, stores: RustAuthStores
) -> None:
    stores.access_group.seed("group", RuntimeError("unavailable"))
    assert await get_access_group_tables(["group"], MagicMock(), cache) == ()
    with pytest.raises(HTTPException) as outside:
        await get_access_object("group", MagicMock(), cache)
    with strict_refill():
        with pytest.raises(HTTPException) as inside:
            await get_access_group_tables(["group"], MagicMock(), cache)
    assert (outside.value.status_code, inside.value.status_code) == (404, 503)
    assert [writer for group, writer in stores.access_group.lookups if group == "group"] == [False, False, True]


@pytest.mark.asyncio
async def test_a_strict_refill_reads_a_user_the_replica_just_reported_missing(
    cache: UserApiKeyCache, stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stores.user, "writer", {"replica-lagging-user": {"user_id": "replica-lagging-user"}})

    async def found() -> str | None:
        try:
            user: Final = await get_user_object("replica-lagging-user", MagicMock(), cache, user_id_upsert=False)
        except UserNotFoundError:
            return None
        return user.user_id if user is not None else None

    outside: Final = (await found(), await found())
    with strict_refill():
        inside: Final = await found()
    reads: Final = tuple(writer for _, writer in stores.user.sign_ins)
    assert (outside, inside, reads) == ((None, None), "replica-lagging-user", (False, True))


@pytest.mark.asyncio
async def test_toolset_lookups_read_writer_and_fail_closed_under_a_strict_refill(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.toolset_db import (
        get_mcp_toolset,
        get_mcp_toolset_by_name,
        list_mcp_toolsets,
    )

    def toolset_row(toolset_id: str, toolset_name: str, tool_name: str) -> SimpleNamespace:
        return SimpleNamespace(
            model_dump=lambda: {
                "toolset_id": toolset_id,
                "toolset_name": toolset_name,
                "tools": [{"server_id": "srv-1", "tool_name": tool_name}],
            }
        )

    reader_table: Final = SimpleNamespace(
        find_many=AsyncMock(return_value=[toolset_row("ts-1", "alpha", "from_reader")]),
        find_unique=AsyncMock(return_value=toolset_row("ts-1", "alpha", "from_reader")),
        find_first=AsyncMock(return_value=toolset_row("ts-1", "alpha", "from_reader")),
    )
    writer_table: Final = SimpleNamespace(
        find_many=AsyncMock(return_value=[toolset_row("ts-1", "alpha", "from_writer")]),
        find_unique=AsyncMock(return_value=toolset_row("ts-1", "alpha", "from_writer")),
        find_first=AsyncMock(return_value=toolset_row("ts-1", "alpha", "from_writer")),
    )
    prisma: Final = SimpleNamespace(
        db=SimpleNamespace(litellm_mcptoolsettable=reader_table),
        writer_db=SimpleNamespace(litellm_mcptoolsettable=writer_table),
    )

    outside_list: Final = await list_mcp_toolsets(prisma, toolset_ids=["ts-1"])
    outside_get: Final = await get_mcp_toolset(prisma, "ts-1")
    outside_by_name: Final = await get_mcp_toolset_by_name(prisma, "alpha")
    assert outside_list[0].tools == [{"server_id": "srv-1", "tool_name": "from_reader"}]
    assert outside_get is not None and outside_get.tools == [{"server_id": "srv-1", "tool_name": "from_reader"}]
    assert outside_by_name is not None and outside_by_name.tools == [{"server_id": "srv-1", "tool_name": "from_reader"}]

    with strict_refill():
        inside_list: Final = await list_mcp_toolsets(prisma, toolset_ids=["ts-1"])
        inside_get: Final = await get_mcp_toolset(prisma, "ts-1")
        inside_by_name: Final = await get_mcp_toolset_by_name(prisma, "alpha")
    assert inside_list[0].tools == [{"server_id": "srv-1", "tool_name": "from_writer"}]
    assert inside_get is not None and inside_get.tools == [{"server_id": "srv-1", "tool_name": "from_writer"}]
    assert inside_by_name is not None and inside_by_name.tools == [{"server_id": "srv-1", "tool_name": "from_writer"}]

    state_cache: Final = DualCache()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "mcp_state_cache", state_cache)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    await state_cache.async_set_cache(key="toolset_perms:ts-1", value={"srv-1": ["stale_cached"]})

    assert await global_mcp_server_manager.resolve_toolset_tool_permissions(["ts-1"]) == {"srv-1": ["stale_cached"]}
    with strict_refill():
        assert await global_mcp_server_manager.resolve_toolset_tool_permissions(["ts-1"]) == {"srv-1": ["from_writer"]}

    reader_table.find_many = AsyncMock(side_effect=RuntimeError("reader down"))
    writer_table.find_many = AsyncMock(side_effect=RuntimeError("writer down"))

    assert await list_mcp_toolsets(prisma, toolset_ids=["ts-err"]) == []
    assert await global_mcp_server_manager.resolve_toolset_tool_permissions(["ts-err-outside"]) == {}

    with strict_refill():
        with pytest.raises(RuntimeError, match="writer down"):
            await list_mcp_toolsets(prisma, toolset_ids=["ts-err"])
        with pytest.raises(RuntimeError, match="writer down"):
            await global_mcp_server_manager.resolve_toolset_tool_permissions(["ts-err-inside"])
    assert await state_cache.async_get_cache(key="toolset_perms:ts-err-inside") is None


@pytest.mark.asyncio
async def test_organization_repository_reads_writer_when_strict_cache_refill_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from litellm.models.organization import LiteLLM_OrganizationTable
    from litellm.repositories import rust_database
    from litellm.repositories.organization_repository import OrganizationRepository

    writer_org: Final = LiteLLM_OrganizationTable(
        organization_id="org-writer",
        organization_alias="writer-org",
        budget_id="budget-1",
        models=[],
        created_by="test",
        updated_by="test",
    )
    reader_org: Final = LiteLLM_OrganizationTable(
        organization_id="org-writer",
        organization_alias="reader-org",
        budget_id="budget-1",
        models=[],
        created_by="test",
        updated_by="test",
    )
    writer_find: Final = AsyncMock(return_value=writer_org)
    writer_find_many: Final = AsyncMock(return_value=[writer_org])
    prisma: Final = SimpleNamespace(
        writer_db=SimpleNamespace(
            litellm_organizationtable=SimpleNamespace(find_unique=writer_find, find_many=writer_find_many)
        )
    )
    rust_find: Final = AsyncMock(return_value=reader_org.model_dump_json())
    rust_find_by_alias: Final = AsyncMock(return_value=[reader_org.model_dump_json()])
    monkeypatch.setattr(
        rust_database,
        "required_repository",
        lambda _cls: SimpleNamespace(
            find_with_optional_budget=rust_find,
            find_up_to_two_by_alias=rust_find_by_alias,
        ),
    )

    outside: Final = await OrganizationRepository(prisma).find_with_optional_budget(
        "org-writer", include_budget_table=True
    )
    outside_alias: Final = await OrganizationRepository(prisma).find_up_to_two_by_alias("writer-org")
    assert outside is not None and outside.organization_alias == "reader-org"
    assert len(outside_alias) == 1 and outside_alias[0].organization_alias == "reader-org"
    writer_find.assert_not_awaited()
    writer_find_many.assert_not_awaited()

    with strict_refill():
        inside: Final = await OrganizationRepository(prisma).find_with_optional_budget(
            "org-writer", include_budget_table=True
        )
        inside_no_budget: Final = await OrganizationRepository(prisma).find_with_optional_budget(
            "org-writer", include_budget_table=False
        )
        inside_alias: Final = await OrganizationRepository(prisma).find_up_to_two_by_alias("writer-org")
    assert inside == writer_org
    assert inside_no_budget == writer_org
    assert inside_alias == (writer_org,)
    assert writer_find.await_args_list == [
        call(where={"organization_id": "org-writer"}, include={"litellm_budget_table": True}),
        call(where={"organization_id": "org-writer"}, include=None),
    ]
    writer_find_many.assert_awaited_once_with(
        where={"organization_alias": "writer-org"},
        take=2,
    )
