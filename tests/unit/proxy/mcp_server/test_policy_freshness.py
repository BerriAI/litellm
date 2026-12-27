import asyncio
from collections.abc import Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp.types import ListToolsRequest

from litellm.models.mcp_policy import PolicySubject, ReachableObjects
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_JWTAuth,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTable,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (
    get_key_object,
    get_object_permission,
    get_team_object,
    get_user_object,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache, cache_audit
from litellm.proxy.mcp_server import catalog, operations
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler, UnloadableEntitlementError
from litellm.proxy.mcp_server.policy_freshness import (
    RequestFreshness,
    ValidatedPolicyMarks,
    cached_policy_is_current,
    cached_policy_keys,
    current_listing,
    policy_subject_for,
    validated_listing,
    validated_policy_marks,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.mcp_policy_repository import MCPPolicyRepository
from litellm.repositories.strict_cache_refill import strict_cache_refill
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.unit.proxy.rust_auth_stores import (
    FakeKeyStore,
    FakeTeamStore,
    FakeUserStore,
    RustAuthStores,
    RustStoreRows,
    install_rust_auth_stores,
)

pytestmark = pytest.mark.usefixtures("row_stores")

KEY: Final = PolicySubject(key_hash="key-hash")
CACHE_TTL: Final = 600
CACHED: Final = {"cached": True}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def fingerprint_row(
    digest: str,
    *,
    uses_toolsets: bool = False,
    team_ids: tuple[str, ...] = ("team",),
    access_group_ids: tuple[str, ...] = (),
) -> Mapping[str, object]:
    return {
        "digest": digest,
        "uses_toolsets": uses_toolsets,
        "reachable": {
            "user_id": "owner",
            "project_id": None,
            "team_ids": list(team_ids),
            "organization_ids": [],
            "permission_ids": ["permission"],
            "access_group_ids": list(access_group_ids),
        },
    }


def database(*rows: Mapping[str, object]) -> MagicMock:
    client: Final = MagicMock()
    client.writer_db.query_raw = AsyncMock(side_effect=[[row] for row in rows])
    client.db.query_raw = AsyncMock(side_effect=AssertionError("a read replica must not serve the policy hash"))
    return client


@pytest.fixture
def cache() -> UserApiKeyCache:
    return UserApiKeyCache(default_in_memory_ttl=CACHE_TTL)


async def is_current(
    client: MagicMock, cache: UserApiKeyCache, marks: ValidatedPolicyMarks, subject: PolicySubject | None = KEY
) -> bool:
    return await cached_policy_is_current(subject, prisma_client=client, cache=cache, marks=marks)


def test_marks_match_only_the_recorded_digest_and_stay_bounded() -> None:
    marks: Final = ValidatedPolicyMarks(capacity=2)
    first: Final = PolicySubject(key_hash="a")
    second: Final = PolicySubject(key_hash="b")
    third: Final = PolicySubject(key_hash="c")
    assert marks.verified_hashes(first, "d1", max_age=60) is None
    marks.record(first, "d1", MappingProxyType({"k": b"1"}))
    marks.record(second, "d2", MappingProxyType({"k": b"2"}))
    assert marks.verified_hashes(first, "d1", max_age=60) == {"k": b"1"}
    assert marks.verified_hashes(first, "other", max_age=60) is None
    marks.record(third, "d3", MappingProxyType({"k": b"3"}))
    assert marks.verified_hashes(second, "d2", max_age=60) is None
    assert marks.verified_hashes(first, "d1", max_age=60) == {"k": b"1"}
    assert marks.verified_hashes(third, "d3", max_age=60) == {"k": b"3"}


def test_a_mark_is_trusted_only_for_its_max_age() -> None:
    clock: Final = Clock()
    marks: Final = ValidatedPolicyMarks(clock=clock)
    marks.record(KEY, "d")
    clock.now += 299
    assert marks.verified_hashes(KEY, "d", max_age=300) is not None
    clock.now += 2
    assert marks.verified_hashes(KEY, "d", max_age=300) is None


@pytest.mark.parametrize(
    "other",
    [
        PolicySubject(user_id="u", pinned_team_id="t2", pinned_org_id="o"),
        PolicySubject(user_id="u", pinned_team_id="t", pinned_org_id="o2"),
        PolicySubject(user_id="u2", pinned_team_id="t", pinned_org_id="o"),
    ],
)
def test_a_keyless_mark_depends_on_the_user_team_and_organization(other: PolicySubject) -> None:
    marks: Final = ValidatedPolicyMarks()
    marks.record(PolicySubject(user_id="u", pinned_team_id="t", pinned_org_id="o"), "digest")
    assert (
        marks.verified_hashes(PolicySubject(user_id="u", pinned_team_id="t", pinned_org_id="o"), "digest", max_age=60)
        is not None
    )
    assert marks.verified_hashes(other, "digest", max_age=60) is None


def test_every_cache_family_is_evicted_including_ids_whose_rows_are_gone() -> None:
    reachable: Final = ReachableObjects(
        user_id="owner",
        project_id="project",
        team_ids=("live-team", "deleted-team"),
        organization_ids=("org",),
        permission_ids=("permission",),
        access_group_ids=("live-group", "deleted-group"),
    )
    assert set(cached_policy_keys(KEY, reachable)) == {
        "key-hash",
        "owner",
        "user_object_permission_id:owner",
        "team_id:live-team",
        "team_id:deleted-team",
        "live-team_owner",
        "deleted-team_owner",
        "team_membership:owner:live-team",
        "team_membership:owner:deleted-team",
        "org_id:org",
        "org_id:org:with_budget",
        "org_id:org:with_budget:last_known",
        "project_id:project",
        "object_permission_id:permission",
        "access_group_id:live-group",
        "access_group_id:deleted-group",
    }


def test_a_keyless_subject_evicts_no_key_entry() -> None:
    reachable: Final = ReachableObjects()
    assert cached_policy_keys(PolicySubject(user_id="u"), reachable) == ("u", "user_object_permission_id:u")


@pytest.mark.asyncio
async def test_entries_written_by_the_real_readers_are_gone_after_a_changed_digest(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores: Final = install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            object_permission=RustStoreRows(
                reader={"permission": LiteLLM_ObjectPermissionTable(object_permission_id="permission")},
                writer={"permission": LiteLLM_ObjectPermissionTable(object_permission_id="permission")},
            ),
            user=FakeUserStore(rows={"owner": {"user_id": "owner"}}),
        ),
    )
    reader: Final = MagicMock()
    await get_object_permission("permission", reader, cache)
    await get_user_object("owner", reader, cache, user_id_upsert=False)
    await get_object_permission("permission", reader, cache)
    await get_user_object("owner", reader, cache, user_id_upsert=False)
    assert (len(stores.object_permission.lookups), len(stores.user.sign_ins)) == (1, 1)
    async with validated_listing():
        await is_current(database(fingerprint_row("v1"), fingerprint_row("v1")), cache, ValidatedPolicyMarks())
    await get_object_permission("permission", reader, cache)
    await get_user_object("owner", reader, cache, user_id_upsert=False)
    assert (len(stores.object_permission.lookups), len(stores.user.sign_ins)) == (2, 2)


@pytest.mark.asyncio
async def test_the_fingerprint_is_read_from_the_writer_with_the_subject_bound() -> None:
    client: Final = database(fingerprint_row("abc", team_ids=("t",), access_group_ids=("g",)))
    subject: Final = PolicySubject(key_hash="h", user_id="u", pinned_team_id="t", pinned_org_id="o")
    result: Final = await MCPPolicyRepository(client).get_fingerprint(subject)
    assert (result.digest, result.uses_toolsets) == ("abc", False)
    assert result.reachable.team_ids == ("t",)
    assert result.reachable.access_group_ids == ("g",)
    assert client.writer_db.query_raw.await_args.args[1:] == ("h", "u", "t", "o")


@pytest.mark.asyncio
async def test_the_fingerprint_accepts_a_json_text_reachable_column() -> None:
    reachable_text: Final = (
        '{"user_id": "u", "project_id": null, "team_ids": ["t"], "organization_ids": [], '
        '"permission_ids": ["p"], "access_group_ids": []}'
    )
    client: Final = database({"digest": "abc", "uses_toolsets": False, "reachable": reachable_text})
    assert (await MCPPolicyRepository(client).get_fingerprint(KEY)).reachable.permission_ids == ("p",)


@pytest.mark.asyncio
async def test_a_subject_that_cannot_be_fingerprinted_reads_the_database(cache: UserApiKeyCache) -> None:
    client: Final = database(fingerprint_row("v1"))
    async with validated_listing():
        assert not await is_current(client, cache, ValidatedPolicyMarks(), subject=None)
    client.writer_db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_check_outside_a_listing_reads_the_database(cache: UserApiKeyCache) -> None:
    client: Final = database(fingerprint_row("v1"))
    marks: Final = ValidatedPolicyMarks()
    marks.record(KEY, "v1")
    assert not await is_current(client, cache, marks)
    client.writer_db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_missing_database_reads_the_database(cache: UserApiKeyCache) -> None:
    async with validated_listing():
        assert not await cached_policy_is_current(KEY, prisma_client=None, cache=cache, marks=ValidatedPolicyMarks())


@pytest.mark.asyncio
async def test_a_failing_fingerprint_fails_closed_and_leaves_the_cache_alone(cache: UserApiKeyCache) -> None:
    client: Final = MagicMock()
    client.writer_db.query_raw = AsyncMock(side_effect=RuntimeError("db down"))
    marks: Final = ValidatedPolicyMarks()
    marks.record(KEY, "v1")
    await cache.async_set_cache(key=AuthObject.team("team"), value=CACHED)
    async with validated_listing():
        assert not await is_current(client, cache, marks)
    assert await cache.async_get_cache(key=AuthObject.team("team")) == CACHED


@pytest.mark.asyncio
async def test_a_first_listing_evicts_the_callers_entries_and_validates_the_digest(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    client: Final = database(*(fingerprint_row("v1"),) * 3)
    await cache.async_set_cache(key=AuthObject.team("team"), value=CACHED)
    await cache.async_set_cache(key=AuthObject.team("someone-else"), value=CACHED)
    async with validated_listing():
        assert not await is_current(client, cache, marks)
        assert strict_cache_refill()
        assert cache_audit.get() is not None
    assert not strict_cache_refill()
    assert cache_audit.get() is None
    assert await cache.async_get_cache(key=AuthObject.team("team")) is None
    assert await cache.async_get_cache(key=AuthObject.team("someone-else")) == CACHED
    async with validated_listing():
        assert await is_current(client, cache, marks)
        assert strict_cache_refill()
        assert cache_audit.get() is not None
    assert not strict_cache_refill()
    assert cache_audit.get() is None


@pytest.mark.asyncio
async def test_a_trusted_listing_rejects_a_stale_cached_payload_and_refills_from_the_writer(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh_perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="perm-new", mcp_servers=["alpha"])
    stale_perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="perm-old", mcp_servers=["alpha", "beta"])
    stale_key: Final = UserAPIKeyAuth(token="key-hash", object_permission_id="perm-old", object_permission=stale_perm)
    stores: Final = install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            key=FakeKeyStore(rows={"key-hash": {"token": "key-hash", "object_permission_id": "perm-new"}}),
            object_permission=RustStoreRows(reader={"perm-new": fresh_perm}, writer={"perm-new": fresh_perm}),
        ),
    )
    marks: Final = ValidatedPolicyMarks()
    client: Final = database(*(fingerprint_row("v2"),) * 4)

    async with validated_listing():
        assert not await is_current(client, cache, marks)
        loaded_first: Final = await get_key_object("key-hash", client, cache, check_db_only=False)
        assert loaded_first.object_permission_id == "perm-new"

    # Trusted listing hits the verified cached key with zero DB lookups.
    async with validated_listing():
        assert await is_current(client, cache, marks)
        loaded_cached: Final = await get_key_object("key-hash", client, cache, check_db_only=False)
        assert loaded_cached.object_permission_id == "perm-new"
    assert len(stores.key.lookups) == 1

    # Simulate a lagging read replica overwriting the shared cache with the revoked key payload.
    await cache.async_set_cache(key=AuthObject.virtual_key("key-hash"), value=stale_key, model_type=UserAPIKeyAuth)

    # Trusted listing rejects the stale cached payload and refills from the writer.
    async with validated_listing():
        assert await is_current(client, cache, marks)
        loaded_after_poison: Final = await get_key_object("key-hash", client, cache, check_db_only=False)
        assert loaded_after_poison.object_permission_id == "perm-new"
        assert loaded_after_poison.object_permission is not None
        assert loaded_after_poison.object_permission.mcp_servers == ["alpha"]
    assert stores.key.lookups == [("key-hash", True), ("key-hash", True)]


@pytest.mark.asyncio
async def test_a_trusted_listing_still_serves_a_cached_entry_after_local_spend_updates(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh_team: Final = LiteLLM_TeamTable(team_id="team", spend=0.0)
    stores: Final = install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"team": fresh_team})))
    marks: Final = ValidatedPolicyMarks()
    client: Final = database(*(fingerprint_row("v1"),) * 3)

    async with validated_listing():
        assert not await is_current(client, cache, marks)
        await get_team_object("team", client, cache, check_db_only=True)

    cache.add_local_spend(AuthObject.team("team"), 1.5)

    async with validated_listing():
        assert await is_current(client, cache, marks)
        cached_team: Final = await get_team_object("team", client, cache, check_db_only=False)
        assert cached_team.spend == 1.5
    assert stores.team.lookups == [("team", True)]


@pytest.mark.asyncio
async def test_a_listing_that_fails_does_not_validate_the_digest(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    client: Final = database(fingerprint_row("v1"), fingerprint_row("v1"), fingerprint_row("v1"))

    async def failing_listing() -> None:
        async with validated_listing():
            assert not await is_current(client, cache, marks)
            raise RuntimeError("upstream failed")

    with pytest.raises(RuntimeError):
        await failing_listing()
    assert not strict_cache_refill()
    assert cache_audit.get() is None
    async with validated_listing():
        assert not await is_current(client, cache, marks)


@pytest.mark.asyncio
async def test_a_change_made_during_the_reload_is_not_marked_valid(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    client: Final = database(fingerprint_row("v1"), fingerprint_row("v2"), fingerprint_row("v1"))
    async with validated_listing():
        assert not await is_current(client, cache, marks)
    assert marks.verified_hashes(KEY, "v1", max_age=60) is None
    async with validated_listing():
        assert not await is_current(client, cache, marks)


@pytest.mark.asyncio
async def test_a_changed_digest_evicts_again_and_stops_trusting_the_cache(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    marks.record(KEY, "v1")
    client: Final = database(fingerprint_row("v2"))
    await cache.async_set_cache(key=AuthObject.team("team"), value=CACHED)
    async with validated_listing():
        assert not await is_current(client, cache, marks)
        assert strict_cache_refill()
    assert await cache.async_get_cache(key=AuthObject.team("team")) is None


@pytest.mark.asyncio
async def test_an_expired_validation_revalidates_before_trusting_again(cache: UserApiKeyCache) -> None:
    clock: Final = Clock()
    marks: Final = ValidatedPolicyMarks(clock=clock)
    marks.record(KEY, "v1")
    client: Final = database(*(fingerprint_row("v1"),) * 4)
    clock.now += 299
    async with validated_listing():
        assert await is_current(client, cache, marks)
    clock.now += 2
    async with validated_listing():
        assert not await is_current(client, cache, marks)
    async with validated_listing():
        assert await is_current(client, cache, marks)


@pytest.mark.asyncio
async def test_access_group_entries_are_evicted_with_the_rest(cache: UserApiKeyCache) -> None:
    client: Final = database(fingerprint_row("v1", access_group_ids=("group",)), fingerprint_row("v1"))
    await cache.async_set_cache(key=AuthObject.access_group("group"), value=CACHED)
    async with validated_listing():
        await is_current(client, cache, ValidatedPolicyMarks())
    assert await cache.async_get_cache(key=AuthObject.access_group("group")) is None


@pytest.mark.asyncio
async def test_toolset_permissions_keep_the_database_read(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    marks.record(KEY, "v1")
    client: Final = database(fingerprint_row("v1", uses_toolsets=True), fingerprint_row("v1", uses_toolsets=True))
    await cache.async_set_cache(key=AuthObject.team("team"), value=CACHED)
    async with validated_listing():
        assert not await is_current(client, cache, marks)
        assert not strict_cache_refill()
    assert await cache.async_get_cache(key=AuthObject.team("team")) == CACHED


@pytest.mark.asyncio
async def test_a_failed_eviction_fails_closed_and_validates_nothing(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "async_delete_cache_keys", AsyncMock(side_effect=RuntimeError("cache down")))
    marks: Final = ValidatedPolicyMarks()
    client: Final = database(fingerprint_row("v1"), fingerprint_row("v1"))
    async with validated_listing():
        assert not await is_current(client, cache, marks)
    assert marks.verified_hashes(KEY, "v1", max_age=60) is None


@pytest.mark.asyncio
async def test_a_task_started_inside_a_listing_sees_it_end_and_a_listing_there_opens_its_own() -> None:
    gate: Final = asyncio.Event()

    async def read_after_the_listing() -> RequestFreshness | None:
        await gate.wait()
        return current_listing()

    async def list_after_the_listing() -> bool:
        await gate.wait()
        async with validated_listing() as listing:
            return listing is current_listing()

    async with validated_listing():
        reader: Final = asyncio.create_task(read_after_the_listing())
        lister: Final = asyncio.create_task(list_after_the_listing())
    gate.set()
    assert await reader is None
    assert await lister is True


def caller(
    *,
    jwt: bool = False,
    user_id: str | None = "someone",
    project_id: str | None = None,
    agent_id: str | None = None,
    end_user_id: str | None = None,
    toolset_id: str | None = None,
) -> UserAPIKeyAuth:
    auth: Final = UserAPIKeyAuth(
        api_key="key-hash",
        user_id=user_id,
        team_id="team",
        org_id="org",
        project_id=project_id,
        agent_id=agent_id,
        end_user_id=end_user_id,
        jwt_claims={"sub": "someone"} if jwt else None,
    )
    auth.mcp_toolset_id = toolset_id
    return auth


def test_a_virtual_key_is_validated_by_its_hash() -> None:
    subject: Final = policy_subject_for(caller(), keyless_user=False, virtual_key=True)
    assert subject == PolicySubject(key_hash="key-hash")


def test_a_keyless_user_is_validated_by_user_team_and_organization() -> None:
    subject: Final = policy_subject_for(caller(), keyless_user=True, virtual_key=False)
    assert subject == PolicySubject(user_id="someone", pinned_team_id="team", pinned_org_id="org")


@pytest.mark.parametrize("keyless_user", [True, False])
@pytest.mark.parametrize(
    "scoped",
    [
        caller(project_id="project"),
        caller(agent_id="agent"),
        caller(end_user_id="customer"),
        caller(toolset_id="toolset"),
    ],
)
def test_callers_scoped_beyond_the_hash_keep_the_database_read(scoped: UserAPIKeyAuth, keyless_user: bool) -> None:
    assert policy_subject_for(scoped, keyless_user=keyless_user, virtual_key=not keyless_user) is None


@pytest.mark.parametrize(
    "auth",
    [
        caller(jwt=True),
        caller(jwt=True, user_id=None),
        caller(),
    ],
)
def test_callers_not_reloaded_under_audit_keep_the_database_read(auth: UserAPIKeyAuth) -> None:
    assert policy_subject_for(auth, keyless_user=False, virtual_key=False) is None


@pytest.mark.asyncio
async def test_a_cached_team_with_unhydrated_object_permission_id_still_enforces_its_ceiling(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    ceiling: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="team-ceiling",
        mcp_servers=["alpha"],
        mcp_tool_permissions={"alpha": ["read_only"]},
    )
    unhydrated_team: Final = LiteLLM_TeamTable(team_id="ceiling-team", object_permission_id="team-ceiling")
    await cache.async_set_cache(
        key=AuthObject.team("ceiling-team"), value=unhydrated_team, model_type=LiteLLM_TeamTable
    )
    stores: Final = install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            object_permission=RustStoreRows(reader={"team-ceiling": ceiling}, writer={"team-ceiling": ceiling})
        ),
    )
    client: Final = MagicMock()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setitem(
        operations.global_mcp_server_manager.registry,
        "alpha",
        MCPServer(server_id="alpha", name="alpha", transport=MCPTransport.http, spec_path="/alpha.yaml"),
    )

    member: Final = UserAPIKeyAuth(api_key="team-key", team_id="ceiling-team", requires_fresh_policy=False)
    hydrated: Final = await MCPRequestHandler._get_team_object_permission(member)
    assert hydrated is not None
    assert hydrated.mcp_tool_permissions == {"alpha": ["read_only"]}
    assert await MCPRequestHandler._allowed_mcp_servers_for_single_team("ceiling-team", member) == ["alpha"]
    assert stores.object_permission.lookups == [("team-ceiling", False)]


@pytest.mark.asyncio
async def test_a_cached_team_with_unloadable_object_permission_id_fails_closed(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    unhydrated_team: Final = LiteLLM_TeamTable(team_id="broken-team", object_permission_id="missing-ceiling")
    await cache.async_set_cache(key=AuthObject.team("broken-team"), value=unhydrated_team, model_type=LiteLLM_TeamTable)
    install_rust_auth_stores(monkeypatch, RustAuthStores(object_permission=RustStoreRows()))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)

    member: Final = UserAPIKeyAuth(api_key="team-key", team_id="broken-team", requires_fresh_policy=False)
    with pytest.raises(UnloadableEntitlementError):
        await MCPRequestHandler._get_team_object_permission(member)
    with pytest.raises(UnloadableEntitlementError):
        await MCPRequestHandler._allowed_mcp_servers_for_single_team("broken-team", member)


def admitted_user(user_id: str) -> UserAPIKeyAuth:
    auth: Final = UserAPIKeyAuth(user_id=user_id)
    auth.mcp_admitted_user_subject = True
    return auth


def serve_policy(
    monkeypatch: pytest.MonkeyPatch, cache: UserApiKeyCache, user_id: str, *rows: Mapping[str, object]
) -> tuple[MagicMock, RustAuthStores]:
    stores: Final = install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(user=FakeUserStore(rows={user_id: {"user_id": user_id, "user_role": "internal_user"}})),
    )
    client: Final = MagicMock()
    client.writer_db.query_raw = AsyncMock(side_effect=[[row] for row in rows])
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    return client, stores


async def forced_fresh(auth: UserAPIKeyAuth) -> bool | None:
    async with validated_listing():
        refreshed: Final = await MCPRequestHandler.refresh_catalog_authority(auth)
    return None if refreshed is None else refreshed.requires_fresh_policy


@pytest.mark.asyncio
async def test_a_listing_reads_the_admitted_user_from_the_cache_once_its_policy_is_validated(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, stores = serve_policy(monkeypatch, cache, "wired-user", *(fingerprint_row("v1"),) * 4)
    first_flag: Final = await forced_fresh(admitted_user("wired-user"))
    first_sign_ins: Final = len(stores.user.sign_ins)
    later_flags: Final = (
        await forced_fresh(admitted_user("wired-user")),
        await forced_fresh(admitted_user("wired-user")),
    )
    assert (first_flag, *later_flags) == (True, False, False)
    assert first_sign_ins >= 1
    assert len(stores.user.sign_ins) == first_sign_ins


@pytest.mark.asyncio
async def test_a_policy_change_between_listings_sends_the_next_one_to_the_database(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows: Final = (*(fingerprint_row("v1"),) * 3, *(fingerprint_row("v2"),) * 2)
    serve_policy(monkeypatch, cache, "changing-user", *rows)
    flags: Final = (
        await forced_fresh(admitted_user("changing-user")),
        await forced_fresh(admitted_user("changing-user")),
        await forced_fresh(admitted_user("changing-user")),
    )
    assert flags == (True, False, True)


@pytest.mark.asyncio
async def test_a_jwt_caller_keeps_fresh_policy_because_auth_object_permission_is_not_reloaded(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = serve_policy(monkeypatch, cache, "jwt-user", *(fingerprint_row("v1"),) * 3)

    def jwt_caller() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_id="jwt-user", team_id="jwt-team", jwt_claims={"sub": "jwt-user"})

    flags: Final = [await forced_fresh(jwt_caller()) for _ in range(2)]
    assert flags == [True, True]
    client.writer_db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_project_scoped_caller_never_reaches_the_policy_hash(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = serve_policy(monkeypatch, cache, "scoped-user", fingerprint_row("v1"))
    scoped: Final = UserAPIKeyAuth(user_id="scoped-user", project_id="project", jwt_claims={"sub": "scoped-user"})
    assert await forced_fresh(scoped) is True
    client.writer_db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_jwt_caller_whose_teams_come_from_a_claim_list_keeps_the_database_read(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", LiteLLM_JWTAuth(team_ids_jwt_field="teams"))
    client, _ = serve_policy(monkeypatch, cache, "claim-list-user", fingerprint_row("v1"))
    claim_list_caller: Final = UserAPIKeyAuth(user_id="claim-list-user", jwt_claims={"sub": "claim-list-user"})
    assert await forced_fresh(claim_list_caller) is True
    client.writer_db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_caller_that_already_requires_fresh_policy_stays_on_the_database_read(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_policy(monkeypatch, cache, "pinned-user", *(fingerprint_row("v1"),) * 4)
    flags: Final = [await forced_fresh(admitted_user("pinned-user")) for _ in range(2)]
    assert flags == [True, False]
    pinned: Final = admitted_user("pinned-user")
    pinned.requires_fresh_policy = True
    assert await forced_fresh(pinned) is True


@pytest.mark.asyncio
async def test_a_real_listing_validates_the_digest_and_later_ones_read_the_key_from_the_cache(
    cache: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    grants: Final = LiteLLM_ObjectPermissionTable(object_permission_id="listing-grants", mcp_servers=["alpha"])
    stores: Final = install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            key=FakeKeyStore(
                rows={"listing-key-hash": {"token": "listing-key-hash", "object_permission_id": "listing-grants"}}
            ),
            object_permission=RustStoreRows(reader={"listing-grants": grants}, writer={"listing-grants": grants}),
        ),
    )
    tables: Final = SimpleNamespace(query_raw=AsyncMock(side_effect=[[fingerprint_row("v1")]] * 5))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=tables, writer_db=tables))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": []})
    monkeypatch.setitem(
        operations.global_mcp_server_manager.registry,
        "alpha",
        MCPServer(server_id="alpha", name="alpha", transport=MCPTransport.http, spec_path="/listing.yaml"),
    )
    caller_auth: Final = UserAPIKeyAuth(
        api_key="listing-key-hash", object_permission=grants, object_permission_id="listing-grants"
    )
    caller_auth.via_virtual_key = True
    for _ in range(4):
        await catalog.list_gateway_catalog(
            operations.prepare_context(user_api_key_auth=caller_auth),
            ListToolsRequest(),
            log_list_tools_to_spendlogs=False,
        )
    assert stores.key.lookups == [("listing-key-hash", True)]
    assert (
        validated_policy_marks.verified_hashes(PolicySubject(key_hash="listing-key-hash"), "v1", max_age=60) is not None
    )


@pytest.mark.asyncio
async def test_rotated_key_missing_from_current_table_never_reuses_cache(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    subject: Final = PolicySubject(key_hash="rotated-alias-hash")
    missing_row: Final = {**fingerprint_row("empty-digest"), "key_found": False}
    prisma: Final = database(missing_row, missing_row)
    async with validated_listing():
        first_is_current: Final = await cached_policy_is_current(
            subject, prisma_client=prisma, cache=cache, marks=marks
        )
    async with validated_listing():
        second_is_current: Final = await cached_policy_is_current(
            subject, prisma_client=prisma, cache=cache, marks=marks
        )
    assert first_is_current is False
    assert second_is_current is False
    assert marks.verified_hashes(subject, "empty-digest", max_age=60) is None


@pytest.mark.asyncio
async def test_audit_copied_into_child_task_becomes_inactive_after_listing_ends(cache: UserApiKeyCache) -> None:
    marks: Final = ValidatedPolicyMarks()
    subject: Final = PolicySubject(key_hash="spawn-key")
    prisma: Final = database(fingerprint_row("d1"), fingerprint_row("d1"))
    started: Final = asyncio.Event()
    proceed: Final = asyncio.Event()

    async def background_session_task() -> tuple[bool, bool]:
        started.set()
        await proceed.wait()
        audit: Final = cache_audit.get()
        assert audit is not None
        audit.wrote("k-after", {"token": "after"})
        return audit.serves("k-unrelated", {"token": "cached"}), "k-after" in audit.snapshot()

    async with validated_listing():
        await cached_policy_is_current(subject, prisma_client=prisma, cache=cache, marks=marks)
        task: Final = asyncio.create_task(background_session_task())
        await started.wait()

    proceed.set()
    serves_after_end, recorded_after_end = await task
    assert serves_after_end is True
    assert recorded_after_end is False


@pytest.mark.asyncio
async def test_recording_writer_refill_is_false_after_listing_ends_even_if_strict_refill_was_copied(
    cache: UserApiKeyCache,
) -> None:
    from litellm.proxy.mcp_server.policy_freshness import recording_writer_refill

    marks: Final = ValidatedPolicyMarks()
    subject: Final = PolicySubject(key_hash="spawn-key-2")
    prisma: Final = database(fingerprint_row("d1"), fingerprint_row("d1"))
    started: Final = asyncio.Event()
    proceed: Final = asyncio.Event()

    async def child_task() -> tuple[bool, bool]:
        started.set()
        await proceed.wait()
        return strict_cache_refill(), recording_writer_refill()

    async with validated_listing():
        await cached_policy_is_current(subject, prisma_client=prisma, cache=cache, marks=marks)
        assert recording_writer_refill() is True
        task: Final = asyncio.create_task(child_task())
        await started.wait()

    proceed.set()
    copied_strict, still_recording = await task
    assert copied_strict is True
    assert still_recording is False
