import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from types import CoroutineType
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from redis import Redis
from typing_extensions import LiteralString

from litellm.caching.redis_batch import request_redis_batch_scope
from litellm.caching.redis_cache import RedisCache
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    GenerateKeyRequest,
    GenerateKeyResponse,
    LitellmUserRoles,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints.key_management_endpoints import (
    generate_key_fn,
    generate_service_account_key_fn,
)
from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import granted_key_writer
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.utils import ProxyLogging, hash_token
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.database import Database
from litellm.router import Router
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.integration._support.client import eventually
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.integration._support.redis_process import owned_redis

if TYPE_CHECKING:
    from prisma.models import LiteLLM_VerificationToken

_LOOP: Final = "module"
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_NON_ADMINS: Final = (
    UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member"),
    UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer"),
)
_PROFILES: Final = json.dumps(
    [{"id": "Reader", "auth_type": "bearer_token"}, {"id": "Writer", "auth_type": "bearer_token"}]
)
_GRANT: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}}
_LOCK_CONFLICT: Final = (
    409,
    str({"error": "Another request is updating data needed for this MCP grant. Retry in a few seconds."}),
)
_SEEDED_PERMISSIONS: Final = (
    "team-permission",
    "tickets-team-permission",
    "agent-permission",
    "org-team-permission",
    "org-permission",
)


@pytest.fixture(scope="module")
def key_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url, autocommit=True) as db:
            db.execute(
                'INSERT INTO "LiteLLM_MCPServerTable" (server_id, additional_auth) VALUES (%s, %s::jsonb)',
                ("tickets", _PROFILES),
            )
            db.execute('INSERT INTO "LiteLLM_MCPServerTable" (server_id) VALUES (%s)', ("wiki",))
            db.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES '
                "('team-permission', ARRAY['wiki']), ('tickets-team-permission', ARRAY['tickets']), "
                "('agent-permission', ARRAY['wiki']), "
                "('org-team-permission', ARRAY['tickets']), ('org-permission', ARRAY['wiki'])"
            )
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
                ("wiki-team", "team-permission"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
                ("tickets-team", "tickets-team-permission"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, object_permission_id, '
                "created_by, updated_by) VALUES (%s, %s, '{}'::jsonb, %s, %s, %s)",
                ("wiki-agent", "wiki-agent", "agent-permission", "admin", "admin"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
                ("org-budget", "admin", "admin"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, '
                "object_permission_id, created_by, updated_by) VALUES (%s, %s, %s, %s, %s, %s)",
                ("wiki-org", "wiki-org", "org-budget", "org-permission", "admin", "admin"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, object_permission_id) VALUES (%s, %s, %s)',
                ("team-in-wiki-org", "wiki-org", "org-team-permission"),
            )
        yield url


@pytest_asyncio.fixture(loop_scope=_LOOP)
async def proxy(key_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    monkeypatch.setenv("DATABASE_URL", key_database)
    with psycopg.connect(key_database, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken"')
        db.execute('DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id <> %s', ("org-budget",))
        db.execute(
            'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id <> ALL(%s)',
            (list(_SEEDED_PERMISSIONS),),
        )
    async with connected_proxy_prisma(key_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
        native: Final = await Database.open(client, key_database, None, writer_connections=2, reader_connections=0)
        try:
            yield key_database
        finally:
            await native.aclose()


def _count(url: str, query: LiteralString) -> int:
    with psycopg.connect(url) as db:
        row: Final = db.execute(query).fetchone()
    assert row is not None and isinstance(row[0], int)
    return row[0]


def _written(url: str) -> tuple[int, int, int]:
    return (
        _count(url, 'SELECT count(*) FROM "LiteLLM_VerificationToken"'),
        _count(url, 'SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"') - len(_SEEDED_PERMISSIONS),
        _count(url, 'SELECT count(*) FROM "LiteLLM_BudgetTable"') - 1,
    )


def _stored(url: str, token_hash: str | None) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_auth_profiles, p.mcp_servers FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (token_hash,),
        ).fetchone()


def _request(permission: Mapping[str, object], fields: Mapping[str, object] | None = None) -> GenerateKeyRequest:
    return GenerateKeyRequest.model_validate({"object_permission": permission, **(fields or {})})


class _CountedFailures(ProxyLogging):
    def __init__(self) -> None:
        super().__init__(UserApiKeyCache())
        self.failed_calls: tuple[str, ...] = ()

    def failure_handler(
        self, original_exception: Exception, duration: float, call_type: str, traceback_str: object = ""
    ) -> "CoroutineType[object, object, None]":
        self.failed_calls = (*self.failed_calls, call_type)
        return super().failure_handler(original_exception, duration, call_type, traceback_str)


def _refusal(error: BaseException) -> tuple[int, str]:
    if isinstance(error, HTTPException):
        return error.status_code, str(error.detail)
    assert isinstance(error, ProxyException)
    return int(error.code), error.message


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_admin_creates_a_key_with_its_canonical_grants_in_one_write(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "READER"}}, {"access_group_ids": []}),
        _ADMIN,
        None,
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert "mcp_auth_profiles" not in created.model_dump()
    assert _written(proxy) == (1, 1, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_service_account_key_takes_grants_the_same_way(proxy: str) -> None:
    created: Final = await generate_service_account_key_fn(
        _request({"mcp_auth_profiles": {"tickets": "writer"}}, {"team_id": "tickets-team"}),
        _ADMIN,
        None,
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Writer"}, [])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_the_reserved_default_profile_is_stored_as_default(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "default"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "default"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("permission", "fields", "message"),
    [
        (
            {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Admin"}},
            {},
            "MCP server 'tickets' does not define auth profile 'Admin'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"tickets": "Reader"}},
            {},
            "This key, team or agent cannot reach MCP server 'tickets'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"ghost": "Reader"}},
            {},
            "This key, team or agent cannot reach MCP server 'ghost'.",
        ),
        (
            {"mcp_servers": ["ghost"], "mcp_auth_profiles": {"ghost": "Reader"}},
            {},
            "This key, team or agent cannot reach MCP server 'ghost'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"wiki": "Reader"}},
            {},
            "MCP server 'wiki' does not define auth profile 'Reader'.",
        ),
        (
            {"mcp_auth_profiles": {"tickets": "Reader"}},
            {"team_id": "wiki-team"},
            "This key, team or agent cannot reach MCP server 'tickets'.",
        ),
        (_GRANT, {"agent_id": "wiki-agent"}, "This key, team or agent cannot reach MCP server 'tickets'."),
        (
            {"mcp_auth_profiles": {"tickets": "Reader"}},
            {"team_id": "team-in-wiki-org"},
            "This key, team or agent cannot reach MCP server 'tickets'.",
        ),
    ],
    ids=[
        "unknown-profile",
        "outside-the-keys-servers",
        "server-that-exists-nowhere",
        "nowhere-server-the-key-lists",
        "server-without-profiles",
        "outside-the-team",
        "outside-the-agent",
        "outside-the-teams-organization",
    ],
)
async def test_a_refused_grant_creates_neither_the_key_nor_its_permission_and_is_tried_once(
    proxy: str,
    permission: Mapping[str, object],
    fields: Mapping[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failures: Final = _CountedFailures()
    monkeypatch.setattr(proxy_server.prisma_client, "proxy_logging_obj", failures)

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(_request(permission, fields), _ADMIN, None)

    assert _refusal(refused.value) == (400, str({"error": message}))
    assert _written(proxy) == (0, 0, 0)
    assert failures.failed_calls == ("insert_data",)


@pytest.fixture
def tickets_group_and_project(key_database: str) -> None:
    with psycopg.connect(key_database) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ProjectTable" (project_id, team_id, created_by, updated_by) '
            "VALUES ('tickets-project', 'tickets-team', 'admin', 'admin') ON CONFLICT DO NOTHING"
        )
        db.execute(
            'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_mcp_server_ids) '
            "VALUES ('reader-group', 'reader-group', ARRAY['tickets']) "
            "ON CONFLICT (access_group_id) DO UPDATE SET assigned_key_ids = ARRAY[]::text[], "
            "assigned_team_ids = ARRAY[]::text[], access_mcp_server_ids = EXCLUDED.access_mcp_server_ids"
        )


def _assigned_keys(url: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT assigned_key_ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s', ("reader-group",)
        ).fetchone()


_TICKETS_FIELDS: Final = {
    "team_id": "tickets-team",
    "project_id": "tickets-project",
    "access_group_ids": ["reader-group"],
    "soft_budget": 3.25,
}


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize("create", [generate_key_fn, generate_service_account_key_fn])
@pytest.mark.parametrize("null_membership", [False, True])
async def test_grants_commit_with_the_budget_project_and_both_sides_of_group_membership(
    proxy: str,
    create: Callable[[GenerateKeyRequest, UserAPIKeyAuth, None], Awaitable[GenerateKeyResponse]],
    null_membership: bool,
) -> None:
    if null_membership:
        with psycopg.connect(proxy) as db:
            db.execute(
                'UPDATE "LiteLLM_AccessGroupTable" SET assigned_key_ids = NULL WHERE access_group_id = %s',
                ("reader-group",),
            )
    created: Final = await create(_request(_GRANT, _TICKETS_FIELDS), _ADMIN, None)

    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert _assigned_keys(proxy) == ([created.token_id],)
    assert created.budget_id is not None
    with psycopg.connect(proxy) as db:
        row: Final = db.execute(
            'SELECT k.project_id, k.access_group_ids, b.budget_id, b.soft_budget FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_BudgetTable" b USING (budget_id) WHERE k.token = %s',
            (created.token_id,),
        ).fetchone()
    assert row == ("tickets-project", ["reader-group"], created.budget_id, 3.25)
    assert _written(proxy) == (1, 1, 1)


class _UnavailableLocalCache(UserApiKeyCache):
    def delete_local(self, key: str) -> None:
        raise RuntimeError("local eviction unavailable")


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize("create", [generate_key_fn, generate_service_account_key_fn])
async def test_local_eviction_failure_still_returns_the_one_committed_key(
    proxy: str,
    monkeypatch: pytest.MonkeyPatch,
    create: Callable[[GenerateKeyRequest, UserAPIKeyAuth, None], Awaitable[GenerateKeyResponse]],
) -> None:
    monkeypatch.setattr(proxy_server, "user_api_key_cache", _UnavailableLocalCache())

    created: Final = await create(_request(_GRANT, _TICKETS_FIELDS), _ADMIN, None)

    assert hash_token(created.key) == created.token_id
    assert _assigned_keys(proxy) == ([created.token_id],)
    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert _written(proxy) == (1, 1, 1)


@pytest.fixture
def other_group(key_database: str) -> Iterator[None]:
    with psycopg.connect(key_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name) '
            "VALUES ('other-group', 'other-group')"
        )
        yield
        db.execute('DELETE FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s', ("other-group",))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project", "other_group")
@pytest.mark.parametrize("shared_auth_cache", [False, True])
@pytest.mark.parametrize("create", [generate_key_fn, generate_service_account_key_fn])
async def test_group_eviction_returns_the_committed_key_even_when_redis_denies_deletion(
    proxy: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_auth_cache: bool,
    create: Callable[[GenerateKeyRequest, UserAPIKeyAuth, None], Awaitable[GenerateKeyResponse]],
) -> None:
    auth_cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "user_api_key_cache", auth_cache)
    group: Final = AuthObject.access_group("reader-group")
    auth_cache.set_local(group, {"access_group_id": "reader-group"}, ttl=None)
    assert auth_cache.get_local(group) is not None
    other: Final = AuthObject.access_group("other-group")
    auth_cache.set_local(other, {"access_group_id": "other-group"}, ttl=None)
    assert auth_cache.get_local(other) is not None
    fields: Final = {**_TICKETS_FIELDS, "access_group_ids": ["other-group", "reader-group"]}
    with owned_redis(tmp_path) as server, Redis(host=server.host, port=server.port) as client:
        cache: Final = RedisCache(host=server.host, port=server.port)
        monkeypatch.setattr(proxy_server.proxy_logging_obj.internal_usage_cache.dual_cache, "redis_cache", cache)
        if shared_auth_cache:
            auth_cache.attach_redis_cache(cache)
            await auth_cache.async_set_cache(group, {"access_group_id": "reader-group"}, ttl=600)
            assert client.exists(group.key) == 1
        client.acl_setuser("default", enabled=True, commands=["-del", "-unlink"])
        try:
            created: Final = await create(_request(_GRANT, fields), _ADMIN, None)
            if shared_auth_cache:
                assert client.exists(group.key) == 1
        finally:
            await cache.disconnect()

    assert hash_token(created.key) == created.token_id
    assert _assigned_keys(proxy) == ([created.token_id],)
    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert _written(proxy) == (1, 1, 1)
    assert auth_cache.get_local(group) is None
    assert auth_cache.get_local(other) is None


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
async def test_flushing_the_grant_request_does_not_restore_pre_create_group_membership(
    proxy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "user_api_key_cache", auth_cache)
    group: Final = AuthObject.access_group("reader-group")
    with owned_redis(tmp_path) as server, Redis(host=server.host, port=server.port) as client:
        cache: Final = RedisCache(host=server.host, port=server.port)
        monkeypatch.setattr(proxy_server.proxy_logging_obj.internal_usage_cache.dual_cache, "redis_cache", cache)
        auth_cache.attach_redis_cache(cache)
        try:
            await auth_cache.async_set_cache(group, {"access_group_id": "reader-group"}, ttl=600)
            assert client.exists(group.key) == 1
            with request_redis_batch_scope() as batches:
                created: Final = await generate_key_fn(_request(_GRANT, _TICKETS_FIELDS), _ADMIN, None)
                await batches.flush_pre_call()
            assert _assigned_keys(proxy) == ([created.token_id],)
            assert auth_cache.get_local(group) is None
            assert client.exists(group.key) == 0
        finally:
            await cache.disconnect()


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
async def test_an_attached_group_can_supply_the_granted_server(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request(
            {"mcp_auth_profiles": {"tickets": "Reader"}}, {"team_id": "wiki-team", "access_group_ids": ["reader-group"]}
        ),
        _ADMIN,
        None,
    )
    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, [])
    assert _assigned_keys(proxy) == ([created.token_id],)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize("create", [generate_key_fn, generate_service_account_key_fn])
@pytest.mark.parametrize("team", [False, True])
async def test_a_group_with_unreadable_membership_cannot_supply_grants(
    proxy: str,
    create: Callable[[GenerateKeyRequest, UserAPIKeyAuth, None], Awaitable[GenerateKeyResponse]],
    team: bool,
) -> None:
    with psycopg.connect(proxy) as db:
        db.execute(
            'UPDATE "LiteLLM_AccessGroupTable" SET assigned_team_ids = ARRAY[NULL]::text[] WHERE access_group_id = %s'
            if team
            else 'UPDATE "LiteLLM_AccessGroupTable" SET assigned_key_ids = ARRAY[NULL]::text[] WHERE access_group_id = %s',
            ("reader-group",),
        )
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await create(_request(_GRANT, _TICKETS_FIELDS), _ADMIN, None)
    assert (_refusal(refused.value)[0], _written(proxy)) == (400, (0, 0, 0))
    assert _assigned_keys(proxy) == (([],) if team else ([None],))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize(
    ("fields", "profile"),
    [({"team_id": "wiki-team"}, "Reader"), ({}, "unknown")],
)
async def test_a_wrong_project_team_or_invalid_grant_leaves_no_budget_or_membership(
    proxy: str, fields: Mapping[str, object], profile: str
) -> None:
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(
            _request({"mcp_auth_profiles": {"tickets": profile}}, {**_TICKETS_FIELDS, **fields}),
            _ADMIN,
            None,
        )
    assert _refusal(refused.value)[0] == 400
    assert _assigned_keys(proxy) == ([],)
    assert _written(proxy) == (0, 0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize("caller", _NON_ADMINS, ids=[str(caller.user_role) for caller in _NON_ADMINS])
@pytest.mark.parametrize("grants", [{"tickets": "Reader"}, {}], ids=["map", "empty"])
async def test_a_non_admin_is_refused_any_grant_before_anything_is_written(
    proxy: str, caller: UserAPIKeyAuth, grants: Mapping[str, str]
) -> None:
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(_request({"mcp_servers": ["tickets"], "mcp_auth_profiles": grants}), caller, None)

    assert _refusal(refused.value) == (403, str({"error": "Only a proxy admin can set mcp_auth_profiles."}))
    assert _written(proxy) == (0, 0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    "grants",
    [{}, {"mcp_auth_profiles": None}, {"mcp_auth_profiles": {}}],
    ids=["omitted", "null", "empty"],
)
async def test_a_key_without_grants_is_created_as_before_with_a_soft_budget(
    proxy: str, grants: Mapping[str, object]
) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], **grants}, {"soft_budget": 1.0}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == (None, ["tickets"])
    assert _written(proxy) == (1, 1, 1)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_on_a_config_server_names_a_profile_its_yaml_declares(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_server: Final = MCPServer(
        server_id="yaml-docs",
        name="yaml-docs",
        transport=MCPTransport.http,
        additional_auth=(StaticAuthProfile.model_validate({"id": "Reader", "auth_type": "bearer_token"}),),
    )
    monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, "yaml-docs", yaml_server)

    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["yaml-docs"], "mcp_auth_profiles": {"yaml-docs": "reader"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"yaml-docs": "Reader"}, ["yaml-docs"])


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize(
    "change",
    [
        None,
        'UPDATE "LiteLLM_AccessGroupTable" SET assigned_key_ids = ARRAY[]::text[]',
        'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = NULL WHERE mcp_auth_profiles IS NOT NULL',
        'UPDATE "LiteLLM_BudgetTable" SET soft_budget = 8 WHERE soft_budget = 3.25',
        'UPDATE "LiteLLM_VerificationToken" SET access_group_ids = ARRAY[]::text[]',
        'UPDATE "LiteLLM_VerificationToken" SET budget_id = NULL',
    ],
    ids=["unchanged", "group-membership", "grant", "budget", "key-membership", "budget-link"],
)
async def test_retry_after_lost_commit_reply_recovers_only_the_original_key(
    proxy: str, change: LiteralString | None
) -> None:
    client: Final = proxy_server.prisma_client
    assert client is not None
    budget: Final = {"budget_id": "test-budget", "soft_budget": 3.25, "created_by": "admin", "updated_by": "admin"}
    writer: Final = await granted_key_writer(
        client,
        {"tickets": "READER"},
        {"mcp_servers": ["tickets"]},
        team_id="tickets-team",
        org_id=None,
        user_id=None,
        agent_id=None,
        access_group_ids=["reader-group"],
        budget=budget,
    )
    committed: list[LiteLLM_VerificationToken] = []

    async def lose_first_reply(data: Mapping[str, object]) -> "LiteLLM_VerificationToken":
        key: Final = await writer(data)
        committed.append(key)
        if len(committed) == 1:
            if change is not None:
                with psycopg.connect(proxy) as db:
                    assert db.execute(change).rowcount == 1
            raise ConnectionError("lost reply after commit")
        return key

    data: Final = {
        "token": "test-key",
        "team_id": "tickets-team",
        "access_group_ids": ["reader-group"],
        "budget_id": "test-budget",
        "models": [],
    }
    insert: Final = client.insert_data(data=data, table_name="key", key_writer=lose_first_reply)
    if change is None:
        recovered: Final = await insert
        assert committed == [recovered, recovered]
        token: Final = hash_token("test-key")
        assert committed[0].token == token
        assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
        assert _assigned_keys(proxy) == ([token],)
    else:
        with pytest.raises(HTTPException) as refused:
            await insert
        assert _refusal(refused.value) == (409, str({"error": "A key with this value already exists."}))
        assert len(committed) == 1
    assert _written(proxy) == (1, 1, 1)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
async def test_two_creates_of_the_same_key_value_leave_one_key_and_one_permission(proxy: str) -> None:
    seed: Final = await generate_key_fn(GenerateKeyRequest(), _ADMIN, None)
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s', (seed.token_id,))
    key: Final = seed.key
    profiles: Final = ("Reader", "Writer")

    results: Final = await asyncio.gather(
        *(
            generate_key_fn(
                _request(
                    {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": profile}},
                    {**_TICKETS_FIELDS, "key": key},
                ),
                _ADMIN,
                None,
            )
            for profile in profiles
        ),
        return_exceptions=True,
    )

    refusals: Final = [_refusal(result) for result in results if isinstance(result, (HTTPException, ProxyException))]
    assert refusals == [(409, str({"error": "A key with this value already exists."}))]
    ((token_id, winner),) = [
        (result.token_id, profile)
        for result, profile in zip(results, profiles, strict=True)
        if isinstance(result, GenerateKeyResponse)
    ]
    assert _stored(proxy, token_id) == ({"tickets": winner}, ["tickets"])
    assert _assigned_keys(proxy) == ([token_id],)
    assert _written(proxy) == (1, 1, 1)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_server_row_locked_elsewhere_answers_409_after_the_lock_wait_and_creates_nothing(proxy: str) -> None:
    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises((HTTPException, ProxyException)) as busy:
            await generate_key_fn(_request(_GRANT), _ADMIN, None)

    assert _refusal(busy.value) == _LOCK_CONFLICT
    assert _written(proxy) == (0, 0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
async def test_a_locked_group_rolls_back_the_whole_create_and_allows_retry(proxy: str) -> None:
    with psycopg.connect(proxy) as holder:
        holder.execute(
            'SELECT 1 FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s FOR UPDATE', ("reader-group",)
        )
        with pytest.raises((HTTPException, ProxyException)) as busy:
            await generate_key_fn(_request(_GRANT, _TICKETS_FIELDS), _ADMIN, None)

    assert _refusal(busy.value) == _LOCK_CONFLICT
    assert _assigned_keys(proxy) == ([],)
    assert _written(proxy) == (0, 0, 0)

    created: Final = await generate_key_fn(_request(_GRANT, _TICKETS_FIELDS), _ADMIN, None)
    assert _assigned_keys(proxy) == ([created.token_id],)
    assert _written(proxy) == (1, 1, 1)


def _lock_waiters(url: str) -> int:
    return _count(
        url,
        "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = current_database()",
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize("create", [generate_key_fn, generate_service_account_key_fn])
@pytest.mark.parametrize("adding", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
async def test_grant_uses_group_servers_after_waiting_for_an_edit(
    proxy: str,
    create: Callable[[GenerateKeyRequest, UserAPIKeyAuth, None], Awaitable[GenerateKeyResponse]],
    adding: bool,
    overlap: bool,
) -> None:
    edit: Final = 'UPDATE "LiteLLM_AccessGroupTable" SET access_mcp_server_ids = %s WHERE access_group_id = %s'
    fields: Final[dict[str, object]] = {
        "team_id": "wiki-team",
        "access_group_ids": ["reader-group"],
        "soft_budget": 3.25,
    }
    permission: Final = {"mcp_auth_profiles": {"tickets": "Reader"}}
    if overlap:
        fields.update(agent_id="reader-agent", access_group_ids=["reader-group", "second-group"])
        with psycopg.connect(proxy) as db:
            db.execute(
                'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_mcp_server_ids) '
                "VALUES ('second-group', 'second-group', ARRAY['tickets']) "
                "ON CONFLICT (access_group_id) DO UPDATE SET assigned_key_ids = ARRAY[]::text[]"
            )
            db.execute(
                'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, access_group_ids, '
                "created_by, updated_by) VALUES ('reader-agent', 'reader-agent', '{}'::jsonb, ARRAY['reader-group'], "
                "'admin', 'admin') ON CONFLICT DO NOTHING"
            )
    if adding:
        with psycopg.connect(proxy) as db:
            db.execute(edit, ([], "reader-group"))
    with psycopg.connect(proxy) as holder:
        holder.execute(edit, (["tickets"] if adding else [], "reader-group"))
        pending: Final = asyncio.ensure_future(create(_request(permission, fields), _ADMIN, None))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting > 0)
    if adding:
        created: Final = await pending
        assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, [])
        assert (_assigned_keys(proxy), _written(proxy)) == (([created.token_id],), (1, 1, 1))
    else:
        with pytest.raises((HTTPException, ProxyException)) as raced:
            await pending
        with pytest.raises((HTTPException, ProxyException)) as repeated:
            await create(_request(permission, fields), _ADMIN, None)
        assert _refusal(raced.value) == _refusal(repeated.value)
        assert (_refusal(raced.value)[0], _assigned_keys(proxy), _written(proxy)) == (400, ([],), (0, 0, 0))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("tickets_group_and_project")
@pytest.mark.parametrize("keep_other", [False, True])
async def test_a_group_deleted_during_creation_rolls_back_every_write(proxy: str, keep_other: bool) -> None:
    with psycopg.connect(proxy) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name) VALUES (%s, %s)',
            ("retiring", "retiring"),
        )
    groups: Final = ["reader-group", "retiring"] if keep_other else ["retiring"]
    request: Final = _request(_GRANT, {**_TICKETS_FIELDS, "access_group_ids": groups})
    with psycopg.connect(proxy) as holder:
        holder.execute('DELETE FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s', ("retiring",))
        pending: Final = asyncio.ensure_future(generate_key_fn(request, _ADMIN, None))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting > 0)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await pending
    assert (_refusal(refused.value)[0], _assigned_keys(proxy), _written(proxy)) == (409, ([],), (0, 0, 0))
