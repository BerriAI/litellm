from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Final
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException
from psycopg.types.json import Jsonb

from litellm.caching.redis_cache import RedisCache
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_JWTAuth
from litellm.proxy.agent_endpoints import agent_registry
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, unseal
from litellm.proxy.agent_endpoints.agent_versions import save_version
from litellm.proxy.utils import PrismaClient
from litellm.repositories.transactions import QueryFailure
from litellm.types.agents import AgentConfig, AgentResponse, PatchAgentRequest
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database_relay import NthStatementDropRelay, plaintext_database_url
from tests.integration._support.ports import allocate_port
from tests.integration._support.prisma_clients import connected_proxy_database
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

_ISSUER: Final = "https://acme.okta.com/oauth2/default"
_REGISTRY: Final = AgentRegistry()


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def agent_database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    switch_change_requests(monkeypatch, True)
    monkeypatch.setattr(
        proxy_server,
        "litellm_jwtauth",
        LiteLLM_JWTAuth(
            issuers=[{"issuer": _ISSUER, "agent_identity_provider": "okta", "okta_org": "acme", "audience": "a"}]
        ),
    )
    return _migrated_database


@pytest_asyncio.fixture(loop_scope="function")
async def client(agent_database: str) -> AsyncIterator[PrismaClient]:
    async with connected_proxy_database(agent_database) as connected:
        yield connected


def _name() -> str:
    return f"agent-{uuid4().hex[:12]}"


async def _create(client: PrismaClient, agent: AgentConfig, agent_id: str | None = None) -> AgentResponse:
    return await save_version(
        client, agent_id, "alice", lambda c: _REGISTRY.add_agent_to_db(agent, c, "alice", agent_id)
    )


async def _patch(client: PrismaClient, agent_id: str, change: PatchAgentRequest, actor: str = "bob") -> AgentResponse:
    return await save_version(
        client, agent_id, actor, lambda c: _REGISTRY.patch_agent_in_db(agent_id, change, c, actor)
    )


async def _put(client: PrismaClient, agent_id: str, agent: AgentConfig) -> AgentResponse:
    return await save_version(
        client, agent_id, "bob", lambda c: _REGISTRY.update_agent_in_db(agent_id, agent, c, "bob")
    )


async def _delete(client: PrismaClient, agent_id: str) -> None:
    await save_version(client, agent_id, "carol", lambda c: _REGISTRY.delete_agent_from_db(agent_id, c))


def _sql(url: str, query: str, *args: object) -> list[tuple[object, ...]]:
    with psycopg.connect(url) as db:
        cursor = db.execute(query, args)
        return cursor.fetchall() if cursor.description else []


def _history(url: str, agent_id: str) -> list[tuple[object, ...]]:
    return _sql(
        url,
        'SELECT version, kind, made_from, created_by, decided_by FROM "LiteLLM_AgentRevision" '
        "WHERE resource_id = %s ORDER BY version",
        agent_id,
    )


def _stored(url: str, agent_id: str, version: int) -> AgentSnapshot:
    query: Final = 'SELECT config FROM "LiteLLM_AgentRevision" WHERE resource_id = %s AND version = %s'
    return unseal(str(_sql(url, query, agent_id, version)[0][0]))


def _version(url: str, agent_id: str) -> list[tuple[object, ...]]:
    return _sql(url, 'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', agent_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_id", [True, False], ids=["with_card", "without_card"])
async def test_a_create_is_version_one(client: PrismaClient, agent_database: str, with_id: bool) -> None:
    agent_id: Final = str(uuid4()) if with_id else None
    agent: Final = AgentConfig(
        agent_name=_name(),
        agent_card_params={"description": "d"},
        litellm_params={"model": "m", "api_key": "private-marker"},
        static_headers={"x-a": "b"},
        extra_headers=["x-c"],
        tpm_limit=5,
    )
    saved: Final = await _create(client, agent, agent_id)
    assert _version(agent_database, saved.agent_id) == [(1,)]
    assert _history(agent_database, saved.agent_id) == [(1, "admin_create", None, "alice", "alice")]
    stored: Final = _stored(agent_database, saved.agent_id, 1)
    assert stored.agent_name == agent["agent_name"]
    assert dict(stored.litellm_params or {}) == {"model": "m", "api_key": "private-marker"}
    assert (stored.extra_headers, stored.tpm_limit, stored.enabled) == (("x-c",), 5, True)
    raw: Final = _sql(
        agent_database, 'SELECT config FROM "LiteLLM_AgentRevision" WHERE resource_id = %s', saved.agent_id
    )
    assert "private-marker" not in str(raw)


@pytest.mark.asyncio
async def test_every_edit_and_the_delete_add_one_version(client: PrismaClient, agent_database: str) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={"description": "one"}))
    renamed: Final = _name()
    await _patch(client, saved.agent_id, {"rpm_limit": 0})
    await _put(client, saved.agent_id, AgentConfig(agent_name=renamed, agent_card_params={"description": "two"}))
    await _put(client, saved.agent_id, {"agent_name": renamed, "litellm_params": {"model": "three"}})
    await _delete(client, saved.agent_id)
    assert _history(agent_database, saved.agent_id) == [
        (1, "admin_create", None, "alice", "alice"),
        (2, "admin_edit", 1, "bob", "bob"),
        (3, "admin_edit", 2, "bob", "bob"),
        (4, "admin_edit", 3, "bob", "bob"),
        (5, "delete", 4, "carol", "carol"),
    ]
    assert _stored(agent_database, saved.agent_id, 2).rpm_limit == 0
    assert dict(_stored(agent_database, saved.agent_id, 4).litellm_params or {}) == {"model": "three"}
    assert _version(agent_database, saved.agent_id) == []


def _legacy_agent(url: str, *, updated_by: str = "earlier", version: int = 0) -> str:
    agent_id: Final = str(uuid4())
    _sql(
        url,
        'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, version, '
        "updated_at) VALUES (%s, %s, %s, 'maker', %s, %s, '2020-01-02 03:04:05')",
        agent_id,
        _name(),
        Jsonb({"description": "old"}),
        updated_by,
        version,
    )
    return agent_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("updated_by", "actor"), [("earlier", "earlier"), (" ", "maker")], ids=["named", "blank_updated_by"]
)
async def test_the_first_save_of_an_older_agent_keeps_what_it_was(
    client: PrismaClient, agent_database: str, updated_by: str, actor: str
) -> None:
    agent_id: Final = _legacy_agent(agent_database, updated_by=updated_by)
    await _patch(client, agent_id, {"rpm_limit": 2})
    assert _history(agent_database, agent_id) == [
        (0, "baseline", None, actor, "system:legacy-capture"),
        (1, "admin_edit", 0, "bob", "bob"),
    ]
    assert dict(_stored(agent_database, agent_id, 0).agent_card_params or {}) == {"description": "old"}
    saved_at: Final = "SELECT created_at = '2020-01-02 03:04:05+00' FROM \"LiteLLM_AgentRevision\" WHERE resource_id = %s AND version = 0"
    assert _sql(agent_database, saved_at, agent_id) == [(True,)]


@pytest.mark.asyncio
async def test_an_edit_made_with_change_requests_off_is_recorded_at_the_next_save(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    switch_change_requests(monkeypatch, False)
    await _patch(client, saved.agent_id, {"rpm_limit": 7}, "offline")
    assert _version(agent_database, saved.agent_id) == [(1,)]
    switch_change_requests(monkeypatch, True)
    await _patch(client, saved.agent_id, {"tpm_limit": 9})
    assert _history(agent_database, saved.agent_id) == [
        (1, "admin_create", None, "alice", "alice"),
        (2, "admin_edit", 1, "offline", "offline"),
        (3, "admin_edit", 2, "bob", "bob"),
    ]
    assert (
        _stored(agent_database, saved.agent_id, 2).rpm_limit,
        _stored(agent_database, saved.agent_id, 2).tpm_limit,
    ) == (7, None)
    assert _version(agent_database, saved.agent_id) == [(3,)]


@pytest.mark.asyncio
async def test_two_edits_at_once_both_land_as_consecutive_versions(client: PrismaClient, agent_database: str) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    await asyncio.gather(*(_patch(client, saved.agent_id, change) for change in ({"rpm_limit": 1}, {"tpm_limit": 2})))
    assert [row[:3] for row in _history(agent_database, saved.agent_id)] == [
        (1, "admin_create", None),
        (2, "admin_edit", 1),
        (3, "admin_edit", 2),
    ]
    final: Final = _stored(agent_database, saved.agent_id, 3)
    assert (final.rpm_limit, final.tpm_limit) == (1, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("save", ["create", "patch", "put"])
async def test_a_taken_name_answers_as_main_does_and_records_nothing(
    client: PrismaClient, agent_database: str, save: str
) -> None:
    taken: Final = _name()
    await _create(client, AgentConfig(agent_name=taken, agent_card_params={}))
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    before: Final = _history(agent_database, saved.agent_id)
    revisions: Final = 'SELECT count(*) FROM "LiteLLM_AgentRevision"'
    count: Final = _sql(agent_database, revisions)
    attempts: Final[dict[str, Callable[[], Awaitable[object]]]] = {
        "create": lambda: _create(client, AgentConfig(agent_name=taken, agent_card_params={})),
        "patch": lambda: _patch(client, saved.agent_id, {"agent_name": taken}),
        "put": lambda: _put(client, saved.agent_id, AgentConfig(agent_name=taken, agent_card_params={})),
    }
    with pytest.raises(HTTPException) as refused:
        await attempts[save]()
    assert (refused.value.status_code, refused.value.detail) == (
        409,
        "Agent name or Entra application is already registered",
    )
    assert _history(agent_database, saved.agent_id) == before
    assert _sql(agent_database, revisions) == count


@pytest.mark.asyncio
async def test_a_missing_agent_fails_as_main_does(client: PrismaClient, agent_database: str) -> None:
    missing: Final = str(uuid4())
    with pytest.raises(Exception, match=f"Agent with ID {missing} not found"):
        await _patch(client, missing, {"rpm_limit": 1})
    with pytest.raises(ValueError, match="Agent not found"):
        await _delete(client, missing)
    assert _history(agent_database, missing) == []


@pytest.mark.asyncio
async def test_a_permission_edit_is_saved_with_its_version(client: PrismaClient, agent_database: str) -> None:
    saved: Final = await _create(
        client, AgentConfig(agent_name=_name(), agent_card_params={}, object_permission={"mcp_servers": ["a"]})
    )
    patched: Final = await _patch(client, saved.agent_id, {"object_permission": {"mcp_servers": ["b"]}})
    assert patched.object_permission is not None
    assert patched.object_permission["mcp_servers"] == ["b"]
    assert [row[0] for row in _history(agent_database, saved.agent_id)] == [1, 2]


@pytest.mark.asyncio
async def test_a_managed_agent_is_created_rebound_and_deleted(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped: Final[list[tuple[set[str], object]]] = []

    async def evict(_: object, keys: tuple[tuple[str, str, str], ...]) -> None:
        stored: Final = _sql(
            agent_database,
            'SELECT kind FROM "LiteLLM_AgentRevision" ORDER BY decided_at DESC LIMIT 1',
        )
        dropped.append(({key[2] for key in keys if not key[2].startswith("wlp")}, stored[0][0]))

    monkeypatch.setattr(agent_registry, "evict_cached_bindings", evict)
    client_id: Final = uuid4().hex
    identity: Final = {
        "provider": "okta",
        "issuer": _ISSUER,
        "client_id": client_id,
        "workload_principal_id": f"wlp{client_id}",
    }
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}, identity=identity))
    rebound: Final = {**identity, "client_id": f"{client_id}b", "workload_principal_id": f"wlp{client_id}b"}
    await _patch(client, saved.agent_id, {"identity": rebound})
    retired: Final = 'SELECT count(*) FROM "LiteLLM_RetiredAgentIdentity" WHERE agent_id = %s'
    assert _sql(agent_database, retired, saved.agent_id) == [(4,)]
    _sql(
        agent_database,
        'INSERT INTO "LiteLLM_VerificationToken" (token, agent_id) VALUES (%s, %s)',
        uuid4().hex,
        saved.agent_id,
    )
    await _delete(client, saved.agent_id)
    # cached sign-ins of the identity before and after each save are dropped once another connection sees the save
    assert dropped == [
        ({client_id}, "admin_create"),
        ({client_id, f"{client_id}b"}, "admin_edit"),
        ({f"{client_id}b"}, "delete"),
    ]
    assert [row[:2] for row in _history(agent_database, saved.agent_id)] == [
        (1, "admin_create"),
        (2, "admin_edit"),
        (3, "delete"),
    ]
    keys: Final = 'SELECT count(*) FROM "LiteLLM_VerificationToken" WHERE agent_id = %s'
    tombstone: Final = 'SELECT count(*) FROM "LiteLLM_RetiredAgent" WHERE original_agent_id = %s'
    assert _sql(agent_database, keys, saved.agent_id) == [(0,)]
    assert _sql(agent_database, tombstone, saved.agent_id) == [(1,)]


@pytest.mark.asyncio
@pytest.mark.parametrize("versioned", [True, False])
async def test_a_conflicting_active_identity_rolls_back_agent_and_permission(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch, versioned: bool
) -> None:
    switch_change_requests(monkeypatch, versioned)
    identity: Final = {"provider": "okta", "issuer": _ISSUER, "client_id": uuid4().hex}
    existing: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}, identity=identity))
    _sql(agent_database, 'DELETE FROM "LiteLLM_RetiredAgentIdentity" WHERE agent_id = %s', existing.agent_id)
    before: Final = _state(agent_database)
    duplicate: Final = AgentConfig(
        agent_name=_name(), agent_card_params={}, identity=identity, object_permission={"mcp_servers": ["a"]}
    )
    with pytest.raises(HTTPException) as conflict:
        await _create(client, duplicate)
    assert conflict.value.status_code == 409
    assert "Okta" in conflict.value.detail
    cause: Final = conflict.value.__cause__
    assert isinstance(cause, QueryFailure)
    assert cause.sqlstate == "23505"
    assert _state(agent_database) == before


@pytest.mark.asyncio
async def test_a_deleted_agents_groups_leave_the_cache_after_the_commit(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    group: Final = f"group-{uuid4().hex[:12]}"
    _sql(
        agent_database,
        'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_agent_ids, updated_at) '
        "VALUES (%s, %s, %s, NOW())",
        group,
        group,
        [saved.agent_id, "another"],
    )
    members: Final = 'SELECT access_agent_ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s'
    seen: Final[list[tuple[tuple[str, ...], object]]] = []

    async def invalidate(group_ids: tuple[str, ...]) -> None:
        seen.append((tuple(group_ids), _sql(agent_database, members, group)[0][0]))

    monkeypatch.setattr(agent_registry, "invalidate_access_group_caches", invalidate)
    await _delete(client, saved.agent_id)
    assert seen == [((group,), ["another"])]


def _state(url: str) -> tuple[list[tuple[object, ...]], ...]:
    return tuple(
        _sql(url, f'SELECT to_jsonb(t)::text FROM "{table}" t ORDER BY 1')
        for table in (
            "LiteLLM_AgentsTable",
            "LiteLLM_AgentRevision",
            "LiteLLM_ObjectPermissionTable",
            "LiteLLM_AgentIdentity",
            "LiteLLM_RetiredAgent",
            "LiteLLM_RetiredAgentIdentity",
            "LiteLLM_VerificationToken",
        )
    )


async def _refusal(save: Callable[[], Awaitable[object]]) -> tuple[int, str] | None:
    try:
        await save()
    except HTTPException as error:
        return error.status_code, error.detail["code"]
    return None


@asynccontextmanager
async def _cuttable(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[NthStatementDropRelay, PrismaClient]]:
    parts: Final = urlsplit(plaintext_database_url(url))
    assert parts.hostname is not None and parts.port is not None
    relay: Final = NthStatementDropRelay(parts.hostname, parts.port)
    relay.start()
    relayed: Final = parts._replace(netloc=f"{parts.username}:{parts.password}@127.0.0.1:{relay.port}").geturl()
    monkeypatch.setenv("DATABASE_URL", relayed)
    try:
        async with connected_proxy_database(relayed) as connected:
            yield relay, connected
    finally:
        relay.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("save", ["create", "patch", "delete"])
async def test_a_connection_cut_at_any_statement_leaves_no_change_and_no_version(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch, save: str
) -> None:
    identity: Final = {"provider": "okta", "issuer": _ISSUER, "client_id": uuid4().hex}
    existing: Final = await _create(
        client,
        AgentConfig(
            agent_name=_name(), agent_card_params={}, identity=identity, object_permission={"mcp_servers": ["a"]}
        ),
    )
    # An edit made while the history was behind, so that the save has a version to catch up.
    _sql(agent_database, 'UPDATE "LiteLLM_AgentsTable" SET rpm_limit = 4 WHERE agent_id = %s', existing.agent_id)
    async with _cuttable(agent_database, monkeypatch) as (relay, cut):
        attempts: Final[dict[str, Callable[[], Awaitable[object]]]] = {
            "create": lambda: _create(cut, AgentConfig(agent_name=_name(), agent_card_params={}), str(uuid4())),
            "patch": lambda: _patch(
                cut, existing.agent_id, {"tpm_limit": 3, "object_permission": {"mcp_servers": ["b"]}}
            ),
            "delete": lambda: _delete(cut, existing.agent_id),
        }
        before: Final = _state(agent_database)
        statements = 0
        while statements < 80:
            statements += 1
            relay.arm_at(statements)
            refused = await _refusal(attempts[save])
            if refused is None:
                break
            assert relay.dropped.is_set()
            assert refused == (503, "store_unavailable"), statements
            assert _state(agent_database) == before, statements
        assert not relay.dropped.is_set()
    assert statements > 8
    assert _state(agent_database) != before


@pytest.mark.asyncio
async def test_a_held_agent_asks_the_caller_to_retry(client: PrismaClient, agent_database: str) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    with psycopg.connect(agent_database) as holder:
        holder.execute("SELECT pg_advisory_xact_lock(hashtext('litellm_agent'), hashtext(%s))", (saved.agent_id,))
        with pytest.raises(HTTPException) as refused:
            await _patch(client, saved.agent_id, {"rpm_limit": 1})
    assert (refused.value.status_code, refused.value.detail["code"]) == (409, "retry_transaction")
    assert [row[0] for row in _history(agent_database, saved.agent_id)] == [1]


@pytest.mark.asyncio
async def test_without_a_key_nothing_is_saved(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_id: Final = _legacy_agent(agent_database)
    monkeypatch.setenv("LITELLM_SALT_KEY", " ")
    before: Final = _state(agent_database)
    with pytest.raises(HTTPException) as refused:
        await _patch(client, agent_id, {"rpm_limit": 1})
    assert (refused.value.status_code, refused.value.detail["code"]) == (500, "history_key_unavailable")
    assert _state(agent_database) == before


@pytest.mark.asyncio
async def test_a_version_that_cannot_be_opened_does_not_block_a_repair(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    monkeypatch.setenv("LITELLM_SALT_KEY", "another-key")
    await _patch(client, saved.agent_id, {"rpm_limit": 1})
    assert [row[:2] for row in _history(agent_database, saved.agent_id)] == [
        (1, "admin_create"),
        (2, "admin_edit"),
        (3, "admin_edit"),
    ]
    assert _stored(agent_database, saved.agent_id, 2).rpm_limit is None
    assert _stored(agent_database, saved.agent_id, 3).rpm_limit == 1


_BREAK: Final = 'UPDATE "LiteLLM_AgentsTable" SET kill_switch = \'"not an object"\' WHERE agent_id = %s'


@pytest.mark.asyncio
async def test_an_agent_with_an_unreadable_configuration_can_still_be_deleted(
    client: PrismaClient, agent_database: str
) -> None:
    agent_id: Final = _legacy_agent(agent_database)
    _sql(agent_database, _BREAK, agent_id)
    await _delete(client, agent_id)
    assert [row[:3] for row in _history(agent_database, agent_id)] == [(1, "delete", 0)]


@pytest.mark.asyncio
async def test_a_save_that_would_leave_an_unreadable_configuration_is_refused(
    client: PrismaClient, agent_database: str
) -> None:
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    before: Final = _state(agent_database)

    async def break_the_row(bound: PrismaClient) -> AgentResponse:
        from litellm.repositories.rows import AgentRowsRepository

        await AgentRowsRepository(bound).edit_agent(saved.agent_id, {"kill_switch": json.dumps("not an object")})
        return saved

    with pytest.raises(HTTPException) as refused:
        await save_version(client, saved.agent_id, "bob", break_the_row)
    assert (refused.value.status_code, refused.value.detail["code"]) == (409, "unreadable_version")
    assert _state(agent_database) == before


@pytest.mark.asyncio
async def test_a_save_succeeds_while_redis_is_down(
    client: PrismaClient, agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        proxy_server, "redis_usage_cache", RedisCache(host="127.0.0.1", port=allocate_port(), socket_timeout=1)
    )
    saved: Final = await _create(client, AgentConfig(agent_name=_name(), agent_card_params={}))
    assert (await _patch(client, saved.agent_id, {"rpm_limit": 1})).rpm_limit == 1
    assert [row[0] for row in _history(agent_database, saved.agent_id)] == [1, 2]
