import asyncio
import json
import os
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Final, Literal

import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg.types.json import Jsonb
from pydantic import JsonValue

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy import proxy_server
from litellm.proxy._types import DBSpendUpdateTransactions, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, global_agent_registry
from litellm.proxy.agent_endpoints.agent_versions import (
    HISTORY_DETAIL,
    RACED_DETAIL,
    STALE_DETAIL,
    AgentHistoryWriteError,
)
from litellm.proxy.agent_endpoints.endpoints import create_agent, patch_agent, update_agent
from litellm.proxy.agent_endpoints.endpoints import get_agent_by_id as get_agent
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.management_endpoints.access_group_endpoints import delete_access_group
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.agents import AgentResponse, PatchAgentRequest, UpdateAgentRequest
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_prisma, connected_proxy_prisma

_SCHEMA: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
_CARD: Final[dict[str, JsonValue]] = {
    "protocolVersion": "1.0",
    "name": "versioned",
    "description": "desc",
    "url": "http://localhost:9",
    "version": "1.0.0",
    "capabilities": {},
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [],
}
_Writer = Literal["patch", "put"]
_WRITERS: Final[tuple[_Writer, ...]] = ("patch", "put")


@pytest.fixture(scope="module")
def databases() -> Iterator[tuple[str, str]]:
    with scratch_database("agent_versions") as primary, scratch_database("agent_versions_replica") as replica:
        for url in (primary, replica):
            run_prisma(
                (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(_SCHEMA)),
                env={**os.environ, "DATABASE_URL": url},
                timeout=prisma_migrate_deploy_timeout(),
            )
        yield primary, replica


@pytest.fixture
def primary(databases: tuple[str, str]) -> str:
    return databases[0]


@pytest_asyncio.fixture(loop_scope="function")
async def prisma(databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    url, replica = databases
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DATABASE_URL_READ_REPLICA", replica)
    async with connected_proxy_prisma(url) as client:
        yield client


async def _created(prisma: PrismaClient, registry: AgentRegistry) -> AgentResponse:
    agent_id: Final = str(uuid.uuid4())
    return await registry.add_agent_to_db(
        {
            "agent_name": f"agent-{agent_id}",
            "agent_card_params": _CARD,
            "litellm_params": {"model": "a2a/versioned", "api_key": "stored-upstream-credential"},
            "static_headers": {"X-Upstream-Token": "stored-header-value"},
            "object_permission": {"models": ["base"]},
        },
        prisma,
        created_by="admin",
        agent_id=agent_id,
    )


def _legacy(url: str, access_group_ids: tuple[str, ...] = ()) -> str:
    """An agent written before versioning: version 0 and no snapshot."""
    agent_id: Final = str(uuid.uuid4())
    with psycopg.connect(url) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, access_group_ids, '
            "created_by, updated_by) VALUES (%s, %s, %s, %s, 'admin', 'admin')",
            (agent_id, f"legacy-{agent_id}", Jsonb(_CARD), list(access_group_ids)),
        )
    return agent_id


async def _write(
    prisma: PrismaClient, registry: AgentRegistry, writer: _Writer, agent: AgentResponse, version: int | None
) -> AgentResponse:
    if writer == "patch":
        return await registry.patch_agent_in_db(
            agent.agent_id,
            PatchAgentRequest(tpm_limit=10, object_permission={"agents": ["peer"]}, version=version),
            prisma,
            updated_by="admin-a",
        )
    return await registry.update_agent_in_db(
        agent.agent_id,
        UpdateAgentRequest(
            agent_name=agent.agent_name,
            agent_card_params=_CARD,
            tpm_limit=10,
            object_permission={"agents": ["peer"]},
            version=version,
        ),
        prisma,
        updated_by="admin-a",
    )


def _another_admin_writes(db: psycopg.Connection, agent_id: str) -> None:
    """Another admin's write, left uncommitted: one version, one snapshot and one more model grant."""
    row: Final = db.execute(
        'UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id = %s '
        "RETURNING version, object_permission_id",
        (agent_id,),
    ).fetchone()
    assert row is not None
    version, permission = row
    db.execute(
        'UPDATE "LiteLLM_ObjectPermissionTable" SET models = array_append(models, %s) WHERE object_permission_id = %s',
        (f"model-v{version}", permission),
    )
    db.execute(
        'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, version, config, created_by) '
        "VALUES (%s, 'agent', %s, %s, %s, 'admin-b')",
        (str(uuid.uuid4()), agent_id, version, Jsonb({})),
    )


async def _blocked_by(url: str, blocker: int) -> None:
    with psycopg.connect(url, autocommit=True) as observer:
        for _ in range(400):
            if observer.execute(
                "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))", (blocker,)
            ).fetchone():
                return
            await asyncio.sleep(0.05)
    raise AssertionError(f"nothing waited on backend {blocker}")


def _stored(url: str, agent_id: str) -> tuple[object, ...]:
    with psycopg.connect(url) as db:
        row: Final = db.execute(
            'SELECT a.version, a.tpm_limit, p.models, p.agents FROM "LiteLLM_AgentsTable" a '
            'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE a.agent_id = %s',
            (agent_id,),
        ).fetchone()
    assert row is not None, agent_id
    return tuple(row)


def _history(url: str, agent_id: str) -> list[tuple[int, str, str]]:
    with psycopg.connect(url) as db:
        return [
            (version, kind, created_by)
            for version, kind, created_by in db.execute(
                'SELECT version, kind, created_by FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s '
                "ORDER BY version",
                (agent_id,),
            ).fetchall()
        ]


def _config(url: str, agent_id: str, version: int) -> dict[str, JsonValue]:
    with psycopg.connect(url) as db:
        row: Final = db.execute(
            'SELECT config FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = %s',
            (agent_id, version),
        ).fetchone()
    assert row is not None
    config: Final = row[0]
    return json.loads(config) if isinstance(config, str) else config


@pytest.mark.asyncio(loop_scope="function")
async def test_each_admin_write_records_one_redacted_snapshot_per_version(prisma: PrismaClient, primary: str) -> None:
    registry: Final = AgentRegistry()
    agent: Final = await _created(prisma, registry)
    patched: Final = await _write(prisma, registry, "patch", agent, None)
    put: Final = await _write(prisma, registry, "put", agent, None)
    await registry.delete_agent_from_db(agent.agent_id, prisma, deleted_by="admin-c")

    assert (agent.version, patched.version, put.version) == (1, 2, 3)
    assert _history(primary, agent.agent_id) == [
        (1, "deployed", "admin"),
        (2, "deployed", "admin-a"),
        (3, "deployed", "admin-a"),
        (4, "tombstone", "admin-c"),
    ]
    first: Final = _config(primary, agent.agent_id, 1)
    assert first["litellm_params"] == {"model": "a2a/versioned", "api_key": REDACTED_BY_LITELM_STRING}
    assert first["static_headers"] == {"X-Upstream-Token": REDACTED_BY_LITELM_STRING}
    assert {"spend", "version", "created_at", "updated_at"}.isdisjoint(first)
    assert (first["tpm_limit"], _config(primary, agent.agent_id, 2)["tpm_limit"]) == (None, 10)


@pytest.mark.asyncio(loop_scope="function")
async def test_a_pre_versioning_agent_gets_snapshot_zero_on_its_first_write(prisma: PrismaClient, primary: str) -> None:
    registry: Final = AgentRegistry()
    patched_id: Final = _legacy(primary)
    deleted_id: Final = _legacy(primary)

    patched: Final = await registry.patch_agent_in_db(
        patched_id, PatchAgentRequest(tpm_limit=10), prisma, updated_by="admin-a"
    )
    await registry.delete_agent_from_db(deleted_id, prisma, deleted_by="admin-c")

    assert patched.version == 1
    assert _history(primary, patched_id) == [(0, "deployed", "admin-a"), (1, "deployed", "admin-a")]
    assert (_config(primary, patched_id, 0)["tpm_limit"], _config(primary, patched_id, 1)["tpm_limit"]) == (None, 10)
    assert _history(primary, deleted_id) == [(0, "deployed", "admin-c"), (1, "tombstone", "admin-c")]


@pytest.mark.parametrize("writer", _WRITERS)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_write_raced_by_another_admin_rereads_and_keeps_their_change(
    prisma: PrismaClient, primary: str, writer: _Writer
) -> None:
    agent: Final = await _created(prisma, AgentRegistry())
    with psycopg.connect(primary) as other:
        _another_admin_writes(other, agent.agent_id)
        write: Final = asyncio.create_task(_write(prisma, AgentRegistry(), writer, agent, None))
        await _blocked_by(primary, other.info.backend_pid)
        other.commit()
    written: Final = await asyncio.wait_for(write, timeout=30)

    assert written.version == 3
    assert _stored(primary, agent.agent_id) == (3, 10, ["base", "model-v2"], ["peer"])
    assert [version for version, _, _ in _history(primary, agent.agent_id)] == [1, 2, 3]


@pytest.mark.parametrize("writer", _WRITERS)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_client_version_raced_by_another_admin_is_refused_without_a_retry(
    prisma: PrismaClient, primary: str, writer: _Writer
) -> None:
    agent: Final = await _created(prisma, AgentRegistry())
    with psycopg.connect(primary) as other:
        _another_admin_writes(other, agent.agent_id)
        write: Final = asyncio.create_task(_write(prisma, AgentRegistry(), writer, agent, 1))
        await _blocked_by(primary, other.info.backend_pid)
        other.commit()
    with pytest.raises(HTTPException) as refused:
        await asyncio.wait_for(write, timeout=30)

    assert (refused.value.status_code, refused.value.detail) == (409, STALE_DETAIL)
    assert _stored(primary, agent.agent_id) == (2, None, ["base", "model-v2"], [])
    assert [version for version, _, _ in _history(primary, agent.agent_id)] == [1, 2]


@pytest.mark.parametrize("writer", _WRITERS)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_write_raced_twice_is_refused_and_writes_nothing(
    prisma: PrismaClient, primary: str, writer: _Writer
) -> None:
    agent: Final = await _created(prisma, AgentRegistry())
    with psycopg.connect(primary) as first, psycopg.connect(primary) as second:
        _another_admin_writes(first, agent.agent_id)
        write: Final = asyncio.create_task(_write(prisma, AgentRegistry(), writer, agent, None))
        await _blocked_by(primary, first.info.backend_pid)
        queued: Final = asyncio.create_task(asyncio.to_thread(_another_admin_writes, second, agent.agent_id))
        await _blocked_by(primary, first.info.backend_pid)
        first.commit()
        await asyncio.wait_for(queued, timeout=30)
        await _blocked_by(primary, second.info.backend_pid)
        second.commit()
    with pytest.raises(HTTPException) as refused:
        await asyncio.wait_for(write, timeout=30)

    assert (refused.value.status_code, refused.value.detail) == (409, RACED_DETAIL)
    assert _stored(primary, agent.agent_id) == (3, None, ["base", "model-v2", "model-v3"], [])
    assert [version for version, _, _ in _history(primary, agent.agent_id)] == [1, 2, 3]


@pytest.mark.parametrize("sent", [1, 3], ids=["behind-the-stored-version", "ahead-of-the-stored-version"])
@pytest.mark.parametrize("writer", _WRITERS)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_client_version_that_differs_from_the_stored_one_is_refused_and_this_pod_serves_the_stored_one(
    prisma: PrismaClient, primary: str, writer: _Writer, sent: int
) -> None:
    registry: Final = AgentRegistry()
    agent: Final = await _created(prisma, registry)
    registry.register_agent(agent)
    with psycopg.connect(primary) as other:
        _another_admin_writes(other, agent.agent_id)

    with pytest.raises(HTTPException) as refused:
        await _write(prisma, registry, writer, agent, sent)

    assert (refused.value.status_code, refused.value.detail) == (409, STALE_DETAIL)
    assert _stored(primary, agent.agent_id) == (2, None, ["base", "model-v2"], [])
    reloaded: Final = registry.get_agent_by_id(agent.agent_id)
    assert reloaded is not None and reloaded.version == 2


@pytest.mark.asyncio(loop_scope="function")
async def test_a_stale_client_is_refused_even_when_this_release_cannot_read_the_stored_row(
    prisma: PrismaClient, primary: str
) -> None:
    registry: Final = AgentRegistry()
    agent: Final = await _created(prisma, registry)
    registry.register_agent(agent)
    with psycopg.connect(primary) as other:
        other.execute(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'identity_provider_from_a_newer_release', 'issuer', 'tenant', %s, 'r1')",
            (agent.agent_id, agent.agent_id),
        )
        _another_admin_writes(other, agent.agent_id)

    with pytest.raises(HTTPException) as refused:
        await _write(prisma, registry, "patch", agent, 1)

    assert (refused.value.status_code, refused.value.detail) == (409, STALE_DETAIL)
    kept: Final = registry.get_agent_by_id(agent.agent_id)
    assert kept is not None and kept.version == 1


@pytest.fixture
def refused_history(primary: str) -> Iterator[str]:
    refused_admin: Final = f"refused-{uuid.uuid4().hex}"
    constraint: Final = f"refuse_{uuid.uuid4().hex}"
    with psycopg.connect(primary, autocommit=True) as db:
        db.execute(
            f'ALTER TABLE "LiteLLM_ResourceVersion" ADD CONSTRAINT "{constraint}" CHECK (created_by <> %s)'.replace(
                "%s", f"'{refused_admin}'"
            )
        )
        try:
            yield refused_admin
        finally:
            db.execute(f'ALTER TABLE "LiteLLM_ResourceVersion" DROP CONSTRAINT "{constraint}"')


@pytest.mark.asyncio(loop_scope="function")
async def test_a_refused_history_insert_leaves_the_agent_unwritten(
    prisma: PrismaClient, primary: str, refused_history: str
) -> None:
    registry: Final = AgentRegistry()
    agent: Final = await _created(prisma, registry)

    with pytest.raises(AgentHistoryWriteError, match=HISTORY_DETAIL):
        await registry.patch_agent_in_db(agent.agent_id, PatchAgentRequest(tpm_limit=10), prisma, refused_history)
    with pytest.raises(AgentHistoryWriteError, match=HISTORY_DETAIL):
        await registry.delete_agent_from_db(agent.agent_id, prisma, deleted_by=refused_history)

    assert _stored(primary, agent.agent_id) == (1, None, ["base"], [])
    assert _history(primary, agent.agent_id) == [(1, "deployed", "admin")]


@pytest.mark.asyncio(loop_scope="function")
async def test_a_lagging_replica_neither_refuses_the_write_nor_writes_back_its_stale_grants(
    prisma: PrismaClient, databases: tuple[str, str]
) -> None:
    primary, replica = databases
    agent: Final = await _created(prisma, AgentRegistry())
    assert agent.object_permission is not None
    with psycopg.connect(replica) as lagging:
        lagging.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, models) VALUES (%s, %s)',
            (agent.object_permission["object_permission_id"], ["revoked-model"]),
        )
        lagging.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, object_permission_id, '
            "version, created_by, updated_by) VALUES (%s, %s, %s, %s, 0, 'admin', 'admin')",
            (agent.agent_id, agent.agent_name, Jsonb(_CARD), agent.object_permission["object_permission_id"]),
        )

    written: Final = await _write(prisma, AgentRegistry(), "patch", agent, None)

    assert written.version == 2
    assert _stored(primary, agent.agent_id) == (2, 10, ["base"], ["peer"])


@pytest.mark.asyncio(loop_scope="function")
async def test_a_spend_flush_moves_neither_the_version_nor_the_history(prisma: PrismaClient, primary: str) -> None:
    agent: Final = await _created(prisma, AgentRegistry())
    charge: Final = DBSpendUpdateTransactions(
        user_list_transactions={},
        end_user_list_transactions={},
        key_list_transactions={},
        team_list_transactions={},
        team_member_list_transactions={},
        org_list_transactions={},
        org_member_list_transactions={},
        project_list_transactions={},
        tag_list_transactions={},
        agent_list_transactions={agent.agent_id: 0.25},
        model_access_group_list_transactions={},
        customer_org_list_transactions=None,
        customer_team_list_transactions=None,
        customer_member_list_transactions=None,
    )
    async with connected_prisma(primary) as ledger, ledger.tx() as transaction:
        await DBSpendUpdateWriter().apply_accounting_entities(
            ledger, ProxyLogging(UserApiKeyCache()), transaction, charge
        )

    with psycopg.connect(primary) as db:
        assert db.execute(
            'SELECT spend, version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent.agent_id,)
        ).fetchone() == (0.25, 1)
    assert _history(primary, agent.agent_id) == [(1, "deployed", "admin")]


@pytest.mark.asyncio(loop_scope="function")
async def test_a_group_delete_versions_each_agent_and_skips_the_snapshot_of_a_newer_release_row(
    prisma: PrismaClient, primary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    group: Final = f"group-{uuid.uuid4().hex}"
    readable: Final = _legacy(primary, (group, "kept-group"))
    newer: Final = _legacy(primary, (group,))
    unregistered: Final = _legacy(primary, (group,))
    with psycopg.connect(primary) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name) VALUES (%s, %s)',
            (group, group),
        )
        db.execute(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'identity_provider_from_a_newer_release', 'issuer', 'tenant', %s, 'r1')",
            (newer, newer),
        )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    registered: Final = AgentResponse(
        agent_id=readable, agent_name=f"legacy-{readable}", agent_card_params=_CARD, access_group_ids=[group], version=0
    )
    global_agent_registry.register_agent(registered)
    try:
        await delete_access_group(group, UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-g"))
        reloaded: Final = global_agent_registry.get_agent_by_id(readable)
        assert reloaded is not None
        assert (reloaded.version, tuple(reloaded.access_group_ids or ())) == (1, ("kept-group",))
        assert (global_agent_registry.get_agent_by_id(newer), global_agent_registry.get_agent_by_id(unregistered)) == (
            None,
            None,
        )
    finally:
        global_agent_registry.deregister_agent(registered.agent_name)

    with psycopg.connect(primary) as db:
        assert db.execute(
            'SELECT agent_id, version, access_group_ids FROM "LiteLLM_AgentsTable" WHERE agent_id = ANY(%s) '
            "ORDER BY agent_id = %s",
            ([readable, newer], newer),
        ).fetchall() == [(readable, 1, ["kept-group"]), (newer, 1, [])]
    assert _history(primary, readable) == [(0, "deployed", "admin-g"), (1, "deployed", "admin-g")]
    assert _history(primary, newer) == []


def _entra(client_id: str, service_principal_id: str | None) -> dict[str, JsonValue]:
    return {
        "provider": "microsoft_entra",
        "tenant_id": "11111111-1111-4111-8111-111111111111",
        "client_id": client_id,
        "service_principal_id": service_principal_id,
    }


def _retired_elsewhere(url: str) -> PatchAgentRequest:
    """An application another agent already used: binding it again is the managed-field 409."""
    client_id: Final = str(uuid.uuid4())
    with psycopg.connect(url) as db:
        db.execute(
            'INSERT INTO "LiteLLM_RetiredAgentIdentity" (binding_id, provider, issuer, tenant_id, client_id) '
            "VALUES (%s, 'microsoft_entra', 'issuer', '11111111-1111-4111-8111-111111111111', %s)",
            (str(uuid.uuid4()), client_id),
        )
    return PatchAgentRequest(identity=_entra(client_id, str(uuid.uuid4())))


@pytest.mark.parametrize(
    ("body", "refusal"),
    [
        pytest.param(lambda _: PatchAgentRequest(object_permission={"apps": ["app-1"]}), 403, id="app-grant"),
        pytest.param(lambda _: PatchAgentRequest(identity=_entra(str(uuid.uuid4()), None)), 400, id="identity-config"),
        pytest.param(_retired_elsewhere, 409, id="managed-identity"),
    ],
)
@pytest.mark.parametrize("sent", ["stale", "current"])
@pytest.mark.asyncio(loop_scope="function")
async def test_a_stale_version_is_refused_before_the_body_is_checked_and_a_current_one_meets_mains_refusal(
    prisma: PrismaClient,
    primary: str,
    body: Callable[[str], PatchAgentRequest],
    refusal: int,
    sent: Literal["stale", "current"],
) -> None:
    agent: Final = await _created(prisma, AgentRegistry())
    with pytest.raises(HTTPException) as refused:
        await AgentRegistry().patch_agent_in_db(
            agent.agent_id,
            PatchAgentRequest(**body(primary), version=0 if sent == "stale" else 1),
            prisma,
            updated_by="admin-a",
        )

    outcome: Final = (refused.value.status_code, refused.value.detail == STALE_DETAIL)
    assert outcome == ((409, True) if sent == "stale" else (refusal, False)), refused.value.detail
    assert _stored(primary, agent.agent_id) == (1, None, ["base"], [])
    assert _history(primary, agent.agent_id) == [(1, "deployed", "admin")]


_PATCH_REQUEST: Final = Request(
    {
        "type": "http",
        "method": "PATCH",
        "path": "/v1/agents",
        "headers": [],
        "scheme": "http",
        "server": ("testserver", 80),
        "query_string": b"",
        "root_path": "",
    }
)
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-a")


@pytest.mark.asyncio(loop_scope="function")
async def test_an_agent_the_replica_has_not_seen_yet_is_not_found(
    prisma: PrismaClient, primary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent: Final = await _created(prisma, AgentRegistry())
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as refused:
        await patch_agent(agent.agent_id, PatchAgentRequest(tpm_limit=10), _PATCH_REQUEST, _ADMIN)

    assert refused.value.status_code == 404, refused.value.detail
    assert _stored(primary, agent.agent_id) == (1, None, ["base"], [])


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.asyncio(loop_scope="function")
async def test_an_agent_deleted_on_the_primary_but_not_yet_on_the_replica_names_the_missing_agent(
    prisma: PrismaClient, databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    primary, replica = databases
    agent_id: Final = _legacy(replica)
    with psycopg.connect(replica) as lagging:
        lagging.execute('UPDATE "LiteLLM_AgentsTable" SET version = 1 WHERE agent_id = %s', (agent_id,))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as refused:
        await patch_agent(agent_id, PatchAgentRequest(tpm_limit=10, version=version), _PATCH_REQUEST, _ADMIN)

    assert (refused.value.status_code, refused.value.detail) == (500, f"Agent not found, passed agent_id={agent_id}")
    assert _history(primary, agent_id) == []


@pytest.mark.asyncio(loop_scope="function")
async def test_deleting_an_agent_a_newer_release_bound_records_its_tombstone(
    prisma: PrismaClient, primary: str
) -> None:
    agent_id: Final = _legacy(primary)
    with psycopg.connect(primary) as db:
        db.execute('UPDATE "LiteLLM_AgentsTable" SET version = 3 WHERE agent_id = %s', (agent_id,))
        db.execute(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'identity_provider_from_a_newer_release', 'issuer', 'tenant', %s, 'r1')",
            (agent_id, agent_id),
        )

    await AgentRegistry().delete_agent_from_db(agent_id, prisma, deleted_by="admin-c")

    assert _history(primary, agent_id) == [(4, "tombstone", "admin-c")]


async def _endpoint_write(writer: _Writer, agent: AgentResponse) -> AgentResponse:
    if writer == "patch":
        return await patch_agent(agent.agent_id, PatchAgentRequest(tpm_limit=10), _PATCH_REQUEST, _ADMIN)
    return await update_agent(
        agent.agent_id,
        UpdateAgentRequest(agent_name=agent.agent_name, agent_card_params=_CARD, tpm_limit=10),
        _PATCH_REQUEST,
        _ADMIN,
    )


@pytest.mark.parametrize("writer", _WRITERS)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_write_never_replaces_the_newer_copy_a_later_write_already_registered_on_this_pod(
    prisma: PrismaClient, databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch, writer: _Writer
) -> None:
    primary, replica = databases
    agent: Final = await _created(prisma, AgentRegistry())
    _mirror_to_replica(replica, agent)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    newer: Final = agent.model_copy(update={"version": 9})
    global_agent_registry.register_agent(newer)
    try:
        written: Final = await _endpoint_write(writer, agent)
        served: Final = [copy for copy in global_agent_registry.get_agent_list() if copy.agent_id == agent.agent_id]
    finally:
        global_agent_registry.deregister_agent(agent.agent_name)

    assert (written.version, served) == (2, [newer])


_TENANT: Final = "11111111-1111-4111-8111-111111111111"


def _legacy_with_everything(url: str, access_group_ids: tuple[str, ...] = ()) -> tuple[str, str]:
    """A version-0 agent with a secret, a header, a grant and a bound identity, as a pre-versioning release left it."""
    agent_id: Final = str(uuid.uuid4())
    permission: Final = str(uuid.uuid4())
    client_id: Final = str(uuid.uuid4())
    with psycopg.connect(url) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, models) VALUES (%s, %s)',
            (permission, ["legacy-model"]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, litellm_params, '
            "static_headers, access_group_ids, object_permission_id, created_by, updated_by) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, 'admin', 'admin')",
            (
                agent_id,
                f"legacy-{agent_id}",
                Jsonb(_CARD),
                Jsonb({"model": "a2a/legacy", "api_key": "legacy-upstream-credential"}),
                Jsonb({"X-Upstream-Token": "legacy-header-value"}),
                list(access_group_ids),
                permission,
            ),
        )
        db.execute(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, '
            "service_principal_id, revision) VALUES (%s, 'microsoft_entra', %s, %s, %s, %s, 'r1')",
            (agent_id, f"https://login.microsoftonline.com/{_TENANT}/v2.0", _TENANT, client_id, str(uuid.uuid4())),
        )
    return agent_id, client_id


@pytest.mark.parametrize("writer", ["patch", "delete", "group_delete"])
@pytest.mark.asyncio(loop_scope="function")
async def test_snapshot_zero_is_the_whole_redacted_agent_before_its_first_versioned_write(
    prisma: PrismaClient, primary: str, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    group: Final = f"group-{uuid.uuid4().hex}"
    agent_id, client_id = _legacy_with_everything(primary, (group,))
    if writer == "patch":
        await AgentRegistry().patch_agent_in_db(agent_id, PatchAgentRequest(tpm_limit=10), prisma, "admin-a")
    if writer == "delete":
        await AgentRegistry().delete_agent_from_db(agent_id, prisma, deleted_by="admin-a")
    if writer == "group_delete":
        with psycopg.connect(primary) as db:
            db.execute(
                'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name) VALUES (%s, %s)',
                (group, group),
            )
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)
        await delete_access_group(group, UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-a"))

    before: Final = _config(primary, agent_id, 0)
    assert (before["litellm_params"], before["static_headers"], before["access_group_ids"], before["tpm_limit"]) == (
        {"model": "a2a/legacy", "api_key": REDACTED_BY_LITELM_STRING},
        {"X-Upstream-Token": REDACTED_BY_LITELM_STRING},
        [group],
        None,
    )
    permission: Final = before["object_permission"]
    identity: Final = before["identity"]
    assert isinstance(permission, dict) and isinstance(identity, dict)
    assert (permission["models"], identity["client_id"], identity["provider"]) == (
        ["legacy-model"],
        client_id,
        "microsoft_entra",
    )
    assert "last_authenticated_at" not in identity


def _another_admin_rotates_secrets(db: psycopg.Connection, agent_id: str) -> None:
    """Another admin's uncommitted write that rotates the upstream key and the kill-switch token."""
    row: Final = db.execute(
        'UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id = %s '
        "RETURNING version, litellm_params, kill_switch",
        (agent_id,),
    ).fetchone()
    assert row is not None
    version, params, kill_switch = row
    stored_params: Final = json.loads(params) if isinstance(params, str) else params
    stored_switch: Final = json.loads(kill_switch) if isinstance(kill_switch, str) else kill_switch
    db.execute(
        'UPDATE "LiteLLM_AgentsTable" SET litellm_params = %s, kill_switch = %s WHERE agent_id = %s',
        (
            Jsonb({**stored_params, "api_key": "rotated-upstream-credential"}),
            Jsonb({**stored_switch, "auth": {"type": "bearer", "token": "rotated-switch-token"}}),
            agent_id,
        ),
    )
    db.execute(
        'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, version, config, created_by) '
        "VALUES (%s, 'agent', %s, %s, %s, 'admin-b')",
        (str(uuid.uuid4()), agent_id, version, Jsonb({})),
    )


@pytest.mark.asyncio(loop_scope="function")
async def test_a_retried_put_restores_redacted_secrets_from_the_reread_so_a_concurrent_rotation_survives(
    prisma: PrismaClient, primary: str
) -> None:
    switch: Final[dict[str, JsonValue]] = {"url": "http://localhost:9/stop", "auth": {"type": "bearer", "token": "t"}}
    agent_id: Final = str(uuid.uuid4())
    agent: Final = await AgentRegistry().add_agent_to_db(
        {
            "agent_name": f"agent-{agent_id}",
            "agent_card_params": _CARD,
            "litellm_params": {"model": "a2a/versioned", "api_key": "stored-upstream-credential"},
            "kill_switch": switch,
        },
        prisma,
        created_by="admin",
        agent_id=agent_id,
    )
    echoed: Final = UpdateAgentRequest(
        agent_name=agent.agent_name,
        agent_card_params=_CARD,
        litellm_params={"model": "a2a/versioned", "api_key": REDACTED_BY_LITELM_STRING},
        kill_switch={"url": "http://localhost:9/stop", "auth": {"type": "bearer", "token": REDACTED_BY_LITELM_STRING}},
        tpm_limit=10,
    )
    with psycopg.connect(primary) as other:
        _another_admin_rotates_secrets(other, agent_id)
        write: Final = asyncio.create_task(AgentRegistry().update_agent_in_db(agent_id, echoed, prisma, "admin-a"))
        await _blocked_by(primary, other.info.backend_pid)
        other.commit()
    written: Final = await asyncio.wait_for(write, timeout=30)

    with psycopg.connect(primary) as db:
        row: Final = db.execute(
            'SELECT litellm_params, kill_switch, tpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            (agent_id,),
        ).fetchone()
    assert row is not None
    params, kill_switch, tpm = (json.loads(value) if isinstance(value, str) else value for value in row)
    assert (written.version, params["api_key"], kill_switch["auth"]["token"], tpm) == (
        3,
        "rotated-upstream-credential",
        "rotated-switch-token",
        10,
    )


def _mirror_to_replica(replica: str, agent: AgentResponse) -> None:
    with psycopg.connect(replica) as lagging:
        lagging.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, version, created_by, '
            "updated_by) VALUES (%s, %s, %s, 1, 'admin', 'admin')",
            (agent.agent_id, agent.agent_name, Jsonb(_CARD)),
        )


@pytest.mark.parametrize("writer", _WRITERS)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_write_registers_an_agent_this_pod_had_not_registered(
    prisma: PrismaClient, databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch, writer: _Writer
) -> None:
    primary, replica = databases
    agent: Final = await _created(prisma, AgentRegistry())
    _mirror_to_replica(replica, agent)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    try:
        await _endpoint_write(writer, agent)
        served: Final = global_agent_registry.get_agent_by_id(agent.agent_id)
    finally:
        global_agent_registry.deregister_agent(agent.agent_name)

    assert served is not None and (served.version, served.tpm_limit) == (2, 10)


@pytest.mark.parametrize(
    ("readable", "served"), [(True, 2), (False, 1)], ids=["stored-row-readable", "stored-row-from-a-newer-release"]
)
@pytest.mark.asyncio(loop_scope="function")
async def test_a_stale_save_on_a_pod_whose_copy_is_behind_is_refused_and_the_next_get_serves_what_it_can(
    prisma: PrismaClient, databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch, readable: bool, served: int
) -> None:
    primary, replica = databases
    agent: Final = await _created(prisma, AgentRegistry())
    _mirror_to_replica(replica, agent)
    with psycopg.connect(primary) as other:
        if not readable:
            other.execute(
                'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
                "VALUES (%s, 'identity_provider_from_a_newer_release', 'issuer', 'tenant', %s, 'r1')",
                (agent.agent_id, agent.agent_id),
            )
        _another_admin_writes(other, agent.agent_id)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    global_agent_registry.register_agent(agent)
    try:
        with pytest.raises(HTTPException) as refused:
            await patch_agent(agent.agent_id, PatchAgentRequest(tpm_limit=10, version=1), _PATCH_REQUEST, _ADMIN)
        reloaded: Final = await get_agent(agent.agent_id, _PATCH_REQUEST, _ADMIN)
    finally:
        global_agent_registry.deregister_agent(agent.agent_name)

    assert (refused.value.status_code, refused.value.detail) == (409, STALE_DETAIL)
    assert reloaded.version == served
    assert _stored(primary, agent.agent_id) == (2, None, ["base", "model-v2"], [])


@pytest.mark.asyncio(loop_scope="function")
async def test_a_raced_write_to_a_managed_agent_without_grants_recreates_its_grant_row_and_records_its_identity(
    prisma: PrismaClient, primary: str
) -> None:
    agent_id: Final = str(uuid.uuid4())
    client_id: Final = str(uuid.uuid4())
    agent: Final = await AgentRegistry().add_agent_to_db(
        {
            "agent_name": f"agent-{agent_id}",
            "agent_card_params": _CARD,
            "identity": _entra(client_id, str(uuid.uuid4())),
        },
        prisma,
        created_by="admin",
        agent_id=agent_id,
    )
    with psycopg.connect(primary) as other:
        _another_admin_writes(other, agent_id)
        write: Final = asyncio.create_task(
            AgentRegistry().patch_agent_in_db(
                agent_id, PatchAgentRequest(tpm_limit=10, object_permission={"agents": ["peer"]}), prisma, "admin-a"
            )
        )
        await _blocked_by(primary, other.info.backend_pid)
        other.commit()
    written: Final = await asyncio.wait_for(write, timeout=30)

    assert (agent.identity_managed, agent.object_permission, written.version) == (True, None, 3)
    assert _stored(primary, agent_id) == (3, 10, [], ["peer"])
    assert [version for version, _, _ in _history(primary, agent_id)] == [1, 2, 3]
    latest: Final = _config(primary, agent_id, 3)
    permission: Final = latest["object_permission"]
    identity: Final = latest["identity"]
    assert isinstance(permission, dict) and isinstance(identity, dict)
    assert (permission["agents"], identity["client_id"], latest["identity_managed"]) == (["peer"], client_id, True)


@pytest.mark.asyncio(loop_scope="function")
async def test_a_rename_leaves_only_the_new_name_registered_and_frees_the_old_one(
    prisma: PrismaClient, databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, replica = databases
    agent: Final = await _created(prisma, AgentRegistry())
    _mirror_to_replica(replica, agent)
    renamed: Final = f"renamed-{agent.agent_id}"
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    global_agent_registry.register_agent(agent)
    try:
        await patch_agent(agent.agent_id, PatchAgentRequest(agent_name=renamed), _PATCH_REQUEST, _ADMIN)
        names: Final = [
            (copy.agent_name, copy.version)
            for copy in global_agent_registry.get_agent_list()
            if copy.agent_name in (agent.agent_name, renamed)
        ]
        served: Final = await get_agent(agent.agent_id, _PATCH_REQUEST, _ADMIN)
        reused: Final = await create_agent(
            {"agent_name": agent.agent_name, "agent_card_params": _CARD}, _PATCH_REQUEST, _ADMIN
        )
    finally:
        global_agent_registry.deregister_agent(renamed)
        global_agent_registry.deregister_agent(agent.agent_name)

    assert names == [(renamed, 2)]
    assert (served.agent_name, served.version) == (renamed, 2)
    assert (reused.agent_name, reused.version) == (agent.agent_name, 1)


async def _create_another(prisma: PrismaClient) -> AgentResponse:
    agent_id: Final = str(uuid.uuid4())
    return await AgentRegistry().add_agent_to_db(
        {"agent_name": f"agent-{agent_id}", "agent_card_params": _CARD}, prisma, created_by="admin", agent_id=agent_id
    )


@pytest.mark.parametrize(("writer", "version"), [("patch", 2), ("put", 2), ("create", 1)])
@pytest.mark.asyncio(loop_scope="function")
async def test_a_write_waits_for_the_only_pooled_connection_instead_of_failing(
    databases: tuple[str, str], monkeypatch: pytest.MonkeyPatch, writer: str, version: int
) -> None:
    primary: Final = databases[0]
    pooled: Final = f"{primary}?connection_limit=1&pool_timeout=30"
    monkeypatch.setenv("DATABASE_URL", pooled)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    async with connected_proxy_prisma(pooled) as single:
        agent: Final = await _created(single, AgentRegistry())
        held: Final = asyncio.Event()

        async def hold_the_connection() -> None:
            async with single.tx(timeout=timedelta(seconds=30), max_wait=timedelta(seconds=5)) as tx:
                await tx.litellm_agentstable.find_first()
                held.set()
                await asyncio.sleep(8)

        holder: Final = asyncio.create_task(hold_the_connection())
        await held.wait()
        written: Final = await (
            _create_another(single)
            if writer == "create"
            else _write(single, AgentRegistry(), "patch" if writer == "patch" else "put", agent, None)
        )
        await holder

    assert written.version == version


def _detached_images(url: str, agent_id: str) -> tuple[JsonValue, JsonValue, JsonValue, JsonValue]:
    """Snapshot 0 and 1 of a version-0 agent the group delete changed: its name, bound client and groups."""
    assert [version for version, _, _ in _history(url, agent_id)] == [0, 1], agent_id
    before: Final = _config(url, agent_id, 0)
    identity: Final = before["identity"]
    assert isinstance(identity, dict), agent_id
    return (
        before["agent_name"],
        identity["client_id"],
        before["access_group_ids"],
        _config(url, agent_id, 1)["access_group_ids"],
    )


@pytest.mark.asyncio(loop_scope="function")
async def test_one_group_delete_versions_each_agent_from_its_own_row(
    prisma: PrismaClient, primary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    group: Final = f"group-{uuid.uuid4().hex}"
    first, first_client = _legacy_with_everything(primary, (group,))
    second, second_client = _legacy_with_everything(primary, (group,))
    edited: Final = await _created(prisma, AgentRegistry())
    for body in (PatchAgentRequest(access_group_ids=[group, "kept"]), PatchAgentRequest(tpm_limit=10)):
        await AgentRegistry().patch_agent_in_db(edited.agent_id, body, prisma, "admin")
    newer: Final = _legacy(primary, (group,))
    doomed: Final = _legacy(primary, (group,))
    with psycopg.connect(primary) as db:
        db.execute('UPDATE "LiteLLM_AgentsTable" SET version = 3 WHERE agent_id = %s', (newer,))
        db.execute(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'identity_provider_from_a_newer_release', 'issuer', 'tenant', %s, 'r1')",
            (newer, newer),
        )
        db.execute(
            'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name) VALUES (%s, %s)',
            (group, group),
        )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    with psycopg.connect(primary) as deleting:
        deleting.execute('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (doomed,))
        removal: Final = asyncio.create_task(
            delete_access_group(group, UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-g"))
        )
        await _blocked_by(primary, deleting.info.backend_pid)
        deleting.commit()
    await asyncio.wait_for(removal, timeout=30)

    assert _detached_images(primary, first) == (f"legacy-{first}", first_client, [group], [])
    assert _detached_images(primary, second) == (f"legacy-{second}", second_client, [group], [])
    assert [version for version, _, _ in _history(primary, edited.agent_id)] == [1, 2, 3, 4]
    assert (
        _config(primary, edited.agent_id, 4)["access_group_ids"],
        _config(primary, edited.agent_id, 4)["tpm_limit"],
    ) == (
        ["kept"],
        10,
    )
    with psycopg.connect(primary) as db:
        assert db.execute(
            'SELECT agent_id, version, access_group_ids FROM "LiteLLM_AgentsTable" WHERE agent_id = ANY(%s)',
            ([newer, doomed],),
        ).fetchall() == [(newer, 4, [])]
    assert (_history(primary, newer), _history(primary, doomed)) == ([], [])
