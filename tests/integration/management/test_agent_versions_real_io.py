import asyncio
import os
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Final

import psycopg
import pytest
from fastapi import HTTPException
from psycopg import sql

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, REDACTED_BY_LITELM_STRING
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, GrantMigrationResult
from litellm.proxy.agent_endpoints.endpoints import delete_agent
from litellm.proxy.change_requests.versions import (
    DeployFailed,
    Version,
    record_version,
    require_deploy,
    version_transaction,
)
from litellm.proxy.management_endpoints.access_group_endpoints import create_access_group, delete_access_group
from litellm.proxy.management_endpoints.key_management_endpoints import generate_key_fn
from litellm.types.access_group import AccessGroupCreateRequest
from litellm.types.agents import AgentCard, AgentConfig, AgentKillSwitchBearerAuth, AgentKillSwitchConfig
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest
from tests.integration._support.client import eventually
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma

CARD: Final[AgentCard] = {"name": "Agent", "url": "https://upstream.example/a2a", "protocolVersion": "1.0"}


def _agent(name: str) -> AgentConfig:
    return AgentConfig(agent_name=name, agent_card_params=CARD, litellm_params={"model": "a2a/upstream"})


def _versions(agent_id: str) -> Sequence[tuple[object, ...]]:
    rows: Final = read_rows(
        "SELECT version, made_from, status, created_by, decided_by, config->>'agent_name' AS name, "
        "config->'tpm_limit' AS tpm_limit, config IS NULL AS deleted FROM "
        '"LiteLLM_ResourceVersion" '
        "WHERE resource_type = 'agent' AND resource_id = %s ORDER BY version",
        (agent_id,),
    )
    return [
        (
            row["version"],
            row["made_from"],
            row["status"],
            row["created_by"],
            row["decided_by"],
            None if row["deleted"] else (row["name"], row["tpm_limit"]),
        )
        for row in rows
    ]


def _make_legacy(agent_id: str) -> None:
    write_rows(
        'UPDATE "LiteLLM_AgentsTable" SET version = 0, updated_by = %s WHERE agent_id = %s', ("legacy-admin", agent_id)
    )
    write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))


def _live_version(agent_id: str) -> object:
    return read_rows('SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))[0]["version"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [0, 1])
async def test_startup_records_the_stable_grants_once_per_agent(version: int) -> None:
    registry: Final = AgentRegistry()
    registry.load_agents_from_config([_agent(f"target-{uuid.uuid4().hex}")])
    ((legacy, stable),) = registry.config_agent_legacy_ids.items()
    grants: Final = [legacy, "other", stable]
    agent: Final[AgentConfig] = {**_agent(f"owner-{uuid.uuid4().hex}"), "object_permission": {"agents": grants}}
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="ana")
        if version == 0:
            _make_legacy(created.agent_id)
        assert await registry.migrate_legacy_grant_ids(client) == GrantMigrationResult(rewritten=1, missed=0)
        assert await registry.migrate_legacy_grant_ids(client) == GrantMigrationResult(rewritten=0, missed=0)
    assert _live_version(created.agent_id) == version + 1
    assert read_rows(
        "SELECT version, made_from, created_by, config->'object_permission'->'agents' AS grants "
        'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version',
        (created.agent_id,),
    ) == [
        {
            "version": version,
            "made_from": None if version else 0,
            "created_by": "ana" if version else "legacy-admin",
            "grants": grants,
        },
        {
            "version": version + 1,
            "made_from": version,
            "created_by": "system:agent-grant-migration",
            "grants": [stable, "other"],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("version", [0, 1])
async def test_writing_shared_permissions_versions_the_other_owner(replace: bool, version: int) -> None:
    registry: Final = AgentRegistry()
    agent: Final[AgentConfig] = {**_agent(f"owner-{uuid.uuid4().hex}"), "object_permission": {"agents": ["fake-old"]}}
    other: Final[AgentConfig] = {**agent, "agent_name": f"other-{uuid.uuid4().hex}"}
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        first: Final = await registry.add_agent_to_db(agent, client, created_by="ana")
        second: Final = await registry.add_agent_to_db(other, client, created_by="ana")
        write_rows(
            'UPDATE "LiteLLM_AgentsTable" SET object_permission_id = '
            '(SELECT object_permission_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s) WHERE agent_id = %s',
            (first.agent_id, second.agent_id),
        )
        if version == 0:
            _make_legacy(second.agent_id)
        if replace:
            _ = await registry.update_agent_in_db(
                first.agent_id, {**agent, "object_permission": {"agents": ["fake-new"]}}, client, updated_by="ben"
            )
        else:
            _ = await registry.patch_agent_in_db(
                first.agent_id, {"object_permission": {"agents": ["fake-new"]}}, client, updated_by="ben"
            )
    assert _live_version(first.agent_id) == 2
    assert _live_version(second.agent_id) == version + 1
    assert read_rows(
        "SELECT version, made_from, created_by, config->'object_permission'->'agents' AS grants "
        'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version',
        (second.agent_id,),
    ) == [
        {
            "version": version,
            "made_from": None if version else 0,
            "created_by": "ana" if version else "legacy-admin",
            "grants": ["fake-old"],
        },
        {"version": version + 1, "made_from": version, "created_by": "ben", "grants": ["fake-new"]},
    ]


@pytest.mark.asyncio
async def test_delete_keeps_permissions_in_legacy_history_but_returns_the_plain_row() -> None:
    registry: Final = AgentRegistry()
    agent: Final[AgentConfig] = {
        **_agent(f"delete-{uuid.uuid4().hex}"),
        "object_permission": {"models": ["fake-model"]},
    }
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="ana")
        _make_legacy(created.agent_id)
        deleted: Final = await registry.delete_agent_from_db(created.agent_id, client)
    assert deleted["agent_id"] == created.agent_id
    assert deleted["object_permission"] is None
    assert read_rows(
        "SELECT version, config->'object_permission'->'models' AS models, config IS NULL AS deleted "
        'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version',
        (created.agent_id,),
    ) == [
        {"version": 0, "models": ["fake-model"], "deleted": False},
        {"version": 1, "models": None, "deleted": True},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [0, 1])
async def test_a_deleted_agent_id_conflicts_but_its_name_can_be_reused(version: int) -> None:
    registry: Final = AgentRegistry()
    agent: Final = _agent(f"reuse-{uuid.uuid4().hex}")
    agent_id: Final = str(uuid.uuid4())
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        await registry.add_agent_to_db(agent, client, created_by="ana", agent_id=agent_id)
        if version == 0:
            _make_legacy(agent_id)
        await registry.delete_agent_from_db(agent_id, client)
        history: Final = _versions(agent_id)
        with pytest.raises(HTTPException) as conflict:
            await registry.add_agent_to_db(agent, client, created_by="ben", agent_id=agent_id)
        assert conflict.value.status_code == 409
        assert "deleted" in conflict.value.detail
        replacement: Final = await registry.add_agent_to_db(agent, client, created_by="ben")
    assert replacement.agent_id != agent_id
    assert _live_version(replacement.agent_id) == 1
    assert _versions(agent_id) == history
    assert read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,)) == []


@pytest.mark.asyncio
async def test_a_duplicate_create_version_without_a_deletion_is_a_server_error() -> None:
    registry: Final = AgentRegistry()
    agent: Final = _agent(f"inconsistent-{uuid.uuid4().hex}")
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="ana")
        write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,))
        with pytest.raises(HTTPException) as failure:
            await registry.add_agent_to_db(agent, client, created_by="ben", agent_id=created.agent_id)
    assert failure.value.status_code == 500
    assert read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,)) == []


@pytest.mark.asyncio
async def test_the_delete_version_is_visible_before_the_agent_row_is_removed() -> None:
    name: Final = f"agent-delete-order-{uuid.uuid4().hex}"
    trigger: Final = sql.Identifier(f"check_delete_{uuid.uuid4().hex}")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
            _ = connection.execute(
                sql.SQL(
                    "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
                    'IF NOT EXISTS (SELECT 1 FROM "LiteLLM_ResourceVersion" WHERE resource_id = OLD.agent_id '
                    "AND resource_type = 'agent' AND status = 'deployed' AND version = OLD.version + 1 "
                    "AND config IS NULL) THEN RAISE EXCEPTION 'missing delete version'; END IF; RETURN OLD; END $$"
                ).format(trigger)
            )
            try:
                _ = connection.execute(
                    sql.SQL(
                        'CREATE TRIGGER {} BEFORE DELETE ON "LiteLLM_AgentsTable" FOR EACH ROW '
                        "WHEN (OLD.agent_id = {}) EXECUTE PROCEDURE {}()"
                    ).format(trigger, sql.Literal(created.agent_id), trigger)
                )
                await registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
            finally:
                _ = connection.execute(sql.SQL("DROP FUNCTION {}() CASCADE").format(trigger))
    assert _versions(created.agent_id)[-1] == (2, 1, "deployed", "dee", "dee", None)


@pytest.mark.asyncio
async def test_a_missed_version_increment_cannot_accept_a_stale_proposal() -> None:
    agent_id: Final = uuid.uuid4().hex
    proposal_id: Final = uuid.uuid4().hex
    write_rows(
        """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, version)
           VALUES (%s, %s, '{}', 'ana', 'ana', 2)""",
        (agent_id, agent_id),
    )
    write_rows(
        """INSERT INTO "LiteLLM_ResourceVersion"
           (id, resource_type, resource_id, status, from_proposal, made_from, config, created_by)
           VALUES (%s, 'agent', %s, 'proposed', true, 1, '{"tpm_limit":7}', 'ana')""",
        (proposal_id, agent_id),
    )
    before: Final = Version(2, {}, "ana", datetime.now(timezone.utc))

    async def write_without_increment() -> None:
        async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
            async with client.tx(timeout=timedelta(seconds=10)) as tx:
                written: Final = await tx.litellm_agentstable.update(
                    where={"agent_id": agent_id}, data={"tpm_limit": 7}
                )
                assert written is not None
                refusal: Final = await record_version(
                    version_transaction(tx),
                    "agent",
                    agent_id,
                    before=before,
                    after=Version(written.version, {"tpm_limit": written.tpm_limit}, "ben", written.updated_at),
                    by="ben",
                    proposal_id=proposal_id,
                )
                require_deploy(refusal)

    with pytest.raises(DeployFailed) as failed:
        await write_without_increment()
    assert failed.value.status_code == 409
    assert _versions(agent_id) == [(None, 1, "proposed", "ana", None, (None, 7))]
    assert read_rows('SELECT tpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,)) == [
        {"tpm_limit": None}
    ]


@pytest.mark.asyncio
async def test_every_agent_write_records_the_next_deployed_version() -> None:
    name: Final = f"agent-versions-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        assert _live_version(created.agent_id) == 1
        await registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="ben")
        assert _live_version(created.agent_id) == 2
        await registry.update_agent_in_db(created.agent_id, _agent(f"{name}-v3"), client, updated_by="cy")
        live_before_delete: Final = _live_version(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
    assert live_before_delete == 3
    assert _versions(created.agent_id) == [
        (1, None, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "ben", "ben", (name, 7)),
        (3, 2, "deployed", "cy", "cy", (f"{name}-v3", 7)),
        (4, 3, "deployed", "dee", "dee", None),
    ]


async def _until_a_query_waits_on(writer_pid: int, count: int = 1) -> None:
    await asyncio.to_thread(
        eventually,
        lambda: read_rows(
            "WITH RECURSIVE waiting(pid) AS (SELECT %s::integer UNION SELECT a.pid FROM pg_stat_activity a "
            "JOIN waiting w ON w.pid = ANY(pg_blocking_pids(a.pid))) SELECT count(*) - 1 AS n FROM waiting",
            (str(writer_pid),),
        ),
        lambda waiting: waiting[0]["n"] == count,
    )


@pytest.mark.asyncio
async def test_a_patch_waiting_longer_than_the_default_transaction_timeout_still_records_its_version() -> None:
    name: Final = f"agent-wait-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (created.agent_id,))
            patch: Final = asyncio.create_task(
                registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="ben")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            # A bulk group removal can hold this row beyond Prisma's five-second default.
            writer.execute("SELECT pg_sleep(6)")
        await patch
    assert _versions(created.agent_id) == [
        (1, None, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "ben", "ben", (name, 7)),
    ]


@pytest.mark.asyncio
async def test_a_waiting_limit_patch_preserves_a_concurrent_rename_and_card_change() -> None:
    name: Final = f"agent-patch-{uuid.uuid4().hex}"
    renamed: Final = f"{name}-updated"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (created.agent_id,))
            rename: Final = asyncio.create_task(
                registry.patch_agent_in_db(
                    created.agent_id,
                    {"agent_name": renamed, "agent_card_params": {**CARD, "name": "Updated"}},
                    client,
                    updated_by="ben",
                )
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            limit: Final = asyncio.create_task(
                registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="cy")
            )
            await _until_a_query_waits_on(writer.info.backend_pid, 2)
        _, patched = await asyncio.gather(rename, limit)
    assert (patched.agent_name, patched.agent_card_params, patched.tpm_limit) == (
        renamed,
        {**CARD, "name": "Updated"},
        7,
    )
    assert _versions(created.agent_id) == [
        (1, None, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "ben", "ben", (renamed, None)),
        (3, 2, "deployed", "cy", "cy", (renamed, 7)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
async def test_a_waiting_edit_cannot_overwrite_a_newer_permission_merge(replace: bool) -> None:
    name: Final = f"agent-merge-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    agent: Final[AgentConfig] = {**_agent(name), "object_permission": {"models": ["original"]}}
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="ana")
        agent_id: Final = created.agent_id
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (agent_id,))
            first: Final = asyncio.create_task(
                registry.patch_agent_in_db(agent_id, {"object_permission": {"models": ["new"]}}, client, "ben")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            second: Final = asyncio.create_task(
                registry.update_agent_in_db(
                    agent_id, {**agent, "object_permission": {"agents": ["other"]}}, client, "cy"
                )
                if replace
                else registry.patch_agent_in_db(agent_id, {"object_permission": {"agents": ["other"]}}, client, "cy")
            )
            await _until_a_query_waits_on(writer.info.backend_pid, 2)
        await first
        with pytest.raises(HTTPException) as stale:
            await second
    assert stale.value.status_code == 409
    assert read_rows(
        'SELECT a.version, p.models, p.agents FROM "LiteLLM_AgentsTable" a '
        'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE a.agent_id = %s',
        (agent_id,),
    ) == [{"version": 2, "models": ["new"], "agents": []}]
    assert _versions(agent_id) == [
        (1, None, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "ben", "ben", (name, None)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
async def test_a_waiting_edit_keeps_the_credentials_rotated_while_it_waited(replace: bool) -> None:
    def switch(token: str) -> AgentKillSwitchConfig:
        return AgentKillSwitchConfig(
            url="https://upstream.example/stop", auth=AgentKillSwitchBearerAuth(type="bearer", token=token)
        )

    name: Final = f"agent-rotation-{uuid.uuid4().hex}"
    rotated_key: Final = uuid.uuid4().hex
    rotated_token: Final = uuid.uuid4().hex
    agent: Final[AgentConfig] = {
        **_agent(name),
        "litellm_params": {"api_key": uuid.uuid4().hex},
        "kill_switch": switch(uuid.uuid4().hex),
    }
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(agent, client, created_by="ana")
        agent_id: Final = created.agent_id
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (agent_id,))
            rotation: Final = asyncio.create_task(
                registry.patch_agent_in_db(
                    agent_id,
                    {"litellm_params": {"api_key": rotated_key}, "kill_switch": switch(rotated_token)},
                    client,
                    "ben",
                )
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            masked: Final = switch(REDACTED_BY_LITELM_STRING)
            edit: Final = asyncio.create_task(
                registry.update_agent_in_db(agent_id, {**_agent(name), "kill_switch": masked}, client, "cy")
                if replace
                else registry.patch_agent_in_db(
                    agent_id, {"litellm_params": {"model": "a2a/upstream"}, "kill_switch": masked}, client, "cy"
                )
            )
            await _until_a_query_waits_on(writer.info.backend_pid, 2)
        _, written = await asyncio.gather(rotation, edit)
    assert written.litellm_params == {"model": "a2a/upstream", "api_key": rotated_key}
    assert written.kill_switch == switch(rotated_token)
    assert read_rows(
        "SELECT config->'litellm_params' AS params, config#>>'{kill_switch,auth,token}' AS token "
        'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = 3',
        (agent_id,),
    ) == [{"params": written.litellm_params, "token": rotated_token}]


@pytest.mark.asyncio
async def test_two_deletes_that_both_saw_the_agent_succeed_with_one_tombstone(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"concurrent-delete-{uuid.uuid4().hex}"
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="dee")
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        created: Final = await AgentRegistry().add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (created.agent_id,))
            deletes: Final = [asyncio.create_task(delete_agent(created.agent_id, admin)) for _ in range(2)]
            await _until_a_query_waits_on(writer.info.backend_pid, 2)
        results: Final = await asyncio.gather(*deletes)
        with pytest.raises(HTTPException) as missing:
            await delete_agent(created.agent_id, admin)
    assert results == [{"message": f"Agent {created.agent_id} deleted successfully"}] * 2
    assert missing.value.status_code == 404
    assert _versions(created.agent_id) == [
        (1, None, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "dee", "dee", None),
    ]


@pytest.mark.asyncio
async def test_a_delete_that_waits_on_a_concurrent_write_records_the_version_after_it() -> None:
    name: Final = f"agent-delete-race-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute(
                'UPDATE "LiteLLM_AgentsTable" SET version = 2, tpm_limit = 7, updated_by = %s WHERE agent_id = %s',
                ("ben", created.agent_id),
            )
            writer.execute(
                'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, made_from, version, status, '
                "created_by, decided_by, decided_at) VALUES (%s, 'agent', %s, 1, 2, 'deployed', 'ben', 'ben', now())",
                (str(uuid.uuid4()), created.agent_id),
            )
            delete: Final = asyncio.create_task(
                registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
        await delete
    assert [row[:5] for row in _versions(created.agent_id)] == [
        (1, None, "deployed", "ana", "ana"),
        (2, 1, "deployed", "ben", "ben"),
        (3, 2, "deployed", "dee", "dee"),
    ]


@pytest.mark.asyncio
async def test_an_agent_from_before_versions_gets_version_0_once_from_its_first_write() -> None:
    name: Final = f"agent-legacy-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db({**_agent(name), "tpm_limit": 5}, client, created_by="ana")
        _make_legacy(created.agent_id)
        await asyncio.gather(
            registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 6}, client, updated_by="ben"),
            registry.patch_agent_in_db(created.agent_id, {"rpm_limit": 9}, client, updated_by="cy"),
        )
        live: Final = _live_version(created.agent_id)
        versions: Final = _versions(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    assert live == 2
    baseline: Final = versions[0]
    assert baseline == (0, 0, "deployed", "legacy-admin", "legacy-admin", (name, 5))
    assert [row[0] for row in versions] == [0, 1, 2]


@pytest.mark.asyncio
async def test_deleting_an_agent_from_before_versions_records_version_0_then_the_delete() -> None:
    name: Final = f"agent-legacy-delete-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        _make_legacy(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client)
    assert _versions(created.agent_id) == [
        (0, 0, "deployed", "legacy-admin", "legacy-admin", (name, None)),
        (1, 0, "deployed", "unknown", "unknown", None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=("versioned", "from-before-versions"))
async def test_deleting_an_access_group_records_a_version_for_each_agent_it_detaches(
    monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    name: Final = f"agent-group-{uuid.uuid4().hex}"
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        group: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=name), actor)
        created: Final = await registry.add_agent_to_db(
            {**_agent(name), "access_group_ids": [group.access_group_id]}, client, created_by="ana"
        )
        if legacy:
            _make_legacy(created.agent_id)
        await delete_access_group(group.access_group_id, actor)
        stored: Final = read_rows(
            "SELECT version, config->'access_group_ids' AS groups FROM \"LiteLLM_ResourceVersion\" "
            "WHERE resource_id = %s ORDER BY version",
            (created.agent_id,),
        )
        live: Final = _live_version(created.agent_id)
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    first: Final = 0 if legacy else 1
    assert live == first + 1
    assert [(row["version"], row["groups"]) for row in stored] == [
        (first, [group.access_group_id]),
        (first + 1, []),
    ]


@pytest.mark.asyncio
async def test_group_removal_preserves_legacy_settings_and_history(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"batch-{uuid.uuid4().hex}"
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    deep: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        group: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=name), actor)
        write_rows(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, litellm_params, '
            "created_by, updated_by, access_group_ids) SELECT %s || i, %s || i, '{}'::jsonb, "
            "CASE WHEN i = 1 THEN %s::jsonb ELSE '{}'::jsonb END, 'legacy', 'legacy', ARRAY['keep', %s] "
            "FROM generate_series(1, 700) i",
            (name, name, deep, group.access_group_id),
        )
        try:
            await delete_access_group(group.access_group_id, actor)
            counts: Final = read_rows(
                "SELECT count(*) AS agents "
                'FROM "LiteLLM_AgentsTable" a JOIN "LiteLLM_ResourceVersion" b ON b.resource_id = a.agent_id '
                'JOIN "LiteLLM_ResourceVersion" v ON v.resource_id = a.agent_id '
                "WHERE a.agent_id LIKE %s AND a.version = 1 AND a.access_group_ids = ARRAY['keep'] "
                "AND b.version = 0 AND b.created_by = 'legacy' AND v.version = 1 AND v.created_by = 'ana' "
                "AND b.config->'litellm_params' = a.litellm_params "
                "AND b.config->'access_group_ids' = to_jsonb(ARRAY['keep', %s]) "
                "AND v.config = jsonb_set(b.config, '{access_group_ids}', to_jsonb(a.access_group_ids))",
                (name + "%", group.access_group_id),
            )
        finally:
            write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id LIKE %s', (name + "%",))
            write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id LIKE %s', (name + "%",))
            write_rows('DELETE FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s', (group.access_group_id,))
    assert counts == [{"agents": 700}]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["PATCH", "PUT"])
async def test_a_duplicate_version_rolls_the_write_back_as_a_server_error(method: str) -> None:
    name: Final = f"agent-rollback-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        write_rows(
            'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, made_from, version, status, '
            "created_by, decided_by, decided_at) VALUES (%s, 'agent', %s, 1, 2, 'deployed', 'x', 'x', now())",
            (str(uuid.uuid4()), created.agent_id),
        )
        write: Final = (
            registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="ben")
            if method == "PATCH"
            else registry.update_agent_in_db(
                created.agent_id, {**_agent(name), "tpm_limit": 7}, client, updated_by="ben"
            )
        )
        with pytest.raises(HTTPException) as failure:
            await write
        live: Final = read_rows(
            'SELECT version, tpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,)
        )
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = 2', (created.agent_id,))
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    assert live == [{"version": 1, "tpm_limit": None}]
    assert failure.value.status_code == 500


@pytest.mark.asyncio
async def test_a_patch_versions_all_of_a_deep_legacy_setting() -> None:
    registry: Final = AgentRegistry()
    params: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(f"legacy-{uuid.uuid4().hex}"), client, created_by="ana")
        _make_legacy(created.agent_id)
        write_rows(
            'UPDATE "LiteLLM_AgentsTable" SET litellm_params = %s::jsonb WHERE agent_id = %s',
            (params, created.agent_id),
        )
        await registry.patch_agent_in_db(created.agent_id, {"tpm_limit": 7}, client, updated_by="ben")
        rows: Final = read_rows(
            "SELECT version, config->'litellm_params' = %s::jsonb AS intact, config->'tpm_limit' AS tpm "
            'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version',
            (params, created.agent_id),
        )
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="ben")
    assert rows == [{"version": 0, "intact": True, "tpm": None}, {"version": 1, "intact": True, "tpm": 7}]


@pytest.mark.asyncio
async def test_history_preserves_the_deepest_setting_in_the_live_agent() -> None:
    name: Final = f"agent-depth-{uuid.uuid4().hex}"
    params: dict[str, object] = {"value": "preserved"}
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH - 1):
        params = {"nested": params}
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(
            {**_agent(name), "litellm_params": params}, client, created_by="ana"
        )
        rows: Final = read_rows(
            "SELECT a.litellm_params AS live, v.config->'litellm_params' AS saved "
            'FROM "LiteLLM_AgentsTable" a JOIN "LiteLLM_ResourceVersion" v ON a.agent_id = v.resource_id '
            "WHERE a.agent_id = %s AND v.version = a.version",
            (created.agent_id,),
        )
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="ana")
    assert rows == [{"live": params, "saved": params}]


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True], ids=("existing-key", "key-added-during-delete"))
async def test_deleting_a_managed_agent_and_its_keys_group_together(
    monkeypatch: pytest.MonkeyPatch, late: bool
) -> None:
    name: Final = f"agent-group-race-{uuid.uuid4().hex}"
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        group: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=name), actor)
        created: Final = await registry.add_agent_to_db(
            {**_agent(name), "access_group_ids": [group.access_group_id]}, client, created_by="ana"
        )
        write_rows('UPDATE "LiteLLM_AgentsTable" SET identity_managed = true WHERE agent_id = %s', (created.agent_id,))

        async def issue_key() -> None:
            await generate_key_fn(
                GenerateKeyRequest(agent_id=created.agent_id, access_group_ids=[group.access_group_id]),
                user_api_key_dict=actor,
                litellm_changed_by=None,
            )
            assert read_rows(
                'SELECT access_group_ids FROM "LiteLLM_VerificationToken" WHERE agent_id = %s', (created.agent_id,)
            ) == [{"access_group_ids": [group.access_group_id]}]

        if not late:
            await issue_key()
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (created.agent_id,))
            delete: Final = asyncio.create_task(
                registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            if late:
                await issue_key()
            detach: Final = asyncio.create_task(delete_access_group(group.access_group_id, actor))
            await _until_a_query_waits_on(writer.info.backend_pid, 2)
        await asyncio.gather(delete, detach)
    assert read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id = %s', (created.agent_id,)) == []
    assert read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,)) == []
    assert (
        read_rows(
            'SELECT access_group_id FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s',
            (group.access_group_id,),
        )
        == []
    )
    versions: Final = _versions(created.agent_id)
    assert versions[0] == (1, None, "deployed", "ana", "ana", (name, None))
    assert versions[-1] == (len(versions), len(versions) - 1, "deployed", "dee", "dee", None)
    assert versions[1:-1] == ([(2, 1, "deployed", "ana", "ana", (name, None))] if late else [])


@pytest.mark.asyncio
async def test_deleting_a_managed_agent_revokes_more_keys_than_one_postgres_bind_list() -> None:
    name: Final = f"agent-many-keys-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        write_rows('UPDATE "LiteLLM_AgentsTable" SET identity_managed = true WHERE agent_id = %s', (created.agent_id,))
        write_rows(
            'INSERT INTO "LiteLLM_VerificationToken" (token, agent_id, updated_at) '
            "SELECT %s || n, %s, now() FROM generate_series(1, 32768) n",
            (name, created.agent_id),
        )
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
    assert read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id = %s', (created.agent_id,)) == []
    assert _versions(created.agent_id) == [
        (1, None, "deployed", "ana", "ana", (name, None)),
        (2, 1, "deployed", "dee", "dee", None),
    ]


@pytest.mark.asyncio
async def test_a_delete_waiting_on_the_agent_revokes_keys_added_when_it_became_managed() -> None:
    name: Final = f"agent-managed-race-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute(
                'UPDATE "LiteLLM_AgentsTable" SET identity_managed = true WHERE agent_id = %s', (created.agent_id,)
            )
            delete: Final = asyncio.create_task(
                registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            writer.execute(
                'INSERT INTO "LiteLLM_VerificationToken" (token, agent_id, updated_at) VALUES (%s, %s, now())',
                (name, created.agent_id),
            )
        await delete
    assert read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id = %s', (created.agent_id,)) == []
    assert read_rows(
        'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id = %s', (created.agent_id,)
    ) == [{"original_agent_id": created.agent_id}]


@pytest.mark.asyncio
async def test_removing_two_groups_from_one_agent_at_once_detaches_both(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"agent-groups-race-{uuid.uuid4().hex}"
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        first: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=f"{name}-a"), actor)
        second: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=f"{name}-b"), actor)
        created: Final = await registry.add_agent_to_db(
            {**_agent(name), "access_group_ids": [first.access_group_id, second.access_group_id]},
            client,
            created_by="ana",
        )
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            writer.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (created.agent_id,))
            removals: Final[list[asyncio.Task[None]]] = []
            for count, group in enumerate((first, second), start=1):
                removals.append(asyncio.create_task(delete_access_group(group.access_group_id, actor)))
                await _until_a_query_waits_on(writer.info.backend_pid, count)
        await asyncio.gather(*removals)
        stored: Final = read_rows(
            "SELECT version, config->'access_group_ids' AS groups FROM \"LiteLLM_ResourceVersion\" "
            "WHERE resource_id = %s ORDER BY version",
            (created.agent_id,),
        )
        live: Final = read_rows(
            'SELECT version, access_group_ids FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (created.agent_id,)
        )
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="admin")
    assert live == [{"version": 3, "access_group_ids": []}]
    assert [row["version"] for row in stored] == [1, 2, 3]
    assert stored[-1]["groups"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("future", ["execution_mode", "identity"])
async def test_group_removal_and_delete_record_agents_from_a_newer_release(
    monkeypatch: pytest.MonkeyPatch, legacy: bool, future: str
) -> None:
    name: Final = f"future-agent-{uuid.uuid4().hex}"
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        group: Final = await create_access_group(AccessGroupCreateRequest(access_group_name=name), actor)
        created: Final = await registry.add_agent_to_db(
            {**_agent(name), "access_group_ids": [group.access_group_id]}, client, created_by="ana"
        )
        agent_id: Final = created.agent_id
        if legacy:
            _make_legacy(agent_id)
        if future == "execution_mode":
            write_rows('UPDATE "LiteLLM_AgentsTable" SET execution_mode = %s WHERE agent_id = %s', ("future", agent_id))
        else:
            write_rows(
                'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision, '
                "last_authenticated_at) VALUES (%s, 'future', 'issuer', 'tenant', %s, 'revision', now())",
                (agent_id, name),
            )
        await delete_access_group(group.access_group_id, actor)
        await registry.delete_agent_from_db(agent_id, client, deleted_by="dee")
    first: Final = 0 if legacy else 1
    assert [row[:5] for row in _versions(agent_id)] == [
        (0, 0, "deployed", "legacy-admin", "legacy-admin") if legacy else (1, None, "deployed", "ana", "ana"),
        (first + 1, first, "deployed", "ana", "ana"),
        (first + 2, first + 1, "deployed", "dee", "dee"),
    ]
    rows: Final = read_rows(
        'SELECT config FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version', (agent_id,)
    )
    original: Final = rows[0]["config"]
    detached: Final = rows[1]["config"]
    assert isinstance(original, dict) and isinstance(detached, dict)
    assert original["access_group_ids"] == [group.access_group_id]
    assert detached["access_group_ids"] == []
    assert detached["litellm_params"] == {"model": "a2a/upstream"}
    assert detached["execution_mode"] == ("future" if future == "execution_mode" else "autonomous")
    assert detached["identity"] == (
        {
            "provider": "future",
            "issuer": "issuer",
            "tenant_id": "tenant",
            "client_id": name,
            "required_scopes": ["user_impersonation"],
            "required_roles": [],
            "service_principal_id": None,
            "workload_principal_id": None,
        }
        if future == "identity"
        else None
    )
    assert set(detached) == set(original)
    if legacy:
        assert original == {**detached, "access_group_ids": [group.access_group_id]}
    assert rows[2]["config"] is None


@pytest.mark.asyncio
async def test_a_key_added_during_retirement_leaves_the_managed_agent_intact_for_retry() -> None:
    name: Final = f"agent-retiring-{uuid.uuid4().hex}"
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        created: Final = await registry.add_agent_to_db(_agent(name), client, created_by="ana")
        write_rows('UPDATE "LiteLLM_AgentsTable" SET identity_managed = true WHERE agent_id = %s', (created.agent_id,))
        with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
            _ = writer.execute('LOCK TABLE "LiteLLM_RetiredAgent" IN ACCESS EXCLUSIVE MODE')
            delete: Final = asyncio.create_task(
                registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
            )
            await _until_a_query_waits_on(writer.info.backend_pid)
            _ = writer.execute(
                'INSERT INTO "LiteLLM_VerificationToken" (token, agent_id, updated_at) VALUES (%s, %s, now())',
                (name, created.agent_id),
            )
        with pytest.raises(HTTPException) as conflict:
            await delete
        assert conflict.value.status_code == 409
        assert _versions(created.agent_id) == [(1, None, "deployed", "ana", "ana", (name, None))]
        assert (
            read_rows(
                'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id = %s', (created.agent_id,)
            )
            == []
        )
        await registry.delete_agent_from_db(created.agent_id, client, deleted_by="dee")
        assert read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id = %s', (created.agent_id,)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True])
async def test_late_admin_response_cannot_publish_over_a_newer_worker_commit(
    monkeypatch: pytest.MonkeyPatch, delete: bool
) -> None:
    from fastapi import Request

    from litellm.proxy.agent_endpoints import endpoints
    from litellm.proxy.utils import PrismaClient
    from litellm.types.agents import AgentResponse, PatchAgentRequest

    registry: Final = AgentRegistry()
    other: Final = AgentRegistry()
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="ana")
    request: Final = Request({"type": "http", "method": "PATCH", "path": "/v1/agents", "headers": []})
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(endpoints, "AGENT_REGISTRY", registry)
        created: Final = await registry.add_agent_to_db(_agent(str(uuid.uuid4())), client, created_by="ana")
        await registry.apply_deploy(created.agent_id, client)
        original: Final = registry.patch_agent_in_db

        async def commit_both(
            agent_id: str, agent: PatchAgentRequest, prisma_client: PrismaClient, updated_by: str
        ) -> AgentResponse:
            first: Final = await original(agent_id, agent, prisma_client, updated_by)
            if delete:
                await other.delete_agent_from_db(agent_id, prisma_client, deleted_by="ben")
            else:
                await other.patch_agent_in_db(agent_id, {"tpm_limit": 42}, prisma_client, "ben")
            return first

        monkeypatch.setattr(registry, "patch_agent_in_db", commit_both)
        response: Final = await endpoints.patch_agent(created.agent_id, {"tpm_limit": 7}, request, admin)
        assert response.tpm_limit == 7
        cached: Final = registry.get_agent_by_id(created.agent_id)
        if delete:
            assert cached is None
        else:
            assert cached is not None and cached.tpm_limit == 42
