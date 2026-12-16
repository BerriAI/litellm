import asyncio
import os
import sys
import time
from collections.abc import AsyncGenerator, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from fastapi import Request
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionBase,
    LitellmUserRoles,
    ProxyException,
    UpdateTeamRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.team_endpoints import update_team
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
_REQUEST: Final = Request({"type": "http", "method": "POST", "path": "/team/update", "headers": []})


def _wait_for_lock_waiter(database_url: str, *, timeout: float = 5.0) -> None:
    deadline: Final = time.monotonic() + timeout
    with psycopg.connect(database_url, autocommit=True) as observer:
        while time.monotonic() < deadline:
            row = observer.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock' AND pid <> pg_backend_pid()"
            ).fetchone()
            if row is not None and row[0] >= 1:
                return
            time.sleep(0.02)
    raise AssertionError("Expected concurrent /team/update to block on a PostgreSQL row lock")


@pytest.fixture(scope="module")
def team_update_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        env: Final = {k: v for k, v in os.environ.items() if k != "DIRECT_URL"}
        env["DATABASE_URL"] = url
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env=env,
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url) as db:
            db.execute('INSERT INTO "LiteLLM_MCPServerTable" (server_id) VALUES (%s)', ("tickets",))
        yield url


@asynccontextmanager
async def _proxy_prisma(
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    connection_limit: int = 4,
) -> AsyncGenerator[None, None]:
    parts: Final = urlsplit(database_url)
    connection: Final = urlunsplit(
        parts._replace(
            query="&".join(filter(None, (parts.query, f"connection_limit={connection_limit}&pool_timeout=5")))
        )
    )
    monkeypatch.setenv("DATABASE_URL", connection)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    async with connected_proxy_prisma(connection) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        yield


async def _call_update_team(data: UpdateTeamRequest) -> Mapping[str, object]:
    return await update_team(data=data, http_request=_REQUEST, user_api_key_dict=_ADMIN)


@pytest.mark.asyncio
async def test_stale_team_update_cannot_erase_concurrent_agent_grant_on_existing_permission(
    team_update_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    team_id: Final = "team-lock-existing"
    perm_id: Final = "perm-lock-existing"
    with psycopg.connect(team_update_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, vector_stores) '
            "VALUES (%s, %s, %s)",
            (perm_id, ["agent-1"], ["vs-1"]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, object_permission_id) VALUES (%s, %s, %s)',
            (team_id, "existing-lock-team", perm_id),
        )

    async with _proxy_prisma(team_update_database, monkeypatch):
        with psycopg.connect(team_update_database) as grant_conn:
            grant_conn.execute('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE', (team_id,))
            grant_conn.execute(
                'SELECT object_permission_id FROM "LiteLLM_ObjectPermissionTable" '
                "WHERE object_permission_id = %s FOR UPDATE",
                (perm_id,),
            )
            grant_conn.execute(
                'UPDATE "LiteLLM_ObjectPermissionTable" SET agents = array_append(agents, %s) '
                "WHERE object_permission_id = %s",
                ("agent-2", perm_id),
            )

            update_task: Final = asyncio.create_task(
                _call_update_team(
                    UpdateTeamRequest(
                        team_id=team_id,
                        object_permission=LiteLLM_ObjectPermissionBase(vector_stores=["vs-2"]),
                    )
                )
            )
            try:
                await asyncio.to_thread(_wait_for_lock_waiter, team_update_database)
                grant_conn.commit()
                response: Final = await asyncio.wait_for(update_task, timeout=10.0)
            finally:
                if not update_task.done():
                    grant_conn.rollback()
                    update_task.cancel()

    assert response["team_id"] == team_id
    with psycopg.connect(team_update_database, autocommit=True) as db:
        row: Final = db.execute(
            'SELECT agents, vector_stores FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (perm_id,),
        ).fetchone()
    assert row == (["agent-1", "agent-2"], ["vs-2"])


@pytest.mark.asyncio
async def test_stale_team_update_cannot_overwrite_concurrent_grant_created_from_null_permission(
    team_update_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    team_id: Final = "team-lock-null"
    concurrent_perm_id: Final = "perm-lock-null-concurrent"
    with psycopg.connect(team_update_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias) VALUES (%s, %s)',
            (team_id, "null-lock-team"),
        )

    async with _proxy_prisma(team_update_database, monkeypatch):
        with psycopg.connect(team_update_database) as grant_conn:
            grant_conn.execute('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE', (team_id,))
            grant_conn.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, %s)',
                (concurrent_perm_id, ["agent-null-1"]),
            )
            grant_conn.execute(
                'UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s',
                (concurrent_perm_id, team_id),
            )

            update_task: Final = asyncio.create_task(
                _call_update_team(
                    UpdateTeamRequest(
                        team_id=team_id,
                        object_permission=LiteLLM_ObjectPermissionBase(vector_stores=["vs-null-1"]),
                    )
                )
            )
            try:
                await asyncio.to_thread(_wait_for_lock_waiter, team_update_database)
                grant_conn.commit()
                response: Final = await asyncio.wait_for(update_task, timeout=10.0)
            finally:
                if not update_task.done():
                    grant_conn.rollback()
                    update_task.cancel()

    assert response["team_id"] == team_id
    with psycopg.connect(team_update_database, autocommit=True) as db:
        linked: Final = db.execute(
            "SELECT t.object_permission_id, p.agents, p.vector_stores "
            'FROM "LiteLLM_TeamTable" t '
            'JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = t.object_permission_id '
            "WHERE t.team_id = %s",
            (team_id,),
        ).fetchone()
    assert linked == (concurrent_perm_id, ["agent-null-1"], ["vs-null-1"])


@pytest.mark.asyncio
async def test_team_update_rolls_back_permission_write_when_team_write_fails(
    team_update_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    team_id: Final = "team-lock-rollback"
    perm_id: Final = "perm-lock-rollback"
    with psycopg.connect(team_update_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, vector_stores) '
            "VALUES (%s, %s, %s)",
            (perm_id, ["agent-rb"], ["vs-before"]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, object_permission_id) VALUES (%s, %s, %s)',
            (team_id, "rollback-team", perm_id),
        )
        db.execute(
            'ALTER TABLE "LiteLLM_TeamTable" '
            "ADD CONSTRAINT reject_rollback_alias CHECK (team_alias <> 'forbidden-alias')"
        )

    try:
        async with _proxy_prisma(team_update_database, monkeypatch):
            with pytest.raises(ProxyException):
                await update_team(
                    data=UpdateTeamRequest(
                        team_id=team_id,
                        team_alias="forbidden-alias",
                        object_permission=LiteLLM_ObjectPermissionBase(vector_stores=["vs-after"]),
                    ),
                    http_request=_REQUEST,
                    user_api_key_dict=_ADMIN,
                )
    finally:
        with psycopg.connect(team_update_database, autocommit=True) as db:
            db.execute('ALTER TABLE "LiteLLM_TeamTable" DROP CONSTRAINT IF EXISTS reject_rollback_alias')

    with psycopg.connect(team_update_database, autocommit=True) as db:
        row: Final = db.execute(
            'SELECT agents, vector_stores FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (perm_id,),
        ).fetchone()
    assert row == (["agent-rb"], ["vs-before"])


@pytest.mark.asyncio
async def test_team_update_intentional_agent_revocation_and_single_connection_pool(
    team_update_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    team_id: Final = "team-lock-revoke"
    perm_id: Final = "perm-lock-revoke"
    with psycopg.connect(team_update_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, vector_stores) '
            "VALUES (%s, %s, %s)",
            (perm_id, ["agent-1"], ["vs-keep"]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, object_permission_id) VALUES (%s, %s, %s)',
            (team_id, "revoke-team", perm_id),
        )

    async with _proxy_prisma(team_update_database, monkeypatch, connection_limit=1):
        response: Final = await update_team(
            data=UpdateTeamRequest(
                team_id=team_id,
                object_permission=LiteLLM_ObjectPermissionBase(
                    agents=[],
                    mcp_tool_permissions={"tickets": ["list"]},
                ),
            ),
            http_request=_REQUEST,
            user_api_key_dict=_ADMIN,
        )

    assert response["team_id"] == team_id
    with psycopg.connect(team_update_database, autocommit=True) as db:
        row: Final = db.execute(
            "SELECT agents, vector_stores, mcp_tool_permissions "
            'FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (perm_id,),
        ).fetchone()
    assert row == ([], ["vs-keep"], {"tickets": ["list"]})
