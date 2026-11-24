import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Final

import psycopg
import pytest
import pytest_asyncio
from fastapi import Request
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LitellmUserRoles,
    NewTeamRequest,
    ProxyException,
    UpdateTeamRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.team_endpoints import new_team, update_team
from litellm.proxy.management_helpers import mcp_auth_profile_grant_writes
from tests.integration._support.client import eventually
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_database

_LOOP: Final = "module"
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_MEMBER: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member")
_PROFILES: Final = json.dumps(
    [{"id": "Reader", "auth_type": "bearer_token"}, {"id": "Writer", "auth_type": "bearer_token"}]
)
_READER: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "READER"}}


@pytest.fixture(scope="module")
def team_database() -> Iterator[str]:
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
        yield url


@pytest_asyncio.fixture(loop_scope=_LOOP)
async def proxy(team_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    monkeypatch.setenv("DATABASE_URL", team_database)
    with psycopg.connect(team_database, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_TeamTable"')
        db.execute('DELETE FROM "LiteLLM_OrganizationTable"')
        db.execute('DELETE FROM "LiteLLM_ObjectPermissionTable"')
        db.execute('DELETE FROM "LiteLLM_BudgetTable"')
    async with connected_proxy_database(team_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        yield team_database


def _request(path: str = "/team/new") -> Request:
    return Request({"type": "http", "method": "POST", "path": path, "headers": []})


def _count(url: str, table: str) -> int:
    with psycopg.connect(url) as db:
        row = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()
    return 0 if row is None else int(row[0])


def _stored(url: str, team_id: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_auth_profiles, p.mcp_servers FROM "LiteLLM_TeamTable" t '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE t.team_id = %s',
            (team_id,),
        ).fetchone()


def _alias(url: str, team_id: str) -> object:
    with psycopg.connect(url) as db:
        row = db.execute('SELECT team_alias FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)).fetchone()
    return None if row is None else row[0]


def _lock_waiters(url: str) -> int:
    with psycopg.connect(url) as db:
        row = db.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ).fetchone()
    return 0 if row is None else int(row[0])


def _create(team_id: str, caller: UserAPIKeyAuth = _ADMIN, **fields: object) -> Awaitable[object]:
    return new_team(NewTeamRequest.model_validate({"team_id": team_id, **fields}), _request(), caller, None)


def _update(team_id: str, caller: UserAPIKeyAuth = _ADMIN, **fields: object) -> Awaitable[object]:
    return update_team(
        UpdateTeamRequest.model_validate({"team_id": team_id, **fields}), _request("/team/update"), caller, None
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_team_is_created_with_its_canonical_grants_and_its_member_budget(proxy: str) -> None:
    await _create("t1", object_permission=_READER, team_member_budget=5, budget_duration="1d")

    assert _stored(proxy, "t1") == ({"tickets": "Reader"}, ["tickets"])
    assert _count(proxy, "LiteLLM_BudgetTable") == 1


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_grant_creates_no_team_no_permission_and_no_member_budget(proxy: str) -> None:
    with pytest.raises(ProxyException) as refused:
        await _create(
            "t2",
            object_permission={"mcp_servers": ["wiki"], "mcp_auth_profiles": {"tickets": "Reader"}},
            team_member_budget=5,
            budget_duration="1d",
        )

    assert refused.value.code == "400"
    assert (_count(proxy, "LiteLLM_TeamTable"), _count(proxy, "LiteLLM_ObjectPermissionTable")) == (0, 0)
    assert _count(proxy, "LiteLLM_BudgetTable") == 0


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_non_admin_that_sends_grants_is_refused_before_anything_is_looked_up(proxy: str) -> None:
    with pytest.raises(ProxyException) as refused:
        await _create("t3", _MEMBER, object_permission=_READER)

    assert refused.value.code == "403"
    assert _count(proxy, "LiteLLM_TeamTable") == 0


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_new_team_outlives_a_grant_lock_wait_longer_than_the_default_transaction(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_auth_profile_grant_writes, "GRANT_LOCK_WAIT", timedelta(seconds=7))

    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        created = asyncio.create_task(_create("t13", object_permission=_READER))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        await asyncio.sleep(5.5)
        holder.rollback()
    await created

    assert _stored(proxy, "t13") == ({"tickets": "Reader"}, ["tickets"])
