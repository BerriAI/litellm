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
from pydantic import BaseModel

from litellm import Router
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionBase,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    NewTeamRequest,
    PatchTeamRequest,
    ProxyException,
    UpdateTeamRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.team_endpoints import new_team, patch_team, update_team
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
    with pytest.raises(ProxyException) as refused_update:
        await _update("no-such-team", _MEMBER, object_permission={"mcp_auth_profiles": {}})

    assert (refused.value.code, refused_update.value.code) == ("403", "403")
    assert _count(proxy, "LiteLLM_TeamTable") == 0


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_writes_new_grants_and_the_teams_other_fields_together(proxy: str) -> None:
    await _create("t4", object_permission=_READER, team_alias="before")

    await _update("t4", team_alias="after", object_permission={"mcp_auth_profiles": {"tickets": "writer"}})

    assert _stored(proxy, "t4") == ({"tickets": "Writer"}, ["tickets"])
    assert _alias(proxy, "t4") == "after"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_empty_map_clears_grants_and_an_omitted_field_keeps_them(proxy: str) -> None:
    await _create("t5", object_permission=_READER)

    await _update("t5", object_permission={"mcp_servers": ["tickets", "wiki"]})
    kept: Final = _stored(proxy, "t5")
    await _update("t5", object_permission={"mcp_auth_profiles": {}})

    assert kept == ({"tickets": "Reader"}, ["tickets", "wiki"])
    assert _stored(proxy, "t5") == (None, ["tickets", "wiki"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_team_without_a_permission_gets_one_linked_with_its_grants(proxy: str) -> None:
    await _create("t6")

    await _update("t6", object_permission=_READER)

    assert _stored(proxy, "t6") == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_update_changes_neither_the_grants_nor_the_teams_other_fields(proxy: str) -> None:
    await _create("t7", object_permission=_READER, team_alias="before")

    with pytest.raises(ProxyException) as refused:
        await _update("t7", team_alias="after", object_permission={"mcp_auth_profiles": {"wiki": "Reader"}})

    assert refused.value.code == "400"
    assert _stored(proxy, "t7") == ({"tickets": "Reader"}, ["tickets"])
    assert _alias(proxy, "t7") == "before"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_waiting_on_a_held_server_answers_409_and_changes_nothing(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _create("t8", object_permission=_READER, team_alias="before")
    monkeypatch.setattr(mcp_auth_profile_grant_writes, "GRANT_LOCK_WAIT", timedelta(milliseconds=300))

    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises(ProxyException) as busy:
            await _update("t8", team_alias="after", object_permission={"mcp_auth_profiles": {"tickets": "Writer"}})

    assert busy.value.code == "409"
    assert _stored(proxy, "t8") == ({"tickets": "Reader"}, ["tickets"])
    assert _alias(proxy, "t8") == "before"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_waits_for_a_team_write_already_in_flight_and_then_commits(proxy: str) -> None:
    await _create("t9", object_permission=_READER, team_alias="before")

    with psycopg.connect(proxy) as writer:
        writer.execute('UPDATE "LiteLLM_TeamTable" SET max_budget = 9 WHERE team_id = %s', ("t9",))
        grant = asyncio.create_task(
            _update("t9", team_alias="after", object_permission={"mcp_auth_profiles": {"tickets": "Writer"}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        writer.commit()
    await grant

    assert _stored(proxy, "t9") == ({"tickets": "Writer"}, ["tickets"])
    assert _alias(proxy, "t9") == "after"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_patch_carries_grants_through_to_the_update(proxy: str) -> None:
    await _create("t10", object_permission=_READER)

    await patch_team(
        "t10",
        PatchTeamRequest.model_validate({"object_permission": {"mcp_auth_profiles": {"tickets": "writer"}}}),
        _request("/team/t10"),
        _ADMIN,
        None,
    )

    assert _stored(proxy, "t10") == ({"tickets": "Writer"}, ["tickets"])


def _grants_shown(row: object) -> object:
    dumped: Final = row.model_dump() if isinstance(row, BaseModel) else row
    assert isinstance(dumped, dict)
    permission: Final = dumped["object_permission"]
    assert isinstance(permission, dict)
    return permission.get("mcp_auth_profiles")


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_update_and_patch_responses_show_the_stored_grants_and_never_an_empty_map(proxy: str) -> None:
    await _create("t11", object_permission=_READER)

    renamed: Final = await _update("t11", team_alias="renamed")
    patched: Final = await patch_team(
        "t11", PatchTeamRequest.model_validate({"metadata": {"x": 1}}), _request("/team/t11"), _ADMIN, None
    )
    cleared: Final = await _update("t11", object_permission={"mcp_auth_profiles": {}})

    assert isinstance(renamed, dict) and isinstance(cleared, dict)
    assert _grants_shown(renamed["data"]) == {"tickets": "Reader"}
    assert _grants_shown(LiteLLM_TeamTable.model_validate(patched)) == {"tickets": "Reader"}
    assert (
        "mcp_auth_profiles" not in LiteLLM_TeamTable.model_validate(cleared["data"]).model_dump()["object_permission"]
    )


def _team_in_org(url: str, team_id: str, team_servers: list[str], org_servers: list[str]) -> None:
    with psycopg.connect(url, autocommit=True) as db:
        for permission_id, servers in ((f"{team_id}-permission", team_servers), ("org-permission", org_servers)):
            db.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
                (permission_id, servers),
            )
        db.execute(
            'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
            ("org-budget", "admin", "admin"),
        )
        db.execute(
            'INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, '
            "object_permission_id, created_by, updated_by) VALUES (%s, %s, %s, %s, %s, %s)",
            ("org-a", "org-a", "org-budget", "org-permission", "admin", "admin"),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, object_permission_id) VALUES (%s, %s, %s)',
            (team_id, "org-a", f"{team_id}-permission"),
        )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_that_does_not_resend_the_organization_is_capped_by_the_teams_organization(
    proxy: str,
) -> None:
    _team_in_org(proxy, "t12", ["tickets"], ["wiki"])

    with pytest.raises(ProxyException) as refused:
        await _update("t12", object_permission={"mcp_auth_profiles": {"tickets": "Reader"}})

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert _stored(proxy, "t12") == (None, ["tickets"])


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


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_narrowing_a_team_off_a_granted_server_is_refused_and_changes_nothing(proxy: str) -> None:
    await _create("t14", object_permission={**_READER, "mcp_servers": ["tickets", "wiki"]}, team_alias="before")

    with pytest.raises(ProxyException) as refused:
        await _update("t14", team_alias="after", object_permission={"mcp_servers": ["wiki"]})

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert _stored(proxy, "t14") == ({"tickets": "Reader"}, ["tickets", "wiki"])
    assert _alias(proxy, "t14") == "before"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_narrowing_that_keeps_the_granted_server_or_has_no_grants_writes_as_before(proxy: str) -> None:
    await _create("t15", object_permission={**_READER, "mcp_servers": ["tickets", "wiki"]})
    await _create("t16", object_permission={"mcp_servers": ["tickets", "wiki"]})

    await _update("t15", object_permission={"mcp_servers": ["tickets"]})
    await _update("t16", object_permission={"mcp_servers": ["wiki"]})

    assert _stored(proxy, "t15") == ({"tickets": "Reader"}, ["tickets"])
    assert _stored(proxy, "t16") == (None, ["wiki"])


def _team_org(url: str, team_id: str) -> object:
    with psycopg.connect(url) as db:
        row = db.execute('SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)).fetchone()
    return None if row is None else row[0]


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_moving_a_team_to_an_organization_that_cannot_reach_its_granted_server_is_refused(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
    _team_in_org(proxy, "t17", ["tickets"], ["tickets"])
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = %s',
            (json.dumps({"tickets": "Reader"}), "t17-permission"),
        )
        for org_id, servers in (("org-wiki", ["wiki"]), ("org-both", ["tickets", "wiki"])):
            db.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
                (f"{org_id}-permission", servers),
            )
            db.execute(
                'INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, '
                "object_permission_id, created_by, updated_by) VALUES (%s, %s, %s, %s, %s, %s)",
                (org_id, org_id, "org-budget", f"{org_id}-permission", "admin", "admin"),
            )

    with pytest.raises(ProxyException) as refused:
        await _update("t17", organization_id="org-wiki")
    refused_org: Final = _team_org(proxy, "t17")
    await _update("t17", organization_id="org-both")

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert refused_org == "org-a"
    assert _team_org(proxy, "t17") == "org-both"
    assert _stored(proxy, "t17") == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_team_can_grant_a_profile_for_a_server_reached_through_access_group_ids(proxy: str) -> None:
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_mcp_server_ids) '
            "VALUES (%s, %s, %s), (%s, %s, %s) ON CONFLICT (access_group_id) DO NOTHING",
            ("grp-tickets", "grp-tickets", ["tickets"], "grp-wiki", "grp-wiki", ["wiki"]),
        )

    await new_team(
        data=NewTeamRequest(
            team_id="t18",
            access_group_ids=["grp-tickets"],
            object_permission=LiteLLM_ObjectPermissionBase(mcp_auth_profiles={"tickets": "reader"}),
        ),
        http_request=_request(),
        user_api_key_dict=_ADMIN,
    )
    await _update("t18", object_permission={"mcp_auth_profiles": {"tickets": "writer"}})

    with pytest.raises(ProxyException) as refused:
        await _update("t18", access_group_ids=["grp-wiki"])

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert _stored(proxy, "t18") == ({"tickets": "Writer"}, [])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_clearing_a_team_organization_removes_the_old_org_ceiling_on_the_same_update(proxy: str) -> None:
    _team_in_org(proxy, "t19", ["wiki"], [])

    await _update("t19", organization_id="", object_permission=_READER)

    assert _team_org(proxy, "t19") is None
    assert _stored(proxy, "t19") == ({"tickets": "Reader"}, ["tickets"])
