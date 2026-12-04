import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
import pytest_asyncio
from fastapi import Request
from litellm_enterprise.proxy.management_endpoints import key_management_endpoints as enterprise_key_management
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.proxy._types import (
    GenerateKeyRequest,
    LitellmUserRoles,
    ProxyException,
    RegenerateKeyRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.key_management_endpoints import (
    _get_and_validate_existing_key,
    _update_key_row_assigning_project,
    bulk_update_keys,
    generate_key_fn,
    generate_service_account_key_fn,
    regenerate_key_fn,
    update_key_fn,
)
from litellm.proxy.management_helpers import mcp_auth_profile_grant_writes
from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import CUSTOM_KEY_WRITER_GRANTS
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.mcp_auth_profile_grant_repository import GrantOwner, NewOwner, PermissionGrantWrite
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest
from tests.integration._support.client import eventually
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_database

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_LOOP: Final = "module"
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_MEMBER: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member")
_PROFILES: Final = json.dumps(
    [{"id": "Reader", "auth_type": "bearer_token"}, {"id": "Writer", "auth_type": "bearer_token"}]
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
            db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', ("team-a",))
        yield url


@pytest_asyncio.fixture(loop_scope=_LOOP)
async def proxy(key_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    monkeypatch.setenv("DATABASE_URL", key_database)
    with psycopg.connect(key_database, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken"')
        db.execute('DELETE FROM "LiteLLM_TeamTable" WHERE team_id <> %s', ("team-a",))
        db.execute('DELETE FROM "LiteLLM_OrganizationTable"')
        db.execute('DELETE FROM "LiteLLM_BudgetTable"')
        db.execute('UPDATE "LiteLLM_TeamTable" SET object_permission_id = NULL')
        db.execute('DELETE FROM "LiteLLM_ObjectPermissionTable"')
    async with connected_proxy_database(key_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        yield key_database


def _count(url: str, table: str) -> int:
    with psycopg.connect(url) as db:
        row = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()
    return 0 if row is None else int(row[0])


def _counts(url: str) -> tuple[int, int]:
    return _count(url, "LiteLLM_VerificationToken"), _count(url, "LiteLLM_ObjectPermissionTable")


def _stored(url: str, token_hash: str | None) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_auth_profiles, p.mcp_servers FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (token_hash,),
        ).fetchone()


def _team_reaches(url: str, *servers: str) -> None:
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
            ("team-permission", list(servers)),
        )
        db.execute(
            'UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s', ("team-permission", "team-a")
        )


def _request(permission: dict[str, object], **fields: object) -> GenerateKeyRequest:
    return GenerateKeyRequest.model_validate({"object_permission": permission, **fields})


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_key_is_created_with_its_canonical_grants_in_one_write(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "READER"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert "mcp_auth_profiles" not in created.model_dump()


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("permission", "message"),
    [
        (
            {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Admin"}},
            "mcp_auth_profiles names an auth profile the MCP server does not define: 'Admin' on 'tickets'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"tickets": "Reader"}},
            "mcp_auth_profiles names an MCP server this key, team or agent cannot reach: 'tickets'.",
        ),
        (
            {"mcp_servers": ["ghost"], "mcp_auth_profiles": {"ghost": "Reader"}},
            "mcp_auth_profiles names an MCP server this key, team or agent cannot reach: 'ghost'.",
        ),
    ],
)
async def test_a_refused_grant_creates_neither_the_key_nor_its_permission(
    proxy: str, permission: dict[str, object], message: str
) -> None:
    with pytest.raises(ProxyException) as refused:
        await generate_key_fn(_request(permission), _ADMIN, None)

    assert refused.value.code == "400"
    assert message in refused.value.message
    assert _counts(proxy) == (0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_grant_with_soft_budget_leaves_no_budget_row(proxy: str) -> None:
    with pytest.raises(ProxyException) as refused:
        await generate_key_fn(
            _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Admin"}}, soft_budget=10.0),
            _ADMIN,
            None,
        )

    assert refused.value.code == "400"
    assert _counts(proxy) == (0, 0)
    assert _count(proxy, "LiteLLM_BudgetTable") == 0


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_granted_key_with_soft_budget_creates_budget_permission_and_key_together(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "READER"}}, soft_budget=10.0),
        _ADMIN,
        None,
    )

    assert _counts(proxy) == (1, 1)
    assert _count(proxy, "LiteLLM_BudgetTable") == 1
    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert created.budget_id is not None


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_non_admin_is_refused_before_any_lookup(proxy: str) -> None:
    with pytest.raises(ProxyException) as refused:
        await generate_key_fn(
            _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}}, team_id="missing-team"),
            _MEMBER,
            None,
        )

    assert refused.value.code == "403"
    assert _counts(proxy) == (0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_server_lock_held_elsewhere_answers_409_and_creates_nothing(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_auth_profile_grant_writes, "GRANT_LOCK_WAIT", timedelta(milliseconds=300))
    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises(ProxyException) as busy:
            await generate_key_fn(
                _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}}), _ADMIN, None
            )

    assert busy.value.code == "409"
    assert mcp_auth_profile_grant_writes.GRANT_LOCK_BUSY in busy.value.message
    assert _counts(proxy) == (0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize("grants", [None, {}])
async def test_a_key_without_grants_stores_none_and_is_written_as_before(
    proxy: str, grants: dict[str, str] | None
) -> None:
    permission: Final = {"mcp_servers": ["tickets"], **({} if grants is None else {"mcp_auth_profiles": grants})}

    created: Final = await generate_key_fn(_request(permission), _ADMIN, None)

    assert _stored(proxy, created.token_id) == (None, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grants_only_permission_creates_a_row_that_holds_just_the_grants(proxy: str) -> None:
    _team_reaches(proxy, "tickets")
    created: Final = await generate_key_fn(
        _request({"mcp_auth_profiles": {"tickets": "writer"}}, team_id="team-a"), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Writer"}, [])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_service_account_key_takes_grants_the_same_way(proxy: str) -> None:
    _team_reaches(proxy, "tickets")
    created: Final = await generate_service_account_key_fn(
        _request(
            {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Writer"}},
            team_id="team-a",
            metadata={"service_account_id": "svc"},
        ),
        _ADMIN,
        None,
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Writer"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_key_in_a_team_may_only_be_granted_what_its_team_reaches(proxy: str) -> None:
    _team_reaches(proxy, "wiki")
    with pytest.raises(ProxyException) as refused:
        await generate_key_fn(_request({"mcp_auth_profiles": {"tickets": "Reader"}}, team_id="team-a"), _ADMIN, None)

    assert refused.value.code == "400"
    assert _counts(proxy) == (0, 1)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_grant_is_not_retried_by_the_key_insert(proxy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: Final[list[object]] = []
    original: Final = mcp_auth_profile_grant_writes.write_grants_in

    async def counted(tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: NewOwner | GrantOwner) -> object:
        attempts.append(owner)
        return await original(tx, intent, owner)

    monkeypatch.setattr(mcp_auth_profile_grant_writes, "write_grants_in", counted)
    with pytest.raises(ProxyException):
        await generate_key_fn(
            _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Admin"}}), _ADMIN, None
        )

    assert len(attempts) == 1


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_on_a_config_server_names_a_profile_its_yaml_declares(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_server: Final = MCPServer(
        server_id="yaml-docs",
        name="yaml-docs",
        transport="http",
        additional_auth=(StaticAuthProfile.model_validate({"id": "Reader", "auth_type": "bearer_token"}),),
    )
    monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, "yaml-docs", yaml_server)

    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["yaml-docs"], "mcp_auth_profiles": {"yaml-docs": "reader"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"yaml-docs": "Reader"}, ["yaml-docs"])


def _team_in_org(url: str, team_servers: list[str], org_servers: list[str]) -> None:
    with psycopg.connect(url, autocommit=True) as db:
        for permission_id, servers in (("org-team-permission", team_servers), ("org-permission", org_servers)):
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
            ("team-in-org", "org-a", "org-team-permission"),
        )


def _without_enterprise_key_params(*_: object) -> object:
    raise ImportError("litellm_enterprise is not installed")


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_key_whose_team_grants_fall_outside_its_organization_reaches_only_the_organization(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the enterprise package the key does not inherit its team's organization, and the grant check still
    applies that organization's ceiling."""
    monkeypatch.setattr(
        enterprise_key_management, "apply_enterprise_key_management_params", _without_enterprise_key_params
    )
    _team_in_org(proxy, ["tickets"], ["wiki"])

    with pytest.raises(ProxyException) as refused:
        await generate_key_fn(
            _request({"mcp_auth_profiles": {"tickets": "Reader"}}, team_id="team-in-org"), _ADMIN, None
        )

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert _count(proxy, "LiteLLM_VerificationToken") == 0


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_grants_with_a_custom_key_writer_are_refused_before_anything_is_written(proxy: str) -> None:
    written: Final[list[object]] = []

    async def custom_writer(data: object) -> object:
        written.append(data)
        raise AssertionError("the custom writer must not run")

    with pytest.raises(ProxyException) as refused:
        await generate_key_fn(
            _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}}),
            _ADMIN,
            None,
            key_writer=custom_writer,
        )

    assert refused.value.code == "400"
    assert CUSTOM_KEY_WRITER_GRANTS in refused.value.message
    assert written == []
    assert _counts(proxy) == (0, 0)


async def _granted_key(url: str, grants: dict[str, str] | None = None, **fields: object) -> str:
    permission: Final = {"mcp_servers": ["tickets"], **({} if grants is None else {"mcp_auth_profiles": grants})}
    created: Final = await generate_key_fn(_request(permission, **fields), _ADMIN, None)
    assert created.token_id is not None
    return created.token_id


def _lock_waiters(url: str) -> int:
    with psycopg.connect(url) as db:
        row = db.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ).fetchone()
    return 0 if row is None else int(row[0])


def _alias(url: str, token_hash: str) -> object:
    with psycopg.connect(url) as db:
        row = db.execute('SELECT key_alias FROM "LiteLLM_VerificationToken" WHERE token = %s', (token_hash,)).fetchone()
    return None if row is None else row[0]


def _update(token_hash: str, caller: UserAPIKeyAuth = _ADMIN, **fields: object) -> Awaitable[object]:
    return update_key_fn(
        Request({"type": "http", "method": "POST", "path": "/key/update", "headers": []}),
        UpdateKeyRequest.model_validate({"key": token_hash, **fields}),
        caller,
        None,
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_writes_new_grants_and_the_keys_other_fields_together(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})

    response: Final = await _update(
        token, key_alias="renamed", object_permission={"mcp_auth_profiles": {"tickets": "WRITER"}}
    )

    assert _stored(proxy, token) == ({"tickets": "Writer"}, ["tickets"])
    assert _alias(proxy, token) == "renamed"
    assert isinstance(response, dict)
    assert response["object_permission"]["mcp_auth_profiles"] == {"tickets": "Writer"}


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_empty_map_clears_the_grants_and_leaves_the_permissions_alone(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})

    response: Final = await _update(token, object_permission={"mcp_auth_profiles": {}})

    assert _stored(proxy, token) == (None, ["tickets"])
    assert isinstance(response, dict)
    assert "mcp_auth_profiles" not in response["object_permission"]


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_that_omits_the_grants_keeps_them_and_shows_them(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})

    response: Final = await _update(token, key_alias="renamed", object_permission={"mcp_servers": ["tickets", "wiki"]})

    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets", "wiki"])
    assert isinstance(response, dict)
    assert response["object_permission"]["mcp_auth_profiles"] == {"tickets": "Reader"}


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_key_without_a_permission_gets_one_linked_with_its_grants(proxy: str) -> None:
    created: Final = await generate_key_fn(GenerateKeyRequest(key_alias="bare"), _ADMIN, None)
    assert created.token_id is not None

    await _update(
        created.token_id, object_permission={"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "reader"}}
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_refused_update_changes_neither_the_grants_nor_the_keys_other_fields(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"}, key_alias="before")

    with pytest.raises(ProxyException) as refused:
        await _update(token, key_alias="after", object_permission={"mcp_auth_profiles": {"wiki": "Reader"}})

    assert refused.value.code == "400"
    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
    assert _alias(proxy, token) == "before"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_non_admin_update_that_sends_grants_is_refused_before_any_lookup(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})

    with pytest.raises(ProxyException) as refused:
        await _update("no-such-key", _MEMBER, object_permission={"mcp_auth_profiles": {}})

    assert refused.value.code == "403"
    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_waiting_on_a_held_server_answers_409_and_changes_nothing(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"}, key_alias="before")
    monkeypatch.setattr(mcp_auth_profile_grant_writes, "GRANT_LOCK_WAIT", timedelta(milliseconds=300))

    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises(ProxyException) as busy:
            await _update(token, key_alias="after", object_permission={"mcp_auth_profiles": {"tickets": "Writer"}})

    assert busy.value.code == "409"
    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
    assert _alias(proxy, token) == "before"


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_bulk_update_writes_grants_per_key(proxy: str) -> None:
    first: Final = await _granted_key(proxy)
    second: Final = await _granted_key(proxy, {"tickets": "Reader"})

    result: Final = await bulk_update_keys(
        BulkUpdateKeyRequest.model_validate(
            {
                "keys": [
                    {"key": first, "object_permission": {"mcp_auth_profiles": {"tickets": "writer"}}},
                    {"key": second, "object_permission": {"mcp_auth_profiles": {}}},
                ]
            }
        ),
        _ADMIN,
        None,
    )

    assert _stored(proxy, first) == ({"tickets": "Writer"}, ["tickets"])
    assert _stored(proxy, second) == (None, ["tickets"])
    shown: Final = [update.key_info["object_permission"] for update in result.successful_updates]
    assert [permission.get("mcp_auth_profiles") for permission in shown if isinstance(permission, dict)] == [
        {"tickets": "Writer"},
        None,
    ]


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_regenerated_key_keeps_its_grants_and_refuses_new_ones(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})

    with pytest.raises(ProxyException) as refused:
        await regenerate_key_fn(
            key=token,
            data=RegenerateKeyRequest.model_validate({"object_permission": {"mcp_auth_profiles": {}}}),
            user_api_key_dict=_ADMIN,
        )
    regenerated: Final = await regenerate_key_fn(key=token, data=None, user_api_key_dict=_ADMIN)

    assert refused.value.code == "400"
    assert regenerated.token_id is not None and regenerated.token_id != token
    assert _stored(proxy, regenerated.token_id) == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_project_assignment_locks_the_key_before_it_writes_the_permission(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ProjectTable" (project_id, created_by, updated_by) VALUES (%s, %s, %s)',
            ("project-a", "admin", "admin"),
        )
        permission_id = db.execute(
            'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)
        ).fetchone()
    assert permission_id is not None
    existing: Final = await _get_and_validate_existing_key(
        token=token, prisma_client=proxy_server.prisma_client, key_alias=None
    )

    with psycopg.connect(proxy) as key_holder:
        key_holder.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE', (token,))
        assignment = asyncio.create_task(
            _update_key_row_assigning_project(
                proxy_server.prisma_client,
                token,
                {"project_id": "project-a", "object_permission": {"mcp_servers": ["tickets", "wiki"]}},
                existing,
            )
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        with psycopg.connect(proxy) as probe:
            probe.execute("SET lock_timeout = '1s'")
            probe.execute(
                'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s FOR UPDATE NOWAIT',
                (permission_id[0],),
            )
            probe.rollback()
        key_holder.rollback()
    await assignment

    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets", "wiki"])


def _team_key(url: str, token_hash: str, team_servers: list[str], key_servers: list[str]) -> None:
    """A key in a fresh team, written straight to the database so no route narrows the key's own servers."""
    with psycopg.connect(url, autocommit=True) as db:
        for permission_id, servers in (
            ("update-team-permission", team_servers),
            ("update-key-permission", key_servers),
        ):
            db.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
                (permission_id, servers),
            )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
            ("update-team", "update-team-permission"),
        )
        db.execute(
            'INSERT INTO "LiteLLM_VerificationToken" (token, team_id, object_permission_id) VALUES (%s, %s, %s)',
            (token_hash, "update-team", "update-key-permission"),
        )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_that_does_not_resend_the_team_is_still_capped_by_the_keys_team(proxy: str) -> None:
    token: Final = "a" * 64
    _team_key(proxy, token, ["wiki"], ["tickets"])

    with pytest.raises(ProxyException) as refused:
        await _update(token, object_permission={"mcp_auth_profiles": {"tickets": "Reader"}})

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert _stored(proxy, token) == (None, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_update_evicts_the_cached_permission_its_grant_write_linked(proxy: str) -> None:
    created: Final = await generate_key_fn(GenerateKeyRequest(key_alias="bare"), _ADMIN, None)
    token: Final = created.token_id
    assert token is not None
    cache_key: Final = AuthObject.object_permission("linked-elsewhere")
    await proxy_server.user_api_key_cache.async_set_cache(cache_key, {"mcp_servers": ["stale"]})

    with psycopg.connect(proxy) as linker:
        linker.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE', (token,))
        update = asyncio.create_task(
            _update(token, object_permission={"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        linker.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
            ("linked-elsewhere", ["tickets"]),
        )
        linker.execute(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
            ("linked-elsewhere", token),
        )
        linker.commit()
    await update

    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
    assert await proxy_server.user_api_key_cache.async_get_cache(cache_key) is None


def _budget_id(url: str, token_hash: str) -> str:
    with psycopg.connect(url) as db:
        row = db.execute('SELECT budget_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (token_hash,)).fetchone()
    assert row is not None and isinstance(row[0], str)
    return row[0]


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_soft_budget_update_with_grants_takes_the_budget_lock_before_the_key_lock(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})
    await _update(token, soft_budget=1)
    budget_id: Final = _budget_id(proxy, token)

    with psycopg.connect(proxy) as budget_holder:
        budget_holder.execute('SELECT 1 FROM "LiteLLM_BudgetTable" WHERE budget_id = %s FOR UPDATE', (budget_id,))
        update = asyncio.create_task(
            _update(token, soft_budget=2, object_permission={"mcp_auth_profiles": {"tickets": "Writer"}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        with psycopg.connect(proxy) as probe:
            probe.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE NOWAIT', (token,))
            probe.rollback()
        budget_holder.rollback()
    await update

    assert _stored(proxy, token) == ({"tickets": "Writer"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_concurrent_soft_budget_updates_with_and_without_grants_both_commit(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})
    await _update(token, soft_budget=1)

    results: Final = await asyncio.gather(
        *(
            _update(token, soft_budget=float(round_), object_permission={"mcp_auth_profiles": {"tickets": "Writer"}})
            if round_ % 2
            else _update(token, soft_budget=float(round_), key_alias=f"round-{round_}")
            for round_ in range(6)
        ),
        return_exceptions=True,
    )

    assert [result for result in results if isinstance(result, BaseException)] == []
    assert _stored(proxy, token) == ({"tickets": "Writer"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_project_assignment_writes_grants_in_the_same_transaction(proxy: str) -> None:
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
            ("project-team-permission", ["tickets"]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
            ("project-team", "project-team-permission"),
        )
        db.execute(
            'INSERT INTO "LiteLLM_ProjectTable" (project_id, team_id, created_by, updated_by) VALUES (%s, %s, %s, %s) '
            "ON CONFLICT (project_id) DO UPDATE SET team_id = EXCLUDED.team_id",
            ("project-b", "project-team", "admin", "admin"),
        )
    token: Final = await _granted_key(proxy, {"tickets": "Reader"}, team_id="project-team")

    response: Final = await _update(
        token, project_id="project-b", object_permission={"mcp_auth_profiles": {"tickets": "Writer"}}
    )

    assert _stored(proxy, token) == ({"tickets": "Writer"}, ["tickets"])
    assert isinstance(response, dict)
    assert response["project_id"] == "project-b"
    assert response["object_permission"]["mcp_auth_profiles"] == {"tickets": "Writer"}


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_only_update_preserves_a_concurrent_permission_edit(proxy: str) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})
    with psycopg.connect(proxy) as db:
        row: Final = db.execute(
            'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)
        ).fetchone()
    assert row is not None and isinstance(row[0], str)
    permission_id: Final = row[0]

    with psycopg.connect(proxy, autocommit=False) as holder:
        holder.execute(
            'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s FOR UPDATE',
            (permission_id,),
        )
        pending: Final = asyncio.create_task(
            _update(token, object_permission={"mcp_auth_profiles": {"tickets": "Writer"}})
        )
        with psycopg.connect(proxy, autocommit=True) as probe:
            deadline: Final = asyncio.get_running_loop().time() + 10.0
            while asyncio.get_running_loop().time() < deadline:
                waiting = probe.execute(
                    "SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                    "AND query LIKE '%LiteLLM_ObjectPermissionTable%' AND query LIKE '%FOR UPDATE%'"
                ).fetchone()
                if waiting is not None:
                    break
                await asyncio.sleep(0.02)
            else:
                pytest.fail("grant-only update did not block on the object permission row lock")
        holder.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET vector_stores = %s WHERE object_permission_id = %s',
            (["docs"], permission_id),
        )
        holder.commit()
        await pending

    with psycopg.connect(proxy) as db:
        saved: Final = db.execute(
            'SELECT mcp_auth_profiles, vector_stores FROM "LiteLLM_ObjectPermissionTable" '
            "WHERE object_permission_id = %s",
            (permission_id,),
        ).fetchone()
    assert saved == ({"tickets": "Writer"}, ["docs"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_narrowing_a_key_permission_without_sending_grants_refuses_an_unreachable_stored_grant(
    proxy: str,
) -> None:
    token: Final = await _granted_key(proxy, {"tickets": "Reader"})

    with pytest.raises(ProxyException) as refused:
        await _update(token, object_permission={"mcp_servers": ["wiki"]})

    assert refused.value.code == "400"
    assert "cannot reach: 'tickets'" in refused.value.message
    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
