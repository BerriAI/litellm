import json
import os
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
import pytest_asyncio
from litellm_enterprise.proxy.management_endpoints import key_management_endpoints as enterprise_key_management
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.management_endpoints.key_management_endpoints import (
    generate_key_fn,
    generate_service_account_key_fn,
)
from litellm.proxy.management_helpers import mcp_auth_profile_grant_writes
from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import CUSTOM_KEY_WRITER_GRANTS
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.repositories.mcp_auth_profile_grant_repository import GrantOwner, NewOwner, PermissionGrantWrite
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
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
            "mcp_auth_profiles names an MCP server that does not exist: 'ghost'.",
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
    from datetime import timedelta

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
