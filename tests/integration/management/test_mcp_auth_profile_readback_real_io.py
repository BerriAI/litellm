import json
import os
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Final

import psycopg
import pytest
import pytest_asyncio
from fastapi import Request
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.endpoints import get_agent_by_id
from litellm.proxy.management_endpoints.key_management_endpoints import info_key_fn, list_key_helper
from litellm.proxy.management_endpoints.team_endpoints import team_info
from litellm.proxy.utils import PrismaClient
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_GRANTS: Final = {"tickets": "Reader"}
_LOOP: Final = "module"


@pytest.fixture(scope="module")
def readback_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url, autocommit=True) as db:
            for permission_id, grants in (
                ("granted", json.dumps(_GRANTS)),
                ("emptied", json.dumps({})),
                ("unset", None),
                ("unreadable", json.dumps({"tickets": 7})),
            ):
                db.execute(
                    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
                    "VALUES (%s, %s, %s::jsonb)",
                    (permission_id, ["tickets"], grants),
                )
            for token, permission_id in (
                ("key-granted", "granted"),
                ("key-emptied", "emptied"),
                ("key-unset", "unset"),
                ("key-unreadable", "unreadable"),
                ("key-bare", None),
            ):
                db.execute(
                    'INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, object_permission_id) VALUES (%s, %s, %s)',
                    (token, token, permission_id),
                )
            for team_id, permission_id in (("team-granted", "granted"), ("team-emptied", "emptied")):
                db.execute(
                    'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
                    (team_id, permission_id),
                )
            for agent_id, permission_id in (("agent-granted", "granted"), ("agent-emptied", "emptied")):
                db.execute(
                    'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, '
                    "object_permission_id) VALUES (%s, %s, '{}', 'admin', 'admin', %s)",
                    (agent_id, agent_id, permission_id),
                )
        yield url


@pytest_asyncio.fixture(loop_scope=_LOOP)
async def proxy(readback_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    monkeypatch.setenv("DATABASE_URL", readback_database)
    async with connected_proxy_prisma(readback_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        yield client


def _permission(info: object) -> dict[str, object]:
    assert isinstance(info, dict)
    permission = info["object_permission"]
    assert isinstance(permission, dict)
    return permission


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("key-granted", _GRANTS),
        ("key-emptied", None),
        ("key-unset", None),
        ("key-unreadable", StoredProfileGrantError.UNREADABLE.value),
    ],
)
async def test_key_info_names_a_stored_grant_marks_an_unreadable_one_and_omits_an_empty_one(
    proxy: PrismaClient, key: str, expected: dict[str, str] | str | None
) -> None:
    response: Final = await info_key_fn(key=key, user_api_key_dict=_ADMIN)

    permission: Final = _permission(response["info"])
    assert permission.get("mcp_auth_profiles") == expected
    assert ("mcp_auth_profiles" in permission) == (expected is not None)
    assert permission["mcp_servers"] == ["tickets"]


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_key_info_without_a_permission_has_none_to_show(proxy: PrismaClient) -> None:
    response: Final = await info_key_fn(key="key-bare", user_api_key_dict=_ADMIN)

    assert response["info"].get("object_permission") is None


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_key_list_names_each_stored_grant_from_one_query(
    proxy: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant_reads: Final[list[str]] = []
    original: Final = proxy.db.query_raw

    async def counted(query: str, *args: object) -> object:
        if "mcp_auth_profiles" in query:
            grant_reads.append(query)
        return await original(query, *args)

    monkeypatch.setattr(proxy.db, "query_raw", counted, raising=False)
    page: Final = await list_key_helper(
        prisma_client=proxy,
        page=1,
        size=50,
        user_id=None,
        team_id=None,
        organization_id=None,
        key_alias=None,
        key_hash=None,
        return_full_object=True,
    )

    stored: Final = {
        key.key_alias: (key.object_permission.mcp_auth_profiles if key.object_permission is not None else None)
        for key in page["keys"]
        if not isinstance(key, str)
    }
    assert stored["key-granted"] == _GRANTS
    assert stored["key-unreadable"] == StoredProfileGrantError.UNREADABLE
    assert sorted(name for name, grants in stored.items() if grants) == ["key-granted", "key-unreadable"]
    assert len(grant_reads) == 1


def _request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/team/info", "headers": []})


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(("team_id", "expected"), [("team-granted", _GRANTS), ("team-emptied", None)])
async def test_team_info_names_a_stored_grant_and_omits_an_empty_one(
    proxy: PrismaClient, team_id: str, expected: dict[str, str] | None
) -> None:
    response: Final = await team_info(
        http_request=_request(), team_id=team_id, key_limit=None, include_members=False, user_api_key_dict=_ADMIN
    )

    stored: Final = response["team_info"].object_permission
    assert stored is not None
    permission: Final = stored.model_dump()
    assert permission.get("mcp_auth_profiles") == expected
    assert ("mcp_auth_profiles" in permission) == (expected is not None)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_agent_reads_name_a_stored_grant_and_omit_an_empty_one(proxy: PrismaClient) -> None:
    listed: Final = await AgentRegistry.get_all_agents_from_db(prisma_client=proxy)
    by_id: Final = {str(agent["agent_id"]): _permission(agent) for agent in listed}
    assert by_id["agent-granted"]["mcp_auth_profiles"] == _GRANTS
    assert "mcp_auth_profiles" not in by_id["agent-emptied"]

    single: Final = await get_agent_by_id(agent_id="agent-granted", request=_request(), user_api_key_dict=_ADMIN)
    assert single.object_permission is not None
    assert single.object_permission["mcp_auth_profiles"] == _GRANTS


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_key_list_expanded_with_users_names_each_stored_grant(proxy: PrismaClient) -> None:
    page: Final = await list_key_helper(
        prisma_client=proxy,
        page=1,
        size=50,
        user_id=None,
        team_id=None,
        organization_id=None,
        key_alias=None,
        key_hash=None,
        expand=["user"],
    )

    stored: Final = {
        key.key_alias: (key.object_permission.mcp_auth_profiles if key.object_permission is not None else None)
        for key in page["keys"]
        if not isinstance(key, str)
    }
    assert sorted(name for name, grants in stored.items() if grants) == ["key-granted", "key-unreadable"]
    assert stored["key-granted"] == _GRANTS
    assert stored["key-unreadable"] == StoredProfileGrantError.UNREADABLE
