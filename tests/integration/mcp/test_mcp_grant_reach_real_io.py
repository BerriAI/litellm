import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Final

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.proxy.auth.auth_checks import get_key_object
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server import mcp_server_manager
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest_asyncio.fixture(loop_scope="module")
async def submitted_server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        monkeypatch.setenv("DATABASE_URL", url)
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env=dict(os.environ),
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url) as db:
            db.execute(
                """INSERT INTO "LiteLLM_MCPServerTable" (server_id, server_name, submitted_by, approval_status)
                   VALUES ('tickets', 'tickets', 'alice', 'active')"""
            )
            db.execute(
                """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers)
                   VALUES ('legacy', NULL), ('implicit', DEFAULT), ('explicit', ARRAY['tickets'])"""
            )
            db.execute(
                """INSERT INTO "LiteLLM_VerificationToken" (token, user_id, object_permission_id)
                   VALUES ('unlinked', 'alice', NULL), ('legacy', 'alice', 'legacy'),
                          ('implicit', 'alice', 'implicit'), ('explicit', 'alice', 'explicit')"""
            )
        async with connected_proxy_prisma(url) as client:
            monkeypatch.setattr(proxy_server, "prisma_client", client)
            manager: Final = mcp_server_manager.MCPServerManager()
            monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
            database: Final = await Database.open(client, url, None, writer_connections=2, reader_connections=0)
            try:
                await manager.reload_servers_from_database()
                yield client
            finally:
                await manager.invalidate_byom_submitted_servers_cache("alice")
                await database.aclose()


@pytest.mark.asyncio(loop_scope="module")
async def test_a_submission_only_widens_admission_before_the_key_has_a_permission(
    submitted_server: PrismaClient,
) -> None:
    manager: Final = mcp_server_manager.global_mcp_server_manager
    cache: Final = UserApiKeyCache()
    unlinked: Final = await get_key_object("unlinked", submitted_server, cache, check_db_only=True)
    assert unlinked.user_id == "alice"
    assert manager.get_mcp_server_by_id("tickets") is not None
    assert "tickets" in await manager.operator_open_server_ids(unlinked)
    assert "tickets" in await manager.get_allowed_mcp_servers(unlinked)

    for token, servers in (("legacy", []), ("implicit", []), ("explicit", ["tickets"])):
        key = await get_key_object(token, submitted_server, cache, check_db_only=True)
        permission = key.object_permission
        assert permission is not None
        assert permission.mcp_servers == servers
        allowed = await manager.get_allowed_mcp_servers(key)
        reach = await MCPRequestHandler.grant_reach(permission, user_id=key.user_id)
        assert ("tickets" in allowed) == ("tickets" in reach) == ("tickets" in servers)
