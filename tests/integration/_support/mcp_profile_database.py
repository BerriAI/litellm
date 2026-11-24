import json
import os
import sys
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg import sql
from pydantic import JsonValue

from litellm.proxy import proxy_server
from litellm.proxy._types import NewMCPServerRequest
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.catalog import CatalogSnapshots
from litellm.proxy.mcp_server.db import create_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager, global_mcp_server_manager
from litellm.proxy.mcp_server.stored_auth_profiles import encrypt_auth_profiles
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.integration._support.database import scratch_database

SALT: Final = "hydration-real-io-salt"
PROFILES: Final = (
    {"id": "bots", "auth_type": "bearer_token", "authentication_token": "bots-token"},
    {
        "id": "ops",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "ops-client",
        "client_secret": "ops-secret",
        "token_url": "https://issuer.example/token",
    },
)


@pytest.fixture(scope="module")
def profile_migrated_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database("hydration") as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        yield url


@pytest.fixture
def profile_database_url(profile_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("LITELLM_SALT_KEY", SALT)
    clone: Final = f"hydration_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                sql.Identifier(clone), sql.Identifier(urlsplit(profile_migrated_database).path.lstrip("/"))
            )
        )
        try:
            url: Final = urlunsplit(urlsplit(profile_migrated_database)._replace(path=f"/{clone}"))
            monkeypatch.setenv("DATABASE_URL", url)
            yield url
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(clone)))


@pytest_asyncio.fixture(loop_scope="function")
async def profile_prisma(profile_database_url: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    client: Final = PrismaClient(database_url=profile_database_url, proxy_logging_obj=ProxyLogging(UserApiKeyCache()))
    await client.connect()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(global_mcp_server_manager, "registry", {})
    monkeypatch.setattr(global_mcp_server_manager, "catalog", CatalogSnapshots(global_mcp_server_manager))
    try:
        yield client
    finally:
        await client.db.disconnect(timeout=timedelta(seconds=2))


def server_request(server_id: str, **fields: object) -> NewMCPServerRequest:  # kwargs-ok: test helper
    return NewMCPServerRequest.model_validate(
        {
            "server_id": server_id,
            "server_name": server_id,
            "alias": server_id,
            "transport": MCPTransport.http,
            "url": f"http://127.0.0.1:9/{server_id}",
            "auth_type": MCPAuth.bearer_token,
            "credentials": {"auth_value": f"{server_id}-token"},
            "allow_all_keys": True,
            **fields,
        }
    )


async def create_servers(profile_prisma: PrismaClient, *requests: NewMCPServerRequest) -> None:
    for request in requests:
        await create_mcp_server(profile_prisma, request, "admin")


def profile_rows(server_id: str, submitted: Sequence[Mapping[str, object]]) -> object:
    rows: Final = encrypt_auth_profiles(server_id, tuple(submitted), None, signing_key=SALT)
    assert isinstance(rows, tuple), rows
    return rows


def store_profiles(profile_database_url: str, server_id: str, stored: JsonValue) -> None:
    with psycopg.connect(profile_database_url, autocommit=True) as db:
        db.execute(
            'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = %s::jsonb WHERE server_id = %s',
            (json.dumps(stored), server_id),
        )


def drop_profile_column(profile_database_url: str) -> None:
    with psycopg.connect(profile_database_url, autocommit=True) as db:
        db.execute('ALTER TABLE "LiteLLM_MCPServerTable" DROP COLUMN additional_auth')


async def loaded(manager: MCPServerManager) -> Mapping[str, MCPServer]:
    await manager.reload_servers_from_database()
    return dict(manager.registry)
