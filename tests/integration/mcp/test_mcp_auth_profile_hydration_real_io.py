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
from fastapi import HTTPException
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg import sql
from pydantic import JsonValue

from litellm.proxy import proxy_server
from litellm.proxy._types import MCPEnvVar, MCPEnvVarScope, NewMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.auth_profile_selection import GrantSource, ProfileUnavailable, resolve_usable_server
from litellm.proxy.mcp_server.db import create_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.stored_auth_profiles import encrypt_auth_profiles
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.auth_profile_grants import ProfileGrants
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.integration._support.database import scratch_database

_SALT: Final = "hydration-real-io-salt"
_PROFILES: Final = (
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
def migrated_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database("hydration") as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        yield url


@pytest.fixture
def database_url(migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("LITELLM_SALT_KEY", _SALT)
    clone: Final = f"hydration_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                sql.Identifier(clone), sql.Identifier(urlsplit(migrated_database).path.lstrip("/"))
            )
        )
        try:
            url: Final = urlunsplit(urlsplit(migrated_database)._replace(path=f"/{clone}"))
            monkeypatch.setenv("DATABASE_URL", url)
            yield url
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(clone)))


@pytest_asyncio.fixture(loop_scope="function")
async def prisma(database_url: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    client: Final = PrismaClient(database_url=database_url, proxy_logging_obj=ProxyLogging(UserApiKeyCache()))
    await client.connect()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    try:
        yield client
    finally:
        await client.db.disconnect(timeout=timedelta(seconds=2))


def _server_request(server_id: str, **fields: object) -> NewMCPServerRequest:  # kwargs-ok: test helper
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


async def _create(prisma: PrismaClient, *requests: NewMCPServerRequest) -> None:
    for request in requests:
        await create_mcp_server(prisma, request, "admin")


def _profile_rows(server_id: str, submitted: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, JsonValue], ...]:
    rows: Final = encrypt_auth_profiles(server_id, tuple(submitted), None, signing_key=_SALT)
    assert isinstance(rows, tuple), rows
    return rows


def _store(database_url: str, server_id: str, stored: object) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute(
            'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = %s::jsonb WHERE server_id = %s',
            (json.dumps(stored), server_id),
        )


def _drop_profile_column(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute('ALTER TABLE "LiteLLM_MCPServerTable" DROP COLUMN additional_auth')


async def _loaded(manager: MCPServerManager) -> Mapping[str, MCPServer]:
    await manager.reload_servers_from_database()
    return dict(manager.registry)


def _granted(server_id: str, profile: str) -> GrantSource:
    async def source(caller: UserAPIKeyAuth | None) -> tuple[ProfileGrants, ...]:
        return ({server_id: profile},)

    return source


_ORDINARY: Final = (
    {
        "static_headers": {"X-Team": "red"},
        "env_vars": [MCPEnvVar(name="REGION", value="eu", scope=MCPEnvVarScope.global_)],
        "env": {"TOKEN": "env-secret"},
    },
    {"static_headers": {"X-Other": "blue"}},
)


@pytest.mark.asyncio
async def test_a_database_without_the_profile_column_loads_every_server(
    prisma: PrismaClient, database_url: str
) -> None:
    await _create(prisma, _server_request("plain-a", **_ORDINARY[0]), _server_request("plain-b"))
    _drop_profile_column(database_url)

    registry: Final = await _loaded(MCPServerManager())

    assert sorted(registry) == ["plain-a", "plain-b"]
    assert all(not server.additional_auth and not server.auth_profiles_unreadable for server in registry.values())


@pytest.mark.asyncio
async def test_servers_with_saved_headers_and_env_load_as_they_do_without_the_column(
    prisma: PrismaClient, database_url: str
) -> None:
    await _create(
        prisma,
        _server_request("plain-a", **_ORDINARY[0]),
        _server_request("plain-b", **_ORDINARY[1]),
        _server_request("tickets"),
    )
    _store(database_url, "tickets", _profile_rows("tickets", _PROFILES))

    with_column: Final = await _loaded(MCPServerManager())
    _drop_profile_column(database_url)
    without_column: Final = await _loaded(MCPServerManager())

    assert with_column["plain-a"].static_headers == {"X-Team": "red"}
    assert with_column["plain-a"].env == {"TOKEN": "env-secret"}
    for server_id in ("plain-a", "plain-b"):
        assert with_column[server_id].model_dump(mode="json") == without_column[server_id].model_dump(mode="json")
    assert with_column["tickets"].additional_auth is not None
    assert without_column["tickets"].additional_auth is None


@pytest.mark.asyncio
async def test_stored_profiles_are_decrypted_into_the_registry_and_granted_by_id(
    prisma: PrismaClient, database_url: str
) -> None:
    await _create(prisma, _server_request("tickets"))
    stored: Final = _profile_rows("tickets", _PROFILES)
    _store(database_url, "tickets", stored)

    registry: Final = await _loaded(MCPServerManager())

    profiles: Final = registry["tickets"].additional_auth
    assert profiles is not None and len(profiles) == 2
    bots, ops = profiles
    assert bots.id == "bots" and isinstance(bots, StaticAuthProfile)
    assert bots.authentication_token is not None and bots.authentication_token.get_secret_value() == "bots-token"
    assert "bots-token" not in json.dumps(stored)
    selected: Final = await resolve_usable_server(registry["tickets"], None, _granted("tickets", "BOTS"))
    assert selected.authentication_token == "bots-token"
    assert selected.auth_profile_id == "bots"
    assert ops.id == "ops"


@pytest.mark.asyncio
async def test_only_runtime_approval_states_load_profiles(prisma: PrismaClient, database_url: str) -> None:
    states: Final = ("active", "approved", "legacy", "pending", "rejected")
    await _create(prisma, *(_server_request(state) for state in states))
    for state in states:
        _store(database_url, state, _profile_rows(state, _PROFILES))
    with psycopg.connect(database_url) as connection:
        connection.execute('UPDATE "LiteLLM_MCPServerTable" SET approval_status = NULLIF(server_id, %s)', ("legacy",))

    registry: Final = await _loaded(MCPServerManager())

    assert {key: len(server.additional_auth or ()) for key, server in registry.items()} == {
        "active": 2,
        "approved": 2,
        "legacy": 2,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [None, []], ids=["null", "empty"])
async def test_empty_profile_set_keeps_default_credentials_but_refuses_a_named_grant(
    prisma: PrismaClient, database_url: str, stored: JsonValue
) -> None:
    await _create(prisma, _server_request("plain-a"))
    _store(database_url, "plain-a", stored)
    server: Final = (await _loaded(MCPServerManager()))["plain-a"]

    assert server.additional_auth is None
    assert not server.auth_profiles_unreadable
    assert await resolve_usable_server(server, None) is server
    assert await resolve_usable_server(server, None, _granted("plain-a", "default")) is server
    with pytest.raises(ProfileUnavailable) as refused:
        await resolve_usable_server(server, None, _granted("plain-a", "Reader"))
    assert refused.value.status_code == 500
    assert refused.value.detail == "the auth profile 'Reader' granted for MCP server 'plain-a' does not exist"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        {"not": "a list"},
        [{"id": "bots", "auth_type": "bearer_token"}, {"id": "BOTS", "auth_type": "bearer_token"}],
        [{"id": "bots", "auth_type": "no-such-type"}],
        "[]",
    ],
    ids=["not-a-list", "duplicate-id", "unknown-auth-type", "json-string"],
)
async def test_one_unreadable_profile_set_marks_only_its_server(
    prisma: PrismaClient, database_url: str, stored: JsonValue
) -> None:
    await _create(prisma, _server_request("broken"), _server_request("tickets"), _server_request("plain-a"))
    _store(database_url, "broken", stored)
    _store(database_url, "tickets", _profile_rows("tickets", _PROFILES))

    registry: Final = await _loaded(MCPServerManager())

    assert sorted(registry) == ["broken", "plain-a", "tickets"]
    assert registry["broken"].auth_profiles_unreadable and not registry["broken"].additional_auth
    assert not registry["tickets"].auth_profiles_unreadable and len(registry["tickets"].additional_auth or ()) == 2
    assert not registry["plain-a"].auth_profiles_unreadable and not registry["plain-a"].additional_auth
    with pytest.raises(ProfileUnavailable) as refused:
        await resolve_usable_server(registry["broken"], None, _granted("broken", "bots"))
    assert refused.value.status_code == 503
    assert (await resolve_usable_server(registry["broken"], None, _granted("broken", "default"))).server_id == "broken"
    assert (await resolve_usable_server(registry["plain-a"], None, _granted("plain-a", "default"))).server_id == (
        "plain-a"
    )


@pytest.mark.asyncio
async def test_a_secret_that_cannot_be_decrypted_answers_its_grant_with_503(
    prisma: PrismaClient, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _create(prisma, _server_request("tickets"))
    _store(database_url, "tickets", _profile_rows("tickets", _PROFILES))
    monkeypatch.setenv("LITELLM_SALT_KEY", "a-different-salt-key")

    registry: Final = await _loaded(MCPServerManager())

    assert registry["tickets"].auth_profiles_unreadable and not registry["tickets"].additional_auth
    for profile in ("bots", "ops"):
        with pytest.raises(HTTPException) as refused:
            await resolve_usable_server(registry["tickets"], None, _granted("tickets", profile))
        assert refused.value.status_code == 503
    assert (await resolve_usable_server(registry["tickets"], None, _granted("tickets", "default"))).server_id == (
        "tickets"
    )


@pytest.mark.asyncio
async def test_a_profile_rotation_on_one_worker_reaches_the_other_through_the_catalog_revision(
    prisma: PrismaClient, database_url: str
) -> None:
    await _create(prisma, _server_request("tickets"))
    _store(database_url, "tickets", _profile_rows("tickets", _PROFILES))
    editor: Final = MCPServerManager()
    reader: Final = MCPServerManager()
    await _loaded(editor)
    async with reader.catalog.operation() as before:
        original: Final = before.servers["tickets"]
    assert original.additional_auth is not None

    rotated: Final = (
        {**_PROFILES[0], "authentication_token": "bots-token-rotated"},
        _PROFILES[1],
    )
    _store(database_url, "tickets", _profile_rows("tickets", rotated))

    async with reader.catalog.operation() as after:
        refreshed: Final = after.servers["tickets"]
    profiles: Final = refreshed.additional_auth
    assert profiles is not None and len(profiles) == 2
    bots, _ = profiles
    assert isinstance(bots, StaticAuthProfile) and bots.authentication_token is not None
    assert bots.authentication_token.get_secret_value() == "bots-token-rotated"
    assert after.identity != before.identity
