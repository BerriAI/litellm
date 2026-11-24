import json
import os
import sys
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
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
from litellm.proxy._types import MCPEnvVar, NewMCPServerRequest
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.auth_profile_selection import ProfileUnavailable, resolve_usable_server
from litellm.proxy.mcp_server.catalog import _configuration_identity  # pyright: ignore[reportPrivateUsage]
from litellm.proxy.mcp_server.db import create_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, MCPServerManager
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


def _profile_rows(server_id: str, submitted: Sequence[Mapping[str, object]]) -> object:
    rows: Final = encrypt_auth_profiles(server_id, tuple(submitted), None, signing_key=_SALT)
    assert isinstance(rows, tuple), rows
    return rows


def _store(database_url: str, server_id: str, stored: JsonValue) -> None:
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


def _granted(server_id: str, profile: str):  # noqa: ANN202  # the grant source protocol is a callable returning grants
    async def source(_caller: object) -> tuple[ProfileGrants, ...]:
        return ({server_id: profile},)

    return source


_ORDINARY: Final = (
    {
        "static_headers": {"X-Team": "red"},
        "env_vars": [MCPEnvVar(name="REGION", value="eu", scope="global")],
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

    bots, ops = registry["tickets"].additional_auth or ()
    assert bots.id == "bots" and isinstance(bots, StaticAuthProfile)
    assert bots.authentication_token is not None and bots.authentication_token.get_secret_value() == "bots-token"
    assert "bots-token" not in json.dumps(stored)
    selected: Final = await resolve_usable_server(registry["tickets"], None, _granted("tickets", "BOTS"))
    assert selected.authentication_token == "bots-token"
    assert selected.auth_profile_id == "bots"
    assert ops.id == "ops"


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
    bots, _ = refreshed.additional_auth or ()
    assert isinstance(bots, StaticAuthProfile) and bots.authentication_token is not None
    assert bots.authentication_token.get_secret_value() == "bots-token-rotated"
    assert _configuration_identity(refreshed) != _configuration_identity(original)
    assert after.identity != before.identity


def _yaml_servers(secret: str) -> dict[str, MCPServerConfig]:
    return {
        "tickets": {
            "server_id": "tickets-prod",
            "url": "http://127.0.0.1:9/tickets",
            "transport": MCPTransport.http,
            "additional_auth": [{"id": "bots", "auth_type": "bearer_token", "authentication_token": secret}],
        }
    }


@pytest.mark.asyncio
async def test_a_config_reload_refreshes_the_warm_catalog_while_the_database_revision_is_unchanged(
    prisma: PrismaClient,
) -> None:
    await _create(prisma, _server_request("plain-a"))
    manager: Final = MCPServerManager()
    async with manager.catalog.operation() as warm:
        assert sorted(warm.servers) == ["plain-a"]

    await manager.load_servers_from_config(_yaml_servers("first"))
    async with manager.catalog.operation() as declared:
        first: Final = (declared.servers["tickets-prod"].additional_auth or ())[0]

    await manager.load_servers_from_config(_yaml_servers("second"))
    async with manager.catalog.operation() as rotated:
        second: Final = (rotated.servers["tickets-prod"].additional_auth or ())[0]

    assert isinstance(first, StaticAuthProfile) and isinstance(second, StaticAuthProfile)
    assert first.authentication_token is not None and first.authentication_token.get_secret_value() == "first"
    assert second.authentication_token is not None and second.authentication_token.get_secret_value() == "second"
    assert sorted(rotated.servers) == ["plain-a", "tickets-prod"]


class _EditedBetweenReads:
    """The proxy's writer, where each read of the stored profile sets first commits the next queued edit."""

    def __init__(self, writer: object, edits: Iterator[Callable[[], None]]) -> None:
        self._writer = writer
        self._edits = edits

    def __getattr__(self, name: str) -> object:
        return getattr(self._writer, name)

    async def query_raw(self, query: str, *args: object) -> object:
        edit: Final = next(self._edits, None) if "additional_auth" in query else None
        if edit is not None:
            edit()
        return await getattr(self._writer, "query_raw")(query, *args)


def _move_and_rotate(database_url: str, url: str, token: str) -> Callable[[], None]:
    def edit() -> None:
        rotated: Final = _profile_rows("tickets", ({**_PROFILES[0], "authentication_token": token}, _PROFILES[1]))
        with psycopg.connect(database_url, autocommit=True) as db:
            db.execute(
                'UPDATE "LiteLLM_MCPServerTable" SET url = %s, additional_auth = %s::jsonb, '
                "updated_at = updated_at + interval '1 minute' WHERE server_id = %s",
                (url, json.dumps(rotated), "tickets"),
            )

    return edit


def _url_and_token(server: MCPServer) -> tuple[str | None, str | None]:
    bots: Final = next((profile for profile in server.additional_auth or () if profile.id == "bots"), None)
    assert bots is None or isinstance(bots, StaticAuthProfile)
    secret: Final = None if bots is None or bots.authentication_token is None else bots.authentication_token
    return server.url, None if secret is None else secret.get_secret_value()


@pytest.mark.asyncio
async def test_an_edit_between_the_row_and_profile_reads_is_read_again_instead_of_pairing_old_url_and_new_secret(
    prisma: PrismaClient, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _create(prisma, _server_request("tickets", url="http://127.0.0.1:9/old"))
    _store(database_url, "tickets", _profile_rows("tickets", _PROFILES))
    edits: Final = iter((_move_and_rotate(database_url, "http://127.0.0.1:9/new", "bots-new"),))
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=prisma.db, writer_db=_EditedBetweenReads(prisma.writer_db, edits)),
    )

    async with MCPServerManager().catalog.operation() as snapshot:
        server: Final = snapshot.servers["tickets"]

    assert _url_and_token(server) == ("http://127.0.0.1:9/new", "bots-new")
    assert not server.auth_profiles_unreadable


@pytest.mark.asyncio
async def test_a_server_still_edited_on_the_second_read_is_unusable_until_the_next_refresh(
    prisma: PrismaClient, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _create(prisma, _server_request("tickets", url="http://127.0.0.1:9/old"))
    _store(database_url, "tickets", _profile_rows("tickets", _PROFILES))
    edits: Final = iter(
        (
            _move_and_rotate(database_url, "http://127.0.0.1:9/first", "bots-first"),
            _move_and_rotate(database_url, "http://127.0.0.1:9/second", "bots-second"),
        )
    )
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=prisma.db, writer_db=_EditedBetweenReads(prisma.writer_db, edits)),
    )
    reader: Final = MCPServerManager()

    async with reader.catalog.operation() as torn:
        unusable: Final = torn.servers["tickets"]
    async with reader.catalog.operation() as healed:
        refreshed: Final = healed.servers["tickets"]

    assert unusable.auth_profiles_unreadable and unusable.additional_auth is None
    with pytest.raises(ProfileUnavailable):
        await resolve_usable_server(unusable, None, _granted("tickets", "bots"))
    assert _url_and_token(refreshed) == ("http://127.0.0.1:9/second", "bots-second")
    assert not refreshed.auth_profiles_unreadable
