import json
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Final

import psycopg
import pytest
from fastapi import HTTPException
from pydantic import JsonValue

from litellm.proxy import proxy_server
from litellm.proxy._types import MCPEnvVar
from litellm.proxy.mcp_server.auth_profile_selection import ProfileUnavailable, resolve_usable_server
from litellm.proxy.mcp_server.catalog import _configuration_identity  # pyright: ignore[reportPrivateUsage]
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, MCPServerManager
from litellm.proxy.utils import PrismaClient
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.auth_profile_grants import ProfileGrants
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.integration._support.mcp_profile_database import (
    PROFILES,
    create_servers,
    drop_profile_column,
    loaded,
    profile_rows,
    server_request,
    store_profiles,
)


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
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("plain-a", **_ORDINARY[0]), server_request("plain-b"))
    drop_profile_column(profile_database_url)

    registry: Final = await loaded(MCPServerManager())

    assert sorted(registry) == ["plain-a", "plain-b"]
    assert all(not server.additional_auth and not server.auth_profiles_unreadable for server in registry.values())


@pytest.mark.asyncio
async def test_servers_with_saved_headers_and_env_load_as_they_do_without_the_column(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(
        profile_prisma,
        server_request("plain-a", **_ORDINARY[0]),
        server_request("plain-b", **_ORDINARY[1]),
        server_request("tickets"),
    )
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))

    with_column: Final = await loaded(MCPServerManager())
    drop_profile_column(profile_database_url)
    without_column: Final = await loaded(MCPServerManager())

    assert with_column["plain-a"].static_headers == {"X-Team": "red"}
    assert with_column["plain-a"].env == {"TOKEN": "env-secret"}
    for server_id in ("plain-a", "plain-b"):
        assert with_column[server_id].model_dump(mode="json") == without_column[server_id].model_dump(mode="json")
    assert with_column["tickets"].additional_auth is not None
    assert without_column["tickets"].additional_auth is None


@pytest.mark.asyncio
async def test_stored_profiles_are_decrypted_into_the_registry_and_granted_by_id(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    stored: Final = profile_rows("tickets", PROFILES)
    store_profiles(profile_database_url, "tickets", stored)

    registry: Final = await loaded(MCPServerManager())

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
    profile_prisma: PrismaClient, profile_database_url: str, stored: JsonValue
) -> None:
    await create_servers(profile_prisma, server_request("broken"), server_request("tickets"), server_request("plain-a"))
    store_profiles(profile_database_url, "broken", stored)
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))

    registry: Final = await loaded(MCPServerManager())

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
    profile_prisma: PrismaClient, profile_database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    monkeypatch.setenv("LITELLM_SALT_KEY", "a-different-salt-key")

    registry: Final = await loaded(MCPServerManager())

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
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    editor: Final = MCPServerManager()
    reader: Final = MCPServerManager()
    await loaded(editor)
    async with reader.catalog.operation() as before:
        original: Final = before.servers["tickets"]
    assert original.additional_auth is not None

    rotated: Final = (
        {**PROFILES[0], "authentication_token": "bots-token-rotated"},
        PROFILES[1],
    )
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", rotated))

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
    profile_prisma: PrismaClient,
) -> None:
    await create_servers(profile_prisma, server_request("plain-a"))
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


def _move_and_rotate(profile_database_url: str, url: str, token: str) -> Callable[[], None]:
    def edit() -> None:
        rotated: Final = profile_rows("tickets", ({**PROFILES[0], "authentication_token": token}, PROFILES[1]))
        with psycopg.connect(profile_database_url, autocommit=True) as db:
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
    profile_prisma: PrismaClient, profile_database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await create_servers(profile_prisma, server_request("tickets", url="http://127.0.0.1:9/old"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    edits: Final = iter((_move_and_rotate(profile_database_url, "http://127.0.0.1:9/new", "bots-new"),))
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=profile_prisma.db, writer_db=_EditedBetweenReads(profile_prisma.writer_db, edits)),
    )

    async with MCPServerManager().catalog.operation() as snapshot:
        server: Final = snapshot.servers["tickets"]

    assert _url_and_token(server) == ("http://127.0.0.1:9/new", "bots-new")
    assert not server.auth_profiles_unreadable


@pytest.mark.asyncio
async def test_a_server_still_edited_on_the_second_read_is_unusable_until_the_next_refresh(
    profile_prisma: PrismaClient, profile_database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await create_servers(profile_prisma, server_request("tickets", url="http://127.0.0.1:9/old"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    edits: Final = iter(
        (
            _move_and_rotate(profile_database_url, "http://127.0.0.1:9/first", "bots-first"),
            _move_and_rotate(profile_database_url, "http://127.0.0.1:9/second", "bots-second"),
        )
    )
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=profile_prisma.db, writer_db=_EditedBetweenReads(profile_prisma.writer_db, edits)),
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
