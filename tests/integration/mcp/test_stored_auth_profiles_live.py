import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.agent_database import migrated_database
from integration._support.auth_profiles import (
    SIGNING_VALUE,
    assign_key_by_sql,
    bearer_profile,
    local_pod,
    store_profiles,
    stored_profiles,
    stored_server,
    until,
    write_additional_auth,
)
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.database import write_rows
from integration._support.database_relay import (
    database_relay,
    dropped_connection_relay,
    held_statement_relay,
    plaintext_database_url,
)
from integration._support.mcp import (
    McpCaller,
    McpPeer,
    call_tool,
    mcp_peer,
    register_mcp,
    tool_calls,
    tool_names,
)
from integration._support.oauth_server import oauth_server
from integration._support.process import CONFIGURATION, OwnedState, owned_proxy
from pydantic import TypeAdapter

from litellm.proxy.mcp_server.auth_profile_selection import (
    resolve_effective_server,
    select_auth_profile,
)
from litellm.proxy.mcp_server.db import get_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.auth_profile_grants import UnreadableGrants
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_DEFAULT: Final = b"Bearer default-bearer"


def _signing_value() -> str:
    return os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt")


@contextmanager
def _pod(gateway: Gateway, directory: Path) -> Iterator[Gateway]:
    with owned_proxy(gateway, directory, {}, state=OwnedState.SHARED_WITH_WORKER) as pod:
        yield pod


@pytest.fixture(scope="module")
def other_pod(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with gateway_from_environment() as shared, _pod(shared, tmp_path_factory.mktemp("other-pod")) as pod:
        yield pod


@dataclass(frozen=True, slots=True)
class Tickets:
    server: str
    alias: str
    peer: McpPeer

    def credential(self, pod: Gateway, key: str) -> tuple[int, bytes | None]:
        """The status of one call and the Authorization the upstream got, if it was reached."""
        self.peer.drain()
        response: Final = call_tool(pod, key, self.server, f"{self.alias}-add", {"a": 2, "b": 3})
        calls: Final = tool_calls(self.peer.drain())
        headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(calls[0]["headers"]) if calls else {}
        return response.status_code, headers.get(b"authorization")

    def settles(self, pods: Sequence[Gateway], key: str, expected: tuple[int, bytes | None]) -> None:
        for pod in pods:
            eventually(partial(self.credential, pod, key), lambda found: found == expected, seconds=45)


@contextmanager
def _tickets(scenario: Scenario) -> Iterator[Tickets]:
    with mcp_peer() as peer:
        alias: Final = "live" + uuid.uuid4().hex[:8]
        server: Final = register_mcp(
            scenario, peer, alias, auth_type="bearer_token", credentials={"auth_value": "default-bearer"}
        )
        yield Tickets(server, alias, peer)


def _assigned_key(scenario: Scenario, server: str, profile: str) -> str:
    key: Final = scenario.key(object_permission={"mcp_servers": [server]})
    assign_key_by_sql(key, server, profile)
    return key


def _bearer(token: str) -> tuple[int, bytes]:
    return 200, f"Bearer {token}".encode()


def test_every_pod_loads(gateway: Gateway, other_pod: Gateway, tmp_path: Path) -> None:
    with gateway.scenario() as scenario, _tickets(scenario) as tickets:
        store_profiles(tickets.server, (bearer_profile("build", "build-token"),), _signing_value())
        key: Final = _assigned_key(scenario, tickets.server, "build")

        tickets.settles((gateway, other_pod), key, _bearer("build-token"))
        with _pod(gateway, tmp_path / "cold") as cold:
            tickets.settles((cold,), key, _bearer("build-token"))
            assert tickets.credential(cold, key) == _bearer("build-token")


@pytest.fixture(scope="module")
def _migrated() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def private_database(_migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A database holding only this test's servers, for a registry loaded in this process."""
    monkeypatch.setenv("DATABASE_URL", _migrated)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", SIGNING_VALUE)
    return _migrated


def _picks(manager: MCPServerManager, server: str) -> str | None:
    """The token the registry entry would send for a caller assigned ``build``."""
    picked: Final = select_auth_profile(manager.registry[server], ({server: "build"},))
    if not isinstance(picked, StaticAuthProfile) or picked.authentication_token is None:
        return None
    return picked.authentication_token.get_secret_value()


@pytest.mark.asyncio
async def test_plain_servers(gateway: Gateway, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    with gateway.scenario() as scenario, _tickets(scenario) as tickets:
        key: Final = scenario.key(object_permission={"mcp_servers": [tickets.server]})
        discovery: Final = f"/.well-known/oauth-protected-resource/{tickets.alias}/mcp"
        before: Final = gateway.request("GET", discovery)

        assert "add" in tool_names(gateway, key, tickets.server)
        assert tickets.credential(gateway, key) == (200, _DEFAULT)
        edited: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": tickets.server, "description": "edited"})
        assert edited.status_code == 202, edited.text
        tickets.settles((gateway,), key, (200, _DEFAULT))

        after: Final = gateway.request("GET", discovery)
        assert (after.status_code, after.text) == (before.status_code, before.text)

    request.getfixturevalue("private_database")
    async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
        manager: Final = MCPServerManager()
        await manager.reload_servers_from_database()
        loaded: Final = manager.registry[server]
        await manager.reload_servers_from_database()
        assert manager.registry[server] is loaded


async def _unreadable_grants(caller: UserAPIKeyAuth | None) -> UnreadableGrants:
    return UnreadableGrants()


@pytest.mark.parametrize(("column", "refused"), (([], True), (None, False)), ids=("emptied", "never-had"))
@pytest.mark.asyncio
async def test_an_emptied_server_never_falls_back_on_an_unreadable_permission(
    private_database: str, monkeypatch: pytest.MonkeyPatch, column: list[str] | None, refused: bool
) -> None:
    async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
        if column is not None:
            write_additional_auth(server, json.dumps(column))
        manager: Final = MCPServerManager()
        await manager.reload_servers_from_database()
        resolved: Final = await resolve_effective_server(manager.registry[server], None, _unreadable_grants)
        assert isinstance(resolved, UnreadableGrants) is refused, resolved


@pytest.mark.parametrize("damage", ("one-secret", "whole-set"))
@pytest.mark.asyncio
async def test_unreadable_set(gateway: Gateway, other_pod: Gateway, damage: str) -> None:
    with gateway.scenario() as scenario, _tickets(scenario) as tickets:
        signing: Final = _signing_value()
        profiles: Final = (bearer_profile("good", "good-token"), bearer_profile("bad", "bad-token"))
        keys: Final = {name: _assigned_key(scenario, tickets.server, name) for name in ("good", "bad")}
        default: Final = scenario.key(object_permission={"mcp_servers": [tickets.server]})
        if damage == "one-secret":
            store_profiles(tickets.server, profiles, signing)
            broken = json.dumps(
                [bearer_profile("bad", "not-a-ciphertext")]
                + [row for row in _rows(tickets.server) if row["id"] == "good"]
            )
            write_additional_auth(tickets.server, broken)
            expected = {"good": _bearer("good-token"), "bad": (500, None)}
        else:
            write_additional_auth(tickets.server, '{"not": "a list"}')
            expected = {"good": (503, None), "bad": (503, None)}

        for name, key in keys.items():
            tickets.settles((gateway, other_pod), key, expected[name])
        tickets.settles((gateway, other_pod), default, (200, _DEFAULT))
        assert tickets.credential(other_pod, default) == (200, _DEFAULT)


def _rows(server: str) -> list[dict[str, str]]:
    return TypeAdapter(list[dict[str, str]]).validate_python(stored_profiles(server))


def _described_then_stdio(gateway: Gateway, scenario: Scenario, tickets: Tickets, other: Gateway) -> None:
    pods: Final = (gateway, other)
    store_profiles(tickets.server, (bearer_profile("build", "first-token"),), _signing_value())
    key: Final = _assigned_key(scenario, tickets.server, "build")
    tickets.settles(pods, key, _bearer("first-token"))

    described: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": tickets.server, "description": "edited"})
    assert described.status_code == 202, described.text
    tickets.settles(pods, key, _bearer("first-token"))

    moved: Final = gateway.request(
        "PUT",
        "/v1/mcp/server",
        {"server_id": tickets.server, "transport": "stdio", "command": "python3", "args": ["-V"]},
    )
    assert moved.status_code == 400, moved.text
    tickets.settles(pods, key, _bearer("first-token"))

    emptied: Final = gateway.request(
        "PUT",
        "/v1/mcp/server",
        {
            "server_id": tickets.server,
            "transport": "stdio",
            "command": "python3",
            "args": ["-V"],
            "additional_auth": [],
        },
    )
    assert emptied.status_code == 202, emptied.text
    tickets.settles(pods, key, (500, None))


def _client_registration(gateway: Gateway, tmp_path: Path) -> None:
    """A dynamic client registration rebuilds the server on the pod that handled it."""
    environment: Final = {"PROXY_BASE_URL": "http://gateway.invalid"}
    with mcp_peer() as peer, oauth_server() as issuer, gateway.scenario() as scenario:
        with owned_proxy(gateway, tmp_path, environment, state=OwnedState.SHARED_WITH_WORKER) as pod:
            alias: Final = "dcr" + uuid.uuid4().hex[:8]
            server: Final = register_mcp(
                scenario,
                peer,
                alias,
                auth_type="oauth2",
                oauth2_flow="authorization_code",
                issuer=issuer.issuer,
                authorization_url=issuer.issuer + "/authorize",
                token_url=issuer.issuer + "/token",
                registration_url=issuer.issuer + "/register",
            )
            tickets: Final = Tickets(server, alias, peer)
            store_profiles(server, (bearer_profile("build", "first-token"),), _signing_value())
            key: Final = _assigned_key(scenario, server, "build")
            tickets.settles((pod,), key, _bearer("first-token"))

            registered: Final = pod.client.post(
                f"/{alias}/register",
                json={"redirect_uris": ["http://127.0.0.1/callback"], "client_name": "integration"},
            )

            assert registered.status_code in (200, 201), registered.text
            assert "/register" in [request.target for request in issuer.drain()]
            assert tickets.credential(pod, key) == _bearer("first-token")


async def _put_between_reads(private: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An edit that lands while the reload is reading the accounts is picked up by the next reload."""
    with held_statement_relay(plaintext_database_url(private), b"additional_auth", armed=False) as (relay, url):
        monkeypatch.setenv("DATABASE_URL", url)
        async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
            manager: Final = MCPServerManager()
            monkeypatch.setenv("DATABASE_URL", private)
            store_profiles(server, (bearer_profile("build", "first-token"),), SIGNING_VALUE)
            relay.arm()
            loading: Final = asyncio.create_task(manager.reload_servers_from_database())
            held: Final = asyncio.create_task(asyncio.to_thread(relay.held.wait, 20))
            await asyncio.wait((loading, held), return_when=asyncio.FIRST_COMPLETED)
            assert relay.held.is_set(), "the reload never read the stored accounts"
            store_profiles(server, (bearer_profile("build", "second-token"),), SIGNING_VALUE)
            relay.release()
            await loading
            assert _picks(manager, server) is None, "the row read before the edit was paired with the new accounts"

            async def reread() -> str | None:
                await manager.reload_servers_from_database(skip_unchanged=True)
                return _picks(manager, server)

            await until(reread, "second-token", seconds=30)


async def _failed_read_after_loading(private: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rebuild that can't read the accounts keeps the loaded ones, and a later reload retries."""
    with database_relay(plaintext_database_url(private), b"additional_auth", outage_seconds=1) as (relay, url):
        async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
            manager: Final = MCPServerManager()
            store_profiles(server, (bearer_profile("build", "first-token"),), SIGNING_VALUE)
            await manager.reload_servers_from_database()
            record: Final = await get_mcp_server(pod.client, server)
            assert record is not None
            store_profiles(server, (bearer_profile("build", "second-token"),), SIGNING_VALUE)
            monkeypatch.setenv("DATABASE_URL", url)
            # A new connection, so the statement is sent in full again and the relay sees it
            async with local_pod(monkeypatch):
                monkeypatch.setenv("DATABASE_URL", private)
                relay.arm()
                await manager.update_server(record)
                assert relay.tripped.is_set(), "the rebuild never read the stored accounts"
                assert _picks(manager, server) == "first-token"

                async def reread() -> str | None:
                    with contextlib.suppress(Exception):  # the database is still refusing connections
                        await manager.reload_servers_from_database(skip_unchanged=True)
                    return _picks(manager, server)

                await until(reread, "second-token", seconds=30)


@pytest.mark.parametrize("moved", ("url", "token_url"))
@pytest.mark.asyncio
async def test_a_moved_server_drops_loaded_accounts_it_cannot_reread(
    private_database: str, monkeypatch: pytest.MonkeyPatch, moved: str
) -> None:
    """An old account's secret is never sent somewhere the new row points to."""
    with database_relay(plaintext_database_url(private_database), b"additional_auth", outage_seconds=1) as (relay, url):
        async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
            manager: Final = MCPServerManager()
            store_profiles(server, (bearer_profile("build", "first-token"),), SIGNING_VALUE)
            await manager.reload_servers_from_database()
            record: Final = await get_mcp_server(pod.client, server)
            assert record is not None
            monkeypatch.setenv("DATABASE_URL", url)
            async with local_pod(monkeypatch):
                monkeypatch.setenv("DATABASE_URL", private_database)
                relay.arm()
                await manager.update_server(record.model_copy(update={moved: "https://elsewhere.invalid/mcp"}))
                assert relay.tripped.is_set(), "the rebuild never read the stored accounts"
                entry: Final = manager.registry[server]
                assert entry.auth_profiles_unreadable and entry.additional_auth is None


@pytest.mark.asyncio
async def test_database_without_the_column(monkeypatch: pytest.MonkeyPatch) -> None:
    with migrated_database() as url:
        monkeypatch.setenv("DATABASE_URL", url)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        write_rows('ALTER TABLE "LiteLLM_MCPServerTable" DROP COLUMN additional_auth', ())
        async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
            manager: Final = MCPServerManager()
            await manager.reload_servers_from_database()
            loaded: Final = manager.registry[server]

            assert (loaded.additional_auth, loaded.auth_profiles_unreadable) == (None, False)


@pytest.mark.parametrize(
    "edit",
    (
        "put",
        "add",
        "client-registration",
        "equal-updated-at",
        "failed-re-read",
        "failed-read-after-loading",
        "between-reads",
    ),
)
@pytest.mark.asyncio
async def test_server_edits_keep_profiles(
    gateway: Gateway,
    other_pod: Gateway,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    edit: str,
) -> None:
    match edit:
        case "put":
            with gateway.scenario() as scenario, _tickets(scenario) as tickets:
                _described_then_stdio(gateway, scenario, tickets, other_pod)
        case "failed-read-after-loading":
            await _failed_read_after_loading(str(request.getfixturevalue("private_database")), monkeypatch)
        case "between-reads":
            private_url: Final = str(request.getfixturevalue("private_database"))
            await _put_between_reads(private_url, monkeypatch)
        case "client-registration":
            _client_registration(gateway, tmp_path)
        case "add" | "equal-updated-at":
            request.getfixturevalue("private_database")
            async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
                manager: Final = MCPServerManager()
                store_profiles(server, (bearer_profile("build", "first-token"),), SIGNING_VALUE)
                record: Final = await get_mcp_server(pod.client, server)
                assert record is not None
                await manager.add_server(record)
                assert _picks(manager, server) == "first-token"
                if edit == "equal-updated-at":
                    store_profiles(server, (bearer_profile("build", "second-token"),), SIGNING_VALUE, touch=False)
                await manager.reload_servers_from_database()
                assert _picks(manager, server) == ("second-token" if edit == "equal-updated-at" else "first-token")
        case "failed-re-read":
            private: Final = str(request.getfixturevalue("private_database"))
            with database_relay(plaintext_database_url(private), b"additional_auth", outage_seconds=1) as (
                relay,
                url,
            ):
                monkeypatch.setenv("DATABASE_URL", url)
                async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
                    manager_behind_relay: Final = MCPServerManager()
                    monkeypatch.setenv("DATABASE_URL", private)
                    store_profiles(server, (bearer_profile("build", "first-token"),), SIGNING_VALUE)
                    relay.arm()
                    with contextlib.suppress(Exception):  # the first read may fail the reload or only this server
                        await manager_behind_relay.reload_servers_from_database()
                    assert relay.tripped.is_set(), "the reload never read the stored profiles"

                    async def reread() -> str | None:
                        with contextlib.suppress(Exception):  # the database is still refusing connections
                            await manager_behind_relay.reload_servers_from_database(skip_unchanged=True)
                        return _picks(manager_behind_relay, server) if server in manager_behind_relay.registry else None

                    await until(reread, "first-token", seconds=30)


_ACCOUNT_READ: Final = b"to_jsonb(s) -> 'additional_auth'"
_UNSTORED_PERMISSION_AUTH: Final = """
import os

from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth


async def authenticate(request, api_key):
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role="proxy_admin")
    return UserAPIKeyAuth(
        api_key=api_key,
        user_id="reader",
        object_permission_id=api_key,
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id=api_key, mcp_servers=["{server}"]),
    )
"""


@contextmanager
def _pod_that_never_reads_accounts(
    gateway: Gateway, directory: Path, server: str, environment: Mapping[str, str]
) -> Iterator[Gateway]:
    """A proxy with custom auth whose database drops every read of the account column."""
    (directory / "unstored_auth.py").write_text(_UNSTORED_PERMISSION_AUTH.replace("{server}", server))
    defaults: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(defaults.read_text()))
    general: Final = CONFIGURATION.validate_python(settings["general_settings"])
    config: Final = directory / "config.yaml"
    config.write_text(
        yaml.safe_dump({**settings, "general_settings": {**general, "custom_auth": "unstored_auth.authenticate"}})
    )
    with dropped_connection_relay(plaintext_database_url(os.environ["DATABASE_URL"]), _ACCOUNT_READ) as (relay, url):
        relay.arm()
        with owned_proxy(
            gateway,
            directory,
            {"DATABASE_URL": url, **environment},
            config=config,
            remove_environment=("DATABASE_URL_READ_REPLICA",),
        ) as pod:
            assert relay.dropped.is_set(), "the pod never read the account column"
            yield pod


def _listed_and_called(pod: Gateway, tickets: Tickets) -> tuple[int, int]:
    key: Final = f"reader-{uuid.uuid4().hex}"
    listed: Final = McpCaller(pod, key, "rest").list_tools(tickets.server)
    called, _ = tickets.credential(pod, key)
    return listed.status, called


def test_an_unread_account_set_refuses_a_caller_whose_permission_is_not_stored(tmp_path: Path) -> None:
    with gateway_from_environment() as shared, shared.scenario() as scenario, _tickets(scenario) as tickets:
        with _pod_that_never_reads_accounts(shared, tmp_path, tickets.server, {}) as pod:
            assert _listed_and_called(pod, tickets) == (503, 503)
