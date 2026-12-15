import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.mcp import McpPeer, paginated_mcp_peer, tool_calls
from integration._support.process import owned_proxy
from mcp import ClientSession, MCPError
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    DiscoverResult,
    PaginatedRequestParams,
    TextContent,
)

from litellm.mcp_client.client import MCPClient
from litellm.types.mcp import MCPTransport

MASTER_KEY: Final = "pagination-master-stub"


@asynccontextmanager
async def catalog_session(
    gateway: Gateway, protocol: str = "2025-11-25", path: str = "/mcp/"
) -> AsyncIterator[ClientSession]:
    async with httpx.AsyncClient(headers={"Authorization": "Bearer " + gateway.key}) as client:
        async with streamable_http_client(
            str(gateway.client.base_url).rstrip("/") + path, http_client=client
        ) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                if protocol == "2026-07-28":
                    session.adopt(DiscoverResult.model_validate(await session.send_discover(protocol)))
                else:
                    await session.initialize()
                yield session


def config_file(
    directory: Path, upstream: str | Mapping[str, str], protocol: str | None = None, *, advertise_modern: bool = False
) -> Path:
    servers: Final = {"pages": upstream} if isinstance(upstream, str) else upstream
    modern: Final = advertise_modern or protocol == "2026-07-28"
    config = directory / "proxy.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "mcp_servers": {
                    name: {"url": url, "transport": "http", **({"protocol_version": protocol} if protocol else {})}
                    for name, url in servers.items()
                },
                "general_settings": {
                    "master_key": MASTER_KEY,
                    "store_model_in_db": False,
                    **({"mcp_advertised_versions": ["2025-11-25", "2026-07-28"]} if modern else {}),
                },
            }
        )
    )
    return config


def wait_for_startup_mapping_sessions(peer: McpPeer, worker_count: int) -> None:
    def events() -> Iterator[dict[str, object]]:
        yield from peer.drain()
        while True:
            yield peer.calls.get(timeout=30)

    completed: Final = (event for event in events() if event.get("method") == "DELETE")
    for _ in range(worker_count):
        next(completed)


REMOVE_DATABASE = ("DATABASE_URL", "DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH")


@pytest.mark.parametrize("protocol", ["2025-11-25", "2026-07-28"])
def test_catalog_pages_are_portable_repeatable_and_complete(tmp_path: Path, protocol: str) -> None:
    async def exercise(first_replica, second_replica):
        for method, field in (
            ("list_tools", "tools"),
            ("list_prompts", "prompts"),
            ("list_resources", "resources"),
            ("list_resource_templates", "resource_templates"),
        ):
            async with catalog_session(first_replica, protocol) as first_session:
                first = await getattr(first_session, method)()
            assert first.next_cursor
            async with catalog_session(second_replica, protocol) as second_session:
                second = await getattr(second_session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                replay = await getattr(second_session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert getattr(second, field) == getattr(replay, field)
                assert second.next_cursor
                third = await getattr(second_session, method)(params=PaginatedRequestParams(cursor=second.next_cursor))
            names = [item.name for page in (first, second, third) for item in getattr(page, field)]
            assert len(names) == len(set(names)) == 3
            assert third.next_cursor is None
        async with catalog_session(second_replica, protocol) as session:
            called = await session.call_tool("pages-add2", {"a": 3, "b": 4})
            assert not called.is_error
            assert called.content[0].text == "7"

    with paginated_mcp_peer() as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url, protocol)
        options = dict(config=config, database_setup=(), remove_environment=REMOVE_DATABASE)
        environment = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "shared-pagination-test",
        }
        with (
            owned_proxy(seed, tmp_path / "a", environment, **options) as a,
            owned_proxy(seed, tmp_path / "b", environment, **options) as b,
        ):
            asyncio.run(exercise(a, b))


@pytest.mark.parametrize("page_size", [1, 3])
def test_no_salt_preserves_complete_lists_and_calls_but_rejects_continuations(tmp_path: Path, page_size: int) -> None:
    async def exercise(gateway):
        async with catalog_session(gateway) as session:
            for method, field in (
                ("list_tools", "tools"),
                ("list_prompts", "prompts"),
                ("list_resources", "resources"),
                ("list_resource_templates", "resource_templates"),
            ):
                if page_size == 1:
                    with pytest.raises(MCPError, match="LITELLM_SALT_KEY"):
                        await getattr(session, method)()
                else:
                    result = await getattr(session, method)()
                    assert len(getattr(result, field)) == 3
                    assert result.next_cursor is None
            called = await session.send_request(
                CallToolRequest(params=CallToolRequestParams(name="pages-add2", arguments={"a": 3, "b": 4})),
                CallToolResult,
            )
            assert not called.is_error
            assert called.content[0].text == "7"
            if page_size == 3:
                bare = await session.send_request(
                    CallToolRequest(params=CallToolRequestParams(name="add2", arguments={"a": 3, "b": 4})),
                    CallToolResult,
                )
                assert not bare.is_error
                assert bare.content[0].text == "7"

    with paginated_mcp_peer(page_size=page_size) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url)
        environment = {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true", "LITELLM_SALT_KEY": ""}
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))


@pytest.mark.parametrize("grant", ["direct", "access_group"])
@pytest.mark.parametrize("protocol", ["2025-11-25", "2026-07-28"])
def test_continuations_reauthorize_and_reject_registry_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grant: str, protocol: str
) -> None:
    import os
    import subprocess
    import sys

    from integration._support.database import scratch_database
    from integration._support.mcp import register_mcp

    assert os.environ.get("DATABASE_URL"), "This integration case requires disposable-database access"

    async def exercise(a, b, peer, identity, owner, stranger, policy, spare):
        owner_a = Gateway(a.client, owner, peer.url)
        owner_b = Gateway(b.client, owner, peer.url)
        stranger_b = Gateway(b.client, stranger, peer.url)
        first_pages = {}
        for method in ("list_tools", "list_prompts", "list_resources", "list_resource_templates"):
            async with catalog_session(owner_a, protocol) as session:
                first_pages[method] = await getattr(session, method)()
                assert first_pages[method].next_cursor
            async with catalog_session(owner_b, protocol) as session:
                continued = await getattr(session, method)(
                    params=PaginatedRequestParams(cursor=first_pages[method].next_cursor)
                )
                assert continued.next_cursor
            async with catalog_session(stranger_b, protocol) as session:
                peer.drain()
                with pytest.raises(MCPError, match="fresh listing"):
                    await getattr(session, method)(
                        params=PaginatedRequestParams(cursor=first_pages[method].next_cursor)
                    )
                assert not any(call["body"].get("method", "").endswith("/list") for call in peer.drain())

        a.post(
            "/key/update",
            {
                "key": owner,
                **(
                    {"access_group_ids": [], "object_permission": {"mcp_servers": [spare]}}
                    if grant == "access_group"
                    else {"object_permission": {"mcp_servers": [spare]}}
                ),
            },
        )
        for method, first in first_pages.items():
            async with catalog_session(owner_b, protocol) as session:
                peer.drain()
                with pytest.raises(MCPError, match="fresh listing"):
                    await getattr(session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert not any(call["body"].get("method", "").endswith("/list") for call in peer.drain())
        a.post("/key/update", {"key": owner, "object_permission": {"mcp_servers": []}, **policy})
        changed = a.request("PUT", "/v1/mcp/server", {"server_id": identity, "description": "new catalog generation"})
        assert changed.status_code == 202, changed.text
        for method, first in first_pages.items():
            async with catalog_session(owner_b, protocol) as session:
                peer.drain()
                with pytest.raises(MCPError, match="fresh listing"):
                    await getattr(session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert not any(call["body"].get("method", "").endswith("/list") for call in peer.drain())
                fresh = await getattr(session, method)()
                assert fresh.next_cursor

    with scratch_database() as database_url:
        monkeypatch.setenv("DATABASE_URL", database_url)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "prisma",
                "db",
                "push",
                "--schema",
                "litellm/proxy/schema.prisma",
                "--skip-generate",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with paginated_mcp_peer() as peer, paginated_mcp_peer() as spare_peer, httpx.Client() as client:
            seed: Final = Gateway(client, MASTER_KEY, peer.url)
            config = tmp_path / "database-proxy.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "model_list": [],
                        "general_settings": {
                            "master_key": seed.key,
                            "store_model_in_db": True,
                            "mcp_advertised_versions": ["2025-11-25", "2026-07-28"],
                        },
                    }
                )
            )
            environment = {
                "DATABASE_URL": database_url,
                "DISABLE_SCHEMA_UPDATE": "true",
                "LITELLM_SALT_KEY": "shared-pagination-test",
            }
            options = dict(
                config=config,
                database_setup=(),
                remove_environment=("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
            )
            with (
                owned_proxy(seed, tmp_path / "a", environment, **options) as a,
                owned_proxy(seed, tmp_path / "b", environment, **options) as b,
                a.scenario() as scenario,
            ):
                identity = register_mcp(scenario, peer, "pages", protocol_version=protocol)
                spare: Final = register_mcp(scenario, spare_peer, "spare", protocol_version=protocol)
                group = a.request(
                    "POST",
                    "/v1/access_group",
                    {
                        "access_group_name": "pagination-grant",
                        "access_mcp_server_ids": [identity],
                    },
                )
                assert group.status_code == 201, group.text
                policy = (
                    {"access_group_ids": [group.json()["access_group_id"]]}
                    if grant == "access_group"
                    else {"object_permission": {"mcp_servers": [identity]}}
                )
                owner = scenario.key(**policy)
                stranger = scenario.key(object_permission={"mcp_servers": [identity]})
                assert owner != stranger
                asyncio.run(exercise(a, b, peer, identity, owner, stranger, policy, spare))


@pytest.mark.parametrize("changed", ["key", "snapshot"])
def test_cursor_rejects_changed_replica_configuration_before_dispatch(tmp_path: Path, changed: str) -> None:
    async def exercise(a, b, peer):
        for method in ("list_tools", "list_prompts", "list_resources", "list_resource_templates"):
            async with catalog_session(a) as session:
                first = await getattr(session, method)()
                assert first.next_cursor
            async with catalog_session(b) as session:
                peer.drain()
                with pytest.raises(MCPError, match="fresh listing"):
                    await getattr(session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert not any(call["body"].get("method", "").endswith("/list") for call in peer.drain())
                fresh = await getattr(session, method)()
                assert fresh.next_cursor

    with paginated_mcp_peer() as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url)
        second_config = tmp_path / "second-proxy.yaml"
        second_values = yaml.safe_load(config.read_text())
        if changed == "snapshot":
            second_values["mcp_servers"]["pages"]["description"] = "changed registry definition"
        second_config.write_text(yaml.safe_dump(second_values))
        environment = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "original-key",
        }
        second_environment = {**environment, "LITELLM_SALT_KEY": "rotated-key" if changed == "key" else "original-key"}
        options = dict(database_setup=(), remove_environment=REMOVE_DATABASE)
        with (
            owned_proxy(seed, tmp_path / "a", environment, config=config, **options) as a,
            owned_proxy(seed, tmp_path / "b", second_environment, config=second_config, **options) as b,
        ):
            asyncio.run(exercise(a, b, peer))


def test_pages_preserve_supported_protocol_versions(tmp_path: Path) -> None:
    from mcp.types import ListPromptsRequest, ListResourcesRequest, ListResourceTemplatesRequest, ListToolsRequest
    from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

    async def exercise(gateway):
        for revision in HANDSHAKE_PROTOCOL_VERSIONS:
            client = MCPClient(
                server_url=str(gateway.client.base_url).rstrip("/") + "/mcp",
                transport_type=MCPTransport.http,
                protocol_version=revision,
                extra_headers={"Authorization": "Bearer " + gateway.key},
                timeout=15,
            )
            for request, field in (
                (ListToolsRequest, "tools"),
                (ListPromptsRequest, "prompts"),
                (ListResourcesRequest, "resources"),
                (ListResourceTemplatesRequest, "resource_templates"),
            ):
                first = await client.list_page(request())
                assert first.next_cursor, revision
                second = await client.list_page(request(params=PaginatedRequestParams(cursor=first.next_cursor)))
                assert second.next_cursor, revision
                third = await client.list_page(request(params=PaginatedRequestParams(cursor=second.next_cursor)))
                assert third.next_cursor is None, revision
                names = [item.name for page in (first, second, third) for item in getattr(page, field)]
                assert len(names) == len(set(names)) == 3, revision

    with paginated_mcp_peer() as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url)
        environment = {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true", "LITELLM_SALT_KEY": "shared-key"}
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))


def test_incomplete_discovery_never_establishes_a_bare_tool_route(tmp_path: Path) -> None:
    from integration._support.mcp import tool_calls

    async def exercise(gateway, peer):
        async with catalog_session(gateway) as session:
            first = await session.list_tools()
            assert [tool.name for tool in first.tools] == ["pages-add0"]
            assert first.next_cursor
            with pytest.raises(MCPError, match="repeated"):
                await session.list_tools(params=PaginatedRequestParams(cursor=first.next_cursor))
            peer.drain()
            result = await session.send_request(
                CallToolRequest(params=CallToolRequestParams(name="add0", arguments={"a": 3, "b": 4})),
                CallToolResult,
            )
            assert result.is_error
            assert tool_calls(peer.drain()) == ()
            prefixed = await session.send_request(
                CallToolRequest(params=CallToolRequestParams(name="pages-add0", arguments={"a": 3, "b": 4})),
                CallToolResult,
            )
            assert not prefixed.is_error
            assert prefixed.content[0].text == "7"
            assert len(tool_calls(peer.drain())) == 1

    with paginated_mcp_peer(repeat_cursor=True) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url)
        environment = {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true", "LITELLM_SALT_KEY": "shared-key"}
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway, peer))


def test_partial_catalog_keeps_sanitized_failure_metadata_on_following_pages(tmp_path: Path) -> None:
    async def exercise(gateway):
        for method, field in (
            ("list_tools", "tools"),
            ("list_prompts", "prompts"),
            ("list_resources", "resources"),
            ("list_resource_templates", "resource_templates"),
        ):
            async with catalog_session(gateway) as session:
                first = await getattr(session, method)()
                assert first.next_cursor
                assert len(getattr(first, field)) == 1
                fault = first.meta["litellm.ai/server_outcomes"]["broken"]
                assert fault["status"] != "ok"
                assert "tag" not in fault
                assert "untrusted upstream message" not in first.model_dump_json()
                second = await getattr(session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert len(getattr(second, field)) == 1
                assert second.meta["litellm.ai/server_outcomes"]["broken"] == fault

    with paginated_mcp_peer() as healthy, paginated_mcp_peer(fail_listing=True) as broken, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, healthy.url)
        config = config_file(tmp_path, healthy.url)
        values = yaml.safe_load(config.read_text())
        values["mcp_servers"]["broken"] = {"url": broken.url, "transport": "http"}
        config.write_text(yaml.safe_dump(values))
        environment = {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true", "LITELLM_SALT_KEY": "shared-key"}
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))


def test_failed_upstream_continuation_requires_restart_for_every_catalog(tmp_path: Path) -> None:
    async def exercise(gateway):
        async with catalog_session(gateway) as session:
            for method in ("list_tools", "list_prompts", "list_resources", "list_resource_templates"):
                first = await getattr(session, method)()
                assert first.next_cursor
                with pytest.raises(MCPError, match="fresh listing") as caught:
                    await getattr(session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert "untrusted upstream message" not in str(caught.value)

    with paginated_mcp_peer(fail_continuation=True) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url)
        environment = {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true", "LITELLM_SALT_KEY": "shared-key"}
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))


@pytest.mark.parametrize("foreign", [{"foreign": {"status": "error", "message": "foreign outcome"}}, "malformed"])
def test_optional_catalog_ignores_upstream_gateway_outcomes(
    tmp_path: Path, foreign: Mapping[str, object] | str
) -> None:
    from litellm.proxy.mcp_server.faults.list_outcomes import SERVER_OUTCOMES_META_KEY

    async def exercise(gateway):
        async with catalog_session(gateway) as session:
            for method, field in (
                ("list_prompts", "prompts"),
                ("list_resources", "resources"),
                ("list_resource_templates", "resource_templates"),
            ):
                first = await getattr(session, method)()
                assert len(getattr(first, field)) == 1
                assert first.next_cursor
                second = await getattr(session, method)(params=PaginatedRequestParams(cursor=first.next_cursor))
                assert len(getattr(second, field)) == 1
                assert "foreign" not in (second.meta or {}).get(SERVER_OUTCOMES_META_KEY, {})

    with paginated_mcp_peer(metadata={SERVER_OUTCOMES_META_KEY: foreign}) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config = config_file(tmp_path, peer.url)
        environment = {"STORE_MODEL_IN_DB": "False", "DISABLE_SCHEMA_UPDATE": "true", "LITELLM_SALT_KEY": "shared-key"}
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))


def test_complete_initial_page_keeps_bare_routes_with_a_cached_database_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess
    import sys

    from integration._support.database import read_rows, scratch_database, write_rows
    from integration._support.mcp import register_mcp, tool_calls

    assert os.environ.get("DATABASE_URL"), "This integration case requires disposable-database access"

    async def exercise(gateway, first, second):
        async with catalog_session(gateway) as session:
            listing = await session.list_tools()
            assert len(listing.tools) == 3 and listing.next_cursor is None
            first.drain()
            second.drain()
            called = await session.send_request(
                CallToolRequest(params=CallToolRequestParams(name="add2", arguments={"a": 3, "b": 4})),
                CallToolResult,
            )
            assert not called.is_error
            assert called.content[0].text == "7"
            assert tool_calls(first.drain()) == ()
            assert len(tool_calls(second.drain())) == 1

    with scratch_database() as database_url:
        monkeypatch.setenv("DATABASE_URL", database_url)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "prisma",
                "db",
                "push",
                "--schema",
                "litellm/proxy/schema.prisma",
                "--skip-generate",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "prisma",
                "db",
                "execute",
                "--schema",
                "litellm/proxy/schema.prisma",
                "--file",
                "litellm/proxy-extras/litellm_proxy_extras/migrations/20260923000000_add_mcp_catalog_revision_trigger/migration.sql",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with (
            paginated_mcp_peer(page_size=3) as first,
            paginated_mcp_peer(page_size=3) as second,
            httpx.Client() as client,
        ):
            seed: Final = Gateway(client, MASTER_KEY, first.url)
            config = tmp_path / "database-proxy.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "model_list": [],
                        "general_settings": {"master_key": seed.key, "store_model_in_db": True},
                    }
                )
            )
            environment = {
                "DATABASE_URL": database_url,
                "DISABLE_SCHEMA_UPDATE": "true",
                "LITELLM_SALT_KEY": "shared-pagination-test",
            }
            with (
                owned_proxy(
                    seed,
                    tmp_path / "proxy",
                    environment,
                    config=config,
                    database_setup=(),
                    remove_environment=("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
                ) as gateway,
                gateway.scenario() as scenario,
            ):
                first_id = register_mcp(scenario, first, "first")
                second_id = register_mcp(scenario, second, "second")
                owner = scenario.key(object_permission={"mcp_servers": [second_id]})
                warm = gateway.client.get(
                    "/mcp-rest/tools/list",
                    headers={"Authorization": "Bearer " + gateway.key},
                    params={"server_id": first_id},
                )
                assert warm.status_code == 200, warm.text
                # A no-op SQL writer bumps the trigger revision without changing either server.
                write_rows('UPDATE "LiteLLM_MCPServerTable" SET "alias" = "alias" WHERE "server_id" = %s', (first_id,))
                warm = gateway.client.get(
                    "/mcp-rest/tools/list",
                    headers={"Authorization": "Bearer " + gateway.key},
                    params={"server_id": first_id},
                )
                assert warm.status_code == 200, warm.text
                query = 'SELECT "reload_revision" FROM "LiteLLM_Config" WHERE "param_name" = %s'
                revision = read_rows(query, ("mcp_catalog",))
                assert revision and revision[0]["reload_revision"] > 0
                asyncio.run(exercise(Gateway(gateway.client, owner, second.url), first, second))
                assert read_rows(query, ("mcp_catalog",)) == revision


@pytest.mark.parametrize("entry", ["mcp", "server_mcp"])
def test_missing_user_keeps_explicit_key_and_team_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: Literal["mcp", "server_mcp"]
) -> None:
    import subprocess
    import sys
    import uuid

    from integration._support.database import read_rows, scratch_database
    from integration._support.mcp import ARTIFACT_TOOL_NAMES, McpCaller, register_mcp, tool_calls

    with scratch_database() as database_url:
        monkeypatch.setenv("DATABASE_URL", database_url)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "prisma",
                "db",
                "push",
                "--schema",
                "litellm/proxy/schema.prisma",
                "--skip-generate",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with (
            paginated_mcp_peer(page_size=3) as allowed,
            paginated_mcp_peer(page_size=3) as private,
            httpx.Client() as client,
        ):
            seed: Final = Gateway(client, MASTER_KEY, allowed.url)
            config = tmp_path / "database-proxy.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "model_list": [],
                        "general_settings": {"master_key": seed.key, "store_model_in_db": True},
                    }
                )
            )
            environment = {
                "DATABASE_URL": database_url,
                "DISABLE_SCHEMA_UPDATE": "true",
                "LITELLM_SALT_KEY": "shared-pagination-test",
            }
            options = dict(
                config=config,
                database_setup=(),
                remove_environment=("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
            )
            with (
                owned_proxy(seed, tmp_path / "a", environment, **options) as a,
                owned_proxy(seed, tmp_path / "b", environment, **options) as b,
                a.scenario() as scenario,
            ):
                identity = register_mcp(scenario, allowed, "allowed")
                register_mcp(scenario, private, "private")
                team = scenario.team(object_permission={"mcp_servers": [identity]})
                for policy in ({"object_permission": {"mcp_servers": [identity]}}, {"team_id": team}):
                    user = "missing-" + uuid.uuid4().hex
                    key = scenario.key(user_id=user, **policy)
                    assert read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (user,)) == []
                    for replica in (a, b):
                        caller = McpCaller(replica, key, entry, alias="allowed")
                        allowed.drain()
                        private.drain()
                        listing = caller.list_tools()
                        assert listing.ok, listing
                        upstream_tools: Final = {"allowed-add0", "allowed-add1", "allowed-add2"}
                        expected: Final = upstream_tools | ARTIFACT_TOOL_NAMES if entry == "mcp" else upstream_tools
                        assert sorted(listing.tools) == sorted(expected), listing
                        name = next(name for name in listing.tools if name.endswith("add2"))
                        called = caller.call(name, {"a": 3, "b": 4})
                        assert called.ok and called.text == "7", called
                        assert len(tool_calls(allowed.drain())) == 1
                        assert private.drain() == ()
                        forbidden = caller.call("private-add2", {"a": 3, "b": 4})
                        assert not forbidden.ok, forbidden
                        assert tool_calls(allowed.drain()) == ()
                        assert private.drain() == ()


def test_aggregate_freshness_matches_real_upstream() -> None:
    from mcp.types import (
        ListPromptsRequest,
        ListResourcesRequest,
        ListResourceTemplatesRequest,
        ListToolsRequest,
        ListToolsResult,
    )

    from litellm.proxy.mcp_server.catalog import combine_optional_catalog, list_tools_page

    async def exercise(peer: McpPeer) -> None:
        client: Final = MCPClient(server_url=peer.url, transport_type=MCPTransport.http, protocol_version="2026-07-28")
        for request in (ListPromptsRequest(), ListResourcesRequest(), ListResourceTemplatesRequest()):
            page: Final = await client.list_page(request)
            assert page.ttl_ms == 9000
            result: Final = combine_optional_catalog(request, [page], None, None)
            assert result.ttl_ms == 9000
            assert result.cache_scope == "private"

        async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
            return await client.list_page(ListToolsRequest())

        tools_result: Final = await list_tools_page(
            cursor=None, caller_scope="caller", snapshot="snapshot", server_ids=("server",), fetch=fetch, now=100
        )
        assert 0 < tools_result.ttl_ms <= 9000
        assert tools_result.cache_scope == "private"
        assert len(tools_result.tools) == 3

    with paginated_mcp_peer(page_size=3, ttl_ms=9000) as peer:
        asyncio.run(exercise(peer))


@pytest.mark.parametrize("ttl_ms", [0, 9000])
def test_discovery_cache_freshness_and_caller_isolation_over_http(ttl_ms: int) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    async def exercise(peer: McpPeer) -> None:
        server: Final = MCPServer(
            server_id="pages", name="pages", url=peer.url, transport=MCPTransport.http, protocol_version="2026-07-28"
        )
        for manager in (MCPServerManager(), MCPServerManager()):
            for user in (UserAPIKeyAuth(user_id="one"), UserAPIKeyAuth(user_id="two")):
                for _ in range(2):
                    result: Final = await manager.get_prompts_from_server(server, user)
                    assert [prompt.name for prompt in result] == ["pages-prompt0", "pages-prompt1", "pages-prompt2"]

    with paginated_mcp_peer(page_size=3, ttl_ms=ttl_ms) as peer:
        asyncio.run(exercise(peer))
        observed: Final = peer.drain()
        listings: Final = [item for item in observed if item.get("body", {}).get("method") == "prompts/list"]
        assert len(listings) == (8 if ttl_ms == 0 else 4)


BOUND_TOOLS: Final = 100
PLAIN_TOOLS: Final = 3
MAX_PAGES: Final = 50


async def list_pages(
    session: ClientSession, cursor: str | None, pages_left: int
) -> tuple[tuple[str, ...], MCPError | None]:
    if pages_left == 0:
        raise AssertionError(f"tools/list did not end within {MAX_PAGES} pages")
    try:
        page: Final = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
    except MCPError as error:
        return (), error
    names: Final = tuple(tool.name for tool in page.tools)
    if page.next_cursor is None:
        return names, None
    rest: Final = await list_pages(session, page.next_cursor, pages_left - 1)
    return names + rest[0], rest[1]


def continuation_sessions(peer: McpPeer) -> tuple[tuple[str, str | None], ...]:
    return tuple(
        (event["body"]["params"]["cursor"], event["headers"].get(b"mcp-session-id", b"").decode() or None)
        for event in peer.drain()
        if isinstance(event.get("body"), Mapping)
        and event["body"].get("method") == "tools/list"
        and (event["body"].get("params") or {}).get("cursor")
    )


@pytest.mark.parametrize(
    "session_bound",
    [
        pytest.param(True, id="session-bound"),
        pytest.param(False, id="portable-cursors"),
    ],
)
@pytest.mark.parametrize("route", ["aggregate", "single-server"])
def test_tool_listing_walks_session_bound_upstream_cursors(tmp_path: Path, route: str, session_bound: bool) -> None:
    async def exercise(gateway: Gateway) -> tuple[tuple[str, ...], MCPError | None]:
        async with catalog_session(gateway, path="/mcp/" if route == "aggregate" else "/bound/mcp") as session:
            return await list_pages(session, None, MAX_PAGES)

    with (
        paginated_mcp_peer(page_size=30, total_tools=BOUND_TOOLS, session_bound=session_bound) as bound,
        paginated_mcp_peer(page_size=PLAIN_TOOLS) as plain,
        httpx.Client() as client,
    ):
        seed: Final = Gateway(client, MASTER_KEY, bound.url)
        config: Final = config_file(tmp_path, {"bound": bound.url, "plain": plain.url}, "2025-11-25")
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "session-bound-cursor-test",
            "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS": "bound",
        }
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            bound.drain()
            names, error = asyncio.run(exercise(gateway))

    expected: Final = [f"bound-add{index}" for index in range(BOUND_TOOLS)] + (
        [f"plain-add{index}" for index in range(PLAIN_TOOLS)] if route == "aggregate" else []
    )
    sessions: Final = continuation_sessions(bound)
    assert error is None, f"listing failed after {len(names)} tools: {error!r}; upstream (cursor, session): {sessions}"
    assert sorted(names) == sorted(expected)


def test_aggregate_tool_listing_isolates_failed_continuation_while_single_server_fails(tmp_path: Path) -> None:
    async def exercise(gateway: Gateway) -> tuple[tuple[str, ...], list[dict[str, object]], MCPError | None]:
        aggregate_tools: list[str] = []
        aggregate_outcomes: list[dict[str, object]] = []
        async with catalog_session(gateway, path="/mcp/") as session:
            cursor: str | None = None
            for _ in range(MAX_PAGES):
                page: Final = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                aggregate_tools.extend(tool.name for tool in page.tools)
                aggregate_outcomes.append(dict((page.meta or {}).get("litellm.ai/server_outcomes") or {}))
                if page.next_cursor is None:
                    break
                cursor = page.next_cursor
            else:
                raise AssertionError(f"aggregate tools/list did not end within {MAX_PAGES} pages")

        single_error: MCPError | None = None
        async with catalog_session(gateway, path="/failing/mcp") as session:
            first_single: Final = await session.list_tools(params=PaginatedRequestParams())
            assert first_single.next_cursor is not None
            try:
                await session.list_tools(params=PaginatedRequestParams(cursor=first_single.next_cursor))
            except MCPError as error:
                single_error = error
        return tuple(aggregate_tools), aggregate_outcomes, single_error

    with (
        paginated_mcp_peer(page_size=2, total_tools=4, fail_continuation=True) as failing,
        paginated_mcp_peer(page_size=2, total_tools=5) as healthy,
        httpx.Client() as client,
    ):
        seed: Final = Gateway(client, MASTER_KEY, failing.url)
        config: Final = config_file(tmp_path, {"failing": failing.url, "healthy": healthy.url}, "2025-11-25")
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "aggregate-continuation-isolation-test",
        }
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            failing.drain()
            healthy.drain()
            names, outcomes_per_page, single_error = asyncio.run(exercise(gateway))
            failing_list_calls: Final = [
                event for event in failing.drain() if event["body"].get("method") == "tools/list"
            ]

    assert sorted(names) == sorted(
        ["failing-add0", "failing-add1", "healthy-add0", "healthy-add1", "healthy-add2", "healthy-add3", "healthy-add4"]
    )
    assert len(outcomes_per_page) == 3
    assert outcomes_per_page[1]["failing"]["status"] == "internal"
    assert outcomes_per_page[2]["failing"]["status"] == "internal"
    assert len(failing_list_calls) == 4  # 2 aggregate (page 1 + failed page 2, not page 3) + 2 single-server
    assert single_error is not None
    assert "Upstream continuation failed; start a fresh listing" in str(single_error)


def test_discovery_does_not_consume_listing_slots(tmp_path: Path) -> None:
    async def exercise(gateway: Gateway) -> None:
        for _ in range(10):
            async with catalog_session(gateway, "2026-07-28") as session:
                assert session.server_capabilities is not None
                assert session.server_capabilities.tools is not None
        async with catalog_session(gateway) as session:
            first: Final = await session.list_tools()
            assert first.next_cursor
            last: Final = await session.list_tools(params=PaginatedRequestParams(cursor=first.next_cursor))
            assert [tool.name for tool in (*first.tools, *last.tools)] == ["pages-add0", "pages-add1", "pages-add2"]
            assert last.next_cursor is None

    with paginated_mcp_peer(page_size=2, total_tools=3, session_bound=True) as peer, httpx.Client() as client:
        config: Final = config_file(tmp_path, peer.url, "2025-11-25", advertise_modern=True)
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "discovery-test",
            "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS": "pages",
        }
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))


@pytest.mark.parametrize("legacy_sse", [False, True], ids=["http", "sse"])
def test_sdk_result_validation_can_list_after_retained_slots_fill(tmp_path: Path, legacy_sse: bool) -> None:
    async def exercise(gateway: Gateway) -> None:
        url: Final = str(gateway.client.base_url).rstrip("/")
        headers: Final = {"x-litellm-api-key": gateway.key}
        async with catalog_session(gateway) as session:
            first: Final = await session.list_tools()
            assert first.next_cursor
        for number in range(10):
            async with httpx.AsyncClient(headers=headers) as client:
                transport: Final = (
                    sse_client(url + "/mcp/sse", headers=headers)
                    if legacy_sse
                    else streamable_http_client(url + "/mcp/", http_client=client)
                )
                async with transport as streams, ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    called: Final = await session.call_tool("pages-add0", {"a": number, "b": 4})
                    assert not called.is_error
                    assert isinstance(called.content[0], TextContent)
                    assert called.content[0].text == str(number + 4)
        async with catalog_session(gateway) as session:
            complete: Final = await session.list_tools()
            assert [tool.name for tool in complete.tools] == ["pages-add0", "pages-add1"]
            assert complete.next_cursor is None
            last: Final = await session.list_tools(params=PaginatedRequestParams(cursor=first.next_cursor))
            assert [tool.name for tool in last.tools] == ["pages-add1"]
            assert last.next_cursor is None

    with paginated_mcp_peer(page_size=1, total_tools=2, session_bound=True) as peer, httpx.Client() as client:
        config: Final = config_file(tmp_path, peer.url, "2025-11-25")
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "validation-stub",
            "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS": "pages",
        }
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        with owned_proxy(
            seed, tmp_path / "proxy", environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as gateway:
            asyncio.run(exercise(gateway))
            assert len(tool_calls(peer.drain())) == 10


def session_id(event: dict[str, object]) -> bytes | None:
    headers: Final = event.get("headers")
    value: Final = headers.get(b"mcp-session-id") if isinstance(headers, Mapping) else None
    return value if isinstance(value, bytes) else None


@pytest.mark.parametrize(("retry_window", "shutdown_timeout"), [("3", "30"), ("30", "5")])
def test_shutdown_drains_the_final_page_retry_before_closing_the_worker(
    tmp_path: Path, retry_window: str, shutdown_timeout: str
) -> None:
    import os

    async def walk(worker: Gateway) -> None:
        async with catalog_session(worker) as session:
            first: Final = await session.list_tools()
            assert first.next_cursor
            last: Final = await session.list_tools(params=PaginatedRequestParams(cursor=first.next_cursor))
            assert [tool.name for tool in last.tools] == ["pages-add1"]
            assert last.next_cursor is None

    with paginated_mcp_peer(page_size=1, total_tools=2, session_bound=True) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config: Final = config_file(tmp_path, peer.url, "2025-11-25")
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "shared-session-bound-test",
            "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS": "pages",
            "LITELLM_MCP_TOOL_LISTING_FINAL_PAGE_RETRY_WINDOW_SECONDS": retry_window,
            "GRACEFUL_SHUTDOWN_TIMEOUT": shutdown_timeout,
        }
        if retry_window == "30":
            settings: Final = yaml.safe_load(config.read_text())
            settings["general_settings"]["coordination_redis"] = {
                "host": os.environ.get("REDIS_HOST", "127.0.0.1"),
                "port": int(os.environ.get("REDIS_PORT", "6379")),
            }
            config.write_text(yaml.safe_dump(settings))
        with owned_proxy(
            seed, tmp_path, environment, config=config, database_setup=(), remove_environment=REMOVE_DATABASE
        ) as worker:
            wait_for_startup_mapping_sessions(peer, worker_count=1)
            asyncio.run(walk(worker))
            events: Final = peer.drain()
            listing_ids: Final = [
                session_id(event)
                for event in events
                if isinstance(event.get("body"), Mapping) and event["body"].get("method") == "tools/list"
            ]
            assert len(listing_ids) >= 2 and listing_ids[-1] is not None and listing_ids[-1] == listing_ids[-2]

            def deleted(event: dict[str, object]) -> bool:
                return event.get("method") == "DELETE" and session_id(event) == listing_ids[-1]

            assert not any(map(deleted, events))
        assert sum(map(deleted, peer.drain())) == 1


def test_redis_completed_walks_free_slots_before_final_page_retry_expires(tmp_path: Path) -> None:
    import os

    async def exercise(first: Gateway, second: Gateway) -> None:
        async with catalog_session(first) as a, catalog_session(second) as b:
            cursors: list[str] = []
            for index in range(48):
                start = await a.list_tools()
                assert start.next_cursor
                cursors.append(start.next_cursor)
                worker = a if index < 24 else b
                end = await worker.list_tools(params=PaginatedRequestParams(cursor=start.next_cursor))
                assert [tool.name for tool in (*start.tools, *end.tools)] == ["pages-add0", "pages-add1"]
                assert end.next_cursor is None
            replay: Final = await a.list_tools(params=PaginatedRequestParams(cursor=cursors[0]))
            assert [tool.name for tool in replay.tools] == ["pages-add1"]
            assert replay.next_cursor is None

    with paginated_mcp_peer(page_size=1, total_tools=2, session_bound=True) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config: Final = config_file(tmp_path, peer.url, "2025-11-25")
        settings: Final = yaml.safe_load(config.read_text())
        settings["general_settings"]["coordination_redis"] = {
            "host": os.environ.get("REDIS_HOST", "127.0.0.1"),
            "port": int(os.environ.get("REDIS_PORT", "6379")),
        }
        config.write_text(yaml.safe_dump(settings))
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "shared-session-bound-test",
            "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS": "pages",
        }
        options: Final = dict(config=config, database_setup=(), remove_environment=REMOVE_DATABASE)
        with (
            owned_proxy(seed, tmp_path / "worker-a", environment, **options) as first,
            owned_proxy(seed, tmp_path / "worker-b", environment, **options) as second,
        ):
            wait_for_startup_mapping_sessions(peer, worker_count=2)
            asyncio.run(exercise(first, second))


@pytest.mark.parametrize(("page_size", "walks", "retry"), [(30, 10, True), (1, 1, True), (50, 10, False)])
def test_session_bound_tools_listing_crosses_proxy_workers(
    tmp_path: Path, page_size: int, walks: int, retry: bool
) -> None:
    async def exercise(first: Gateway, second: Gateway, peer: McpPeer) -> None:
        async def walk_pages(
            index: int, sent_cursor: str | None
        ) -> tuple[tuple[str, ...], tuple[dict[str, object], ...], str | None, tuple[str, ...]]:
            worker: Final = first if index % 2 == 0 else second
            async with catalog_session(worker) as session:
                page: Final = await session.list_tools(params=PaginatedRequestParams(cursor=sent_cursor))
            page_names: Final = tuple(tool.name for tool in page.tools)
            page_events: Final = tuple(peer.drain())
            page_session_ids: Final = tuple(
                session_id(event)
                for event in page_events
                if isinstance(event.get("body"), Mapping) and event["body"].get("method") == "tools/list"
            )
            assert page_session_ids
            listing_session_id: Final = page_session_ids[-1]
            assert listing_session_id is not None
            assert not any(
                event.get("method") == "DELETE" and session_id(event) == listing_session_id for event in page_events
            )
            assert (page.next_cursor is None) == (index == page_count - 1)
            if index == page_count - 1:
                return page_names, page_events, sent_cursor, page_names
            rest_names, rest_events, final_cursor, final_names = await walk_pages(index + 1, page.next_cursor)
            return page_names + rest_names, page_events + rest_events, final_cursor, final_names

        page_count: Final = (100 + page_size - 1) // page_size
        expected_requests: Final = page_count + int(retry)
        retry_worker: Final = second if (page_count - 1) % 2 == 0 else first
        for _ in range(walks):
            names, walked_events, final_page_cursor, final_page_names = await walk_pages(0, None)
            assert names == tuple(f"pages-add{index}" for index in range(100))
            assert final_page_cursor is not None
            if retry:
                async with catalog_session(retry_worker) as session:
                    retried_page: Final = await session.list_tools(
                        params=PaginatedRequestParams(cursor=final_page_cursor)
                    )
                assert tuple(tool.name for tool in retried_page.tools) == final_page_names
                assert retried_page.next_cursor is None
            events: Final = walked_events + tuple(peer.drain())

            tool_events: Final = tuple(
                event
                for event in events
                if isinstance(event.get("body"), Mapping) and event["body"].get("method") == "tools/list"
            )
            tool_bodies: Final = tuple(event["body"] for event in tool_events)
            request_ids: Final = tuple(body.get("id") for body in tool_bodies)
            tool_headers: Final = tuple(event.get("headers") for event in tool_events)
            session_ids: Final = tuple(
                next(
                    (value for name, value in headers.items() if name.lower() == b"mcp-session-id"),
                    None,
                )
                for headers in tool_headers
                if isinstance(headers, Mapping)
            )
            assert len(tool_bodies) == expected_requests
            assert len(session_ids) == expected_requests
            assert None not in request_ids and len(set(request_ids)) == expected_requests
            assert session_ids[0] is not None and len(set(session_ids)) == 1
            assert all(
                next(
                    (value for name, value in headers.items() if name.lower() == b"mcp-protocol-version"),
                    None,
                )
                == b"2025-11-25"
                for headers in tool_headers[1:]
                if isinstance(headers, Mapping)
            )

            def has_delete(batch: tuple[dict[str, object], ...], target: bytes | None) -> bool:
                return any(event.get("method") == "DELETE" and session_id(event) == target for event in batch)

            if not has_delete(events, session_ids[0]):
                await asyncio.to_thread(
                    eventually, peer.drain, lambda batch, sid=session_ids[0]: has_delete(batch, sid)
                )

    with paginated_mcp_peer(page_size=page_size, total_tools=100, session_bound=True) as peer, httpx.Client() as client:
        seed: Final = Gateway(client, MASTER_KEY, peer.url)
        config: Final = config_file(tmp_path, peer.url, "2025-11-25")
        environment: Final = {
            "STORE_MODEL_IN_DB": "False",
            "DISABLE_SCHEMA_UPDATE": "true",
            "LITELLM_SALT_KEY": "shared-session-bound-test",
            "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS": "pages",
            "LITELLM_MCP_TOOL_LISTING_FINAL_PAGE_RETRY_WINDOW_SECONDS": "2",
        }
        remove_environment: Final = REMOVE_DATABASE + ("REDIS_HOST", "REDIS_URL", "REDIS_PORT", "REDIS_PASSWORD")
        options: Final = dict(config=config, database_setup=(), remove_environment=remove_environment)
        with (
            owned_proxy(seed, tmp_path / "worker-a", environment, **options) as first,
            owned_proxy(seed, tmp_path / "worker-b", environment, **options) as second,
        ):
            wait_for_startup_mapping_sessions(peer, worker_count=2)
            asyncio.run(exercise(first, second, peer))
