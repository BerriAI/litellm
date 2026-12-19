import asyncio
import functools
import json
import uuid
from collections.abc import Mapping
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Final, cast

import httpx
import httpx2
import pytest
import yaml
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test
from integration._support.client import JSON_OBJECT, Gateway, eventually, string_value
from integration._support.database import read_rows
from integration._support.generation import LIFECYCLE_SETTINGS, bounded_http_requests
from integration._support.mcp import (
    JsonRpc,
    McpCaller,
    McpPeer,
    Outcome,
    ScriptedTool,
    call_tool,
    mcp_peer,
    register_mcp,
    scripted_peer,
    stateful_mcp_peer,
    text_result,
    tool_calls,
    tool_names,
)
from integration._support.process import owned_proxy
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, Field, JsonValue, TypeAdapter

_SPEND_NONCES: Final = (
    "SELECT status, metadata->'mcp_tool_call_metadata'->'arguments'->>'nonce' AS nonce"
    ' FROM "LiteLLM_SpendLogs" WHERE api_key = %s AND call_type = %s'
)
_OBJECTS: Final = TypeAdapter(Mapping[str, object])
_STRINGS: Final = TypeAdapter(Mapping[str, str])


def test_mcp_kill_switch_stops_upstream_traffic_and_preserves_tool_permissions(gateway: Gateway) -> None:
    with mcp_peer(rich=True) as peer, gateway.scenario() as scenario:
        alias: Final = "killswitch" + uuid.uuid4().hex
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            allowed_tools=["add"],
            mcp_access_groups=[f"{alias}group"],
            mcp_info={"tool_allowlist_enforced": True, "description": "Preserve metadata"},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(gateway, key, "server_mcp", alias)
        aggregate: Final = McpCaller(gateway, key, "mcp")
        switch: Final = f"/v1/mcp/server/{identity}/disabled"
        names: Final = tool_names(gateway, key, identity)
        assert set(names) == {"add"}, names
        aggregate_tools: Final = aggregate.list_tools()
        assert aggregate_tools.ok, aggregate_tools.raw
        assert len(aggregate_tools.tools) == 1, aggregate_tools.tools
        (aggregate_name,) = aggregate_tools.tools
        upfront_call: Final = aggregate.call(aggregate_name, {"a": 1, "b": 2})
        assert upfront_call.ok and upfront_call.text == "3", upfront_call.raw
        initialized: Final = caller.rpc(
            "initialize",
            {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
        )
        assert initialized.status_code == 200, initialized.text
        session_id: Final = initialized.headers["mcp-session-id"]
        assert peer.drain()

        forbidden: Final = gateway.request("PUT", switch, {"disabled": True}, key=key)
        assert forbidden.status_code == 403, forbidden.text
        disabled: Final = gateway.request("PUT", switch, {"disabled": True})
        assert disabled.status_code == 200, disabled.text
        assert disabled.json()["mcp_info"]["description"] == "Preserve metadata"
        assert disabled.json()["allowed_tools"] == ["add"]
        edited: Final = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {
                "server_id": identity,
                "mcp_info": {"tool_allowlist_enforced": True, "description": "Edited while disabled"},
            },
        )
        assert edited.status_code == 202, edited.text
        assert edited.json()["mcp_info"]["disabled"] is True

        def assert_disabled(method: str, params: Mapping[str, JsonValue] | None) -> None:
            response: Final = caller.rpc(method, params)
            assert response.status_code == 400, (method, response.text)
            assert "mcp_server_disabled" in response.text

        for method, params in (
            ("initialize", None),
            ("tools/list", None),
            ("tools/call", {"name": names["add"], "arguments": {"a": 1, "b": 2}}),
            ("prompts/list", None),
            ("prompts/get", {"name": "greet"}),
            ("resources/list", None),
            ("resources/read", {"uri": "test://example"}),
            ("resources/templates/list", None),
        ):
            assert_disabled(method, params)
        legacy: Final = McpCaller(gateway, key, "sse", headers={"x-mcp-servers": alias}).rpc("tools/list")
        assert legacy.status_code == 400, legacy.text
        group: Final = McpCaller(gateway, key, "mcp", headers={"x-mcp-servers": f"{alias}group"})
        group_list: Final = group.rpc("tools/list")
        assert group_list.status_code == 400 and "mcp_server_disabled" in group_list.text, group_list.text
        aggregate_read: Final = aggregate.rpc("resources/read", {"uri": "status://ready"})
        assert aggregate_read.status_code == 400 and "mcp_server_disabled" in aggregate_read.text, aggregate_read.text
        aggregate_call: Final = gateway.request(
            "POST",
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "params": {"name": aggregate_name, "arguments": {"a": 1, "b": 2}, "_meta": {"padding": "x" * 4096}},
                "method": "tools/call",
            },
            key=key,
            headers={"Accept": "application/json, text/event-stream"},
        )
        assert aggregate_call.status_code == 400, aggregate_call.text
        assert "mcp_server_disabled" in aggregate_call.text
        closed: Final = gateway.client.delete(
            f"/{alias}/mcp", headers={"x-litellm-api-key": key, "mcp-session-id": session_id}
        )
        assert closed.status_code in {200, 204}, closed.text
        closed_again: Final = gateway.client.delete(
            f"/{alias}/mcp", headers={"x-litellm-api-key": key, "mcp-session-id": session_id}
        )
        assert closed_again.status_code == 200, closed_again.text
        assert closed_again.json() == {"message": "Session terminated successfully"}
        denied: Final = call_tool(gateway, key, identity, "add", {"a": 1, "b": 2})
        assert denied.status_code == 400, denied.text
        listed: Final = gateway.request("GET", "/mcp-rest/tools/list", key=key, params={"server_id": identity})
        assert listed.status_code == 400, listed.text
        assert not peer.drain()

        enabled: Final = gateway.request("PUT", switch, {"disabled": False})
        assert enabled.status_code == 200, enabled.text
        assert tool_names(gateway, key, identity) == names
        result_after_enable: Final = call_tool(gateway, key, identity, "add", {"a": 1, "b": 2})
        assert result_after_enable.status_code == 200, result_after_enable.text
        assert tool_calls(peer.drain())


@pytest.mark.parametrize("scope", ["aggregate", "mixed", "access_group"])
def test_enabled_display_name_can_start_with_a_disabled_server_prefix(gateway: Gateway, scope: str) -> None:
    with mcp_peer() as blocked, mcp_peer() as enabled, gateway.scenario() as scenario:
        prefix: Final = "blocked" + uuid.uuid4().hex[:8]
        group: Final = prefix + "group"
        display_name: Final = f"{prefix}-addition"
        blocked_id: Final = register_mcp(scenario, blocked, prefix, mcp_access_groups=[group])
        enabled_id: Final = register_mcp(
            scenario,
            enabled,
            f"{prefix}other",
            tool_name_to_display_name={"add": display_name},
            mcp_access_groups=[group],
        )
        disabled: Final = gateway.request("PUT", f"/v1/mcp/server/{blocked_id}/disabled", {"disabled": True})
        assert disabled.status_code == 200, disabled.text
        blocked.drain()
        key: Final = scenario.key(object_permission={"mcp_servers": [blocked_id, enabled_id]})
        namespace: Final = {"aggregate": "", "mixed": f"{prefix},{prefix}other", "access_group": group}[scope]
        caller: Final = McpCaller(gateway, key, "mcp", headers={"x-mcp-servers": namespace} if namespace else {})
        listed: Final = caller.list_tools()
        assert display_name in listed.tools, listed.raw
        result: Final = caller.call(display_name, {"a": 1, "b": 2})
        assert result.ok and result.text == "3", result.raw
        rejected: Final = caller.call(f"{prefix}-add", {"a": 1, "b": 2})
        assert rejected.status == 400 and "mcp_server_disabled" in rejected.raw, rejected.raw
        assert len(tool_calls(enabled.drain())) == 1
        assert blocked.drain() == ()


def test_aggregate_resource_read_does_not_forward_unknown_uri_to_the_last_enabled_server(gateway: Gateway) -> None:
    with mcp_peer(rich=True) as blocked, mcp_peer(rich=True) as enabled, gateway.scenario() as scenario:
        blocked_id: Final = register_mcp(scenario, blocked, "off" + uuid.uuid4().hex[:8])
        enabled_id: Final = register_mcp(scenario, enabled, "on" + uuid.uuid4().hex[:8])
        key: Final = scenario.key(object_permission={"mcp_servers": [blocked_id, enabled_id]})
        disabled: Final = gateway.request("PUT", f"/v1/mcp/server/{blocked_id}/disabled", {"disabled": True})
        assert disabled.status_code == 200, disabled.text
        blocked.drain()
        enabled.drain()
        caller: Final = McpCaller(gateway, key, "mcp")

        unknown: Final = caller.rpc("resources/read", {"uri": "test://unknown"})
        assert unknown.status_code == 200 and "not found on any allowed MCP server" in unknown.text, unknown.text
        assert all(
            not isinstance(body := call.get("body"), dict) or body.get("method") != "resources/read"
            for call in enabled.drain()
        )
        known: Final = caller.rpc("resources/read", {"uri": "status://ready"})
        assert known.status_code == 200 and "contents" in known.text, known.text
        assert any(
            isinstance(body := call.get("body"), dict) and body.get("method") == "resources/read"
            for call in enabled.drain()
        )
        assert blocked.drain() == ()


@pytest.mark.timeout(30)
def test_owned_http_peer_cleans_up_a_disconnected_tool_call() -> None:
    started: Final = Event()

    async def hang_up(peer: McpPeer) -> None:
        async with (
            streamable_http_client(peer.url, terminate_on_close=False) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            peer.drain()
            async with asyncio.TaskGroup() as tasks:
                running: Final = tasks.create_task(session.call_tool("slow", {"seconds": 60}))
                received: Final = await asyncio.to_thread(
                    eventually, lambda: tool_calls(peer.drain()), bool, seconds=30
                )
                assert len(received) == 1, received
                params: Final = _OBJECTS.validate_python(_OBJECTS.validate_python(received[0]["body"])["params"])
                assert (params["name"], params["arguments"]) == ("slow", {"seconds": 60}), received
                assert await asyncio.to_thread(started.wait, 5), "The MCP tool handler never started"
                assert not running.done(), running.result().model_dump_json()
                running.cancel()
            assert running.cancelled()

    with mcp_peer(rich=True, on_slow=started.set) as peer:
        asyncio.run(hang_up(peer))


@pytest.mark.covers("mcp.call_tool.saved_headers.reach_actual_transport")
def test_saved_headers_reach_real_mcp_tool_and_survive_unrelated_edit(gateway: Gateway) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "integration" + uuid.uuid4().hex
        identity: Final = register_mcp(
            scenario, peer, alias, static_headers={"X-Integration-Saved": "synthetic-header-value"}
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        for generation in range(2):
            names: Final = tool_names(gateway, key, identity)
            assert set(names) == {"add", "multiply", "fail"}
            peer.drain()
            response: Final = call_tool(gateway, key, identity, names["add"], {"a": 3, "b": 5})
            assert response.status_code == 200, response.text
            assert response.json()["isError"] is False
            assert len(response.json()["content"]) == 1
            assert response.json()["content"][0]["type"] == "text"
            assert response.json()["content"][0]["text"] == "8"
            calls: Final = tuple(item for item in peer.drain() if item["body"].get("method") == "tools/call")
            assert len(calls) == 1
            assert calls[0]["headers"][b"x-integration-saved"] == b"synthetic-header-value"
            assert calls[0]["body"]["params"]["name"] == "add"
            assert calls[0]["body"]["params"]["arguments"] == {"a": 3, "b": 5}
            if generation == 0:
                updated: Final = gateway.request(
                    "PUT", "/v1/mcp/server", {"server_id": identity, "server_name": alias + "renamed"}
                )
                assert updated.status_code == 202, updated.text
        rows: Final = read_rows('SELECT server_name FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (identity,))
        assert rows == [{"server_name": alias + "renamed"}]


@pytest.mark.covers("mcp.call_tool.errors.tool_failure_is_not_success")
def test_tool_error_remains_error_and_healthy_sibling_returns_value(gateway: Gateway) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, "integration" + uuid.uuid4().hex)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        names: Final = tool_names(gateway, key, identity)
        failure: Final = call_tool(gateway, key, identity, names["fail"], {})
        assert failure.status_code == 200, failure.text
        assert failure.json()["isError"] is True
        assert failure.json()["content"][0]["text"] == "Error executing tool fail"
        healthy: Final = call_tool(gateway, key, identity, names["multiply"], {"a": 3, "b": 5})
        assert healthy.status_code == 200, healthy.text
        assert healthy.json()["isError"] is False
        assert healthy.json()["content"][0]["text"] == "15"


@pytest.mark.timeout(180)
@pytest.mark.covers("other.mcp.lifecycle.generated_save_reload_preserves_effective_headers")
def test_generated_mcp_edits_preserve_actual_headers_and_tool_results(gateway: Gateway) -> None:
    with mcp_peer() as peer, bounded_http_requests((gateway,), limit=1500) as budget:

        class Servers(RuleBasedStateMachine):
            def __init__(self) -> None:
                super().__init__()
                self.resources = ExitStack()
                self.marker = "first"
                self.name = "integration" + uuid.uuid4().hex
                try:
                    scenario = self.resources.enter_context(gateway.scenario())
                    self.identity = register_mcp(
                        scenario, peer, self.name, static_headers={"X-Integration-Saved": self.marker}
                    )
                    self.key = scenario.key(object_permission={"mcp_servers": [self.identity]})
                except BaseException:
                    with budget.cleanup():
                        self.resources.close()
                    raise

            @rule(value=st.sampled_from(("first", "second", "third")))
            def header(self, value: str) -> None:
                response: Final = gateway.request(
                    "PUT",
                    "/v1/mcp/server",
                    {"server_id": self.identity, "static_headers": {"X-Integration-Saved": value}},
                )
                assert response.status_code == 202, response.text
                self.marker = value

            @rule(value=st.sampled_from(("original", "renamed")))
            def rename(self, value: str) -> None:
                response: Final = gateway.request(
                    "PUT", "/v1/mcp/server", {"server_id": self.identity, "server_name": self.name + value}
                )
                assert response.status_code == 202, response.text

            @invariant()
            def persisted_configuration_controls_actual_tools(self) -> None:
                names: Final = tool_names(gateway, self.key, self.identity)
                assert set(names) == {"add", "multiply", "fail"}
                peer.drain()
                result: Final = call_tool(gateway, self.key, self.identity, names["add"], {"a": 3, "b": 5})
                assert result.status_code == 200 and result.json()["isError"] is False, result.text
                assert result.json()["content"][0]["text"] == "8"
                calls: Final = tuple(item for item in peer.drain() if item["body"].get("method") == "tools/call")
                assert len(calls) == 1 and calls[0]["headers"][b"x-integration-saved"] == self.marker.encode()
                assert (
                    len(
                        read_rows('SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_id=%s', (self.identity,))
                    )
                    == 1
                )

            def teardown(self) -> None:
                with budget.cleanup():
                    self.resources.close()

        run_state_machine_as_test(Servers, settings=LIFECYCLE_SETTINGS)


@pytest.mark.covers("other.mcp.health.restricted_keys_intersect_grants_in_both_modes")
def test_health_intersects_route_restricted_key_grants_in_both_management_modes(
    gateway: Gateway, tmp_path: Path
) -> None:
    for mode in ("restricted", "view_all"):
        config = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["general_settings"]["user_mcp_management_mode"] = mode
        path = tmp_path / f"health-{mode}.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy(gateway, tmp_path, {}, config=path) as candidate,
            mcp_peer() as peer,
            candidate.scenario() as scenario,
        ):
            first = register_mcp(scenario, peer, "health" + uuid.uuid4().hex)
            second = register_mcp(scenario, peer, "health" + uuid.uuid4().hex)
            control = scenario.key(object_permission={"mcp_servers": [first]})
            names = tool_names(candidate, control, first)
            healthy = call_tool(candidate, control, first, names["add"], {"a": 3, "b": 5})
            assert healthy.status_code == 200 and healthy.json()["content"][0]["text"] == "8", healthy.text
            for grants in ([first], [second], []):
                key = scenario.key(
                    allowed_routes=["/v1/mcp/server", "/v1/mcp/server/health"],
                    object_permission={"mcp_servers": grants},
                )
                listed = candidate.request("GET", "/v1/mcp/server", key=key)
                assert listed.status_code == 200, listed.text
                assert {row["server_id"] for row in listed.json()} == set(grants), listed.text
                for requested in (None, [second], [first, second]):
                    response = candidate.client.get(
                        "/v1/mcp/server/health",
                        headers={"Authorization": f"Bearer {key}"},
                        params=[] if requested is None else [("server_ids", identity) for identity in requested],
                    )
                    assert response.status_code == 200, response.text
                    expected = set(grants) if requested is None else set(grants).intersection(requested)
                    assert {row["server_id"] for row in response.json()} == expected, response.text
                    assert all(row["status"] == "healthy" for row in response.json())


@pytest.mark.covers("other.mcp.credentials.warm_removal_fails_closed_without_upstream_traffic")
def test_warm_credential_removal_rejects_without_upstream_traffic(gateway: Gateway) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        identity = register_mcp(
            scenario,
            peer,
            "credentials" + uuid.uuid4().hex,
            auth_type="bearer_token",
            static_headers={"Authorization": "Bearer synthetic-upstream-credential"},
        )
        key = scenario.key(object_permission={"mcp_servers": [identity]})
        names = tool_names(gateway, key, identity)
        warm = call_tool(gateway, key, identity, names["add"], {"a": 3, "b": 5})
        assert warm.status_code == 200 and warm.json()["content"][0]["text"] == "8", warm.text
        calls = tuple(item for item in peer.drain() if item["body"].get("method") == "tools/call")
        assert len(calls) == 1
        assert calls[0]["headers"][b"authorization"] == b"Bearer synthetic-upstream-credential"
        removed = gateway.request("PUT", "/v1/mcp/server", {"server_id": identity, "static_headers": {}})
        assert removed.status_code == 202, removed.text
        stored = gateway.request("GET", f"/v1/mcp/server/{identity}")
        assert stored.status_code == 200, stored.text
        assert stored.json()["auth_type"] == "bearer_token"
        assert not stored.json().get("static_headers"), stored.text
        peer.drain()
        for operation in ("list", "call"):
            rejected = (
                gateway.client.get(
                    "/mcp-rest/tools/list", params={"server_id": identity}, headers={"x-litellm-api-key": key}
                )
                if operation == "list"
                else call_tool(gateway, key, identity, names["add"], {"a": 3, "b": 5})
            )
            assert rejected.status_code == 500, rejected.text
            if operation == "list":
                assert rejected.json()["detail"]["error"] == "internal", rejected.text
                assert "Failed to list tools from server" in rejected.json()["detail"]["message"], rejected.text
            else:
                assert "requires a usable upstream credential" in rejected.text, rejected.text
            assert peer.drain() == (), "missing static credential escaped to upstream"
        changed = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {
                "server_id": identity,
                "auth_type": "oauth2_token_exchange",
                "token_exchange_endpoint": peer.url + "/token",
                "credentials": {"client_id": "synthetic-client"},
            },
        )
        assert changed.status_code == 202, changed.text
        peer.drain()
        rejected_subject = call_tool(gateway, key, identity, names["add"], {"a": 3, "b": 5})
        assert rejected_subject.status_code == 401, rejected_subject.text
        assert peer.drain() == (), "virtual key cannot supply an OBO subject token"
        control_id = register_mcp(scenario, peer, "control" + uuid.uuid4().hex, auth_type="none")
        control_key = scenario.key(object_permission={"mcp_servers": [control_id]})
        control_names = tool_names(gateway, control_key, control_id)
        control = call_tool(gateway, control_key, control_id, control_names["multiply"], {"a": 3, "b": 5})
        assert control.status_code == 200 and control.json()["content"][0]["text"] == "15", control.text


@pytest.mark.parametrize("authenticated", (False, True), ids=("anonymous", "bearer"))
@pytest.mark.covers("other.mcp.permissions.same_url_servers_enforce_discovery_and_execution")
def test_same_url_server_grants_scope_discovery_and_direct_or_virtual_execution(
    gateway: Gateway, authenticated: bool
) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        aliases: Final = tuple(f"scope{uuid.uuid4().int % 10**32:032d}" for _ in range(2))
        servers: Final = tuple(
            register_mcp(
                scenario,
                peer,
                alias,
                auth_type="bearer_token" if authenticated else "none",
                static_headers={
                    "X-Integration-Server": alias,
                    **({"Authorization": f"Bearer synthetic-{alias}"} if authenticated else {}),
                },
            )
            for alias in aliases
        )
        for virtual in (False, True):
            keys = tuple(
                scenario.key(object_permission={"mcp_servers": [server], "mcp_tool_search_enabled": virtual})
                for server in servers
            )
            for server, alias, key in zip(servers, aliases, keys):
                catalog = gateway.request("GET", "/mcp-rest/tools/list", key=key)
                assert catalog.status_code == 200, catalog.text
                if virtual:
                    assert {tool["name"] for tool in catalog.json()["tools"]} == {
                        "mcp_tool_search",
                        "mcp_tool_call",
                        "agent_search",
                        "skill_search",
                    }, catalog.text
                    search = gateway.request(
                        "POST",
                        "/mcp-rest/tools/call",
                        {"name": "mcp_tool_search", "arguments": {"query": "add", "top_k": 10}},
                        key=key,
                    )
                    assert search.status_code == 200 and search.json()["isError"] is False, search.text
                    assert [tool["name"] for tool in json.loads(search.json()["content"][0]["text"])] == [
                        f"{alias}-add"
                    ], search.text
                else:
                    assert {tool["mcp_info"]["server_id"] for tool in catalog.json()["tools"]} == {server}
                    assert {tool["name"] for tool in catalog.json()["tools"]} == {"add", "multiply", "fail"}
            for server_index, caller_index in ((0, 0), (1, 0), (1, 1)):
                peer.drain()
                response = gateway.request(
                    "POST",
                    "/mcp-rest/tools/call",
                    {
                        "name": "mcp_tool_call" if virtual else "add",
                        **({} if virtual else {"server_id": servers[server_index]}),
                        "arguments": (
                            {"tool_name": f"{aliases[server_index]}-add", "arguments": {"a": 3, "b": 5}}
                            if virtual
                            else {"a": 3, "b": 5}
                        ),
                    },
                    key=keys[caller_index],
                )
                observed = peer.drain()
                if server_index != caller_index:
                    assert response.status_code == 403 and "not allowed" in response.text, response.text
                    assert tool_calls(observed) == (), "forbidden server reached the upstream"
                    continue
                assert response.status_code == 200 and response.json()["isError"] is False, response.text
                assert response.json()["content"][0]["text"] == "8", response.text
                calls = tuple(item for item in observed if item["body"].get("method") == "tools/call")
                assert len(calls) == 1
                assert calls[0]["headers"][b"x-integration-server"] == aliases[server_index].encode()
                assert all(
                    item["headers"].get(b"authorization")
                    == (f"Bearer synthetic-{_server_alias(item)}".encode() if authenticated else None)
                    for item in observed
                ), observed


def _matches_grants(expected: set[str], view: Outcome) -> bool:
    return view.error is None and set(view.tools) == expected


def _granted_view(worker: Gateway, key: str) -> Outcome:
    return McpCaller(worker, key, "mcp").list_tools()


def _server_alias(call: dict[str, object]) -> str:
    headers: Final = call["headers"]
    assert isinstance(headers, dict)
    return headers[b"x-integration-server"].decode()


@pytest.mark.timeout(600)
def test_generated_create_edit_grant_revoke_delete_call_keeps_grants_and_tool_lists_consistent(
    gateway: Gateway, peer: Gateway
) -> None:
    with mcp_peer() as upstream, bounded_http_requests((gateway, peer), limit=6000) as budget:

        class Fleet(RuleBasedStateMachine):
            def __init__(self) -> None:
                super().__init__()
                self.resources = ExitStack()
                self.servers: dict[str, str] = {}
                self.grants: dict[str, set[str]] = {}
                self.keys: tuple[str, ...] = ()
                try:
                    self.scenario = self.resources.enter_context(gateway.scenario())
                    self.create()
                    self.keys = tuple(
                        self.scenario.key(object_permission={"mcp_servers": list(self.servers.values())[:count]})
                        for count in (0, 1)
                    )
                    self.grants = {self.keys[0]: set(), self.keys[1]: set(self.servers)}
                except BaseException:
                    with budget.cleanup():
                        self.resources.close()
                    raise

            @rule()
            def create(self) -> None:
                if len(self.servers) >= 3:
                    return
                alias: Final = "fleet" + uuid.uuid4().hex[:8]
                identity: Final = register_mcp(
                    self.scenario, upstream, alias, static_headers={"X-Integration-Server": alias}
                )
                self.servers[alias] = identity

            @rule(index=st.integers(0, 2), suffix=st.sampled_from(("", "renamed")))
            def edit(self, index: int, suffix: str) -> None:
                if not self.servers:
                    return
                alias: Final = sorted(self.servers)[index % len(self.servers)]
                response: Final = gateway.request(
                    "PUT",
                    "/v1/mcp/server",
                    {"server_id": self.servers[alias], "description": alias + suffix, "alias": alias},
                )
                assert response.status_code in (200, 202), response.text

            @rule(key_index=st.integers(0, 1), index=st.integers(0, 2), granted=st.booleans())
            def grant_or_revoke(self, key_index: int, index: int, granted: bool) -> None:
                if not self.servers:
                    return
                previous: Final = self.keys[key_index]
                alias: Final = sorted(self.servers)[index % len(self.servers)]
                wanted: Final = (self.grants[previous] | {alias}) if granted else (self.grants[previous] - {alias})
                key: Final = self.scenario.key(
                    object_permission={"mcp_servers": [self.servers[a] for a in sorted(wanted)]}
                )
                self.keys = tuple(key if i == key_index else k for i, k in enumerate(self.keys))
                del self.grants[previous]
                self.grants[key] = wanted

            @rule(index=st.integers(0, 2))
            def delete(self, index: int) -> None:
                if len(self.servers) <= 1:
                    return
                alias: Final = sorted(self.servers)[index % len(self.servers)]
                response: Final = gateway.request("DELETE", f"/v1/mcp/server/{self.servers[alias]}")
                assert response.status_code in (200, 202), response.text
                del self.servers[alias]
                for key in self.keys:
                    self.grants[key].discard(alias)

            @invariant()
            def tool_lists_and_calls_match_grants_on_both_workers(self) -> None:
                for key in self.keys:
                    expected = {f"{alias}-{tool}" for alias in self.grants[key] for tool in ("add", "multiply", "fail")}
                    for worker in (gateway, peer):
                        listing = eventually(
                            functools.partial(_granted_view, worker, key),
                            functools.partial(_matches_grants, expected),
                            seconds=40,
                            return_last_on_timeout=True,
                        )
                        assert set(listing.tools) == expected, (worker.client.base_url, listing.raw)
                    upstream.drain()
                    caller = McpCaller(gateway, key, "mcp")
                    for alias in self.grants[key]:
                        served = caller.call(f"{alias}-add", {"a": 2, "b": 3})
                        assert served.text == "5", served.raw
                    reached = tool_calls(upstream.drain())
                    assert sorted(_server_alias(call) for call in reached) == sorted(self.grants[key]), reached
                    for alias in set(self.servers) - self.grants[key]:
                        denied = caller.call(f"{alias}-add", {"a": 2, "b": 3})
                        assert denied.error is not None and denied.text != "5", denied.raw
                    assert tool_calls(upstream.drain()) == (), "a revoked or never-granted call reached the peer"

            def teardown(self) -> None:
                with budget.cleanup():
                    self.resources.close()

        run_state_machine_as_test(Fleet, settings=settings(LIFECYCLE_SETTINGS, max_examples=5, stateful_step_count=6))


def test_key_grant_added_by_key_update_is_visible_to_mcp_tool_listing_before_the_cache_ttl(gateway: Gateway) -> None:
    with mcp_peer() as upstream, gateway.scenario() as scenario:
        alias: Final = "late" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, upstream, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": []})
        assert _granted_view(gateway, key).tools == ()
        updated: Final = gateway.request(
            "POST", "/key/update", {"key": key, "object_permission": {"mcp_servers": [identity]}}
        )
        assert updated.status_code == 200, updated.text
        seen: Final = eventually(
            lambda: _granted_view(gateway, key), lambda view: view.tools != (), seconds=15, return_last_on_timeout=True
        )
        assert set(seen.tools) == {f"{alias}-add", f"{alias}-multiply", f"{alias}-fail"}, seen.raw


async def _select_then_create(url: str, key: str) -> tuple[CallToolResult, CallToolResult]:
    async with httpx2.AsyncClient(headers={"x-litellm-api-key": key}, timeout=30, trust_env=False) as http:
        async with streamable_http_client(url, http_client=http) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names: Final = {tool.name.rsplit("-", 1)[-1]: tool.name for tool in (await session.list_tools()).tools}
                selected: Final = await session.call_tool(names["select_project"], {"name": "alpha"})
                created: Final = await session.call_tool(names["create_feature"], {"title": "login"})
                return selected, created


def _upstream_session_ids(observed: tuple[dict[str, object], ...]) -> set[str | None]:
    headers: Final = tuple(cast(dict[bytes, bytes], item["headers"]) for item in observed)
    return {raw.decode() if isinstance(raw := item.get(b"mcp-session-id"), bytes) else None for item in headers}


def test_stateful_upstream_keeps_selection_across_tool_calls_through_gateway(gateway: Gateway) -> None:
    with stateful_mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "integration" + uuid.uuid4().hex
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        peer.drain()
        selected, created = asyncio.run(_select_then_create(f"{gateway.client.base_url}/{alias}/mcp", key))
        observed: Final = peer.drain()
        for session_id in _upstream_session_ids(observed):
            if session_id is not None:
                httpx.delete(peer.url, headers={"mcp-session-id": session_id}, trust_env=False)
        call_sessions: Final = _upstream_session_ids(
            tuple(item for item in observed if cast(dict[str, object], item["body"]).get("method") == "tools/call")
        )
        assert selected.is_error is False, selected.model_dump_json()
        assert created.is_error is False, created.model_dump_json()
        assert isinstance(created.content[0], TextContent) and created.content[0].text == "alpha/login"
        assert len(call_sessions) == 1 and None not in call_sessions, call_sessions


def _update_tool_permissions(
    gateway: Gateway, key: str, identity: str, permissions: dict[str, list[str]] | None
) -> None:
    updated: Final = gateway.request(
        "POST",
        "/key/update",
        {"key": key, "object_permission": {"mcp_servers": [identity], "mcp_tool_permissions": permissions}},
    )
    assert updated.status_code == 200, updated.text


def _listing_on_both(gateway: Gateway, peer: Gateway, key: str, expected: set[str]) -> None:
    for worker in (gateway, peer):
        listing: Final = eventually(
            functools.partial(_granted_view, worker, key),
            functools.partial(_matches_grants, expected),
            seconds=15,
            return_last_on_timeout=True,
        )
        assert set(listing.tools) == expected, (worker.client.base_url, listing.raw)


def _multiply_outcome_on_both(gateway: Gateway, peer: Gateway, key: str, alias: str) -> tuple[Outcome, Outcome]:
    return (
        McpCaller(gateway, key, "mcp").call(f"{alias}-multiply", {"a": 2, "b": 3}),
        McpCaller(peer, key, "mcp").call(f"{alias}-multiply", {"a": 2, "b": 3}),
    )


def test_key_update_tool_permission_widen_narrow_and_clear_apply_on_both_workers(
    gateway: Gateway, peer: Gateway
) -> None:
    with mcp_peer() as upstream, gateway.scenario() as scenario:
        alias: Final = "perm" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, upstream, alias)
        key: Final = scenario.key(
            object_permission={"mcp_servers": [identity], "mcp_tool_permissions": {identity: ["add"]}}
        )
        add_only: Final = {f"{alias}-add"}
        all_tools: Final = {f"{alias}-add", f"{alias}-multiply", f"{alias}-fail"}
        upstream.drain()

        _listing_on_both(gateway, peer, key, add_only)
        denied: Final = _multiply_outcome_on_both(gateway, peer, key, alias)
        assert all(call.error is not None and call.text != "6" for call in denied), [call.raw for call in denied]
        assert tool_calls(upstream.drain()) == (), "a denied call reached the peer"

        _update_tool_permissions(gateway, key, identity, {identity: ["add", "multiply"]})
        _listing_on_both(gateway, peer, key, {f"{alias}-add", f"{alias}-multiply"})
        widened: Final = _multiply_outcome_on_both(gateway, peer, key, alias)
        assert [call.text for call in widened] == ["6", "6"], [call.raw for call in widened]

        _update_tool_permissions(gateway, key, identity, {identity: ["add"]})
        _listing_on_both(gateway, peer, key, add_only)
        upstream.drain()
        narrowed: Final = _multiply_outcome_on_both(gateway, peer, key, alias)
        assert all(call.error is not None and call.text != "6" for call in narrowed), [call.raw for call in narrowed]
        assert tool_calls(upstream.drain()) == (), "a revoked call reached the peer"

        _update_tool_permissions(gateway, key, identity, {})
        _listing_on_both(gateway, peer, key, all_tools)
        cleared: Final = _multiply_outcome_on_both(gateway, peer, key, alias)
        assert [call.text for call in cleared] == ["6", "6"], [call.raw for call in cleared]

        _update_tool_permissions(gateway, key, identity, {identity: ["add"]})
        _listing_on_both(gateway, peer, key, add_only)

        _update_tool_permissions(gateway, key, identity, None)
        _listing_on_both(gateway, peer, key, all_tools)
        nulled: Final = _multiply_outcome_on_both(gateway, peer, key, alias)
        assert [call.text for call in nulled] == ["6", "6"], [call.raw for call in nulled]


def _nonce_echo(params: JsonRpc) -> JsonRpc:
    return text_result(_STRINGS.validate_python(params["arguments"])["nonce"])


def _call_params(call: Mapping[str, object]) -> Mapping[str, object]:
    return _OBJECTS.validate_python(_OBJECTS.validate_python(call["body"])["params"])


def _listed(caller: McpCaller, name: str) -> None:
    listing: Final = eventually(caller.list_tools, lambda outcome: name in outcome.tools, seconds=45)
    assert listing.error is None, (caller.gateway.client.base_url, listing.raw)


def test_tool_calls_on_both_workers_stay_base_compatible_after_each_worker_lists(
    gateway: Gateway, peer: Gateway
) -> None:
    schema: Final = {"type": "object", "properties": {"nonce": {"type": "string"}}}
    tool: Final = ScriptedTool("echo", _nonce_echo, description="Echo the nonce back", input_schema=schema)
    with scripted_peer(tool) as upstream, gateway.scenario() as scenario:
        alias: Final = "compat" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, upstream, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        name: Final = f"{alias}-echo"
        first: Final = McpCaller(gateway, key, "mcp", alias)
        second: Final = McpCaller(peer, key, "mcp", alias)
        _listed(first, name)
        _listed(second, name)
        upstream.drain()
        nonces: Final = (uuid.uuid4().hex, uuid.uuid4().hex)
        outcomes: Final = (
            first.call(name, {"nonce": nonces[0]}),
            second.call(name, {"nonce": nonces[1]}),
            first.call(name, {"nonce": nonces[0]}),
        )
        assert [outcome.text for outcome in outcomes] == [nonces[0], nonces[1], nonces[0]], [o.raw for o in outcomes]
        params: Final = [_call_params(call) for call in tool_calls(upstream.drain())]
        assert [set(entry) - {"_meta"} for entry in params] == [{"name", "arguments"}] * 3, params
        assert [entry["name"] for entry in params] == ["echo"] * 3, params
        assert [entry["arguments"] for entry in params] == [
            {"nonce": nonces[0]},
            {"nonce": nonces[1]},
            {"nonce": nonces[0]},
        ], params
        rows: Final = eventually(
            lambda: read_rows(_SPEND_NONCES, (sha256(key.encode()).hexdigest(), "call_mcp_tool")),
            lambda found: len(found) >= 3,
            seconds=70,
        )
        assert sorted((str(row["status"]), str(row["nonce"])) for row in rows) == sorted(
            ("success", nonce) for nonce in (nonces[0], nonces[1], nonces[0])
        ), rows


_ENVELOPE_SPEND: Final = (
    "SELECT request_tags, metadata->'spend_logs_metadata' AS spend_logs_metadata,"
    " metadata->'mcp_tool_call_metadata' AS tool"
    ' FROM "LiteLLM_SpendLogs" WHERE api_key = %s AND call_type = %s ORDER BY "startTime"'
)


class EnvelopeText(BaseModel):
    type: str
    text: str
    annotations: None
    meta: None = Field(alias="_meta")


class EnvelopeResult(BaseModel):
    meta: None = Field(alias="_meta")
    content: list[EnvelopeText]
    structuredContent: dict[str, JsonValue]
    isError: bool
    resultType: str


class EnvelopeTool(BaseModel):
    name: str
    arguments: dict[str, JsonValue]
    mcp_server_name: str


class EnvelopeSpendRow(BaseModel):
    request_tags: list[str]
    spend_logs_metadata: dict[str, JsonValue]
    tool: EnvelopeTool


def _structured_result(params: JsonRpc) -> JsonRpc:
    order: Final = string_value(JSON_OBJECT.validate_python(params.get("arguments"))["order"])
    return {
        "content": [{"type": "text", "text": f"order {order} shipped"}],
        "structuredContent": {"order": order, "status": "shipped", "eta_days": 2},
        "isError": False,
    }


def test_rest_call_envelope_keeps_caller_metadata_forwarded_headers_and_structured_content(gateway: Gateway) -> None:
    with scripted_peer(ScriptedTool("track", _structured_result)) as peer, gateway.scenario() as scenario:
        alias: Final = "envelope" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias, auth_type="bearer_token")
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        tag: Final = "envelope-tag-" + uuid.uuid4().hex[:8]
        ticket: Final = "T-" + uuid.uuid4().hex[:8]
        cases: Final = (
            (
                {
                    f"x-mcp-{alias}-authorization": "Bearer per-server-token",
                    f"x-mcp-{alias}-x-tenant": "tenant-a",
                    "x-mcp-auth": "Bearer legacy-token",
                },
                {"authorization": "Bearer per-server-token", "x-tenant": "tenant-a"},
            ),
            ({"x-mcp-auth": "Bearer legacy-token"}, {"authorization": "Bearer legacy-token", "x-tenant": None}),
        )
        for index, (forwarded, expected) in enumerate(cases):
            order: Final = f"A-{index}"
            peer.drain()
            response = gateway.client.post(
                "/mcp-rest/tools/call",
                headers={"x-litellm-api-key": key, **forwarded},
                json={
                    "server_id": identity,
                    "name": "track",
                    "arguments": {"order": order},
                    "metadata": {"tags": [tag], "spend_logs_metadata": {"ticket": ticket}},
                },
            )
            assert response.status_code == 200, response.text
            assert EnvelopeResult.model_validate_json(response.content) == EnvelopeResult.model_validate(
                {
                    "_meta": None,
                    "content": [{"type": "text", "text": f"order {order} shipped", "annotations": None, "_meta": None}],
                    "structuredContent": {"order": order, "status": "shipped", "eta_days": 2},
                    "isError": False,
                    "resultType": "complete",
                }
            ), response.text
            calls: Final = tool_calls(peer.drain())
            assert len(calls) == 1, calls
            body: Final = _OBJECTS.validate_python(calls[0]["body"])
            assert body == {
                "jsonrpc": "2.0",
                "id": body["id"],
                "method": "tools/call",
                "params": {"name": "track", "arguments": {"order": order}, "_meta": {"progressToken": body["id"]}},
            }, calls
            assert isinstance(body["id"], int), body
            headers: Final = _STRINGS.validate_python(calls[0]["headers"])
            assert {name: headers.get(name) for name in ("authorization", "x-tenant")} == expected, headers
            assert sum("token" in value for value in headers.values()) == 1, headers
        rows: Final = eventually(
            lambda: read_rows(_ENVELOPE_SPEND, (sha256(key.encode()).hexdigest(), "call_mcp_tool")),
            lambda found: len(found) == 2,
            seconds=70,
        )
        for index, row in enumerate(rows):
            spend = EnvelopeSpendRow.model_validate(row)
            assert tag in spend.request_tags, row
            assert spend.spend_logs_metadata == {"ticket": ticket}, row
            assert spend.tool == EnvelopeTool(name="track", arguments={"order": f"A-{index}"}, mcp_server_name=alias), (
                row
            )
