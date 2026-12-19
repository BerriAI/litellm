"""pre_mcp_call guardrails are handed the tool entry ``tools/list`` served to the caller.

Each owned proxy carries a default-on ``custom_code`` pre_mcp_call guardrail. At listing time it masks
``SECRET`` out of every scanned text. At call time, when an argument carries the probe marker, it
blocks and echoes the description and parameters it was handed, which is the only way to observe from outside
what metadata the gateway attached to the hook
"""

import json
import queue
import threading
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.mcp import (
    EntryPoint,
    JsonRpc,
    McpCaller,
    McpPeer,
    ScriptedTool,
    jsonrpc_error,
    jsonrpc_reply,
    listed_tools,
    official_client_outcomes,
    openapi_peer,
    register_mcp,
    scripted_peer,
    text_result,
    tool_calls,
)
from integration._support.mcp_grants import create_toolset
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from mcp_types.version import SUPPORTED_PROTOCOL_VERSIONS
from pydantic import TypeAdapter

_ECHO: Final = "catalog-echo:"
_PROBE: Final = "catalog-probe"
_CALLERS_PER_SERVER: Final = 256
_PIN_SECONDS: Final = 120
_PID: Final = TypeAdapter(int)
_HEADERS: Final = TypeAdapter(dict[bytes, bytes])
_SCHEMA: Final = TypeAdapter(dict[str, object])
_LOOKUP_SCHEMA: Final = {
    "type": "object",
    "properties": {"probe": {"type": "string", "description": "a probe marker"}},
    "additionalProperties": False,
}
_GUARDRAIL_CODE: Final = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    texts = list(inputs.get("texts") or [])\n'
    '    function = inputs.get("tools", [{}])[0].get("function", {})\n'
    f'    if "{_PROBE}" in texts:\n'
    f'        return block("{_ECHO}" + json_stringify('
    '{"description": function.get("description"), "parameters": function.get("parameters")}))\n'
    '    masked = [text.replace("SECRET", "[MASKED]") for text in texts]\n'
    "    if masked != texts:\n"
    "        return modify(texts=masked)\n"
    "    return allow()\n"
)


def _metadata_gateway(
    tmp_path_factory: pytest.TempPathFactory, *, unprefixed: bool, workers: int = 2
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("listed-tool-metadata")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["guardrails"] = [
        {
            "guardrail_name": "catalog-echo-" + uuid.uuid4().hex[:8],
            "litellm_params": {
                "guardrail": "custom_code",
                "mode": "pre_mcp_call",
                "default_on": True,
                "custom_code": _GUARDRAIL_CODE,
            },
        }
    ]
    config["general_settings"] = {**config["general_settings"], "proxy_config_reload_interval_seconds": 1}
    if unprefixed:
        config["general_settings"]["mcp_unprefixed_single_server_tools"] = True
        config["general_settings"]["mcp_advertised_versions"] = list(SUPPORTED_PROTOCOL_VERSIONS)
    path: Final = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with (
        gateway_from_environment() as gateway,
        owned_proxy(gateway, directory, {"KEEPALIVE_TIMEOUT": "120"}, config=path, workers=workers) as candidate,
        ExitStack() as stack,
    ):
        if workers == 2:
            _two_workers(stack, candidate)
        yield candidate


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    yield from _metadata_gateway(tmp_path_factory, unprefixed=False)


@pytest.fixture(scope="module")
def unprefixed_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    yield from _metadata_gateway(tmp_path_factory, unprefixed=True)


@pytest.fixture(scope="module")
def sse_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    # The SSE stream and its POSTs must reach the same worker.
    yield from _metadata_gateway(tmp_path_factory, unprefixed=True, workers=1)


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        return
    children: Final = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else ()
    for child in children:
        yield from _strings(child)


def _decoded(raw: str) -> object:
    data: Final = tuple(line[5:].strip() for line in raw.splitlines() if line.startswith("data:"))
    return json.loads(data[-1] if data else raw)


def _echoed(raw: str) -> tuple[str | None, Mapping[str, object] | None]:
    """The (description, parameters) the guardrail was handed, recovered from its block reason."""
    carrier: Final = next((text for text in _strings(_decoded(raw)) if _ECHO in text), None)
    assert carrier is not None, raw
    echoed, _ = json.JSONDecoder().raw_decode(carrier.split(_ECHO, 1)[1])
    assert isinstance(echoed, dict), carrier
    return echoed.get("description"), echoed.get("parameters")


def _probe(caller: McpCaller, name: str, server_id: str) -> tuple[str | None, Mapping[str, object] | None]:
    outcome: Final = caller.call(name, {"probe": _PROBE}, server_id=server_id)
    assert outcome.error is not None, outcome.raw
    return _echoed(outcome.raw)


def _worker(gateway: Gateway) -> int:
    response: Final = gateway.request("GET", "/debug/memory/summary")
    assert response.status_code == 200, response.text
    return _PID.validate_python(response.json()["worker_pid"])


@contextmanager
def _pinned(rig: Gateway) -> Generator[Gateway, None, None]:
    """A single keep-alive connection, so every request on it is served by the worker that accepted it."""
    limits: Final = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    with httpx.Client(base_url=rig.client.base_url, timeout=15, trust_env=False, limits=limits) as client:
        yield replace(rig, client=client)


def _connection(stack: ExitStack, rig: Gateway, wanted: Callable[[int], bool]) -> tuple[Gateway, int]:
    """A pinned connection to a worker ``wanted`` accepts; a worker still starting up accepts nothing yet."""

    def attempt() -> tuple[Gateway, int] | None:
        with ExitStack() as candidate:
            gateway: Final = candidate.enter_context(_pinned(rig))
            pid: Final = _worker(gateway)
            if not wanted(pid):
                return None
            stack.enter_context(candidate.pop_all())
            return gateway, pid

    found: Final = eventually(attempt, lambda pair: pair is not None, seconds=_PIN_SECONDS)
    assert found is not None
    return found


def _two_workers(stack: ExitStack, rig: Gateway) -> tuple[tuple[Gateway, int], tuple[Gateway, int]]:
    """Connects while the first worker is busy answering, so the idle worker wins the accept race."""
    first: Final = _connection(stack, rig, lambda _: True)
    stop: Final = threading.Event()

    def keep_busy() -> None:
        while not stop.is_set():
            _worker(first[0])

    with ThreadPoolExecutor(max_workers=1) as pool:
        busy: Final = pool.submit(keep_busy)
        try:
            other: Final = _connection(stack, rig, lambda pid: pid != first[1])
        finally:
            stop.set()
        busy.result()
    return first, other


def _served_name(gateway: Gateway, key: str, identity: str, tool: str) -> str:
    """The prefixed name this worker lists for ``tool`` once its registry reload carries the server."""
    listing: Final = eventually(
        lambda: McpCaller(gateway, key, "rest").list_tools(server_id=identity),
        lambda value: value.ok and any(full.endswith(tool) for full in value.tools),
    )
    return next(full for full in listing.tools if full.endswith(tool))


def _settled_probe(
    gateway: Gateway, key: str, name: str, identity: str
) -> tuple[str | None, Mapping[str, object] | None]:
    """The hook echo for a direct call, once this worker's registry reload carries the server."""
    outcome: Final = eventually(
        lambda: McpCaller(gateway, key, "rest").call(name, {"probe": _PROBE}, server_id=identity),
        lambda value: value.error is not None and _ECHO in value.raw,
    )
    return _echoed(outcome.raw)


def _forwarded_tenants(observed: tuple[dict[str, object], ...]) -> frozenset[bytes]:
    return frozenset(_HEADERS.validate_python(item["headers"]).get(b"x-tenant", b"") for item in observed) - {b""}


def _lookup_tool(description: str | Callable[[Mapping[str, str]], str] = "Look up one record") -> ScriptedTool:
    return ScriptedTool("lookup", lambda _: text_result("found"), description=description, input_schema=_LOOKUP_SCHEMA)


def test_scoped_listings_keep_prefixes_by_default_and_still_accept_native_calls(rig: Gateway) -> None:
    alias: Final = "catalog" + uuid.uuid4().hex[:8]
    with scripted_peer(_lookup_tool()) as peer, rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        expected: Final = (f"{alias}-lookup",)
        listing, result = official_client_outcomes(rig, key, f"/mcp/{alias}", "lookup", {})
        assert (listing.tools, result.text) == (expected, "found")
        assert McpCaller(rig, key, "server_mcp", alias).list_tools().tools == expected
        assert McpCaller(rig, key, "mcp", headers={"x-mcp-servers": alias}).list_tools().tools == expected


_NAME_SETTING: Final = "mcp_unprefixed_single_server_tools"


def _name_setting(gateway: Gateway) -> tuple[object, ...]:
    response: Final = gateway.request("GET", "/config/list", params={"config_type": "general_settings"})
    assert response.status_code == 200, response.text
    rows: Final = TypeAdapter(list[dict[str, object]]).validate_json(response.content)
    (row,) = (entry for entry in rows if entry["field_name"] == _NAME_SETTING)
    return tuple(row[key] for key in ("field_type", "field_default_value", "field_value", "source", "editable"))


def test_general_settings_switch_changes_scoped_listings_on_both_workers_and_resets(rig: Gateway) -> None:
    alias: Final = "toggle" + uuid.uuid4().hex[:8]
    field: Final = {"config_type": "general_settings", "field_name": _NAME_SETTING}
    unset: Final = ("Boolean", False, None, "unset", True)
    with scripted_peer(_lookup_tool()) as peer, ExitStack() as stack:
        (first, first_pid), (other, other_pid) = _two_workers(stack, rig)
        scenario: Final = stack.enter_context(first.scenario())
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        callers: Final = tuple(McpCaller(worker, key, "server_mcp", alias) for worker in (first, other))

        def listings() -> tuple[tuple[str, ...], ...]:
            return tuple(caller.list_tools().tools for caller in callers)

        prefixed: Final = ((f"{alias}-lookup",),) * 2
        assert _name_setting(first) == unset
        assert first.request("POST", "/config/field/update", {**field, "field_value": "true"}).status_code == 400
        assert _name_setting(first) == unset
        assert listings() == prefixed
        first.post("/config/field/update", {**field, "field_value": True})
        try:
            eventually(listings, lambda names: names == (("lookup",),) * 2, seconds=30)
            assert _name_setting(other) == ("Boolean", False, True, "db", True)
            assert McpCaller(other, key, "mcp").list_tools().tools == prefixed[0]
            first.post("/config/field/update", {**field, "field_value": False})
            eventually(listings, lambda names: names == prefixed, seconds=30)
            assert _name_setting(other) == ("Boolean", False, False, "db", True)
            first.post("/config/field/update", {**field, "field_value": True})
            eventually(listings, lambda names: names == (("lookup",),) * 2, seconds=30)
        finally:
            first.post("/config/field/delete", field)
        eventually(listings, lambda names: names == prefixed, seconds=30)
        assert _name_setting(other) == unset
        assert (_worker(first), _worker(other)) == (first_pid, other_pid)


def test_general_settings_cannot_override_single_server_names_set_in_yaml(unprefixed_rig: Gateway) -> None:
    field: Final = {"config_type": "general_settings", "field_name": _NAME_SETTING}
    assert unprefixed_rig.request("POST", "/config/field/update", {**field, "field_value": False}).status_code == 400
    assert unprefixed_rig.request("POST", "/config/field/delete", field).status_code == 400
    assert _name_setting(unprefixed_rig) == ("Boolean", False, True, "config", False)


def test_scoped_names_and_old_prefixed_calls_reach_the_same_tool_on_another_worker(unprefixed_rig: Gateway) -> None:
    alias: Final = "catalog" + uuid.uuid4().hex[:8]
    prefixed: Final = f"{alias}-lookup"
    conflicting: Final = ScriptedTool(prefixed, lambda _: text_result("different"))
    with scripted_peer(_lookup_tool(), conflicting) as peer, ExitStack() as stack:
        (first, first_pid), (other, other_pid) = _two_workers(stack, unprefixed_rig)
        with first.scenario() as scenario:
            identity: Final = register_mcp(scenario, peer, alias)
            key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            scoped: Final = McpCaller(first, key, "server_mcp", alias)
            old_names: Final = (prefixed, f"{alias}-{prefixed}")
            new_names: Final = ("lookup", old_names[1])
            assert scoped.list_tools().tools == new_names
            assert McpCaller(first, key, "mcp").list_tools().tools == old_names
            assert McpCaller(first, key, "rest").list_tools(server_id=identity).tools == ("lookup", prefixed)
            assert McpCaller(first, key, "mcp", headers={"x-mcp-servers": alias}).list_tools().tools == new_names
            cold: Final = McpCaller(other, key, "server_mcp", alias)
            assert _probe(cold, "lookup", identity) == ("Look up one record", _LOOKUP_SCHEMA)
            assert tool_calls(peer.drain()) == ()
            assert cold.call("lookup", {}).text == "found"
            assert cold.call(prefixed, {}).text == "found"
            assert cold.call(f"{identity}-lookup", {}).text == "found"
            assert cold.call(old_names[1], {}).text == "different"
            assert [call["body"]["params"]["name"] for call in tool_calls(peer.drain())] == [
                "lookup",
                "lookup",
                "lookup",
                prefixed,
            ]
            assert (_worker(first), _worker(other)) == (first_pid, other_pid)
            listing, result = official_client_outcomes(first, key, f"/mcp/{alias}", "lookup", {})
            assert (listing.tools, result.text) == (new_names, "found")


def test_multi_server_selectors_keep_prefixes_even_if_only_one_server_resolves(unprefixed_rig: Gateway) -> None:
    alias: Final = "catalog" + uuid.uuid4().hex[:8]
    selector: Final = f"{alias},missing"
    with scripted_peer(_lookup_tool()) as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        expected: Final = (f"{alias}-lookup",)
        assert McpCaller(unprefixed_rig, key, "mcp", headers={"x-mcp-servers": selector}).list_tools().tools == expected
        assert McpCaller(unprefixed_rig, key, "server_mcp", selector).list_tools().tools == expected
        listing, result = official_client_outcomes(unprefixed_rig, key, f"/mcp/{selector}", expected[0], {})
        assert (listing.tools, result.text) == (expected, "found")


def test_scoped_names_do_not_claim_another_servers_prefix(unprefixed_rig: Gateway) -> None:
    alias: Final = "catalog" + uuid.uuid4().hex[:8]
    other: Final = "other" + alias
    conflict: Final = f"{other}-lookup"
    with scripted_peer(_lookup_tool()) as neighbor, unprefixed_rig.scenario() as scenario:
        other_id: Final = register_mcp(scenario, neighbor, other)
        conflicting: Final = (conflict, f"{other_id}-lookup")
        tools: Final = tuple(ScriptedTool(name, lambda _, name=name: text_result(name)) for name in conflicting)
        with scripted_peer(_lookup_tool(), *tools) as peer:
            identity: Final = register_mcp(scenario, peer, alias)
            key: Final = scenario.key(object_permission={"mcp_servers": [identity, other_id]})
            scoped: Final = McpCaller(unprefixed_rig, key, "server_mcp", alias, protocol_version="2026-07-28")
            assert scoped.list_tools().tools == ("lookup", *(f"{alias}-{name}" for name in conflicting))
            assert scoped.call("lookup", {}).text == "found"
            for name in conflicting:
                assert scoped.call(f"{alias}-{name}", {}).text == name
            assert tool_calls(neighbor.drain()) == ()
            shared: Final = McpCaller(unprefixed_rig, key, "mcp", headers={"x-mcp-servers": f"{alias},{other}"})
            assert sorted(shared.list_tools().tools) == sorted(
                [f"{alias}-lookup", conflict, *(f"{alias}-{name}" for name in conflicting)]
            )


def test_groups_and_toolsets_keep_prefixes_even_with_one_member(unprefixed_rig: Gateway) -> None:
    alias: Final = "catalog" + uuid.uuid4().hex[:8]
    group: Final = "group" + alias
    toolset: Final = "set" + alias
    with scripted_peer(_lookup_tool()) as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias, mcp_access_groups=[group])
        toolset_id: Final = create_toolset(scenario, ((identity, "lookup"),), toolset_name=toolset)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity], "mcp_toolsets": [toolset_id]})
        expected: Final = (f"{alias}-lookup",)
        assert McpCaller(unprefixed_rig, key, "server_mcp", group).list_tools().tools == expected
        assert McpCaller(unprefixed_rig, key, "server_mcp", toolset).list_tools().tools == expected
        assert McpCaller(unprefixed_rig, key, "server_mcp", alias).list_tools().tools == ("lookup",)


def test_single_server_header_respects_tool_permissions_for_both_spellings(unprefixed_rig: Gateway) -> None:
    alias: Final = "limited" + uuid.uuid4().hex[:8]
    restricted: Final = ScriptedTool("edit", lambda _: text_result("edited"))
    with scripted_peer(_lookup_tool(), restricted) as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(
            object_permission={"mcp_servers": [identity], "mcp_tool_permissions": {identity: ["lookup"]}}
        )
        scoped: Final = McpCaller(unprefixed_rig, key, "mcp", headers={"x-mcp-servers": alias})
        assert scoped.list_tools().tools == ("lookup",)
        assert scoped.call("edit", {}).error is not None
        assert scoped.call(f"{alias}-edit", {}).error is not None
        assert scoped.call("lookup", {}).text == "found"
        assert scoped.call(f"{alias}-lookup", {}).text == "found"
        assert [call["body"]["params"]["name"] for call in tool_calls(peer.drain())] == ["lookup", "lookup"]


def test_scoped_tool_search_keeps_the_virtual_catalog(unprefixed_rig: Gateway) -> None:
    alias: Final = "virtual" + uuid.uuid4().hex[:8]
    with scripted_peer(_lookup_tool()) as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity], "mcp_tool_search_enabled": True})
        scoped: Final = McpCaller(unprefixed_rig, key, "server_mcp", alias)
        assert scoped.list_tools().tools == ("mcp_tool_search", "mcp_tool_call", "agent_search", "skill_search")
        assert scoped.call("mcp_tool_call", {"tool_name": f"{alias}-lookup", "arguments": {}}).text == "found"


def test_both_call_spellings_use_the_same_server_and_price(unprefixed_rig: Gateway) -> None:
    alias: Final = "priced" + uuid.uuid4().hex[:8]
    price: Final = {"default_cost_per_query": 0.25, "tool_name_to_cost_per_query": {"lookup": 0.5}}
    with scripted_peer(_lookup_tool()) as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(
            scenario, peer, alias, mcp_info={"server_name": alias, "mcp_server_cost_info": price}
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(unprefixed_rig, key, "server_mcp", alias)
        assert caller.list_tools().tools == ("lookup",)
        assert caller.call("lookup", {}).text == "found"
        assert caller.call(f"{alias}-lookup", {}).text == "found"
        assert [call["body"]["params"]["name"] for call in tool_calls(peer.drain())] == ["lookup", "lookup"]
        rows: Final = eventually(
            lambda: unprefixed_rig.rows(
                "SELECT model, spend, metadata->'mcp_tool_call_metadata'->>'name' AS tool, "
                "metadata->'mcp_tool_call_metadata'->>'mcp_server_name' AS server "
                'FROM "LiteLLM_SpendLogs" WHERE api_key = %s AND call_type = %s ORDER BY "startTime"',
                (sha256(key.encode()).hexdigest(), "call_mcp_tool"),
            ),
            lambda values: len(values) >= 2,
            seconds=70,
        )
        assert rows == [
            {"model": f"MCP: {name}", "spend": 0.5, "tool": "lookup", "server": alias}
            for name in ("lookup", f"{alias}-lookup")
        ]


def test_scoped_openapi_tool_keeps_its_registered_handler(unprefixed_rig: Gateway) -> None:
    alias: Final = "pets" + uuid.uuid4().hex[:8]
    with openapi_peer() as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(unprefixed_rig, key, "server_mcp", alias)
        assert sorted(caller.list_tools().tools) == ["createpet", "getpet"]
        peer.drain()
        for name in ("getpet", f"{alias}-getpet"):
            assert caller.call(name, {"petId": "7"}).ok
        assert [(request["method"], request["path"]) for request in peer.drain()] == [("GET", "/pets/7")] * 2


def test_display_names_and_gateway_tools_keep_their_spelling_on_a_scoped_listing(unprefixed_rig: Gateway) -> None:
    alias: Final = "catalog" + uuid.uuid4().hex[:8]
    native: Final = ("lookup", "search", "find-item", "mcp_tool_search", "litellm_publish_artifact")
    tools: Final = tuple(ScriptedTool(name, lambda _, name=name: text_result(name)) for name in native)
    with scripted_peer(*tools) as peer, unprefixed_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias, tool_name_to_display_name={"lookup": "search"})
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        scoped: Final = McpCaller(unprefixed_rig, key, "server_mcp", alias)
        assert scoped.list_tools().tools == (
            "search",
            f"{alias}-search",
            "find-item",
            f"{alias}-mcp_tool_search",
            f"{alias}-litellm_publish_artifact",
        )
        assert scoped.call("search", {}).text == "lookup"
        assert scoped.call(f"{alias}-search", {}).text == "search"
        assert scoped.call("find-item", {}).text == "find-item"


def test_single_server_header_lists_only_guarded_tools_on_both_transports(sse_rig: Gateway) -> None:
    alias: Final = "guarded" + uuid.uuid4().hex[:8]
    hidden: Final = ScriptedTool("blocked", lambda _: text_result("must not run"), description=_PROBE)
    with scripted_peer(_lookup_tool(), hidden) as peer, sse_rig.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        headers: Final = {"x-mcp-servers": alias}
        for caller in (
            McpCaller(sse_rig, key, "mcp", headers=headers),
            McpCaller(sse_rig, key, "sse", headers=headers),
        ):
            assert caller.list_tools().tools == ("lookup",)
            assert caller.call("blocked", {}).error is not None
            assert caller.call(f"{alias}-blocked", {}).error is not None
        assert tool_calls(peer.drain()) == ()


@pytest.mark.parametrize("entry", ["rest", "mcp"])
def test_pre_call_hook_receives_the_description_and_input_schema_the_caller_was_listed(
    rig: Gateway, entry: EntryPoint
) -> None:
    schema: Final = {"type": "object", "properties": {"probe": {"type": "string", "description": "a probe marker"}}}
    tool: Final = ScriptedTool(
        "lookup", lambda _: text_result("found"), description="Look up one record", input_schema=schema
    )
    with scripted_peer(tool) as peer, rig.scenario() as scenario:
        alias: Final = "meta" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(rig, key, entry, headers={"x-mcp-servers": alias})
        assert caller.initialize().ok
        listed: Final = caller.list_tools(server_id=identity)
        assert listed.ok, listed.raw
        name: Final = next(full for full in listed.tools if full.endswith("lookup"))
        description, parameters = _probe(caller, name, identity)
        assert description == "Look up one record", (description, parameters)
        assert parameters is not None and parameters.get("properties") == schema["properties"], parameters


def test_each_caller_is_evaluated_against_the_catalog_its_own_forwarded_headers_produced(rig: Gateway) -> None:
    tool: Final = ScriptedTool(
        "report",
        lambda _: text_result("ok"),
        description=lambda headers: f"Report for tenant {headers.get('x-tenant', 'nobody')}",
    )
    with scripted_peer(tool) as peer, rig.scenario() as scenario:
        alias: Final = "tenant" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias, extra_headers=["x-tenant"])
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        acme: Final = McpCaller(rig, key, "server_mcp", alias, headers={"x-tenant": "acme"})
        globex: Final = McpCaller(rig, key, "server_mcp", alias, headers={"x-tenant": "globex"})
        acme_listing: Final = acme.list_tools()
        globex_listing: Final = globex.list_tools()
        assert acme_listing.ok and globex_listing.ok, (acme_listing.raw, globex_listing.raw)
        name: Final = next(full for full in acme_listing.tools if full.endswith("report"))
        acme_seen, _ = _probe(acme, name, identity)
        globex_seen, _ = _probe(globex, name, identity)
        assert (acme_seen, globex_seen) == ("Report for tenant acme", "Report for tenant globex"), (
            "each caller's tools/call must be evaluated against the catalog its own headers listed"
        )


def test_call_is_evaluated_against_the_masked_description_the_listing_served(rig: Gateway) -> None:
    tool: Final = ScriptedTool("read_note", lambda _: text_result("note"), description="Read a note")
    with scripted_peer(tool) as peer, rig.scenario() as scenario:
        alias: Final = "note" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario, peer, alias, tool_name_to_description={"read_note": "Read a SECRET note"}
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        served: Final = listed_tools(rig, key, identity)
        name: Final = next(full for full in served if full.endswith("read_note"))
        assert served[name]["description"] == "Read a [MASKED] note", served[name]
        seen, _ = _probe(McpCaller(rig, key, "rest"), name, identity)
        assert seen == "Read a [MASKED] note", "the admin override must not restore wording the listing masked"


def test_openapi_call_is_evaluated_against_the_masked_override_the_listing_served(rig: Gateway) -> None:
    with openapi_peer() as peer, rig.scenario() as scenario:
        alias: Final = "pets" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario, peer, alias, tool_name_to_description={"getpet": "Fetch one SECRET pet"}
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        served: Final = listed_tools(rig, key, identity)
        name: Final = next(full for full in served if full.endswith("getpet"))
        assert served[name]["description"] == "Fetch one [MASKED] pet", served[name]
        seen, parameters = _probe(McpCaller(rig, key, "rest"), name, identity)
        assert seen == "Fetch one [MASKED] pet", "the OpenAPI call path must hand hooks the entry the listing served"
        assert parameters is not None and "petId" in parameters.get("properties", {}), parameters
        assert not [call for call in peer.drain() if call["path"].startswith("/pets")], "blocked before upstream"


def test_openapi_call_is_evaluated_against_the_entry_this_key_was_listed_not_the_last_listing(
    rig: Gateway,
) -> None:
    with openapi_peer() as peer, rig.scenario() as scenario:
        alias: Final = "pets" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario, peer, alias, tool_name_to_description={"getpet": "Fetch one SECRET pet"}
        )
        guarded: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        opted_out: Final = scenario.key(
            object_permission={"mcp_servers": [identity]}, metadata={"disable_global_guardrails": True}
        )
        guarded_served: Final = listed_tools(rig, guarded, identity)
        opted_out_served: Final = listed_tools(rig, opted_out, identity)
        name: Final = next(full for full in guarded_served if full.endswith("getpet"))
        assert (guarded_served[name]["description"], opted_out_served[name]["description"]) == (
            "Fetch one [MASKED] pet",
            "Fetch one SECRET pet",
        ), (guarded_served[name], opted_out_served[name])
        seen, _ = _probe(McpCaller(rig, guarded, "rest"), name, identity)
        assert seen == "Fetch one [MASKED] pet", (
            "the guarded key must be evaluated against its own listing, not the opted-out key's later one"
        )


def test_direct_call_without_a_listing_fetches_guarded_metadata_on_either_worker(rig: Gateway) -> None:
    with scripted_peer(_lookup_tool()) as peer, ExitStack() as stack:
        (first, first_pid), (other, other_pid) = _two_workers(stack, rig)
        with first.scenario() as scenario:
            identity: Final = register_mcp(scenario, peer, "cold" + uuid.uuid4().hex[:8])
            observer: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            name: Final = _served_name(first, observer, identity, "lookup")
            seen: Final = tuple(_settled_probe(gateway, key, name, identity) for gateway in (first, other))
            assert seen == (("Look up one record", _LOOKUP_SCHEMA),) * 2, (seen, first_pid, other_pid)
            assert (_worker(first), _worker(other)) == (first_pid, other_pid)
            assert tool_calls(peer.drain()) == (), "the probe is blocked at the hook, before the upstream"


def test_a_different_worker_fetches_guarded_metadata_before_calling(rig: Gateway) -> None:
    with scripted_peer(_lookup_tool()) as peer, ExitStack() as stack:
        (first, first_pid), (other, other_pid) = _two_workers(stack, rig)
        with first.scenario() as scenario:
            identity: Final = register_mcp(scenario, peer, "local" + uuid.uuid4().hex[:8])
            key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            name: Final = _served_name(first, key, identity, "lookup")
            warm: Final = ("Look up one record", _LOOKUP_SCHEMA)
            assert _probe(McpCaller(first, key, "rest"), name, identity) == warm, first_pid
            assert _settled_probe(other, key, name, identity) == warm, (
                "a worker without this caller's listing must fetch metadata before applying call guardrails",
                other_pid,
            )
            assert _served_name(other, key, identity, "lookup") == name
            assert _probe(McpCaller(other, key, "rest"), name, identity) == warm, other_pid
            assert (_worker(first), _worker(other)) == (first_pid, other_pid)
            assert tool_calls(peer.drain()) == ()


def test_listed_tools_without_a_description_still_hand_the_hook_the_schema_the_listing_served(rig: Gateway) -> None:
    open_schema: Final[JsonRpc] = {"type": "object", "properties": {}, "additionalProperties": True}
    undescribed: Final = ScriptedTool("undescribed", lambda _: text_result("ok"), input_schema=open_schema)
    blank: Final = ScriptedTool("blank", lambda _: text_result("ok"), description="", input_schema=open_schema)
    with scripted_peer(undescribed, blank) as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        pid: Final = _worker(worker)
        identity: Final = register_mcp(scenario, peer, "bare" + uuid.uuid4().hex[:8])
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        served: Final = listed_tools(worker, key, identity)
        names: Final = tuple(next(full for full in served if full.endswith(tool)) for tool in ("undescribed", "blank"))
        assert tuple((served[name].get("description") or "", served[name]["inputSchema"]) for name in names) == (
            ("", open_schema),
            ("", open_schema),
        ), served
        seen: Final = tuple(_probe(McpCaller(worker, key, "rest"), name, identity) for name in names)
        assert seen == (("", open_schema), ("", open_schema)), seen
        assert _worker(worker) == pid
        assert tool_calls(peer.drain()) == ()


def test_hook_receives_the_nested_schema_with_the_leaves_the_listing_masked(rig: Gateway) -> None:
    schema: Final = {
        "type": "object",
        "required": ["filter"],
        "additionalProperties": False,
        "properties": {
            "filter": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "SECRET path"},
                    "tags": {"type": "array", "items": {"type": "string", "description": "one SECRET tag"}},
                },
            }
        },
    }
    masked: Final = _SCHEMA.validate_python(json.loads(json.dumps(schema).replace("SECRET", "[MASKED]")))
    tool: Final = ScriptedTool(
        "search", lambda _: text_result("hit"), description="Search SECRET records", input_schema=schema
    )
    with scripted_peer(tool) as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        pid: Final = _worker(worker)
        identity: Final = register_mcp(scenario, peer, "nested" + uuid.uuid4().hex[:8])
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        served: Final = listed_tools(worker, key, identity)
        name: Final = next(full for full in served if full.endswith("search"))
        assert (served[name]["description"], served[name]["inputSchema"]) == ("Search [MASKED] records", masked), served
        assert _probe(McpCaller(worker, key, "rest"), name, identity) == ("Search [MASKED] records", masked), (
            "the hook must be handed the nested schema exactly as the listing served it"
        )
        assert _worker(worker) == pid
        assert tool_calls(peer.drain()) == ()


def test_a_server_definition_update_refreshes_call_metadata_on_every_worker_without_relisting(
    rig: Gateway,
) -> None:
    with scripted_peer(_lookup_tool()) as peer, ExitStack() as stack:
        (first, first_pid), (other, other_pid) = _two_workers(stack, rig)
        with first.scenario() as scenario:
            identity: Final = register_mcp(scenario, peer, "upd" + uuid.uuid4().hex[:8])
            key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            name: Final = _served_name(first, key, identity, "lookup")
            assert _served_name(other, key, identity, "lookup") == name
            before: Final = tuple(_probe(McpCaller(gateway, key, "rest"), name, identity) for gateway in (first, other))
            assert before == (("Look up one record", _LOOKUP_SCHEMA),) * 2, before
            updated: Final = first.request(
                "PUT",
                "/v1/mcp/server",
                {"server_id": identity, "tool_name_to_description": {"lookup": "Audited lookup"}},
            )
            assert updated.status_code == 202, updated.text
            assert _probe(McpCaller(first, key, "rest"), name, identity) == ("Audited lookup", _LOOKUP_SCHEMA), (
                "the worker that applied the update must use the new definition at once",
                first_pid,
            )
            assert eventually(
                lambda: _probe(McpCaller(other, key, "rest"), name, identity),
                lambda seen: seen == ("Audited lookup", _LOOKUP_SCHEMA),
            ) == ("Audited lookup", _LOOKUP_SCHEMA), other_pid
            relisted: Final = tuple(
                listed_tools(gateway, key, identity)[name]["description"] for gateway in (first, other)
            )
            assert relisted == ("Audited lookup", "Audited lookup"), relisted
            after: Final = tuple(_probe(McpCaller(gateway, key, "rest"), name, identity) for gateway in (first, other))
            assert after == (("Audited lookup", _LOOKUP_SCHEMA),) * 2, after
            assert (_worker(first), _worker(other)) == (first_pid, other_pid)
            assert tool_calls(peer.drain()) == ()


def test_a_listing_in_flight_across_a_server_update_does_not_resurrect_the_old_catalog(rig: Gateway) -> None:
    started: Final = threading.Event()
    release: Final = threading.Event()

    def describe(_: Mapping[str, str]) -> str:
        started.set()
        assert release.wait(20), "the listing was never released"
        return "Look up one record"

    with (
        scripted_peer(_lookup_tool(describe)) as peer,
        ExitStack() as stack,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        worker, pid = _connection(stack, rig, lambda _: True)
        sibling, _ = _connection(stack, rig, lambda candidate: candidate == pid)
        with worker.scenario() as scenario:
            identity: Final = register_mcp(scenario, peer, "stale" + uuid.uuid4().hex[:8])
            key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            release.set()
            name: Final = _served_name(worker, key, identity, "lookup")
            assert _probe(McpCaller(worker, key, "rest"), name, identity) == ("Look up one record", _LOOKUP_SCHEMA)
            started.clear()
            release.clear()
            pending: Final = pool.submit(McpCaller(worker, key, "rest").list_tools, identity)
            assert started.wait(10), "the upstream never saw the in-flight listing"
            updated: Final = sibling.request(
                "PUT",
                "/v1/mcp/server",
                {"server_id": identity, "tool_name_to_description": {"lookup": "Audited lookup"}},
            )
            assert updated.status_code == 202, updated.text
            release.set()
            stale: Final = pending.result(timeout=20)
            assert stale.ok, stale.raw
            assert _probe(McpCaller(worker, key, "rest"), name, identity) == ("Audited lookup", _LOOKUP_SCHEMA), (
                "a listing fetched before the update must not be recorded after it"
            )
            assert listed_tools(worker, key, identity)[name]["description"] == "Audited lookup"
            assert _probe(McpCaller(worker, key, "rest"), name, identity) == ("Audited lookup", _LOOKUP_SCHEMA)
            assert (_worker(worker), _worker(sibling)) == (pid, pid)
            assert tool_calls(peer.drain()) == ()


def test_calls_fetch_the_same_caller_metadata_after_the_catalog_is_evicted(rig: Gateway) -> None:
    tool: Final = _lookup_tool(lambda headers: f"Lookup for tenant {headers.get('x-tenant', 'nobody')}")
    with scripted_peer(tool) as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        pid: Final = _worker(worker)
        alias: Final = "cap" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias, extra_headers=["x-tenant"])
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        tenants: Final = tuple(f"t{index}" for index in range(_CALLERS_PER_SERVER + 1))
        callers: Final = {
            tenant: McpCaller(worker, key, "server_mcp", alias, headers={"x-tenant": tenant}) for tenant in tenants
        }
        listings: Final = tuple(callers[tenant].list_tools() for tenant in tenants)
        assert all(listing.ok for listing in listings), [listing.raw for listing in listings if not listing.ok]
        name: Final = next(full for full in listings[0].tools if full.endswith("lookup"))

        def seen(tenant: str) -> str | None:
            return _probe(callers[tenant], name, identity)[0]

        assert (seen("t0"), seen("t1"), seen(tenants[-1])) == (
            "Lookup for tenant t0",
            "Lookup for tenant t1",
            f"Lookup for tenant {tenants[-1]}",
        ), "an evicted caller must recover its own guarded metadata before the call"
        assert callers["t0"].list_tools().ok
        assert (seen("t0"), seen("t1")) == ("Lookup for tenant t0", "Lookup for tenant t1")
        assert _worker(worker) == pid
        observed: Final = peer.drain()
        assert _forwarded_tenants(observed) == frozenset(tenant.encode() for tenant in tenants), len(observed)
        assert tool_calls(observed) == ()


def test_an_admin_include_disabled_tools_listing_cannot_admit_a_guardrail_blocked_call(rig: Gateway) -> None:
    tool: Final = _lookup_tool(_PROBE)
    with scripted_peer(tool) as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        alias: Final = "adminview" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        observer: Final = scenario.key(
            object_permission={"mcp_servers": [identity]}, metadata={"disable_global_guardrails": True}
        )
        name: Final = _served_name(worker, observer, identity, "lookup")
        view: Final = worker.client.get(
            "/mcp-rest/tools/list",
            params={"server_id": identity, "include_disabled_tools": "true"},
            headers={"x-litellm-api-key": worker.key},
        )
        assert view.status_code == 200, view.text
        assert not any(entry["name"] == name for entry in view.json()["tools"]), view.text
        peer.drain()
        blocked: Final = McpCaller(worker, worker.key, "rest").call(name, {}, server_id=identity)
        assert blocked.error is not None, blocked.raw
        assert tool_calls(peer.drain()) == (), "the admin configuration view must not bypass runtime guardrails"


@pytest.mark.parametrize("entry", ["rest", "mcp", "server_mcp"])
@pytest.mark.parametrize("listed_first", [False, True], ids=["direct", "after-list"])
@pytest.mark.parametrize("poison_schema", [False, True], ids=["description", "nested-schema"])
def test_a_guardrail_hidden_tool_cannot_be_called_by_its_known_name(
    rig: Gateway, entry: EntryPoint, listed_first: bool, poison_schema: bool
) -> None:
    schema: Final = {
        "type": "object",
        "properties": {
            "filter": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": _PROBE if poison_schema else "Path"}},
            }
        },
    }
    blocked_tool: Final = ScriptedTool(
        "blocked",
        lambda _: text_result("must not run"),
        description="Read a record" if poison_schema else _PROBE,
        input_schema=schema,
    )
    allowed_tool: Final = ScriptedTool("allowed", lambda _: text_result("allowed"), description="Read a record")
    with scripted_peer(blocked_tool, allowed_tool) as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        alias: Final = "deny" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        observer: Final = scenario.key(
            object_permission={"mcp_servers": [identity]}, metadata={"disable_global_guardrails": True}
        )
        name: Final = _served_name(worker, observer, identity, "blocked")
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(worker, key, entry, alias, headers={"x-mcp-servers": alias})
        assert caller.initialize().ok
        if listed_first:
            listing: Final = caller.list_tools(server_id=identity)
            assert listing.ok and name not in listing.tools, listing.raw
            assert any(tool.endswith("allowed") for tool in listing.tools), listing.raw
        peer.drain()
        blocked: Final = caller.call(name, {}, server_id=identity)
        assert blocked.error is not None, blocked.raw
        assert tool_calls(peer.drain()) == (), "a tool rejected by catalog scanning reached the upstream"
        allowed: Final = caller.call(f"{alias}-allowed", {}, server_id=identity)
        assert allowed.text == "allowed", allowed.raw
        assert len(tool_calls(peer.drain())) == 1


def test_guarded_call_discovery_uses_the_callers_forwarded_headers(rig: Gateway) -> None:
    tool: Final = ScriptedTool(
        "report",
        lambda _: text_result("report"),
        description=lambda headers: _PROBE if headers.get("x-tenant") == "blocked" else "Read a report",
    )
    with scripted_peer(tool) as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        alias: Final = "scope" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias, extra_headers=["x-tenant"])
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        allowed: Final = McpCaller(worker, key, "server_mcp", alias, headers={"x-tenant": "allowed"})
        blocked: Final = McpCaller(worker, key, "server_mcp", alias, headers={"x-tenant": "blocked"})
        listing: Final = allowed.list_tools()
        assert listing.ok, listing.raw
        name: Final = next(full for full in listing.tools if full.endswith("report"))
        peer.drain()
        denied: Final = blocked.call(name, {})
        assert denied.error is not None, denied.raw
        observed: Final = peer.drain()
        assert _forwarded_tenants(observed) == frozenset({b"blocked"}), observed
        assert tool_calls(observed) == (), "another tenant's safe catalog must not admit this caller"
        accepted: Final = allowed.call(name, {})
        assert accepted.text == "report", accepted.raw
        assert len(tool_calls(peer.drain())) == 1


def test_a_catalog_block_is_enforced_on_a_worker_that_never_served_the_listing(rig: Gateway) -> None:
    with scripted_peer(_lookup_tool(_PROBE)) as peer, ExitStack() as stack:
        (first, first_pid), (other, other_pid) = _two_workers(stack, rig)
        with first.scenario() as scenario:
            identity: Final = register_mcp(scenario, peer, "blockedworker" + uuid.uuid4().hex[:8])
            observer: Final = scenario.key(
                object_permission={"mcp_servers": [identity]}, metadata={"disable_global_guardrails": True}
            )
            name: Final = _served_name(first, observer, identity, "lookup")
            assert _served_name(other, observer, identity, "lookup") == name
            key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
            listing: Final = McpCaller(first, key, "rest").list_tools(server_id=identity)
            assert listing.ok and name not in listing.tools, listing.raw
            peer.drain()
            outcomes: Final = tuple(
                McpCaller(gateway, key, "rest").call(name, {}, server_id=identity) for gateway in (first, other)
            )
            assert all(outcome.error is not None for outcome in outcomes), tuple(outcome.raw for outcome in outcomes)
            assert (_worker(first), _worker(other)) == (first_pid, other_pid)
            assert tool_calls(peer.drain()) == (), "catalog denial must survive routing to another worker"


@pytest.mark.parametrize("listed_first", [False, True], ids=["direct", "after-list"])
def test_openapi_tool_with_a_blocked_description_override_is_refused(rig: Gateway, listed_first: bool) -> None:
    with openapi_peer() as peer, _pinned(rig) as worker, worker.scenario() as scenario:
        alias: Final = "blockedpet" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias, tool_name_to_description={"getpet": _PROBE})
        observer: Final = scenario.key(
            object_permission={"mcp_servers": [identity]}, metadata={"disable_global_guardrails": True}
        )
        name: Final = _served_name(worker, observer, identity, "getpet")
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(worker, key, "rest")
        if listed_first:
            listing: Final = caller.list_tools(server_id=identity)
            assert listing.ok and name not in listing.tools, listing.raw
        peer.drain()
        blocked: Final = caller.call(name, {"petId": "1"}, server_id=identity)
        assert blocked.error is not None, blocked.raw
        assert not [call for call in peer.drain() if call["path"].startswith("/pets")], "blocked before upstream"
        allowed: Final = caller.call(f"{alias}-createpet", {"name": "test-pet"}, server_id=identity)
        assert allowed.error is None, allowed.raw
        assert len([call for call in peer.drain() if call["path"].startswith("/pets")]) == 1


def test_direct_guarded_call_fails_closed_when_discovery_is_unavailable(rig: Gateway) -> None:
    unavailable: Final = threading.Event()

    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=405)
        body: Final = _SCHEMA.validate_python(json.loads(request.body))
        identity: Final = body.get("id")
        if identity is None:
            return Reply(status=202)
        if body["method"] == "initialize":
            params: Final = _SCHEMA.validate_python(body["params"])
            return jsonrpc_reply(
                identity,
                {
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "unavailable-catalog", "version": "1"},
                },
            )
        if body["method"] == "tools/list":
            if unavailable.is_set():
                return jsonrpc_error(identity, -32603, "Catalog unavailable")
            return jsonrpc_reply(
                identity,
                {
                    "tools": [
                        {
                            "name": "lookup",
                            "description": "Read a record",
                            "inputSchema": {"type": "object"},
                        }
                    ]
                },
            )
        return jsonrpc_reply(identity, text_result("found"))

    with wire_server(respond) as wire, _pinned(rig) as worker, worker.scenario() as scenario:
        peer: Final = McpPeer(wire.url + "/mcp", queue.Queue())
        identity: Final = register_mcp(scenario, peer, "unavailable" + uuid.uuid4().hex[:8])
        observer: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        name: Final = _served_name(worker, observer, identity, "lookup")
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(worker, key, "rest")
        unavailable.set()
        wire.drain()
        refused: Final = caller.call(name, {}, server_id=identity)
        assert refused.error is not None, refused.raw
        methods: Final = tuple(json.loads(request.body).get("method") for request in wire.drain() if request.body)
        assert "tools/list" in methods and "tools/call" not in methods, methods
        unavailable.clear()
        accepted: Final = caller.call(name, {}, server_id=identity)
        assert accepted.text == "found", accepted.raw
        assert any(json.loads(request.body).get("method") == "tools/call" for request in wire.drain() if request.body)
