import asyncio
import json
import queue
import time
import uuid
from collections.abc import Generator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    object_value,
)
from integration._support.database import read_rows
from integration._support.mcp import (
    ENTRY_POINTS,
    EntryPoint,
    JsonRpcFailure,
    McpCaller,
    McpPeer,
    Outcome,
    ScriptedTool,
    mcp_peer,
    register_mcp,
    scripted_peer,
    slow_tool,
    text_result,
    tool_calls,
)
from integration._support.process import owned_proxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import JsonValue
from sse_starlette.sse import EventSourceResponse

pytestmark: Final = pytest.mark.shares_worker_state

DEFAULT_COST: Final = 0.25
ADD_COST: Final = 0.5
FORBIDDEN: Final = "forbidden-integration-word"
SPEND_ROWS: Final = (
    'SELECT call_type, model, spend, status, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s ORDER BY "startTime"'
)


def _digest(key: str) -> str:
    return sha256(key.encode()).hexdigest()


def _rows(key: str, count: int) -> list[dict[str, JsonValue]]:
    return eventually(lambda: read_rows(SPEND_ROWS, (_digest(key),)), lambda rows: len(rows) >= count, seconds=70)


def _priced_server(scenario: Scenario, peer: McpPeer, alias: str) -> str:
    return register_mcp(
        scenario,
        peer,
        alias,
        mcp_info={
            "server_name": alias,
            "mcp_server_cost_info": {
                "default_cost_per_query": DEFAULT_COST,
                "tool_name_to_cost_per_query": {"add": ADD_COST},
            },
        },
    )


def _tool_metadata(row: dict[str, JsonValue]) -> dict[str, JsonValue]:
    metadata: Final = row["metadata"]
    assert isinstance(metadata, dict), row
    tool: Final = metadata.get("mcp_tool_call_metadata")
    assert isinstance(tool, dict), metadata
    return tool


def _call(caller: McpCaller, name: str, arguments: dict[str, object], entry: EntryPoint, identity: str) -> Outcome:
    return caller.call(name, arguments, identity if entry == "rest" else None)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_each_tool_call_writes_one_spend_row_with_server_tool_and_configured_cost(
    gateway: Gateway, entry: EntryPoint
) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "acct" + uuid.uuid4().hex[:8]
        identity: Final = _priced_server(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(gateway, key, entry, alias)
        peer.drain()
        assert _call(caller, f"{alias}-add", {"a": 2, "b": 3}, entry, identity).text == "5"
        assert _call(caller, f"{alias}-multiply", {"a": 2, "b": 3}, entry, identity).text == "6"
        assert len(tool_calls(peer.drain())) == 2
        rows: Final = [row for row in _rows(key, 2) if row["call_type"] == "call_mcp_tool"]
        assert len(rows) == 2, rows
        by_tool: Final = {_tool_metadata(row)["name"]: row for row in rows}
        assert set(by_tool) == {"add", "multiply"}, rows
        assert float(str(by_tool["add"]["spend"])) == pytest.approx(ADD_COST)
        assert float(str(by_tool["multiply"]["spend"])) == pytest.approx(DEFAULT_COST)
        for row in rows:
            assert _tool_metadata(row)["mcp_server_name"] == alias, row
            assert row["model"] == f"MCP: {alias}-{_tool_metadata(row)['name']}", row
        later: Final = read_rows(SPEND_ROWS, (_digest(key),))
        assert len([row for row in later if row["call_type"] == "call_mcp_tool"]) == 2, later


def test_key_spend_and_key_max_budget_count_mcp_tool_calls(gateway: Gateway) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "budget" + uuid.uuid4().hex[:8]
        identity: Final = _priced_server(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]}, max_budget=ADD_COST / 2)
        caller: Final = McpCaller(gateway, key, "mcp", alias)
        assert caller.call(f"{alias}-add", {"a": 2, "b": 3}).text == "5"
        info: Final = eventually(
            lambda: gateway.client.get("/key/info", params={"key": key}, headers={"x-litellm-api-key": gateway.key}),
            lambda response: response.status_code == 200 and float(response.json()["info"]["spend"]) > 0,
            seconds=70,
        )
        assert float(info.json()["info"]["spend"]) == pytest.approx(ADD_COST)
        eventually(
            lambda: caller.call(f"{alias}-add", {"a": 2, "b": 3}),
            lambda outcome: outcome.error is not None,
            seconds=70,
        )
        peer.drain()
        denied: Final = caller.call(f"{alias}-add", {"a": 2, "b": 3})
        assert denied.error is not None and "budget" in str(denied.raw).lower(), denied.raw
        assert tool_calls(peer.drain()) == (), "over-budget call reached the peer"


@contextmanager
def _content_filter(gateway: Gateway, mode: str) -> Iterator[str]:
    name: Final = "filter" + uuid.uuid4().hex[:8]
    created: Final = gateway.client.post(
        "/guardrails",
        headers={"x-litellm-api-key": gateway.key},
        json={
            "guardrail": {
                "guardrail_name": name,
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": mode,
                    "default_on": True,
                    "blocked_words": [{"keyword": FORBIDDEN, "action": "BLOCK"}],
                },
            }
        },
    )
    assert created.status_code == 200, created.text
    identity: Final = created.json()["guardrail_id"]
    try:
        yield name
    finally:
        deleted: Final = gateway.client.delete(f"/guardrails/{identity}", headers={"x-litellm-api-key": gateway.key})
        assert deleted.status_code == 200, deleted.text


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_pre_mcp_call_guardrail_blocks_before_the_peer_and_still_logs_spend(
    gateway: Gateway, entry: EntryPoint
) -> None:
    with _content_filter(gateway, "pre_mcp_call"), mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "guard" + uuid.uuid4().hex[:8]
        identity: Final = _priced_server(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(gateway, key, entry, alias)
        peer.drain()
        clean: Final = _call(caller, f"{alias}-add", {"a": 2, "b": 3}, entry, identity)
        assert clean.text == "5", clean.raw
        blocked: Final = _call(caller, f"{alias}-add", {"a": 1, "b": FORBIDDEN}, entry, identity)
        assert blocked.error is not None, f"guardrail-blocked call succeeded: {blocked.raw}"
        assert FORBIDDEN in str(blocked.raw) or "blocked" in str(blocked.raw).lower(), blocked.raw
        assert len(tool_calls(peer.drain())) == 1, "blocked call reached the peer"
        rows: Final = [row for row in _rows(key, 2) if row["call_type"] == "call_mcp_tool"]
        assert len(rows) == 2, rows
        failures: Final = [row for row in rows if row["status"] == "failure"]
        assert len(failures) == 1, rows
        assert failures[0]["model"] == f"MCP: {alias}-add", failures[0]
        assert _tool_metadata(failures[0])["mcp_server_name"] == alias, failures[0]


def test_guardrail_blocked_call_never_reaches_peer_through_the_official_client(gateway: Gateway) -> None:
    with _content_filter(gateway, "pre_mcp_call"), mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "guardsdk" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(gateway, key, "server_mcp", alias)
        peer.drain()
        blocked: Final = caller.call(f"{alias}-add", {"a": 1, "b": FORBIDDEN})
        assert blocked.error is not None, blocked.raw
        assert tool_calls(peer.drain()) == ()
        allowed: Final = caller.call(f"{alias}-add", {"a": 4, "b": 5})
        assert allowed.text == "9", allowed.raw
        assert len(tool_calls(peer.drain())) == 1


def test_guardrail_removal_stops_blocking_without_restart(gateway: Gateway) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "guardoff" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(gateway, key, "mcp", alias)
        with _content_filter(gateway, "pre_mcp_call"):
            assert caller.call(f"{alias}-add", {"a": 1, "b": FORBIDDEN}).error is not None
        peer.drain()
        eventually(
            lambda: (caller.call(f"{alias}-add", {"a": 1, "b": FORBIDDEN}), tool_calls(peer.drain()))[1],
            lambda calls: len(calls) >= 1,
            seconds=40,
        )


MASK_ME: Final = "mask-integration-secret"
MASKED: Final = "[MASKED]"
COUNT_MISMATCH: Final = "count-mismatch-marker"
LOOKUP_DESCRIPTION: Final = "Look up one record"
LOOKUP_SCHEMA: Final = {
    "type": "object",
    "properties": {"record": {"type": "string", "description": "record identifier"}},
}
SPEND_ROW: Final = 'SELECT status, metadata FROM "LiteLLM_SpendLogs" WHERE request_id = %s'
_RECORDER_CODE: Final = """\
import os

import httpx
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth

SINK = "{sink}/native"


def _record(stage, data, call_type):
    logging_obj = data.get("litellm_logging_obj")
    return {{
        "stage": stage,
        "pid": os.getpid(),
        "call_type": call_type,
        "litellm_call_id": None if logging_obj is None else logging_obj.litellm_call_id,
        "messages": data.get("messages"),
        "mcp_tool_name": data.get("mcp_tool_name"),
        "mcp_arguments": data.get("mcp_arguments"),
        "mcp_tool_description": data.get("mcp_tool_description"),
        "mcp_input_schema": data.get("mcp_input_schema"),
    }}


async def _post(record):
    async with httpx.AsyncClient(timeout=5) as client:
        await client.post(SINK, json=record)


class ResponseHeaderRecorder(CustomLogger):
    async def async_post_call_response_headers_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: dict[str, str] | None = None,
    ) -> dict[str, str] | None:
        headers = request_headers or {{}}
        mode = headers.get("x-integration-callback")
        trace = headers.get("x-integration-trace")
        await _post(
            {{
                "stage": "response_headers",
                "pid": os.getpid(),
                "model": data.get("model"),
                "user_api_key": (data.get("metadata") or {{}}).get("user_api_key"),
                "caller": user_api_key_dict.api_key,
                "trace": trace,
                "data_keys": sorted(data),
                "response": None if response is None else response.model_dump(mode="json"),
            }}
        )
        if mode == "raise":
            raise RuntimeError("response headers callback failed")
        if mode == "none":
            return None
        if mode == "echo":
            return {{"x-custom-header": str(trace)}}
        if mode == "unsafe":
            return {{
                "x-custom-header": "custom-value",
                "content-type": "text/plain",
                "set-cookie": "callback=1",
                "access-control-allow-origin": "*",
            }}
        if mode == "crlf":
            return {{"x-custom-header": "custom-value", "x-callback-split": "a\\r\\nSet-Cookie: injected=1"}}
        if mode == "non_string":
            return {{"x-custom-header": "custom-value", "x-callback-count": 5}}
        if mode == "duplicate":
            return {{"x-custom-header": "custom-value", "cache-control": "callback"}}
        if mode == "invalid":
            return {{
                "x-custom-header": " custom-value\\t",
                "x-callback-del": "a\\x7fb",
                "x-callback bad": "v",
                "x-callback-\\u20ac": "v",
                "x-callback-utf8": "\\u4e2d\\u6587",
            }}
        if mode == "non_str_name":
            return {{"x-custom-header": "custom-value", 5: "x", b"x-callback-bytes": "v"}}
        if mode == "obs_text":
            return {{"x-custom-header": "custom-value", "x-callback-obs-text": "caf\\u00e9"}}
        if mode == "case_pair":
            return {{"x-custom-header": "custom-value", "Retry-After": "20"}}
        return {{"x-custom-header": "custom-value"}}


class LaterResponseHeaders(CustomLogger):
    async def async_post_call_response_headers_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: dict[str, str] | None = None,
    ) -> dict[str, str] | None:
        if (request_headers or {{}}).get("x-integration-callback") == "case_pair":
            return {{"retry-after": "60"}}
        return None


class HookRecorder(ResponseHeaderRecorder):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        await _post(_record("pre", data, call_type))

    async def async_moderation_hook(self, data, user_api_key_dict, call_type):
        await _post(_record("during", data, call_type))

    async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
        await _post(
            {{
                "stage": "post",
                "pid": os.getpid(),
                "litellm_call_id": kwargs.get("litellm_call_id"),
                "tool": kwargs.get("mcp_tool_call_metadata"),
                "content": [item.model_dump() for item in response_obj.mcp_tool_call_response],
            }}
        )


class SinkGuardrail(CustomGuardrail):
    def __init__(self, api_base, **kwargs):
        super().__init__(**kwargs)
        self.api_base = api_base

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        payload = {{
            "pid": os.getpid(),
            "input_type": input_type,
            "litellm_call_id": None if logging_obj is None else logging_obj.litellm_call_id,
            "texts": inputs.get("texts"),
            "tools": inputs.get("tools"),
            "structured_messages": inputs.get("structured_messages"),
            "mcp_tool_name": request_data.get("mcp_tool_name"),
        }}
        async with httpx.AsyncClient(timeout=5) as client:
            verdict = (await client.post(self.api_base, json=payload)).json()
        return {{**inputs, "texts": verdict["texts"]}}


recorder = HookRecorder()
headers_only = ResponseHeaderRecorder()
later = LaterResponseHeaders()
"""


@dataclass(frozen=True, slots=True)
class Sunk:
    target: str
    body: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class HooksRig:
    gateway: Gateway
    sibling: Gateway
    sink: Wire
    guardrail: str

    def sunk(self) -> tuple[Sunk, ...]:
        return tuple(Sunk(request.target, JSON_OBJECT.validate_json(request.body)) for request in self.sink.drain())


def _guardrail_sink(request: Request) -> Reply:
    if not request.target.startswith("/guardrail"):
        return Reply()
    texts: Final = JSON_OBJECT.validate_json(request.body).get("texts")
    assert isinstance(texts, list), texts
    masked: Final = [str(text).replace(MASK_ME, MASKED) for text in texts]
    extra: Final = ["extra"] if any(COUNT_MISMATCH in text for text in masked) else []
    return Reply(body=json.dumps({"texts": [*masked, *extra]}).encode())


@pytest.fixture(scope="module")
def hooks_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[HooksRig]:
    directory: Final = tmp_path_factory.mktemp("guardrail-payloads")
    guardrail: Final = "sink" + uuid.uuid4().hex[:8]
    with wire_server(_guardrail_sink) as sink:
        (directory / "hook_recorder.py").write_text(_RECORDER_CODE.format(sink=sink.url))
        config: Final = JSON_OBJECT.validate_python(
            yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        )
        config["guardrails"] = [
            {
                "guardrail_name": guardrail,
                "litellm_params": {
                    "guardrail": "hook_recorder.SinkGuardrail",
                    "mode": ["pre_mcp_call", "post_mcp_call"],
                    "default_on": True,
                    "api_base": f"{sink.url}/guardrail",
                },
            }
        ]
        config["litellm_settings"] = {
            **object_value(config["litellm_settings"]),
            "callbacks": ["hook_recorder.recorder", "hook_recorder.later"],
        }
        path: Final = directory / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            gateway_from_environment() as gateway,
            owned_proxy(gateway, directory, {"KEEPALIVE_TIMEOUT": "120"}, config=path, workers=2) as candidate,
            owned_proxy(gateway, directory, {}, config=path) as sibling,
        ):
            yield HooksRig(candidate, sibling, sink, guardrail)


def _worker(gateway: Gateway) -> int:
    response: Final = gateway.client.get("/debug/memory/summary", headers={"x-litellm-api-key": gateway.key})
    assert response.status_code == 200, response.text
    worker: Final = JSON_OBJECT.validate_json(response.content)["worker_pid"]
    assert isinstance(worker, int), response.text
    return worker


@contextmanager
def _pinned(gateway: Gateway) -> Generator[tuple[Gateway, int], None, None]:
    limits: Final = httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=120)
    with httpx.Client(base_url=gateway.client.base_url, timeout=15, trust_env=False, limits=limits) as client:
        pinned: Final = Gateway(client, gateway.key, gateway.upstream_url)
        yield pinned, _worker(pinned)


def _lookup_tool(result: str = "found") -> ScriptedTool:
    return ScriptedTool(
        "lookup", lambda _: text_result(result), description=LOOKUP_DESCRIPTION, input_schema=LOOKUP_SCHEMA
    )


def _generic(sunk: tuple[Sunk, ...], input_type: str) -> tuple[dict[str, JsonValue], ...]:
    return tuple(item.body for item in sunk if item.target == "/guardrail" and item.body["input_type"] == input_type)


def _native(sunk: tuple[Sunk, ...], stage: str) -> tuple[dict[str, JsonValue], ...]:
    return tuple(item.body for item in sunk if item.target == "/native" and item.body["stage"] == stage)


def _only(records: tuple[dict[str, JsonValue], ...]) -> dict[str, JsonValue]:
    assert len(records) == 1, records
    return records[0]


def _scan(sunk: tuple[Sunk, ...], call_id: JsonValue) -> dict[str, JsonValue]:
    return _only(tuple(record for record in _generic(sunk, "request") if record["litellm_call_id"] == call_id))


def _texts(content: JsonValue) -> list[JsonValue]:
    assert isinstance(content, list), content
    return [object_value(item)["text"] for item in content]


def _has_lookup(listing: Outcome) -> bool:
    return any(tool.endswith("lookup") for tool in listing.tools)


def _spend_row(call_id: JsonValue) -> dict[str, JsonValue]:
    assert isinstance(call_id, str), call_id
    rows: Final = eventually(lambda: read_rows(SPEND_ROW, (call_id,)), lambda found: len(found) == 1, seconds=70)
    return rows[0]


def _synthetic_message(name: str, arguments: Mapping[str, str]) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"Tool: {name}\nArguments: {dict(arguments)}"}]


def test_generic_sink_and_native_hooks_receive_listed_metadata_on_typed_keys_with_the_message_bytes_unchanged(
    hooks_rig: HooksRig,
) -> None:
    with (
        scripted_peer(_lookup_tool()) as peer,
        _pinned(hooks_rig.gateway) as (pinned, worker),
        pinned.scenario() as scenario,
    ):
        alias: Final = "payload" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(pinned, key, "mcp", headers={"x-mcp-servers": alias})
        assert eventually(caller.initialize, lambda outcome: outcome.ok, seconds=30).ok
        hooks_rig.sunk()
        listed: Final = eventually(caller.list_tools, _has_lookup, seconds=30)
        name: Final = next(tool for tool in listed.tools if tool.endswith("lookup"))
        scans: Final = _generic(hooks_rig.sunk(), "request")
        assert scans and all(scan["texts"] == [LOOKUP_DESCRIPTION, "record identifier"] for scan in scans), scans
        arguments: Final = {"record": "r-1"}
        outcome: Final = caller.call(name, arguments)
        assert outcome.text == "found", outcome.raw
        assert _worker(pinned) == worker
        sunk: Final = hooks_rig.sunk()
        pre: Final = _only(_native(sunk, "pre"))
        call_id: Final = pre["litellm_call_id"]
        generic: Final = _scan(sunk, call_id)
        assert generic["texts"] == [LOOKUP_DESCRIPTION, "record identifier", "r-1"], generic
        assert generic["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": LOOKUP_DESCRIPTION,
                    "parameters": {**LOOKUP_SCHEMA, "additionalProperties": False},
                    "strict": False,
                },
            }
        ], generic
        response: Final = _only(_generic(sunk, "response"))
        assert (response["texts"], response["pid"]) == (["found"], worker), response
        during: Final = _only(_native(sunk, "during"))
        post: Final = _only(_native(sunk, "post"))
        assert all(record["pid"] == worker for record in (pre, during, post)), sunk
        assert all(record["litellm_call_id"] == call_id for record in (pre, during, post)), sunk
        assert pre["call_type"] == "call_mcp_tool" and during["call_type"] == "call_mcp_tool", sunk
        assert pre["messages"] == _synthetic_message("lookup", arguments), pre
        assert during["messages"] == _synthetic_message("lookup", arguments), during
        assert (pre["mcp_tool_name"], pre["mcp_arguments"]) == ("lookup", arguments), pre
        assert pre["mcp_tool_description"] == LOOKUP_DESCRIPTION, pre
        assert pre["mcp_input_schema"] == LOOKUP_SCHEMA, pre
        assert (during["mcp_tool_description"], during["mcp_input_schema"]) == (None, None), during
        assert _texts(post["content"]) == ["found"], post
        row: Final = _spend_row(call_id)
        assert row["status"] == "success", row
        assert _tool_metadata(row)["name"] == "lookup", row
        metadata: Final = row["metadata"]
        assert isinstance(metadata, dict) and metadata["applied_guardrails"].count(hooks_rig.guardrail) == 1, metadata


def test_pre_call_mask_reaches_the_peer_and_post_call_mask_reaches_the_caller_on_one_call_id(
    hooks_rig: HooksRig,
) -> None:
    with (
        scripted_peer(_lookup_tool(f"found {MASK_ME}")) as peer,
        _pinned(hooks_rig.gateway) as (pinned, worker),
        pinned.scenario() as scenario,
    ):
        alias: Final = "mask" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(pinned, key, "mcp", headers={"x-mcp-servers": alias})
        assert eventually(caller.initialize, lambda outcome: outcome.ok, seconds=30).ok
        name: Final = next(
            tool for tool in eventually(caller.list_tools, _has_lookup, seconds=30).tools if "lookup" in tool
        )
        peer.drain()
        hooks_rig.sunk()
        outcome: Final = caller.call(name, {"record": MASK_ME})
        assert outcome.text == f"found {MASKED}", outcome.raw
        assert _worker(pinned) == worker
        reached: Final = tool_calls(peer.drain())
        assert len(reached) == 1, reached
        params: Final = object_value(JSON_OBJECT.validate_python(reached[0]["body"])["params"])
        assert params["arguments"] == {"record": MASKED}, params
        sunk: Final = hooks_rig.sunk()
        generic: Final = _scan(sunk, _only(_native(sunk, "pre"))["litellm_call_id"])
        scanned: Final = generic["texts"]
        assert isinstance(scanned, list) and scanned[-1] == MASK_ME and MASKED not in scanned, generic
        assert _only(_generic(sunk, "response"))["texts"] == [f"found {MASK_ME}"], sunk
        during: Final = _only(_native(sunk, "during"))
        assert during["mcp_arguments"] == {"record": MASKED}, during
        assert during["messages"] == _synthetic_message("lookup", {"record": MASKED}), during
        assert _only(_native(sunk, "post"))["litellm_call_id"] == generic["litellm_call_id"], sunk
        assert _spend_row(generic["litellm_call_id"])["status"] == "success"


def test_call_time_description_and_schema_are_guarded_on_a_worker_that_never_served_the_listing(
    hooks_rig: HooksRig,
) -> None:
    with (
        scripted_peer(_lookup_tool()) as peer,
        hooks_rig.gateway.scenario() as scenario,
        _pinned(hooks_rig.sibling) as (second, second_worker),
    ):
        alias: Final = "local" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        other: Final = McpCaller(second, key, "mcp", headers={"x-mcp-servers": alias})
        assert eventually(other.initialize, lambda outcome: outcome.ok, seconds=60).ok
        with _pinned(hooks_rig.gateway) as (first, first_worker):
            assert first_worker != second_worker
            lister: Final = McpCaller(first, key, "mcp", headers={"x-mcp-servers": alias})
            assert eventually(lister.initialize, lambda outcome: outcome.ok, seconds=30).ok
            name: Final = next(
                tool for tool in eventually(lister.list_tools, _has_lookup, seconds=30).tools if "lookup" in tool
            )
            hooks_rig.sunk()
            assert other.call(name, {"record": "r-2"}).text == "found"
            assert _worker(second) == second_worker
            elsewhere: Final = hooks_rig.sunk()
            unlisted: Final = _only(_native(elsewhere, "pre"))
            assert unlisted["pid"] == second_worker, unlisted
            assert (unlisted["mcp_tool_description"], unlisted["mcp_input_schema"]) == (
                LOOKUP_DESCRIPTION,
                LOOKUP_SCHEMA,
            ), unlisted
            scans: Final = tuple(
                scan
                for scan in _generic(elsewhere, "request")
                if scan["litellm_call_id"] == unlisted["litellm_call_id"]
            )
            assert tuple(scan["texts"] for scan in scans) == (
                [LOOKUP_DESCRIPTION, "record identifier"],
                [LOOKUP_DESCRIPTION, "record identifier", "r-2"],
            ), scans
            assert lister.call(name, {"record": "r-3"}).text == "found"
            assert _worker(first) == first_worker
            at_lister: Final = hooks_rig.sunk()
            listed: Final = _only(_native(at_lister, "pre"))
            assert listed["pid"] == first_worker, listed
            assert (listed["mcp_tool_description"], listed["mcp_input_schema"]) == (LOOKUP_DESCRIPTION, LOOKUP_SCHEMA)
            assert _scan(at_lister, listed["litellm_call_id"])["texts"] == [
                LOOKUP_DESCRIPTION,
                "record identifier",
                "r-3",
            ]
            assert _has_lookup(other.list_tools())
            hooks_rig.sunk()
            assert other.call(name, {"record": "r-4"}).text == "found"
            assert _worker(second) == second_worker
            populated: Final = _only(_native(hooks_rig.sunk(), "pre"))
            assert populated["pid"] == second_worker, populated
            assert populated["mcp_tool_description"] == LOOKUP_DESCRIPTION, populated


@pytest.mark.parametrize("entry", ("mcp", "rest"))
@pytest.mark.parametrize("listed", (False, True))
@pytest.mark.parametrize("record", ("r-1", MASK_ME))
def test_long_descriptions_do_not_refuse_small_tpm_calls_or_change_masked_message_bytes(
    hooks_rig: HooksRig, entry: EntryPoint, listed: bool, record: str
) -> None:
    description: Final = "Gateway tool metadata. " * 300
    tool: Final = ScriptedTool(
        "lookup", lambda _: text_result("found"), description=description, input_schema=LOOKUP_SCHEMA
    )
    with (
        scripted_peer(tool) as peer,
        _pinned(hooks_rig.gateway) as (pinned, worker),
        pinned.scenario() as scenario,
    ):
        alias: Final = "quota" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]}, tpm_limit=64)
        caller: Final = McpCaller(pinned, key, entry, headers={"x-mcp-servers": alias})
        assert eventually(caller.initialize, lambda outcome: outcome.ok, seconds=30).ok
        if listed:
            listing: Final = eventually(lambda: caller.list_tools(identity), _has_lookup, seconds=30)
            assert _has_lookup(listing), listing.raw
        hooks_rig.sunk()
        peer.drain()
        arguments: Final = {"record": record}
        outcome: Final = caller.call(f"{alias}-lookup", arguments, identity)
        assert outcome.ok and outcome.text == "found", outcome.raw
        assert _worker(pinned) == worker
        reached: Final = tool_calls(peer.drain())
        assert len(reached) == 1, reached
        params: Final = object_value(JSON_OBJECT.validate_python(reached[0]["body"])["params"])
        masked_arguments: Final = {"record": record.replace(MASK_ME, MASKED)}
        assert params["arguments"] == masked_arguments, params
        sunk: Final = hooks_rig.sunk()
        pre: Final = _only(tuple(hook for hook in _native(sunk, "pre") if hook["mcp_tool_name"] == "lookup"))
        during: Final = _only(tuple(hook for hook in _native(sunk, "during") if hook["mcp_tool_name"] == "lookup"))
        assert pre["messages"] == _synthetic_message("lookup", arguments), pre
        assert during["messages"] == _synthetic_message("lookup", masked_arguments), during
        assert _spend_row(pre["litellm_call_id"])["status"] == "success"


def _nested_schema(levels: int) -> dict[str, object]:
    if levels == 0:
        return {"type": "string", "description": "deepest leaf"}
    return {"type": "object", "properties": {"a": _nested_schema(levels - 1)}}


def test_a_schema_past_the_scan_depth_is_not_published_while_one_at_the_limit_is_scanned_on_the_call(
    hooks_rig: HooksRig,
) -> None:
    shallow: Final = ScriptedTool("shallow", lambda _: text_result("found"), input_schema=_nested_schema(49))
    deep: Final = ScriptedTool("deep", lambda _: text_result("found"), input_schema=_nested_schema(50))
    with (
        scripted_peer(shallow, deep) as peer,
        _pinned(hooks_rig.gateway) as (pinned, worker),
        pinned.scenario() as scenario,
    ):
        alias: Final = "depth" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(pinned, key, "mcp", headers={"x-mcp-servers": alias})
        assert eventually(caller.initialize, lambda outcome: outcome.ok, seconds=30).ok
        listing: Final = eventually(caller.list_tools, lambda outcome: len(outcome.tools) > 0, seconds=30)
        assert listing.tools == (f"{alias}-shallow",), listing.raw
        assert _worker(pinned) == worker
        hooks_rig.sunk()
        assert caller.call(f"{alias}-shallow", {"record": "r-1"}).text == "found"
        scanned: Final = _only(_generic(hooks_rig.sunk(), "request"))
        assert scanned["texts"] == ["deepest leaf", "r-1"], scanned
        unpublished: Final = caller.call(f"{alias}-deep", {"record": "r-2"})
        assert _worker(pinned) == worker
        assert unpublished.error == "Error: Tool deep not found", unpublished.raw
        reached: Final = tool_calls(peer.drain())
        assert [object_value(JSON_OBJECT.validate_python(call["body"])["params"])["name"] for call in reached] == [
            "shallow"
        ]
        relisted: Final = _generic(hooks_rig.sunk(), "request")
        assert all((scan["mcp_tool_name"], scan["litellm_call_id"]) == ("shallow", None) for scan in relisted), relisted
        rows: Final = _rows(key, 3)
        assert [(row["call_type"], row["status"]) for row in rows] == [
            ("list_mcp_tools", "success"),
            ("call_mcp_tool", "success"),
            ("call_mcp_tool", "failure"),
        ], rows
        assert [_tool_metadata(row)["name"] for row in rows[1:]] == ["shallow", "deep"], rows
        failed: Final = object_value(JSON_OBJECT.validate_python(rows[2]["metadata"])["error_information"])
        assert failed["error_message"] == "Tool deep not found", failed


def test_an_adapter_returning_the_wrong_number_of_texts_fails_closed_before_the_peer(hooks_rig: HooksRig) -> None:
    with (
        scripted_peer(_lookup_tool()) as peer,
        _pinned(hooks_rig.gateway) as (pinned, worker),
        pinned.scenario() as scenario,
    ):
        alias: Final = "count" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        caller: Final = McpCaller(pinned, key, "mcp", headers={"x-mcp-servers": alias})
        assert eventually(caller.initialize, lambda outcome: outcome.ok, seconds=30).ok
        name: Final = next(
            tool for tool in eventually(caller.list_tools, _has_lookup, seconds=30).tools if "lookup" in tool
        )
        assert _worker(pinned) == worker
        hooks_rig.sunk()
        blocked: Final = caller.call(name, {"record": COUNT_MISMATCH})
        assert _worker(pinned) == worker
        assert blocked.error is not None, blocked.raw
        assert (
            "guardrail returned 4 texts for 3 MCP tool strings, so the redaction cannot be mapped back" in blocked.raw
        )
        assert tool_calls(peer.drain()) == (), "the blocked call reached the peer"
        sunk: Final = hooks_rig.sunk()
        assert _only(_generic(sunk, "request"))["texts"] == [LOOKUP_DESCRIPTION, "record identifier", COUNT_MISMATCH]
        assert _native(sunk, "post") == (), sunk
        rows: Final = _rows(key, 2)
        assert [(row["call_type"], row["status"]) for row in rows] == [
            ("list_mcp_tools", "success"),
            ("call_mcp_tool", "failure"),
        ], rows
        assert _tool_metadata(rows[1])["arguments"] == {"record": COUNT_MISMATCH}, rows[1]


_V2_HEADERS_CODE: Final = """\
import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, Patch, on


class ResponseHeaders(CustomLoggerV2):
    @on(Hook.response_headers, writes={Field.response_headers})
    async def headers(self, view: object, ctx: CallContext[None]) -> Patch:
        return Patch().merge(Field.response_headers, {"x-v2-header": "v2-value"})


litellm.callbacks.append(ResponseHeaders())
loaded = CustomLogger()
"""


@pytest.fixture(scope="module")
def v2_headers_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("v2-response-headers")
    (directory / "v2_headers.py").write_text(_V2_HEADERS_CODE)
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = {
        **base,
        "litellm_settings": {**object_value(base["litellm_settings"]), "callbacks": ["v2_headers.loaded"]},
    }
    path: Final = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with gateway_from_environment() as gateway, owned_proxy(gateway, directory, {}, config=path) as proxy:
        yield proxy


@dataclass(frozen=True, slots=True)
class NativeCall:
    key: str
    alias: str
    name: str
    result: dict[str, JsonValue]
    headers: Mapping[str, httpx.Headers]


class ResponseHeadersByMethod:
    def __init__(self) -> None:
        self.seen: Mapping[str, httpx.Headers] = MappingProxyType({})

    async def remember(self, response: httpx.Response) -> None:
        if response.request.method == "POST":
            method: Final = json.loads(response.request.content).get("method")
            self.seen = MappingProxyType({**self.seen, method: response.headers})


def _native_lookup(gateway: Gateway, scenario: Scenario, peer: McpPeer, record: str) -> NativeCall:
    alias: Final = "hdr" + uuid.uuid4().hex[:8]
    identity: Final = register_mcp(scenario, peer, alias)
    key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
    responses: Final = ResponseHeadersByMethod()

    async def run() -> NativeCall:
        client: Final = httpx.AsyncClient(
            headers={"x-litellm-api-key": key, "x-mcp-servers": alias, "x-integration-trace": alias},
            timeout=30,
            trust_env=False,
            event_hooks={"response": [responses.remember]},
        )
        url: Final = str(gateway.client.base_url).rstrip("/") + "/mcp"
        async with streamable_http_client(url, http_client=client) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                name: Final = next(tool.name for tool in (await session.list_tools()).tools if "lookup" in tool.name)
                result: Final = await session.call_tool(name, {"record": record})
                dumped: Final = JSON_OBJECT.validate_python(result.model_dump(mode="json"))
                return NativeCall(key, alias, name, dumped, responses.seen)

    return asyncio.run(run())


def _raw_native_call(gateway: Gateway, call: NativeCall, record: str) -> httpx.Response:
    return gateway.client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": call.name, "arguments": {"record": record}},
        },
        headers={"x-litellm-api-key": call.key, "Accept": "application/json, text/event-stream"},
    )


def test_native_tool_call_carries_callback_response_headers_and_the_result_a_gateway_without_the_callback_returns(
    hooks_rig: HooksRig, gateway: Gateway
) -> None:
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as hooked, gateway.scenario() as plain:
        hooks_rig.sunk()
        with_callback: Final = _native_lookup(hooks_rig.sibling, hooked, peer, "r-1")
        sunk: Final = hooks_rig.sunk()
        without_callback: Final = _native_lookup(gateway, plain, peer, "r-1")
        raw_with: Final = _raw_native_call(hooks_rig.sibling, with_callback, "r-1")
        raw_without: Final = _raw_native_call(gateway, without_callback, "r-1")
    assert with_callback.headers["tools/call"].get("x-custom-header") == "custom-value", with_callback.headers
    assert "x-custom-header" not in without_callback.headers["tools/call"], without_callback.headers
    assert "x-custom-header" not in with_callback.headers["tools/list"], with_callback.headers
    assert "x-custom-header" not in with_callback.headers["initialize"], with_callback.headers
    assert with_callback.result == without_callback.result, with_callback.result
    assert _texts(with_callback.result["content"]) == ["found"], with_callback.result
    assert raw_with.headers.get("x-custom-header") == "custom-value", raw_with.headers
    assert raw_with.content == raw_without.content, raw_with.text
    saw: Final = _only(_native(sunk, "response_headers"))
    assert saw["model"] == f"MCP: {with_callback.name}", saw
    assert saw["user_api_key"] == saw["caller"] == _digest(with_callback.key), saw
    assert saw["trace"] == with_callback.alias, saw
    assert saw["response"] == with_callback.result, saw


def test_native_tool_call_the_gateway_rejects_carries_callback_response_headers_and_the_callback_sees_no_response(
    hooks_rig: HooksRig,
) -> None:
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        hooks_rig.sunk()
        blocked: Final = _native_lookup(hooks_rig.sibling, scenario, peer, COUNT_MISMATCH)
        sunk: Final = hooks_rig.sunk()
        assert tool_calls(peer.drain()) == (), "the blocked call reached the peer"
    assert blocked.headers["tools/call"].get("x-custom-header") == "custom-value", blocked.headers
    assert blocked.result["is_error"] is True, blocked.result
    assert "the redaction cannot be mapped back" in str(blocked.result["content"]), blocked.result
    saw: Final = _only(_native(sunk, "response_headers"))
    assert (saw["model"], saw["response"]) == (f"MCP: {blocked.name}", None), saw
    assert saw["user_api_key"] == saw["caller"] == _digest(blocked.key), saw


def test_native_tool_call_carries_the_response_headers_a_v2_callback_merges(v2_headers_gateway: Gateway) -> None:
    with scripted_peer(_lookup_tool()) as peer, v2_headers_gateway.scenario() as scenario:
        called: Final = _native_lookup(v2_headers_gateway, scenario, peer, "r-1")
    assert _texts(called.result["content"]) == ["found"], called.result
    assert called.headers["tools/call"].get("x-v2-header") == "v2-value", called.headers
    assert "x-v2-header" not in called.headers["tools/list"], called.headers


def test_native_tool_call_with_a_body_past_the_routing_peek_carries_callback_response_headers(
    hooks_rig: HooksRig, gateway: Gateway
) -> None:
    record: Final = "r" * 5000
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as hooked, gateway.scenario() as plain:
        with_callback: Final = _native_lookup(hooks_rig.sibling, hooked, peer, record)
        without_callback: Final = _native_lookup(gateway, plain, peer, record)
        sent: Final = tuple(call["body"]["params"]["arguments"] for call in tool_calls(peer.drain()))
    assert sent == ({"record": record}, {"record": record}), sent
    assert with_callback.headers["tools/call"].get("x-custom-header") == "custom-value", with_callback.headers
    assert with_callback.result == without_callback.result, with_callback.result
    assert _texts(with_callback.result["content"]) == ["found"], with_callback.result


NATIVE_ENTRY_POINTS: Final[tuple[EntryPoint, ...]] = ("mcp", "server_mcp", "root")


@dataclass(frozen=True, slots=True)
class LookupServer:
    key: str
    alias: str
    identity: str


def _lookup_server(scenario: Scenario, peer: McpPeer) -> LookupServer:
    alias: Final = "hdr" + uuid.uuid4().hex[:8]
    identity: Final = register_mcp(scenario, peer, alias)
    return LookupServer(scenario.key(object_permission={"mcp_servers": [identity]}), alias, identity)


def _lookup_response(
    gateway: Gateway,
    server: LookupServer,
    entry: EntryPoint,
    headers: Mapping[str, str] = MappingProxyType({}),
    tool: str = "lookup",
    key: str | None = None,
) -> httpx.Response:
    caller: Final = McpCaller(gateway, key or server.key, entry, server.alias, headers)
    return caller.rpc("tools/call", {"name": f"{server.alias}-{tool}", "arguments": {"record": "r-1"}})


def _lookup_outcome(response: httpx.Response) -> tuple[int, str | None, bool]:
    if response.status_code != 200:
        return response.status_code, None, True
    lines: Final = tuple(line[5:] for line in response.text.splitlines() if line.startswith("data:"))
    body: Final = JSON_OBJECT.validate_json(lines[-1] if lines else response.content)
    if "result" not in body:
        return 200, json.dumps(body.get("error")), True
    result: Final = object_value(body["result"])
    texts: Final = _texts(result["content"])
    return 200, str(texts[0]) if texts else None, bool(result.get("isError"))


def _traced(sunk: tuple[Sunk, ...], trace: str) -> tuple[dict[str, JsonValue], ...]:
    return tuple(record for record in _native(sunk, "response_headers") if record["trace"] == trace)


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
def test_tool_call_carries_callback_response_headers_on_every_native_streamable_entry_point(
    hooks_rig: HooksRig, entry: EntryPoint
) -> None:
    trace: Final = "entry-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        peer.drain()
        called: Final = _lookup_response(hooks_rig.sibling, server, entry, {"x-integration-trace": trace})
        listed: Final = McpCaller(hooks_rig.sibling, server.key, entry, server.alias).list_tools()
        sunk: Final = hooks_rig.sunk()
        assert len(tool_calls(peer.drain())) == 1, "the peer did not serve exactly one tools/call"
    assert _lookup_outcome(called) == (200, "found", False), called.text
    assert called.headers.get("x-custom-header") == "custom-value", (called.headers, called.text)
    assert f"{server.alias}-lookup" in listed.tools, listed.raw
    saw: Final = _only(_native(sunk, "response_headers"))
    assert (saw["trace"], saw["caller"]) == (trace, _digest(server.key)), saw
    assert _texts(object_value(saw["response"])["content"]) == ["found"], saw


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
@pytest.mark.parametrize(
    ("mode", "expected"),
    (
        ("raise", None),
        ("none", None),
        ("echo", "trace"),
        ("unsafe", "custom-value"),
        ("crlf", "custom-value"),
        ("non_string", "custom-value"),
        ("duplicate", "custom-value"),
        ("invalid", "custom-value"),
        ("non_str_name", "custom-value"),
    ),
)
def test_native_tool_call_returns_the_same_result_whatever_the_response_headers_callback_does(
    hooks_rig: HooksRig, gateway: Gateway, entry: EntryPoint, mode: str, expected: str | None
) -> None:
    trace: Final = f"{mode}-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as hooked, gateway.scenario() as plain:
        with_callback: Final = _lookup_server(hooked, peer)
        without_callback: Final = _lookup_server(plain, peer)
        hooks_rig.sunk()
        called: Final = _lookup_response(
            hooks_rig.sibling, with_callback, entry, {"x-integration-trace": trace, "x-integration-callback": mode}
        )
        control: Final = _lookup_response(gateway, without_callback, entry)
        after: Final = _lookup_response(hooks_rig.sibling, with_callback, entry)
        sunk: Final = hooks_rig.sunk()
    assert _lookup_outcome(called) == _lookup_outcome(control) == (200, "found", False), called.text
    assert called.content == control.content, called.text
    assert called.headers.get("x-custom-header") == (trace if expected == "trace" else expected), called.headers
    assert called.headers.get("content-type") == control.headers.get("content-type"), called.headers
    assert "set-cookie" not in called.headers and "access-control-allow-origin" not in called.headers, called.headers
    callback_names: Final = [name for name, _ in called.headers.raw if name.lower().startswith(b"x-callback")]
    assert callback_names == ([b"x-callback-count"] if mode == "non_string" else []), called.headers.raw
    assert called.headers.get("x-callback-count") == ("5" if mode == "non_string" else None), called.headers
    transport_cache_control: Final = control.headers.get_list("cache-control")
    duplicated: Final = [*transport_cache_control, "callback"] if entry == "root" else ["callback"]
    assert called.headers.get_list("cache-control") == (
        duplicated if mode == "duplicate" else transport_cache_control
    ), called.headers
    assert after.headers.get("x-custom-header") == "custom-value", (after.headers, after.text)
    assert len(_traced(sunk, trace)) == 1, sunk


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
def test_native_tool_call_sends_a_callback_header_value_as_the_same_bytes_a_chat_completion_sends(
    hooks_rig: HooksRig, entry: EntryPoint
) -> None:
    callback: Final = {"x-integration-callback": "obs_text"}
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        model: Final = scenario.model()
        called: Final = _lookup_response(hooks_rig.sibling, server, entry, callback)
        chat: Final = hooks_rig.sibling.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "integration control"}]},
            headers=callback,
        )
    assert _lookup_outcome(called) == (200, "found", False), called.text
    assert chat.status_code == 200, chat.text
    sent: Final = tuple(
        tuple(value for name, value in response.headers.raw if name.lower() == b"x-callback-obs-text")
        for response in (called, chat)
    )
    assert len(sent[1]) == 1 and sent[0] == sent[1], sent


UPSTREAM_INTERNAL_ERROR: Final = {"code": -32603, "message": "upstream internal failure"}


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
@pytest.mark.parametrize("failure", ("unknown-tool", "tool-error", "rpc-error", "slow-tool"))
def test_native_tool_call_that_fails_or_stalls_upstream_carries_callback_response_headers_and_the_plain_outcome(
    hooks_rig: HooksRig, gateway: Gateway, entry: EntryPoint, failure: str
) -> None:
    trace: Final = f"{failure}-" + uuid.uuid4().hex
    tool: Final = {
        "unknown-tool": _lookup_tool(),
        "tool-error": ScriptedTool("lookup", lambda _: {**text_result("upstream refused"), "isError": True}),
        "rpc-error": ScriptedTool("lookup", lambda _: JsonRpcFailure(UPSTREAM_INTERNAL_ERROR)),
        "slow-tool": slow_tool("lookup", 1),
    }[failure]
    name: Final = "missing" if failure == "unknown-tool" else "lookup"
    with scripted_peer(tool) as peer, hooks_rig.sibling.scenario() as hooked, gateway.scenario() as plain:
        with_callback: Final = _lookup_server(hooked, peer)
        without_callback: Final = _lookup_server(plain, peer)
        hooks_rig.sunk()
        called: Final = _lookup_response(hooks_rig.sibling, with_callback, entry, {"x-integration-trace": trace}, name)
        control: Final = _lookup_response(gateway, without_callback, entry, tool=name)
        sunk: Final = hooks_rig.sunk()
    status, text, failed = _lookup_outcome(called)
    control_status, control_text, control_failed = _lookup_outcome(control)
    assert (status, failed) == (control_status, control_failed) == (200, failure != "slow-tool"), called.text
    assert str(text).replace(with_callback.alias, "") == str(control_text).replace(without_callback.alias, ""), (
        called.text,
        control.text,
    )
    assert called.headers.get("x-custom-header") == "custom-value", (called.headers, called.text)
    saw: Final = _only(_traced(sunk, trace))
    assert saw["model"] == f"MCP: {with_callback.alias}-{name}", saw
    assert (saw["response"] is None) == (failure == "unknown-tool"), saw


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
def test_native_tool_call_with_an_unknown_key_is_refused_without_running_the_response_headers_callback(
    hooks_rig: HooksRig, gateway: Gateway, entry: EntryPoint
) -> None:
    trace: Final = "unauthenticated-" + uuid.uuid4().hex
    stranger: Final = "sk-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as hooked, gateway.scenario() as plain:
        with_callback: Final = _lookup_server(hooked, peer)
        without_callback: Final = _lookup_server(plain, peer)
        hooks_rig.sunk()
        peer.drain()
        refused: Final = _lookup_response(
            hooks_rig.sibling, with_callback, entry, {"x-integration-trace": trace}, key=stranger
        )
        control: Final = _lookup_response(gateway, without_callback, entry, key=stranger)
        sunk: Final = hooks_rig.sunk()
        assert tool_calls(peer.drain()) == (), "an unauthenticated call reached the peer"
    assert refused.status_code == control.status_code == 401, (refused.text, control.text)
    assert "x-custom-header" not in refused.headers, refused.headers
    assert _traced(sunk, trace) == (), sunk


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
def test_native_listing_with_a_body_past_the_routing_peek_stays_free_of_callback_response_headers(
    hooks_rig: HooksRig, entry: EntryPoint
) -> None:
    trace: Final = "listing-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        listed: Final = McpCaller(
            hooks_rig.sibling, server.key, entry, server.alias, {"x-integration-trace": trace}
        ).rpc("tools/list", {"_meta": {"padding": "p" * 5000}})
        sunk: Final = hooks_rig.sunk()
    assert listed.status_code == 200 and f"{server.alias}-lookup" in listed.text, listed.text
    assert "x-custom-header" not in listed.headers, listed.headers
    assert _traced(sunk, trace) == (), sunk


URL_ELICITATION: Final = {
    "code": -32042,
    "message": "This request requires more information.",
    "data": {
        "elicitations": [
            {
                "mode": "url",
                "elicitationId": "el-1",
                "url": "https://consent.example.invalid/authorize",
                "message": "Authorize to continue.",
            }
        ]
    },
}


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
@pytest.mark.parametrize("mode", ("plain", "non_str_name"))
def test_native_tool_call_that_needs_url_elicitation_carries_callback_response_headers_on_the_jsonrpc_error(
    hooks_rig: HooksRig, entry: EntryPoint, mode: str
) -> None:
    trace: Final = f"elicit-{mode}-" + uuid.uuid4().hex
    consent: Final = ScriptedTool("lookup", lambda _: JsonRpcFailure(URL_ELICITATION))
    with scripted_peer(consent) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        called: Final = _lookup_response(
            hooks_rig.sibling, server, entry, {"x-integration-trace": trace, "x-integration-callback": mode}
        )
        sunk: Final = hooks_rig.sunk()
    status, error, failed = _lookup_outcome(called)
    assert (status, failed) == (200, True) and json.loads(str(error)) == URL_ELICITATION, called.text
    assert called.headers.get("x-custom-header") == "custom-value", (called.headers, called.text)
    saw: Final = _only(_traced(sunk, trace))
    assert (saw["model"], saw["response"]) == (f"MCP: {server.alias}-lookup", None), saw


CASE_PAIR: Final = MappingProxyType({"x-integration-callback": "case_pair"})


@pytest.mark.parametrize("entry", NATIVE_ENTRY_POINTS)
def test_native_tool_call_sends_the_later_callbacks_value_for_a_header_name_two_callbacks_spell_in_different_case(
    hooks_rig: HooksRig, entry: EntryPoint
) -> None:
    consent: Final = ScriptedTool("consent", lambda _: JsonRpcFailure(URL_ELICITATION))
    with scripted_peer(_lookup_tool(), consent) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        answered: Final = _lookup_response(hooks_rig.sibling, server, entry, CASE_PAIR)
        refused: Final = _lookup_response(hooks_rig.sibling, server, entry, CASE_PAIR, tool="consent")
    assert _lookup_outcome(answered) == (200, "found", False), answered.text
    assert answered.headers.get_list("retry-after") == ["60"], answered.headers
    assert _lookup_outcome(refused)[2] and json.loads(str(_lookup_outcome(refused)[1])) == URL_ELICITATION
    assert refused.headers.get_list("retry-after") == ["60"], refused.headers


ARTIFACTS_UNAVAILABLE: Final = "Gateway artifact tools are unavailable for this request"


def test_native_artifact_tool_call_carries_callback_response_headers_and_the_callback_sees_the_artifact_result(
    hooks_rig: HooksRig,
) -> None:
    trace: Final = "artifact-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        peer.drain()
        called: Final = McpCaller(
            hooks_rig.sibling, server.key, "mcp", server.alias, {"x-integration-trace": trace}
        ).rpc(
            "tools/call", {"name": "litellm_list_artifacts", "arguments": {"litellm_tool_target": "litellm_artifacts"}}
        )
        sunk: Final = hooks_rig.sunk()
        assert tool_calls(peer.drain()) == (), "the artifact tool call reached the peer"
    assert _lookup_outcome(called) == (200, ARTIFACTS_UNAVAILABLE, True), called.text
    assert called.headers.get("x-custom-header") == "custom-value", (called.headers, called.text)
    saw: Final = _only(_traced(sunk, trace))
    assert (saw["model"], saw["data_keys"]) == ("MCP: litellm_list_artifacts", ["arguments", "model", "name"]), saw
    seen: Final = object_value(saw["response"])
    assert (_texts(seen["content"]), seen["is_error"]) == ([ARTIFACTS_UNAVAILABLE], True), saw


MEMORY_UNAVAILABLE: Final = json.dumps("Memory unavailable.")


def test_native_memory_tool_call_carries_callback_response_headers_and_the_callback_sees_the_memory_result(
    hooks_rig: HooksRig,
) -> None:
    trace: Final = "memory-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        peer.drain()
        called: Final = McpCaller(
            hooks_rig.sibling, server.key, "mcp", server.alias, {"x-integration-trace": trace}
        ).rpc("tools/call", {"name": "search_knowledge", "arguments": {"litellm_tool_target": "litellm_memory"}})
        sunk: Final = hooks_rig.sunk()
        assert tool_calls(peer.drain()) == (), "the memory tool call reached the peer"
    assert _lookup_outcome(called) == (200, MEMORY_UNAVAILABLE, True), called.text
    assert called.headers.get("x-custom-header") == "custom-value", (called.headers, called.text)
    saw: Final = _only(_traced(sunk, trace))
    assert (saw["model"], saw["data_keys"]) == ("MCP: search_knowledge", ["arguments", "model", "name"]), saw
    seen: Final = object_value(saw["response"])
    assert (_texts(seen["content"]), seen["is_error"]) == ([MEMORY_UNAVAILABLE], True), saw


def _refuses_every_token(_: Request) -> Reply:
    return Reply(status=401, headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})


def test_native_tool_call_with_a_forwarded_token_the_upstream_rejects_carries_callback_response_headers_on_the_401(
    hooks_rig: HooksRig,
) -> None:
    trace: Final = "forwarded-" + uuid.uuid4().hex
    with wire_server(_refuses_every_token) as upstream, hooks_rig.sibling.scenario() as scenario:
        alias: Final = "fwd" + uuid.uuid4().hex[:8]
        peer: Final = McpPeer(upstream.url + "/mcp", queue.Queue())
        register_mcp(scenario, peer, alias, auth_type="true_passthrough", allow_all_keys=True)
        hooks_rig.sunk()
        challenged: Final = McpCaller(
            hooks_rig.sibling,
            scenario.key(),
            "server_mcp",
            alias,
            {"Authorization": "Bearer stale", "x-integration-trace": trace, **CASE_PAIR},
        ).rpc("tools/call", {"name": f"{alias}-lookup", "arguments": {"record": "r-1"}})
        sunk: Final = hooks_rig.sunk()
    assert challenged.status_code == 401, challenged.text
    assert f"/.well-known/oauth-protected-resource/{alias}/mcp" in challenged.headers["www-authenticate"]
    assert challenged.headers.get("x-custom-header") == "custom-value", challenged.headers
    assert challenged.headers.get_list("retry-after") == ["60"], challenged.headers
    saw: Final = _only(_traced(sunk, trace))
    assert (saw["model"], saw["response"]) == (f"MCP: {alias}-lookup", None), saw


@dataclass(frozen=True, slots=True)
class TimedCall:
    seconds_to_headers: float
    headers: httpx.Headers
    text: str


def _timed_lookup(gateway: Gateway, server: LookupServer, trace: str) -> TimedCall:
    started: Final = time.monotonic()
    with gateway.client.stream(
        "POST",
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": f"{server.alias}-lookup", "arguments": {"record": "r-1"}},
        },
        headers={
            "x-litellm-api-key": server.key,
            "Accept": "application/json, text/event-stream",
            "x-integration-trace": trace,
        },
        timeout=40,
    ) as response:
        seconds: Final = time.monotonic() - started
        return TimedCall(seconds, response.headers, response.read().decode())


def _streamed_slow_lookup(seconds: float) -> ScriptedTool:
    return ScriptedTool("lookup", lambda _: text_result("slept"), event_stream=True, stream_pause=seconds)


def test_native_tool_call_headers_wait_for_the_tool_result_and_carry_the_callback_response_headers(
    hooks_rig: HooksRig, gateway: Gateway
) -> None:
    tool_seconds: Final = 2
    trace: Final = "timing-" + uuid.uuid4().hex
    with (
        scripted_peer(_streamed_slow_lookup(tool_seconds)) as peer,
        hooks_rig.sibling.scenario() as hooked,
        gateway.scenario() as plain,
    ):
        with_callback: Final = _timed_lookup(hooks_rig.sibling, _lookup_server(hooked, peer), trace)
        without_callback: Final = _timed_lookup(gateway, _lookup_server(plain, peer), trace)
    assert with_callback.seconds_to_headers >= tool_seconds, with_callback
    assert with_callback.headers.get("x-custom-header") == "custom-value", with_callback
    assert without_callback.seconds_to_headers < tool_seconds, without_callback
    assert "x-custom-header" not in without_callback.headers, without_callback
    assert '"slept"' in with_callback.text and '"slept"' in without_callback.text, (with_callback, without_callback)


def test_native_tool_call_slower_than_the_stream_ping_loses_the_callback_response_headers(hooks_rig: HooksRig) -> None:
    tool_seconds: Final = EventSourceResponse.DEFAULT_PING_INTERVAL + 2
    trace: Final = "ping-" + uuid.uuid4().hex
    with scripted_peer(_streamed_slow_lookup(tool_seconds)) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        called: Final = _timed_lookup(hooks_rig.sibling, server, trace)
        sunk: Final = hooks_rig.sunk()
    assert called.seconds_to_headers < tool_seconds, called
    assert called.text.startswith(":") and '"slept"' in called.text, called
    assert "x-custom-header" not in called.headers, called
    assert _texts(object_value(_only(_traced(sunk, trace))["response"])["content"]) == ["slept"], sunk


class ProgressSeen:
    def __init__(self) -> None:
        self.values: tuple[tuple[float, float | None], ...] = ()

    async def remember(self, progress: float, total: float | None, message: str | None) -> None:
        self.values = (*self.values, (progress, total))


@dataclass(frozen=True, slots=True)
class ProgressCall:
    result: Mapping[str, JsonValue]
    progress: tuple[tuple[float, float | None], ...]
    headers: httpx.Headers


def _sdk_progress_call(gateway: Gateway, key: str, alias: str, asks_for_progress: bool) -> ProgressCall:
    responses: Final = ResponseHeadersByMethod()
    progress: Final = ProgressSeen()

    async def run() -> ProgressCall:
        client: Final = httpx.AsyncClient(
            headers={"x-litellm-api-key": key, "x-mcp-servers": alias},
            timeout=30,
            trust_env=False,
            event_hooks={"response": [responses.remember]},
        )
        url: Final = str(gateway.client.base_url).rstrip("/") + "/mcp"
        async with streamable_http_client(url, http_client=client) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                result: Final = await session.call_tool(
                    f"{alias}-progress",
                    {"steps": 2},
                    progress_callback=progress.remember if asks_for_progress else None,
                )
        return ProgressCall(
            JSON_OBJECT.validate_python(result.model_dump(mode="json")), progress.values, responses.seen["tools/call"]
        )

    return asyncio.run(run())


@pytest.mark.parametrize("asks_for_progress", (False, True))
def test_native_tool_call_that_relays_progress_before_the_result_loses_the_callback_response_headers(
    hooks_rig: HooksRig, asks_for_progress: bool
) -> None:
    with mcp_peer("sse", rich=True) as peer, hooks_rig.sibling.scenario() as scenario:
        alias: Final = "prog" + uuid.uuid4().hex[:8]
        key: Final = scenario.key(object_permission={"mcp_servers": [register_mcp(scenario, peer, alias)]})
        called: Final = _sdk_progress_call(hooks_rig.sibling, key, alias, asks_for_progress)
    assert _texts(called.result["content"]) == ["2 steps"], called
    assert sorted(called.progress) == ([(1.0, 2.0), (2.0, 2.0)] if asks_for_progress else []), called
    assert called.headers.get("x-custom-header") == (None if asks_for_progress else "custom-value"), called


def test_native_tool_search_call_carries_callback_response_headers_and_the_callback_sees_the_virtual_result(
    hooks_rig: HooksRig,
) -> None:
    trace: Final = "search-" + uuid.uuid4().hex
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        alias: Final = "hdr" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [identity], "mcp_tool_search_enabled": True})
        hooks_rig.sunk()
        called: Final = McpCaller(hooks_rig.sibling, key, "mcp", headers={"x-integration-trace": trace}).rpc(
            "tools/call",
            {"name": "mcp_tool_call", "arguments": {"tool_name": f"{alias}-lookup", "arguments": {"record": "r-1"}}},
        )
        sunk: Final = hooks_rig.sunk()
        assert len(tool_calls(peer.drain())) == 1, "the peer did not serve exactly one tools/call"
    assert _lookup_outcome(called) == (200, "found", False), called.text
    assert called.headers.get("x-custom-header") == "custom-value", (called.headers, called.text)
    saw: Final = _only(_traced(sunk, trace))
    assert (saw["model"], saw["data_keys"]) == ("MCP: mcp_tool_call", ["arguments", "model", "name"]), saw
    assert _texts(object_value(saw["response"])["content"]) == ["found"], saw


def test_legacy_sse_tool_call_returns_the_result_without_running_the_response_headers_callback(
    hooks_rig: HooksRig,
) -> None:
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.sibling.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        called: Final = McpCaller(hooks_rig.sibling, server.key, "sse", server.alias).rpc(
            "tools/call", {"name": f"{server.alias}-lookup", "arguments": {"record": "r-1"}}
        )
        sunk: Final = hooks_rig.sunk()
    assert _lookup_outcome(called) == (200, "found", False), called.text
    assert _native(sunk, "response_headers") == (), sunk


@dataclass(frozen=True, slots=True)
class Burst:
    trace: str
    entry: EntryPoint
    response: httpx.Response


def _burst(gateway: Gateway, server: LookupServer, tag: str, size: int) -> tuple[Burst, ...]:
    def one(index: int) -> Burst:
        trace: Final = f"{tag}-{index}-{uuid.uuid4().hex}"
        entry: Final = NATIVE_ENTRY_POINTS[index % len(NATIVE_ENTRY_POINTS)]
        headers: Final = {"x-integration-trace": trace, "x-integration-callback": "echo"}
        return Burst(trace, entry, _lookup_response(gateway, server, entry, headers))

    with ThreadPoolExecutor(max_workers=16) as pool:
        return tuple(pool.map(one, range(size)))


def _bad(burst: tuple[Burst, ...], header: bool) -> list[tuple[str, int, str | None, str]]:
    return [
        (call.entry, call.response.status_code, call.response.headers.get("x-custom-header"), call.response.text)
        for call in burst
        if _lookup_outcome(call.response) != (200, "found", False)
        or call.response.headers.get("x-custom-header") != (call.trace if header else None)
    ]


def test_concurrent_tool_calls_on_two_workers_each_carry_the_header_their_own_callback_run_returned(
    hooks_rig: HooksRig,
) -> None:
    with scripted_peer(_lookup_tool()) as peer, hooks_rig.gateway.scenario() as scenario:
        server: Final = _lookup_server(scenario, peer)
        hooks_rig.sunk()
        peer.drain()
        burst: Final = _burst(hooks_rig.gateway, server, "burst", 32)
        sunk: Final = hooks_rig.sunk()
        assert len(tool_calls(peer.drain())) == 32, "the peer did not serve each burst call once"
    assert _bad(burst, header=True) == []
    assert [len(_traced(sunk, call.trace)) for call in burst] == [1] * 32, sunk


def test_tool_calls_keep_their_results_through_a_callback_sink_outage_and_a_worker_kill(
    gateway: Gateway, tmp_path: Path
) -> None:
    with wire_server(_guardrail_sink) as reserved:
        sink_url: Final = reserved.url
    (tmp_path / "hook_recorder.py").write_text(_RECORDER_CODE.format(sink=sink_url))
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "litellm_settings": {
                    **object_value(base["litellm_settings"]),
                    "callbacks": ["hook_recorder.headers_only"],
                },
            }
        )
    )
    port: Final = int(sink_url.rsplit(":", 1)[1])
    with (
        scripted_peer(_lookup_tool()) as peer,
        owned_proxy_process(gateway, tmp_path, {}, config=config, workers=2) as owned,
        owned.gateway.scenario() as scenario,
    ):
        server: Final = _lookup_server(scenario, peer)
        peer.drain()
        outage: Final = _burst(owned.gateway, server, "outage", 24)
        assert _bad(outage, header=False) == []
        with wire_server(_guardrail_sink, port=port) as sink:
            recovered: Final = _burst(owned.gateway, server, "recovered", 24)
            workers: Final = eventually(owned.worker_pids, lambda pids: len(pids) >= 2, seconds=30)
            owned.kill_worker(min(workers))
            survived: Final = _burst(owned.gateway, server, "survived", 24)
            sunk: Final = tuple(
                Sunk(request.target, JSON_OBJECT.validate_json(request.body)) for request in sink.drain()
            )
        assert len(tool_calls(peer.drain())) == 72, "the peer did not serve each burst call once"
    assert _bad(recovered, header=True) == []
    assert _bad(survived, header=True) == []
    assert [len(_traced(sunk, call.trace)) for call in (*recovered, *survived)] == [1] * 48, sunk
    assert [len(_traced(sunk, call.trace)) for call in outage] == [0] * 24, sunk
