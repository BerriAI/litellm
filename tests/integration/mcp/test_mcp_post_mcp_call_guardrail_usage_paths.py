"""A ``post_mcp_call`` guardrail run on a tool result lands on the MCP tool call's spend log on every path.

``test_mcp_post_mcp_call_guardrail_usage.py`` covers a guardrail the key selects on ``/mcp``, ``/mcp-rest`` and
``/v1/responses``. This file covers the rest: a guardrail the MCP server lists, a personal key that reaches the
server through a team grant, ``/v1/chat/completions`` and ``/v1/messages``, progress messages (scanned, not
recorded), URL elicitation, a vendor that times out, answers 500 or cannot be reached, a result with two text blocks,
a concurrent burst on two workers, and a Postgres outage while the spend rows are written.

The scripted MCP server, the scripted guardrail vendor and the scripted model are the only doubles.
"""

import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import chain, product
from pathlib import Path
from queue import Queue, SimpleQueue
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import pytest
import yaml
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.database import read_rows, scratch_database
from integration._support.database_relay import database_relay, plaintext_database_url
from integration._support.mcp import McpCaller, McpPeer, Outcome, jsonrpc_error, jsonrpc_reply, register_mcp
from integration._support.ports import allocate_port
from integration._support.process import OwnedProxy, owned_proxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

Entry: TypeAlias = Literal["mcp", "rest"]
Surface: TypeAlias = Literal["responses", "chat", "messages"]
Route: TypeAlias = Literal["mcp", "rest", "responses"]
Failure: TypeAlias = Literal["timeout", "error", "unreachable"]
ENTRIES: Final[tuple[Entry, ...]] = ("mcp", "rest")
ROUTES: Final[tuple[Route, ...]] = ("mcp", "rest", "responses")
VENDOR_SECONDS: Final = 0.3
HURRY_SECONDS: Final = 2.0
BLOCK_MARK: Final = "synthetic-post-mcp-call-block"
BLOCK_REASON: Final = "synthetic post_mcp_call block"
FAIL_MARK: Final = "synthetic-vendor-error"
HOLD_MARK: Final = "synthetic-vendor-hold"
ELICITATION_ERROR: Final = "Authorize this tool before it runs"
PROMPT: Final = re.compile(r"call (\S+) with (\{.*\})", re.DOTALL)
GATEWAY_TOOLS: Final = {
    "type": "mcp",
    "server_url": "litellm_proxy",
    "server_label": "litellm",
    "require_approval": "never",
}
SPEND_LOG_INSERT: Final = b'"LiteLLM_SpendLogs" ('
TOOL_ROWS: Final = (
    'SELECT call_type, status, team_id, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s ORDER BY "startTime"'
)
PASSED: Final = "success"
INTERVENED: Final = "guardrail_intervened"
FAILED_TO_RESPOND: Final = "guardrail_failed_to_respond"
TOOLS: Final = (
    {"name": "note", "inputSchema": {"type": "object", "properties": {"note": {"type": "string"}}}},
    {
        "name": "pair",
        "inputSchema": {"type": "object", "properties": {"first": {"type": "string"}, "second": {"type": "string"}}},
    },
    {
        "name": "progress",
        "inputSchema": {"type": "object", "properties": {"step": {"type": "string"}, "final": {"type": "string"}}},
    },
    {"name": "consent", "inputSchema": {"type": "object", "properties": {"message": {"type": "string"}}}},
)


@dataclass(frozen=True, slots=True)
class Recorded:
    call_type: str
    row_status: str
    mode: str
    status: str
    duration: float


@dataclass(frozen=True, slots=True)
class Server:
    name: str
    identity: str

    def tool(self, name: str) -> str:
        return f"{self.name}-{name}"


@dataclass(frozen=True, slots=True)
class Guardrails:
    checked: str
    hurried: str
    gone: str
    listed: str
    monitored: str


def _text_result(*texts: str) -> Mapping[str, JsonValue]:
    return {"content": [{"type": "text", "text": text} for text in texts], "isError": False}


def _sse(message: Mapping[str, object]) -> bytes:
    return b"event: message\ndata: " + json.dumps(message).encode() + b"\n\n"


def _vendor(released: threading.Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        texts: Final = json.loads(request.body).get("texts") or []
        joined: Final = " ".join(str(text) for text in texts)
        if HOLD_MARK in joined:
            assert released.wait(60), "a held vendor reply was never released"
            return Reply(body=b'{"action":"NONE"}')
        if FAIL_MARK in joined:
            return Reply(status=500, body=b'{"error":"synthetic vendor failure"}')
        time.sleep(VENDOR_SECONDS)
        if BLOCK_MARK in joined:
            return Reply(body=json.dumps({"action": "BLOCKED", "blocked_reason": BLOCK_REASON}).encode())
        return Reply(body=b'{"action":"NONE"}')

    return respond


def _consent_error(identity: object, message: str) -> Reply:
    elicitation: Final = {
        "mode": "url",
        "elicitationId": f"consent-{uuid.uuid4().hex}",
        "url": "https://consent.example.invalid/authorize",
        "message": message,
    }
    error: Final = {"code": -32042, "message": ELICITATION_ERROR, "data": {"elicitations": [elicitation]}}
    return Reply(body=json.dumps({"jsonrpc": "2.0", "id": identity, "error": error}).encode())


def _progress_reply(identity: object, params: Mapping[str, JsonValue], gate: threading.Event) -> Reply:
    """The progress message, then the result once ``gate`` opens, which the caller does when the progress reaches it."""
    arguments: Final = object_value(params["arguments"])
    token: Final = object_value(params.get("_meta") or {}).get("progressToken")
    assert token is not None, "the gateway must forward the caller's progress request upstream"
    progress: Final = {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {"progressToken": token, "progress": 1, "total": 2, "message": arguments["step"]},
    }
    final: Final = {"jsonrpc": "2.0", "id": identity, "result": _text_result(str(arguments["final"]))}
    return Reply(content_type="text/event-stream", chunks=(_sse(progress), _sse(final)), gate_after_first=gate)


def _peer(gate: threading.Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=405)
        body: Final = json.loads(request.body)
        if "id" not in body:
            return Reply(status=202)
        identity: Final = body["id"]
        params: Final = body.get("params") or {}
        if body["method"] == "initialize":
            return jsonrpc_reply(
                identity,
                {
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "post-mcp-call-paths", "version": "1"},
                },
            )
        if body["method"] == "tools/list":
            return jsonrpc_reply(identity, {"tools": list(TOOLS)})
        if body["method"] != "tools/call":
            return jsonrpc_error(identity, -32601, f"unsupported method {body['method']}")
        arguments: Final = params.get("arguments") or {}
        match params["name"]:
            case "note":
                return jsonrpc_reply(identity, _text_result(arguments["note"]))
            case "pair":
                return jsonrpc_reply(identity, _text_result(arguments["first"], arguments["second"]))
            case "consent":
                return _consent_error(identity, arguments["message"])
            case "progress":
                return _progress_reply(identity, params, gate)
            case name:
                return jsonrpc_error(identity, -32602, f"unknown tool {name}")

    return respond


def _prompted(text: str) -> tuple[str, str]:
    matched: Final = PROMPT.search(text)
    assert matched is not None, text
    return matched.group(1), matched.group(2)


def _model(answers: SimpleQueue[str]) -> Callable[[Request], Reply]:
    """Asks for the tool the prompt names, then answers ``done`` and hands the test the tool output it was fed."""

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=b'{"object":"list","data":[]}')
        body: Final = object_value(json.loads(request.body))
        if request.target.endswith("/chat/completions"):
            return _chat(body, answers)
        if request.target.endswith("/messages"):
            return _messages(body, answers)
        assert request.target.endswith("/responses"), request.target
        return _responses(body, answers)

    return respond


def _chat(body: Mapping[str, JsonValue], answers: SimpleQueue[str]) -> Reply:
    messages: Final = tuple(object_value(message) for message in list_value(body["messages"]))
    fed: Final = tuple(str(message["content"]) for message in messages if message.get("role") == "tool")
    tuple(map(answers.put, fed))
    tool, arguments = _prompted(str(messages[0]["content"]))
    reply: Final = (
        {"role": "assistant", "content": "done"}
        if fed
        else {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_note", "type": "function", "function": {"name": tool, "arguments": arguments}}],
        }
    )
    return Reply(
        body=json.dumps(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "finish_reason": "stop" if fed else "tool_calls", "message": reply}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        ).encode()
    )


def _tool_results(message: Mapping[str, JsonValue]) -> tuple[str, ...]:
    content: Final = message.get("content")
    blocks: Final = tuple(object_value(block) for block in content) if isinstance(content, list) else ()
    return tuple(str(block["content"]) for block in blocks if block.get("type") == "tool_result")


def _messages(body: Mapping[str, JsonValue], answers: SimpleQueue[str]) -> Reply:
    messages: Final = tuple(object_value(message) for message in list_value(body["messages"]))
    fed: Final = tuple(chain.from_iterable(map(_tool_results, messages)))
    tuple(map(answers.put, fed))
    first: Final = messages[0]["content"]
    tool, arguments = _prompted(first if isinstance(first, str) else json.dumps(first))
    content: Final = (
        [{"type": "text", "text": "done"}]
        if fed
        else [{"type": "tool_use", "id": "toolu_note", "name": tool, "input": json.loads(arguments)}]
    )
    return Reply(
        body=json.dumps(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": content,
                "stop_reason": "end_turn" if fed else "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        ).encode()
    )


def _responses(body: Mapping[str, JsonValue], answers: SimpleQueue[str]) -> Reply:
    given: Final = body["input"]
    items: Final = tuple(object_value(item) for item in given) if isinstance(given, list) else ()
    fed: Final = tuple(str(item["output"]) for item in items if item.get("type") == "function_call_output")
    tuple(map(answers.put, fed))
    output: Final[Mapping[str, JsonValue]] = (
        {
            "type": "message",
            "id": "msg_done",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "done", "annotations": []}],
        }
        if fed
        else {
            "type": "function_call",
            "id": "fc_note",
            "call_id": "call_note",
            "name": _prompted(str(given))[0],
            "arguments": _prompted(str(given))[1],
            "status": "completed",
        }
    )
    return Reply(
        body=json.dumps(
            {
                "id": f"resp_{uuid.uuid4().hex[:12]}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-4o-mini",
                "output": [dict(output)],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            }
        ).encode()
    )


def _guardrail(name: str, api_base: str, timeout: float | None = None) -> Mapping[str, object]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "post_mcp_call",
            "default_on": False,
            "api_base": api_base,
            **({} if timeout is None else {"timeout": timeout}),
        },
    }


def _events(raw: str) -> tuple[Mapping[str, JsonValue], ...]:
    return tuple(object_value(json.loads(line[5:])) for line in raw.splitlines() if line.startswith("data:"))


def _guardrail_entries(row: Mapping[str, JsonValue]) -> tuple[Mapping[str, JsonValue], ...]:
    logged: Final = object_value(row["metadata"]).get("guardrail_information") or []
    return tuple(object_value(entry) for entry in list_value(logged))


def _row_entries(
    rows: Sequence[Mapping[str, JsonValue]],
) -> Iterator[tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]]:
    for row in rows:
        yield from ((row, entry) for entry in _guardrail_entries(row))


def _recorded(rows: Sequence[Mapping[str, JsonValue]], guardrail: str) -> tuple[Recorded, ...]:
    return tuple(
        Recorded(
            str(row["call_type"]),
            str(row["status"]),
            str(entry["guardrail_mode"]),
            str(entry["guardrail_status"]),
            float(str(entry["duration"])),
        )
        for row, entry in _row_entries(rows)
        if entry.get("guardrail_name") == guardrail
    )


def _server_ids(proxy: Gateway) -> Mapping[str, str]:
    listed: Final = proxy.request("GET", "/v1/mcp/server")
    assert listed.status_code == 200, listed.text
    return {
        string_value(object_value(server)["server_name"]): string_value(object_value(server)["server_id"])
        for server in list_value(json.loads(listed.text))
    }


def _progressed(event: Mapping[str, JsonValue], gate: threading.Event) -> Mapping[str, JsonValue]:
    if event.get("method") == "notifications/progress":
        gate.set()
    return event


@dataclass(frozen=True, slots=True)
class Rig:
    owned: OwnedProxy
    scenario: Scenario
    vendor: Wire
    released: threading.Event
    gate: threading.Event
    answers: SimpleQueue[str]
    guardrails: Guardrails
    keyed: Server
    listed: Server
    monitored: Server
    models: Mapping[Surface, str]

    @property
    def proxy(self) -> Gateway:
        return self.owned.gateway

    def key(self, server: Server, *guardrails: str) -> str:
        return self.scenario.key(
            object_permission={"mcp_servers": [server.identity]},
            **({"guardrails": list(guardrails)} if guardrails else {}),
        )

    def call(self, entry: Entry, key: str, server: Server, tool: str, arguments: Mapping[str, str]) -> Outcome:
        return McpCaller(self.proxy, key, entry, server.name).call(
            server.tool(tool), dict(arguments), server_id=server.identity
        )

    def blocks(self, route: Route, key: str, server: Server, note: str) -> bool:
        """Whether the guardrail withheld ``note`` from the caller, or from the model on ``/v1/responses``."""
        if route == "responses":
            fed: Final = self.ask("responses", key, server, note)
            assert (BLOCK_REASON in fed) != (note in fed), fed
            return BLOCK_REASON in fed
        outcome: Final = self.call(route, key, server, "note", {"note": note})
        assert outcome.ok == (note in outcome.raw) and (outcome.ok or BLOCK_REASON in outcome.raw), outcome.raw
        return not outcome.ok

    def ask(self, surface: Surface, key: str, server: Server, note: str) -> str:
        """The tool output the model was handed after the gateway ran ``note`` for it."""
        prompt: Final = f"call {server.tool('note')} with {json.dumps({'note': note})}"
        model: Final = self.models[surface]
        path, body = {
            "responses": ("/v1/responses", {"model": model, "input": prompt}),
            "chat": ("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt}]}),
            "messages": (
                "/v1/messages",
                {"model": model, "max_tokens": 64, "messages": [{"role": "user", "content": prompt}]},
            ),
        }[surface]
        response: Final = self.proxy.client.post(
            path, headers={"Authorization": f"Bearer {key}"}, json={**body, "tools": [GATEWAY_TOOLS]}, timeout=90
        )
        assert response.status_code == 200, response.text
        fed: Final = tuple(self.answers.get_nowait() for _ in range(self.answers.qsize()))
        assert len(fed) == 1, f"the model must be handed the tool output once: {fed} {response.text}"
        return fed[0]

    def stream_progress(self, key: str, step: str, final: str) -> tuple[Mapping[str, JsonValue], ...]:
        """Calls the progress tool on ``/mcp``. The server sends its result only once the caller has the progress."""
        self.gate.clear()
        try:
            with self.proxy.client.stream(
                "POST",
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": self.keyed.tool("progress"),
                        "arguments": {"step": step, "final": final},
                        "_meta": {"progressToken": uuid.uuid4().hex},
                    },
                },
                headers={"x-litellm-api-key": key, "Accept": "application/json, text/event-stream"},
                timeout=60,
            ) as response:
                assert response.status_code == 200, response.read()
                return tuple(_progressed(event, self.gate) for event in _events_of(response.iter_lines()))
        finally:
            self.gate.set()

    @contextmanager
    def holding(self) -> Iterator[str]:
        """A marker that makes the vendor hold its reply until the block ends."""
        self.released.clear()
        try:
            yield HOLD_MARK
        finally:
            self.released.set()

    def scans(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return tuple(
            (str(body.get("input_type")), tuple(str(text) for text in body.get("texts") or ()))
            for body in (json.loads(request.body) for request in self.vendor.drain())
        )

    def tool_rows(self, key: str, *, through_model: bool = False) -> tuple[Mapping[str, JsonValue], ...]:
        return tuple(
            eventually(
                lambda: read_rows(TOOL_ROWS, (sha256(key.encode()).hexdigest(),)),
                lambda found: (
                    any(row["call_type"] == "call_mcp_tool" for row in found)
                    and (not through_model or any(row["call_type"] != "call_mcp_tool" for row in found))
                ),
                seconds=70,
            )
        )

    def recorded(self, key: str, guardrail: str, *, through_model: bool = False) -> tuple[Recorded, ...]:
        return _recorded(self.tool_rows(key, through_model=through_model), guardrail)

    def guardrail_id(self, name: str) -> str:
        listed: Final = list_value(self.proxy.get("/v2/guardrails/list")["guardrails"])
        ids: Final = tuple(
            string_value(object_value(row)["guardrail_id"])
            for row in listed
            if object_value(row)["guardrail_name"] == name
        )
        assert len(ids) == 1, listed
        return ids[0]


def _events_of(lines: Iterator[str]) -> Iterator[Mapping[str, JsonValue]]:
    return (object_value(json.loads(line[5:])) for line in lines if line.startswith("data:"))


def _config(
    guardrails: Sequence[Mapping[str, object]], servers: Mapping[str, object], settings: Mapping[str, bool]
) -> str:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    return yaml.safe_dump(
        {
            **config,
            "guardrails": [dict(guardrail) for guardrail in guardrails],
            "litellm_settings": {**(config.get("litellm_settings") or {}), **settings},
            "mcp_servers": {**(config.get("mcp_servers") or {}), **servers},
        }
    )


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    assert os.environ.get("LITELLM_LICENSE"), (
        "key-level guardrails are enterprise-only: these tests need LITELLM_LICENSE (CI forwards it)"
    )
    root: Final = tmp_path_factory.mktemp("post-mcp-call-paths")
    suffix: Final = uuid.uuid4().hex[:8]
    guardrails: Final = Guardrails(
        checked=f"pmc-checked-{suffix}",
        hurried=f"pmc-hurried-{suffix}",
        gone=f"pmc-gone-{suffix}",
        listed=f"pmc-listed-{suffix}",
        monitored=f"pmc-monitored-{suffix}",
    )
    listed_name: Final = f"pmclisted{suffix}"
    monitored_name: Final = f"pmcmonitored{suffix}"
    released: Final = threading.Event()
    gate: Final = threading.Event()
    answers: Final[SimpleQueue[str]] = SimpleQueue()
    with (
        gateway_from_environment() as gateway,
        wire_server(_vendor(released)) as vendor,
        wire_server(_peer(gate)) as peer,
        wire_server(_model(answers)) as model,
    ):
        upstream: Final = {"transport": "http", "url": peer.url + "/mcp"}
        path: Final = root / "post-mcp-call-paths.yaml"
        path.write_text(
            _config(
                (
                    _guardrail(guardrails.checked, vendor.url),
                    _guardrail(guardrails.hurried, vendor.url, timeout=HURRY_SECONDS),
                    _guardrail(guardrails.gone, f"http://127.0.0.1:{allocate_port()}"),
                    _guardrail(guardrails.listed, vendor.url),
                    _guardrail(guardrails.monitored, vendor.url),
                ),
                {
                    listed_name: {**upstream, "guardrails": [guardrails.listed]},
                    monitored_name: {**upstream, "guardrails": [guardrails.monitored]},
                },
                {"personal_key_model_access_from_teams": True},
            )
        )
        with (
            owned_proxy_process(gateway, root, {}, config=path, workers=2) as owned,
            owned.gateway.scenario() as scenario,
        ):
            keyed_name: Final = f"pmckeyed{suffix}"
            keyed: Final = Server(keyed_name, register_mcp(scenario, McpPeer(upstream["url"], Queue()), keyed_name))
            ids: Final = _server_ids(owned.gateway)
            models: Final = MappingProxyType(
                {
                    "responses": scenario.model(model="openai/responses/gpt-4o-mini", api_base=model.url + "/v1"),
                    "chat": scenario.model(model="openai/gpt-4o-mini", api_base=model.url + "/v1"),
                    "messages": scenario.model(model="anthropic/claude-sonnet-4-5", api_base=model.url + "/v1"),
                }
            )
            vendor.drain()
            yield Rig(
                owned,
                scenario,
                vendor,
                released,
                gate,
                answers,
                guardrails,
                keyed,
                Server(listed_name, ids[listed_name]),
                Server(monitored_name, ids[monitored_name]),
                models,
            )


@pytest.mark.parametrize("blocks", (False, True), ids=("passes", "blocks"))
@pytest.mark.parametrize("route", ROUTES)
def test_a_guardrail_the_mcp_server_lists_is_recorded_once_on_the_tool_call_spend_log(
    rig: Rig, route: Route, blocks: bool
) -> None:
    rig.scans()
    note: Final = f"{BLOCK_MARK if blocks else 'listed'} {route} {uuid.uuid4().hex}"
    key: Final = rig.key(rig.listed)
    assert rig.blocks(route, key, rig.listed, note) == blocks
    assert rig.scans() == (("response", (note,)),), "the server's guardrail must scan the tool result exactly once"
    recorded: Final = rig.recorded(key, rig.guardrails.listed, through_model=route == "responses")
    assert [(run.call_type, run.mode, run.status) for run in recorded] == [
        ("call_mcp_tool", "post_mcp_call", INTERVENED if blocks else PASSED)
    ], recorded
    assert recorded[0].duration >= VENDOR_SECONDS, recorded


def test_the_guardrails_monitor_counts_every_run_of_a_guardrail_the_mcp_server_lists(rig: Rig) -> None:
    calls: Final = tuple(product(("monitored", BLOCK_MARK), ROUTES))
    outcomes: Final = tuple(
        rig.blocks(route, rig.key(rig.monitored), rig.monitored, f"{marker} {route} {uuid.uuid4().hex}")
        for marker, route in calls
    )
    assert outcomes == tuple(marker == BLOCK_MARK for marker, _ in calls), outcomes
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    path: Final = f"/guardrails/usage/detail/{rig.guardrail_id(rig.guardrails.monitored)}"
    detail: Final = eventually(
        lambda: rig.proxy.get(path, window), lambda body: body["requestsEvaluated"] == len(calls), seconds=90
    )
    assert (detail["requestsEvaluated"], detail["failRate"]) == (len(calls), 50.0), detail


@pytest.mark.parametrize("blocks", (False, True), ids=("passes", "blocks"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_personal_key_reaching_the_server_through_a_team_grant_has_its_run_recorded(
    rig: Rig, entry: Entry, blocks: bool
) -> None:
    team: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.keyed.identity]})
    key: Final = rig.scenario.key(user_id=rig.scenario.member(team), guardrails=[rig.guardrails.checked])
    rig.scans()
    note: Final = f"{BLOCK_MARK if blocks else 'granted'} {entry} {uuid.uuid4().hex}"
    assert rig.blocks(entry, key, rig.keyed, note) == blocks
    assert rig.scans() == (("response", (note,)),), "the key's guardrail must scan the tool result exactly once"
    rows: Final = rig.tool_rows(key)
    facts: Final = [(row["call_type"], row["status"], row["team_id"]) for row in rows]
    recorded: Final = _recorded(rows, rig.guardrails.checked)
    assert [(run.call_type, run.mode, run.status) for run in recorded] == [
        ("call_mcp_tool", "post_mcp_call", INTERVENED if blocks else PASSED)
    ], (recorded, facts)
    assert recorded[0].duration >= VENDOR_SECONDS, recorded
    assert [team_id for _, status, team_id in facts if status == "success"] == ([] if blocks else [team]), (
        "a passed call is billed to the granting team",
        facts,
    )


@pytest.mark.parametrize("blocks", (False, True), ids=("passes", "blocks"))
@pytest.mark.parametrize("surface", ("chat", "messages"))
def test_a_key_guardrail_run_on_a_tool_the_model_calls_is_recorded_once_on_the_tool_call_spend_log(
    rig: Rig, surface: Surface, blocks: bool
) -> None:
    key: Final = rig.key(rig.keyed, rig.guardrails.checked)
    rig.scans()
    note: Final = f"{BLOCK_MARK if blocks else 'asked'} {surface} {uuid.uuid4().hex}"
    fed: Final = rig.ask(surface, key, rig.keyed, note)
    assert (BLOCK_REASON in fed, note in fed) == (blocks, not blocks), fed
    assert rig.scans() == (("response", (note,)),), "the key's guardrail must scan the tool result exactly once"
    recorded: Final = rig.recorded(key, rig.guardrails.checked, through_model=True)
    assert [(run.call_type, run.mode, run.status) for run in recorded] == [
        ("call_mcp_tool", "post_mcp_call", INTERVENED if blocks else PASSED)
    ], recorded


@pytest.mark.parametrize("withheld", (False, True), ids=("forwarded", "withheld"))
def test_progress_messages_are_scanned_but_only_the_tool_result_run_is_recorded(rig: Rig, withheld: bool) -> None:
    key: Final = rig.key(rig.keyed, rig.guardrails.checked)
    rig.scans()
    step: Final = f"{BLOCK_MARK if withheld else 'halfway'} {uuid.uuid4().hex}"
    final: Final = f"finished {uuid.uuid4().hex}"
    events: Final = rig.stream_progress(key, step, final)
    progress: Final = tuple(
        object_value(event["params"]) for event in events if event.get("method") == "notifications/progress"
    )
    assert [(entry["progress"], entry.get("message")) for entry in progress] == [(1, None if withheld else step)], (
        events
    )
    results: Final = tuple(object_value(event["result"]) for event in events if "result" in event)
    assert [object_value(list_value(result["content"])[0])["text"] for result in results] == [final], events
    assert rig.scans() == (("response", (step,)), ("response", (final,))), "each progress message and the result"
    recorded: Final = rig.recorded(key, rig.guardrails.checked)
    assert [(run.call_type, run.row_status, run.mode, run.status) for run in recorded] == [
        ("call_mcp_tool", "success", "post_mcp_call", PASSED)
    ], recorded


def _elicited(outcome: Outcome) -> tuple[tuple[JsonValue, tuple[JsonValue, ...]], ...]:
    errors: Final = tuple(object_value(event["error"]) for event in _events(outcome.raw) if "error" in event)
    return tuple(
        (
            error["code"],
            tuple(object_value(item)["message"] for item in list_value(object_value(error["data"])["elicitations"])),
        )
        for error in errors
    )


@pytest.mark.parametrize(
    ("entry", "blocks"), (("mcp", False), ("mcp", True), ("rest", False)), ids=("mcp-passes", "mcp-blocks", "rest")
)
def test_a_url_elicitation_scan_is_recorded_on_the_failed_tool_call_spend_log(
    rig: Rig, entry: Entry, blocks: bool
) -> None:
    key: Final = rig.key(rig.keyed, rig.guardrails.checked)
    rig.scans()
    message: Final = f"{BLOCK_MARK if blocks else 'sign in'} {uuid.uuid4().hex}"
    outcome: Final = rig.call(entry, key, rig.keyed, "consent", {"message": message})
    flattened: Final = f"MCPError: {ELICITATION_ERROR}"
    if entry == "rest":
        assert (outcome.status, outcome.text) == (200, flattened), outcome.raw
    elif blocks:
        assert BLOCK_REASON in outcome.raw and message not in outcome.raw, outcome.raw
    else:
        assert _elicited(outcome) == ((-32042, (message,)),), outcome.raw
    scanned: Final = (flattened,) if entry == "rest" else (ELICITATION_ERROR, message)
    assert rig.scans() == (("response", scanned),), "the elicitation must be scanned exactly once"
    recorded: Final = rig.recorded(key, rig.guardrails.checked)
    assert [(run.call_type, run.row_status, run.mode, run.status) for run in recorded] == [
        ("call_mcp_tool", "failure", "post_mcp_call", INTERVENED if blocks else PASSED)
    ], recorded


@pytest.mark.parametrize("failure", ("timeout", "error", "unreachable"))
@pytest.mark.parametrize("route", ROUTES)
def test_a_vendor_that_fails_to_answer_still_fails_the_result_closed_and_is_recorded_as_failed_to_respond(
    rig: Rig, route: Route, failure: Failure
) -> None:
    guardrail: Final = {
        "timeout": rig.guardrails.hurried,
        "error": rig.guardrails.checked,
        "unreachable": rig.guardrails.gone,
    }[failure]
    key: Final = rig.key(rig.keyed, guardrail)
    rig.scans()
    with rig.holding() as hold:
        note: Final = f"{hold if failure == 'timeout' else FAIL_MARK} {route} {uuid.uuid4().hex}"
        if route == "responses":
            fed: Final = rig.ask("responses", key, rig.keyed, note)
            assert note not in fed, fed
        else:
            outcome: Final = rig.call(route, key, rig.keyed, "note", {"note": note})
            assert not outcome.ok and note not in outcome.raw, outcome.raw
            assert (outcome.status, "Generic Guardrail API failed" in outcome.raw) == (
                200 if route == "mcp" else 500,
                True,
            ), outcome.raw
    assert rig.scans() == (() if failure == "unreachable" else (("response", (note,)),)), "one attempt at the vendor"
    recorded: Final = rig.recorded(key, guardrail, through_model=route == "responses")
    assert [(run.call_type, run.mode, run.status) for run in recorded] == [
        ("call_mcp_tool", "post_mcp_call", FAILED_TO_RESPOND)
    ], recorded
    assert recorded[0].duration >= {"timeout": HURRY_SECONDS - 0.1}.get(failure, 0.0), recorded


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_result_with_two_text_blocks_is_scanned_once_and_recorded_once(rig: Rig, entry: Entry) -> None:
    key: Final = rig.key(rig.keyed, rig.guardrails.checked)
    rig.scans()
    first: Final = f"clean part {uuid.uuid4().hex}"
    second: Final = f"{BLOCK_MARK} part {uuid.uuid4().hex}"
    outcome: Final = rig.call(entry, key, rig.keyed, "pair", {"first": first, "second": second})
    assert not outcome.ok and BLOCK_REASON in outcome.raw, outcome.raw
    assert first not in outcome.raw and second not in outcome.raw, outcome.raw
    assert rig.scans() == (("response", (first, second)),), "both blocks go to the vendor in one scan"
    recorded: Final = rig.recorded(key, rig.guardrails.checked)
    assert [(run.call_type, run.row_status, run.status) for run in recorded] == [
        ("call_mcp_tool", "failure", INTERVENED)
    ], recorded


def test_a_concurrent_burst_on_two_workers_records_exactly_one_run_per_tool_call(rig: Rig) -> None:
    assert len(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2, seconds=60)) == 2
    key: Final = rig.key(rig.keyed, rig.guardrails.checked)
    rig.scans()
    passing: Final = f"burst {uuid.uuid4().hex}"
    blocked: Final = f"{BLOCK_MARK} burst {uuid.uuid4().hex}"
    cases: Final = tuple(product(ENTRIES, (passing, blocked), range(4)))
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        outcomes: Final = tuple(pool.map(lambda case: rig.blocks(case[0], key, rig.keyed, case[1]), cases))
    assert outcomes == tuple(note == blocked for _, note, _ in cases), outcomes
    assert Counter(rig.scans()) == Counter({("response", (passing,)): 8, ("response", (blocked,)): 8})
    rows: Final = eventually(
        lambda: read_rows(TOOL_ROWS, (sha256(key.encode()).hexdigest(),)),
        lambda found: len(found) >= len(cases),
        seconds=90,
    )
    per_row: Final = Counter(
        (str(row["status"]), tuple(run.status for run in _recorded([row], rig.guardrails.checked))) for row in rows
    )
    assert per_row == Counter({("success", (PASSED,)): 8, ("failure", (INTERVENED,)): 8}), rows


def _note_row(row: Mapping[str, JsonValue], guardrail: str) -> tuple[str, str, tuple[str, ...]]:
    called: Final = object_value(object_value(row["metadata"])["mcp_tool_call_metadata"])
    return (
        str(object_value(called["arguments"])["note"]),
        str(row["status"]),
        tuple(run.status for run in _recorded([row], guardrail)),
    )


def _rows_by_note(database_url: str, guardrail: str) -> Mapping[tuple[str, str, tuple[str, ...]], int]:
    rows: Final = read_rows(
        'SELECT call_type, status, metadata FROM "LiteLLM_SpendLogs" WHERE call_type = %s',
        ("call_mcp_tool",),
        database_url=database_url,
    )
    return Counter(_note_row(row, guardrail) for row in rows)


def test_a_postgres_outage_while_the_spend_rows_are_written_lands_every_tool_call_row_once_with_its_run(
    tmp_path: Path,
) -> None:
    suffix: Final = uuid.uuid4().hex[:8]
    guardrail: Final = f"pmc-outage-{suffix}"
    name: Final = f"pmcoutage{suffix}"
    with (
        gateway_from_environment() as gateway,
        wire_server(_vendor(threading.Event())) as vendor,
        wire_server(_peer(threading.Event())) as peer,
        scratch_database() as database_url,
        database_relay(database_url, SPEND_LOG_INSERT) as (relay, relayed_url),
    ):
        path: Final = tmp_path / "post-mcp-call-outage.yaml"
        path.write_text(
            _config(
                (_guardrail(guardrail, vendor.url),),
                {name: {"transport": "http", "url": peer.url + "/mcp", "guardrails": [guardrail]}},
                {},
            )
        )
        with (
            owned_proxy(
                gateway, tmp_path, {"DATABASE_URL": plaintext_database_url(relayed_url)}, config=path, workers=2
            ) as proxy,
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            server: Final = Server(name, _server_ids(proxy)[name])

            def call(entry: Entry, note: str) -> bool:
                outcome: Final = McpCaller(proxy, proxy.key, entry, name).call(
                    server.tool("note"), {"note": note}, server_id=server.identity
                )
                assert outcome.ok == (note in outcome.raw) and (outcome.ok or BLOCK_REASON in outcome.raw), outcome.raw
                return not outcome.ok

            def burst(label: str) -> tuple[tuple[str, bool], ...]:
                notes: Final = tuple(
                    (entry, f"{BLOCK_MARK if blocks else 'kept'} {label} {entry} {index} {uuid.uuid4().hex}")
                    for entry, blocks, index in product(ENTRIES, (False, True), range(2))
                )
                return tuple(zip((note for _, note in notes), pool.map(lambda case: call(*case), notes), strict=True))

            relay.arm()
            during: Final = burst("outage")
            assert relay.tripped.wait(90), "no spend log write reached the database after the burst"
            assert relay.reconnected.wait(90), "the proxy never reconnected to the database after the outage"
            assert relay.refused >= 1, "the database was never unreachable while the rows were written"
            calls: Final = during + burst("recovered")
            assert [blocked for _, blocked in calls] == [BLOCK_MARK in note for note, _ in calls], calls
            expected: Final = Counter(
                (note, "failure" if blocked else "success", (INTERVENED if blocked else PASSED,))
                for note, blocked in calls
            )
            landed: Final = eventually(
                lambda: _rows_by_note(database_url, guardrail),
                lambda found: {note for note, _, _ in expected} <= {note for note, _, _ in found},
                seconds=120,
            )
            assert dict(landed) == dict(expected), landed
