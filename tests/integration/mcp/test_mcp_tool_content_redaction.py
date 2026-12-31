"""With message logging off, an MCP tool call's arguments and a failed tool's text reach no spend row and no callback,
while the MCP server, the guardrail and the caller still get them, through a real proxy with two workers.

The scripted MCP server, the Akto `/api/http-proxy` service and the callback sink are the only doubles.
"""

import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.database import read_rows
from integration._support.mcp import (
    EntryPoint,
    McpCaller,
    McpPeer,
    ScriptedTool,
    register_mcp,
    scripted_peer,
    tool_calls,
)
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

COST: Final = 0.25
PROBES: Final = ("plain_first", "turned_off", "opted_out", "plain_last")
SYNC_FAILURE_PROBES: Final = ("sync_plain", "sync_turned_off", "sync_opted_out")
REDACTED_PROBES: Final = frozenset({"turned_off", "opted_out", "sync_turned_off", "sync_opted_out"})
REQUEST_GUARDRAIL: Final = "request-content-filter"
ASK_FOR_REDACTION: Final = {"x-litellm-enable-message-redaction": "true"}
SPEND_ROWS: Final = 'SELECT to_jsonb(log) AS log FROM "LiteLLM_SpendLogs" log WHERE api_key = %s AND call_type = %s'
INDEXED_TOOLS: Final = 'SELECT tool_name FROM "LiteLLM_SpendLogToolIndex" WHERE request_id = %s'
CONTENT_FIELDS: Final = frozenset({"arguments", "result"})
INTERNAL_FLAG: Final = {"keep_mcp_tool_arguments": True}


def _answer(params: Mapping[str, object]) -> Mapping[str, object]:
    arguments: Final = params["arguments"]
    assert isinstance(arguments, dict), params
    return {"content": [{"type": "text", "text": f"reply to {arguments['note']}"}], "isError": arguments["fail"]}


def _chat_model_that_calls(tool: str, arguments: Mapping[str, object]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=b'{"object": "list", "data": []}')
        answered: Final = any(message["role"] == "tool" for message in json.loads(request.body)["messages"])
        call: Final = {
            "id": "call_lookup",
            "type": "function",
            "function": {"name": tool, "arguments": json.dumps(arguments)},
        }
        message: Final = {"content": "done"} if answered else {"content": None, "tool_calls": [call]}
        return Reply(
            body=json.dumps(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop" if answered else "tool_calls",
                            "message": {"role": "assistant", **message},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode()
        )

    return respond


def _model_that_calls(tool: str, arguments: Mapping[str, object]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=b'{"object": "list", "data": []}')
        turns: Final = json.loads(request.body)["input"]
        answered: Final = any(isinstance(turn, dict) and turn.get("type") == "function_call_output" for turn in turns)
        output: Final = (
            {
                "type": "message",
                "id": "msg_done",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }
            if answered
            else {
                "type": "function_call",
                "id": "fc_lookup",
                "call_id": "call_lookup",
                "name": tool,
                "arguments": json.dumps(arguments),
                "status": "completed",
            }
        )
        return Reply(
            body=json.dumps(
                {
                    "id": f"resp_{uuid.uuid4().hex}",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "gpt-4o-mini",
                    "output": [output],
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                }
            ).encode()
        )

    return respond


def _config(root: Path, akto_url: str, *, redact: bool, ledger: bool) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configured: Final = {
        **config,
        "litellm_settings": {
            **config.get("litellm_settings", {}),
            "turn_off_message_logging": redact,
            "callbacks": [f"integration._support.mcp_log_probe.{name}" for name in (*PROBES, *SYNC_FAILURE_PROBES)],
        },
        "general_settings": {
            **config.get("general_settings", {}),
            "store_prompts_in_spend_logs": True,
            "use_spend_logs_ledger": ledger,
        },
        "guardrails": [
            {
                "guardrail_name": "akto-mcp-reply",
                "litellm_params": {
                    "guardrail": "akto",
                    "mode": "post_mcp_call",
                    "default_on": True,
                    "akto_base_url": akto_url,
                    "akto_api_key": "synthetic-akto-key",
                },
            },
            {
                "guardrail_name": REQUEST_GUARDRAIL,
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "blocked_words": [{"keyword": "never-sent", "action": "BLOCK"}],
                },
            },
        ],
    }
    path: Final = root / "mcp-tool-content-redaction.yaml"
    path.write_text(yaml.safe_dump(configured))
    return path


def _callback_settings(**callback_vars: JsonValue) -> dict[str, JsonValue]:
    """Key or team metadata that saves callback_vars for a failure callback."""
    return {
        "logging": [{"callback_name": "langfuse", "callback_type": "failure", "callback_vars": callback_vars}],
    }


def _object(value: JsonValue) -> dict[str, JsonValue]:
    parsed: Final = json.loads(value) if isinstance(value, str) else value
    assert isinstance(parsed, dict), value
    return parsed


@dataclass(frozen=True, slots=True)
class Logged:
    row: dict[str, JsonValue]
    events: Mapping[str, dict[str, JsonValue]]


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    peer: McpPeer
    akto: Wire
    sink: Wire
    scenario: Scenario
    alias: str
    server_id: str
    redacts_every_log: bool

    def _key(self, key_redacts: bool | None) -> str:
        """A key for the server, which sets message logging itself unless key_redacts is None."""
        return self.scenario.key(
            object_permission={"mcp_servers": [self.server_id]},
            metadata={}
            if key_redacts is None
            else _callback_settings(turn_off_message_logging=str(key_redacts).lower()),
        )

    def _key_asking_for_the_internal_flag(self, *, on_the_team: bool) -> str:
        servers: Final = {"mcp_servers": [self.server_id]}
        asks: Final = {**_callback_settings(keep_mcp_tool_arguments="true"), **INTERNAL_FLAG}
        if not on_the_team:
            return self.scenario.key(object_permission=servers, metadata=asks)
        return self.scenario.key(
            object_permission=servers, team_id=self.scenario.team(object_permission=servers, metadata=asks)
        )

    def call(
        self,
        entry: EntryPoint,
        marker: str,
        *,
        fail: bool,
        headers: Mapping[str, str] = {},
        key_redacts: bool | None = None,
    ) -> Logged:
        """Makes one tool call, checks the server, the guardrail and the caller got its content, returns its logs."""
        key: Final = self._key(key_redacts)
        arguments: Final = {"note": marker, "fail": fail}
        self.peer.drain()
        self.akto.drain()
        self.sink.drain()

        outcome: Final = McpCaller(self.proxy, key, entry, self.alias, headers=headers).call(
            f"{self.alias}-lookup", arguments, server_id=self.server_id
        )

        reply: Final = f"reply to {marker}"
        assert (outcome.text, outcome.error) == (reply, reply if fail else None), outcome.raw
        assert [call["body"]["params"]["arguments"] for call in tool_calls(self.peer.drain())] == [arguments]
        scans: Final = tuple(json.loads(request.body) for request in self.akto.drain())
        assert any(marker in str(scan["requestPayload"]) and reply in str(scan["responsePayload"]) for scan in scans)
        return self._logs(key)

    def call_asking_for_the_internal_flag(self, marker: str, *, on_the_team: bool, from_a_model: bool) -> Logged:
        """Makes a call that fails, asking for the flag with everything a caller controls, its saved settings too."""
        key: Final = self._key_asking_for_the_internal_flag(on_the_team=on_the_team)
        body: Final = {**INTERNAL_FLAG, "metadata": INTERNAL_FLAG, "standard_callback_dynamic_params": INTERNAL_FLAG}
        headers: Final = dict.fromkeys(("keep_mcp_tool_arguments", "x-litellm-keep-mcp-tool-arguments"), "true")
        if from_a_model:
            return self._run_for_a_model(
                key,
                marker,
                "/v1/responses",
                "openai/responses/gpt-4o-mini",
                _model_that_calls,
                {"input": "look it up", **body},
                headers=headers,
                fail=True,
            )
        self.sink.drain()
        response: Final = self.proxy.client.post(
            "/mcp-rest/tools/call",
            headers={"Authorization": f"Bearer {key}", **headers},
            json={
                "server_id": self.server_id,
                "name": f"{self.alias}-lookup",
                "arguments": {"note": marker, "fail": True},
                **body,
            },
        )
        assert marker in response.text, response.text
        return self._logs(key)

    def call_from_a_model(self, marker: str, *, fail: bool, key_redacts: bool) -> Logged:
        """Has a model call the tool through /v1/responses with a key that sets message logging itself."""
        return self._run_for_a_model(
            self._key(key_redacts),
            marker,
            "/v1/responses",
            "openai/responses/gpt-4o-mini",
            _model_that_calls,
            {"input": "look it up"},
            fail=fail,
        )

    def call_from_a_guarded_chat(self, marker: str) -> Logged:
        """Has a model call the tool through /v1/chat/completions, on a request with a guardrail and the header."""
        return self._run_for_a_model(
            self._key(None),
            marker,
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            _chat_model_that_calls,
            {"messages": [{"role": "user", "content": "look it up"}], "guardrails": [REQUEST_GUARDRAIL]},
            headers=ASK_FOR_REDACTION,
        )

    def _run_for_a_model(
        self,
        key: str,
        marker: str,
        path: str,
        provider_model: str,
        script: Callable[[str, Mapping[str, object]], Callable[[Request], Reply]],
        body: Mapping[str, object],
        *,
        headers: Mapping[str, str] = {},
        fail: bool = False,
    ) -> Logged:
        arguments: Final = {"note": marker, "fail": fail}
        with wire_server(script(f"{self.alias}-lookup", arguments)) as provider:
            model: Final = self.scenario.model(model=provider_model, api_base=f"{provider.url}/v1")
            self.peer.drain()
            self.sink.drain()
            response: Final = self.proxy.client.post(
                path,
                headers={"Authorization": f"Bearer {key}", **headers},
                json={
                    "model": model,
                    "tools": [
                        {
                            "type": "mcp",
                            "server_url": f"litellm_proxy/mcp/{self.alias}",
                            "server_label": "litellm",
                            "require_approval": "never",
                        }
                    ],
                    **body,
                },
                timeout=90,
            )
        assert response.status_code == 200, response.text
        assert [call["body"]["params"]["arguments"] for call in tool_calls(self.peer.drain())] == [arguments]
        return self._logs(key)

    def _logs(self, key: str) -> Logged:
        (stored,) = eventually(
            lambda: read_rows(SPEND_ROWS, (sha256(key.encode()).hexdigest(), "call_mcp_tool")),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        row: Final = _object(stored["log"])
        loggers: Final = (*PROBES, *(SYNC_FAILURE_PROBES if row["status"] == "failure" else ()))
        eventually(self.sink.received.qsize, lambda count: count >= len(loggers), seconds=30)
        events: Final = tuple(json.loads(request.body) for request in self.sink.drain())
        assert sorted(event["logger"] for event in events) == sorted(loggers), events
        return Logged(row, {event["logger"]: event for event in events})


@pytest.fixture(
    scope="module",
    params=[(True, False), (True, True), (False, True)],
    ids=["global-legacy_rows", "global-ledger_rows", "per_callback-ledger_rows"],
)
def rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    redact, ledger = request.param
    root: Final = tmp_path_factory.mktemp("mcp-tool-content-redaction")
    alias: Final = "redact" + uuid.uuid4().hex[:8]
    with (
        gateway_from_environment() as gateway,
        wire_server(lambda _: Reply(body=b'{"data": {"guardrailsResult": {"Allowed": true}}}')) as akto,
        wire_server(lambda _: Reply()) as sink,
        scripted_peer(ScriptedTool("lookup", _answer)) as peer,
        owned_proxy_process(
            gateway,
            root,
            {"MCP_LOG_PROBE_URL": sink.url},
            config=_config(root, akto.url, redact=redact, ledger=ledger),
            workers=2,
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            mcp_info={"server_name": alias, "mcp_server_cost_info": {"default_cost_per_query": COST}},
        )
        yield Rig(owned.gateway, peer, akto, sink, scenario, alias, identity, redact)


def _tool_call(metadata: JsonValue) -> dict[str, JsonValue]:
    return _object(_object(metadata)["mcp_tool_call_metadata"])


def _stored_arguments(row: Mapping[str, JsonValue]) -> list[JsonValue]:
    """The arguments in the row's tool call entry and in its stored request body."""
    return [holder.get("arguments") for holder in (_tool_call(row["metadata"]), _object(row["proxy_server_request"]))]


def _logged_arguments(event: Mapping[str, JsonValue]) -> list[JsonValue]:
    """The arguments in the event's standard payload, in its own tool call entry and in its request body."""
    holders: Final = (
        _tool_call(_object(event["payload"])["metadata"]),
        _object(event["tool_call"]),
        _object(_object(event["request"])["body"]),
    )
    return [holder.get("arguments") for holder in holders]


@pytest.mark.parametrize("fail", [False, True], ids=["success", "tool_error"])
@pytest.mark.parametrize("entry", ("mcp", "rest"))
def test_redacted_tool_call_logs_carry_no_tool_content_and_keep_the_rest(
    rig: Rig, entry: EntryPoint, fail: bool
) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call(entry, marker, fail=fail, headers={} if rig.redacts_every_log else ASK_FOR_REDACTION)

    assert marker not in json.dumps(logged.row), logged.row
    for name, event in logged.events.items():
        assert marker not in json.dumps(event), (name, event)
        assert _tool_call(event["payload"]["metadata"]) == event["tool_call"], (name, event)
    stored: Final = _tool_call(logged.row["metadata"])
    assert CONTENT_FIELDS.isdisjoint(stored), stored
    assert {field: stored[field] for field in ("name", "mcp_server_name", "namespaced_tool_name")} == {
        "name": "lookup",
        "mcp_server_name": rig.alias,
        "namespaced_tool_name": f"{rig.alias}/lookup",
    }
    assert (logged.row["status"], float(str(logged.row["spend"])), logged.row["mcp_namespaced_tool_name"]) == (
        "failure" if fail else "success",
        0 if fail else COST,
        f"{rig.alias}/lookup",
    )
    indexed: Final = eventually(
        lambda: read_rows(INDEXED_TOOLS, (str(logged.row["request_id"]),)), lambda rows: len(rows) >= 1, seconds=30
    )
    assert [row["tool_name"] for row in indexed] == [f"{rig.alias}/lookup"]


@pytest.mark.parametrize("rig", [(False, True)], ids=["per_callback-ledger_rows"], indirect=True)
@pytest.mark.parametrize("entry", ("mcp", "rest"))
def test_a_redacting_callback_loses_the_arguments_and_the_callbacks_around_it_keep_them(
    rig: Rig, entry: EntryPoint
) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call(entry, marker, fail=False, headers={})

    for name, event in logged.events.items():
        assert (marker in json.dumps(event)) is (name not in REDACTED_PROBES), (name, event)
        expected = None if name in REDACTED_PROBES else {"note": marker, "fail": False}
        assert _logged_arguments(event) == [expected] * 3, (name, event)
    assert _tool_call(logged.row["metadata"])["arguments"] == {"note": marker, "fail": False}
    assert _object(logged.row["proxy_server_request"])["arguments"] == {"note": marker, "fail": False}


@pytest.mark.parametrize("rig", [(False, True)], ids=["per_callback-ledger_rows"], indirect=True)
@pytest.mark.parametrize("entry", ("mcp", "rest"))
def test_a_failed_calls_arguments_reach_only_the_callbacks_that_log_messages(rig: Rig, entry: EntryPoint) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call(entry, marker, fail=True, headers={})

    assert set(logged.events) == {*PROBES, *SYNC_FAILURE_PROBES}
    for name, event in logged.events.items():
        expected = None if name in REDACTED_PROBES else {"note": marker, "fail": True}
        assert _logged_arguments(event) == [expected] * 3, (name, event)


@pytest.mark.parametrize("rig", [(False, True)], ids=["per_callback-ledger_rows"], indirect=True)
def test_a_redaction_header_covers_a_tool_run_for_a_chat_request_with_a_guardrail(rig: Rig) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call_from_a_guarded_chat(marker)

    assert marker not in json.dumps(logged.row), logged.row
    for name, event in logged.events.items():
        assert marker not in json.dumps(event), (name, event)
    assert float(str(logged.row["spend"])) == COST, logged.row


@pytest.mark.parametrize(
    ("rig", "key_redacts"),
    [((False, True), True), ((True, True), False)],
    ids=["per_callback-ledger_rows-key_redacts", "global-ledger_rows-key_opts_out"],
    indirect=["rig"],
)
@pytest.mark.parametrize("fail", [False, True], ids=["success", "tool_error"])
def test_a_key_decides_whether_a_tool_run_for_a_model_logs_its_arguments_and_never_adds_the_result(
    rig: Rig, key_redacts: bool, fail: bool
) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call_from_a_model(marker, fail=fail, key_redacts=key_redacts)

    arguments: Final = None if key_redacts else {"note": marker, "fail": fail}
    assert _stored_arguments(logged.row) == [arguments] * 2, logged.row
    assert f"reply to {marker}" not in json.dumps(logged.row), logged.row
    for name, event in logged.events.items():
        expected = None if name in REDACTED_PROBES else arguments
        assert _logged_arguments(event) == [expected] * 3, (name, event)
        assert f"reply to {marker}" not in json.dumps(event), (name, event)
    assert float(str(logged.row["spend"])) == (0 if fail else COST), logged.row


@pytest.mark.parametrize(
    ("rig", "key_redacts"),
    [((False, True), True), ((True, False), False), ((True, True), False)],
    ids=["per_callback-ledger_rows-key_redacts", "global-legacy_rows-key_opts_out", "global-ledger_rows-key_opts_out"],
    indirect=["rig"],
)
@pytest.mark.parametrize("entry", ("mcp", "rest"))
def test_a_failed_calls_row_has_its_arguments_only_when_the_key_logs_messages(
    rig: Rig, entry: EntryPoint, key_redacts: bool
) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call(entry, marker, fail=True, key_redacts=key_redacts)

    arguments: Final = None if key_redacts else {"note": marker, "fail": True}
    assert _stored_arguments(logged.row) == [arguments] * 2, logged.row


@pytest.mark.parametrize(
    "rig", [(True, False), (True, True)], ids=["global-legacy_rows", "global-ledger_rows"], indirect=True
)
@pytest.mark.parametrize("on_the_team", [False, True], ids=["key", "team"])
@pytest.mark.parametrize("from_a_model", [False, True], ids=["direct", "run_for_a_model"])
def test_no_caller_can_set_the_internal_flag_that_keeps_arguments(
    rig: Rig, on_the_team: bool, from_a_model: bool
) -> None:
    marker: Final = "content-" + uuid.uuid4().hex

    logged: Final = rig.call_asking_for_the_internal_flag(marker, on_the_team=on_the_team, from_a_model=from_a_model)

    assert _stored_arguments(logged.row) == [None] * 2, logged.row
    assert marker not in json.dumps(logged.row), logged.row
    for name, event in logged.events.items():
        assert marker not in json.dumps(event), (name, event)
