"""A ``default_on`` ``post_mcp_call`` guardrail run lands report-only on the MCP tool call's spend log and log payload.

The scripted MCP server and the scripted guardrail vendor are the only doubles. A custom logging
callback records what every logging integration receives for each tool call.
"""

import json
import os
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain, product
from pathlib import Path
from typing import Final, Literal

import httpx2 as httpx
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
from integration._support.database import read_rows
from integration._support.mcp import McpCaller, ScriptedTool, register_mcp, scripted_peer
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

Entry = Literal["mcp", "rest"]
ENTRIES: Final[tuple[Entry, ...]] = ("mcp", "rest")
VENDOR_SECONDS: Final = 0.3
BLOCK_MARK: Final = "synthetic-default-on-block"
PRICED_BLOCK_MARK: Final = "synthetic-priced-block"
BLOCK_REASON: Final = "synthetic post_mcp_call block"
GUARDRAIL_COST: Final = 0.25
TOOL_PRICE: Final = 0.01
COLD_CALL_SECONDS: Final = 120.0
WARM_UP_SECONDS: Final = 300.0
WARM_UP_ROUTES: Final = ("mcp", "rest", "search")
PRICED_GUARDRAIL_MODULE: Final = f"""
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks


class PricedGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        blocked = any({PRICED_BLOCK_MARK!r} in text for text in inputs.get("texts") or ())
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={{"blocked": blocked}},
            request_data=request_data,
            guardrail_status="guardrail_intervened" if blocked else "success",
            event_type=GuardrailEventHooks.post_mcp_call,
            tracing_detail={{"guardrail_cost": {GUARDRAIL_COST!r}}},
        )
        if blocked:
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message={BLOCK_REASON!r})
        return inputs
"""
PAYLOAD_RECORDER_MODULE: Final = """
import json
import os

from litellm.integrations.custom_logger import CustomLogger


class PayloadRecorder(CustomLogger):
    def _record(self, kwargs):
        payload = kwargs.get("standard_logging_object") or {{}}
        if payload.get("call_type") != "call_mcp_tool":
            return
        line = json.dumps(
            {{
                "api_key": (payload.get("metadata") or {{}}).get("user_api_key_hash"),
                "status": payload.get("status"),
                "response_cost": payload.get("response_cost"),
                "guardrail_information": payload.get("guardrail_information") or [],
                "pid": os.getpid(),
            }},
            default=str,
        )
        with open({path!r}, "a") as sink:
            sink.write(line + "\\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs)


recorder = PayloadRecorder()
"""
TOOL_ROWS: Final = 'SELECT call_type, status, spend, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s'


def _vendor(request: Request) -> Reply:
    texts: Final = json.loads(request.body).get("texts") or []
    time.sleep(VENDOR_SECONDS)
    if any(BLOCK_MARK in text for text in texts):
        return Reply(body=json.dumps({"action": "BLOCKED", "blocked_reason": BLOCK_REASON}).encode())
    return Reply(body=json.dumps({"action": "NONE"}).encode())


def _note_tool() -> ScriptedTool:
    return ScriptedTool(
        "note",
        lambda params: {"content": [{"type": "text", "text": params["arguments"]["note"]}], "isError": False},
    )


def _digest(key: str) -> str:
    return sha256(key.encode()).hexdigest()


def _runs(logged: JsonValue) -> tuple[tuple[str, str, str, JsonValue, JsonValue], ...]:
    """Each guardrail run as (name, mode, status, cost, cost counted in spend)."""
    entries: Final = tuple(object_value(entry) for entry in list_value(logged or []))
    return tuple(
        (
            string_value(entry["guardrail_name"]),
            string_value(entry["guardrail_mode"]),
            string_value(entry["guardrail_status"]),
            entry.get("guardrail_cost"),
            entry.get("guardrail_cost_in_spend"),
        )
        for entry in entries
    )


def _sse_result(response: httpx.Response) -> Mapping[str, JsonValue]:
    assert response.status_code == 200, response.text
    data: Final = tuple(line[5:] for line in response.text.splitlines() if line.startswith("data:"))
    assert data, response.text
    return object_value(object_value(json.loads(data[-1]))["result"])


def _tool_call(name: str, arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": dict(arguments)}}


def _result_text(result: Mapping[str, JsonValue]) -> str:
    return string_value(object_value(list_value(result["content"])[0])["text"])


def _post(client: httpx.Client, path: str, key: str, body: Mapping[str, JsonValue]) -> httpx.Response:
    return client.post(
        path, headers={"x-litellm-api-key": key, "Accept": "application/json, text/event-stream"}, json=body
    )


def _search_and_call(client: httpx.Client, alias: str, key: str, note: str) -> Mapping[str, JsonValue]:
    found: Final = _sse_result(_post(client, "/mcp/proxy", key, _tool_call("search_tools", {"query": "note"})))
    assert not found.get("isError"), found
    hits: Final = tuple(object_value(hit) for hit in list_value(json.loads(_result_text(found))))
    tool_ids: Final = tuple(hit["tool_id"] for hit in hits if hit["name"] == f"{alias}-note")
    assert len(tool_ids) == 1, hits
    arguments: Final = {"tool_id": tool_ids[0], "arguments": {"note": note}}
    return _sse_result(_post(client, "/mcp/proxy", key, _tool_call("call_tool", arguments)))


@dataclass(frozen=True, slots=True)
class Run:
    key: str
    blocked: bool
    tool_output: str


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    vendor: Wire
    scenario: Scenario
    alias: str
    server_id: str
    always: str
    priced: str
    payloads: Path

    def key(self, *guardrails: str) -> str:
        return self.scenario.key(
            object_permission={"mcp_servers": [self.server_id]},
            **({"guardrails": list(guardrails)} if guardrails else {}),
        )

    def call_note(self, entry: Entry, note: str, *guardrails: str) -> Run:
        key: Final = self.key(*guardrails)
        outcome: Final = McpCaller(self.proxy, key, entry, self.alias).call(
            f"{self.alias}-note", {"note": note}, server_id=self.server_id
        )
        assert outcome.ok or BLOCK_REASON in outcome.raw, outcome.raw
        return Run(key, not outcome.ok, outcome.raw)

    def call_through_tool_search(self, note: str) -> Run:
        key: Final = self.key()
        called: Final = _search_and_call(self.proxy.client, self.alias, key, note)
        output: Final = _result_text(called)
        assert not called.get("isError") or BLOCK_REASON in output, called
        return Run(key, bool(called.get("isError")), output)

    def warm_up(self, workers: frozenset[int]) -> None:
        """Make every route's first, cold tool call on every proxy worker, with a long timeout, before any cell runs."""
        keys: Final = {route: self.key(self.priced) for route in WARM_UP_ROUTES}
        eventually(
            lambda: self._warm_round(keys),
            lambda served: all(pair in served for pair in product(keys, workers)),
            seconds=WARM_UP_SECONDS,
        )

    def _warm_round(self, keys: Mapping[str, str]) -> frozenset[tuple[str, JsonValue]]:
        """Call every route over one new connection, then return each (route, worker pid) a logged call came from."""
        name: Final = f"{self.alias}-note"
        with httpx.Client(base_url=self.proxy.client.base_url, timeout=COLD_CALL_SECONDS, trust_env=False) as fresh:
            mcp: Final = _post(fresh, "/mcp", keys["mcp"], _tool_call(name, {"note": "warm-up"}))
            rest: Final = _post(
                fresh,
                "/mcp-rest/tools/call",
                keys["rest"],
                {"name": name, "arguments": {"note": "warm-up"}, "server_id": self.server_id},
            )
            assert (mcp.status_code, rest.status_code) == (200, 200), (mcp.text, rest.text)
            searched: Final = _search_and_call(fresh, self.alias, keys["search"], "warm-up")
            assert not searched.get("isError"), searched
        return frozenset(chain.from_iterable(self._served_by(route, key) for route, key in keys.items()))

    def _served_by(self, route: str, key: str) -> Iterator[tuple[str, JsonValue]]:
        return ((route, payload["pid"]) for payload in self._payloads_of(key))

    def tool_row(self, key: str) -> dict[str, JsonValue]:
        rows: Final = eventually(
            lambda: read_rows(TOOL_ROWS, (_digest(key),)), lambda found: len(found) == 1, seconds=70
        )
        assert [row["call_type"] for row in rows] == ["call_mcp_tool"], rows
        return rows[0]

    def logged_payload(self, key: str) -> dict[str, JsonValue]:
        payloads: Final = eventually(
            lambda: self._payloads_of(key),
            lambda found: len(found) == 1,
            seconds=70,
        )
        return payloads[0]

    def _payloads_of(self, key: str) -> tuple[dict[str, JsonValue], ...]:
        lines: Final = self.payloads.read_text().splitlines() if self.payloads.exists() else ()
        parsed: Final = tuple(object_value(json.loads(line)) for line in lines)
        return tuple(payload for payload in parsed if payload["api_key"] == _digest(key))

    def key_spend(self, key: str) -> float:
        info: Final = eventually(
            lambda: object_value(self.proxy.get("/key/info", {"key": key})["info"]),
            lambda found: float(str(found["spend"])) > 0,
            seconds=90,
        )
        return float(str(info["spend"]))


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    assert os.environ.get("LITELLM_LICENSE"), (
        "key-level guardrails are enterprise-only: these tests need LITELLM_LICENSE (CI forwards it); "
        "without it the priced key guardrail is refused and the failure reads as a regression"
    )
    root: Final = tmp_path_factory.mktemp("post-mcp-call-default-on")
    suffix: Final = uuid.uuid4().hex[:8]
    alias: Final = f"pmcdefault{suffix}"
    always: Final = f"pmc-always-{suffix}"
    priced: Final = f"pmc-priced-{suffix}"
    payloads: Final = root / "payloads.jsonl"
    (root / "priced_default_on_guardrail.py").write_text(PRICED_GUARDRAIL_MODULE)
    (root / "default_on_payload_recorder.py").write_text(PAYLOAD_RECORDER_MODULE.format(path=str(payloads)))
    with gateway_from_environment() as gateway, wire_server(_vendor) as vendor:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        path: Final = root / "post-mcp-call-default-on.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    **config,
                    "guardrails": [
                        {
                            "guardrail_name": always,
                            "litellm_params": {
                                "guardrail": "generic_guardrail_api",
                                "mode": "post_mcp_call",
                                "default_on": True,
                                "api_base": vendor.url,
                            },
                        },
                        {
                            "guardrail_name": priced,
                            "litellm_params": {
                                "guardrail": "priced_default_on_guardrail.PricedGuardrail",
                                "mode": "post_mcp_call",
                                "default_on": False,
                            },
                        },
                    ],
                    "litellm_settings": {
                        **(config.get("litellm_settings") or {}),
                        "callbacks": ["default_on_payload_recorder.recorder"],
                    },
                }
            )
        )
        with (
            scripted_peer(_note_tool()) as peer,
            owned_proxy_process(gateway, root, {}, config=path, workers=2) as owned,
            owned.gateway.scenario() as scenario,
        ):
            identity: Final = register_mcp(
                scenario,
                peer,
                alias,
                mcp_info={"server_name": alias, "mcp_server_cost_info": {"default_cost_per_query": TOOL_PRICE}},
            )
            prepared: Final = Rig(owned.gateway, vendor, scenario, alias, identity, always, priced, payloads)
            prepared.warm_up(eventually(owned.worker_pids, lambda pids: len(pids) == 2, seconds=60))
            vendor.drain()
            yield prepared


@pytest.mark.parametrize("blocks", (False, True), ids=("passes", "blocks"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_default_on_run_is_recorded_report_only_and_logging_callbacks_receive_the_same_run(
    rig: Rig, entry: Entry, blocks: bool
) -> None:
    rig.vendor.drain()
    note: Final = f"{BLOCK_MARK if blocks else 'hello'} from {entry} {uuid.uuid4().hex}"
    run: Final = rig.call_note(entry, note)
    assert run.blocked == blocks and (note in run.tool_output) != blocks, run
    assert len(rig.vendor.drain()) == 1, "the default_on guardrail must scan the tool result exactly once"
    row: Final = rig.tool_row(run.key)
    status: Final = "guardrail_intervened" if blocks else "success"
    recorded: Final = _runs(object_value(row["metadata"]).get("guardrail_information"))
    assert recorded == ((rig.always, "post_mcp_call", status, None, False),), row
    logged: Final = rig.logged_payload(run.key)
    assert _runs(logged["guardrail_information"]) == recorded, logged
    assert float(str(logged["response_cost"])) == pytest.approx(float(str(row["spend"]))), (logged, row)


@pytest.mark.parametrize("blocks", (False, True), ids=("passes", "blocks"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_priced_key_guardrail_on_a_priced_tool_leaves_the_row_and_key_spend_at_the_tool_price(
    rig: Rig, entry: Entry, blocks: bool
) -> None:
    note: Final = f"{PRICED_BLOCK_MARK if blocks else 'priced'} from {entry} {uuid.uuid4().hex}"
    run: Final = rig.call_note(entry, note, rig.priced)
    assert run.blocked == blocks, run
    row: Final = rig.tool_row(run.key)
    recorded: Final = _runs(object_value(row["metadata"]).get("guardrail_information"))
    status: Final = "guardrail_intervened" if blocks else "success"
    priced_runs: Final = tuple(logged for logged in recorded if logged[0] == rig.priced)
    assert priced_runs == ((rig.priced, "post_mcp_call", status, GUARDRAIL_COST, False),), row
    assert {logged[4] for logged in recorded} == {False}, f"every recorded run must be report-only: {row}"
    assert float(str(row["spend"])) == pytest.approx(0.0 if blocks else TOOL_PRICE), row
    if not blocks:
        assert rig.key_spend(run.key) == pytest.approx(TOOL_PRICE), "the key is charged the tool price only"


@pytest.mark.parametrize("blocks", (False, True), ids=("passes", "blocks"))
def test_a_default_on_run_on_a_tool_called_through_tool_search_is_recorded_once(rig: Rig, blocks: bool) -> None:
    rig.vendor.drain()
    note: Final = f"{BLOCK_MARK if blocks else 'searched'} {uuid.uuid4().hex}"
    run: Final = rig.call_through_tool_search(note)
    assert run.blocked == blocks and (note in run.tool_output) != blocks, run
    assert len(rig.vendor.drain()) == 1, "the default_on guardrail must scan the tool result exactly once"
    row: Final = rig.tool_row(run.key)
    status: Final = "guardrail_intervened" if blocks else "success"
    assert _runs(object_value(row["metadata"]).get("guardrail_information")) == (
        (rig.always, "post_mcp_call", status, None, False),
    ), row
