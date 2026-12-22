"""A ``post_mcp_call`` guardrail run lands in the MCP tool call's spend log and the Guardrails Monitor.

The scripted MCP server, the scripted guardrail vendor and the scripted model are the only doubles.
"""

import json
import os
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import chain, product
from pathlib import Path
from typing import Final, Literal

import pytest
import yaml
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
)
from integration._support.database import read_rows
from integration._support.mcp import (
    JsonRpc,
    McpCaller,
    McpPeer,
    ScriptedTool,
    register_mcp,
    scripted_peer,
    text_result,
)
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

Entry = Literal["mcp", "rest", "responses"]
ENTRIES: Final[tuple[Entry, ...]] = ("mcp", "rest", "responses")
VENDOR_SECONDS: Final = 0.3
BLOCK_MARK: Final = "synthetic-post-mcp-call-block"
BLOCK_REASON: Final = "synthetic post_mcp_call block"
PROGRESS_STEPS: Final = ("step one", f"step two {BLOCK_MARK}", "step three")
PROGRESS_GAP_SECONDS: Final = 1.5
GUARDRAIL_COST: Final = 0.25
PRICED_GUARDRAIL_MODULE: Final = f"""
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks


class PricedGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        blocked = any({BLOCK_MARK!r} in text for text in inputs.get("texts") or ())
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
SPEND_ROWS: Final = 'SELECT call_type, spend FROM "LiteLLM_SpendLogs" WHERE api_key = %s'
TOOL_ROWS: Final = 'SELECT call_type, status, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s ORDER BY "startTime"'


def _guardrail_runs(row: dict[str, JsonValue]) -> list[tuple[str, str, dict[str, JsonValue]]]:
    logged: Final = list_value(object_value(row["metadata"]).get("guardrail_information") or [])
    return [(str(row["call_type"]), str(row["status"]), object_value(entry)) for entry in logged]


def _vendor(request: Request) -> Reply:
    texts: Final = json.loads(request.body).get("texts") or []
    time.sleep(VENDOR_SECONDS)
    if any(BLOCK_MARK in text for text in texts):
        return Reply(body=json.dumps({"action": "BLOCKED", "blocked_reason": BLOCK_REASON}).encode())
    return Reply(body=json.dumps({"action": "NONE"}).encode())


def _guardrail(name: str, vendor_url: str) -> dict[str, object]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "post_mcp_call",
            "default_on": False,
            "api_base": vendor_url,
        },
    }


def _note_tool() -> ScriptedTool:
    return ScriptedTool(
        "note",
        lambda params: {"content": [{"type": "text", "text": params["arguments"]["note"]}], "isError": False},
    )


def _progress_tool() -> ScriptedTool:
    def respond(params: JsonRpc) -> Reply:
        token: Final = object_value(params["_meta"])["progressToken"]
        arguments: Final = object_value(params["arguments"])
        steps: Final = list_value(arguments["steps"])
        notifications: Final = [
            {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": token, "progress": index + 1, "total": len(steps), "message": step},
            }
            for index, step in enumerate(steps)
        ]
        answer: Final = {"jsonrpc": "2.0", "id": token, "result": text_result(str(arguments["final"]))}
        return Reply(
            content_type="text/event-stream",
            chunks=tuple(
                b"event: message\ndata: " + json.dumps(message).encode() + b"\n\n"
                for message in (*notifications, answer)
            ),
            pause_between_chunks=PROGRESS_GAP_SECONDS,
        )

    return ScriptedTool("progress", respond)


def _model_calling_note(alias: str, note: str, seen: list[str]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method == "GET" and request.target.endswith("/models"):
            return Reply(body=b'{"object":"list","data":[]}')
        assert request.target.endswith("/responses"), request.target
        seen.append(request.body.decode())
        answered: Final = any(
            isinstance(item, dict) and item.get("type") == "function_call_output"
            for item in json.loads(request.body).get("input", ())
        )
        output: Final[dict[str, object]] = (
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
                "id": "fc_note",
                "call_id": "call_note",
                "name": f"{alias}-note",
                "arguments": json.dumps({"note": note}),
                "status": "completed",
            }
        )
        return Reply(
            body=json.dumps(
                {
                    "id": "resp_note",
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


@dataclass(frozen=True, slots=True)
class Run:
    key: str
    blocked: bool
    tool_output: str


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    vendor: Wire
    peer: McpPeer
    scenario: Scenario
    alias: str
    server_id: str
    guardrail: str
    monitored: str
    priced: str

    def call_note(self, entry: Entry, note: str, guardrail: str) -> Run:
        key: Final = self.scenario.key(guardrails=[guardrail], object_permission={"mcp_servers": [self.server_id]})
        if entry == "responses":
            return self._respond_with_note(key, note)
        outcome: Final = McpCaller(self.proxy, key, entry, self.alias).call(
            f"{self.alias}-note", {"note": note}, server_id=self.server_id
        )
        assert outcome.ok or BLOCK_REASON in outcome.raw, outcome.raw
        return Run(key, not outcome.ok, outcome.raw)

    def _respond_with_note(self, key: str, note: str) -> Run:
        seen: Final[list[str]] = []
        with wire_server(_model_calling_note(self.alias, note, seen)) as model_wire:
            model: Final = self.scenario.model(model="openai/responses/gpt-4o-mini", api_base=model_wire.url + "/v1")
            response: Final = self.proxy.client.post(
                "/v1/responses",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "input": "write the note",
                    "tools": [
                        {
                            "type": "mcp",
                            "server_url": "litellm_proxy",
                            "server_label": "litellm",
                            "require_approval": "never",
                        }
                    ],
                },
                timeout=90,
            )
        assert response.status_code == 200, response.text
        assert len(seen) == 2, f"the model must be asked again with the tool result: {response.text} {seen}"
        outputs: Final = [
            str(item["output"]) for item in json.loads(seen[1])["input"] if item.get("type") == "function_call_output"
        ]
        assert len(outputs) == 1, seen[1]
        return Run(key, BLOCK_REASON in outputs[0], outputs[0])

    def vendor_scans(self) -> list[str]:
        return [json.loads(request.body).get("input_type") for request in self.vendor.drain()]

    def recorded_runs(self, key: str, guardrail: str, entry: Entry) -> list[tuple[str, str, dict[str, JsonValue]]]:
        logged: Final = {"call_mcp_tool", "aresponses"} if entry == "responses" else {"call_mcp_tool"}
        rows: Final = eventually(
            lambda: read_rows(TOOL_ROWS, (sha256(key.encode()).hexdigest(),)),
            lambda found: logged <= {row["call_type"] for row in found},
            seconds=70,
        )
        runs: Final = chain.from_iterable(_guardrail_runs(row) for row in rows)
        return [run for run in runs if run[2].get("guardrail_name") == guardrail]

    def guardrail_id(self, name: str) -> str:
        listed: Final = self.proxy.get("/v2/guardrails/list")["guardrails"]
        assert isinstance(listed, list), listed
        ids: Final = [
            str(object_value(row)["guardrail_id"]) for row in listed if object_value(row)["guardrail_name"] == name
        ]
        assert len(ids) == 1, listed
        return ids[0]


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    assert os.environ.get("LITELLM_LICENSE"), (
        "key-level guardrails are enterprise-only: these tests need LITELLM_LICENSE (CI forwards it); "
        "without it the tool call answers 403 and the failure reads as a regression instead of a missing license"
    )
    root: Final = tmp_path_factory.mktemp("post-mcp-call-usage")
    alias: Final = "postmcp" + uuid.uuid4().hex[:8]
    guardrail: Final = f"post-mcp-call-{uuid.uuid4().hex[:8]}"
    monitored: Final = f"post-mcp-call-monitored-{uuid.uuid4().hex[:8]}"
    priced: Final = f"post-mcp-call-priced-{uuid.uuid4().hex[:8]}"
    (root / "priced_post_mcp_guardrail.py").write_text(PRICED_GUARDRAIL_MODULE)
    with gateway_from_environment() as gateway, wire_server(_vendor) as vendor:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["guardrails"] = [
            _guardrail(guardrail, vendor.url),
            _guardrail(monitored, vendor.url),
            {
                "guardrail_name": priced,
                "litellm_params": {
                    "guardrail": "priced_post_mcp_guardrail.PricedGuardrail",
                    "mode": "post_mcp_call",
                    "default_on": False,
                },
            },
        ]
        path: Final = root / "post-mcp-call-usage.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            scripted_peer(_note_tool(), _progress_tool()) as peer,
            owned_proxy_process(gateway, root, {}, config=path, workers=2) as owned,
            owned.gateway.scenario() as scenario,
        ):
            identity: Final = register_mcp(scenario, peer, alias)
            yield Rig(owned.gateway, vendor, peer, scenario, alias, identity, guardrail, monitored, priced)


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_passing_post_mcp_call_run_is_recorded_once_on_the_tool_call_spend_log_with_its_duration(
    rig: Rig, entry: Entry
) -> None:
    rig.vendor.drain()
    note: Final = f"hello from {entry} {uuid.uuid4().hex}"
    run: Final = rig.call_note(entry, note, rig.guardrail)
    assert not run.blocked and note in run.tool_output, run
    assert rig.vendor_scans() == ["response"], "the guardrail must scan the tool result exactly once"
    recorded: Final = rig.recorded_runs(run.key, rig.guardrail, entry)
    assert [(call_type, status) for call_type, status, _ in recorded] == [("call_mcp_tool", "success")], recorded
    entry_fields: Final = recorded[0][2]
    assert (entry_fields["guardrail_mode"], entry_fields["guardrail_status"]) == ("post_mcp_call", "success"), recorded
    assert float(str(entry_fields["duration"])) >= VENDOR_SECONDS, recorded


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_blocking_post_mcp_call_run_still_blocks_and_is_recorded_as_intervened(rig: Rig, entry: Entry) -> None:
    rig.vendor.drain()
    note: Final = f"{BLOCK_MARK} from {entry} {uuid.uuid4().hex}"
    run: Final = rig.call_note(entry, note, rig.guardrail)
    assert run.blocked and note not in run.tool_output, run
    assert rig.vendor_scans() == ["response"], "the guardrail must scan the tool result exactly once"
    recorded: Final = rig.recorded_runs(run.key, rig.guardrail, entry)
    assert [
        (call_type, entry_fields["guardrail_mode"], entry_fields["guardrail_status"])
        for call_type, _, entry_fields in recorded
    ] == [("call_mcp_tool", "post_mcp_call", "guardrail_intervened")], recorded
    assert float(str(recorded[0][2]["duration"])) >= VENDOR_SECONDS, recorded


def test_progress_messages_are_scanned_but_the_tool_call_records_one_post_mcp_call_run(rig: Rig) -> None:
    rig.vendor.drain()
    key: Final = rig.scenario.key(guardrails=[rig.guardrail], object_permission={"mcp_servers": [rig.server_id]})
    final: Final = f"progress done {uuid.uuid4().hex}"
    response: Final = McpCaller(rig.proxy, key, "mcp", rig.alias).rpc(
        "tools/call",
        {
            "name": f"{rig.alias}-progress",
            "arguments": {"steps": list(PROGRESS_STEPS), "final": final},
            "_meta": {"progressToken": "post-mcp-call-progress"},
        },
    )
    assert response.status_code == 200, response.text
    messages: Final = [
        object_value(json.loads(line.removeprefix("data:")))
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    relayed: Final = [
        object_value(message["params"]).get("message")
        for message in messages
        if message.get("method") == "notifications/progress"
    ]
    assert relayed == [PROGRESS_STEPS[0], None, PROGRESS_STEPS[2]], messages
    assert final in json.dumps(messages[-1]["result"]), messages
    assert rig.vendor_scans() == ["response"] * (len(PROGRESS_STEPS) + 1), "each progress message and the result"
    recorded: Final = rig.recorded_runs(key, rig.guardrail, "mcp")
    assert [
        (call_type, status, entry_fields["guardrail_mode"], entry_fields["guardrail_status"])
        for call_type, status, entry_fields in recorded
    ] == [("call_mcp_tool", "success", "post_mcp_call", "success")], recorded


def test_the_guardrails_monitor_counts_every_post_mcp_call_run_on_every_entry_point(rig: Rig) -> None:
    runs: Final = tuple(
        rig.call_note(entry, f"{marker} {entry} {uuid.uuid4().hex}", rig.monitored)
        for entry, marker in product(ENTRIES, ("monitored", BLOCK_MARK))
    )
    assert [run.blocked for run in runs] == [False, True] * len(ENTRIES), runs
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    path: Final = f"/guardrails/usage/detail/{rig.guardrail_id(rig.monitored)}"
    detail: Final = eventually(
        lambda: rig.proxy.get(path, window),
        lambda body: body["requestsEvaluated"] == len(runs),
        seconds=90,
    )
    assert (detail["requestsEvaluated"], detail["failRate"]) == (len(runs), 50.0), detail


@pytest.mark.parametrize("marker", ("priced", BLOCK_MARK), ids=("passes", "blocks"))
@pytest.mark.parametrize("entry", ("mcp", "rest"))
def test_a_priced_post_mcp_call_run_is_recorded_without_adding_its_cost_to_the_tool_call_spend(
    rig: Rig, entry: Entry, marker: str
) -> None:
    run: Final = rig.call_note(entry, f"{marker} from {entry} {uuid.uuid4().hex}", rig.priced)
    assert run.blocked == (marker == BLOCK_MARK), run
    recorded: Final = rig.recorded_runs(run.key, rig.priced, entry)
    spend: Final = read_rows(SPEND_ROWS, (sha256(run.key.encode()).hexdigest(),))
    assert [(row["call_type"], row["spend"]) for row in spend] == [("call_mcp_tool", 0.0)], spend
    assert [
        (call_type, entry_fields.get("guardrail_cost"), entry_fields.get("guardrail_cost_in_spend"))
        for call_type, _, entry_fields in recorded
    ] == [("call_mcp_tool", GUARDRAIL_COST, False)], recorded
