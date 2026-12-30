import json
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, product
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import (
    Gateway,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.database import read_rows, scratch_database
from integration._support.mcp import EntryPoint, JsonRpc, McpCaller, ScriptedTool, scripted_peer, text_result
from integration._support.openai_wire import answering_model_discovery, chat_reply, openai_error, responses_reply
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.warm_workers import warm_each_worker
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 480)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-latency-rows-model"
_FAILING_MODEL: Final = "guardrail-latency-rows-failing-model"
_GUARDED_MODEL: Final = "guardrail-latency-rows-guarded-model"
_MODEL_LEVEL: Final = "model-during-post"
_KEY_PRE_CALL: Final = "key-pre-call"
_FAILING_PREFIX: Final = "/failing"
_CALL_SECONDS: Final = 1.0
_TOOL: Final = "note"
_ALLOW: Final = Reply(body=json.dumps({"action": "NONE"}).encode())
_BLOCK: Final = Reply(body=json.dumps({"action": "BLOCKED", "blocked_reason": "scripted block"}).encode())
_TWO_SCANS: Final = "two-scans"
_DOCUMENT: Final = "attached runbook text for the two-scan guardrail"
_DOCUMENT_SCAN_SECONDS: Final = 2.5
_TEXT_SCAN_SECONDS: Final = 0.4
_LOOP_HOLDER: Final = "loop-holder"
_LOOP_HOLDER_SECONDS: Final = 1.2
_LOOP_HOLDER_MODULE: Final = f"""import time

from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information


class LoopHolder(CustomGuardrail):
    @log_guardrail_information
    async def async_moderation_hook(self, data, user_api_key_dict, call_type):
        time.sleep({_LOOP_HOLDER_SECONDS})
"""
_MONOTONIC: Final = "monotonic-clock"
_MONOTONIC_SECONDS: Final = 1.6
_MONOTONIC_MODULE: Final = f"""import asyncio
import time

from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information
from litellm.types.guardrails import GuardrailEventHooks


class MonotonicClock(CustomGuardrail):
    @log_guardrail_information
    async def async_moderation_hook(self, data, user_api_key_dict, call_type):
        started = time.monotonic()
        await asyncio.sleep({_MONOTONIC_SECONDS})
        ended = time.monotonic()
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={{}},
            request_data=data,
            guardrail_status="success",
            start_time=started,
            end_time=ended,
            duration=ended - started,
            event_type=GuardrailEventHooks.during_call,
        )
"""


@dataclass(frozen=True, slots=True)
class _Vendor:
    mode: str | tuple[str, ...] | Mapping[str, JsonValue]
    seconds: float
    reply: Reply = _ALLOW


_VENDORS: Final[Mapping[str, _Vendor]] = {
    "slow": _Vendor("during_call", 2.6),
    "blocking": _Vendor("during_call", 0.3, _BLOCK),
    "fail-quick": _Vendor("during_call", 0.3),
    "fail-slow": _Vendor("during_call", 2.6),
    "post": _Vendor("post_call", 0.2),
    "burst-quick": _Vendor("during_call", 0.3),
    "burst-slow": _Vendor("during_call", 1.6),
    "burst-mcp-quick": _Vendor("during_mcp_call", 0.3),
    "burst-mcp-slow": _Vendor("during_mcp_call", 1.6),
    "list-quick": _Vendor(("during_call", "during_mcp_call"), 0.3),
    "list-slow": _Vendor(("during_call", "during_mcp_call"), 2.6),
    "list-pre-during": _Vendor(("pre_call", "during_call"), 0.3),
    "tag-quick": _Vendor({"tags": {"latency-audit": "during_call"}, "default": "during_call"}, 0.3),
    "tag-slow": _Vendor({"tags": {"latency-audit": "during_call"}, "default": "during_call"}, 2.6),
    _MODEL_LEVEL: _Vendor(("during_call", "post_call"), 0.3),
    _KEY_PRE_CALL: _Vendor("pre_call", 0.1),
    "warm": _Vendor("during_call", 0.0),
}


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    database_url: str
    alias: str
    server_id: str
    names: Mapping[str, str]
    keys: Mapping[str, str]
    window: Mapping[str, str]


def _provider(request: Request) -> Reply:
    time.sleep(_CALL_SECONDS)
    path: Final = request.target.partition("?")[0]
    if path.startswith(f"{_FAILING_PREFIX}/"):
        return openai_error(400)
    stream: Final = bool(request.body) and _JSON_OBJECT.validate_json(request.body).get("stream") is True
    identity: Final = uuid.uuid4().hex
    if path.endswith("/responses"):
        return responses_reply(f"resp_{identity}", "gpt-4o-mini", "ok", stream=stream)
    return chat_reply(f"chatcmpl-{identity}", "gpt-4o-mini", "ok", stream=stream)


def _vendor(request: Request) -> Reply:
    vendor: Final = _VENDORS[request.target.strip("/").split("/", 1)[0]]
    time.sleep(vendor.seconds)
    return vendor.reply


def _bedrock(request: Request) -> Reply:
    content: Final = list_value(_JSON_OBJECT.validate_json(request.body)["content"])
    texts: Final = tuple(object_value(object_value(item)["text"])["text"] for item in content)
    time.sleep(_DOCUMENT_SCAN_SECONDS if texts == (_DOCUMENT,) else _TEXT_SCAN_SECONDS)
    return Reply(body=json.dumps({"action": "NONE", "outputs": [], "assessments": []}).encode())


def _slow_tool(params: JsonRpc) -> JsonRpc:
    time.sleep(_CALL_SECONDS)
    return text_result("noted")


def _deployment(name: str, api_base: str, guardrails: Sequence[str] = ()) -> Mapping[str, JsonValue]:
    params: Final[dict[str, JsonValue]] = {
        "model": "openai/gpt-4o-mini",
        "api_base": api_base,
        "api_key": "synthetic-openai-key",
    }
    return {"model_name": name, "litellm_params": params | ({"guardrails": list(guardrails)} if guardrails else {})}


def _configured_mode(mode: str | tuple[str, ...] | Mapping[str, JsonValue]) -> JsonValue:
    if isinstance(mode, str):
        return mode
    if isinstance(mode, tuple):
        return list(mode)
    return dict(mode)


def _bedrock_guardrail(name: str, bedrock_url: str) -> Mapping[str, JsonValue]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "during_call",
            "default_on": False,
            "guardrailIdentifier": name,
            "guardrailVersion": "1",
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "synthetic-access-key",
            "aws_secret_access_key": "synthetic-guardrail-secret",
            "aws_bedrock_runtime_endpoint": bedrock_url,
        },
    }


def _code_guardrail(name: str, directory: Path, source: str, class_name: str) -> Mapping[str, JsonValue]:
    module: Final = f"guardrail_{uuid.uuid4().hex}"
    _ = (directory / f"{module}.py").write_text(source)
    return {
        "guardrail_name": name,
        "litellm_params": {"guardrail": f"{module}.{class_name}", "mode": "during_call", "default_on": False},
    }


def _config(path: Path, urls: tuple[str, str, str], servers: Mapping[str, JsonValue], names: Mapping[str, str]) -> Path:
    provider_url, vendor_url, bedrock_url = urls
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "model_list": [
            _deployment(_MODEL, f"{provider_url}/v1"),
            _deployment(_FAILING_MODEL, f"{provider_url}{_FAILING_PREFIX}/v1"),
            _deployment(_GUARDED_MODEL, f"{provider_url}/v1", (names[_MODEL_LEVEL],)),
        ],
        "mcp_servers": dict(servers),
        "guardrails": [
            {
                "guardrail_name": names[cell],
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": _configured_mode(vendor.mode),
                    "default_on": False,
                    "api_base": f"{vendor_url}/{cell}",
                    "api_key": "synthetic-guardrail-key",
                },
            }
            for cell, vendor in _VENDORS.items()
        ]
        + [
            _bedrock_guardrail(names[_TWO_SCANS], bedrock_url),
            _code_guardrail(names[_LOOP_HOLDER], path.parent, _LOOP_HOLDER_MODULE, "LoopHolder"),
            _code_guardrail(names[_MONOTONIC], path.parent, _MONOTONIC_MODULE, "MonotonicClock"),
        ],
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _window() -> Mapping[str, str]:
    today: Final = datetime.now(timezone.utc).date()
    return {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}


def _server_id(gateway: Gateway, alias: str) -> str:
    response: Final = gateway.client.get("/v1/mcp/server", headers={"x-litellm-api-key": gateway.key})
    assert response.status_code == 200, response.text
    servers: Final = TypeAdapter(list[dict[str, JsonValue]]).validate_json(response.content)
    return next(string_value(server["server_id"]) for server in servers if server["server_name"] == alias)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("guardrail-latency-rows")
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = {cell: f"{cell}-{tag}" for cell in (*_VENDORS, _TWO_SCANS, _LOOP_HOLDER, _MONOTONIC)}
    alias: Final = f"rows{tag[:6]}"
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        wire_server(_bedrock) as bedrock,
        scripted_peer(ScriptedTool(_TOOL, _slow_tool)) as peer,
        gateway_from_environment() as shared,
        scratch_database("guardrail_latency_rows") as database_url,
    ):
        servers: Final = {alias: _JSON_OBJECT.validate_python(peer.registration())}
        config: Final = _config(directory / "config.yaml", (provider.url, vendor.url, bedrock.url), servers, names)
        with (
            owned_proxy_process(
                shared,
                directory,
                {"DATABASE_URL": database_url},
                config=config,
                workers=2,
                healthcheck=WorkerHealthcheck.LENIENT,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            server_id: Final = _server_id(owned.gateway, alias)
            keys: Final = {
                cell: scenario.key(
                    **({} if cell == _MODEL_LEVEL else {"guardrails": [name]}),
                    object_permission={"mcp_servers": [server_id]},
                )
                for cell, name in names.items()
            }
            warm_each_worker(
                owned, keys["warm"], tuple((path, _body(path, stream, _MODEL)) for path, stream in _ENDPOINT_CALLS)
            )
            yield _Rig(owned, database_url, alias, server_id, names, keys, _window())


def _body(path: str, stream: bool, model: str) -> Mapping[str, JsonValue]:
    text: Final = f"hello {uuid.uuid4().hex}"
    if path == "/v1/responses":
        return {"model": model, "input": text, "stream": stream}
    if path == "/v1/messages":
        return {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": text}], "stream": stream}
    return {"model": model, "messages": [{"role": "user", "content": text}], "stream": stream}


def _call(
    rig: _Rig,
    cell: str,
    path: str = "/v1/chat/completions",
    stream: bool = False,
    model: str = _MODEL,
    call_id: str | None = None,
) -> int:
    headers: Final = {} if call_id is None else {"x-litellm-call-id": call_id}
    return rig.owned.gateway.request(
        "POST", path, _body(path, stream, model), key=rig.keys[cell], headers=headers
    ).status_code


def _tool_call(rig: _Rig, cell: str, entry: EntryPoint) -> str | None:
    caller: Final = McpCaller(rig.owned.gateway, rig.keys[cell], entry, rig.alias)
    outcome: Final = caller.call(f"{rig.alias}-{_TOOL}", {"note": uuid.uuid4().hex}, server_id=rig.server_id)
    return outcome.error or outcome.text


def _detail(rig: _Rig, cell: str) -> dict[str, JsonValue]:
    return rig.owned.gateway.get(f"/guardrails/usage/detail/{rig.names[cell]}", rig.window)


def _overview_latency(rig: _Rig, cell: str) -> JsonValue:
    rows: Final = list_value(rig.owned.gateway.get("/guardrails/usage/overview", rig.window)["rows"])
    matches: Final = tuple(object_value(row) for row in rows if object_value(row)["name"] == rig.names[cell])
    assert len(matches) == 1, rows
    return matches[0]["avgLatency"]


def _runs_in(rows: Sequence[Mapping[str, JsonValue]], name: str) -> tuple[dict[str, JsonValue], ...]:
    entries: Final = chain.from_iterable(
        list_value(object_value(row["metadata"]).get("guardrail_information") or []) for row in rows
    )
    return tuple(object_value(entry) for entry in entries if object_value(entry)["guardrail_name"] == name)


def _stored_runs(rig: _Rig, cell: str) -> tuple[dict[str, JsonValue], ...]:
    name: Final = rig.names[cell]
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
        (f"%{name}%",),
        database_url=rig.database_url,
    )
    return _runs_in(rows, name)


def _settled(rig: _Rig, cell: str, runs: int) -> tuple[dict[str, JsonValue], tuple[dict[str, JsonValue], ...]]:
    return eventually(
        lambda: (_detail(rig, cell), _stored_runs(rig, cell)),
        lambda seen: seen[0]["requestsEvaluated"] == len(seen[1]) == runs,
        seconds=70,
    )


def _seconds(run: Mapping[str, JsonValue], field: str) -> float:
    value: Final = run.get(field)
    assert isinstance(value, float), (field, run)
    return value


def _mean_ms(runs: Sequence[Mapping[str, JsonValue]], field: str) -> float:
    return 1000 * sum(_seconds(run, field) for run in runs) / len(runs)


def _logged_ms(rig: _Rig, cell: str) -> list[float]:
    logs: Final = list_value(
        rig.owned.gateway.get("/guardrails/usage/logs", {"guardrail_id": rig.names[cell], **rig.window})["logs"]
    )
    return sorted(_seconds(object_value(log), "latency_ms") for log in logs)


def _timings(runs: Sequence[Mapping[str, JsonValue]]) -> tuple[tuple[JsonValue, JsonValue], ...]:
    return tuple((run.get("duration"), run.get("latency_added")) for run in runs)


def _assert_only_the_wait_past_the_call_counts(rig: _Rig, cell: str, runs: int) -> None:
    detail, stored = _settled(rig, cell, runs)
    assert detail["avgLatency"] < _mean_ms(stored, "duration") - 500 * _CALL_SECONDS, (detail, _timings(stored))
    assert all(
        _seconds(run, "duration") - 2 * _CALL_SECONDS < _seconds(run, "latency_added") < _seconds(run, "duration")
        for run in stored
    ), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, cell) == detail["avgLatency"]


def _assert_the_burst_averages_its_added_wait(rig: _Rig, cell: str, runs: int) -> None:
    detail, stored = _settled(rig, cell, runs)
    assert detail["avgLatency"] < _mean_ms(stored, "duration") - 250, (detail, _timings(stored))
    assert all(0 <= _seconds(run, "latency_added") <= _seconds(run, "duration") for run in stored), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, cell) == detail["avgLatency"]


def _skips_the_vendor_wait(run: Mapping[str, JsonValue], cell: str) -> bool:
    """A during run that finished first counts only the time its own steps kept the proxy busy, never the time it
    spent waiting on its vendor."""
    return 0 <= _seconds(run, "latency_added") < _seconds(run, "duration") - _VENDORS[cell].seconds / 2


def _assert_only_its_own_loop_time_counts(rig: _Rig, cell: str, runs: int) -> None:
    detail, stored = _settled(rig, cell, runs)
    assert all(_seconds(run, "duration") >= _VENDORS[cell].seconds for run in stored), stored
    assert all(_skips_the_vendor_wait(run, cell) for run in stored), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, cell) == detail["avgLatency"]
    assert _logged_ms(rig, cell) == sorted(round(_seconds(run, "latency_added") * 1000, 0) for run in stored), stored


def _assert_whole_runs_averaged(rig: _Rig, cell: str, runs: int) -> None:
    observed: Final = eventually(
        lambda: (_detail(rig, cell), _stored_runs(rig, cell)),
        lambda seen: seen[0]["requestsEvaluated"] == len(seen[1]) >= runs,
        seconds=70,
    )
    detail: Final = observed[0]
    stored: Final = observed[1]
    assert all(_seconds(run, "duration") >= _VENDORS[cell].seconds for run in stored), stored
    assert all(run.get("latency_added") is None for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, cell) == detail["avgLatency"]


_ENDPOINT_CALLS: Final = (
    ("/v1/chat/completions", False),
    ("/v1/chat/completions", True),
    ("/v1/responses", False),
    ("/v1/responses", True),
    ("/v1/messages", False),
    ("/v1/messages", True),
)
_RESPONSES_AND_MESSAGES: Final = _ENDPOINT_CALLS[2:]


def test_a_during_call_guardrail_that_outlasts_responses_and_messages_calls_counts_only_the_wait(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, "slow", path, stream) for path, stream in _RESPONSES_AND_MESSAGES)
    assert statuses == (200,) * len(_RESPONSES_AND_MESSAGES), statuses
    _assert_only_the_wait_past_the_call_counts(rig, "slow", len(_RESPONSES_AND_MESSAGES))


def test_a_during_call_guardrail_that_blocks_responses_and_messages_calls_adds_no_latency(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, "blocking", path, stream) for path, stream in _RESPONSES_AND_MESSAGES)
    assert statuses == (400,) * len(_RESPONSES_AND_MESSAGES), statuses
    detail, stored = _settled(rig, "blocking", len(_RESPONSES_AND_MESSAGES))
    assert [run["guardrail_status"] for run in stored] == ["guardrail_intervened"] * len(stored), stored
    assert all(_skips_the_vendor_wait(run, "blocking") for run in stored), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, "blocking") == detail["avgLatency"]


def test_a_during_call_guardrail_that_finishes_before_a_failing_model_call_adds_no_latency(rig: _Rig) -> None:
    calls: Final = (*_ENDPOINT_CALLS[:3], _ENDPOINT_CALLS[4])
    statuses: Final = tuple(_call(rig, "fail-quick", path, stream, _FAILING_MODEL) for path, stream in calls)
    assert statuses == (400,) * len(calls), statuses
    _assert_only_its_own_loop_time_counts(rig, "fail-quick", len(calls))


def test_a_during_call_guardrail_cut_short_by_a_failing_model_call_is_not_counted(rig: _Rig) -> None:
    call_id: Final = str(uuid.uuid4())
    assert _call(rig, "fail-slow", model=_FAILING_MODEL, call_id=call_id) == 400
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT status, metadata FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = %s OR request_id = %s',
            (call_id, call_id),
            database_url=rig.database_url,
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    assert rows[0]["status"] == "failure", rows
    assert _runs_in(rows, rig.names["fail-slow"]) == (), rows
    detail: Final = _detail(rig, "fail-slow")
    assert (detail["requestsEvaluated"], detail["avgLatency"]) == (0, None), detail


def test_a_post_call_guardrail_still_counts_its_whole_run(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "post"), _call(rig, "post", "/v1/responses"), _call(rig, "post", "/v1/messages"))
    assert statuses == (200, 200, 200), statuses
    _assert_whole_runs_averaged(rig, "post", 3)


def test_a_concurrent_burst_with_quick_and_slow_during_guardrails_lands_every_run_with_its_added_wait(
    rig: _Rig,
) -> None:
    model_calls: Final = tuple(
        (cell, path, stream) for cell, (path, stream) in product(("burst-quick", "burst-slow"), _ENDPOINT_CALLS * 3)
    )
    tool_calls: Final[tuple[tuple[str, EntryPoint], ...]] = tuple(
        product(("burst-mcp-quick", "burst-mcp-slow"), ("mcp", "rest") * 4)
    )
    with ThreadPoolExecutor(max_workers=len(model_calls) + len(tool_calls)) as pool:
        model_futures: Final = tuple(pool.submit(_call, rig, cell, path, stream) for cell, path, stream in model_calls)
        tool_futures: Final = tuple(pool.submit(_tool_call, rig, cell, entry) for cell, entry in tool_calls)
        statuses: Final = tuple(future.result() for future in model_futures)
        replies: Final = tuple(future.result() for future in tool_futures)
    assert statuses == (200,) * len(model_calls), statuses
    assert replies == ("noted",) * len(tool_calls), replies
    _assert_the_burst_averages_its_added_wait(rig, "burst-quick", len(model_calls) // 2)
    _assert_the_burst_averages_its_added_wait(rig, "burst-slow", len(model_calls) // 2)
    _assert_the_burst_averages_its_added_wait(rig, "burst-mcp-quick", len(tool_calls) // 2)
    _assert_the_burst_averages_its_added_wait(rig, "burst-mcp-slow", len(tool_calls) // 2)


def _two_scan_body(stream: bool) -> Mapping[str, JsonValue]:
    document: Final = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": _DOCUMENT}}
    content: Final = [{"type": "text", "text": f"summarize {uuid.uuid4().hex}"}, document]
    return {"model": _MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": content}], "stream": stream}


def test_a_during_call_record_that_starts_after_the_model_call_ended_counts_only_its_own_run(rig: _Rig) -> None:
    statuses: Final = tuple(
        rig.owned.gateway.request("POST", "/v1/messages", _two_scan_body(stream), key=rig.keys[_TWO_SCANS]).status_code
        for stream in (False, True)
    )
    assert statuses == (200, 200), statuses
    detail, stored = _settled(rig, _TWO_SCANS, 4)
    assert detail["avgLatency"] < _mean_ms(stored, "duration") - 300, (detail, stored)
    by_start: Final = sorted(stored, key=lambda run: _seconds(run, "start_time"))
    document_scans: Final = by_start[0::2]
    text_scans: Final = by_start[1::2]
    assert all(_seconds(run, "duration") >= _DOCUMENT_SCAN_SECONDS for run in document_scans), by_start
    assert all(
        _seconds(run, "duration") - 2 * _CALL_SECONDS
        < _seconds(run, "latency_added")
        < _seconds(run, "duration") - 0.5 * _CALL_SECONDS
        for run in document_scans
    ), by_start
    assert all(
        _seconds(run, "end_time") - _seconds(run, "start_time") - 0.001
        <= _seconds(run, "latency_added")
        <= _seconds(run, "duration")
        for run in text_scans
    ), by_start
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, _TWO_SCANS) == detail["avgLatency"]


def _chat_and_tool_calls(rig: _Rig, cell: str) -> tuple[int | str | None, ...]:
    return (
        _call(rig, cell),
        _call(rig, cell, stream=True),
        _tool_call(rig, cell, "mcp"),
        _tool_call(rig, cell, "rest"),
    )


def test_a_guardrail_saved_with_a_list_of_during_modes_counts_only_the_wait_past_the_model_and_tool_calls(
    rig: _Rig,
) -> None:
    outcomes: Final = (_chat_and_tool_calls(rig, "list-quick"), _chat_and_tool_calls(rig, "list-slow"))
    assert outcomes == ((200, 200, "noted", "noted"),) * 2, outcomes
    _assert_only_its_own_loop_time_counts(rig, "list-quick", 4)
    _assert_only_the_wait_past_the_call_counts(rig, "list-slow", 4)


def test_a_guardrail_saved_with_pre_and_during_modes_counts_its_pre_call_run_whole(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "list-pre-during"), _call(rig, "list-pre-during", stream=True))
    assert statuses == (200, 200), statuses
    detail, stored = _settled(rig, "list-pre-during", 4)
    by_start: Final = sorted(stored, key=lambda run: _seconds(run, "start_time"))
    pre_call_runs: Final = by_start[0::2]
    during_call_runs: Final = by_start[1::2]
    assert all(run.get("latency_added") is None for run in pre_call_runs), by_start
    assert all(_skips_the_vendor_wait(run, "list-pre-during") for run in during_call_runs), by_start
    counted: Final = _mean_ms(pre_call_runs, "duration") + _mean_ms(during_call_runs, "latency_added")
    assert detail["avgLatency"] == pytest.approx(counted / 2, abs=0.1), (detail, by_start)
    assert _overview_latency(rig, "list-pre-during") == detail["avgLatency"]


def test_a_during_call_guardrail_that_holds_the_event_loop_counts_its_whole_run(rig: _Rig) -> None:
    statuses: Final = (_call(rig, _LOOP_HOLDER), _call(rig, _LOOP_HOLDER, stream=True))
    assert statuses == (200, 200), statuses
    detail, stored = _settled(rig, _LOOP_HOLDER, 2)
    assert all(_seconds(run, "duration") >= _LOOP_HOLDER_SECONDS for run in stored), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, _timings(stored))
    assert _overview_latency(rig, _LOOP_HOLDER) == detail["avgLatency"]


def test_a_during_call_record_timed_on_a_monotonic_clock_keeps_its_whole_run(rig: _Rig) -> None:
    statuses: Final = (_call(rig, _MONOTONIC), _call(rig, _MONOTONIC, stream=True))
    assert statuses == (200, 200), statuses
    detail, stored = _settled(rig, _MONOTONIC, 2)
    assert all(_seconds(run, "duration") > _CALL_SECONDS for run in stored), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, _timings(stored))
    assert _overview_latency(rig, _MONOTONIC) == detail["avgLatency"]


def _tagged_call(rig: _Rig, cell: str, stream: bool) -> int:
    body: Final = {**_body("/v1/chat/completions", stream, _MODEL), "metadata": {"tags": ["latency-audit"]}}
    return rig.owned.gateway.request("POST", "/v1/chat/completions", body, key=rig.keys[cell]).status_code


def test_a_guardrail_saved_with_a_tag_mode_counts_only_the_wait_past_the_model_call(rig: _Rig) -> None:
    statuses: Final = tuple(
        _tagged_call(rig, cell, stream) for cell, stream in product(("tag-quick", "tag-slow"), (False, True))
    )
    assert statuses == (200,) * 4, statuses
    _assert_only_its_own_loop_time_counts(rig, "tag-quick", 2)
    _assert_only_the_wait_past_the_call_counts(rig, "tag-slow", 2)


def _runs_per_request(rig: _Rig, cell: str) -> tuple[tuple[dict[str, JsonValue], ...], ...]:
    name: Final = rig.names[cell]
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
        (f"%{name}%",),
        database_url=rig.database_url,
    )
    return tuple(tuple(sorted(_runs_in((row,), name), key=lambda run: _seconds(run, "start_time"))) for row in rows)


def test_a_model_level_guardrail_saved_with_during_and_post_modes_counts_its_post_call_run_whole(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, key, model=_GUARDED_MODEL) for key in (_MODEL_LEVEL, _KEY_PRE_CALL) * 2)
    assert statuses == (200,) * 4, statuses
    detail, _ = _settled(rig, _MODEL_LEVEL, 8)
    requests: Final = _runs_per_request(rig, _MODEL_LEVEL)
    assert [len(runs) for runs in requests] == [2] * 4, requests
    during: Final = tuple(runs[0] for runs in requests)
    post: Final = tuple(runs[1] for runs in requests)
    assert all(
        _seconds(late, "start_time") >= _seconds(early, "end_time") for early, late in zip(during, post, strict=True)
    ), requests
    assert all(_skips_the_vendor_wait(run, _MODEL_LEVEL) for run in during), _timings(during)
    assert all(_seconds(run, "duration") >= 0.3 for run in post), _timings(post)
    assert all(run.get("latency_added", run.get("duration")) == run.get("duration") for run in post), _timings(post)
    counted: Final = _mean_ms(post, "duration") + _mean_ms(during, "latency_added")
    assert detail["avgLatency"] == pytest.approx(counted / 2, abs=0.1), (detail, requests)
    assert _overview_latency(rig, _MODEL_LEVEL) == detail["avgLatency"]
