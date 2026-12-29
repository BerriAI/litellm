import json
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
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
from integration._support.loop_holding_guardrail import SECONDS as _HOLD_SECONDS
from integration._support.mcp import (
    EntryPoint,
    JsonRpc,
    McpCaller,
    ScriptedTool,
    openapi_peer,
    scripted_peer,
    text_result,
)
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.warm_workers import warm_each_worker
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 420)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-during-latency-model"
_DEPLOYED_MODEL: Final = "guardrail-during-latency-guarded-model"
_DEPLOYED: Final = "deployed"
_GATE: Final = "gate"
_CALL_SECONDS: Final = 1.0
_TOOL: Final = "note"
_PET_TOOL: Final = "-getpet"
_IN_PROCESS: Final = "filter"
_HOLDING: Final = "holding"
_CHILD_TASK: Final = "child-task"
_IMAGES: Final = "images"
_TINY_PNG: Final = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
_ALLOW: Final = Reply(body=json.dumps({"action": "NONE"}).encode())
_BLOCK: Final = Reply(body=json.dumps({"action": "BLOCKED", "blocked_reason": "scripted block"}).encode())


@dataclass(frozen=True, slots=True)
class _Vendor:
    mode: str | list[str]
    seconds: float
    reply: Reply = _ALLOW


_VENDORS: Final[Mapping[str, _Vendor]] = {
    "quick": _Vendor("during_call", 0.3),
    "slow": _Vendor("during_call", 2.6),
    "blocking": _Vendor("during_call", 0.3, _BLOCK),
    "mcp-quick": _Vendor("during_mcp_call", 0.3),
    "mcp-slow": _Vendor("during_mcp_call", 2.6),
    "listed": _Vendor(["during_call", "during_mcp_call"], 0.3),
    "openapi": _Vendor("during_mcp_call", 1.0),
    _DEPLOYED: _Vendor(["during_call", "post_call"], 0.3),
    _GATE: _Vendor("pre_call", 0.1),
    "pre": _Vendor("pre_call", 0.2),
    "pre-mcp": _Vendor("pre_mcp_call", 0.25),
    "warm": _Vendor("during_call", 0.0),
}


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    database_url: str
    alias: str
    server_id: str
    pets_alias: str
    pets_server_id: str
    names: Mapping[str, str]
    keys: Mapping[str, str]
    window: Mapping[str, str]


def _pet_tool_to_call(body: Mapping[str, JsonValue]) -> str | None:
    """The OpenAPI tool the model calls on its first round, before the tool's output is in its input."""
    inputs: Final = body.get("input")
    tools: Final = body.get("tools")
    answered: Final = isinstance(inputs, list) and any(
        isinstance(item, dict) and item.get("type") == "function_call_output" for item in inputs
    )
    names: Final = (
        tuple(str(tool.get("name")) for tool in tools if isinstance(tool, dict)) if isinstance(tools, list) else ()
    )
    return None if answered else next((name for name in names if name.endswith(_PET_TOOL)), None)


def _pet_tool_call(identity: str, tool: str) -> Reply:
    call: Final[dict[str, JsonValue]] = {
        "type": "function_call",
        "id": f"fc_{identity}",
        "call_id": f"call_{identity}",
        "name": tool,
        "arguments": json.dumps({"petId": "7"}),
        "status": "completed",
    }
    response: Final[dict[str, JsonValue]] = {
        "id": f"resp_{identity}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [call],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    return Reply(body=json.dumps(response).encode())


def _provider(request: Request) -> Reply:
    time.sleep(_CALL_SECONDS)
    path: Final = request.target.partition("?")[0]
    body: Final = _JSON_OBJECT.validate_json(request.body) if request.body else {}
    stream: Final = body.get("stream") is True
    identity: Final = uuid.uuid4().hex
    pet_tool: Final = _pet_tool_to_call(body) if path.endswith("/responses") else None
    if pet_tool is not None:
        return _pet_tool_call(identity, pet_tool)
    if path.endswith("/responses"):
        return responses_reply(f"resp_{identity}", "gpt-4o-mini", "ok", stream=stream)
    return chat_reply(f"chatcmpl-{identity}", "gpt-4o-mini", "ok", stream=stream)


def _vendor(request: Request) -> Reply:
    vendor: Final = _VENDORS[request.target.strip("/").split("/", 1)[0]]
    time.sleep(vendor.seconds)
    return vendor.reply


def _slow_tool(params: JsonRpc) -> JsonRpc:
    time.sleep(_CALL_SECONDS)
    return text_result("noted")


def _config(path: Path, urls: tuple[str, str], servers: Mapping[str, JsonValue], names: Mapping[str, str]) -> Path:
    provider_url, vendor_url = urls
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-openai-key",
                },
            },
            {
                "model_name": _DEPLOYED_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-openai-key",
                    "guardrails": [names[_DEPLOYED]],
                },
            },
        ],
        "mcp_servers": dict(servers),
        "guardrails": [
            *(
                {
                    "guardrail_name": names[cell],
                    "litellm_params": {
                        "guardrail": "generic_guardrail_api",
                        "mode": vendor.mode,
                        "default_on": False,
                        "api_base": f"{vendor_url}/{cell}",
                        "api_key": "synthetic-guardrail-key",
                    },
                }
                for cell, vendor in _VENDORS.items()
            ),
            {
                "guardrail_name": names[_IN_PROCESS],
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "during_call",
                    "default_on": False,
                    "blocked_words": [{"keyword": f"forbidden{names[_IN_PROCESS]}", "action": "BLOCK"}],
                },
            },
            {
                "guardrail_name": names[_IMAGES],
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "during_call",
                    "default_on": False,
                    "image_model": _MODEL,
                    "blocked_words": [{"keyword": f"forbidden{names[_IMAGES]}", "action": "BLOCK"}],
                },
            },
            {
                "guardrail_name": names[_HOLDING],
                "litellm_params": {
                    "guardrail": "integration._support.loop_holding_guardrail.LoopHoldingGuardrail",
                    "mode": ["during_call", "during_mcp_call"],
                    "default_on": False,
                },
            },
            {
                "guardrail_name": names[_CHILD_TASK],
                "litellm_params": {
                    "guardrail": "integration._support.loop_holding_guardrail.ChildTaskHoldingGuardrail",
                    "mode": ["during_call", "during_mcp_call"],
                    "default_on": False,
                },
            },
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
    directory: Final = tmp_path_factory.mktemp("guardrail-during-latency")
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = {cell: f"{cell}-{tag}" for cell in (*_VENDORS, _IN_PROCESS, _IMAGES, _HOLDING, _CHILD_TASK)}
    alias: Final = f"notes{tag[:6]}"
    pets_alias: Final = f"pets{tag[:6]}"
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        scripted_peer(ScriptedTool(_TOOL, _slow_tool)) as peer,
        openapi_peer() as pets,
        gateway_from_environment() as shared,
        scratch_database("guardrail_during_latency") as database_url,
    ):
        servers: Final = {
            alias: _JSON_OBJECT.validate_python(peer.registration()),
            pets_alias: _JSON_OBJECT.validate_python(pets.registration()),
        }
        config: Final = _config(directory / "config.yaml", (provider.url, vendor.url), servers, names)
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
            pets_server_id: Final = _server_id(owned.gateway, pets_alias)
            keys: Final = {
                cell: scenario.key(
                    guardrails=[names[_GATE]] if cell == _DEPLOYED else [name],
                    object_permission={"mcp_servers": [server_id, pets_server_id]},
                )
                for cell, name in names.items()
            }
            warm_each_worker(
                owned, keys["warm"], tuple((path, _body(path, stream)) for path, stream in _ENDPOINT_CALLS)
            )
            yield _Rig(owned, database_url, alias, server_id, pets_alias, pets_server_id, names, keys, _window())


def _body(path: str, stream: bool, text: str = "") -> Mapping[str, JsonValue]:
    prompt: Final = text or f"hello {uuid.uuid4().hex}"
    if path == "/v1/responses":
        return {"model": _MODEL, "input": prompt, "stream": stream}
    if path == "/v1/messages":
        return {"model": _MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": prompt}], "stream": stream}
    return {"model": _MODEL, "messages": [{"role": "user", "content": prompt}], "stream": stream}


def _call(rig: _Rig, cell: str, path: str = "/v1/chat/completions", stream: bool = False, text: str = "") -> int:
    return rig.owned.gateway.request("POST", path, _body(path, stream, text), key=rig.keys[cell]).status_code


def _tool_call(rig: _Rig, cell: str, entry: EntryPoint) -> str | None:
    caller: Final = McpCaller(rig.owned.gateway, rig.keys[cell], entry, rig.alias)
    outcome: Final = caller.call(f"{rig.alias}-{_TOOL}", {"note": uuid.uuid4().hex}, server_id=rig.server_id)
    return outcome.error or outcome.text


def _detail(rig: _Rig, cell: str) -> dict[str, JsonValue]:
    return rig.owned.gateway.get(f"/guardrails/usage/detail/{rig.names[cell]}", rig.window)


def _settled(rig: _Rig, cell: str, runs: int) -> dict[str, JsonValue]:
    return eventually(lambda: _detail(rig, cell), lambda body: body["requestsEvaluated"] == runs, seconds=70)


def _overview_latency(rig: _Rig, cell: str) -> JsonValue:
    rows: Final = list_value(rig.owned.gateway.get("/guardrails/usage/overview", rig.window)["rows"])
    matches: Final = tuple(object_value(row) for row in rows if object_value(row)["name"] == rig.names[cell])
    assert len(matches) == 1, rows
    return matches[0]["avgLatency"]


def _stored_runs(rig: _Rig, cell: str) -> tuple[dict[str, JsonValue], ...]:
    name: Final = rig.names[cell]
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
        (f"%{name}%",),
        database_url=rig.database_url,
    )
    entries: Final = chain.from_iterable(
        list_value(object_value(row["metadata"]).get("guardrail_information") or []) for row in rows
    )
    return tuple(object_value(entry) for entry in entries if object_value(entry)["guardrail_name"] == name)


def _seconds(run: Mapping[str, JsonValue], field: str) -> float:
    value: Final = run.get(field)
    assert isinstance(value, float), (field, run)
    return value


def _counts_its_wait_past_a_one_second_call(run: Mapping[str, JsonValue]) -> bool:
    """A run that outlasts the 1 s call counts its wait past the call's end, even when a busy host stretches the
    call to twice its length."""
    return _seconds(run, "duration") - 2 * _CALL_SECONDS < _seconds(run, "latency_added") < _seconds(run, "duration")


def _mean_ms(runs: Sequence[Mapping[str, JsonValue]], field: str) -> float:
    return 1000 * sum(_seconds(run, field) for run in runs) / len(runs)


_ENDPOINT_CALLS: Final = (
    ("/v1/chat/completions", False),
    ("/v1/chat/completions", True),
    ("/v1/responses", False),
    ("/v1/responses", True),
    ("/v1/messages", False),
    ("/v1/messages", True),
)


def _assert_only_its_own_loop_time_counts(
    rig: _Rig, cell: str, detail: Mapping[str, JsonValue], stored: Sequence[Mapping[str, JsonValue]]
) -> None:
    vendor_wait: Final = _VENDORS[cell].seconds / 2
    timings: Final = [(run.get("duration"), run.get("latency_added")) for run in stored]
    assert all(0 <= _seconds(run, "latency_added") < _seconds(run, "duration") - vendor_wait for run in stored), timings
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, cell) == detail["avgLatency"]


def test_a_during_call_guardrail_that_finishes_before_the_model_call_adds_no_latency(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, "quick", path, stream) for path, stream in _ENDPOINT_CALLS)
    assert statuses == (200,) * len(_ENDPOINT_CALLS), statuses
    detail: Final = _settled(rig, "quick", len(_ENDPOINT_CALLS))
    stored: Final = _stored_runs(rig, "quick")
    assert len(stored) == len(_ENDPOINT_CALLS), stored
    assert all(_seconds(run, "duration") >= _VENDORS["quick"].seconds for run in stored), stored
    _assert_only_its_own_loop_time_counts(rig, "quick", detail, stored)


def test_a_during_call_guardrail_that_outlasts_the_model_call_counts_only_the_wait_past_it(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "slow"), _call(rig, "slow", stream=True), _call(rig, "slow"))
    assert statuses == (200, 200, 200), statuses
    detail: Final = _settled(rig, "slow", 3)
    stored: Final = _stored_runs(rig, "slow")
    assert len(stored) == 3, stored
    assert detail["avgLatency"] < _mean_ms(stored, "duration") - 500 * _CALL_SECONDS, (detail, stored)
    assert all(_counts_its_wait_past_a_one_second_call(run) for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, "slow") == detail["avgLatency"]


def test_a_during_call_guardrail_that_blocks_before_the_model_call_ends_adds_no_latency(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "blocking"), _call(rig, "blocking", stream=True))
    assert statuses == (400, 400), statuses
    detail: Final = _settled(rig, "blocking", 2)
    stored: Final = _stored_runs(rig, "blocking")
    assert [run["guardrail_status"] for run in stored] == ["guardrail_intervened"] * 2, stored
    _assert_only_its_own_loop_time_counts(rig, "blocking", detail, stored)


def test_a_during_mcp_call_guardrail_that_finishes_before_the_tool_call_adds_no_latency(rig: _Rig) -> None:
    entries: Final[tuple[EntryPoint, ...]] = ("mcp", "rest", "mcp", "rest")
    replies: Final = tuple(_tool_call(rig, "mcp-quick", entry) for entry in entries)
    assert replies == ("noted",) * 4, replies
    detail: Final = _settled(rig, "mcp-quick", 4)
    stored: Final = _stored_runs(rig, "mcp-quick")
    assert len(stored) == 4, stored
    assert all(_seconds(run, "duration") >= _VENDORS["mcp-quick"].seconds for run in stored), stored
    _assert_only_its_own_loop_time_counts(rig, "mcp-quick", detail, stored)


def test_a_during_mcp_call_guardrail_that_outlasts_the_tool_call_counts_only_the_wait_past_it(rig: _Rig) -> None:
    replies: Final = (_tool_call(rig, "mcp-slow", "mcp"), _tool_call(rig, "mcp-slow", "rest"))
    assert replies == ("noted", "noted"), replies
    detail: Final = _settled(rig, "mcp-slow", 2)
    stored: Final = _stored_runs(rig, "mcp-slow")
    assert len(stored) == 2, stored
    assert detail["avgLatency"] < _mean_ms(stored, "duration") - 500 * _CALL_SECONDS, (detail, stored)
    assert all(_counts_its_wait_past_a_one_second_call(run) for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, "mcp-slow") == detail["avgLatency"]


def test_a_during_mcp_call_guardrail_outlasting_an_openapi_tool_counts_the_wait_past_it(rig: _Rig) -> None:
    gateway_tool: Final[dict[str, JsonValue]] = {
        "type": "mcp",
        "server_label": "litellm",
        "server_url": f"litellm_proxy/mcp/{rig.pets_alias}",
        "require_approval": "never",
    }
    replies: Final = tuple(
        rig.owned.gateway.request(
            "POST",
            "/v1/responses",
            {"model": _MODEL, "input": f"fetch pet 7 {uuid.uuid4().hex}", "tools": [gateway_tool]},
            key=rig.keys["openapi"],
        )
        for _ in range(2)
    )
    assert [reply.status_code for reply in replies] == [200, 200], [reply.text for reply in replies]
    detail: Final = _settled(rig, "openapi", 2)
    stored: Final = _stored_runs(rig, "openapi")
    assert len(stored) == 2, stored
    assert all(
        _seconds(run, "duration") / 2 < _seconds(run, "latency_added") <= _seconds(run, "duration") for run in stored
    ), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)


def test_a_model_level_guardrail_run_inside_the_model_call_keeps_counting_its_whole_run(rig: _Rig) -> None:
    body: Final[Mapping[str, JsonValue]] = {
        "model": _DEPLOYED_MODEL,
        "messages": [{"role": "user", "content": f"hello {uuid.uuid4().hex}"}],
    }
    statuses: Final = tuple(
        rig.owned.gateway.request("POST", "/v1/chat/completions", body, key=rig.keys[_DEPLOYED]).status_code
        for _ in range(2)
    )
    assert statuses == (200, 200), statuses
    detail: Final = _settled(rig, _DEPLOYED, 4)
    stored: Final = _stored_runs(rig, _DEPLOYED)
    during: Final = tuple(run for run in stored if run.get("latency_added") is not None)
    post: Final = tuple(run for run in stored if run.get("latency_added") is None)
    assert (len(during), len(post)) == (2, 2), stored
    assert all(0 <= _seconds(run, "latency_added") <= _seconds(run, "duration") for run in during), stored
    assert all(_seconds(run, "duration") >= _VENDORS[_DEPLOYED].seconds for run in post), stored
    counted: Final = 1000 * (
        sum(_seconds(run, "latency_added") for run in during) + sum(_seconds(run, "duration") for run in post)
    )
    assert detail["avgLatency"] == pytest.approx(counted / 4, abs=0.1), (detail, stored)


def test_a_guardrail_saved_with_a_list_of_during_modes_adds_no_latency_when_it_finishes_first(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "listed"), _call(rig, "listed", stream=True))
    replies: Final = (_tool_call(rig, "listed", "mcp"), _tool_call(rig, "listed", "rest"))
    assert (statuses, replies) == ((200, 200), ("noted", "noted")), (statuses, replies)
    detail: Final = _settled(rig, "listed", 4)
    stored: Final = _stored_runs(rig, "listed")
    assert [run["guardrail_mode"] for run in stored] == [["during_call", "during_mcp_call"]] * 4, stored
    assert all(_seconds(run, "duration") >= _VENDORS["listed"].seconds for run in stored), stored
    _assert_only_its_own_loop_time_counts(rig, "listed", detail, stored)


def test_a_during_call_guardrail_that_holds_the_event_loop_counts_its_whole_run(rig: _Rig) -> None:
    prompt: Final = " ".join(f"word{index} {uuid.uuid4().hex}" for index in range(10_000))
    statuses: Final = (_call(rig, _IN_PROCESS, text=prompt), _call(rig, _IN_PROCESS, stream=True, text=prompt))
    assert statuses == (200, 200), statuses
    detail: Final = _settled(rig, _IN_PROCESS, 2)
    stored: Final = _stored_runs(rig, _IN_PROCESS)
    assert len(stored) == 2, stored
    assert all(_seconds(run, "latency_added") == _seconds(run, "duration") > 0 for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, stored)


def test_a_shipped_guardrail_that_gathers_its_checks_counts_its_whole_run(rig: _Rig) -> None:
    images: Final = [{"type": "image_url", "image_url": {"url": _TINY_PNG}}] * 2
    content: Final = [{"type": "text", "text": f"describe {uuid.uuid4().hex}"}, *images]
    body: Final = {"model": _MODEL, "messages": [{"role": "user", "content": content}]}
    response: Final = rig.owned.gateway.request("POST", "/v1/chat/completions", body, key=rig.keys[_IMAGES])
    assert response.status_code == 200, response.text
    detail: Final = _settled(rig, _IMAGES, 1)
    stored: Final = _stored_runs(rig, _IMAGES)
    assert len(stored) == 1, stored
    assert all(_seconds(run, "duration") >= _CALL_SECONDS for run in stored), stored
    assert all(run.get("latency_added") is None for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, stored)


@pytest.mark.parametrize("cell", [_HOLDING, _CHILD_TASK])
def test_a_during_guardrail_class_of_your_own_counts_its_whole_run_on_chat_and_mcp(rig: _Rig, cell: str) -> None:
    status: Final = _call(rig, cell)
    replies: Final = (_tool_call(rig, cell, "mcp"), _tool_call(rig, cell, "rest"))
    assert (status, replies) == (200, ("noted", "noted")), (status, replies)
    detail: Final = _settled(rig, cell, 3)
    stored: Final = _stored_runs(rig, cell)
    assert len(stored) == 3, stored
    assert all(_seconds(run, "duration") >= _HOLD_SECONDS for run in stored), stored
    assert all(run.get("latency_added") is None for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, stored)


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


def test_pre_call_and_pre_mcp_call_guardrails_still_count_their_whole_run(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "pre"), _call(rig, "pre", stream=True))
    replies: Final = (_tool_call(rig, "pre-mcp", "mcp"), _tool_call(rig, "pre-mcp", "rest"))
    assert (statuses, replies) == ((200, 200), ("noted", "noted")), (statuses, replies)
    _assert_whole_runs_averaged(rig, "pre", 2)
    _assert_whole_runs_averaged(rig, "pre-mcp", 2)
