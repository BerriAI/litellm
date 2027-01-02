import json
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import chain, product
from pathlib import Path
from typing import Final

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

_PLAIN_MODEL: Final = "guardrail-latency-rows-plain-model"
_FALLBACK_MODEL: Final = "guardrail-latency-rows-fallback-model"
_TWO_STEP_MODEL: Final = "guardrail-latency-rows-two-step-model"
_STANDBY_MODEL: Final = "guardrail-latency-rows-standby-model"
_BRIDGED_FALLBACK_MODEL: Final = "guardrail-latency-rows-bridged-fallback-model"
_BRIDGED_STANDBY_MODEL: Final = "guardrail-latency-rows-bridged-standby-model"
_UNPRICED_MODEL: Final = "hosted_vllm/guardrail-latency-rows-unpriced"
# A chat-only provider: /v1/responses reaches it through the Responses-to-chat bridge, which copies the request.
_BRIDGED_UNPRICED_MODEL: Final = "deepinfra/guardrail-latency-rows-unpriced"
_BEDROCK_ROLES: Final[Mapping[str, JsonValue]] = {
    "bedrock-during": "during_call",
    "bedrock-post": "post_call",
    "bedrock-during-post": ["during_call", "post_call"],
    "bedrock-pre": "pre_call",
}
_FILTER_ROLES: Final[Mapping[str, str]] = {
    "filter-during": "during_call",
    "filter-post": "post_call",
    "filter-pre": "pre_call",
}
_PIPELINES: Final[Mapping[str, tuple[str, str, str]]] = {
    "pipeline-post": ("post_call", "filter-post", "bedrock-post"),
    "pipeline-pre": ("pre_call", "filter-pre", "bedrock-pre"),
}


@dataclass(frozen=True, slots=True)
class _Copied:
    """A request whose deployment fallback or route adapter copies it while its during run is unstamped, with the
    guardrail roles and pipeline it names and the Bedrock runs it makes, each of which bills once."""

    path: str
    stream: bool
    model: str
    roles: tuple[str, ...]
    priced_runs: int
    pipeline: str | None = None


_STREAMED_WITH_POST_CALL: Final[Mapping[str, _Copied]] = {
    "streamed-chat-filter": _Copied(
        "/v1/chat/completions", True, _FALLBACK_MODEL, ("bedrock-during", "filter-post"), 1
    ),
    "streamed-chat-bedrock": _Copied(
        "/v1/chat/completions", True, _FALLBACK_MODEL, ("bedrock-during", "bedrock-post"), 2
    ),
    "streamed-messages-filter": _Copied("/v1/messages", True, _FALLBACK_MODEL, ("bedrock-during", "filter-post"), 1),
    "streamed-responses-bedrock": _Copied(
        "/v1/responses", True, _BRIDGED_FALLBACK_MODEL, ("bedrock-during", "bedrock-post"), 2
    ),
}
_DURING_AND_POST: Final[Mapping[str, _Copied]] = {
    "during-post-chat": _Copied("/v1/chat/completions", False, _FALLBACK_MODEL, ("bedrock-during-post",), 2),
    "during-post-messages": _Copied("/v1/messages", False, _FALLBACK_MODEL, ("bedrock-during-post",), 2),
}
_PIPELINED: Final[Mapping[str, _Copied]] = {
    "pipeline-post-json": _Copied(
        "/v1/chat/completions", False, _FALLBACK_MODEL, ("bedrock-during",), 2, "pipeline-post"
    ),
    "pipeline-pre-json": _Copied(
        "/v1/chat/completions", False, _FALLBACK_MODEL, ("bedrock-during",), 2, "pipeline-pre"
    ),
    "pipeline-post-streamed": _Copied(
        "/v1/chat/completions", True, _FALLBACK_MODEL, ("bedrock-during",), 2, "pipeline-post"
    ),
}
_FILTERED: Final[Mapping[str, tuple[_Copied, int]]] = {
    "filter-messages-standby": (_Copied("/v1/messages", False, _STANDBY_MODEL, ("filter-during", "filter-post"), 0), 5),
    "filter-responses-standby": (
        _Copied("/v1/responses", False, _BRIDGED_STANDBY_MODEL, ("filter-during", "filter-post"), 0),
        5,
    ),
    "filter-chat-fallback": (
        _Copied("/v1/chat/completions", False, _FALLBACK_MODEL, ("filter-during", "filter-post"), 0),
        20,
    ),
}
_BUDGETED: Final = "budget-two-step"
_CONTROL: Final = "control"
_SINGLE_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    _BUDGETED: ("bedrock-during",),
    _CONTROL: ("bedrock-during",),
}


def _copied_cell_roles() -> Mapping[str, tuple[str, ...]]:
    """Every copied cell's guardrail roles, its pipeline's steps included, so each cell has guardrails of its own."""
    cells: Final[Mapping[str, _Copied]] = {
        **_STREAMED_WITH_POST_CALL,
        **_DURING_AND_POST,
        **_PIPELINED,
        **{cell: copied for cell, (copied, _) in _FILTERED.items()},
    }
    return {
        **{
            cell: copied.roles + (_PIPELINES[copied.pipeline][1:] if copied.pipeline is not None else ())
            for cell, copied in cells.items()
        },
        **_SINGLE_CELLS,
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
    scenario: Scenario
    copies: Mapping[str, Mapping[str, str]]
    policies: Mapping[str, str]
    bedrock_run_cost: float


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


def _priced_bedrock(request: Request) -> Reply:
    """An ApplyGuardrail endpoint that lets every request through and bills 1,000 content policy units for each run."""
    usage: Final = {
        "topicPolicyUnits": 0,
        "contentPolicyUnits": 1000,
        "wordPolicyUnits": 0,
        "sensitiveInformationPolicyUnits": 0,
        "sensitiveInformationPolicyFreeUnits": 0,
        "contextualGroundingPolicyUnits": 0,
    }
    return Reply(body=json.dumps({"action": "NONE", "outputs": [], "assessments": [], "usage": usage}).encode())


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


def _vllm(api_base: str, model: str = _UNPRICED_MODEL) -> dict[str, JsonValue]:
    return {"model": model, "api_base": api_base, "api_key": "synthetic-vllm-key"}


def _falling_back(
    name: str, primary: str, fallbacks: Sequence[str], model: str = _UNPRICED_MODEL
) -> Mapping[str, JsonValue]:
    """A deployment whose own ``litellm_params.fallbacks`` take over when its primary fails."""
    return {
        "model_name": name,
        "litellm_params": {
            **_vllm(primary, model),
            "num_retries": 0,
            "fallbacks": [_vllm(base, model) for base in fallbacks],
        },
    }


def _copied_guardrail(role: str, name: str, priced_url: str) -> Mapping[str, JsonValue]:
    if role in _FILTER_ROLES:
        prebuilt: Final[JsonValue] = [{"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}]
        return {
            "guardrail_name": name,
            "litellm_params": {
                "guardrail": "litellm_content_filter",
                "mode": _FILTER_ROLES[role],
                "default_on": False,
                "patterns": prebuilt,
            },
        }
    bedrock: Final = _bedrock_guardrail(name, priced_url)
    return {**bedrock, "litellm_params": {**object_value(bedrock["litellm_params"]), "mode": _BEDROCK_ROLES[role]}}


def _pipeline_policy(pipeline: str, roles: Mapping[str, str]) -> Mapping[str, JsonValue]:
    mode, screen, scan = _PIPELINES[pipeline]
    return {
        "guardrails": {"add": [roles[screen], roles[scan]]},
        "pipeline": {
            "mode": mode,
            "steps": [
                {"guardrail": roles[screen], "on_pass": "next", "on_fail": "block"},
                {"guardrail": roles[scan], "on_pass": "allow", "on_fail": "block"},
            ],
        },
    }


def _copy_config(
    provider_url: str, priced_url: str, copies: Mapping[str, Mapping[str, str]], policies: Mapping[str, str]
) -> Mapping[str, JsonValue]:
    succeeding: Final = f"{provider_url}/v1"
    failing: Final = f"{provider_url}{_FAILING_PREFIX}/v1"
    pipelined: Final = {cell: copied.pipeline for cell, copied in _PIPELINED.items() if copied.pipeline is not None}
    return {
        "model_list": [
            {"model_name": _PLAIN_MODEL, "litellm_params": _vllm(succeeding)},
            _falling_back(_FALLBACK_MODEL, failing, (succeeding,)),
            _falling_back(_TWO_STEP_MODEL, failing, (failing, succeeding)),
            _falling_back(_STANDBY_MODEL, succeeding, (succeeding,)),
            _falling_back(_BRIDGED_FALLBACK_MODEL, failing, (succeeding,), _BRIDGED_UNPRICED_MODEL),
            _falling_back(_BRIDGED_STANDBY_MODEL, succeeding, (succeeding,), _BRIDGED_UNPRICED_MODEL),
        ],
        "guardrails": [
            _copied_guardrail(role, name, priced_url)
            for role, name in chain.from_iterable(roles.items() for roles in copies.values())
        ],
        "policies": {policies[cell]: _pipeline_policy(pipeline, copies[cell]) for cell, pipeline in pipelined.items()},
    }


def _config(
    path: Path,
    urls: tuple[str, str, str, str],
    servers: Mapping[str, JsonValue],
    names: Mapping[str, str],
    copies: Mapping[str, Mapping[str, str]],
    policies: Mapping[str, str],
) -> Path:
    provider_url, vendor_url, bedrock_url, priced_url = urls
    copied: Final = _copy_config(provider_url, priced_url, copies, policies)
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "model_list": [
            _deployment(_MODEL, f"{provider_url}/v1"),
            _deployment(_FAILING_MODEL, f"{provider_url}{_FAILING_PREFIX}/v1"),
            _deployment(_GUARDED_MODEL, f"{provider_url}/v1", (names[_MODEL_LEVEL],)),
            *list_value(copied["model_list"]),
        ],
        "policies": copied["policies"],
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
            *list_value(copied["guardrails"]),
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
    copies: Final = {
        cell: {role: f"{cell}-{role}-{tag}" for role in roles} for cell, roles in _copied_cell_roles().items()
    }
    policies: Final = {cell: f"{cell}-policy-{tag}" for cell in _PIPELINED}
    alias: Final = f"rows{tag[:6]}"
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        wire_server(_bedrock) as bedrock,
        wire_server(_priced_bedrock) as priced,
        scripted_peer(ScriptedTool(_TOOL, _slow_tool)) as peer,
        gateway_from_environment() as shared,
        scratch_database("guardrail_latency_rows") as database_url,
    ):
        servers: Final = {alias: _JSON_OBJECT.validate_python(peer.registration())}
        urls: Final = (provider.url, vendor.url, bedrock.url, priced.url)
        config: Final = _config(directory / "config.yaml", urls, servers, names, copies, policies)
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
            run_cost: Final = _one_bedrock_run_cost(owned.gateway, scenario.key(), copies[_CONTROL]["bedrock-during"])
            yield _Rig(
                owned, database_url, alias, server_id, names, keys, _window(), scenario, copies, policies, run_cost
            )


def _one_bedrock_run_cost(gateway: Gateway, key: str, guardrail: str) -> float:
    """What one Bedrock run bills, read from a call to a deployment without fallbacks, which nothing copies."""
    body: Final = {**_body("/v1/chat/completions", False, _PLAIN_MODEL), "guardrails": [guardrail]}
    response: Final = gateway.request("POST", "/v1/chat/completions", body, key=key)
    assert response.status_code == 200, response.text
    cost: Final = float(response.headers["x-litellm-response-cost"])
    assert cost > 0, response.headers
    return cost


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


def _copied_call(rig: _Rig, key: str, cell: str, copied: _Copied) -> httpx.Response:
    names: Final = rig.copies[cell]
    body: Final = {
        **_body(copied.path, copied.stream, copied.model),
        "guardrails": [names[role] for role in copied.roles],
        **({} if copied.pipeline is None else {"policies": [rig.policies[cell]]}),
    }
    return rig.owned.gateway.request("POST", copied.path, body, key=key)


def _key_rows(rig: _Rig, key: str) -> tuple[dict[str, JsonValue], ...]:
    return tuple(
        read_rows(
            'SELECT status, spend, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s',
            (sha256(key.encode()).hexdigest(),),
            database_url=rig.database_url,
        )
    )


def _key_spend(rig: _Rig, key: str) -> float:
    rows: Final = read_rows(
        'SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = %s',
        (sha256(key.encode()).hexdigest(),),
        database_url=rig.database_url,
    )
    assert len(rows) == 1, rows
    return float(str(rows[0]["spend"]))


def _evaluated(rig: _Rig, name: str) -> int:
    count: Final = rig.owned.gateway.get(f"/guardrails/usage/detail/{name}", rig.window)["requestsEvaluated"]
    assert isinstance(count, int), count
    return count


def _recorded_runs(row: Mapping[str, JsonValue]) -> Mapping[str, int]:
    names: Final = tuple(
        string_value(object_value(entry)["guardrail_name"])
        for entry in list_value(object_value(row["metadata"]).get("guardrail_information") or [])
    )
    return {name: names.count(name) for name in names}


def _copied_runs(rig: _Rig, cell: str, copied: _Copied) -> Mapping[str, int]:
    pipeline_steps: Final = () if copied.pipeline is None else _PIPELINES[copied.pipeline][1:]
    return {rig.copies[cell][role]: 2 if role == "bedrock-during-post" else 1 for role in copied.roles + pipeline_steps}


def _assert_each_run_billed_and_counted_once(rig: _Rig, key: str, cell: str, copied: _Copied, requests: int) -> None:
    runs: Final = _copied_runs(rig, cell, copied)
    billed: Final = copied.priced_runs * rig.bedrock_run_cost
    observed: Final = eventually(
        lambda: (
            _key_rows(rig, key),
            _key_spend(rig, key),
            {name: _evaluated(rig, name) for name in runs},
        ),
        lambda seen: (
            len(seen[0]) == requests
            and seen[1] >= requests * billed - 1e-9
            and all(seen[2][name] >= requests * count for name, count in runs.items())
        ),
        seconds=70,
    )
    rows: Final = observed[0]
    assert [float(str(row["spend"])) for row in rows] == pytest.approx([billed] * requests), rows
    assert [_recorded_runs(row) for row in rows] == [runs] * requests, rows
    assert observed[1] == pytest.approx(requests * billed), observed
    assert observed[2] == {name: requests * count for name, count in runs.items()}, observed[2]


def _assert_copied_calls_answered(rig: _Rig, responses: Sequence[httpx.Response], copied: _Copied) -> None:
    assert [response.status_code for response in responses] == [200] * len(responses), [
        response.text for response in responses
    ]
    if copied.stream or copied.priced_runs == 0:
        return
    assert [float(response.headers["x-litellm-response-cost"]) for response in responses] == pytest.approx(
        [copied.priced_runs * rig.bedrock_run_cost] * len(responses)
    ), [dict(response.headers) for response in responses]


@pytest.mark.parametrize("cell", tuple(_STREAMED_WITH_POST_CALL))
def test_a_streamed_call_to_a_deployment_with_fallbacks_bills_and_counts_its_bedrock_during_run_once_beside_a_post_call_guardrail(
    rig: _Rig, cell: str
) -> None:
    copied: Final = _STREAMED_WITH_POST_CALL[cell]
    key: Final = rig.scenario.key()
    responses: Final = tuple(_copied_call(rig, key, cell, copied) for _ in range(2))
    _assert_copied_calls_answered(rig, responses, copied)
    _assert_each_run_billed_and_counted_once(rig, key, cell, copied, len(responses))


@pytest.mark.parametrize("cell", tuple(_DURING_AND_POST))
def test_one_bedrock_guardrail_run_during_and_after_a_call_that_fell_back_bills_and_counts_each_run_once(
    rig: _Rig, cell: str
) -> None:
    copied: Final = _DURING_AND_POST[cell]
    key: Final = rig.scenario.key()
    responses: Final = tuple(_copied_call(rig, key, cell, copied) for _ in range(2))
    _assert_copied_calls_answered(rig, responses, copied)
    _assert_each_run_billed_and_counted_once(rig, key, cell, copied, len(responses))


@pytest.mark.parametrize("cell", tuple(_PIPELINED))
def test_a_policy_pipeline_beside_a_bedrock_during_run_that_a_fallback_copied_bills_and_counts_each_run_once(
    rig: _Rig, cell: str
) -> None:
    copied: Final = _PIPELINED[cell]
    key: Final = rig.scenario.key()
    responses: Final = tuple(_copied_call(rig, key, cell, copied) for _ in range(2))
    _assert_copied_calls_answered(rig, responses, copied)
    _assert_each_run_billed_and_counted_once(rig, key, cell, copied, len(responses))


@pytest.mark.parametrize("cell", tuple(_FILTERED))
def test_a_content_filter_run_during_and_after_a_call_to_a_deployment_with_fallbacks_is_stored_and_counted_once(
    rig: _Rig, cell: str
) -> None:
    copied: Final = _FILTERED[cell][0]
    key: Final = rig.scenario.key()
    responses: Final = tuple(_copied_call(rig, key, cell, copied) for _ in range(_FILTERED[cell][1]))
    _assert_copied_calls_answered(rig, responses, copied)
    _assert_each_run_billed_and_counted_once(rig, key, cell, copied, len(responses))


def _paid_two_step_call(rig: _Rig, key: str, paid_runs: int) -> httpx.Response:
    """A call whose primary and first fallback fail, so its during run is copied twice. A served call waits for the key
    to be charged, so the next one is checked against the spend this one added."""
    body: Final = {
        **_body("/v1/chat/completions", False, _TWO_STEP_MODEL),
        "guardrails": [rig.copies[_BUDGETED]["bedrock-during"]],
    }
    response: Final = rig.owned.gateway.request("POST", "/v1/chat/completions", body, key=key)
    if response.status_code == 200:
        eventually(
            lambda: _key_spend(rig, key),
            lambda spend: spend >= (paid_runs + 1) * rig.bedrock_run_cost - 1e-9,
            seconds=70,
        )
    return response


def test_a_key_budget_serves_a_two_step_fallback_chain_until_the_bedrock_runs_it_paid_for_reach_it(rig: _Rig) -> None:
    cost: Final = rig.bedrock_run_cost
    key: Final = rig.scenario.key(max_budget=5.5 * cost)
    responses: Final = tuple(_paid_two_step_call(rig, key, index) for index in range(7))
    assert [response.status_code == 200 for response in responses] == [True] * 6 + [False], [
        (response.status_code, response.text) for response in responses
    ]
    assert TypeAdapter(dict[str, dict[str, JsonValue]]).validate_json(responses[6].content)["error"]["type"] == (
        "budget_exceeded"
    ), responses[6].text
    assert [float(response.headers["x-litellm-response-cost"]) for response in responses[:6]] == pytest.approx(
        [cost] * 6
    )
    assert _key_spend(rig, key) == pytest.approx(6 * cost)
