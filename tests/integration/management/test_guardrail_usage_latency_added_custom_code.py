import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Final

import httpx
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
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.warm_workers import warm_each_worker
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 480)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-latency-code-model"
_WORKERS: Final = 2
_CALL_SECONDS: Final = 1.0
_TOOL: Final = "note"
_REFUSED: Final = "http://127.0.0.1:1"
_ALLOW: Final = Reply(body=json.dumps({"action": "NONE"}).encode())
_UNAVAILABLE: Final = Reply(status=503, body=json.dumps({"error": "vendor unavailable"}).encode())
_SPINS: Final = 300_000


@dataclass(frozen=True, slots=True)
class _Vendor:
    """A scripted guardrail vendor path: how long it takes to answer, and what it answers."""

    seconds: float
    reply: Reply = _ALLOW


@dataclass(frozen=True, slots=True)
class _Shipped:
    """A ``generic_guardrail_api`` guardrail, which litellm ships and times step by step."""

    mode: str | tuple[str, ...]
    params: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _Code:
    """A Custom Code guardrail, whose user code runs in a task or thread of its own."""

    mode: str | tuple[str, ...]
    source: str


_DURING: Final = "during_call"
_BOTH: Final = ("during_call", "during_mcp_call")
_VENDORS: Final[Mapping[str, _Vendor]] = {
    "warm": _Vendor(0.0),
    "per-worker-quick": _Vendor(0.3),
    "per-worker-code": _Vendor(0.3),
    "code-async": _Vendor(0.3),
    "code-async-slow": _Vendor(2.6),
    "vendor-503": _Vendor(0.0, _UNAVAILABLE),
    "vendor-timeout-open": _Vendor(2.6),
    "burst-flaky": _Vendor(0.3),
    "burst-code-async": _Vendor(0.3),
}
_SHIPPED: Final[Mapping[str, _Shipped]] = {
    "warm": _Shipped(_DURING, {}),
    "per-worker-quick": _Shipped(_DURING, {}),
    "vendor-503": _Shipped(_DURING, {}),
    "vendor-refused-open": _Shipped(_DURING, {"api_base": _REFUSED, "unreachable_fallback": "fail_open"}),
    "vendor-timeout-open": _Shipped(_DURING, {"timeout": 0.5, "unreachable_fallback": "fail_open"}),
    "burst-flaky": _Shipped(_BOTH, {"unreachable_fallback": "fail_open"}),
}


def _async_source(url: str) -> str:
    return f"""
async def apply_guardrail(inputs, request_data, input_type):
    await http_post("{url}", body={{"texts": inputs.get("texts", [])}})
    return allow()
"""


_SYNC_SOURCE: Final = f"""
def apply_guardrail(inputs, request_data, input_type):
    spins = 0
    while spins < {_SPINS}:
        spins += 1
    return allow()
"""


def _code_guardrails(vendor_url: str) -> Mapping[str, _Code]:
    return {
        "per-worker-code": _Code(_DURING, _async_source(f"{vendor_url}/per-worker-code")),
        "code-async": _Code(_BOTH, _async_source(f"{vendor_url}/code-async")),
        "code-async-slow": _Code(_DURING, _async_source(f"{vendor_url}/code-async-slow")),
        "code-sync": _Code(_BOTH, _SYNC_SOURCE),
        "code-vendor-down": _Code(_DURING, _async_source(f"{_REFUSED}/down")),
        "burst-code-async": _Code(_BOTH, _async_source(f"{vendor_url}/burst-code-async")),
        "burst-code-sync": _Code(_DURING, _SYNC_SOURCE),
    }


_CELLS: Final = (*_SHIPPED, *_code_guardrails(""), "control")


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    database_url: str
    alias: str
    server_id: str
    names: Mapping[str, str]
    keys: Mapping[str, str]
    window: Mapping[str, str]
    outage: threading.Event
    refused_while_down: list[str]  # mutable-ok: the vendor appends each cell it answered 503 during the outage


def _provider(request: Request) -> Reply:
    time.sleep(_CALL_SECONDS)
    path: Final = request.target.partition("?")[0]
    stream: Final = bool(request.body) and _JSON_OBJECT.validate_json(request.body).get("stream") is True
    identity: Final = uuid.uuid4().hex
    if path.endswith("/responses"):
        return responses_reply(f"resp_{identity}", "gpt-4o-mini", "ok", stream=stream)
    return chat_reply(f"chatcmpl-{identity}", "gpt-4o-mini", "ok", stream=stream)


def _vendor(
    outage: threading.Event,
    refused_while_down: list[str],  # mutable-ok: collects the cells answered 503 during the outage
) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        cell: Final = request.target.strip("/").split("/", 1)[0]
        vendor: Final = _VENDORS[cell]
        if cell == "burst-flaky" and outage.is_set():
            refused_while_down.append(cell)
            return _UNAVAILABLE
        time.sleep(vendor.seconds)
        return vendor.reply

    return respond


def _slow_tool(params: JsonRpc) -> JsonRpc:
    time.sleep(_CALL_SECONDS)
    return text_result("noted")


def _configured_mode(mode: str | tuple[str, ...]) -> JsonValue:
    return mode if isinstance(mode, str) else list(mode)


def _config(path: Path, urls: tuple[str, str], servers: Mapping[str, JsonValue], names: Mapping[str, str]) -> Path:
    provider_url, vendor_url = urls
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = _JSON_OBJECT.validate_python(stock.get("litellm_settings") or {})
    shipped: Final[list[JsonValue]] = [
        {
            "guardrail_name": names[cell],
            "litellm_params": {
                "guardrail": "generic_guardrail_api",
                "mode": _configured_mode(guardrail.mode),
                "default_on": False,
                "api_base": f"{vendor_url}/{cell}",
                "api_key": "synthetic-guardrail-key",
                **guardrail.params,
            },
        }
        for cell, guardrail in _SHIPPED.items()
    ]
    code: Final[list[JsonValue]] = [
        {
            "guardrail_name": names[cell],
            "litellm_params": {
                "guardrail": "custom_code",
                "mode": _configured_mode(guardrail.mode),
                "default_on": False,
                "custom_code": guardrail.source,
            },
        }
        for cell, guardrail in _code_guardrails(vendor_url).items()
    ]
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "litellm_settings": {**settings, "user_url_allowed_hosts": ["127.0.0.1"]},
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-openai-key",
                },
            }
        ],
        "mcp_servers": dict(servers),
        "guardrails": shipped + code,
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


def _body(path: str, stream: bool) -> Mapping[str, JsonValue]:
    text: Final = f"hello {uuid.uuid4().hex}"
    if path == "/v1/responses":
        return {"model": _MODEL, "input": text, "stream": stream}
    if path == "/v1/messages":
        return {"model": _MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": text}], "stream": stream}
    return {"model": _MODEL, "messages": [{"role": "user", "content": text}], "stream": stream}


_ENDPOINT_CALLS: Final = (
    ("/v1/chat/completions", False),
    ("/v1/chat/completions", True),
    ("/v1/responses", False),
    ("/v1/responses", True),
    ("/v1/messages", False),
    ("/v1/messages", True),
)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("guardrail-latency-code")
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = {cell: f"{cell}-{tag}" for cell in _CELLS}
    alias: Final = f"code{tag[:6]}"
    outage: Final = threading.Event()
    refused_while_down: Final[list[str]] = []
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor(outage, refused_while_down)) as vendor,
        scripted_peer(ScriptedTool(_TOOL, _slow_tool)) as peer,
        gateway_from_environment() as shared,
        scratch_database("guardrail_latency_code") as database_url,
    ):
        servers: Final = {alias: _JSON_OBJECT.validate_python(peer.registration())}
        config: Final = _config(directory / "config.yaml", (provider.url, vendor.url), servers, names)
        with (
            owned_proxy_process(
                shared,
                directory,
                {"DATABASE_URL": database_url},
                config=config,
                workers=_WORKERS,
                healthcheck=WorkerHealthcheck.LENIENT,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            server_id: Final = _server_id(owned.gateway, alias)
            keys: Final = {
                cell: scenario.key(
                    **({} if cell == "control" else {"guardrails": [name]}),
                    object_permission={"mcp_servers": [server_id]},
                )
                for cell, name in names.items()
            }
            _ = eventually(owned.worker_pids, lambda found: len(found) == _WORKERS, seconds=120)
            warm_each_worker(
                owned, keys["warm"], tuple((path, _body(path, stream)) for path, stream in _ENDPOINT_CALLS)
            )
            yield _Rig(owned, database_url, alias, server_id, names, keys, _window(), outage, refused_while_down)


def _call(rig: _Rig, cell: str, path: str = "/v1/chat/completions", stream: bool = False) -> int:
    return rig.owned.gateway.request("POST", path, _body(path, stream), key=rig.keys[cell]).status_code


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


def _settled(rig: _Rig, cell: str, runs: int) -> tuple[dict[str, JsonValue], tuple[dict[str, JsonValue], ...]]:
    return eventually(
        lambda: (_detail(rig, cell), _stored_runs(rig, cell)),
        lambda seen: seen[0]["requestsEvaluated"] == len(seen[1]) == runs,
        seconds=90,
    )


def _seconds(run: Mapping[str, JsonValue], field: str) -> float:
    value: Final = run.get(field)
    assert isinstance(value, float), (field, run)
    return value


def _mean_ms(runs: Sequence[Mapping[str, JsonValue]], field: str) -> float:
    return 1000 * sum(_seconds(run, field) for run in runs) / len(runs)


def _timings(runs: Sequence[Mapping[str, JsonValue]]) -> tuple[tuple[JsonValue, JsonValue], ...]:
    return tuple((run.get("duration"), run.get("latency_added")) for run in runs)


def _counted_ms(runs: Sequence[Mapping[str, JsonValue]]) -> float:
    """What the Monitor averages: a run's added wait when it carries one, else its whole run."""
    return (
        1000
        * sum(_seconds(run, "latency_added" if run.get("latency_added") is not None else "duration") for run in runs)
        / len(runs)
    )


def _assert_whole_runs_counted(rig: _Rig, cell: str, runs: int, at_least: float) -> None:
    detail, stored = _settled(rig, cell, runs)
    assert detail["avgLatency"] == pytest.approx(_counted_ms(stored), abs=0.1), (detail, _timings(stored))
    assert _overview_latency(rig, cell) == detail["avgLatency"]
    assert all(_seconds(run, "duration") >= at_least for run in stored), _timings(stored)
    assert all(run.get("latency_added") is None for run in stored), _timings(stored)
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, _timings(stored))


def _assert_each_run_counts_at_most_its_whole_run(rig: _Rig, cell: str, runs: int) -> tuple[dict[str, JsonValue], ...]:
    detail, stored = _settled(rig, cell, runs)
    assert detail["avgLatency"] == pytest.approx(_counted_ms(stored), abs=0.1), (detail, _timings(stored))
    assert _overview_latency(rig, cell) == detail["avgLatency"]
    assert all(0 <= _seconds(run, "latency_added") <= _seconds(run, "duration") for run in stored), _timings(stored)
    return stored


def _skips_the_vendor_wait(run: Mapping[str, JsonValue], vendor_seconds: float) -> bool:
    """A shipped run that finished first counts only the time its own steps kept the proxy busy."""
    return 0 <= _seconds(run, "latency_added") < _seconds(run, "duration") - vendor_seconds / 2


def test_a_custom_code_guardrail_with_async_code_counts_its_whole_run_on_every_route(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, "code-async", path, stream) for path, stream in _ENDPOINT_CALLS)
    replies: Final = (_tool_call(rig, "code-async", "mcp"), _tool_call(rig, "code-async", "rest"))
    assert (statuses, replies) == ((200,) * len(_ENDPOINT_CALLS), ("noted", "noted")), (statuses, replies)
    _assert_whole_runs_counted(rig, "code-async", len(_ENDPOINT_CALLS) + 2, _VENDORS["code-async"].seconds)


def test_a_custom_code_guardrail_with_sync_code_counts_its_whole_run_on_chat_and_mcp(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "code-sync"), _call(rig, "code-sync", stream=True))
    replies: Final = (_tool_call(rig, "code-sync", "mcp"), _tool_call(rig, "code-sync", "rest"))
    assert (statuses, replies) == ((200, 200), ("noted", "noted")), (statuses, replies)
    _assert_whole_runs_counted(rig, "code-sync", 4, 0.0)


def test_a_custom_code_guardrail_that_outlasts_the_model_call_counts_its_whole_run(rig: _Rig) -> None:
    statuses: Final = (_call(rig, "code-async-slow"), _call(rig, "code-async-slow", stream=True))
    assert statuses == (200, 200), statuses
    _assert_whole_runs_counted(rig, "code-async-slow", 2, _VENDORS["code-async-slow"].seconds)


def test_every_worker_stamps_a_shipped_during_run_and_leaves_custom_code_whole(rig: _Rig) -> None:
    workers: Final = sorted(rig.owned.worker_pids())
    assert len(workers) == _WORKERS, workers
    for worker in workers:
        with ExitStack() as idle:
            for other in workers:
                if other != worker:
                    _ = idle.enter_context(rig.owned.suspended(other))
            with httpx.Client(
                base_url=rig.owned.gateway.client.base_url,
                timeout=60,
                trust_env=False,
                limits=httpx.Limits(max_keepalive_connections=0),
            ) as client:
                statuses = tuple(
                    client.post(
                        "/v1/chat/completions",
                        json=dict(_body("/v1/chat/completions", False)),
                        headers={"Authorization": f"Bearer {rig.keys[cell]}"},
                    ).status_code
                    for cell in ("per-worker-quick", "per-worker-code")
                )
        assert statuses == (200, 200), (worker, statuses)
    _assert_whole_runs_counted(rig, "per-worker-code", _WORKERS, _VENDORS["per-worker-code"].seconds)
    stamped: Final = _assert_each_run_counts_at_most_its_whole_run(rig, "per-worker-quick", _WORKERS)
    vendor_seconds: Final = _VENDORS["per-worker-quick"].seconds
    assert all(_skips_the_vendor_wait(run, vendor_seconds) for run in stamped), _timings(stamped)


def test_a_during_guardrail_whose_vendor_is_down_or_slow_lands_each_run_and_leaves_other_keys_working(
    rig: _Rig,
) -> None:
    cells: Final = ("vendor-503", "vendor-refused-open", "vendor-timeout-open", "code-vendor-down")
    statuses: Final = {cell: (_call(rig, cell), _call(rig, cell, stream=True)) for cell in cells}
    control: Final = (_call(rig, "control"), _tool_call(rig, "control", "mcp"))
    assert statuses == {
        "vendor-503": (500, 500),
        "vendor-refused-open": (200, 200),
        "vendor-timeout-open": (200, 200),
        "code-vendor-down": (200, 200),
    }, statuses
    assert control == (200, "noted"), control
    _assert_whole_runs_counted(rig, "code-vendor-down", 2, 0.0)
    _ = _assert_each_run_counts_at_most_its_whole_run(rig, "vendor-503", 2)
    _ = _assert_each_run_counts_at_most_its_whole_run(rig, "vendor-refused-open", 2)
    timed_out: Final = _assert_each_run_counts_at_most_its_whole_run(rig, "vendor-timeout-open", 2)
    assert all(_seconds(run, "duration") >= 0.5 for run in timed_out), _timings(timed_out)
    assert all(_skips_the_vendor_wait(run, 0.5) for run in timed_out), _timings(timed_out)


def test_a_burst_through_a_vendor_outage_lands_every_run_once_with_what_it_counts(rig: _Rig) -> None:
    model_calls: Final = tuple(
        (cell, path, stream)
        for cell in ("burst-flaky", "burst-code-async", "burst-code-sync")
        for path, stream in _ENDPOINT_CALLS * 2
    )
    tool_calls: Final[tuple[tuple[str, EntryPoint], ...]] = tuple(
        (cell, entry) for cell in ("burst-flaky", "burst-code-async") for entry in ("mcp", "rest") * 2
    )
    half: Final = len(model_calls) // 2
    with ThreadPoolExecutor(max_workers=len(model_calls) + len(tool_calls) + 2) as pool:
        first: Final = tuple(pool.submit(_call, rig, cell, path, stream) for cell, path, stream in model_calls[:half])
        rig.outage.set()
        down_calls: Final = tuple(
            pool.submit(_call, rig, cell, path, stream) for cell, path, stream in model_calls[half:]
        )
        down_tools: Final = tuple(pool.submit(_tool_call, rig, cell, entry) for cell, entry in tool_calls)
        during: Final = tuple(future.result() for future in down_calls)
        tools: Final = tuple(future.result() for future in down_tools)
        rig.outage.clear()
        after: Final = (_call(rig, "burst-flaky"), _call(rig, "burst-flaky", "/v1/responses"))
        before: Final = tuple(future.result() for future in first)
    assert before + during == (200,) * len(model_calls), (before, during)
    assert tools == ("noted",) * len(tool_calls), tools
    assert after == (200, 200), after
    assert len(rig.refused_while_down) >= 1, rig.refused_while_down
    _assert_whole_runs_counted(
        rig, "burst-code-async", len(_ENDPOINT_CALLS) * 2 + 4, _VENDORS["burst-code-async"].seconds
    )
    _assert_whole_runs_counted(rig, "burst-code-sync", len(_ENDPOINT_CALLS) * 2, 0.0)
    _ = _assert_each_run_counts_at_most_its_whole_run(rig, "burst-flaky", len(_ENDPOINT_CALLS) * 2 + 4 + 2)
