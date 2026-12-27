import asyncio
import base64
import json
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from urllib.parse import urlsplit

import httpx2 as httpx
import psutil
import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.ports import allocate_port
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

from litellm.litellm_core_utils.prompt_templates.factory import get_dummy_thought_signature

_BACKEND: Final = "gemini-2.5-flash"
_API_KEY: Final = "<API_KEY>"
_CONFIG_MODEL: Final = "gemini-recovered-4xx-chaos"
_FOREIGN_SIGNATURE: Final = base64.b64encode(b"foreign-chaos-thought-signature").decode()
_PLACEHOLDER: Final = get_dummy_thought_signature()
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MARKER: Final = re.compile(r"marker-([0-9a-f]{32})")
_STARTED_WORKER: Final = re.compile(r"Started server process \[(\d+)\]")
_USAGE: Final = {"promptTokenCount": 20, "candidatesTokenCount": 5, "totalTokenCount": 25}
_TOOLS: Final = (
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
)

Endpoint: TypeAlias = Literal["chat", "messages", "responses"]


@dataclass(frozen=True, slots=True)
class _Call:
    endpoint: Endpoint
    stream: bool
    marker: str


@dataclass(frozen=True, slots=True)
class _Served:
    call: _Call
    status: int
    text: str
    headers: Mapping[str, str]


def _path(endpoint: Endpoint) -> str:
    match endpoint:
        case "chat":
            return "/v1/chat/completions"
        case "messages":
            return "/v1/messages"
        case "responses":
            return "/v1/responses"


def _response_id(marker: str) -> str:
    return f"resp-chaos-{marker}"


def _answer(marker: str) -> str:
    return f"chaos answer marker-{marker}"


def _body(model: str, call: _Call) -> Mapping[str, JsonValue]:
    question: Final = f"Question marker-{call.marker}"
    common: Final[Mapping[str, JsonValue]] = {
        "model": model,
        "stream": call.stream,
        "num_retries": 0,
        "cache": {"no-cache": True},
    }
    match call.endpoint:
        case "chat":
            return {
                **common,
                "tools": list(_TOOLS),
                "messages": [
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                                "provider_specific_fields": {"thought_signature": _FOREIGN_SIGNATURE},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
                    {"role": "user", "content": "Go on."},
                ],
            }
        case "messages":
            embedded_id: Final = f"call_1__thought__{_FOREIGN_SIGNATURE}"
            return {
                **common,
                "max_tokens": 64,
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "input_schema": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    }
                ],
                "messages": [
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": embedded_id, "name": "get_weather", "input": {"city": "Paris"}}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": embedded_id, "content": "18C"}],
                    },
                ],
            }
        case "responses":
            embedded_resp_id: Final = f"call_1__thought__{_FOREIGN_SIGNATURE}"
            return {
                **common,
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    }
                ],
                "input": [
                    {"role": "user", "content": question},
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": embedded_resp_id,
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                    {"type": "function_call_output", "call_id": embedded_resp_id, "output": "18C"},
                ],
            }


def _part_signatures(body: Mapping[str, JsonValue]) -> tuple[str, ...]:
    contents: Final = body.get("contents")
    if not isinstance(contents, list):
        return ()
    found: Final[list[str]] = []  # mutable-ok: local accumulator returned as tuple
    for content in contents:
        if not isinstance(content, dict):
            continue
        parts: Final = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            for key in ("thoughtSignature", "thought_signature"):
                value: Final = part.get(key)
                if isinstance(value, str) and value:
                    found.append(value)
    return tuple(found)


def _marker_of(request: Request) -> str:
    matches: Final = set(_MARKER.findall(request.body.decode()))
    assert len(matches) == 1, matches
    return next(iter(matches))


def _gemini_frame(marker: str, text: str, finished: bool) -> Mapping[str, JsonValue]:
    return {
        "responseId": _response_id(marker),
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "index": 0,
                **({"finishReason": "STOP"} if finished else {}),
            }
        ],
        "usageMetadata": dict(_USAGE),
        "modelVersion": _BACKEND,
    }


def _recovering_upstream(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
        return Reply(
            status=400,
            body=json.dumps(
                {"error": {"code": 400, "message": "Corrupted thought signature.", "status": "INVALID_ARGUMENT"}}
            ).encode(),
        )
    marker: Final = _marker_of(request)
    answer: Final = _answer(marker)
    if "streamGenerateContent" in request.target:
        frames: Final = (
            _gemini_frame(marker, "chaos answer ", finished=False),
            _gemini_frame(marker, f"marker-{marker}", finished=True),
        )
        return Reply(
            content_type="text/event-stream",
            chunks=tuple(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames),
        )
    return Reply(body=json.dumps(_gemini_frame(marker, answer, finished=True)).encode())


async def _send(client: httpx.AsyncClient, key: str, model: str, call: _Call) -> _Served:
    async with client.stream(
        "POST",
        _path(call.endpoint),
        json=_body(model, call),
        headers={"Authorization": f"Bearer {key}", "anthropic-version": "2023-06-01"},
    ) as response:
        raw: Final = await response.aread()
        headers: Final = dict(response.headers)
    return _Served(call=call, status=response.status_code, text=raw.decode(), headers=headers)


async def _burst(
    base_url: str, key: str, model: str, calls: tuple[_Call, ...], *, tolerate_transport_errors: bool = False
) -> tuple[_Served, ...]:
    async with httpx.AsyncClient(base_url=base_url, timeout=60, trust_env=False) as client:
        results: Final = await asyncio.gather(
            *(_send(client, key, model, call) for call in calls), return_exceptions=tolerate_transport_errors
        )
    for result in results:
        assert not isinstance(result, BaseException) or isinstance(result, httpx.TransportError), repr(result)
    return tuple(result for result in results if isinstance(result, _Served))


def _calls(count: int, endpoints: tuple[Endpoint, ...], stream: Callable[[int], bool]) -> tuple[_Call, ...]:
    return tuple(
        _Call(endpoint=endpoints[index % len(endpoints)], stream=stream(index), marker=uuid.uuid4().hex)
        for index in range(count)
    )


def _assert_recovered_ok(served: _Served) -> None:
    assert served.status == 200, served.text
    assert set(_MARKER.findall(served.text)) == {served.call.marker}, served.text
    if served.call.endpoint == "messages" and served.call.stream:
        assert served.headers.get("x-litellm-recovered-provider-errors") is None, dict(served.headers)
    else:
        assert served.headers.get("x-litellm-recovered-provider-errors") == "1", dict(served.headers)


def _chaos_config(wire: Wire, tmp_path: Path, *, with_generic_api: bool) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["model_list"] = [
        {
            "model_name": _CONFIG_MODEL,
            "litellm_params": {"model": f"gemini/{_BACKEND}", "api_base": wire.url, "api_key": _API_KEY},
        }
    ]
    if with_generic_api:
        config["litellm_settings"].update({"callbacks": ["generic_api"], "DEFAULT_FLUSH_INTERVAL_SECONDS": 1})
    path: Final = tmp_path / "gemini-recovered-4xx-chaos.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _open_upstream_connections(pid: int, upstream: str) -> int:
    port: Final = urlsplit(upstream).port
    return sum(
        1
        for connection in psutil.Process(pid).net_connections(kind="tcp")
        if connection.status == psutil.CONN_ESTABLISHED and connection.raddr and connection.raddr.port == port
    )


def _drain_sink_events(wire: Wire, batches: list[Request]) -> tuple[dict[str, JsonValue], ...]:
    batches.extend(wire.drain())
    events: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: local accumulator returned as tuple
    for batch in batches:
        parsed: Final = json.loads(batch.body)
        if isinstance(parsed, list):
            events.extend(parsed)
    return tuple(events)


@pytest.mark.timeout(180)
async def test_sink_outage_mid_burst_recovers_and_keeps_serving_recovered_4xx(
    gateway: Gateway, tmp_path: Path
) -> None:
    sink_port: Final = allocate_port()
    first_half: Final = _calls(12, ("chat", "messages", "responses"), lambda index: index % 2 == 0)
    second_half: Final = _calls(12, ("chat", "messages", "responses"), lambda index: index % 2 == 0)

    with wire_server(_recovering_upstream) as upstream:
        config_path: Final = _chaos_config(upstream, tmp_path, with_generic_api=True)
        with owned_proxy_process(
            gateway,
            tmp_path,
            {"GENERIC_LOGGER_ENDPOINT": f"http://127.0.0.1:{sink_port}"},
            config=config_path,
            workers=2,
            client_timeout=60,
        ) as owned:
            base_url: Final = str(owned.gateway.client.base_url)
            key: Final = owned.gateway.key

            served_down: Final = await _burst(base_url, key, _CONFIG_MODEL, first_half)
            assert len(served_down) == 12
            for item in served_down:
                _assert_recovered_ok(item)

            with wire_server(lambda _: Reply(), port=sink_port) as recovered_sink:
                served_up: Final = await _burst(base_url, key, _CONFIG_MODEL, second_half)
                assert len(served_up) == 12
                for item in served_up:
                    _assert_recovered_ok(item)

                expected_up_ids: Final = {item.headers["x-litellm-call-id"] for item in served_up}
                batches: Final[list[Request]] = []  # mutable-ok: accumulates drained sink requests
                events: Final = await asyncio.to_thread(
                    eventually,
                    lambda: tuple(
                        ev
                        for ev in _drain_sink_events(recovered_sink, batches)
                        if ev.get("litellm_call_id") in expected_up_ids
                    ),
                    lambda vals: {str(ev["litellm_call_id"]) for ev in vals} == expected_up_ids,
                    30,
                )
                sentinel_calls: Final = _calls(4, ("chat", "messages"), lambda index: index % 2 == 0)
                sentinel_served: Final = await _burst(base_url, key, _CONFIG_MODEL, sentinel_calls)
                for item in sentinel_served:
                    _assert_recovered_ok(item)
                sentinel_ids: Final = {item.headers["x-litellm-call-id"] for item in sentinel_served}
                await asyncio.to_thread(
                    eventually,
                    lambda: {
                        str(ev["litellm_call_id"])
                        for ev in _drain_sink_events(recovered_sink, batches)
                        if ev.get("litellm_call_id") in sentinel_ids
                    },
                    lambda ids: ids == sentinel_ids,
                    30,
                )
                post_drain_events: Final = tuple(
                    ev
                    for ev in _drain_sink_events(recovered_sink, batches)
                    if ev.get("litellm_call_id") in expected_up_ids
                )
                seen_up_ids: Final = [str(ev["litellm_call_id"]) for ev in post_drain_events]
                assert len(seen_up_ids) == len(expected_up_ids) == 12, seen_up_ids
                for ev in post_drain_events:
                    recovered: Final = ev.get("recovered_provider_errors")
                    assert isinstance(recovered, list) and len(recovered) == 1, ev
                    assert recovered[0]["trigger"] == "thought_signature_placeholder"

            all_expected_spend: Final = {
                _response_id(item.call.marker)
                for item in (*served_down, *served_up)
                if item.call.endpoint == "chat"
            }
            landed_spend: Final = await asyncio.to_thread(
                eventually,
                lambda: {
                    str(row["request_id"])
                    for row in read_rows(
                        'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%s)',
                        (list(all_expected_spend),),
                        database_url=owned.gateway.database_url,
                    )
                },
                lambda ids: ids == all_expected_spend,
                70,
            )
            assert landed_spend == all_expected_spend


@pytest.mark.timeout(180)
async def test_slow_sink_during_concurrent_burst_has_no_deadlock_or_duplicate_uploads(
    gateway: Gateway, tmp_path: Path
) -> None:
    calls: Final = _calls(12, ("chat", "messages", "responses"), lambda index: index % 2 == 0)
    seed_calls: Final = calls[:4]
    blocked_calls: Final = calls[4:]
    release_sink: Final = threading.Event()
    first_batch_arrived: Final = threading.Event()
    sink_lock: Final = threading.Lock()
    sink_state: Final[dict[str, int]] = {"in_flight": 0, "completed": 0}  # mutable-ok: tracks active/finished sink calls

    def slow_sink(_: Request) -> Reply:
        with sink_lock:
            sink_state["in_flight"] += 1
        try:
            first_batch_arrived.set()
            assert release_sink.wait(timeout=60), "Slow sink barrier was never released"
            return Reply()
        finally:
            with sink_lock:
                sink_state["in_flight"] -= 1
                sink_state["completed"] += 1

    with wire_server(_recovering_upstream) as upstream, wire_server(slow_sink) as sink:
        config_path: Final = _chaos_config(upstream, tmp_path, with_generic_api=True)
        with owned_proxy_process(
            gateway,
            tmp_path,
            {"GENERIC_LOGGER_ENDPOINT": sink.url},
            config=config_path,
            workers=2,
            client_timeout=60,
        ) as owned:
            base_url: Final = str(owned.gateway.client.base_url)
            key: Final = owned.gateway.key
            try:
                seed_served: Final = await _burst(base_url, key, _CONFIG_MODEL, seed_calls)
                assert len(seed_served) == 4
                for item in seed_served:
                    _assert_recovered_ok(item)

                await asyncio.to_thread(eventually, first_batch_arrived.is_set, lambda flag: flag, 20)
                with sink_lock:
                    assert sink_state["in_flight"] > 0, sink_state
                assert not release_sink.is_set()

                blocked_served: Final = await _burst(base_url, key, _CONFIG_MODEL, blocked_calls)
                assert len(blocked_served) == 8
                for item in blocked_served:
                    _assert_recovered_ok(item)
                served: Final = (*seed_served, *blocked_served)
            finally:
                release_sink.set()

            await asyncio.to_thread(
                eventually,
                lambda: sink_state["in_flight"],
                lambda active: active == 0,
                30,
            )
            expected_call_ids: Final = {item.headers["x-litellm-call-id"] for item in served}
            batches: Final[list[Request]] = []  # mutable-ok: accumulates drained sink requests
            await asyncio.to_thread(
                eventually,
                lambda: tuple(
                    ev
                    for ev in _drain_sink_events(sink, batches)
                    if ev.get("litellm_call_id") in expected_call_ids
                ),
                lambda vals: {str(ev["litellm_call_id"]) for ev in vals} == expected_call_ids,
                30,
            )
            sentinel_calls: Final = _calls(4, ("chat", "messages"), lambda index: index % 2 == 0)
            sentinel_served: Final = await _burst(base_url, key, _CONFIG_MODEL, sentinel_calls)
            for item in sentinel_served:
                _assert_recovered_ok(item)
            sentinel_ids: Final = {item.headers["x-litellm-call-id"] for item in sentinel_served}
            await asyncio.to_thread(
                eventually,
                lambda: {
                    str(ev["litellm_call_id"])
                    for ev in _drain_sink_events(sink, batches)
                    if ev.get("litellm_call_id") in sentinel_ids
                },
                lambda ids: ids == sentinel_ids,
                30,
            )
            await asyncio.to_thread(
                eventually,
                lambda: sink_state["in_flight"],
                lambda active: active == 0,
                30,
            )
            post_drain_events: Final = tuple(
                ev
                for ev in _drain_sink_events(sink, batches)
                if ev.get("litellm_call_id") in expected_call_ids
            )
            delivered_ids: Final = [str(ev["litellm_call_id"]) for ev in post_drain_events]
            assert len(delivered_ids) == len(expected_call_ids) == 12, delivered_ids
            for ev in post_drain_events:
                recovered: Final = ev.get("recovered_provider_errors")
                assert isinstance(recovered, list) and len(recovered) == 1, ev
                assert recovered[0]["trigger"] == "thought_signature_placeholder"


@pytest.mark.timeout(180)
async def test_worker_sigkill_mid_burst_keeps_serving_recovered_4xx_and_recovers_second_worker(
    gateway: Gateway, tmp_path: Path
) -> None:
    calls: Final = _calls(20, ("chat", "messages", "responses"), lambda _: False)
    release: Final = threading.Event()
    held_markers: Final[SimpleQueue[str]] = SimpleQueue()

    def held_upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            held_markers.put(_marker_of(request))
            assert release.wait(timeout=60), "The burst was never released"
        return _recovering_upstream(request)

    with wire_server(held_upstream) as wire:
        config_path: Final = _chaos_config(wire, tmp_path, with_generic_api=False)
        with owned_proxy_process(gateway, tmp_path, {}, config=config_path, workers=2, client_timeout=60) as owned:
            candidate: Final = owned.gateway
            workers: Final = eventually(
                lambda: tuple(int(pid) for pid in _STARTED_WORKER.findall(owned.log.read_text())),
                lambda pids: len(pids) == 2,
                seconds=30,
            )
            try:
                burst: Final = asyncio.create_task(
                    _burst(
                        str(candidate.client.base_url),
                        candidate.key,
                        _CONFIG_MODEL,
                        calls,
                        tolerate_transport_errors=True,
                    )
                )
                await asyncio.to_thread(eventually, held_markers.qsize, lambda size: size == 20, 60)
                held_by: Final = MappingProxyType({pid: _open_upstream_connections(pid, wire.url) for pid in workers})
                assert sum(held_by.values()) == 20, held_by
                victim_pid, survivor_pid = sorted(workers, key=held_by.__getitem__)
                assert held_by[victim_pid] > 0 and held_by[survivor_pid] > 0, held_by
                with owned.replacing_worker(victim_pid) as kill:
                    kill.freeze()
                    await asyncio.to_thread(kill)
                    release.set()
                    served: Final = await burst
                    assert held_by[survivor_pid] >= 10, held_by
                    assert len(served) == held_by[survivor_pid] < 20, (held_by, len(served))
                    for item in served:
                        _assert_recovered_ok(item)
            finally:
                release.set()

            follow_up: Final = _Call(endpoint="messages", stream=False, marker=uuid.uuid4().hex)
            (answered,) = await _burst(str(candidate.client.base_url), candidate.key, _CONFIG_MODEL, (follow_up,))
            _assert_recovered_ok(answered)
