from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

import httpx2 as httpx
import psutil
import pytest
from integration._support.anthropic_sse import message_json, message_stream
from integration._support.client import Gateway, eventually, object_value, string_value
from integration._support.openai_wire import answering_model_discovery, responses_reply
from integration._support.process import WorkerHealthcheck, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

_JSON: Final = TypeAdapter(dict[str, JsonValue])
_STARTED_WORKER: Final = re.compile(r"Started server process \[(\d+)\]")
_MARKER_RE: Final = re.compile(r"chaos-marker-([0-9a-f]+)")
_ANTHROPIC_MODEL: Final = "claude-sonnet-4-5-20250929"
_OPENAI_MODEL: Final = "gpt-5.4-mini"
_ANTHROPIC_NAME: Final = "chaos-stamp-anthropic"
_OPENAI_NAME: Final = "chaos-stamp-openai"


@dataclass(frozen=True, slots=True)
class _BurstCall:
    key: str
    expected_hash: str
    model: str
    stream: bool
    marker: str


@dataclass(frozen=True, slots=True)
class _ServedCall:
    call: _BurstCall
    response_id: str | None


def _key_hash(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def _config(directory: Path, wire_url: str) -> Path:
    path: Final = directory / f"key-hash-chaos-{uuid.uuid4().hex}.json"
    path.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": _ANTHROPIC_NAME,
                        "litellm_params": {
                            "model": f"anthropic/{_ANTHROPIC_MODEL}",
                            "api_base": f"{wire_url}/anthropic",
                            "api_key": "synthetic-anthropic-key",
                        },
                    },
                    {
                        "model_name": _OPENAI_NAME,
                        "litellm_params": {
                            "model": f"openai/{_OPENAI_MODEL}",
                            "api_base": f"{wire_url}/openai/v1",
                            "api_key": "synthetic-openai-key",
                        },
                    },
                ],
                "litellm_settings": {"overwrite_user_with_key_hash": True},
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "proxy_batch_write_at": 1,
                    "proxy_batch_polling_interval": 1,
                },
            }
        )
    )
    return path


def _open_upstream_connections(pid: int, upstream: str) -> int:
    port: Final = urlsplit(upstream).port
    return sum(
        1
        for connection in psutil.Process(pid).net_connections(kind="tcp")
        if connection.status == psutil.CONN_ESTABLISHED and connection.raddr and connection.raddr.port == port
    )


def _marker_of(request: Request) -> str:
    match: Final = _MARKER_RE.search(request.body.decode(errors="replace"))
    assert match is not None, request.body
    return match.group(1)


def _reply_for(request: Request) -> Reply:
    payload: Final = _JSON.validate_json(request.body)
    stream: Final = bool(payload.get("stream", False))
    marker: Final = _marker_of(request)
    if request.target.endswith("/responses"):
        return responses_reply(f"resp_{marker[:16]}", _OPENAI_MODEL, f"ok-{marker}", stream=stream)
    msg_id: Final = f"msg_{marker[:16]}"
    if stream:
        return Reply(content_type="text/event-stream", chunks=message_stream(msg_id, _ANTHROPIC_MODEL, f"ok-{marker}"))
    return Reply(body=message_json(msg_id, _ANTHROPIC_MODEL, f"ok-{marker}"))


async def _run_burst(
    base_url: str, calls: tuple[_BurstCall, ...], *, tolerate_transport_errors: bool = False
) -> tuple[_ServedCall, ...]:
    async def send_one(call: _BurstCall) -> _ServedCall | None:
        async with httpx.AsyncClient(base_url=base_url, timeout=60, trust_env=False) as client:
            payload: Final[dict[str, JsonValue]] = {
                "model": call.model,
                "max_tokens": 32,
                "stream": call.stream,
                "messages": [{"role": "user", "content": f"chaos-marker-{call.marker}"}],
                "metadata": {"user_id": f"spoofed-{call.marker}"},
            }
            headers: Final = {"Authorization": f"Bearer {call.key}"}
            try:
                if call.stream:
                    async with client.stream("POST", "/v1/messages", json=payload, headers=headers) as response:
                        body: Final = (await response.aread()).decode()
                        assert response.status_code == 200, body
                        assert f"ok-{call.marker}" in body, body
                        return _ServedCall(call=call, response_id=None)
                response = await client.post("/v1/messages", json=payload, headers=headers)
                assert response.status_code == 200, response.text
                parsed: Final = _JSON.validate_json(response.text)
                return _ServedCall(call=call, response_id=string_value(parsed["id"]))
            except httpx.HTTPError:
                if tolerate_transport_errors:
                    return None
                raise

    results: Final = await asyncio.gather(*(send_one(call) for call in calls))
    return tuple(item for item in results if item is not None)


@pytest.mark.timeout(180)
async def test_worker_sigkill_mid_burst_keeps_stamping_key_hash_without_bleed(
    gateway: Gateway, tmp_path: Path
) -> None:
    release: Final = threading.Event()
    held_markers: Final[SimpleQueue[str]] = SimpleQueue()

    def held(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=json.dumps({"object": "list", "data": []}).encode())
        marker: Final = _marker_of(request)
        held_markers.put(marker)
        assert release.wait(timeout=60), "Burst was never released"
        return _reply_for(request)

    with wire_server(answering_model_discovery(held)) as wire:
        cfg: Final = _config(tmp_path, wire.url)
        with owned_proxy_process(
            gateway, tmp_path, {}, config=cfg, workers=2, healthcheck=WorkerHealthcheck.LENIENT
        ) as owned:
            candidate: Final = owned.gateway
            workers: Final = eventually(
                lambda: tuple(int(found.group(1)) for found in _STARTED_WORKER.finditer(owned.log.read_text())),
                lambda pids: len(pids) == 2,
                seconds=30,
            )
            victim_pid, survivor_pid = sorted(workers)
            with candidate.scenario() as scenario:
                vkey_a: Final = scenario.key()
                vkey_b: Final = scenario.key()
                hash_a: Final = _key_hash(vkey_a)
                hash_b: Final = _key_hash(vkey_b)

                calls: Final = tuple(
                    _BurstCall(
                        key=vkey_a if i % 2 == 0 else vkey_b,
                        expected_hash=hash_a if i % 2 == 0 else hash_b,
                        model=_ANTHROPIC_NAME if i % 3 != 0 else _OPENAI_NAME,
                        stream=(i % 4 == 0),
                        marker=uuid.uuid4().hex,
                    )
                    for i in range(24)
                )
                victim_calls: Final = calls[:12]
                survivor_calls: Final = calls[12:]
                by_marker: Final = {call.marker: call for call in calls}

                try:
                    with owned.suspended(survivor_pid):
                        victim_burst: Final = asyncio.create_task(
                            _run_burst(str(candidate.client.base_url), victim_calls, tolerate_transport_errors=True)
                        )
                        await asyncio.to_thread(eventually, held_markers.qsize, lambda size: size == 12, 60)

                    with owned.suspended(victim_pid):
                        survivor_burst: Final = asyncio.create_task(
                            _run_burst(str(candidate.client.base_url), survivor_calls, tolerate_transport_errors=True)
                        )
                        await asyncio.to_thread(eventually, held_markers.qsize, lambda size: size == 24, 60)

                    held_by: Final = MappingProxyType(
                        {pid: _open_upstream_connections(pid, wire.url) for pid in workers}
                    )
                    assert held_by[victim_pid] == 12 and held_by[survivor_pid] == 12, held_by

                    with owned.replacing_worker(victim_pid) as kill:
                        kill.freeze()
                        await asyncio.to_thread(kill)
                        release.set()
                        served_victim, served = await asyncio.gather(victim_burst, survivor_burst)
                        assert len(served_victim) == 0, served_victim
                        assert len(served) == 12, (held_by, len(served))
                finally:
                    release.set()

                (replacement_pid,) = owned.worker_pids() - {survivor_pid}
                assert replacement_pid != victim_pid, (replacement_pid, victim_pid)

                follow_ups: Final = (
                    _BurstCall(
                        key=vkey_a, expected_hash=hash_a, model=_ANTHROPIC_NAME, stream=False, marker=uuid.uuid4().hex
                    ),
                    _BurstCall(
                        key=vkey_b, expected_hash=hash_b, model=_OPENAI_NAME, stream=False, marker=uuid.uuid4().hex
                    ),
                )
                for item in follow_ups:
                    by_marker[item.marker] = item
                with owned.suspended(survivor_pid):
                    served_after: Final = await _run_burst(str(candidate.client.base_url), follow_ups)
                assert len(served_after) == 2

                received: Final = tuple(req for req in wire.drain() if req.method == "POST")
                seen_markers: set[str] = set()
                for request in received:
                    marker = _marker_of(request)
                    call = by_marker[marker]
                    seen_markers.add(marker)
                    outbound = _JSON.validate_json(request.body)
                    if call.model == _ANTHROPIC_NAME:
                        assert object_value(outbound["metadata"])["user_id"] == call.expected_hash, (marker, outbound)
                    else:
                        assert outbound.get("user") == call.expected_hash, (marker, outbound)
                assert seen_markers == set(by_marker.keys())

                completed_ids: Final = tuple(
                    item.response_id for item in (*served, *served_after) if item.response_id is not None
                )
                assert completed_ids, "Expected at least one non-streaming response id"
                for response_id in completed_ids:
                    rows = eventually(
                        lambda rid=response_id: candidate.rows(
                            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
                            (rid,),
                        ),
                        lambda found: len(found) == 1,
                        seconds=30,
                    )
                    assert len(rows) == 1, response_id
