from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import httpx
import pytest
import websockets
from uvicorn.config import LOGGING_CONFIG
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

from tests.integration._support.client import JSON_OBJECT, Gateway, eventually, held
from tests.integration._support.process import owned_proxy_process, owned_upstream, paused
from tests.integration.authorization.test_bearer_scheme_case import (
    ANSWER,
    CHAT_MODEL,
    OFFER,
    _mint,
    _observed,
    _realtime_deployment,
    _webrtc_deployment,
    _ws_base,
)
from tests.integration.cost_calculation.cost_tracking_case import RealtimeResponse, RealtimeTurn

pytestmark: Final = pytest.mark.timeout(300)
Surface: TypeAlias = Literal["chat", "websocket", "webrtc"]
_ACCESS: Final = re.compile(r"chaos-worker=(\d+) .*?[?&]chaos_id=(audit-[a-f0-9]+-\d{2})\b")
_SUCCESS: Final = frozenset({200, 101, 201})
_REFUSAL: Final = frozenset({401, 403})


@dataclass(frozen=True, slots=True)
class Call:
    id: str
    surface: Surface
    scheme: str


@dataclass(frozen=True, slots=True)
class Result:
    call: Call
    status: int


def _worker_log_config(directory: Path) -> Path:
    path: Final = directory / "chaos-logging.json"
    formatters: Final = LOGGING_CONFIG["formatters"]
    path.write_text(
        json.dumps(
            {
                **LOGGING_CONFIG,
                "formatters": {
                    name: {**formatter, "fmt": "chaos-worker=%(process)d " + formatter["fmt"]}
                    for name, formatter in formatters.items()
                },
            }
        )
    )
    return path


def _handled_by(log: Path) -> Mapping[str, int]:
    matches: Final = _ACCESS.findall(log.read_text())
    assert len(matches) == len({call_id for _, call_id in matches}), matches
    return MappingProxyType({call_id: int(pid) for pid, call_id in matches})


async def _send(
    proxy: Gateway,
    client: httpx.AsyncClient,
    call: Call,
    key: str,
    chat: str,
    realtime: str,
    client_secret: str,
    started: asyncio.Event,
) -> Result:
    headers: Final = {"Authorization": f"{call.scheme} {key}", "x-litellm-call-id": call.id}
    started.set()
    try:
        if call.surface == "chat":
            response: Final = await client.post(
                f"/v1/chat/completions?chaos_id={call.id}",
                headers=headers,
                json={"model": chat, "messages": [{"role": "user", "content": call.id}]},
            )
            return Result(call, response.status_code)
        if call.surface == "webrtc":
            answer: Final = await client.post(
                f"/v1/realtime/calls?chaos_id={call.id}",
                content=OFFER + f"a=x-audit-id:{call.id}\r\n",
                headers={
                    **headers,
                    "Authorization": f"{call.scheme} {client_secret}",
                    "Content-Type": "application/sdp",
                },
            )
            assert answer.status_code != 201 or answer.text == ANSWER
            return Result(call, answer.status_code)
        async with websockets.connect(
            f"{_ws_base(proxy)}/v1/realtime?model={realtime}&chaos_id={call.id}",
            additional_headers=headers,
            open_timeout=12,
        ) as socket:
            event: Final = JSON_OBJECT.validate_json(await asyncio.wait_for(socket.recv(), 12))
            if event["type"] == "error":
                return Result(call, 0)
            assert event["type"] == "session.created", event
            await socket.send(f'{{"type":"response.create","event_id":"{call.id}"}}')
            done: Final = JSON_OBJECT.validate_json(await asyncio.wait_for(socket.recv(), 12))
            assert done["type"] == "response.done", done
        return Result(call, 101)
    except InvalidStatus as refused:
        return Result(call, refused.response.status_code)
    except (ConnectionClosed, InvalidMessage, httpx.TransportError, TimeoutError):
        return Result(call, 0)


def test_mixed_bearer_burst_does_not_duplicate_requests_after_a_worker_dies(
    gateway: Gateway, tmp_path: Path, record_property: pytest.RecordProperty
) -> None:
    log_config: Final = _worker_log_config(tmp_path)
    with (
        owned_upstream(tmp_path) as upstream,
        owned_proxy_process(
            gateway, tmp_path, {}, workers=2, client_timeout=25, extra_arguments=("--log_config", str(log_config))
        ) as owned,
    ):
        peer: Final = upstream.process
        assert peer is not None
        original: Final = owned.gateway
        proxy: Final = Gateway(original.client, original.key, upstream.url, original.database_url)
        with proxy.scenario() as scenario:
            chat: Final = scenario.model(model=f"openai/{CHAT_MODEL}", api_base=f"{upstream.url}/v1", num_retries=0)
            usage: Final = RealtimeTurn(
                input_tokens=2,
                output_tokens=1,
                input_text_tokens=2,
                input_audio_tokens=0,
                input_cached_tokens=0,
                output_text_tokens=1,
                output_audio_tokens=0,
            )
            realtime: Final = _realtime_deployment(
                proxy,
                scenario,
                control_url=upstream.url,
                response=RealtimeResponse(
                    content_type="application/x-realtime", events=(usage.render(1, "$UNIQUE_ID"),)
                ),
            )
            webrtc: Final = _webrtc_deployment(proxy, scenario, control_url=upstream.url)
            key: Final = scenario.key()
            client_secret: Final = _mint(proxy, "/v1", webrtc, key)
            surfaces: Final[tuple[Surface, ...]] = ("chat", "websocket", "webrtc")
            schemes: Final = ("Bearer", "BEARER", "bEaReR", "bearer")
            tag: Final = uuid.uuid4().hex
            calls: Final = tuple(
                Call(
                    f"audit-{tag}-{index:02d}",
                    surfaces[index % len(surfaces)],
                    "Bearer" if index >= 18 else schemes[index % len(schemes)],
                )
                for index in range(24)
            )

            async def burst() -> tuple[int, int, tuple[Result, ...]]:
                async with httpx.AsyncClient(
                    base_url=str(proxy.client.base_url), timeout=15, trust_env=False
                ) as client:

                    def start(call: Call) -> tuple[asyncio.Task[Result], asyncio.Event]:
                        event: Final = asyncio.Event()
                        return (
                            asyncio.create_task(
                                _send(proxy, client, call, key, chat, realtime.model, client_secret, event)
                            ),
                            event,
                        )

                    workers: Final = await asyncio.to_thread(
                        eventually, owned.worker_pids, lambda found: len(found) == 2, 30
                    )
                    first: Final = await asyncio.gather(*(start(call)[0] for call in calls[1:12]))
                    last_before_kill: Final = await start(calls[0])[0]
                    assert last_before_kill.status == 200, last_before_kill
                    killed: Final = _handled_by(owned.log)[calls[0].id]
                    (surviving,) = workers - {killed}
                    with owned.replacing_worker(killed) as kill:
                        with paused(peer):
                            middle: Final = tuple(map(start, calls[12:18]))
                            await asyncio.gather(*(event.wait() for _, event in middle))
                            assert any(not task.done() for task, _ in middle)
                            await asyncio.to_thread(kill)
                    during: Final = await asyncio.gather(*(task for task, _ in middle))
                    last: Final = await asyncio.gather(*(start(call)[0] for call in calls[18:]))
                    return killed, surviving, (last_before_kill, *first, *during, *last)

            killed, surviving, results = asyncio.run(burst())
            assert Counter(result.call.id for result in results) == Counter(call.id for call in calls)
            assert tuple(result.status for result in results[18:]) == (200, 101, 201) * 2, results
            observations: Final = _observed(proxy)
            counts: Final = {call.id: sum(call.id in str(record["body"]) for record in observations) for call in calls}
            assert all(count <= 1 for count in counts.values()), counts
            accepted: Final = frozenset(result.call.id for result in results if result.status in _SUCCESS)
            refused: Final = frozenset(result.call.id for result in results if result.status in _REFUSAL)
            assert all(counts[call_id] == 1 for call_id in accepted), (accepted, counts)
            assert all(counts[call_id] == 0 for call_id in refused), (refused, counts)
            handled_by: Final = _handled_by(owned.log)
            assert accepted <= handled_by.keys(), (accepted - handled_by.keys(), owned.log)
            billable: Final = frozenset(result.call.id for result in results if result.status in {200, 101})
            assert any(handled_by[call_id] == surviving for call_id in billable), (surviving, handled_by)
            durable: Final = frozenset(call_id for call_id in billable if handled_by[call_id] != killed)
            rows: Final = held(
                lambda: proxy.rows(
                    'SELECT litellm_call_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id LIKE %s AND status = %s',
                    (f"audit-{tag}-%", "success"),
                ),
                lambda found: durable <= {row["litellm_call_id"] for row in found},
                seconds=45,
                holding=2,
            )
            billed: Final = Counter(row["litellm_call_id"] for row in rows)
            record_property("killed_worker_pid", killed)
            record_property("surviving_worker_pid", surviving)
            record_property(
                "burst_results",
                json.dumps(
                    [
                        (
                            result.call.id,
                            result.call.surface,
                            result.call.scheme,
                            result.status,
                            handled_by.get(result.call.id),
                            counts[result.call.id],
                            billed[result.call.id],
                        )
                        for result in results
                    ]
                ),
            )
            assert all(count == 1 for count in billed.values()), billed
            assert not billed.keys() & refused, billed
            assert not billed.keys() & {call.id for call in calls if call.surface == "webrtc"}, billed
            assert tuple(result.status for result in results[:12]) == (200, 101, 201) * 4, results[:12]
            assert not refused, refused
