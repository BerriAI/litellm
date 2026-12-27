"""Chaos integration tests for recovered 4xx reporting under sink outages and worker kills."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment, held
from integration._support.process import graceful_stop_seconds, owned_proxy, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from integration.observability._recovered_4xx_support import (
    AZURE_AI_DROP_MODEL,
    OPENAI_DROP_MODEL,
    ProbeCollector,
    Recovered4xxUpstream,
    write_recovered_4xx_config,
)

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 300)

RecordProperty = Callable[[str, object], None]


@dataclass(frozen=True)
class _ChaosCall:
    endpoint: str
    model: str
    stream: bool
    marker: str


@dataclass(frozen=True)
class _ChaosOutcome:
    call: _ChaosCall
    status: int | None
    recovered_header: str | None
    call_id: str | None
    error: str | None


class _FaultySink:
    """Thread-safe sink that can hold (stall), fail with 503, or answer 200."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.mode = "ok"
        self.release = threading.Event()
        self._held_count = 0
        self._active_held = 0
        self._failed_count = 0

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode
        if mode == "hold":
            self.release.clear()
        else:
            self.release.set()

    def stalled_count(self) -> int:
        with self._lock:
            return self._held_count

    def active_held_count(self) -> int:
        with self._lock:
            return self._active_held

    def failed_count(self) -> int:
        with self._lock:
            return self._failed_count

    def __call__(self, request: Request) -> Reply:
        try:
            payload = json.loads(request.body)
        except Exception:
            payload = None
        if isinstance(payload, dict) and payload.get("event") == "pre_call":
            return Reply(status=200)
        with self._lock:
            mode = self.mode
        if mode == "hold":
            with self._lock:
                self._held_count += 1
                self._active_held += 1
            try:
                self.release.wait(timeout=15.0)
            finally:
                with self._lock:
                    self._active_held -= 1
            with self._lock:
                mode = self.mode
        if mode == "fail":
            with self._lock:
                self._failed_count += 1
            return Reply(status=503, body=b'{"error":"sink unavailable"}')
        return Reply(status=200)


def _send_chaos_call(proxy: Gateway, call: _ChaosCall) -> _ChaosOutcome:
    base_url: Final = str(proxy.client.base_url).rstrip("/")
    headers: Final[dict[str, str]] = {"Authorization": f"Bearer {proxy.key}"}
    try:
        with httpx.Client(base_url=base_url, headers=headers, timeout=60.0, trust_env=False) as client:
            if call.endpoint == "/v1/chat/completions":
                body: dict[str, object] = {
                    "model": call.model,
                    "messages": [{"role": "user", "content": call.marker}],
                    "seed": 42,
                    "stream": call.stream,
                }
                response = client.post("/v1/chat/completions", json=body)
            elif call.endpoint == "/v1/messages":
                body = {
                    "model": call.model,
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": call.marker}],
                    "seed": 42,
                    "stream": call.stream,
                }
                response = client.post(
                    "/v1/messages",
                    json=body,
                    headers={"anthropic-version": "2023-06-01"},
                )
            else:
                body = {
                    "model": call.model,
                    "input": call.marker,
                    "seed": 42,
                    "stream": call.stream,
                }
                response = client.post("/v1/responses", json=body)
    except httpx.HTTPError as exc:
        return _ChaosOutcome(call, None, None, None, repr(exc))
    return _ChaosOutcome(
        call=call,
        status=response.status_code,
        recovered_header=response.headers.get("x-litellm-recovered-provider-errors"),
        call_id=response.headers.get("x-litellm-call-id"),
        error=None if response.status_code == 200 else response.text,
    )


def _build_burst(rounds: int) -> tuple[_ChaosCall, ...]:
    shapes: Final = (
        ("/v1/chat/completions", OPENAI_DROP_MODEL, False),
        ("/v1/chat/completions", OPENAI_DROP_MODEL, True),
        ("/v1/chat/completions", AZURE_AI_DROP_MODEL, False),
        ("/v1/chat/completions", AZURE_AI_DROP_MODEL, True),
        ("/v1/messages", AZURE_AI_DROP_MODEL, False),
        ("/v1/responses", AZURE_AI_DROP_MODEL, False),
    )
    return tuple(
        _ChaosCall(endpoint, model, stream, f"c1-burst-{idx}-{uuid.uuid4().hex}")
        for idx in range(rounds)
        for endpoint, model, stream in shapes
    )


def test_sink_stalling_and_503_mid_burst_recovers_without_deadlock_or_duplicates(
    tmp_path: Path,
    record_property: RecordProperty,
) -> None:
    upstream: Final = Recovered4xxUpstream()
    probe_fault: Final = _FaultySink()
    generic_fault: Final = _FaultySink()
    with (
        wire_server(upstream) as provider,
        wire_server(probe_fault) as probe_sink,
        wire_server(generic_fault) as generic_sink,
        gateway_from_environment() as rig,
    ):
        config: Final = write_recovered_4xx_config(tmp_path / "chaos-sink.yaml", provider.url)
        with owned_proxy(
            rig,
            tmp_path,
            {
                "RECOVERED_4XX_PROBE_URL": probe_sink.url,
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "STORE_MODEL_IN_DB": "False",
            },
            config=config,
            workers=2,
        ) as proxy:
            collector: Final = ProbeCollector(probe_sink)
            wave_one: Final = _build_burst(2)
            wave_two: Final = _build_burst(2)
            calls: Final = wave_one + wave_two
            probe_fault.set_mode("hold")
            generic_fault.set_mode("fail")
            try:
                with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                    futures_one: Final = tuple(pool.submit(_send_chaos_call, proxy, call) for call in wave_one)
                    eventually(probe_fault.active_held_count, lambda count: count >= 1, seconds=60)
                    liveliness_while_stalled: Final = proxy.client.get("/health/liveliness").status_code
                    assert probe_fault.active_held_count() >= 1, probe_fault.active_held_count()
                    probe_fault.set_mode("fail")
                    eventually(generic_fault.failed_count, lambda count: count >= 1, seconds=60)
                    futures_two: Final = tuple(pool.submit(_send_chaos_call, proxy, call) for call in wave_two)
                    eventually(probe_fault.failed_count, lambda count: count >= 1, seconds=60)
                    probe_fault.set_mode("ok")
                    generic_fault.set_mode("ok")
                    outcomes: Final = tuple(
                        future.result(timeout=180) for future in futures_one + futures_two
                    )
            finally:
                probe_fault.set_mode("ok")
                generic_fault.set_mode("ok")

            assert probe_fault.stalled_count() >= 1, probe_fault.stalled_count()
            assert probe_fault.failed_count() >= 1, probe_fault.failed_count()
            assert generic_fault.failed_count() >= 1, generic_fault.failed_count()
            assert liveliness_while_stalled == 200, liveliness_while_stalled
            failed: Final = [item for item in outcomes if item.status != 200]
            assert failed == [], failed
            missing_header: Final = [
                item
                for item in outcomes
                if item.call.endpoint == "/v1/chat/completions" and item.recovered_header != "1"
            ]
            assert missing_header == [], missing_header

            post_calls: Final = (
                _ChaosCall("/v1/chat/completions", OPENAI_DROP_MODEL, False, f"c1-post-openai-{uuid.uuid4().hex}"),
                _ChaosCall("/v1/chat/completions", AZURE_AI_DROP_MODEL, True, f"c1-post-azure-{uuid.uuid4().hex}"),
            )
            for post_call in post_calls:
                post_outcome = _send_chaos_call(proxy, post_call)
                assert post_outcome.status == 200, post_outcome
                assert post_outcome.recovered_header == "1", post_outcome
                assert post_outcome.call_id is not None
                event = collector.wait_for_event(post_outcome.call_id, "async_success")
                recs = event["standard_recovered"]
                assert isinstance(recs, list) and len(recs) == 1, recs
                successes = [
                    ev for ev in collector.for_call(post_outcome.call_id) if ev.get("event") == "async_success"
                ]
                assert len(successes) == 1, successes

            all_events: Final = collector.all_events()
            for outcome in outcomes:
                if outcome.call_id is not None:
                    success_count = sum(
                        1
                        for ev in all_events
                        if ev.get("litellm_call_id") == outcome.call_id and ev.get("event") == "async_success"
                    )
                    assert success_count <= 1, f"duplicate async_success for {outcome.call_id}: {success_count}"

            record_property("burst_size", len(calls))


def test_worker_killed_mid_burst_keeps_serving_recovered_422_and_respawns(
    tmp_path: Path,
    record_property: RecordProperty,
) -> None:
    upstream: Final = Recovered4xxUpstream()
    with (
        wire_server(upstream) as provider,
        wire_server(lambda request: Reply()) as probe_sink,
        wire_server(lambda request: Reply()) as generic_sink,
        gateway_from_environment() as rig,
    ):
        config: Final = write_recovered_4xx_config(tmp_path / "chaos-kill.yaml", provider.url)
        with owned_proxy_process(
            rig,
            tmp_path,
            {
                "RECOVERED_4XX_PROBE_URL": probe_sink.url,
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "STORE_MODEL_IN_DB": "False",
            },
            config=config,
            workers=2,
        ) as owned:
            proxy: Final = owned.gateway
            collector: Final = ProbeCollector(probe_sink)
            victim: Final = min(eventually(owned.worker_pids, lambda found: len(found) == 2, seconds=60))
            upstream.hold_requests("c2-hold-")
            calls: Final = tuple(
                _ChaosCall(
                    "/v1/chat/completions",
                    OPENAI_DROP_MODEL if idx % 2 == 0 else AZURE_AI_DROP_MODEL,
                    False,
                    f"{'c2-hold' if idx < 10 else 'c2-kill'}-{idx}-{uuid.uuid4().hex}",
                )
                for idx in range(20)
            )
            try:
                with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                    futures: Final = tuple(pool.submit(_send_chaos_call, proxy, call) for call in calls)
                    eventually(upstream.held_count, lambda count: count >= 2, seconds=60)
                    with owned.replacing_worker(victim) as kill:
                        kill()
                        upstream.release_held()
                        survived: Final = eventually(
                            lambda: _send_chaos_call(
                                proxy,
                                _ChaosCall(
                                    "/v1/chat/completions",
                                    OPENAI_DROP_MODEL,
                                    False,
                                    f"c2-survived-{uuid.uuid4().hex}",
                                ),
                            ),
                            lambda outcome: outcome.status == 200 and outcome.recovered_header == "1",
                            seconds=30,
                        )
                    outcomes: Final = tuple(future.result(timeout=180) for future in futures)
            finally:
                upstream.release_held()
            assert upstream.held_count() >= 2, upstream.held_count()

            assert survived.status == 200 and survived.recovered_header == "1", survived
            assert survived.call_id is not None
            survived_event: Final = collector.wait_for_event(survived.call_id, "async_success")
            assert isinstance(survived_event["standard_recovered"], list)
            assert len(survived_event["standard_recovered"]) == 1

            respawned_openai: Final = _send_chaos_call(
                proxy,
                _ChaosCall("/v1/chat/completions", OPENAI_DROP_MODEL, False, f"c2-respawn-openai-{uuid.uuid4().hex}"),
            )
            respawned_azure: Final = _send_chaos_call(
                proxy,
                _ChaosCall("/v1/chat/completions", AZURE_AI_DROP_MODEL, False, f"c2-respawn-azure-{uuid.uuid4().hex}"),
            )
            for post_outcome in (respawned_openai, respawned_azure):
                assert post_outcome.status == 200 and post_outcome.recovered_header == "1", post_outcome
                assert post_outcome.call_id is not None
                ev = collector.wait_for_event(post_outcome.call_id, "async_success")
                recs = ev["standard_recovered"]
                assert isinstance(recs, list) and len(recs) == 1, recs

            completed: Final = tuple(item for item in outcomes if item.status is not None)
            bad_completed: Final = [
                item for item in completed if item.status != 200 or item.recovered_header != "1"
            ]
            assert bad_completed == [], bad_completed

            held(
                lambda: [
                    sum(
                        1
                        for ev in collector.all_events()
                        if ev.get("litellm_call_id") == item.call_id and ev.get("event") == "async_success"
                    )
                    for item in completed
                    if item.call_id is not None
                ],
                lambda counts: all(count <= 1 for count in counts),
                holding=2,
                seconds=15,
            )
            record_property("killed_worker_pid", victim)
            record_property("completed_burst_calls", len(completed))
