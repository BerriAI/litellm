import json
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final

import httpx
import pytest
from integration._support.client import Gateway, eventually
from integration._support.wire import Reply, Request, Wire, wire_server

CARD: Final = "4111-1111-1111-1111"
CHUNK_BYTES: Final = 1000
CHUNK_LIMIT: Final = 8
HOLD_SECONDS: Final = 10.0


@dataclass(slots=True)
class _Meeting:
    """Holds every call until `expected` of them are inside at once, and records the most it ever held.

    The first call that waits out `hold_seconds` alone lets every later call through, so a proxy that sends
    the calls one at a time fails on the recorded peak after one hold instead of one hold per call."""

    expected: int
    hold_seconds: float = HOLD_SECONDS
    inside: int = 0
    peak: int = 0
    met: bool = False
    abandoned: bool = False
    changed: threading.Condition = field(default_factory=threading.Condition)

    def join(self) -> None:
        with self.changed:
            self.inside += 1
            self.peak = max(self.peak, self.inside)
            if self.inside >= self.expected:
                self.met = True
                self.changed.notify_all()
            if not self.changed.wait_for(lambda: self.met or self.abandoned, timeout=self.hold_seconds):
                self.abandoned = True
                self.changed.notify_all()
            self.inside -= 1


def _card_findings(text: str) -> list[dict[str, str | int | float]]:
    start: Final = text.find(CARD)
    if start < 0:
        return []
    return [{"entity_type": "CREDIT_CARD", "start": start, "end": start + len(CARD), "score": 0.95}]


def _analyzer(meeting: _Meeting | None) -> Callable[[Request], Reply]:
    def analyze(request: Request) -> Reply:
        assert request.target == "/analyze", request.target
        if meeting is not None:
            meeting.join()
        return Reply(body=json.dumps(_card_findings(json.loads(request.body)["text"])).encode())

    return analyze


def _anonymizer(meeting: _Meeting | None) -> Callable[[Request], Reply]:
    def anonymize(request: Request) -> Reply:
        assert request.target == "/anonymize", request.target
        if meeting is not None:
            meeting.join()
        text: Final = json.loads(request.body)["text"]
        return Reply(body=json.dumps({"text": text.replace(CARD, "<CREDIT_CARD>"), "items": []}).encode())

    return anonymize


def _dropping_each_text_once(respond: Callable[[Request], Reply]) -> Callable[[Request], Reply]:
    """Drops the connection without answering the first time a text arrives, and answers it after that."""
    seen: Final[set[str]] = set()
    lock: Final = threading.Lock()

    def respond_or_drop(request: Request) -> Reply:
        text: Final = json.loads(request.body)["text"]
        with lock:
            first: Final = text not in seen
            seen.add(text)
        return Reply(drop_connection=True) if first else respond(request)

    return respond_or_drop


@contextmanager
def _presidio(
    gateway: Gateway,
    *,
    analyze_meeting: _Meeting | None = None,
    anonymize_meeting: _Meeting | None = None,
    chunk_size_bytes: int | None = None,
    mode: str = "pre_call",
    scope: str | None = None,
    drop_each_text_once: bool = False,
    concurrent: bool = True,
) -> Iterator[tuple[str, Wire, Wire]]:
    name: Final = f"presidio-{uuid.uuid4().hex}"
    wrap: Final = _dropping_each_text_once if drop_each_text_once else (lambda respond: respond)
    with (
        wire_server(wrap(_analyzer(analyze_meeting)), keep_alive=drop_each_text_once) as analyzer,
        wire_server(wrap(_anonymizer(anonymize_meeting)), keep_alive=drop_each_text_once) as anonymizer,
    ):
        created: Final = gateway.request(
            "POST",
            "/guardrails",
            {
                "guardrail": {
                    "guardrail_name": name,
                    "litellm_params": {
                        "guardrail": "presidio",
                        "mode": mode,
                        "default_on": False,
                        "presidio_analyzer_api_base": analyzer.url,
                        "presidio_anonymizer_api_base": anonymizer.url,
                        "pii_entities_config": {"CREDIT_CARD": "MASK"},
                        **({"presidio_concurrent_calls": True} if concurrent else {}),
                        **({} if scope is None else {"presidio_filter_scope": scope}),
                        **({} if chunk_size_bytes is None else {"presidio_analyze_chunk_size_bytes": chunk_size_bytes}),
                    },
                }
            },
        )
        assert created.status_code == 200, created.text
        try:
            yield name, analyzer, anonymizer
        finally:
            deleted: Final = gateway.request("DELETE", f"/guardrails/{created.json()['guardrail_id']}")
            assert deleted.status_code == 200, deleted.text


def _chat(gateway: Gateway, model: str, guardrail: str, *texts: str) -> httpx.Response:
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "guardrails": [guardrail],
            "messages": [{"role": "user", "content": text} for text in texts],
        },
    )


def _forwarded_user_texts(gateway: Gateway) -> list[list[str]]:
    with httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream:
        observed: Final = upstream.get("/__observations").json()["requests"]
    return [[message["content"] for message in request["body"]["messages"]] for request in observed]


def test_concurrent_requests_reach_the_analyzer_together(gateway: Gateway) -> None:
    callers: Final = 3 * gateway.workers
    meeting: Final = _Meeting(expected=callers)
    with (
        _presidio(gateway, analyze_meeting=meeting) as (guardrail, analyzer, _),
        gateway.scenario() as scenario,
        ThreadPoolExecutor(max_workers=callers) as pool,
    ):
        model: Final = scenario.model()
        texts: Final = tuple(f"{uuid.uuid4().hex} caller {index}" for index in range(callers))
        responses: Final = tuple(pool.map(lambda text: _chat(gateway, model, guardrail, text), texts))
        assert tuple(response.status_code for response in responses) == (200,) * callers, tuple(
            response.text for response in responses
        )
        scanned: Final = tuple(json.loads(request.body)["text"] for request in analyzer.drain())
        assert tuple(scanned.count(text) for text in texts) == (1,) * len(texts), scanned
        assert meeting.peak == callers, (
            f"the analyzer held {meeting.peak} of {callers} concurrent requests at once "
            f"on a proxy with {gateway.workers} worker(s)"
        )


def test_concurrent_requests_reach_the_analyzer_one_at_a_time_per_worker_without_presidio_concurrent_calls(
    gateway: Gateway,
) -> None:
    callers: Final = 3 * gateway.workers
    meeting: Final = _Meeting(expected=callers, hold_seconds=1.0)
    with (
        _presidio(gateway, analyze_meeting=meeting, concurrent=False) as (guardrail, analyzer, _),
        gateway.scenario() as scenario,
        ThreadPoolExecutor(max_workers=callers) as pool,
    ):
        model: Final = scenario.model()
        marks: Final = tuple(uuid.uuid4().hex for _ in range(callers))
        responses: Final = tuple(pool.map(lambda mark: _chat(gateway, model, guardrail, f"{mark} card {CARD}"), marks))
        assert tuple(response.status_code for response in responses) == (200,) * callers, tuple(
            response.text for response in responses
        )
        scanned: Final = tuple(json.loads(request.body)["text"] for request in analyzer.drain())
        assert all(f"{mark} card {CARD}" in scanned for mark in marks), scanned
        assert meeting.peak <= gateway.workers, (
            f"the analyzer held {meeting.peak} of {callers} concurrent requests at once "
            f"on a proxy with {gateway.workers} worker(s)"
        )
        assert sorted(_forwarded_user_texts(gateway)) == sorted([f"{mark} card <CREDIT_CARD>"] for mark in marks)


def test_concurrent_requests_reach_the_anonymizer_together(gateway: Gateway) -> None:
    callers: Final = 3 * gateway.workers
    meeting: Final = _Meeting(expected=callers)
    with (
        _presidio(gateway, anonymize_meeting=meeting) as (guardrail, _, anonymizer),
        gateway.scenario() as scenario,
        ThreadPoolExecutor(max_workers=callers) as pool,
    ):
        model: Final = scenario.model()
        marks: Final = tuple(uuid.uuid4().hex for _ in range(callers))
        responses: Final = tuple(pool.map(lambda mark: _chat(gateway, model, guardrail, f"{mark} card {CARD}"), marks))
        assert tuple(response.status_code for response in responses) == (200,) * callers, tuple(
            response.text for response in responses
        )
        assert len(anonymizer.drain()) == callers
        assert meeting.peak == callers, (
            f"the anonymizer held {meeting.peak} of {callers} concurrent requests at once "
            f"on a proxy with {gateway.workers} worker(s)"
        )
        assert sorted(_forwarded_user_texts(gateway)) == sorted([f"{mark} card <CREDIT_CARD>"] for mark in marks)


def test_the_chunks_of_an_oversized_message_reach_the_analyzer_together_up_to_the_chunk_limit(
    gateway: Gateway,
) -> None:
    meeting: Final = _Meeting(expected=CHUNK_LIMIT)
    with (
        _presidio(gateway, analyze_meeting=meeting, chunk_size_bytes=CHUNK_BYTES) as (guardrail, analyzer, _),
        gateway.scenario() as scenario,
    ):
        text: Final = f"{uuid.uuid4().hex} " + "a" * (6 * CHUNK_BYTES)
        response: Final = _chat(gateway, scenario.model(), guardrail, text)
        assert response.status_code == 200, response.text
        chunks: Final = tuple(json.loads(request.body)["text"] for request in analyzer.drain())
        assert len(chunks) > CHUNK_LIMIT, len(chunks)
        assert all(len(chunk) <= CHUNK_BYTES for chunk in chunks), max(map(len, chunks))
        assert meeting.peak == CHUNK_LIMIT, (
            f"the analyzer held {meeting.peak} of the message's {len(chunks)} chunks at once, "
            f"the limit is {CHUNK_LIMIT}"
        )
        assert _forwarded_user_texts(gateway) == [[text]]


@pytest.mark.parametrize(("mode", "scope"), [("during_call", None), ("post_call", "output")])
def test_concurrent_requests_reach_the_analyzer_together_in_during_call_and_post_call_mode(
    gateway: Gateway, mode: str, scope: str | None
) -> None:
    callers: Final = 3 * gateway.workers
    meeting: Final = _Meeting(expected=callers)
    with (
        _presidio(gateway, analyze_meeting=meeting, mode=mode, scope=scope) as (guardrail, analyzer, _),
        gateway.scenario() as scenario,
        ThreadPoolExecutor(max_workers=callers) as pool,
    ):
        model: Final = scenario.model()
        texts: Final = tuple(f"{uuid.uuid4().hex} caller {index}" for index in range(callers))
        responses: Final = tuple(pool.map(lambda text: _chat(gateway, model, guardrail, text), texts))
        assert tuple(response.status_code for response in responses) == (200,) * callers, tuple(
            response.text for response in responses
        )
        assert len(analyzer.drain()) >= callers
        assert meeting.peak == callers, (
            f"the analyzer held {meeting.peak} of {callers} concurrent {mode} requests at once "
            f"on a proxy with {gateway.workers} worker(s)"
        )
        assert sorted(_forwarded_user_texts(gateway)) == sorted([text] for text in texts)


def test_the_messages_of_one_logging_only_request_reach_the_analyzer_together(gateway: Gateway) -> None:
    texts: Final = tuple(f"{uuid.uuid4().hex} message {index}" for index in range(4))
    meeting: Final = _Meeting(expected=len(texts))
    with (
        _presidio(gateway, analyze_meeting=meeting, mode="logging_only") as (guardrail, analyzer, _),
        gateway.scenario() as scenario,
    ):
        response: Final = _chat(gateway, scenario.model(), guardrail, *texts)
        assert response.status_code == 200, response.text
        eventually(
            lambda: (analyzer.received.qsize() >= len(texts), meeting.inside),
            lambda state: state == (True, 0),
            seconds=3 * HOLD_SECONDS,
        )
        scanned: Final = tuple(json.loads(request.body)["text"] for request in analyzer.drain())
        assert tuple(scanned.count(text) for text in texts) == (1,) * len(texts), scanned
        assert meeting.peak == len(texts), (
            f"the analyzer held {meeting.peak} of the request's {len(texts)} messages at once"
        )
        assert _forwarded_user_texts(gateway) == [list(texts)]


def test_a_scan_presidio_drops_without_answering_is_sent_once_more_and_the_request_goes_through(
    gateway: Gateway,
) -> None:
    with (
        _presidio(gateway, drop_each_text_once=True) as (guardrail, analyzer, anonymizer),
        gateway.scenario() as scenario,
    ):
        mark: Final = uuid.uuid4().hex
        response: Final = _chat(gateway, scenario.model(), guardrail, f"{mark} card {CARD}")
        assert response.status_code == 200, response.text
        analyzed: Final = Counter(json.loads(request.body)["text"] for request in analyzer.drain())
        anonymized: Final = Counter(json.loads(request.body)["text"] for request in anonymizer.drain())
        assert f"{mark} card {CARD}" in analyzed and f"{mark} card {CARD}" in anonymized, (analyzed, anonymized)
        assert set(analyzed.values()) | set(anonymized.values()) == {2}, (
            f"each text should reach Presidio twice, dropped once and sent again: {analyzed} {anonymized}"
        )
        assert _forwarded_user_texts(gateway) == [[f"{mark} card <CREDIT_CARD>"]]
