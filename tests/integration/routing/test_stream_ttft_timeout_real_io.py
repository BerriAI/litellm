import itertools
import json
import queue
import select
import threading
import time
from collections.abc import Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from integration._support.timing import assert_cut_short, assert_enforced_within
from litellm.types.utils import ModelResponseStream
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service
from tests.unit.test_router.core.streaming_helpers import request_logging


class _AttemptLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[tuple[object, object, object], ...] = ()
        self.failures: tuple[tuple[object, str], ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.successes = (
            *self.successes,
            (payload.get("model_id"), payload.get("prompt_tokens"), payload.get("completion_tokens")),
        )

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.failures = (*self.failures, (payload.get("model_id"), type(kwargs.get("exception")).__name__))


class _SyncAttemptLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[object, ...] = ()
        self.failures: tuple[tuple[object, str], ...] = ()
        self.served: Final = threading.Event()

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.successes = (*self.successes, payload.get("model_id"))
        self.served.set()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.failures = (*self.failures, (payload.get("model_id"), type(kwargs.get("exception")).__name__))


def _messages_answer(text: str, input_tokens: int) -> tuple[tuple[str, Mapping[str, object]], ...]:
    events: Final = (
        (
            "message_start",
            {
                "message": {
                    "id": f"msg-{text}",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "usage": {"input_tokens": input_tokens, "output_tokens": 1},
                }
            },
        ),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}}),
        ("message_stop", {}),
    )
    return tuple((kind, {"type": kind, **fields}) for kind, fields in events)


def _deployment(name: str, api_base: str, deadline: Mapping[str, float]) -> Mapping[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": f"anthropic/ttft-{name}", "api_key": "fake", "api_base": api_base, **deadline},
        "model_info": {"id": f"ttft-{name}", "supported_endpoints": ["/v1/messages"]},
    }


@pytest.mark.asyncio
async def test_a_messages_stream_cut_at_its_first_output_deadline_after_message_start_logs_only_the_fallback_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    attempt_log: Final = _AttemptLog()
    monkeypatch.setattr(litellm, "_async_success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "_async_failure_callback", [attempt_log])
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_messages_answer("primary", 500), chunked=True, cut_after=1, cut_delay=30)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = await router.aanthropic_messages(
            model="primary",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
            stream=True,
            litellm_logging_obj=request_logging("primary"),
        )
        lines: Final = b"".join([frame async for frame in stream]).decode().split("\n")
        await GLOBAL_LOGGING_WORKER.flush()
    events: Final = tuple(json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: "))
    assert "".join(event["delta"]["text"] for event in events if event["type"] == "content_block_delta") == "fallback"
    assert attempt_log.successes == (("ttft-fallback", 50, 7),)
    assert attempt_log.failures == (("ttft-primary", "Timeout"),)


def _held_by_pings(text: str, input_tokens: int, pings: int) -> tuple[tuple[str, Mapping[str, object]], ...]:
    answer: Final = _messages_answer(text, input_tokens)
    return (answer[0], *((("ping", {"type": "ping"}),) * pings), *answer[1:])


def _chunk_text(chunk: object) -> str:
    assert isinstance(chunk, ModelResponseStream), chunk
    return "".join(choice.delta.content or "" for choice in chunk.choices)


def test_a_sync_chat_stream_held_by_pings_past_its_first_output_deadline_is_served_by_the_fallback() -> None:
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_held_by_pings("primary", 500, 11), chunked=True, chunk_delay=0.25)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = router.completion(
            model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
        )
        text: Final = "".join(_chunk_text(chunk) for chunk in stream)
        models: Final = tuple((as_str_mapping(request.body) or {}).get("model") for request in server.requests)
        assert (text, models) == ("fallback", ("ttft-primary", "ttft-fallback")), (
            f"the primary's first output comes 3s after its 1s stream_ttft_timeout, got {text!r} from {models}"
        )


@pytest.mark.asyncio
async def test_a_text_completion_stream_held_by_pings_past_its_first_output_deadline_is_served_by_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    attempt_log: Final = _AttemptLog()
    monkeypatch.setattr(litellm, "_async_success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "_async_failure_callback", [attempt_log])
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_held_by_pings("primary", 500, 11), chunked=True, chunk_delay=0.25)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = await router.atext_completion(
            model="primary",
            prompt="hi",
            max_tokens=10,
            stream=True,
            litellm_logging_obj=request_logging("primary"),
        )
        text: Final = "".join([chunk.choices[0].text or "" async for chunk in stream])
        await GLOBAL_LOGGING_WORKER.flush()
        models: Final = tuple((as_str_mapping(request.body) or {}).get("model") for request in server.requests)
    assert (text, models) == ("fallback", ("ttft-primary", "ttft-fallback")), (
        f"the primary's first output comes 3s after its 1s stream_ttft_timeout, got {text!r} from {models}"
    )
    assert attempt_log.failures == (("ttft-primary", "Timeout"),)


def test_a_sync_chat_stream_cut_at_its_first_output_deadline_logs_one_primary_timeout_and_the_fallback_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt_log: Final = _SyncAttemptLog()
    monkeypatch.setattr(litellm, "success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "failure_callback", [attempt_log])
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_held_by_pings("primary", 500, 11), chunked=True, chunk_delay=0.25)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = router.completion(
            model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
        )
        text: Final = "".join(_chunk_text(chunk) for chunk in stream)
        assert attempt_log.served.wait(timeout=10)
    assert text == "fallback"
    assert attempt_log.successes == ("ttft-fallback",)
    assert attempt_log.failures == (("ttft-primary", "Timeout"),)


def test_a_sync_chat_stream_whose_headers_come_after_its_first_output_deadline_is_cut_at_the_deadline() -> None:
    header_hold: Final = 3
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_messages_answer("primary", 500), chunked=True, delay=header_hold)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 0.5}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        started: Final = time.monotonic()
        stream: Final = router.completion(
            model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
        )
        text: Final = "".join(_chunk_text(chunk) for chunk in stream)
        took: Final = time.monotonic() - started
    assert text == "fallback"
    assert_cut_short(took, injected_delay=header_hold)


_SILENCE: Final = 4.0
_DEADLINE: Final = 0.5


@dataclass(frozen=True, slots=True)
class _SilentRequest:
    client_port: int
    client_closed_at: float | None


def _assert_closed_at_the_deadline(request: _SilentRequest, started: float) -> None:
    assert request.client_closed_at is not None, (
        f"the upstream went silent after its headers and saw no close from the client in {_SILENCE}s"
    )
    assert_enforced_within(
        request.client_closed_at - started, configured=_DEADLINE, slack=1.5, not_before=_DEADLINE - 0.05
    )


@dataclass(frozen=True, slots=True)
class _SilentUpstream:
    api_base: str
    silent: "queue.SimpleQueue[_SilentRequest]"
    answered_ports: "queue.SimpleQueue[int]"

    def silent_requests(self, count: int) -> tuple[_SilentRequest, ...]:
        return tuple(self.silent.get(timeout=_SILENCE + 1) for _ in range(count))

    def ports_answered(self) -> frozenset[int]:
        return frozenset(self.answered_ports.get_nowait() for _ in range(self.answered_ports.qsize()))


def _openai_answer(text: str) -> bytes:
    choices: Final[tuple[Mapping[str, object], ...]] = (
        {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None},
        {"index": 0, "delta": {}, "finish_reason": "stop"},
    )
    frames: Final = tuple(
        json.dumps({"id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]})
        for choice in choices
    )
    return b"".join(f"data: {frame}\n\n".encode() for frame in (*frames, "[DONE]"))


def _anthropic_answer(text: str) -> bytes:
    return b"".join(
        f"event: {kind}\ndata: {json.dumps(fields)}\n\n".encode() for kind, fields in _messages_answer(text, 5)
    )


@contextmanager
def _upstream_silent_after_headers(silent_requests: int) -> Generator[_SilentUpstream]:
    silent: Final = queue.SimpleQueue[_SilentRequest]()
    answered_ports: Final = queue.SimpleQueue[int]()
    silent_turns: Final = itertools.count()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.flush()
            answers_at_once: Final = self.path.startswith("/answer/")
            if not answers_at_once and next(silent_turns) < silent_requests:
                silent.put(_SilentRequest(self.client_address[1], self._client_closed_at()))
                self.close_connection = True
                return
            answered_ports.put(self.client_address[1])
            text: Final = "ttft-fallback" if answers_at_once else "ttft-primary"
            answer: Final = (_anthropic_answer if self.path.endswith("/messages") else _openai_answer)(text)
            _ = self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(answer), answer))
            self.wfile.flush()

        def _client_closed_at(self) -> float | None:
            readable, _, _ = select.select([self.rfile], [], [], _SILENCE)
            if readable and self.rfile.read(1) == b"":
                return time.monotonic()
            return None

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serving: Final = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    serving.start()
    try:
        yield _SilentUpstream(f"http://127.0.0.1:{server.server_address[1]}", silent, answered_ports)
    finally:
        server.shutdown()
        server.server_close()
        serving.join()


def _silent_primary(provider: str, api_base: str) -> Mapping[str, object]:
    params: Final[Mapping[str, Mapping[str, object]]] = {
        "openai": {"model": "openai/ttft-primary", "api_key": "fake"},
        "anthropic": {"model": "anthropic/ttft-primary", "api_key": "fake"},
        "bedrock": {
            "model": "bedrock/invoke/anthropic.claude-3-5-haiku-20241022-v1:0",
            "aws_access_key_id": "fake",
            "aws_secret_access_key": "fake",
            "aws_region_name": "us-east-1",
        },
    }
    return {
        "model_name": "primary",
        "litellm_params": {**params[provider], "api_base": api_base, "stream_ttft_timeout": _DEADLINE},
        "model_info": {"id": "ttft-primary"},
    }


def _router_over_silent_primary(provider: str, upstream: _SilentUpstream) -> Router:
    return Router(
        model_list=[
            _silent_primary(provider, upstream.api_base),
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "openai/ttft-fallback",
                    "api_key": "fake",
                    "api_base": f"{upstream.api_base}/answer",
                },
                "model_info": {"id": "ttft-fallback"},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
        allowed_fails=100,
    )


def _served(router: Router) -> str:
    stream: Final = router.completion(
        model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
    )
    return "".join(_chunk_text(chunk) for chunk in stream)


@pytest.mark.parametrize("provider", ("openai", "anthropic", "bedrock"))
def test_a_sync_chat_stream_whose_upstream_goes_silent_after_its_headers_closes_its_connection_at_the_deadline(
    provider: str,
) -> None:
    with _upstream_silent_after_headers(silent_requests=1) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        started: Final = time.monotonic()
        served: Final = _served(router)
        (cut,) = upstream.silent_requests(1)
    assert served == "ttft-fallback"
    _assert_closed_at_the_deadline(cut, started)


def test_concurrent_sync_chat_streams_whose_upstream_goes_silent_after_their_headers_all_close_at_the_deadline() -> (
    None
):
    callers: Final = 8
    with _upstream_silent_after_headers(silent_requests=callers) as upstream:
        router: Final = _router_over_silent_primary("openai", upstream)
        started: Final = time.monotonic()
        with ThreadPoolExecutor(max_workers=callers) as pool:
            served: Final = tuple(pool.map(_served, itertools.repeat(router, callers)))
        cut: Final = upstream.silent_requests(callers)
    assert served == ("ttft-fallback",) * callers
    for request in cut:
        _assert_closed_at_the_deadline(request, started)


@pytest.mark.parametrize("provider", ("openai", "anthropic"))
def test_a_connection_shut_down_at_the_first_output_deadline_is_not_reused_by_the_next_call(provider: str) -> None:
    with _upstream_silent_after_headers(silent_requests=1) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        started: Final = time.monotonic()
        served: Final = (_served(router), _served(router))
        (cut,) = upstream.silent_requests(1)
        later_ports: Final = upstream.ports_answered()
    assert served == ("ttft-fallback", "ttft-primary")
    _assert_closed_at_the_deadline(cut, started)
    assert cut.client_port not in later_ports
