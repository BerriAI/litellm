import asyncio
import functools
import importlib
import itertools
import json
import queue
import select
import socket
import threading
import time
from collections.abc import AsyncIterable, Callable, Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, TypeAlias, cast

import httpx2 as httpx
import pytest
from openai import OpenAI
from hypercorn.asyncio import (
    serve,  # pyright: ignore[reportUnknownVariableType]  # hypercorn's serve signature passes through untyped worker hooks
)
from hypercorn.config import Config
from hypercorn.typing import ASGIReceiveCallable, ASGISendCallable, HTTPResponseBodyEvent, HTTPResponseStartEvent, Scope
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import Router
from litellm.exceptions import is_stream_ttft_expiry
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from integration._support.ports import allocate_port
from integration._support.timing import assert_cut_short, assert_enforced_within
from integration._support.tls import write_self_signed_cert
from litellm.types.utils import ModelResponseStream, TextCompletionResponse
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service
from tests.unit.test_router.core.streaming_helpers import request_logging


@pytest.fixture
def _logging_modules_are_imported_before_the_first_output_deadline_starts() -> None:
    for module in (
        "litellm.litellm_core_utils.custom_logger_registry",
        "litellm.integrations.shadow_eval_logger",
    ):
        _ = importlib.import_module(module)


class _AttemptLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[tuple[object, object, object], ...] = ()
        self.failures: tuple[tuple[object, str], ...] = ()
        self.router_misses: tuple[bool, ...] = ()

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
        exception: Final = kwargs.get("exception")
        self.failures = (*self.failures, (payload.get("model_id"), type(exception).__name__))
        self.router_misses = (*self.router_misses, _router_miss(exception))


def _router_miss(exception: object) -> bool:
    return (
        isinstance(exception, BaseException)
        and is_stream_ttft_expiry(exception)
        and f"No model output within stream_ttft_timeout={_DEADLINE}s" in str(exception)
    )


class _SyncAttemptLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[object, ...] = ()
        self.success_exceptions: tuple[object, ...] = ()
        self.failures: tuple[tuple[object, str, bool], ...] = ()
        self.failed_attempts: tuple[tuple[datetime, datetime], ...] = ()
        self.served: Final = threading.Event()
        self._failed: Final = threading.Condition()

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.successes = (*self.successes, payload.get("model_id"))
        self.success_exceptions = (*self.success_exceptions, kwargs.get("exception"))
        self.served.set()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        exception: Final = kwargs.get("exception")
        with self._failed:
            self.failures = (
                *self.failures,
                (payload.get("model_id"), type(exception).__name__, _router_miss(exception)),
            )
            self.failed_attempts = (*self.failed_attempts, (start_time, end_time))
            self._failed.notify_all()

    def failed_attempts_within(self, count: int, within: float) -> tuple[tuple[datetime, datetime], ...]:
        with self._failed:
            _ = self._failed.wait_for(lambda: len(self.failed_attempts) >= count, timeout=within)
            return self.failed_attempts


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


async def _warm_up_messages() -> None:
    with recording_service() as server:
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("warm", 1), chunked=True))
        router: Final = Router(model_list=[_deployment("warm", server.base_url, {})])
        stream: Final = await router.aanthropic_messages(
            model="warm", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
        )
        _ = [frame async for frame in stream]


@pytest.mark.asyncio
async def test_a_messages_stream_cut_at_its_first_output_deadline_after_message_start_logs_only_the_fallback_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _warm_up_messages()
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
    _warm_up("anthropic")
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
@pytest.mark.usefixtures("_logging_modules_are_imported_before_the_first_output_deadline_starts")
async def test_a_text_completion_stream_held_by_pings_past_its_first_output_deadline_is_served_by_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _warm_up_async("anthropic", "atext_completion")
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


@pytest.mark.parametrize("status", (401, 404))
@pytest.mark.asyncio
async def test_a_text_completion_stream_refused_by_its_provider_does_not_cool_down_a_deployment_with_a_first_output_deadline(
    status: int,
) -> None:
    refusal: Final = {"error": {"message": f"refused with {status}", "type": "invalid_request_error"}}
    answer: Final = {
        "id": "cmpl-1",
        "object": "text_completion",
        "model": "ttft-only",
        "choices": [{"index": 0, "text": "served"}],
    }
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(ResponseSpec(body=refusal, status=status))
        server.enqueue(ResponseSpec(body=None, events=(("message", answer),), chunked=True))
        router: Final = Router(
            model_list=[
                {
                    "model_name": "only",
                    "litellm_params": {
                        "model": "text-completion-openai/ttft-only",
                        "api_key": "fake",
                        "api_base": server.base_url,
                        "stream_ttft_timeout": 5,
                    },
                    "model_info": {"id": "ttft-only"},
                }
            ],
            num_retries=0,
        )
        running_before: Final = asyncio.all_tasks()
        with pytest.raises((litellm.AuthenticationError, litellm.NotFoundError)) as refused:
            _ = await router.atext_completion(
                model="only", prompt="hi", max_tokens=10, stream=True, litellm_logging_obj=request_logging("only")
            )
        await GLOBAL_LOGGING_WORKER.flush()
        recording: Final = asyncio.all_tasks() - running_before - {asyncio.current_task()}
        if recording:
            _ = await asyncio.wait(recording, timeout=10)
        stream: Final = await router.atext_completion(model="only", prompt="hi", max_tokens=10, stream=True)
        text: Final = "".join([chunk.choices[0].text or "" async for chunk in stream])
    assert (refused.value.status_code, text) == (status, "served"), (
        f"one {status} before the first chunk must not cool the deployment down, got {refused.value!r} then {text!r}"
    )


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
    assert attempt_log.failures == (("ttft-primary", "Timeout", True),)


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
_DEADLINE: Final = 1.0
_SETTLE: Final = 1.0
_COLD_START: Final = 60.0
_TEXT: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)


@dataclass(frozen=True, slots=True)
class _SilentRequest:
    client_port: int
    client_closed_at: float | None
    caller: str


def _assert_closed_at_the_deadline(request: _SilentRequest, started: float) -> None:
    assert request.client_closed_at is not None, (
        f"the upstream went silent and saw no close from the client in {_SILENCE}s"
    )
    assert_enforced_within(
        request.client_closed_at - started, configured=_DEADLINE, slack=1.5, not_before=_DEADLINE - 0.05
    )


@dataclass(frozen=True, slots=True)
class _StalledArrival:
    caller: str
    at: float


_CALLER_HEADER: Final = "x-ttft-caller"


@dataclass(frozen=True, slots=True)
class _SilentUpstream:
    api_base: str
    silent: "queue.SimpleQueue[_SilentRequest]"
    answered_ports: "queue.SimpleQueue[int]"
    stalled_arrivals: "queue.SimpleQueue[_StalledArrival]"

    def silent_requests(self, count: int) -> tuple[_SilentRequest, ...]:
        return tuple(self.silent.get(timeout=_SILENCE + 1) for _ in range(count))

    def ports_answered(self) -> frozenset[int]:
        return frozenset(self.answered_ports.get_nowait() for _ in range(self.answered_ports.qsize()))

    def stalled_arrivals_so_far(self) -> tuple[_StalledArrival, ...]:
        return tuple(self.stalled_arrivals.get_nowait() for _ in range(self.stalled_arrivals.qsize()))


def _openai_answer(text: str) -> tuple[bytes, bytes]:
    choices: Final[tuple[Mapping[str, object], ...]] = (
        {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None},
        {"index": 0, "delta": {}, "finish_reason": "stop"},
    )
    frames: Final = tuple(
        json.dumps({"id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]})
        for choice in choices
    )
    events: Final = tuple(f"data: {frame}\n\n".encode() for frame in (*frames, "[DONE]"))
    return events[0], b"".join(events[1:])


def _openai_text_answer(text: str) -> tuple[bytes, bytes]:
    choices: Final[tuple[Mapping[str, object], ...]] = (
        {"index": 0, "text": text, "logprobs": None, "finish_reason": None},
        {"index": 0, "text": "", "logprobs": None, "finish_reason": "stop"},
    )
    frames: Final = tuple(
        json.dumps({"id": "c-1", "object": "text_completion", "created": 1, "model": "m", "choices": [choice]})
        for choice in choices
    )
    events: Final = tuple(f"data: {frame}\n\n".encode() for frame in (*frames, "[DONE]"))
    return events[0], b"".join(events[1:])


def _answer_for(path: str, text: str) -> tuple[bytes, bytes]:
    if path.endswith("/messages"):
        return _anthropic_answer(text)
    if path.endswith("/chat/completions"):
        return _openai_answer(text)
    return _openai_text_answer(text)


def _anthropic_answer(text: str) -> tuple[bytes, bytes]:
    events: Final = tuple(
        f"event: {kind}\ndata: {json.dumps(fields)}\n\n".encode() for kind, fields in _messages_answer(text, 5)
    )
    return b"".join(events[:3]), b"".join(events[3:])


@contextmanager
def _upstream_silent(silent_requests: int, *, before_headers: bool = False) -> Generator[_SilentUpstream]:
    silent: Final = queue.SimpleQueue[_SilentRequest]()
    answered_ports: Final = queue.SimpleQueue[int]()
    stalled_arrivals: Final = queue.SimpleQueue[_StalledArrival]()
    silent_turns: Final = itertools.count()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            answers_at_once: Final = self.path.startswith(("/answer/", "/paused/"))
            stalls: Final = not answers_at_once and next(silent_turns) < silent_requests
            if stalls:
                stalled_arrivals.put(_StalledArrival(self._caller(), time.monotonic()))
            if not (stalls and before_headers):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.flush()
            if stalls:
                silent.put(_SilentRequest(self.client_address[1], self._client_closed_at(), self._caller()))
                self.close_connection = True
                return
            answered_ports.put(self.client_address[1])
            text: Final = "ttft-fallback" if self.path.startswith("/answer/") else "ttft-primary"
            first_output, rest = _answer_for(self.path, text)
            self._write_chunk(first_output)
            if self.path.startswith("/paused/"):
                time.sleep(_DEADLINE * 3)
            self._write_chunk(rest)
            self._write_chunk(b"")

        def _caller(self) -> str:
            return self.headers.get(_CALLER_HEADER, "")

        def _write_chunk(self, data: bytes) -> None:
            _ = self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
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
        yield _SilentUpstream(
            f"http://127.0.0.1:{server.server_address[1]}", silent, answered_ports, stalled_arrivals
        )
    finally:
        server.shutdown()
        server.server_close()
        serving.join()


_PRIMARY_PATHS: Final[Mapping[str, str]] = {
    "azure-cloudflare": "/gateway.ai.cloudflare.com/v1/ttft-account/ttft-gateway/azure-openai/ttft-resource"
}


def _silent_primary(provider: str, api_base: str, deadline: float) -> Mapping[str, object]:
    params: Final[Mapping[str, Mapping[str, object]]] = {
        "openai": {"model": "openai/ttft-primary", "api_key": "fake"},
        "anthropic": {"model": "anthropic/ttft-primary", "api_key": "fake"},
        "bedrock": {
            "model": "bedrock/invoke/anthropic.claude-3-5-haiku-20241022-v1:0",
            "aws_access_key_id": "fake",
            "aws_secret_access_key": "fake",
            "aws_region_name": "us-east-1",
        },
        "gemini": {"model": "gemini/gemini-3.8-flash", "api_key": "fake"},
        "bedrock-converse": {
            "model": "bedrock/converse/anthropic.claude-3-5-haiku-20241022-v1:0",
            "aws_access_key_id": "fake",
            "aws_secret_access_key": "fake",
            "aws_region_name": "us-east-1",
        },
        "cohere": {"model": "cohere_chat/command-r", "api_key": "fake"},
        "openai-text": {"model": "text-completion-openai/ttft-primary", "api_key": "fake"},
        "azure-cloudflare": {"model": "azure/ttft-primary", "api_key": "fake", "api_version": "2024-10-21"},
        "github_copilot": {"model": "github_copilot/gpt-4o"},
    }
    return {
        "model_name": "primary",
        "litellm_params": {
            **params[provider],
            "api_base": f"{api_base}{_PRIMARY_PATHS.get(provider, '')}",
            "stream_ttft_timeout": deadline,
        },
        "model_info": {"id": "ttft-primary"},
    }


def _router_over_silent_primary(
    provider: str, upstream: _SilentUpstream, primary_path: str = "", deadline: float = _DEADLINE
) -> Router:
    return Router(
        model_list=[
            _silent_primary(provider, f"{upstream.api_base}{primary_path}", deadline),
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


def _served(router: Router, **request: object) -> str:
    stream: Final = router.completion(
        model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True, **request
    )
    return "".join(_chunk_text(chunk) for chunk in stream)


@dataclass(frozen=True, slots=True)
class _CallerServed:
    caller: str
    started: float
    text: str


def _served_to(router: Router, caller: str) -> _CallerServed:
    started: Final = time.monotonic()
    return _CallerServed(caller, started, _served(router, extra_headers={_CALLER_HEADER: caller}))


def _warm_up(provider: str) -> None:
    with _upstream_silent(silent_requests=0) as upstream:
        _ = _served(_router_over_silent_primary(provider, upstream, deadline=_COLD_START))


def _text_of(chunk: object) -> str:
    assert isinstance(chunk, TextCompletionResponse), chunk
    return _TEXT.validate_python(chunk.choices[0].model_dump().get("text")) or ""


async def _served_async(router: Router, call: str, **request: object) -> str:
    if call == "atext_completion":
        text_stream: Final = await router.atext_completion(
            model="primary", prompt="hi", max_tokens=10, stream=True, **request
        )
        assert isinstance(text_stream, AsyncIterable), text_stream
        chunks: Final = cast("AsyncIterable[object]", text_stream)  # cast-ok: the router's text stream wrapper is untyped
        return "".join([_text_of(chunk) async for chunk in chunks])
    chat_stream: Final = await router.acompletion(
        model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True, **request
    )
    return "".join([_chunk_text(chunk) async for chunk in chat_stream])


async def _warm_up_async(provider: str, call: str) -> None:
    with _upstream_silent(silent_requests=0) as upstream:
        _ = await _served_async(_router_over_silent_primary(provider, upstream, deadline=_COLD_START), call)


@pytest.mark.parametrize("provider", ("openai", "anthropic", "bedrock", "gemini", "openai-text", "azure-cloudflare"))
def test_a_sync_chat_stream_whose_headers_are_held_past_its_first_output_deadline_closes_its_connection_then(
    provider: str,
) -> None:
    _warm_up(provider)
    with _upstream_silent(silent_requests=1, before_headers=True) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        started: Final = time.monotonic()
        served: Final = _served(router)
        held: Final = upstream.silent_requests(len(upstream.stalled_arrivals_so_far()))
    assert served == "ttft-fallback"
    assert held, "the primary never reached the upstream"
    for request in held:
        _assert_closed_at_the_deadline(request, started)


@dataclass(frozen=True, slots=True)
class _DeviceLogin:
    finished_at: "queue.SimpleQueue[float]"


@contextmanager
def _github_device_login(lasts: float, monkeypatch: pytest.MonkeyPatch, token_dir: Path) -> Generator[_DeviceLogin]:
    finished_at: Final = queue.SimpleQueue[float]()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            issues_the_token: Final = self.path.endswith("/access_token")
            if issues_the_token:
                time.sleep(lasts)
            body: Final = (
                {"access_token": "ttft-token", "token_type": "bearer"}
                if issues_the_token
                else {"device_code": "ttft", "user_code": "TTFT-0000", "verification_uri": "https://github.com/login/device"}
            )
            payload: Final = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            _ = self.wfile.write(payload)
            self.wfile.flush()
            if issues_the_token:
                finished_at.put(time.monotonic())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serving: Final = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    serving.start()
    login_url: Final = f"http://127.0.0.1:{server.server_address[1]}/login"
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(token_dir))
    monkeypatch.setenv("GITHUB_COPILOT_DEVICE_CODE_URL", f"{login_url}/device/code")
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", f"{login_url}/oauth/access_token")
    try:
        yield _DeviceLogin(finished_at)
    finally:
        server.shutdown()
        server.server_close()
        serving.join()


def test_a_sync_chat_stream_whose_device_login_ends_past_its_first_output_deadline_is_answered_by_its_primary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with (
        _github_device_login(_DEADLINE * 1.5, monkeypatch, tmp_path) as login,
        _upstream_silent(silent_requests=0) as upstream,
    ):
        stored_login: Final = tmp_path / "access-token"
        _ = stored_login.write_text("ttft-token")
        _warm_up("github_copilot")
        stored_login.unlink()
        served: Final = _served(_router_over_silent_primary("github_copilot", upstream))
        logged_in: Final = login.finished_at.qsize()
    assert (served, logged_in) == ("ttft-primary", 1)


@pytest.mark.parametrize("before_headers", (True, False), ids=("headers-held", "silent-after-headers"))
def test_a_sync_chat_stream_held_after_a_device_login_past_its_first_output_deadline_is_cut_a_deadline_after_it(
    before_headers: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with (
        _github_device_login(_DEADLINE * 1.5, monkeypatch, tmp_path) as login,
        _upstream_silent(silent_requests=1, before_headers=before_headers) as upstream,
    ):
        stored_login: Final = tmp_path / "access-token"
        _ = stored_login.write_text("ttft-token")
        _warm_up("github_copilot")
        stored_login.unlink()
        served: Final = _served(_router_over_silent_primary("github_copilot", upstream))
        (held,) = upstream.silent_requests(1)
        logged_in_at: Final = login.finished_at.get(timeout=_SILENCE)
    assert served == "ttft-fallback"
    _assert_closed_at_the_deadline(held, logged_in_at)


def test_sync_chat_streams_queued_behind_held_headers_send_nothing_once_their_first_output_deadline_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_size: Final = 2
    callers: Final = tuple(f"caller-{number}" for number in range(4))
    attempt_log: Final = _SyncAttemptLog()
    monkeypatch.setattr(litellm, "failure_callback", [attempt_log])
    monkeypatch.setattr(
        litellm, "sync_transport", httpx.HTTPTransport(limits=httpx.Limits(max_connections=pool_size)), raising=False
    )
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler())
    with _upstream_silent(silent_requests=len(callers) + 1, before_headers=True) as upstream:
        router: Final = _router_over_silent_primary("anthropic", upstream)
        warmed: Final = _served_to(router, "warm-up")
        warm_up_failures: Final = len(attempt_log.failed_attempts_within(1, within=_COLD_START))
        with ThreadPoolExecutor(max_workers=len(callers)) as pool:
            served: Final = tuple(pool.map(functools.partial(_served_to, router), callers))
        measured: Final = attempt_log.failed_attempts_within(len(callers) + 1, within=_SILENCE)[1:]
        every_arrival: Final = upstream.stalled_arrivals_so_far()
        every_held: Final = upstream.silent_requests(len(every_arrival))
    ended_after: Final = tuple((end - start).total_seconds() for start, end in measured)
    caller_started: Final = {outcome.caller: outcome.started for outcome in served}
    arrivals: Final = tuple(arrival for arrival in every_arrival if arrival.caller != warmed.caller)
    held: Final = tuple(request for request in every_held if request.caller != warmed.caller)
    assert warm_up_failures == 1, f"the warm-up's primary failure was not logged within {_COLD_START}s"
    assert tuple(outcome.text for outcome in (warmed, *served)) == ("ttft-fallback",) * (len(callers) + 1)
    assert len(ended_after) == len(callers), (
        f"{len(ended_after)} of the {len(callers)} abandoned primary calls ended within {_SILENCE}s"
    )
    assert attempt_log.failures == (("ttft-primary", "Timeout", True),) * (len(callers) + 1)
    for seconds in ended_after:
        assert_enforced_within(seconds, configured=_DEADLINE, slack=1.5)
    for arrival in arrivals:
        assert_enforced_within(arrival.at - caller_started[arrival.caller], configured=_DEADLINE, slack=0.25)
    for request in held:
        _assert_closed_at_the_deadline(request, caller_started[request.caller])


@pytest.mark.parametrize("shared_logging", (False, True), ids=("own-logging", "shared-logging"))
@pytest.mark.parametrize("provider", ("openai", "anthropic", "gemini"))
def test_a_sync_chat_stream_whose_headers_are_held_past_its_first_output_deadline_logs_one_primary_timeout(
    provider: str, shared_logging: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt_log: Final = _SyncAttemptLog()
    monkeypatch.setattr(litellm, "success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "failure_callback", [attempt_log])
    logging_kwargs: Final = {"litellm_logging_obj": request_logging("primary")} if shared_logging else {}
    with _upstream_silent(silent_requests=1, before_headers=True) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        stream: Final = router.completion(
            model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True, **logging_kwargs
        )
        text: Final = "".join(_chunk_text(chunk) for chunk in stream)
        assert attempt_log.served.wait(timeout=_SILENCE)
        _ = attempt_log.failed_attempts_within(1, within=_COLD_START)
        _ = attempt_log.failed_attempts_within(2, within=_SETTLE)
    assert text == "ttft-fallback"
    assert attempt_log.successes == ("ttft-fallback",)
    assert attempt_log.success_exceptions == (None,)
    assert attempt_log.failures == (("ttft-primary", "Timeout", True),)


@pytest.mark.parametrize("shared_logging", (False, True), ids=("own-logging", "shared-logging"))
def test_a_sync_text_completion_stream_silent_after_its_headers_past_its_first_output_deadline_logs_one_primary_timeout(
    shared_logging: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt_log: Final = _SyncAttemptLog()
    monkeypatch.setattr(litellm, "success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "failure_callback", [attempt_log])
    logging_kwargs: Final = {"litellm_logging_obj": request_logging("primary")} if shared_logging else {}
    with _upstream_silent(silent_requests=1) as upstream:
        text: Final = _served(_router_over_silent_primary("openai-text", upstream), **logging_kwargs)
        assert attempt_log.served.wait(timeout=_SILENCE)
        _ = attempt_log.failed_attempts_within(1, within=_COLD_START)
        _ = attempt_log.failed_attempts_within(2, within=_SETTLE)
    assert text == "ttft-fallback"
    assert attempt_log.successes == ("ttft-fallback",)
    assert attempt_log.failures == (("ttft-primary", "Timeout", True),)


class _CallbackSendingARequest(CustomLogger):
    def __init__(self, url: str) -> None:
        super().__init__()
        self._url: Final = url
        self.sent: Final = queue.SimpleQueue[str]()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        try:
            response: Final = litellm.module_level_client.post(self._url, json={})
        except httpx.HTTPError as error:
            self.sent.put(type(error).__name__)
            return
        self.sent.put(str(response.status_code))


def test_a_failure_callback_sending_a_request_after_a_sync_chat_streams_first_output_deadline_gets_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _upstream_silent(silent_requests=1, before_headers=True) as upstream:
        callback: Final = _CallbackSendingARequest(f"{upstream.api_base}/answer/callback")
        monkeypatch.setattr(litellm, "failure_callback", [callback])
        router: Final = _router_over_silent_primary("openai", upstream)
        served: Final = _served(router)
        sent: Final = callback.sent.get(timeout=_SILENCE)
    assert served == "ttft-fallback"
    assert sent == "200"


@pytest.mark.asyncio
@pytest.mark.parametrize("before_headers", (False, True), ids=("silent-after-headers", "headers-held"))
@pytest.mark.parametrize("shared_logging", (False, True), ids=("own-logging", "shared-logging"))
@pytest.mark.parametrize(("call", "provider"), (("acompletion", "openai"), ("atext_completion", "openai-text")))
async def test_an_async_stream_cut_at_its_first_output_deadline_logs_one_marked_primary_timeout_only_when_shared(
    call: str, provider: str, shared_logging: bool, before_headers: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    attempt_log: Final = _AttemptLog()
    monkeypatch.setattr(litellm, "_async_success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "_async_failure_callback", [attempt_log])
    logging_kwargs: Final = {"litellm_logging_obj": request_logging("primary")} if shared_logging else {}
    with _upstream_silent(silent_requests=1, before_headers=before_headers) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        text: Final = await _served_async(router, call, **logging_kwargs)
        await asyncio.sleep(_SETTLE)
        await GLOBAL_LOGGING_WORKER.flush()
    assert text == "ttft-fallback"
    assert tuple(model_id for model_id, _, _ in attempt_log.successes) == ("ttft-fallback",)
    assert attempt_log.failures == ((("ttft-primary", "Timeout"),) if shared_logging else ())
    assert attempt_log.router_misses == ((True,) if shared_logging else ())


@pytest.mark.parametrize("provider", ("openai", "anthropic"))
def test_a_sync_chat_stream_that_pauses_past_its_first_output_deadline_after_its_first_output_is_served_whole(
    provider: str,
) -> None:
    _warm_up(provider)
    with _upstream_silent(silent_requests=0) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream, primary_path="/paused")
        served: Final = _served(router)
    assert served == "ttft-primary"


@pytest.mark.parametrize("provider", ("openai", "anthropic", "bedrock", "gemini", "bedrock-converse", "cohere"))
def test_a_sync_chat_stream_whose_upstream_goes_silent_after_its_headers_closes_its_connection_at_the_deadline(
    provider: str,
) -> None:
    _warm_up(provider)
    with _upstream_silent(silent_requests=1) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        started: Final = time.monotonic()
        served: Final = _served(router)
        (cut,) = upstream.silent_requests(1)
    assert served == "ttft-fallback"
    _assert_closed_at_the_deadline(cut, started)


def test_concurrent_sync_chat_streams_whose_upstream_goes_silent_after_their_headers_all_close_at_the_deadline() -> (
    None
):
    callers: Final = tuple(f"caller-{number}" for number in range(8))
    _warm_up("openai")
    with _upstream_silent(silent_requests=len(callers)) as upstream:
        router: Final = _router_over_silent_primary("openai", upstream)
        with ThreadPoolExecutor(max_workers=len(callers)) as pool:
            served: Final = tuple(pool.map(functools.partial(_served_to, router), callers))
        cut: Final = upstream.silent_requests(len(callers))
    caller_started: Final = {outcome.caller: outcome.started for outcome in served}
    assert tuple(outcome.text for outcome in served) == ("ttft-fallback",) * len(callers)
    for request in cut:
        _assert_closed_at_the_deadline(request, caller_started[request.caller])


@pytest.mark.parametrize("provider", ("openai", "anthropic"))
def test_a_connection_shut_down_at_the_first_output_deadline_is_not_reused_by_the_next_call(provider: str) -> None:
    _warm_up(provider)
    with _upstream_silent(silent_requests=1) as upstream:
        router: Final = _router_over_silent_primary(provider, upstream)
        started: Final = time.monotonic()
        served: Final = (_served(router), _served(router))
        (cut,) = upstream.silent_requests(1)
        later_ports: Final = upstream.ports_answered()
    assert served == ("ttft-fallback", "ttft-primary")
    _assert_closed_at_the_deadline(cut, started)
    assert cut.client_port not in later_ports


_HTTP2_PAUSE: Final = _DEADLINE * 3


@dataclass(frozen=True, slots=True)
class _Http2Arrival:
    prompt: str
    client_port: int
    at: float


@dataclass(frozen=True, slots=True)
class _Http2Seen:
    arrivals: "queue.SimpleQueue[_Http2Arrival]"
    closed_early: "queue.SimpleQueue[_Http2Arrival]"


@dataclass(frozen=True, slots=True)
class _Http2Upstream:
    api_base: str
    cert_file: Path
    seen: _Http2Seen

    @property
    def arrivals(self) -> "queue.SimpleQueue[_Http2Arrival]":
        return self.seen.arrivals


def _openai_event(text: str, *, last: bool) -> bytes:
    choice: Final = {"index": 0, "delta": {"content": text}, "finish_reason": "stop" if last else None}
    frame: Final = json.dumps(
        {"id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]}
    )
    return f"data: {frame}\n\n".encode() + (b"data: [DONE]\n\n" if last else b"")


def _gemini_event(text: str, *, last: bool) -> bytes:
    candidate: Final = {"content": {"parts": [{"text": text}], "role": "model"}, "index": 0}
    usage: Final = {"usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3}}
    payload: Final = (
        {"candidates": [{**candidate, "finishReason": "STOP"}], **usage} if last else {"candidates": [candidate]}
    )
    return f"data: {json.dumps(payload)}\r\n\r\n".encode()


async def _request_body(receive: ASGIReceiveCallable) -> bytes:
    message: Final = await receive()
    if message["type"] != "http.request":
        return b""
    return message["body"] + (await _request_body(receive) if message["more_body"] else b"")


class _Part(BaseModel, frozen=True):
    text: str


class _Content(BaseModel, frozen=True):
    parts: tuple[_Part, ...]


class _Message(BaseModel, frozen=True):
    content: str


class _PromptBody(BaseModel, frozen=True):
    contents: tuple[_Content, ...] = ()
    messages: tuple[_Message, ...] = ()

    @property
    def prompt(self) -> str:
        return self.contents[-1].parts[0].text if self.contents else self.messages[-1].content


async def _closed_within(receive: ASGIReceiveCallable, seconds: float) -> bool:
    try:
        message: Final = await asyncio.wait_for(receive(), seconds)
    except TimeoutError:
        return False
    return message["type"] == "http.disconnect"


async def _http2_provider(seen: _Http2Seen, scope: Scope, receive: ASGIReceiveCallable, send: ASGISendCallable) -> None:
    if scope["type"] != "http":
        return
    gemini: Final = "generatecontent" in scope["path"].lower()
    prompt: Final = _PromptBody.model_validate_json(await _request_body(receive)).prompt
    client: Final = scope["client"]
    arrival: Final = _Http2Arrival(prompt, client[1] if client else 0, time.monotonic())
    seen.arrivals.put(arrival)
    event: Final[Callable[..., bytes]] = _gemini_event if gemini else _openai_event
    if prompt == "held" and await _closed_within(receive, _HTTP2_PAUSE):
        seen.closed_early.put(arrival)
        return
    await send(
        HTTPResponseStartEvent(
            type="http.response.start", status=200, headers=[(b"content-type", b"text/event-stream")]
        )
    )
    await send(HTTPResponseBodyEvent(type="http.response.body", body=b"", more_body=True))
    if prompt == "silent" and await _closed_within(receive, _HTTP2_PAUSE):
        seen.closed_early.put(arrival)
        return
    await send(
        HTTPResponseBodyEvent(type="http.response.body", body=event(f"{prompt}-first ", last=False), more_body=True)
    )
    if prompt == "sibling":
        await asyncio.sleep(_HTTP2_PAUSE)
    await send(
        HTTPResponseBodyEvent(type="http.response.body", body=event(f"{prompt}-rest", last=True), more_body=False)
    )


@contextmanager
def _http2_upstream(cert_dir: Path, *, max_streams: int = 100) -> Generator[_Http2Upstream]:
    cert_file, key_file = write_self_signed_cert(cert_dir)
    port: Final = allocate_port()
    seen: Final = _Http2Seen(queue.SimpleQueue[_Http2Arrival](), queue.SimpleQueue[_Http2Arrival]())
    stopping: Final = threading.Event()
    config: Final = Config.from_mapping(
        bind=[f"127.0.0.1:{port}"],
        certfile=str(cert_file),
        keyfile=str(key_file),
        alpn_protocols=["h2"],
        h2_max_concurrent_streams=max_streams,
    )
    serving: Final = threading.Thread(
        target=asyncio.run,
        args=(
            serve(
                functools.partial(_http2_provider, seen),
                config,
                shutdown_trigger=lambda: asyncio.to_thread(stopping.wait),
            ),
        ),
        daemon=True,
    )
    serving.start()
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.fail("the HTTP/2 upstream did not start")
        yield _Http2Upstream(f"https://127.0.0.1:{port}", cert_file, seen)
    finally:
        stopping.set()
        serving.join(timeout=10)


def _shared_http2_deployment(provider: str, api_base: str) -> Mapping[str, object]:
    params: Final[Mapping[str, Mapping[str, object]]] = {
        "openai": {"model": "openai/ttft-shared", "api_key": "fake"},
        "gemini": {"model": "gemini/gemini-3.8-flash", "api_key": "fake"},
    }
    return {"model_name": "shared", "litellm_params": {**params[provider], "api_base": api_base}}


def _close_cached_openai_clients() -> None:
    cached: Final = cast(Mapping[str, object], litellm.in_memory_llm_clients_cache.cache_dict)  # cast-ok: untyped cache
    for client in tuple(cached.values()):
        if isinstance(client, OpenAI):
            client.close()
    litellm.in_memory_llm_clients_cache.flush_cache()


_Ask: TypeAlias = Callable[[str, Mapping[str, float]], str]


@contextmanager
def _asking_over_http2(monkeypatch: pytest.MonkeyPatch, upstream: _Http2Upstream, provider: str) -> Generator[_Ask]:
    monkeypatch.setenv("LITELLM_HTTP2", "True")
    monkeypatch.setenv("SSL_VERIFY", str(upstream.cert_file))
    litellm.in_memory_llm_clients_cache.flush_cache()
    module_client: Final = HTTPHandler()
    monkeypatch.setitem(vars(litellm), "module_level_client", module_client)
    router: Final = Router(model_list=[_shared_http2_deployment(provider, upstream.api_base)], num_retries=0)

    def ask(prompt: str, deadline: Mapping[str, float]) -> str:
        stream: Final = router.completion(
            model="shared", messages=[{"role": "user", "content": prompt}], max_tokens=10, stream=True, **deadline
        )
        return "".join(_chunk_text(chunk) for chunk in stream)

    try:
        yield ask
    finally:
        module_client.close()
        _close_cached_openai_clients()


def _arrival_within(arrivals: "queue.SimpleQueue[_Http2Arrival]", seconds: float) -> _Http2Arrival | None:
    try:
        return arrivals.get(timeout=seconds)
    except queue.Empty:
        return None


@pytest.mark.parametrize("provider", ("openai", "gemini"))
@pytest.mark.parametrize("cut_while", ("held", "silent"), ids=("headers-held", "silent-after-headers"))
def test_a_sync_chat_stream_cut_at_its_first_output_deadline_leaves_the_other_streams_on_its_http2_connection_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, cut_while: str
) -> None:
    with _http2_upstream(tmp_path) as upstream, _asking_over_http2(monkeypatch, upstream, provider) as ask:
        warm_text: Final = ask("warm", {})
        warm_arrival: Final = upstream.arrivals.get(timeout=_SILENCE)
        with ThreadPoolExecutor(max_workers=2) as pool:
            cut: Final = pool.submit(ask, cut_while, {"stream_ttft_timeout": _DEADLINE})
            cut_arrival: Final = upstream.arrivals.get(timeout=_SILENCE)
            sibling: Final = pool.submit(ask, "sibling", {})
            sibling_arrival: Final = upstream.arrivals.get(timeout=_SILENCE)
            missed: Final = cut.exception(timeout=_HTTP2_PAUSE * 2)
            sibling_text: Final = sibling.result(timeout=_HTTP2_PAUSE * 2)
    assert (warm_text, warm_arrival.prompt) == ("warm-first warm-rest", "warm")
    assert (cut_arrival.prompt, sibling_arrival.prompt) == (cut_while, "sibling")
    ports: Final = {warm_arrival.client_port, cut_arrival.client_port, sibling_arrival.client_port}
    assert len(ports) == 1, "the streams did not share one connection"
    assert missed is not None and is_stream_ttft_expiry(missed), missed
    assert sibling_text == "sibling-first sibling-rest"


@pytest.mark.parametrize("provider", ("openai", "gemini"))
@pytest.mark.parametrize("cut_while", ("held", "silent"), ids=("headers-held", "silent-after-headers"))
def test_a_sync_chat_stream_cut_at_its_first_output_deadline_closes_its_http2_stream_and_frees_it_for_the_next_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, cut_while: str
) -> None:
    with (
        _http2_upstream(tmp_path, max_streams=2) as upstream,
        _asking_over_http2(monkeypatch, upstream, provider) as ask,
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            holder: Final = pool.submit(ask, "held", {})
            held_arrival: Final = upstream.arrivals.get(timeout=_SILENCE)
            cut: Final = pool.submit(ask, cut_while, {"stream_ttft_timeout": _DEADLINE})
            cut_arrival: Final = upstream.arrivals.get(timeout=_SILENCE)
            missed: Final = cut.exception(timeout=_HTTP2_PAUSE * 2)
            next_text: Final = ask("next", {})
            next_arrival: Final = upstream.arrivals.get(timeout=_SILENCE)
            held_text: Final = holder.result(timeout=_HTTP2_PAUSE * 2)
        closed_early: Final = _arrival_within(upstream.seen.closed_early, _SILENCE)
    assert missed is not None and is_stream_ttft_expiry(missed), missed
    assert closed_early == cut_arrival, "the provider never saw the cut stream close"
    assert (next_text, held_text) == ("next-first next-rest", "held-first held-rest")
    assert next_arrival.at < held_arrival.at + _HTTP2_PAUSE, "the next call waited for a stream on the connection to end"


@pytest.mark.parametrize("provider", ("openai", "gemini"))
def test_a_sync_chat_stream_left_waiting_for_a_full_http2_connection_never_reaches_the_provider_after_its_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str
) -> None:
    with (
        _http2_upstream(tmp_path, max_streams=1) as upstream,
        _asking_over_http2(monkeypatch, upstream, provider) as ask,
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            holder: Final = pool.submit(ask, "held", {})
            _ = upstream.arrivals.get(timeout=_SILENCE)
            queued: Final = pool.submit(ask, "queued", {"stream_ttft_timeout": _DEADLINE})
            missed: Final = queued.exception(timeout=_HTTP2_PAUSE * 2)
            held_text: Final = holder.result(timeout=_HTTP2_PAUSE * 2)
        late: Final = _arrival_within(upstream.arrivals, _SETTLE)
    assert held_text == "held-first held-rest"
    assert missed is not None and is_stream_ttft_expiry(missed), missed
    assert late is None, f"{late.prompt!r} reached the provider after its call's first output deadline"
