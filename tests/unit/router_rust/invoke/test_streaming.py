import asyncio
import concurrent.futures
import gc
import io
import itertools
import json
import queue
import select
import signal
import socket
import sys
import threading
import time
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from types import FrameType, MappingProxyType, SimpleNamespace
from typing import Final, cast

import anyio
import httpcore
import httpx
import pytest
import pytest_asyncio
import respx
from openai import AsyncOpenAI, AsyncStream, OpenAI, Stream
from openai.types import ImageGenCompletedEvent, ImageGenPartialImageEvent
from openai.types.audio import TranscriptionStreamEvent
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel

import litellm
from litellm.caching.redis_cache import RedisCache
from litellm.exceptions import (
    GuardrailRaisedException,
    MidStreamFallbackError,
    ModifyResponseException,
    is_stream_ttft_expiry,
)
from litellm.files.streaming import FileContentStreamingResponse
from litellm.files.types import FileContentStreamingResult
from litellm.google_genai.streaming_iterator import (
    AsyncGoogleGenAIGenerateContentStreamingIterator,
    GoogleGenAIGenerateContentStreamingIterator,
)
from litellm.images.streaming import AsyncImageStream, ImageStream
from litellm.integrations.custom_logger import CustomLogger
from litellm.interactions.streaming_iterator import (
    InteractionsAPIStreamingIterator,
    SyncInteractionsAPIStreamingIterator,
)
from litellm.litellm_core_utils.asyncify import can_block_current_thread, wait_for_a_human
from litellm.litellm_core_utils.audio_utils.transcription_streaming import LoggingAsyncTranscriptionStream
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.routing_common_utils import MID_STREAM_CONTINUATION_KWARG
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicStreamIterator
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.custom_httpx.first_output_deadline import (
    FirstOutputDue,
    first_output_deadline_hooks,
    first_output_miss_or,
)
from litellm.llms.custom_httpx.sse_lines import iter_sse_lines
from litellm.llms.custom_httpx.stream_close import (
    AsyncStreamThatClosesItsResponse,
    SupportsAclose,
    SupportsClose,
    SyncStreamThatClosesItsResponse,
    aclose_if_supported,
    close_if_supported,
    first_output_arrived,
)
from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig
from litellm.llms.gemini.interactions.transformation import GoogleAIStudioInteractionsConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.main import _AsyncTextCompletionStream
from litellm.redis.stores.router_pod_sessions import PodAttemptLease, PodReservation, RouterPodSessionStore
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator, SyncResponsesAPIStreamingIterator
from litellm.router_config import build_router_config
from litellm.router_python_host import python_host
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import (
    FirstOutputDeadline,
    FirstOutputMissed,
    StreamAttempt,
    SyncFirstOutputDeadline,
    _chat_cache_read_tokens,
    _chat_total_tokens,
    _FirstChunk,
    _logged_cache_read_tokens,
    _responses_usage,
    _sync_first_output_deadline_in,
    _until_first_output,
    _usage_cache_read_tokens,
    _usage_total_tokens,
    answered_before_sync,
    close_unclaimed_attempt_stream,
    close_unclaimed_attempt_stream_sync,
    first_output_deadline,
    open_attempt_stream,
    open_attempt_stream_sync,
    wrap_anthropic_stream,
    wrap_chat_stream,
    wrap_chat_stream_sync,
)
from litellm.router_utils.pre_call_checks.continuation_prefill_check import (
    MID_STREAM_CONTINUATION_MARKER,
    RESPONSES_CONTINUATION_KWARG,
    ResponsesContinuation,
)
from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.utils import CallTypes, Delta, GenericStreamingChunk, ModelResponseStream, StreamingChoices, Usage
from litellm.utils import custom_llm_setup


class _ManualClock:
    __slots__ = ("now",)

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    async def elapse(self, seconds: float) -> None:
        steps: Final = max(1, round(seconds / 0.01))
        for _ in range(steps):
            self.now += seconds / steps
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            await asyncio.sleep(0)


@pytest_asyncio.fixture(loop_scope="function")
async def stream_clock(monkeypatch: pytest.MonkeyPatch) -> _ManualClock:
    loop: Final = asyncio.get_running_loop()
    clock: Final = _ManualClock(loop.time())
    monkeypatch.setattr(loop, "time", clock)
    return clock


def _expired() -> MidStreamFallbackError:
    return MidStreamFallbackError(
        message="no output",
        model="test",
        llm_provider="openai",
        is_pre_first_chunk=True,
        original_exception=litellm.Timeout(message="no output", model="test", llm_provider="openai"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("already_expired", (False, True), ids=("H1-wait", "H5-expired"))
async def test_first_output_deadline_raises_provider_timeout(stream_clock: _ManualClock, already_expired: bool) -> None:
    async def source() -> AsyncIterator[str]:
        await stream_clock.elapse(0.2)
        yield "output"

    started: Final = anyio.current_time()
    deadline: Final = started + (-0.1 if already_expired else 0.1)
    with pytest.raises(MidStreamFallbackError) as raised:
        _ = tuple([item async for item in _until_first_output(source(), deadline, bool, _expired)])
    assert raised.value.is_pre_first_chunk is True
    assert isinstance(raised.value.original_exception, litellm.Timeout)
    assert stream_clock() - started == (0.0 if already_expired else pytest.approx(0.1, abs=0.02))


@pytest.mark.asyncio
async def test_lifecycle_items_do_not_reset_first_output_deadline(stream_clock: _ManualClock) -> None:
    async def source() -> AsyncIterator[str]:
        for _ in range(5):
            await stream_clock.elapse(0.04)
            yield "lifecycle"

    items: Final = _until_first_output(source(), anyio.current_time() + 0.1, lambda item: item == "output", _expired)
    assert await anext(items) == "lifecycle"
    assert await anext(items) == "lifecycle"
    with pytest.raises(MidStreamFallbackError):
        await anext(items)


@pytest.mark.asyncio
async def test_first_output_disables_deadline_for_remaining_items(stream_clock: _ManualClock) -> None:
    async def source() -> AsyncIterator[str]:
        yield "output"
        await stream_clock.elapse(0.3)
        yield "later"

    assert tuple(
        [item async for item in _until_first_output(source(), anyio.current_time() + 0.1, bool, _expired)]
    ) == (
        "output",
        "later",
    )


@pytest.mark.asyncio
async def test_output_found_by_a_task_from_an_earlier_read_disarms_the_deadline_of_the_read_in_progress(
    stream_clock: _ManualClock,
) -> None:
    async def read_ahead() -> None:
        await stream_clock.elapse(0.05)
        first_output_arrived()

    async def source() -> AsyncIterator[str]:
        reading: Final = asyncio.ensure_future(read_ahead())
        yield "keepalive"
        await reading
        await stream_clock.elapse(0.2)
        yield "answer"

    assert tuple(
        [
            item
            async for item in _until_first_output(
                source(), anyio.current_time() + 0.1, lambda item: item == "answer", _expired
            )
        ]
    ) == ("keepalive", "answer")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported_after_seconds", "expires"),
    [(0.05, False), (0.15, True)],
    ids=["before-the-deadline", "after-the-deadline"],
)
async def test_output_found_while_the_client_pauses_between_reads_counts_only_before_the_deadline(
    stream_clock: _ManualClock, reported_after_seconds: float, expires: bool
) -> None:
    report: Final = asyncio.Event()

    async def report_output() -> None:
        await report.wait()
        first_output_arrived()

    async def source() -> AsyncIterator[str]:
        reporting: Final = asyncio.ensure_future(report_output())
        yield "keepalive"
        await reporting
        yield "answer"

    items: Final = _until_first_output(source(), anyio.current_time() + 0.1, lambda item: item == "answer", _expired)
    assert await anext(items) == "keepalive"
    await stream_clock.elapse(reported_after_seconds)
    report.set()
    await stream_clock.elapse(0.2 - reported_after_seconds)
    if expires:
        with pytest.raises(MidStreamFallbackError):
            _ = await anext(items)
    else:
        assert await anext(items) == "answer"


@pytest.mark.asyncio
async def test_empty_source_ends_without_timeout(stream_clock: _ManualClock) -> None:
    async def source() -> AsyncIterator[str]:
        for item in ():
            yield item

    assert (
        tuple([item async for item in _until_first_output(source(), anyio.current_time() + 0.1, bool, _expired)]) == ()
    )


@pytest.fixture
def stream_attempt() -> Iterator[StreamAttempt]:
    core: Final = RustCore.build(build_router_config(MappingProxyType({"model_list": []})), python_host)
    yield StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    core.retire()


_PRIMARY_REQUEST: Final = MappingProxyType({"model": "stream-primary"})
_CHAT_CONTINUATION: Final = MappingProxyType(
    {"model": "stream-primary", MID_STREAM_CONTINUATION_KWARG: MID_STREAM_CONTINUATION_MARKER}
)
_RESPONSES_CONTINUATION: Final = MappingProxyType(
    {"model": "stream-primary", RESPONSES_CONTINUATION_KWARG: ResponsesContinuation("Hey", "Hello")}
)


def _retried_first_token(attempt: StreamAttempt, cut: BaseException) -> object:
    retried: Final = asyncio.run(attempt.retry(cut))
    assert isinstance(retried, tuple)
    return retried[0]


@pytest.mark.parametrize(
    ("recover", "attempt_request", "failed_call_started_seconds", "client_saw_output"),
    [
        (lambda attempt, cut: asyncio.run(attempt.fallback(cut)), _PRIMARY_REQUEST, 0.5, False),
        (_retried_first_token, _PRIMARY_REQUEST, 0.5, False),
        (lambda attempt, cut: asyncio.run(attempt.fallback(cut, _CHAT_CONTINUATION)), _PRIMARY_REQUEST, 0.5, True),
        (lambda attempt, cut: asyncio.run(attempt.fallback(cut, _RESPONSES_CONTINUATION)), _PRIMARY_REQUEST, 0.5, True),
        (lambda attempt, cut: asyncio.run(attempt.fallback(cut)), _CHAT_CONTINUATION, 0.5, True),
        (_retried_first_token, _RESPONSES_CONTINUATION, 0.5, True),
        (lambda attempt, cut: asyncio.run(attempt.fallback(cut)), _PRIMARY_REQUEST, 2.0, True),
        (_retried_first_token, _PRIMARY_REQUEST, 2.0, True),
        (lambda attempt, cut: asyncio.run(attempt.fallback(cut)), _PRIMARY_REQUEST, None, True),
    ],
    ids=[
        "fallback",
        "retry",
        "chat_continuation",
        "responses_continuation",
        "fallback_after_a_continuation",
        "retry_after_a_continuation",
        "fallback_after_an_earlier_stream_of_the_request_sent_text",
        "retry_after_an_earlier_stream_of_the_request_sent_text",
        "fallback_from_a_provider_that_stamps_no_call_start",
    ],
)
def test_the_next_attempt_keeps_the_first_token_only_when_the_client_saw_it(
    recover: Callable[[StreamAttempt, BaseException], object],
    attempt_request: Mapping[str, object],
    failed_call_started_seconds: float | None,
    client_saw_output: bool,
) -> None:
    request_start: Final = datetime(2026, 1, 1, 12, 0, 0)
    first_token: Final = request_start + timedelta(seconds=1)
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="cut-stream",
        function_id="f",
    )
    logging_obj.update_completion_start_time(first_token)
    if failed_call_started_seconds is not None:
        logging_obj.model_call_details["api_call_start_time"] = request_start + timedelta(
            seconds=failed_call_started_seconds
        )

    class _NextAttempt:
        async def recover_stream(
            self,
            recovery: str,
            op: str,
            request: Mapping[str, object],
            origin: Mapping[str, object],
            failure: BaseException,
            *,
            caller_key_origin: str | None = None,
        ) -> object:
            return logging_obj.completion_start_time

        async def retry_stream(
            self,
            op: str,
            request: Mapping[str, object],
            origin: Mapping[str, object],
            failure: BaseException,
            *,
            pod_scope: object = None,
            caller_key_origin: str | None = None,
        ) -> object:
            return (logging_obj.completion_start_time, 1, 1)

        def called_pod(self, deployment_id: str | None, kwargs: Mapping[str, object], *, sync: bool) -> None:
            return None

        def pod_scope(self, pod: object, *, sync: bool) -> None:
            return None

    attempt: Final = StreamAttempt(
        core=cast("RustCore", _NextAttempt()),
        op="acompletion",
        request=attempt_request,
        kwargs={"litellm_logging_obj": logging_obj},
        group="stream-primary",
        order=None,
        depth=0,
        level=0,
        deployment_id="dep-primary",
        attempted_retries=0,
    )
    cut: Final = litellm.APIConnectionError(
        message="upstream reset after role chunk", model="gpt-4o-mini", llm_provider="openai"
    )

    assert recover(attempt, cut) == (first_token if client_saw_output else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attempt_request", "client_saw_output"),
    [(_PRIMARY_REQUEST, False), (_CHAT_CONTINUATION, True)],
    ids=["first_attempt", "continuation"],
)
async def test_a_timed_attempt_that_fails_before_text_keeps_the_first_token_only_when_the_client_saw_it(
    stream_attempt: StreamAttempt, attempt_request: Mapping[str, object], client_saw_output: bool
) -> None:
    request_start: Final = datetime(2026, 1, 1, 12, 0, 0)
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="timed-attempt",
        function_id="f",
    )
    logging_obj.update_completion_start_time(request_start)
    logging_obj.model_call_details["api_call_start_time"] = request_start

    async def role_chunk_then_error() -> AsyncIterator[ModelResponseStream]:
        yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(role="assistant"))])
        raise litellm.InternalServerError("upstream overloaded", llm_provider="openai", model="gpt-4o-mini")

    source: Final = CustomStreamWrapper(
        completion_stream=role_chunk_then_error(),
        model="gpt-4o-mini",
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
    )
    attempt: Final = replace(
        stream_attempt,
        op="acompletion",
        request=attempt_request,
        kwargs=MappingProxyType({"stream": True, "litellm_logging_obj": logging_obj}),
    )

    with pytest.raises(litellm.InternalServerError):
        await open_attempt_stream(attempt, source, FirstOutputDeadline(seconds=30, at=anyio.current_time() + 30))

    assert (logging_obj.completion_start_time is not None) is client_saw_output


@pytest.mark.asyncio
async def test_a_timed_attempt_the_client_abandons_keeps_its_first_token(stream_attempt: StreamAttempt) -> None:
    request_start: Final = datetime(2026, 1, 1, 12, 0, 0)
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="abandoned-timed-attempt",
        function_id="f",
    )
    logging_obj.model_call_details["api_call_start_time"] = request_start

    async def role_chunk_then_stall() -> AsyncIterator[ModelResponseStream]:
        yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(role="assistant"))])
        await anyio.sleep_forever()

    source: Final = CustomStreamWrapper(
        completion_stream=role_chunk_then_stall(),
        model="gpt-4o-mini",
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
    )
    attempt: Final = replace(
        stream_attempt,
        op="acompletion",
        request=_PRIMARY_REQUEST,
        kwargs=MappingProxyType({"stream": True, "litellm_logging_obj": logging_obj}),
    )

    with anyio.move_on_after(0.2) as client_gone:
        await open_attempt_stream(attempt, source, FirstOutputDeadline(seconds=30, at=anyio.current_time() + 30))

    assert client_gone.cancelled_caught
    assert logging_obj.completion_start_time is not None


def test_generic_sync_iterator_owns_its_pod_lease(stream_attempt: StreamAttempt) -> None:
    store: Final = RouterPodSessionStore()
    pods: Final = ("first", "second")
    held: Final = store.reserve("pool", "held", pods, 0, "held")
    assert isinstance(held, PodReservation)
    lease: Final = PodAttemptLease(store, held)
    stream: Final = open_attempt_stream_sync(replace(stream_attempt, pod_lease=lease), iter(("frame",)), None)
    assert lease.transferred
    assert isinstance(stream, Iterator)
    assert tuple(stream) == ("frame",)
    after: Final = store.reserve("pool", "after", pods, 0, "after")
    assert isinstance(after, PodReservation)
    assert after.ip == held.ip


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("close", "exhaustion", "failure", "cancellation"))
async def test_generic_async_iterator_owns_its_pod_lease(stream_attempt: StreamAttempt, end: str) -> None:
    store: Final = RouterPodSessionStore()
    pods: Final = ("first", "second")
    held: Final = await store.async_reserve("pool", "held", pods, 0, "held")
    assert isinstance(held, PodReservation)
    lease: Final = PodAttemptLease(store, held)
    source_closed: Final = anyio.Event()

    async def source() -> AsyncIterator[str]:
        try:
            yield "frame"
            if end == "failure":
                raise RuntimeError("provider failed")
            if end == "cancellation":
                await anyio.sleep_forever()
        finally:
            source_closed.set()

    attempt: Final = replace(stream_attempt, op="test_stream", kwargs=MappingProxyType({}), pod_lease=lease)
    stream: Final = await open_attempt_stream(attempt, source(), None)
    assert lease.transferred
    assert isinstance(stream, AsyncIterator)
    assert await anext(stream) == "frame"
    if end == "close":
        await aclose_if_supported(stream)
    elif end == "exhaustion":
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    elif end == "failure":
        with pytest.raises(RuntimeError, match="provider failed"):
            await anext(stream)
    else:
        with anyio.CancelScope() as scope:
            scope.cancel()
            await anext(stream)
        assert scope.cancelled_caught
    assert source_closed.is_set()
    after: Final = await store.async_reserve("pool", "after", pods, 0, "after")
    assert isinstance(after, PodReservation)
    assert after.ip == held.ip


@pytest.mark.asyncio
async def test_sync_close_on_generic_async_stream_releases_its_pod_lease(stream_attempt: StreamAttempt) -> None:
    closed: Final = anyio.Event()

    class Source:
        async def __aiter__(self) -> AsyncIterator[str]:
            yield "frame"

        def close(self) -> None:
            closed.set()

    store: Final = RouterPodSessionStore()
    pods: Final = ("first", "second")
    held: Final = await store.async_reserve("pool", "held", pods, 0, "held")
    assert isinstance(held, PodReservation)
    lease: Final = PodAttemptLease(store, held)
    attempt: Final = replace(stream_attempt, op="test_stream", kwargs=MappingProxyType({}), pod_lease=lease)
    stream: Final = await open_attempt_stream(attempt, Source(), None)
    assert lease.transferred
    cast(SupportsClose, stream).close()
    await aclose_if_supported(stream)
    assert closed.is_set()
    after: Final = await store.async_reserve("pool", "after", pods, 0, "after")
    assert isinstance(after, PodReservation)
    assert after.ip == held.ip


@pytest.mark.asyncio
async def test_sync_close_on_async_only_stream_releases_its_pod_lease(stream_attempt: StreamAttempt) -> None:
    closed: Final = anyio.Event()

    async def source() -> AsyncIterator[str]:
        try:
            yield "frame"
        finally:
            closed.set()

    store: Final = RouterPodSessionStore()
    pods: Final = ("first", "second")
    held: Final = await store.async_reserve("pool", "held", pods, 0, "held")
    assert isinstance(held, PodReservation)
    attempt: Final = replace(
        stream_attempt, op="test_stream", kwargs=MappingProxyType({}), pod_lease=PodAttemptLease(store, held)
    )
    stream: Final = await open_attempt_stream(attempt, source(), None)
    assert isinstance(stream, AsyncIterator)
    assert await anext(stream) == "frame"
    cast(SupportsClose, stream).close()
    await aclose_if_supported(stream)
    after: Final = await store.async_reserve("pool", "after", pods, 0, "after")
    assert isinstance(after, PodReservation)
    assert after.ip == held.ip
    with anyio.fail_after(1):
        await closed.wait()


@pytest.mark.asyncio
async def test_async_close_on_generic_sync_stream_releases_its_pod_lease(stream_attempt: StreamAttempt) -> None:
    closed: Final = anyio.Event()

    class Source:
        def __iter__(self) -> Iterator[str]:
            return self

        def __next__(self) -> str:
            return "frame"

        async def aclose(self) -> None:
            closed.set()

    store: Final = RouterPodSessionStore()
    pods: Final = ("first", "second")
    held: Final = store.reserve("pool", "held", pods, 0, "held")
    assert isinstance(held, PodReservation)
    lease: Final = PodAttemptLease(store, held)
    stream: Final = open_attempt_stream_sync(replace(stream_attempt, pod_lease=lease), Source(), None)
    assert lease.transferred
    await cast(SupportsAclose, stream).aclose()
    assert closed.is_set()
    after: Final = store.reserve("pool", "after", pods, 0, "after")
    assert isinstance(after, PodReservation)
    assert after.ip == held.ip


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("exhaustion", "close"))
async def test_async_file_content_envelope_keeps_its_iterator_lease(stream_attempt: StreamAttempt, end: str) -> None:
    store: Final = RouterPodSessionStore()
    pods: Final = ("first", "second")
    held: Final = await store.async_reserve("pool", "held", pods, 0, "held")
    assert isinstance(held, PodReservation)
    lease: Final = PodAttemptLease(store, held)

    async def chunks() -> AsyncIterator[bytes]:
        yield b"file data"

    stream: Final = FileContentStreamingResponse(chunks(), "file-id", None, "openai", None)
    result: Final = FileContentStreamingResult(stream, {"content-type": "application/octet-stream"})
    attempt: Final = replace(stream_attempt, op="afile_content", pod_lease=lease)
    assert await open_attempt_stream(attempt, result, None) is result
    assert lease.transferred
    if end == "exhaustion":
        assert [chunk async for chunk in stream] == [b"file data"]
    else:
        stream.close()
        await stream.aclose()
    after: Final = await store.async_reserve("pool", "after", pods, 0, "after")
    assert isinstance(after, PodReservation)
    assert after.ip == held.ip


class _PodReleaseRedis:
    def __init__(self, events: list[str]) -> None:
        self.redis_client: Final = self
        self.events: Final = events
        self.released: Final = asyncio.Event()

    def check_and_fix_namespace(self, key: str) -> str:
        return key

    def run_sync_script(self, script: str, keys: tuple[str, ...], args: tuple[str | int, ...]) -> int:
        self.events.append("sync Redis")
        return 1

    def async_register_script(self, script: str) -> Callable[[tuple[str, ...], tuple[str, ...]], Awaitable[int]]:
        async def release(keys: tuple[str, ...], args: tuple[str, ...]) -> int:
            await asyncio.sleep(0)
            self.events.append("async Redis")
            self.released.set()
            return 1

        return release


class _LifecycleBody(httpx.AsyncByteStream, httpx.SyncByteStream):
    def __init__(self, events: list[str], fails: bool) -> None:
        self.events: Final = events
        self.fails: Final = fails
        self.payload: bytes = b"frame"
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield self.payload
        self.after_first_frame()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.payload
        self.after_first_frame()

    def after_first_frame(self) -> None:
        if self.fails:
            raise RuntimeError("scripted provider failure")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.events.append("upstream closed")

    async def aclose(self) -> None:
        self.close()


def _matrix_chat_chunks(body: _LifecycleBody) -> Iterator[ModelResponseStream]:
    yield ModelResponseStream(
        model="gpt-4o", choices=[StreamingChoices(index=0, delta=Delta(content="part"), finish_reason="stop")]
    )
    body.after_first_frame()


async def _matrix_async_chat_chunks(body: _LifecycleBody) -> AsyncIterator[ModelResponseStream]:
    for chunk in _matrix_chat_chunks(body):
        yield chunk


def test_sync_chat_closes_failed_source_before_releasing_its_pod(stream_attempt: StreamAttempt) -> None:
    events: Final[list[str]] = []  # mutable-ok: records close and release order
    redis: Final = cast(RedisCache, _PodReleaseRedis(events))  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", redis))
    request: Final = MappingProxyType({"stream": True, "model": "claude"})
    attempt: Final = replace(stream_attempt, op="completion", kwargs=request, request=request, pod_lease=lease)
    body: Final = _LifecycleBody(events, fails=False)
    raw: Final = httpx.Response(200, stream=body, request=httpx.Request("POST", "https://example.invalid"))
    logging: Final = Logging(
        model="claude",
        messages=[],
        stream=True,
        call_type="completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="fallback",
        function_id="fallback",
        supports_correlation_logging=False,
    )
    source: Final = CustomStreamWrapper(
        completion_stream=SyncStreamThatClosesItsResponse(iter(()), raw),
        model="claude",
        custom_llm_provider="cached_response",
        logging_obj=logging,
    )

    def fail() -> Iterator[object]:
        yield "preamble"
        raise _expired()

    stream: Final = wrap_chat_stream_sync(attempt, source, _FirstChunk("first", fail()))
    assert next(stream) == "first"
    assert next(stream) == "preamble"
    assert events == []
    with pytest.raises(litellm.Timeout):
        next(stream)
    assert events == ["upstream closed", "sync Redis"]


def _matrix_image_events(body: _LifecycleBody) -> Iterator[ImageGenPartialImageEvent | ImageGenCompletedEvent]:
    yield ImageGenPartialImageEvent.model_validate(
        {
            "type": "image_generation.partial_image",
            "created_at": 1,
            "b64_json": "AA==",
            "background": "opaque",
            "output_format": "png",
            "quality": "low",
            "size": "1024x1024",
            "partial_image_index": 0,
        }
    )
    body.after_first_frame()
    yield ImageGenCompletedEvent.model_validate(
        {
            "type": "image_generation.completed",
            "created_at": 1,
            "b64_json": "AA==",
            "background": "opaque",
            "output_format": "png",
            "quality": "low",
            "size": "1024x1024",
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"image_tokens": 0, "text_tokens": 1},
            },
        }
    )


async def _matrix_async_image_events(
    body: _LifecycleBody,
) -> AsyncIterator[ImageGenPartialImageEvent | ImageGenCompletedEvent]:
    for event in _matrix_image_events(body):
        yield event


def _lifecycle_source(op: str, body: _LifecycleBody, client: AsyncOpenAI, asynchronous: bool) -> object:
    logging: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=True,
        call_type=op,
        start_time=datetime(2026, 1, 1),
        litellm_call_id="matrix",
        function_id="matrix",
        supports_correlation_logging=False,
    )
    raw: Final = httpx.Response(200, stream=body, request=httpx.Request("POST", "https://example.invalid"))
    match op:
        case "completion" | "acompletion" | "text_completion" | "atext_completion":
            chunks: Final = (
                AsyncStreamThatClosesItsResponse(_matrix_async_chat_chunks(body), raw)
                if asynchronous
                else SyncStreamThatClosesItsResponse(_matrix_chat_chunks(body), raw)
            )
            chat: Final = CustomStreamWrapper(
                completion_stream=chunks, model="gpt-4o", custom_llm_provider="cached_response", logging_obj=logging
            )
            if op in ("text_completion", "atext_completion"):
                return TextCompletionStreamWrapper(chat, "gpt-4o")
            return chat
        case "file_content" | "afile_content":
            iterator: Final = _MatrixAsyncSource(raw) if asynchronous else _MatrixSyncSource(raw)
            return FileContentStreamingResult(FileContentStreamingResponse(iterator, "file", None, "openai", None), {})
        case "image_generation" | "aimage_generation":
            if asynchronous:
                return AsyncImageStream(_matrix_async_image_events(body), body.aclose, {}, logging, lambda error: error)
            return ImageStream(_matrix_image_events(body), body.close, {}, logging, lambda error: error)
        case "generate_content_stream" | "agenerate_content_stream":
            body.payload = b'data: {"candidates":[]}\n\n'
            genai_iterator_type: Final = (
                AsyncGoogleGenAIGenerateContentStreamingIterator
                if asynchronous
                else GoogleGenAIGenerateContentStreamingIterator
            )
            return genai_iterator_type(raw, "gemini", logging, GoogleGenAIConfig(), {}, "gemini")
        case "responses" | "aresponses":
            body.payload = (
                b'data: {"type":"response.completed","sequence_number":0,"response":'
                b'{"id":"resp-1","object":"response","created_at":1,"model":"gpt-4o","output":[]}}\n\n'
                if not body.fails
                else b": ping\n\n"
            )
            return (
                ResponsesAPIStreamingIterator(raw, "gpt-4o", OpenAIResponsesAPIConfig(), logging)
                if asynchronous
                else SyncResponsesAPIStreamingIterator(raw, "gpt-4o", OpenAIResponsesAPIConfig(), logging)
            )
        case "atranscription":
            body.payload = b'data: {"type":"transcript.text.delta","delta":"part"}\n\n'
            source: Final = AsyncStream[TranscriptionStreamEvent](
                cast_to=TranscriptionStreamEvent, response=raw, client=client
            )
            return LoggingAsyncTranscriptionStream(source, logging, logging.start_time, lambda error: error)
        case "create_interaction" | "acreate_interaction":
            body.payload = b": ping\n\n" if body.fails else b"data: [DONE]\n\n"
            interaction_iterator_type: Final = (
                InteractionsAPIStreamingIterator if asynchronous else SyncInteractionsAPIStreamingIterator
            )
            return interaction_iterator_type(raw, "gemini", GoogleAIStudioInteractionsConfig(), logging)
        case "aspeech":
            return HttpxBinaryResponseContent(raw)
        case "aanthropic_messages":
            body.payload = (
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"text_delta","text":"hi"}}\n\n'
            )
            return _MatrixAsyncSource(raw)
        case "async_generic":
            return _MatrixAsyncSource(raw)
        case "sync_generic":
            return _MatrixSyncSource(raw)
        case _:
            raise AssertionError(op)


class _MatrixSyncSource:
    def __init__(self, raw: httpx.Response) -> None:
        self._raw: Final = raw
        self._iterator: Final = raw.iter_bytes()

    def __iter__(self) -> "_MatrixSyncSource":
        return self

    def __next__(self) -> bytes:
        return next(self._iterator)

    def close(self) -> None:
        self._raw.close()


class _MatrixAsyncSource:
    def __init__(self, raw: httpx.Response) -> None:
        self._raw: Final = raw
        self._iterator: Final = raw.aiter_bytes()

    def __aiter__(self) -> "_MatrixAsyncSource":
        return self

    async def __anext__(self) -> bytes:
        return await anext(self._iterator)

    async def aclose(self) -> None:
        await self._raw.aclose()


@pytest.mark.parametrize(
    "op,asynchronous",
    (
        ("completion", False),
        ("acompletion", True),
        ("text_completion", False),
        ("atext_completion", True),
        ("file_content", False),
        ("afile_content", True),
        ("image_generation", False),
        ("aimage_generation", True),
        ("generate_content_stream", False),
        ("agenerate_content_stream", True),
        ("responses", False),
        ("aresponses", True),
        ("atranscription", True),
        ("create_interaction", False),
        ("acreate_interaction", True),
        ("aspeech", True),
        ("aanthropic_messages", True),
        ("sync_generic", False),
        ("async_generic", True),
    ),
)
@pytest.mark.parametrize("end", ("exhaustion", "close", "cross_mode", "error", "failed_handoff"))
@pytest.mark.asyncio
async def test_routed_stream_lease_lifecycle(
    stream_attempt: StreamAttempt, op: str, asynchronous: bool, end: str
) -> None:
    events: Final[list[str]] = []  # mutable-ok: records close and release order
    body: Final = _LifecycleBody(events, fails=end == "error")
    redis: Final = _PodReleaseRedis(events)
    cache: Final = cast(RedisCache, redis)  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", cache))
    request: Final = MappingProxyType({"stream": True, "model": "gpt-4o"})
    attempt: Final = replace(stream_attempt, op=op, kwargs=request, request=request, pod_lease=lease)
    async with AsyncOpenAI(api_key="<API_KEY>") as client:
        source: Final = _lifecycle_source(op, body, client, asynchronous)
        opened: Final = (
            await open_attempt_stream(attempt, source, None)
            if asynchronous
            else open_attempt_stream_sync(attempt, source, None)
        )
        assert lease.transferred
        assert events == []
        stream: Final = opened.stream_iterator if isinstance(opened, FileContentStreamingResult) else opened

        async def consume() -> None:
            if isinstance(stream, HttpxBinaryResponseContent):
                await stream.aread()
            elif asynchronous:
                async for _ in cast(AsyncIterator[object], stream):
                    pass
            else:
                tuple(cast(Iterator[object], stream))

        if end == "failed_handoff":
            if asynchronous:
                await close_unclaimed_attempt_stream(opened, attempt)
            else:
                await asyncio.to_thread(close_unclaimed_attempt_stream_sync, opened, attempt)
        elif end == "exhaustion":
            await consume()
        elif end == "error":
            with pytest.raises(Exception, match="scripted provider failure"):
                await consume()
        elif (end == "close") == asynchronous:
            assert isinstance(stream, SupportsAclose)
            await stream.aclose()
            assert events in (["upstream closed", "async Redis"], ["upstream closed", "sync Redis"])
        elif isinstance(stream, LoggingAsyncTranscriptionStream):
            await stream.close()
        else:
            assert isinstance(stream, SupportsClose)
            await asyncio.to_thread(stream.close)
        if "sync Redis" not in events:
            with anyio.fail_after(1):
                await redis.released.wait()
    assert events in (["upstream closed", "async Redis"], ["upstream closed", "sync Redis"])


@pytest.mark.asyncio
async def test_routed_transcription_keeps_lease_for_cached_httpx_body(stream_attempt: StreamAttempt) -> None:
    events: Final[list[str]] = []  # mutable-ok: records close and release order
    redis: Final = _PodReleaseRedis(events)
    cache: Final = cast(RedisCache, redis)  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", cache))
    request: Final = MappingProxyType({"stream": True, "model": "gpt-4o-transcribe"})
    attempt: Final = replace(stream_attempt, op="atranscription", kwargs=request, request=request, pod_lease=lease)
    async with AsyncOpenAI(api_key="<API_KEY>") as client:
        body: Final = _LifecycleBody(events, fails=False)
        stream: Final = _lifecycle_source("atranscription", body, client, True)
        assert isinstance(stream, LoggingAsyncTranscriptionStream)
        _ = await stream.response.aread()
        assert stream.response.is_stream_consumed
        assert await open_attempt_stream(attempt, stream, None) is stream
        assert lease.transferred
        assert events == ["upstream closed"]
        await stream.aclose()
        await stream.aclose()
    assert events == ["upstream closed", "async Redis"]


@pytest.mark.asyncio
async def test_sync_close_joins_async_iterator_and_source_before_redis_release(stream_attempt: StreamAttempt) -> None:
    events: Final[list[str]] = []  # mutable-ok: records close and release order
    closing: Final = asyncio.Event()
    finish: Final = asyncio.Event()

    class Source:
        async def __aiter__(self) -> AsyncIterator[str]:
            try:
                yield "frame"
            finally:
                events.append("iterator")
                closing.set()
                await finish.wait()

        async def aclose(self) -> None:
            events.append("source")

        def close(self) -> None:
            events.append("sync source")

    redis: Final = cast(RedisCache, _PodReleaseRedis(events))  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", redis))
    attempt: Final = replace(stream_attempt, op="test_stream", kwargs=MappingProxyType({}), pod_lease=lease)
    stream: Final = await open_attempt_stream(attempt, Source(), None)
    assert isinstance(stream, AsyncIterator)
    assert await anext(stream) == "frame"
    assert isinstance(stream, SupportsClose)
    stream.close()
    try:
        assert "sync Redis" not in events
        with anyio.fail_after(1):
            await closing.wait()
        stream.close()
        assert events == ["iterator"]
    finally:
        finish.set()
        await aclose_if_supported(stream)
    assert events == ["iterator", "source", "async Redis"]


def test_sync_close_of_routed_async_text_stream_without_a_running_loop(stream_attempt: StreamAttempt) -> None:
    events: Final[list[str]] = []  # mutable-ok: records close and release order

    class Source:
        async def __aiter__(self) -> AsyncIterator[object]:
            yield object()

        async def aclose(self) -> None:
            events.append("source")

    redis: Final = cast(RedisCache, _PodReleaseRedis(events))  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", redis))
    attempt: Final = replace(stream_attempt, op="atext_completion", pod_lease=lease)
    stream: Final = TextCompletionStreamWrapper(Source(), "model")
    assert asyncio.run(open_attempt_stream(attempt, stream, None)) is stream
    stream.close()
    stream.close()
    assert events == ["source", "async Redis"]


@pytest.mark.asyncio
async def test_a_deeply_nested_line_with_a_usage_key_does_not_end_the_messages_stream(stream_attempt: StreamAttempt):
    frames: Final = (
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":' + b"[" * 100_000 + b"]" * 100_000 + b"}\n\n",
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":5}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    async def upstream() -> AsyncIterator[bytes]:
        for frame in frames:
            yield frame

    relayed: Final = b"".join([chunk async for chunk in wrap_anthropic_stream(stream_attempt, upstream())])

    assert relayed == b"".join(frames)


_BLOCKED_API_BASE: Final = "https://blocked.openai.test/v1"
_FALLBACK_API_BASE: Final = "https://fallback.openai.test/v1"
_FALLBACK_IMAGE: Final = "RkFMTEJBQ0s="
_PNG: Final = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _ClosableEventStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, *frames: Mapping[str, object]) -> None:
        self.body: Final = b"".join(
            f"event: {frame['type']}\ndata: {json.dumps(dict(frame))}\n\n".encode() for frame in frames
        )
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield self.body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


def _event_stream(upstream: _ClosableEventStream) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=upstream)


def _completed_image(prefix: str) -> Mapping[str, object]:
    return {
        "type": f"{prefix}.completed",
        "b64_json": _FALLBACK_IMAGE,
        "created_at": 1700000000,
        "size": "1024x1024",
        "quality": "low",
        "background": "opaque",
        "output_format": "png",
        "usage": {
            "total_tokens": 220,
            "input_tokens": 20,
            "output_tokens": 200,
            "input_tokens_details": {"text_tokens": 20, "image_tokens": 0},
        },
    }


_MODERATION_BLOCKED_EVENT: Final = MappingProxyType(
    {
        "type": "error",
        "error": {
            "type": "image_generation_user_error",
            "code": "moderation_blocked",
            "message": "Your request was rejected by the safety system.",
            "param": None,
        },
        "sequence_number": 0,
    }
)


@pytest.fixture
def image_router(monkeypatch: pytest.MonkeyPatch) -> Iterator[litellm.Router]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/gpt-image-1", "api_base": api_base, "api_key": "test"},
            }
            for name, api_base in (("blocked", _BLOCKED_API_BASE), ("fallback", _FALLBACK_API_BASE))
        ],
        content_policy_fallbacks=[{"blocked": ["fallback"]}],
        num_retries=0,
    )
    litellm.in_memory_llm_clients_cache.flush_cache()


async def _streamed_image(router: litellm.Router, kind: str, is_async: bool) -> Sequence[BaseModel]:
    if kind == "edit":
        stream: Final = await router.aimage_edit(
            model="blocked", image=io.BytesIO(_PNG), prompt="Make it blue", stream=True
        )
        assert isinstance(stream, AsyncImageStream), type(stream)
        return [event async for event in stream]
    if is_async:
        async_stream: Final = await router.aimage_generation(model="blocked", prompt="A red circle", stream=True)
        assert isinstance(async_stream, AsyncImageStream), type(async_stream)
        return [event async for event in async_stream]
    sync_stream: Final = router.image_generation(model="blocked", prompt="A red circle", stream=True)
    assert isinstance(sync_stream, ImageStream), type(sync_stream)
    return list(sync_stream)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "is_async"), [("generation", True), ("generation", False), ("edit", True)], ids=["async", "sync", "edit"]
)
async def test_an_image_stream_blocked_before_its_first_event_falls_back_on_content_policy(
    respx_mock: respx.MockRouter, image_router: litellm.Router, kind: str, is_async: bool
):
    path: Final = "generations" if kind == "generation" else "edits"
    blocked_upstream: Final = _ClosableEventStream(_MODERATION_BLOCKED_EVENT)
    blocked: Final = respx_mock.post(f"{_BLOCKED_API_BASE}/images/{path}").mock(
        return_value=_event_stream(blocked_upstream)
    )
    fallback: Final = respx_mock.post(f"{_FALLBACK_API_BASE}/images/{path}").mock(
        return_value=_event_stream(_ClosableEventStream(_completed_image(f"image_{kind}")))
    )

    events: Final = await _streamed_image(image_router, kind, is_async)

    assert [event.model_dump().get("b64_json") for event in events] == [_FALLBACK_IMAGE]
    assert (blocked.call_count, fallback.call_count) == (1, 1)
    assert blocked_upstream.closed


@pytest.mark.parametrize("separator", [b"", b" "], ids=["no_space_after_colon", "space_after_colon"])
@pytest.mark.asyncio
async def test_messages_text_deltas_reach_the_client_as_they_arrive_while_a_retry_can_take_over(separator: bytes):
    def frame(event: bytes, data: bytes) -> bytes:
        return b"event:" + separator + event + b"\ndata: " + data + b"\n\n"

    deltas: Final = tuple(
        frame(
            b"content_block_delta",
            b'{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"t%d"}}' % index,
        )
        for index in range(3)
    )
    frames: Final = (
        frame(b"message_start", b'{"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":7}}}'),
        frame(b"ping", b'{"type":"ping"}'),
        *deltas,
        frame(b"message_stop", b'{"type":"message_stop"}'),
    )
    sent_upstream: Final[list[bytes]] = []  # mutable-ok: records what the provider had sent when each chunk was relayed

    async def upstream() -> AsyncIterator[bytes]:
        for item in frames:
            sent_upstream.append(item)
            yield item

    core: Final = RustCore.build(
        build_router_config(
            MappingProxyType(
                {
                    "model_list": [{"model_name": "claude", "litellm_params": {"model": "anthropic/claude"}}],
                    "num_retries": 1,
                }
            )
        ),
        python_host,
    )
    attempt: Final = StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    try:
        assert attempt.policy().get("can_retry") is True, attempt.policy()
        relayed: Final = [(chunk, len(sent_upstream)) async for chunk in wrap_anthropic_stream(attempt, upstream())]
    finally:
        core.retire()

    assert b"".join(chunk for chunk, _ in relayed) == b"".join(frames)
    assert relayed[0] == (frames[0], 1), relayed
    sent_when_delta_relayed: Final = {
        delta: next(sent for chunk, sent in relayed if delta in chunk) for delta in deltas
    }
    assert sent_when_delta_relayed == {delta: frames.index(delta) + 1 for delta in deltas}, relayed


_CACHED_USAGE: Final = MappingProxyType(
    {"input_tokens": 45, "input_tokens_details": {"cached_tokens": 30}, "output_tokens": 5, "total_tokens": 50}
)


def _responses_terminal_event(usage: object) -> SimpleNamespace:
    return SimpleNamespace(type="response.completed", response=SimpleNamespace(usage=usage))


@pytest.mark.parametrize(
    ("last", "source"),
    [
        pytest.param(_responses_terminal_event(dict(_CACHED_USAGE)), None, id="on-the-terminal-event"),
        pytest.param(
            SimpleNamespace(type="response.output_text.delta"),
            SimpleNamespace(completed_response=_responses_terminal_event(dict(_CACHED_USAGE))),
            id="on-the-completed-response-the-source-kept",
        ),
    ],
)
def test_a_finished_responses_stream_reports_the_cache_reads_of_the_usage_its_total_comes_from(
    last: object, source: object
) -> None:
    usage: Final = _responses_usage(last, source)

    assert (_usage_total_tokens(usage), _usage_cache_read_tokens(usage)) == (50, 30)


def test_a_finished_chat_stream_reports_the_cache_reads_of_the_usage_its_hidden_params_carry() -> None:
    hidden_usage: Final = {
        "prompt_tokens": 45,
        "completion_tokens": 5,
        "total_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 30},
    }
    last: Final = SimpleNamespace(usage=None, _hidden_params={"usage": hidden_usage})

    assert (_chat_total_tokens(last), _chat_cache_read_tokens(last)) == (50, 30)


def test_a_drained_stream_reports_the_cache_reads_of_the_logged_payload_its_total_comes_from() -> None:
    logged: Final = {
        "total_tokens": 50,
        "metadata": {
            "usage_object": {
                "prompt_tokens": 45,
                "completion_tokens": 5,
                "total_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 30},
            }
        },
    }

    assert (_usage_total_tokens(logged), _logged_cache_read_tokens(logged)) == (50, 30)


def test_a_provider_usage_record_cannot_pass_a_nested_usage_object_off_as_its_cache_reads() -> None:
    impersonating: Final = {
        "prompt_tokens": 45,
        "completion_tokens": 5,
        "total_tokens": 50,
        "metadata": {
            "usage_object": {
                "prompt_tokens": 45,
                "completion_tokens": 5,
                "total_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 45},
            }
        },
    }

    assert _usage_cache_read_tokens(impersonating) == 0


def test_a_usage_record_the_normalizer_cannot_read_takes_no_cache_reads_off() -> None:
    malformed: Final = {
        "input_tokens": 15,
        "output_tokens": 5,
        "cache_read_input_tokens": 30,
        "cache_creation_input_tokens": "many",
    }

    assert _usage_cache_read_tokens(malformed) == 0


def test_a_usage_record_whose_cache_read_reports_disagree_takes_the_smallest_off() -> None:
    disagreeing: Final = {
        "input_tokens": 45,
        "input_tokens_details": {"cached_tokens": 0},
        "prompt_tokens_details": {"cached_tokens": 30},
        "output_tokens": 5,
        "total_tokens": 50,
    }

    assert _usage_cache_read_tokens(disagreeing) == 0


class _ProviderStreamHeldOpen(litellm.CustomLLM):
    def __init__(self, released: threading.Event) -> None:
        super().__init__()
        self._released: Final = released

    def streaming(self, *args: object, **kwargs: object) -> Iterator[GenericStreamingChunk]:
        try:
            yield GenericStreamingChunk(text="hello ", is_finished=False, finish_reason="", index=0)
            yield GenericStreamingChunk(text="world", is_finished=True, finish_reason="stop", index=0)
        finally:
            self._released.set()


@pytest.mark.parametrize("closes_by", ("close", "with_block"))
def test_a_sync_router_stream_closed_before_its_first_read_releases_the_provider_stream(
    monkeypatch: pytest.MonkeyPatch, closes_by: str
) -> None:
    released: Final = threading.Event()
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "held-open-provider", "custom_handler": _ProviderStreamHeldOpen(released)}],
    )
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    router: Final = litellm.Router(
        model_list=[{"model_name": "held", "litellm_params": {"model": "held-open-provider/model"}}]
    )
    stream: Final = router.completion(model="held", messages=[{"role": "user", "content": "hi"}], stream=True)
    assert isinstance(stream, litellm.CustomStreamWrapper)
    assert not released.is_set()

    if closes_by == "close":
        stream.close()
    else:
        with stream:
            pass

    assert released.is_set()
    assert list(stream) == []


def test_hold_sync_text_stream_lease_skips_cached_replies() -> None:
    from litellm.router_rust.invoke.streaming import hold_sync_text_stream_lease
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    events: Final[list[str]] = []
    redis: Final = _PodReleaseRedis(events)
    cache: Final = cast(RedisCache, redis)  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", cache))
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=True,
        call_type="text_completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="cached-text-stream",
        function_id="cached-text-stream",
        supports_correlation_logging=False,
    )
    inner: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
    )
    inner._hidden_params = {"cache_hit": True}
    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=inner,
        model="gpt-4o",
        custom_llm_provider="openai",
    )

    assert not hold_sync_text_stream_lease(wrapper, lease)
    assert not lease.transferred
    assert wrapper.on_close is None
    assert wrapper.on_aclose is None


def test_reported_text_completion_stream_skips_cached_replies(stream_attempt: StreamAttempt) -> None:
    from litellm.router_rust.invoke.streaming import _reported_text_completion_stream
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    events: Final[list[str]] = []
    redis: Final = _PodReleaseRedis(events)
    cache: Final = cast(RedisCache, redis)  # cast-ok: in-process Redis client double
    lease: Final = PodAttemptLease(RouterPodSessionStore(), PodReservation("pod", "key", "attempt", cache))
    stream_attempt.pod_lease = lease
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=True,
        call_type="text_completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="cached-async-text-stream",
        function_id="cached-async-text-stream",
        supports_correlation_logging=False,
    )

    async def empty() -> AsyncIterator[object]:
        if False:
            yield None

    inner: Final = CustomStreamWrapper(
        completion_stream=empty(),
        model="gpt-4o",
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
    )
    inner._hidden_params = {"cache_hit": True}
    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=inner,
        model="gpt-4o",
        custom_llm_provider="openai",
    )

    returned: Final = _reported_text_completion_stream(stream_attempt, wrapper)
    assert returned is wrapper
    assert not lease.transferred
    assert wrapper.on_aclose is None


@pytest.mark.asyncio
async def test_leased_async_stream_cancellation_closes_upstream_before_lease_release() -> None:
    from litellm.router_rust.invoke.streaming import _LeasedAsyncStream

    events: Final[list[str]] = []
    blocked: Final = asyncio.Event()
    gate: Final = asyncio.Event()

    class _SourceWithAsyncGen:
        def __init__(self) -> None:
            self.gen: AsyncGenerator[object, None] | None = None

        def __aiter__(self) -> AsyncIterator[object]:
            async def _gen() -> AsyncGenerator[object, None]:
                try:
                    yield "chunk-1"
                    blocked.set()
                    await gate.wait()
                    yield "chunk-2"
                finally:
                    events.append("upstream_finally")

            self.gen = _gen()
            return self.gen

        async def aclose(self) -> None:
            assert self.gen is not None
            events.append(f"source_aclose:running={self.gen.ag_running}")
            await self.gen.aclose()

    source: Final = _SourceWithAsyncGen()
    stream: Final = _LeasedAsyncStream(source)

    async def release_lease() -> None:
        events.append("lease_released")

    stream.async_stream_cleanup.set_async_stream_close_callback(release_lease)

    assert await anext(stream) == "chunk-1"
    reader: Final = asyncio.create_task(anext(stream))
    await blocked.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader

    assert events == ["upstream_finally", "source_aclose:running=False", "lease_released"]


def test_leased_async_stream_second_sync_close_without_running_loop_is_idempotent() -> None:
    from litellm.router_rust.invoke.streaming import _LeasedAsyncStream

    events: Final[list[str]] = []

    class _Source:
        async def __aiter__(self) -> AsyncIterator[object]:
            yield "chunk-1"

        async def aclose(self) -> None:
            events.append("source_aclose")

    stream: Final = _LeasedAsyncStream(_Source())

    async def release_lease() -> None:
        events.append("lease_released")

    stream.async_stream_cleanup.set_async_stream_close_callback(release_lease)
    stream.close()
    stream.close()
    assert events == ["source_aclose", "lease_released"]


def _chat_chunk(**delta: str) -> ModelResponseStream:
    return ModelResponseStream(model="claude", choices=[StreamingChoices(index=0, delta=Delta(**delta))])


class _HeldChunks:
    def __init__(
        self, before: tuple[ModelResponseStream, ...], release: threading.Event, then_fails: bool = False
    ) -> None:
        self.waiting: Final = threading.Event()
        self.closed: Final = threading.Event()
        self._release: Final = release
        self._items: Final = self._chunks(before, then_fails)

    def _chunks(self, before: tuple[ModelResponseStream, ...], then_fails: bool) -> Iterator[ModelResponseStream]:
        yield from before
        self.waiting.set()
        _ = self._release.wait(timeout=5)
        if then_fails:
            raise RuntimeError("upstream broke")
        yield _chat_chunk(content="late")

    def __iter__(self) -> "_HeldChunks":
        return self

    def __next__(self) -> ModelResponseStream:
        return next(self._items)

    def close(self) -> None:
        self.closed.set()


def _chat_attempt(stream_attempt: StreamAttempt, caller: bool = False) -> StreamAttempt:
    request: Final = MappingProxyType(
        {"stream": True, "model": "claude", **({"client_side_stream_ttft_timeout": True} if caller else {})}
    )
    return replace(stream_attempt, op="completion", kwargs=request, request=request)


def _cached_chat_stream(source: object, fetch: object = None, provider: str = "cached_response") -> CustomStreamWrapper:
    return CustomStreamWrapper(
        completion_stream=source,
        model="claude",
        custom_llm_provider=provider,
        make_call=fetch,
        logging_obj=Logging(
            model="claude",
            messages=[],
            stream=True,
            call_type="completion",
            start_time=datetime(2026, 1, 1),
            litellm_call_id="first-output",
            function_id="first-output",
            supports_correlation_logging=False,
        ),
    )


def _deadline_in(stream_attempt: StreamAttempt, seconds: float) -> SyncFirstOutputDeadline:
    return _sync_first_output_deadline_in(_chat_attempt(stream_attempt), seconds)


@pytest.mark.parametrize(
    "phase, caller",
    (
        ("reading", False),
        ("reading", True),
        ("reading_then_fails", False),
        ("held", False),
        ("fetching", False),
        ("already_expired", False),
    ),
    ids=(
        "reading",
        "reading-caller-deadline",
        "reading-then-fails",
        "held-before-reading",
        "fetching",
        "already-expired",
    ),
)
def test_a_sync_chat_stream_missing_its_first_output_deadline_raises_a_marked_timeout_and_closes_when_its_read_returns(
    stream_attempt: StreamAttempt, phase: str, caller: bool
) -> None:
    release: Final = threading.Event()
    held: Final = _HeldChunks(
        (_chat_chunk(role="assistant"),) if phase == "held" else (), release, then_fails=phase == "reading_then_fails"
    )
    fetched: Final = threading.Event()

    def fetch(*, client: object) -> _HeldChunks:
        fetched.set()
        _ = release.wait(timeout=5)
        return held

    stream: Final = _cached_chat_stream(None, fetch) if phase == "fetching" else _cached_chat_stream(held)
    deadline: Final = _deadline_in(stream_attempt, -1 if phase == "already_expired" else 0.5)

    with pytest.raises(litellm.Timeout, match="stream_ttft_timeout") as raised:
        open_attempt_stream_sync(_chat_attempt(stream_attempt, caller), stream, deadline)

    assert is_stream_ttft_expiry(raised.value)
    assert getattr(raised.value, "stream_ttft_client_side", None) is caller
    if phase == "already_expired":
        assert held.closed.is_set()
        assert not fetched.is_set()
        return
    if phase != "held":
        assert not held.closed.is_set()
    release.set()
    assert held.closed.wait(timeout=5)


def _generator_over(chunks: _HeldChunks) -> Generator[ModelResponseStream]:
    try:
        yield from chunks
    finally:
        chunks.close()


def test_a_sync_completion_stream_handed_back_as_a_plain_generator_misses_its_first_output_deadline_then_closes_it(
    stream_attempt: StreamAttempt,
) -> None:
    release: Final = threading.Event()
    held: Final = _HeldChunks((_chat_chunk(role="assistant"),), release)

    with pytest.raises(litellm.Timeout, match="stream_ttft_timeout") as raised:
        open_attempt_stream_sync(
            _chat_attempt(stream_attempt), _generator_over(held), _deadline_in(stream_attempt, 0.5)
        )

    assert is_stream_ttft_expiry(raised.value)
    assert not held.closed.is_set()
    release.set()
    assert held.closed.wait(timeout=5)


def test_a_sync_completion_stream_handed_back_as_a_plain_generator_in_time_keeps_every_chunk(
    stream_attempt: StreamAttempt,
) -> None:
    chunks: Final = (_chat_chunk(role="assistant"), _chat_chunk(content="hi"), _chat_chunk(content=" there"))
    stream: Final = open_attempt_stream_sync(
        _chat_attempt(stream_attempt), (chunk for chunk in chunks), _deadline_in(stream_attempt, 5)
    )

    assert isinstance(stream, Iterator)
    assert tuple(stream) == chunks


@pytest.mark.parametrize("chunks_read", (0, 2), ids=("unread", "after-the-first-output"))
def test_a_sync_completion_stream_handed_back_as_a_plain_generator_closes_it_when_the_caller_stops_early(
    stream_attempt: StreamAttempt, chunks_read: int
) -> None:
    held: Final = _HeldChunks((_chat_chunk(role="assistant"), _chat_chunk(content="hi")), threading.Event())
    stream: Final = open_attempt_stream_sync(
        _chat_attempt(stream_attempt), _generator_over(held), _deadline_in(stream_attempt, 5)
    )
    assert isinstance(stream, Iterator)
    for _ in range(chunks_read):
        _ = next(stream)

    close_if_supported(stream)

    assert held.closed.is_set()


class _ConnectionBody(httpx.SyncByteStream):
    def __init__(self, connection: socket.socket) -> None:
        self._connection: Final = connection
        self.closed: Final = threading.Event()
        self.reading: Final = threading.Event()

    def __iter__(self) -> Iterator[bytes]:
        self.reading.set()
        while chunk := self._connection.recv(65536):
            yield chunk

    def close(self) -> None:
        self.closed.set()


class _ConnectionStream(httpcore.NetworkStream):
    def __init__(self, connection: socket.socket) -> None:
        self._connection: Final = connection

    def get_extra_info(self, info: str) -> object:
        return self._connection if info == "socket" else None


def _response_over(
    body: _ConnectionBody, connection: socket.socket | None, http_version: bytes = b"HTTP/1.1"
) -> httpx.Response:
    return httpx.Response(
        200,
        stream=body,
        request=httpx.Request("POST", "http://upstream/chat/completions"),
        extensions={"http_version": http_version}
        | ({} if connection is None else {"network_stream": _ConnectionStream(connection)}),
    )


def _http_handler_iterator(response: httpx.Response) -> BaseModelResponseIterator:
    iterator: Final = BaseModelResponseIterator(iter_sse_lines(response.iter_text()), sync_stream=True)
    iterator.http_response = response
    return iterator


def _openai_sdk_stream(response: httpx.Response) -> Stream[ChatCompletionChunk]:
    return Stream(cast_to=ChatCompletionChunk, response=response, client=OpenAI(api_key="fake"))


def _anthropic_iterator(response: httpx.Response) -> AnthropicStreamIterator:
    return AnthropicStreamIterator(
        streaming_response=iter_sse_lines(response.iter_text()), sync_stream=True, response=response
    )


def _bedrock_invoke_stream(response: httpx.Response) -> SyncStreamThatClosesItsResponse[bytes]:
    return SyncStreamThatClosesItsResponse(response.iter_bytes(), response)


@pytest.mark.parametrize(
    "source_over",
    (
        _openai_sdk_stream,
        _anthropic_iterator,
        _http_handler_iterator,
        _bedrock_invoke_stream,
    ),
    ids=("openai-sdk", "anthropic", "http-handler", "bedrock-invoke"),
)
def test_a_sync_chat_stream_cut_at_its_first_output_deadline_shuts_down_its_silent_connection(
    stream_attempt: StreamAttempt, source_over: Callable[[httpx.Response], object]
) -> None:
    upstream, connection = socket.socketpair()
    with upstream, connection:
        body: Final = _ConnectionBody(connection)

        with pytest.raises(litellm.Timeout, match="stream_ttft_timeout"):
            open_attempt_stream_sync(
                _chat_attempt(stream_attempt),
                _cached_chat_stream(source_over(_response_over(body, connection))),
                _deadline_in(stream_attempt, 0.3),
            )
        readable, _, _ = select.select([upstream], [], [], 2)

        assert readable, "the connection stays open 2s past the 0.3s deadline while its upstream is silent"
        assert upstream.recv(1) == b""
        assert body.closed.wait(timeout=2)


def test_a_sync_chat_stream_interrupted_before_its_first_output_shuts_down_its_silent_connection(
    stream_attempt: StreamAttempt,
) -> None:
    upstream, connection = socket.socketpair()
    main_thread: Final = threading.main_thread().ident
    assert main_thread is not None
    with upstream, connection:
        body: Final = _ConnectionBody(connection)
        attempt: Final = _chat_attempt(stream_attempt)
        stream: Final = _cached_chat_stream(_openai_sdk_stream(_response_over(body, connection)))
        deadline: Final = _deadline_in(stream_attempt, 30)

        def interrupt_once_the_read_began() -> None:
            assert body.reading.wait(timeout=30), "the stream's first read never began"
            signal.pthread_kill(main_thread, signal.SIGINT)

        interrupt: Final = threading.Thread(target=interrupt_once_the_read_began)
        interrupt.start()

        with pytest.raises(KeyboardInterrupt):
            open_attempt_stream_sync(attempt, stream, deadline)
        interrupt.join()
        readable, _, _ = select.select([upstream], [], [], 2)

        assert readable, "the connection stays open after Ctrl+C while its upstream is silent"
        assert upstream.recv(1) == b""
        assert body.closed.wait(timeout=2)


def test_a_ctrl_c_that_does_not_wake_a_waiting_sync_chat_stream_still_shuts_down_its_silent_connection(
    stream_attempt: StreamAttempt,
) -> None:
    upstream, connection = socket.socketpair()
    closed_while_silent: Final = queue.SimpleQueue[bool]()
    with upstream, connection:
        body: Final = _ConnectionBody(connection)
        stream: Final = _cached_chat_stream(_openai_sdk_stream(_response_over(body, connection)))

        def interrupt_without_waking_the_main_thread() -> None:
            assert body.reading.wait(timeout=30), "the stream's first read never began"
            time.sleep(0.2)
            signal.pthread_kill(threading.get_ident(), signal.SIGINT)
            closed_while_silent.put(body.closed.wait(timeout=30))
            upstream.shutdown(socket.SHUT_RDWR)

        interrupt: Final = threading.Thread(target=interrupt_without_waking_the_main_thread)
        interrupt.start()

        with pytest.raises(KeyboardInterrupt):
            open_attempt_stream_sync(_chat_attempt(stream_attempt), stream, _deadline_in(stream_attempt, 3600))
        interrupt.join()

        assert closed_while_silent.get_nowait(), "the stream ignores Ctrl+C while its upstream is silent"


@dataclass(frozen=True, kw_only=True)
class _DueOnceReading(FirstOutputDue):
    reading: threading.Event

    @property
    def at(self) -> float:
        return 0.0 if self.reading.is_set() else time.monotonic() + 5


def test_a_sync_chat_stream_interrupted_as_its_first_output_deadline_passes_shuts_down_its_silent_connection(
    stream_attempt: StreamAttempt,
) -> None:
    def interrupt_as_the_read_is_given_up(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is concurrent.futures.Future.cancel.__code__:
            sys.setprofile(None)
            signal.raise_signal(signal.SIGINT)

    upstream, connection = socket.socketpair()
    with upstream, connection:
        body: Final = _ConnectionBody(connection)
        stream: Final = _cached_chat_stream(_openai_sdk_stream(_response_over(body, connection)))
        missed: Final = _deadline_in(stream_attempt, 3600).due.missed
        deadline: Final = SyncFirstOutputDeadline(
            seconds=3600, due=_DueOnceReading(seconds=3600, missed=missed, reading=body.reading)
        )
        sys.setprofile(interrupt_as_the_read_is_given_up)
        try:
            with pytest.raises(KeyboardInterrupt):
                open_attempt_stream_sync(_chat_attempt(stream_attempt), stream, deadline)
        finally:
            sys.setprofile(None)
        readable, _, _ = select.select([upstream], [], [], 30)

        assert readable, "the connection stays open after a Ctrl+C that arrives as the deadline passes"
        assert upstream.recv(1) == b""
        assert body.closed.wait(timeout=30)


def _provider_client_over(connection: socket.socket) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=_ConnectionBody(connection), extensions={"network_stream": _ConnectionStream(connection)}
        )

    return httpx.Client(transport=httpx.MockTransport(answer), event_hooks=first_output_deadline_hooks())


def _provider_lines(provider_client: httpx.Client, reads_first_line: bool) -> Iterator[ModelResponseStream]:
    response: Final = provider_client.send(provider_client.build_request("POST", "http://upstream/stream"), stream=True)
    lines: Final = response.iter_lines()
    first: Final = (next(lines),) if reads_first_line else ()
    return (_chat_chunk(content=line) for line in itertools.chain(first, lines))


def _build_stream_models_once() -> None:
    _ = _cached_chat_stream(iter(()))


@pytest.mark.parametrize(
    "opened_by, reads_first_line",
    (("call", False), ("fetch", False), ("call", True), ("fetch", True)),
    ids=("opened-by-the-call", "fetched-after-the-call", "read-by-the-call", "read-by-the-fetch"),
)
def test_a_sync_chat_stream_cut_at_its_first_output_deadline_shuts_down_a_connection_its_provider_iterator_hides(
    stream_attempt: StreamAttempt, opened_by: str, reads_first_line: bool
) -> None:
    upstream, connection = socket.socketpair()
    with upstream, connection, _provider_client_over(connection) as provider_client:
        attempt: Final = _chat_attempt(stream_attempt)
        _build_stream_models_once()
        deadline: Final = _deadline_in(stream_attempt, 5)

        def call() -> CustomStreamWrapper:
            if opened_by == "fetch":
                return _cached_chat_stream(None, lambda *, client: _provider_lines(provider_client, reads_first_line))
            return _cached_chat_stream(_provider_lines(provider_client, reads_first_line))

        answered: Final = answered_before_sync(call, deadline, attempt)
        if isinstance(answered, CustomStreamWrapper):
            with pytest.raises(litellm.Timeout, match="stream_ttft_timeout"):
                open_attempt_stream_sync(attempt, answered, deadline)
        else:
            assert opened_by == "call" and reads_first_line, answered
        readable, _, _ = select.select([upstream], [], [], 2)

        assert readable, "the connection stays open 2s past the 5s deadline while its upstream is silent"
        assert upstream.recv(1) == b""


class _NeedsAHuman(Exception):
    pass


def _logs_in_then_reads_its_deadline(login_ran_on: "queue.SimpleQueue[threading.Thread]", seconds: float) -> object:
    def log_in() -> str:
        login_ran_on.put(threading.current_thread())
        time.sleep(seconds)
        return "token"

    if not can_block_current_thread():
        raise _NeedsAHuman
    token: Final = wait_for_a_human(log_in)
    probe: Final = ValueError(token)
    return first_output_miss_or(probe) is probe


def test_a_sync_call_that_stops_for_a_human_runs_that_step_on_its_waiting_main_thread_and_is_not_cut_after_it(
    stream_attempt: StreamAttempt,
) -> None:
    login_ran_on: Final = queue.SimpleQueue[threading.Thread]()

    answered: Final = answered_before_sync(
        lambda: _logs_in_then_reads_its_deadline(login_ran_on, 0.6), _deadline_in(stream_attempt, 0.2), stream_attempt
    )

    assert answered is True
    assert login_ran_on.get_nowait() is threading.main_thread()


@dataclass(frozen=True, kw_only=True)
class _DueWhileAHumanIsAsked(FirstOutputDue):
    asking: threading.Event

    @property
    def at(self) -> float:
        return 0.0 if self.asking.is_set() else time.monotonic() + 3600

    def restart(self) -> None:
        self.asking.clear()
        super().restart()


@pytest.mark.parametrize("logs_in_while", ("calling", "fetching"))
def test_a_sync_chat_stream_that_stopped_for_a_human_past_its_first_output_deadline_streams_its_answer(
    stream_attempt: StreamAttempt, logs_in_while: str
) -> None:
    upstream, connection = socket.socketpair()
    with upstream, connection, _provider_client_over(connection) as provider_client:
        attempt: Final = _chat_attempt(stream_attempt)
        asking: Final = threading.Event()
        missed: Final = _deadline_in(stream_attempt, 3600).due.missed
        deadline: Final = SyncFirstOutputDeadline(
            seconds=3600, due=_DueWhileAHumanIsAsked(seconds=3600, missed=missed, asking=asking)
        )

        def logged_in_lines() -> Iterator[ModelResponseStream]:
            if not can_block_current_thread():
                raise _NeedsAHuman
            _ = wait_for_a_human(asking.set)
            return _provider_lines(provider_client, reads_first_line=False)

        def call() -> CustomStreamWrapper:
            if logs_in_while == "fetching":
                return _cached_chat_stream(None, lambda *, client: logged_in_lines())
            return _cached_chat_stream(logged_in_lines())

        upstream.sendall(b"hi\n")
        upstream.shutdown(socket.SHUT_WR)
        stream: Final = open_attempt_stream_sync(attempt, answered_before_sync(call, deadline, attempt), deadline)
        assert isinstance(stream, Iterator)

        assert "hi" in tuple(chunk.choices[0].delta.content for chunk in cast(Iterator[ModelResponseStream], stream))


class _LoginFailed(Exception):
    pass


def test_a_sync_call_whose_human_step_fails_after_its_deadline_raises_that_failure_and_not_a_timeout(
    stream_attempt: StreamAttempt,
) -> None:
    def log_in() -> str:
        time.sleep(0.6)
        raise _LoginFailed

    def call() -> str:
        if not can_block_current_thread():
            raise _NeedsAHuman
        return wait_for_a_human(log_in)

    with pytest.raises(_LoginFailed):
        _ = answered_before_sync(call, _deadline_in(stream_attempt, 0.2), stream_attempt)


def test_a_sync_call_held_after_a_human_step_that_ended_past_its_deadline_is_cut_one_full_deadline_after_that_step(
    stream_attempt: StreamAttempt,
) -> None:
    seconds: Final = 0.3
    logged_in_at: Final = queue.SimpleQueue[float]()
    released: Final = threading.Event()

    def log_in() -> None:
        time.sleep(seconds * 2)
        logged_in_at.put(time.monotonic())

    def call() -> str:
        if not can_block_current_thread():
            raise _NeedsAHuman
        wait_for_a_human(log_in)
        _ = released.wait(timeout=5)
        return "answered after the hold"

    try:
        answered: Final = answered_before_sync(call, _deadline_in(stream_attempt, seconds), stream_attempt)
        cut_after: Final = time.monotonic() - logged_in_at.get_nowait()
    finally:
        released.set()

    assert isinstance(answered, FirstOutputMissed), answered
    assert seconds - 0.05 <= cut_after < seconds + 1, f"cut {cut_after:.2f}s after the human step, not {seconds}s"


def test_a_sync_call_on_a_worker_thread_still_cannot_stop_for_a_human(stream_attempt: StreamAttempt) -> None:
    login_ran_on: Final = queue.SimpleQueue[threading.Thread]()
    worker: Final = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    with worker, pytest.raises(_NeedsAHuman):
        worker.submit(
            answered_before_sync,
            lambda: _logs_in_then_reads_its_deadline(login_ran_on, 0),
            _deadline_in(stream_attempt, 5),
            stream_attempt,
        ).result()
    assert login_ran_on.empty()


def test_a_sync_call_that_asks_for_a_human_after_its_deadline_passed_is_cut_and_never_asks(
    stream_attempt: StreamAttempt,
) -> None:
    login_ran_on: Final = queue.SimpleQueue[threading.Thread]()
    asked: Final = queue.SimpleQueue[BaseException | object]()

    def call() -> object:
        time.sleep(0.5)
        try:
            outcome: Final = _logs_in_then_reads_its_deadline(login_ran_on, 0)
        except BaseException as error:
            asked.put(error)
            raise
        asked.put(outcome)
        return outcome

    answered: Final = answered_before_sync(call, _deadline_in(stream_attempt, 0.2), stream_attempt)

    assert isinstance(answered, FirstOutputMissed)
    assert isinstance(asked.get(timeout=5), httpx.TimeoutException)
    assert login_ran_on.empty()


def test_a_sync_call_interrupted_before_it_asks_for_a_human_never_asks(stream_attempt: StreamAttempt) -> None:
    login_ran_on: Final = queue.SimpleQueue[threading.Thread]()
    asked: Final = queue.SimpleQueue[BaseException | object]()
    main_thread: Final = threading.main_thread().ident
    assert main_thread is not None
    interrupt: Final = threading.Timer(0.2, signal.pthread_kill, (main_thread, signal.SIGINT))
    interrupted: Final = threading.Event()

    def call() -> object:
        interrupt.start()
        _ = interrupted.wait(timeout=30)
        try:
            outcome: Final = _logs_in_then_reads_its_deadline(login_ran_on, 0)
        except BaseException as error:
            asked.put(error)
            raise
        asked.put(outcome)
        return outcome

    with pytest.raises(KeyboardInterrupt):
        answered_before_sync(call, _deadline_in(stream_attempt, 30), stream_attempt)
    interrupted.set()
    interrupt.join()

    assert isinstance(asked.get(timeout=5), httpx.TimeoutException)
    assert login_ran_on.empty()


@pytest.mark.parametrize("seconds", (1e10, 1e300))
def test_a_sync_stream_answers_under_a_first_output_deadline_too_long_for_a_thread_wait(
    stream_attempt: StreamAttempt, seconds: float
) -> None:
    answered: Final = answered_before_sync(lambda: "answer", _deadline_in(stream_attempt, seconds), stream_attempt)

    assert answered == "answer"


def test_a_sync_chat_stream_first_read_after_its_first_output_deadline_shuts_down_a_connection_its_call_opened(
    stream_attempt: StreamAttempt,
) -> None:
    upstream, connection = socket.socketpair()
    with upstream, connection, _provider_client_over(connection) as provider_client:
        attempt: Final = _chat_attempt(stream_attempt)
        deadline: Final = _deadline_in(stream_attempt, 1)
        passed_at: Final = time.monotonic() + 1
        answered: Final = answered_before_sync(
            lambda: _cached_chat_stream(_provider_lines(provider_client, reads_first_line=False)), deadline, attempt
        )
        assert isinstance(answered, CustomStreamWrapper), answered
        time.sleep(max(0.0, passed_at - time.monotonic()))

        with pytest.raises(litellm.Timeout, match="stream_ttft_timeout"):
            open_attempt_stream_sync(attempt, answered, deadline)
        readable, _, _ = select.select([upstream], [], [], 2)

        assert readable, "the connection stays open 2s past the deadline while its upstream is silent"
        assert upstream.recv(1) == b""


@pytest.mark.parametrize("http2", (False, True), ids=("unreachable", "shared-by-http2-streams"))
def test_a_sync_chat_stream_cut_at_its_first_output_deadline_without_a_connection_of_its_own_closes_on_its_next_read(
    stream_attempt: StreamAttempt, http2: bool
) -> None:
    upstream, connection = socket.socketpair()
    with upstream, connection:
        body: Final = _ConnectionBody(connection)
        response: Final = _response_over(body, connection, b"HTTP/2") if http2 else _response_over(body, None)

        with pytest.raises(litellm.Timeout, match="stream_ttft_timeout"):
            open_attempt_stream_sync(
                _chat_attempt(stream_attempt),
                _cached_chat_stream(_openai_sdk_stream(response)),
                _deadline_in(stream_attempt, 0.3),
            )
        upstream.settimeout(0.3)

        with pytest.raises(TimeoutError):
            upstream.recv(1)
        assert not body.closed.is_set()
        upstream.sendall(
            b'data: {"id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": []}\n\n'
        )
        assert body.closed.wait(timeout=2)


def test_a_sync_chat_stream_whose_first_output_arrived_leaves_no_response_held_by_its_first_output_deadline(
    stream_attempt: StreamAttempt,
) -> None:
    upstream, connection = socket.socketpair()
    with upstream, connection, _provider_client_over(connection) as provider_client:
        attempt: Final = _chat_attempt(stream_attempt)
        deadline: Final = _deadline_in(stream_attempt, 60)
        opened: Final = queue.SimpleQueue["weakref.ref[httpx.Response]"]()

        def call() -> CustomStreamWrapper:
            response: Final = provider_client.send(
                provider_client.build_request("POST", "http://upstream/stream"), stream=True
            )
            opened.put(weakref.ref(response))
            return _cached_chat_stream(
                SyncStreamThatClosesItsResponse((_chat_chunk(content=line) for line in response.iter_lines()), response)
            )

        upstream.sendall(b"hi\n")
        upstream.shutdown(socket.SHUT_WR)
        stream: Final = open_attempt_stream_sync(attempt, answered_before_sync(call, deadline, attempt), deadline)
        assert isinstance(stream, Iterator)
        streamed: Final = tuple(chunk.choices[0].delta.content for chunk in cast(Iterator[ModelResponseStream], stream))
        del stream
        _ = gc.collect()

        assert "hi" in streamed
        assert opened.get_nowait()() is None


def _upstream_broke() -> Iterator[ModelResponseStream]:
    raise RuntimeError("upstream broke")
    yield _chat_chunk(content="never")


def _streamed(
    stream_attempt: StreamAttempt, source: CustomStreamWrapper, deadline: SyncFirstOutputDeadline | None
) -> object:
    try:
        stream: Final = open_attempt_stream_sync(_chat_attempt(stream_attempt), source, deadline)
        assert isinstance(stream, Iterator)
        return tuple(
            (chunk.choices[0].delta.role, chunk.choices[0].delta.content, chunk.choices[0].finish_reason)
            for chunk in cast(Iterator[ModelResponseStream], stream)
        )
    except litellm.APIConnectionError as error:
        return (type(error), str(error).splitlines()[0])


@pytest.mark.parametrize(
    "make_source",
    (
        lambda: _cached_chat_stream(
            iter((_chat_chunk(role="assistant"), _chat_chunk(content="hi"), _chat_chunk(content=" there")))
        ),
        lambda: _cached_chat_stream(iter((_chat_chunk(role="assistant"),))),
        lambda: _cached_chat_stream(iter(())),
        lambda: _cached_chat_stream("hello there", provider="petals"),
        lambda: _cached_chat_stream(_upstream_broke()),
    ),
    ids=("output-after-held-chunks", "ends-before-output", "empty", "whole-text-source", "fails-before-output"),
)
def test_a_sync_chat_stream_under_a_first_output_deadline_streams_what_it_streams_without_one(
    stream_attempt: StreamAttempt, make_source: Callable[[], CustomStreamWrapper]
) -> None:
    unbounded: Final = _streamed(stream_attempt, make_source(), None)
    assert unbounded
    assert _streamed(stream_attempt, make_source(), _deadline_in(stream_attempt, 60)) == unbounded


def test_a_sync_chat_stream_without_a_first_output_deadline_opens_on_its_first_chunk(
    stream_attempt: StreamAttempt,
) -> None:
    release: Final = threading.Event()
    held: Final = _HeldChunks((_chat_chunk(role="assistant"),), release)
    stream: Final = open_attempt_stream_sync(_chat_attempt(stream_attempt), _cached_chat_stream(held), None)
    assert isinstance(stream, Iterator)
    assert not held.waiting.is_set()
    release.set()
    contents: Final = tuple(chunk.choices[0].delta.content for chunk in stream)
    assert contents[:2] == (None, "late")


class _ChunksHeldUntilReleased:
    def __init__(self, release: threading.Event, closed: threading.Event) -> None:
        self._release: Final = release
        self._closed: Final = closed
        self._items: Final = self._chunks()

    def _chunks(self) -> Iterator[GenericStreamingChunk]:
        _ = self._release.wait(timeout=2)
        yield GenericStreamingChunk(text="primary", is_finished=True, finish_reason="stop", index=0)

    def __iter__(self) -> "_ChunksHeldUntilReleased":
        return self

    def __next__(self) -> GenericStreamingChunk:
        return next(self._items)

    def close(self) -> None:
        self._closed.set()


class _ProviderHeldUntilReleased(litellm.CustomLLM):
    def __init__(self, release: threading.Event, closed: threading.Event) -> None:
        super().__init__()
        self._release: Final = release
        self._closed: Final = closed

    def streaming(self, *args: object, **kwargs: object) -> Iterator[GenericStreamingChunk]:
        return _ChunksHeldUntilReleased(self._release, self._closed)


class _ProviderAnswering(litellm.CustomLLM):
    def streaming(self, *args: object, **kwargs: object) -> Iterator[GenericStreamingChunk]:
        yield GenericStreamingChunk(text="fallback", is_finished=True, finish_reason="stop", index=0)


_WAIT_AT_MOST: Final = 10.0


def _logged_model_id(kwargs: object) -> object:
    details: Final = cast(dict[str, object], kwargs)  # cast-ok: litellm's model_call_details
    return cast(dict[str, object], details.get("standard_logging_object") or {}).get("model_id")  # cast-ok: see above


class _OutcomeLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[tuple[object, object], ...] = ()
        self.successes: tuple[object, ...] = ()
        self.success_exceptions: tuple[object, ...] = ()
        self._logged: Final = threading.Condition()

    def log_success_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        exception: Final = cast(dict[str, object], kwargs).get("exception")  # cast-ok: litellm's model_call_details
        with self._logged:
            self.successes = (*self.successes, _logged_model_id(kwargs))
            self.success_exceptions = (*self.success_exceptions, exception)
            self._logged.notify_all()

    def log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        exception: Final = cast(dict[str, object], kwargs).get("exception")  # cast-ok: litellm's model_call_details
        with self._logged:
            self.failures = (*self.failures, (_logged_model_id(kwargs), exception))
            self._logged.notify_all()

    def wait_for(self, *, failures: int, successes: int = 0) -> None:
        with self._logged:
            _ = self._logged.wait_for(
                lambda: len(self.failures) >= failures and len(self.successes) >= successes,
                timeout=_WAIT_AT_MOST,
            )


def _router_falling_back_from(
    monkeypatch: pytest.MonkeyPatch, primary: litellm.CustomLLM, outcome_log: CustomLogger, seconds: float
) -> litellm.Router:
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [
            {"provider": "ttft-held", "custom_handler": primary},
            {"provider": "ttft-answer", "custom_handler": _ProviderAnswering()},
        ],
    )
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    monkeypatch.setattr(litellm, "failure_callback", [outcome_log])
    monkeypatch.setattr(litellm, "success_callback", [outcome_log])
    custom_llm_setup()
    return litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {"model": "ttft-held/model", "stream_ttft_timeout": seconds},
                "model_info": {"id": "ttft-primary"},
            },
            {
                "model_name": "fallback",
                "litellm_params": {"model": "ttft-answer/model"},
                "model_info": {"id": "ttft-fallback"},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
        allowed_fails=100,
    )


def _request_logging(shared_logging: bool) -> dict[str, Logging]:
    if not shared_logging:
        return {}
    return {
        "litellm_logging_obj": Logging(
            model="primary",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=datetime(2026, 1, 1),
            litellm_call_id="shared-first-output",
            function_id="shared-first-output",
            supports_correlation_logging=False,
        )
    }


def _streamed_text(stream: object) -> str:
    assert isinstance(stream, CustomStreamWrapper), stream
    return "".join(chunk.choices[0].delta.content or "" for chunk in stream)


@pytest.mark.parametrize("shared_logging", (False, True), ids=("own-logging", "shared-logging"))
def test_a_sync_router_stream_past_its_first_output_deadline_is_logged_and_counted_once_and_served_by_the_fallback(
    monkeypatch: pytest.MonkeyPatch, shared_logging: bool
) -> None:
    release: Final = threading.Event()
    closed: Final = threading.Event()
    outcome_log: Final = _OutcomeLog()
    router: Final = _router_falling_back_from(
        monkeypatch, _ProviderHeldUntilReleased(release, closed), outcome_log, 0.5
    )

    stream: Final = router.completion(
        model="primary", messages=[{"role": "user", "content": "hi"}], stream=True, **_request_logging(shared_logging)
    )
    text: Final = _streamed_text(stream)
    outcome_log.wait_for(failures=1, successes=1)

    assert text == "fallback"
    assert tuple((model_id, type(error)) for model_id, error in outcome_log.failures) == (
        ("ttft-primary", litellm.Timeout),
    )
    assert is_stream_ttft_expiry(cast(BaseException, outcome_log.failures[0][1]))  # cast-ok: checked above
    assert outcome_log.successes == ("ttft-fallback",)
    assert outcome_log.success_exceptions == (None,)
    assert router.health().failures_this_minute("ttft-primary") == 1
    release.set()
    assert closed.wait(timeout=_WAIT_AT_MOST)
    assert len(outcome_log.failures) == 1


class _ProviderHoldingItsAnswer(litellm.CustomLLM):
    def __init__(self, release: threading.Event, fails_late: bool) -> None:
        super().__init__()
        self._release: Final = release
        self._fails_late: Final = fails_late
        self.closed: Final = threading.Event()
        self.answered: Final = threading.Event()
        self.callers: Final = queue.SimpleQueue[threading.Thread]()

    def streaming(self, *args: object, **kwargs: object) -> Iterator[GenericStreamingChunk]:
        self.callers.put(threading.current_thread())
        _ = self._release.wait(timeout=_WAIT_AT_MOST)
        self.answered.set()
        if self._fails_late:
            raise RuntimeError("upstream broke after the deadline")
        return _ChunksHeldUntilReleased(self._release, self.closed)


@pytest.mark.parametrize("fails_late", (False, True), ids=("late-answer", "late-error"))
@pytest.mark.parametrize("shared_logging", (False, True), ids=("own-logging", "shared-logging"))
def test_a_sync_router_call_answering_after_its_first_output_deadline_logs_one_primary_failure_and_closes_it(
    monkeypatch: pytest.MonkeyPatch, shared_logging: bool, fails_late: bool
) -> None:
    release: Final = threading.Event()
    held: Final = _ProviderHoldingItsAnswer(release, fails_late)
    outcome_log: Final = _OutcomeLog()
    router: Final = _router_falling_back_from(monkeypatch, held, outcome_log, 0.2)
    request_logging: Final = _request_logging(shared_logging)

    stream: Final = router.completion(
        model="primary", messages=[{"role": "user", "content": "hi"}], stream=True, **request_logging
    )
    text: Final = _streamed_text(stream)
    answered_by_then: Final = held.answered.is_set()
    logged_by_then: Final = tuple((model_id, type(error)) for model_id, error in outcome_log.failures)
    fallback_first_output_at: Final = tuple(logging.completion_start_time for logging in request_logging.values())
    release.set()
    held_call: Final = held.callers.get(timeout=_WAIT_AT_MOST)
    held_call.join(timeout=_WAIT_AT_MOST)
    outcome_log.wait_for(failures=1, successes=1)

    assert text == "fallback"
    assert not answered_by_then, "the fallback was served only after the held primary answered"
    assert logged_by_then == ((("ttft-primary", litellm.Timeout),) if shared_logging else ())
    assert router.health().failures_this_minute("ttft-primary") == 1
    assert not held_call.is_alive()
    assert held.closed.is_set() is not fails_late
    assert tuple(model_id for model_id, _ in outcome_log.failures) == ("ttft-primary",)
    assert is_stream_ttft_expiry(cast(BaseException, outcome_log.failures[0][1]))  # cast-ok: see above
    assert outcome_log.successes == ("ttft-fallback",)
    assert outcome_log.success_exceptions == (None,)
    assert tuple(logging.completion_start_time for logging in request_logging.values()) == fallback_first_output_at


class _CallbackSendingARequest(CustomLogger):
    def __init__(self, callback_client: httpx.Client) -> None:
        super().__init__()
        self._callback_client: Final = callback_client
        self.sent: Final = queue.SimpleQueue[str]()

    def log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        try:
            response: Final = self._callback_client.post("http://callback.test/log", json={})
        except httpx.HTTPError as error:
            self.sent.put(type(error).__name__)
            return
        self.sent.put(str(response.status_code))


def test_a_failure_callback_sending_a_request_after_a_sync_router_calls_first_output_deadline_gets_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release: Final = threading.Event()
    callback_client: Final = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200)), event_hooks=first_output_deadline_hooks()
    )
    callback: Final = _CallbackSendingARequest(callback_client)
    router: Final = _router_falling_back_from(monkeypatch, _ProviderHoldingItsAnswer(release, True), callback, 0.2)

    text: Final = _streamed_text(
        router.completion(model="primary", messages=[{"role": "user", "content": "hi"}], stream=True)
    )
    release.set()

    assert text == "fallback"
    assert callback.sent.get(timeout=_WAIT_AT_MOST) == "200"


class _AsyncFailureLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[tuple[object, object], ...] = ()
        self.logged: Final = asyncio.Event()

    async def async_log_failure_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        details: Final = cast(dict[str, object], kwargs)  # cast-ok: litellm's model_call_details
        payload: Final = cast(dict[str, object], details.get("standard_logging_object") or {})  # cast-ok: see above
        self.failures = (*self.failures, (type(details.get("exception")), payload.get("prompt_tokens")))
        self.logged.set()


def _text_logging(failure_log: CustomLogger | None = None) -> Logging:
    return Logging(
        model="claude",
        messages=[],
        stream=True,
        call_type="atext_completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="text-first-output",
        function_id="text-first-output",
        supports_correlation_logging=False,
        dynamic_async_failure_callbacks=None if failure_log is None else [failure_log],
    )


def _text_attempt(
    stream_attempt: StreamAttempt, logging_obj: Logging, seconds: float
) -> tuple[StreamAttempt, FirstOutputDeadline | None]:
    request: Final = MappingProxyType(
        {"stream": True, "model": "claude", "stream_ttft_timeout": seconds, "litellm_logging_obj": logging_obj}
    )
    return (
        replace(stream_attempt, op="atext_completion", kwargs=request, request=request),
        first_output_deadline("atext_completion", request, request),
    )


def _text_stream(chunks: AsyncIterator[ModelResponseStream], logging_obj: Logging) -> TextCompletionStreamWrapper:
    chat: Final = CustomStreamWrapper(
        completion_stream=chunks, model="claude", custom_llm_provider="cached_response", logging_obj=logging_obj
    )
    return TextCompletionStreamWrapper(
        completion_stream=_AsyncTextCompletionStream(chat, "claude", "anthropic", {}),
        model="claude",
        custom_llm_provider="anthropic",
    )


@pytest.mark.asyncio
async def test_an_async_text_stream_missing_its_first_output_deadline_raises_a_marked_timeout_closes_and_logs_once(
    stream_attempt: StreamAttempt,
) -> None:
    closed: Final = asyncio.Event()

    async def held_before_output() -> AsyncIterator[ModelResponseStream]:
        try:
            yield ModelResponseStream(
                model="claude",
                choices=[StreamingChoices(index=0, delta=Delta(role="assistant"))],
                usage=Usage(prompt_tokens=7, completion_tokens=0, total_tokens=7),
            )
            await anyio.sleep_forever()
        finally:
            closed.set()

    failure_log: Final = _AsyncFailureLog()
    logging_obj: Final = _text_logging(failure_log)
    attempt, deadline = _text_attempt(stream_attempt, logging_obj, 0.05)

    with pytest.raises(litellm.Timeout, match="stream_ttft_timeout") as raised:
        await open_attempt_stream(attempt, _text_stream(held_before_output(), logging_obj), deadline)

    assert is_stream_ttft_expiry(raised.value)
    assert closed.is_set()
    with anyio.fail_after(5):
        await failure_log.logged.wait()
    assert failure_log.failures == ((litellm.Timeout, 7),)


@pytest.mark.asyncio
async def test_an_async_text_stream_under_a_first_output_deadline_opens_once_its_output_arrives_and_streams_it_all(
    stream_attempt: StreamAttempt,
) -> None:
    output_read: Final = asyncio.Event()

    async def output_after_a_held_chunk() -> AsyncIterator[ModelResponseStream]:
        yield _chat_chunk(role="assistant")
        output_read.set()
        yield _chat_chunk(content="hi")
        yield _chat_chunk(content=" there")

    async def texts(stream: object) -> tuple[tuple[object, object], ...]:
        assert isinstance(stream, TextCompletionStreamWrapper)
        return tuple([(chunk.choices[0].text, chunk.choices[0].finish_reason) async for chunk in stream])

    unbounded: Final = await texts(
        await open_attempt_stream(
            replace(stream_attempt, op="atext_completion"),
            _text_stream(output_after_a_held_chunk(), _text_logging()),
            None,
        )
    )
    output_read.clear()
    logging_obj: Final = _text_logging()
    attempt, deadline = _text_attempt(stream_attempt, logging_obj, 60)
    opened: Final = await open_attempt_stream(attempt, _text_stream(output_after_a_held_chunk(), logging_obj), deadline)

    assert output_read.is_set()
    assert await texts(opened) == unbounded


@pytest.mark.asyncio
async def test_an_async_text_stream_failing_before_its_first_output_under_a_deadline_fails_its_attempt(
    stream_attempt: StreamAttempt,
) -> None:
    async def fails_before_output() -> AsyncIterator[ModelResponseStream]:
        yield _chat_chunk(role="assistant")
        raise RuntimeError("upstream broke")

    logging_obj: Final = _text_logging()
    attempt, deadline = _text_attempt(stream_attempt, logging_obj, 60)

    with pytest.raises(litellm.APIConnectionError, match="upstream broke"):
        await open_attempt_stream(attempt, _text_stream(fails_before_output(), logging_obj), deadline)


@pytest.mark.asyncio
async def test_wrap_chat_stream_disconnect_after_mid_stream_fallback_exposes_fallback_billing_state() -> None:
    primary_messages: Final[list[dict[str, str]]] = [{"role": "user", "content": "Say hello"}]
    fallback_messages: Final[list[dict[str, str]]] = [
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "prefix"},
    ]
    primary_logging: Final = Logging(
        model="gpt-4o-mini",
        messages=primary_messages,
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="primary-call",
        function_id="primary-fn",
        supports_correlation_logging=False,
    )
    fallback_logging: Final = Logging(
        model="claude-sonnet-4-6",
        messages=fallback_messages,
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="fallback-call",
        function_id="fallback-fn",
        supports_correlation_logging=False,
    )

    role_chunk: Final = ModelResponseStream(
        id="chatcmpl-primary",
        model="gpt-4o-mini",
        choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content=""))],
    )
    fb_chunk_1: Final = ModelResponseStream(
        id="chatcmpl-fallback",
        model="claude-sonnet-4-6",
        choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="Hello "))],
    )
    fb_chunk_2: Final = ModelResponseStream(
        id="chatcmpl-fallback",
        model="claude-sonnet-4-6",
        choices=[StreamingChoices(index=0, delta=Delta(content="from fallback"))],
    )
    fb_chunk_3: Final = ModelResponseStream(
        id="chatcmpl-fallback",
        model="claude-sonnet-4-6",
        choices=[StreamingChoices(index=0, delta=Delta(content=" never read"))],
    )

    async def empty_async() -> AsyncGenerator[object, None]:
        if False:
            yield None

    primary_source: Final = CustomStreamWrapper(
        completion_stream=empty_async(),
        model="gpt-4o-mini",
        custom_llm_provider="openai",
        logging_obj=primary_logging,
    )
    primary_source.chunks.append(role_chunk)

    fallback_inner: Final = CustomStreamWrapper(
        completion_stream=empty_async(),
        model="claude-sonnet-4-6",
        custom_llm_provider="anthropic",
        logging_obj=fallback_logging,
    )
    fallback_inner._hidden_params = {"model_id": "dep-fallback", "api_base": "https://fallback.example/v1"}

    async def fallback_rest() -> AsyncGenerator[object, None]:
        fallback_inner.chunks.append(fb_chunk_2)
        yield fb_chunk_2
        fallback_inner.chunks.append(fb_chunk_3)
        yield fb_chunk_3

    class _FakeCore:
        enable_mid_stream_fallback_continuation: bool = False

        def __init__(self, fallback_stream: object) -> None:
            self._fallback_stream: Final = fallback_stream

        def outcome_callbacks(self, kwargs: Mapping[str, object], *, sync: bool) -> Mapping[str, bool]:
            return MappingProxyType({})

        async def report_stream_failure(
            self, logged: Mapping[str, object], callbacks: Mapping[str, bool], *, sent: Mapping[str, object]
        ) -> None:
            return None

        async def report_stream_success(
            self,
            logged: Mapping[str, object],
            last: object,
            callbacks: Mapping[str, bool],
            *,
            cached_tokens: int = 0,
        ) -> None:
            return None

        async def recover_stream(
            self,
            recovery: str,
            op: str,
            request: Mapping[str, object],
            origin: Mapping[str, object],
            failure: BaseException,
            *,
            caller_key_origin: str | None = None,
        ) -> object:
            return self._fallback_stream

    fallback_attempt: Final = StreamAttempt(
        core=cast("RustCore", _FakeCore(None)),
        op="acompletion",
        request={"model": "stream-primary", "messages": fallback_messages},
        kwargs={},
        group="stream-fallback",
        order=None,
        depth=1,
        level=1,
        deployment_id="dep-fallback",
        attempted_retries=0,
    )
    fallback_inner.chunks.append(fb_chunk_1)
    fallback_wrapped: Final = wrap_chat_stream(
        fallback_attempt,
        fallback_inner,
        _FirstChunk(chunk=fb_chunk_1, rest=fallback_rest()),
    )

    primary_attempt: Final = StreamAttempt(
        core=cast("RustCore", _FakeCore(fallback_wrapped)),
        op="acompletion",
        request={"model": "stream-primary", "messages": primary_messages},
        kwargs={},
        group="stream-primary",
        order=None,
        depth=0,
        level=0,
        deployment_id="dep-primary",
        attempted_retries=0,
    )

    async def primary_rest() -> AsyncGenerator[object, None]:
        raise MidStreamFallbackError(
            message="upstream reset after role chunk",
            model="gpt-4o-mini",
            llm_provider="openai",
            original_exception=litellm.APIConnectionError(
                message="upstream reset after role chunk",
                model="gpt-4o-mini",
                llm_provider="openai",
            ),
            generated_content="",
            is_pre_first_chunk=False,
        )
        yield None  # pragma: no cover

    wrapped: Final = wrap_chat_stream(
        primary_attempt,
        primary_source,
        _FirstChunk(chunk=role_chunk, rest=primary_rest()),
    )

    received: Final[list[object]] = []
    received.append(await anext(wrapped))
    received.append(await anext(wrapped))
    received.append(await anext(wrapped))
    await wrapped.aclose()

    assert len(received) == 3
    assert wrapped.model == "claude-sonnet-4-6"
    assert wrapped.custom_llm_provider == "anthropic"
    assert wrapped.messages == fallback_messages
    assert wrapped.chunks == [fb_chunk_1, fb_chunk_2]

    partial: Final = litellm.stream_chunk_builder(chunks=wrapped.chunks, messages=wrapped.messages)
    assert partial is not None
    assert partial.id == "chatcmpl-fallback"
    assert partial.usage is not None
    assert partial.usage.completion_tokens > 0


def _messages_frame(event: bytes, data: bytes) -> bytes:
    return b"event: " + event + b"\ndata: " + data + b"\n\n"


_OVERLOADED_FIRST_FRAME: Final = _messages_frame(
    b"error", b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
)
_CLEAN_MESSAGES_STREAM: Final = b"".join(
    (
        _messages_frame(
            b"message_start",
            b'{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
            b'"model":"claude","content":[],"usage":{"input_tokens":7,"output_tokens":0}}}',
        ),
        _messages_frame(
            b"content_block_start",
            b'{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        ),
        _messages_frame(
            b"content_block_delta",
            b'{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a clean answer"}}',
        ),
        _messages_frame(b"content_block_stop", b'{"type":"content_block_stop","index":0}'),
        _messages_frame(
            b"message_delta",
            b'{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}',
        ),
        _messages_frame(b"message_stop", b'{"type":"message_stop"}'),
    )
)
_PRIMARY_MESSAGES_BASE: Final = "https://primary-messages.example.test"
_BACKUP_MESSAGES_BASE: Final = "https://backup-messages.example.test"


class _BlocksTheFirstRetry(CustomLogger):
    def __init__(self, block: Exception) -> None:
        super().__init__()
        self.block: Final = block
        self.primary_attempts = 0  # rebind-ok: counts the primary's attempts

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if kwargs.get("api_base") != _PRIMARY_MESSAGES_BASE:
            return kwargs
        self.primary_attempts += 1
        if self.primary_attempts == 2:
            raise self.block
        return kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        GuardrailRaisedException(guardrail_name="banned-word", message="banned word"),
        ModifyResponseException(
            message="blocked by banned-word guardrail", model="primary", request_data={}, guardrail_name="banned-word"
        ),
    ],
    ids=["with_a_status", "without_a_status"],
)
async def test_a_guardrail_block_on_a_messages_stream_retry_reaches_the_caller_instead_of_a_fallback(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, block: Exception
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "anthropic_messages", python_messages.anthropic_messages)
    guardrail: Final = _BlocksTheFirstRetry(block)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    litellm.in_memory_llm_clients_cache.flush_cache()
    event_stream: Final = {"content-type": "text/event-stream"}
    primary: Final = respx_mock.post(f"{_PRIMARY_MESSAGES_BASE}/v1/messages").mock(
        side_effect=[
            httpx.Response(200, headers=event_stream, content=_OVERLOADED_FIRST_FRAME),
            httpx.Response(200, headers=event_stream, content=_CLEAN_MESSAGES_STREAM),
        ]
    )
    backup: Final = respx_mock.post(f"{_BACKUP_MESSAGES_BASE}/v1/messages").mock(
        return_value=httpx.Response(200, headers=event_stream, content=_CLEAN_MESSAGES_STREAM)
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "anthropic/claude", "api_base": api_base, "api_key": "test"},
            }
            for name, api_base in (("primary", _PRIMARY_MESSAGES_BASE), ("backup", _BACKUP_MESSAGES_BASE))
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=2,
    )

    stream: Final = await router.aanthropic_messages(
        model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
    )
    with pytest.raises(type(block)) as raised:
        _ = [chunk async for chunk in stream]

    litellm.in_memory_llm_clients_cache.flush_cache()
    assert raised.value is block
    assert (guardrail.primary_attempts, primary.call_count, backup.call_count) == (2, 1, 0)
