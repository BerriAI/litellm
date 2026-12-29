"""
Tests for deferred logging with post-call guardrails.

When post-call guardrails are configured, the async logging task is deferred
until after guardrails complete.  This ensures the StandardLoggingPayload
is built with guardrail_information populated.

Non-streaming: create_task in wrapper_async is replaced by a closure that
    the proxy fires in a try/finally after post_call_success_hook.

Streaming: CSW.__anext__ stores args on logging_obj at stream end.
    ProxyLogging._fire_deferred_stream_logging fires the closure AFTER all
    guardrail end-of-stream blocks complete. apply_guardrail guardrails are
    skipped (they already ran in unified_guardrail's streaming iterator).
"""

import asyncio
import gc
import json
import logging
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from types import MappingProxyType
from typing import Any, Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException

import litellm
import litellm.proxy.proxy_server as proxy_server
from litellm._logging import verbose_logger
from litellm.caching.caching import Cache
from litellm.cost.shared.finalization import finalize_cost
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    _hold_stream_success_until_armed,
    _release_stream_success_held_by,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeGuardrail
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.utils import ProxyLogging
from litellm.responses.mcp.parked_stream_dispatch import PARKED_DISPATCH, DeferredStreamRelease
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.caching import DEFAULT_CACHING_SUPPORTED_CALL_TYPES, CachingSupportedCallTypes, LiteLLMCacheType
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import (
    Delta,
    GenericGuardrailAPIInputs,
    ModelResponseStream,
    StandardLoggingPayload,
    StreamingChoices,
)
from litellm.utils import ModelResponseListIterator, dispatch_success_logging
from tests.unit.litellm_core_utils.weakly_parked_logger import weakly_parked_logger

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_mock_success_dispatch(mock_logging_obj, async_success_fn):
    """Match production entrypoint: ``_run_deferred_stream_guardrails`` uses dispatch."""

    async def dispatch_success_handlers(result=None, start_time=None, end_time=None, cache_hit=None, **kwargs):
        await async_success_fn(
            result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            **kwargs,
        )

    mock_logging_obj.dispatch_success_handlers = dispatch_success_handlers
    mock_logging_obj.async_success_handler = async_success_fn


async def _wait_until(condition: Callable[[], bool]) -> None:
    """Give the logging worker a bounded window to run what the closure enqueued."""
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.01)


class _RecordingLogger(CustomLogger):
    """Keeps what the async success callback was handed, the way a spend logger sees it."""

    def __init__(self) -> None:
        super().__init__()
        self.standard_logging_object: StandardLoggingPayload | None = None
        self.logged: asyncio.Event = asyncio.Event()
        self.success_calls = 0

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.standard_logging_object = cast(StandardLoggingPayload, kwargs["standard_logging_object"])
        self.success_calls += 1
        self.logged.set()


class _SyncRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.standard_logging_object: StandardLoggingPayload | None = None
        self.logged: Event = Event()
        self.success_calls = 0

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.standard_logging_object = cast(StandardLoggingPayload, kwargs["standard_logging_object"])
        self.success_calls += 1
        self.logged.set()


class PostCallGuardrail(CustomGuardrail):
    """A post-call guardrail."""

    def __init__(self):
        super().__init__(
            guardrail_name="post-call",
            default_on=True,
            event_hook=GuardrailEventHooks.post_call,
        )

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any) -> Any:
        return response


class PreCallGuardrail(CustomGuardrail):
    """A pre-call-only guardrail — should NOT trigger deferral."""

    def __init__(self):
        super().__init__(
            guardrail_name="pre-call",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )


class AllEventsGuardrail(CustomGuardrail):
    """A guardrail with event_hook=None (runs on all events)."""

    def __init__(self):
        super().__init__(
            guardrail_name="all-events",
            default_on=True,
            event_hook=None,
        )


# ---------------------------------------------------------------------------
# 1. _has_post_call_guardrails detection
# ---------------------------------------------------------------------------


class TestHasPostCallGuardrails:
    def test_returns_true_for_post_call_guardrail(self):
        with patch("litellm.callbacks", [PostCallGuardrail()]):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is True

    def test_returns_false_for_event_hook_none(self):
        """event_hook=None is not an explicit post_call registration for deferral."""
        with patch("litellm.callbacks", [AllEventsGuardrail()]):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is False

    def test_returns_false_for_pre_call_only(self):
        with patch("litellm.callbacks", [PreCallGuardrail()]):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is False

    def test_returns_false_for_no_callbacks(self):
        with patch("litellm.callbacks", []):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is False

    def test_ignores_non_guardrail_callbacks(self):
        """String callbacks and CustomLogger instances are not guardrails."""
        with patch("litellm.callbacks", ["langfuse", CustomLogger()]):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is False

    def test_returns_true_for_list_with_post_call(self):
        """event_hook as a list containing post_call should trigger deferral."""

        class ListGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="list-post",
                    default_on=True,
                    event_hook=[
                        GuardrailEventHooks.pre_call,
                        GuardrailEventHooks.post_call,
                    ],
                )

        with patch("litellm.callbacks", [ListGuardrail()]):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is True

    def test_returns_false_for_list_without_post_call(self):
        """event_hook as a list without post_call should not trigger deferral."""

        class ListGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="list-pre",
                    default_on=True,
                    event_hook=[GuardrailEventHooks.pre_call],
                )

        with patch("litellm.callbacks", [ListGuardrail()]):
            assert ProxyBaseLLMRequestProcessing._has_post_call_guardrails() is False


class TestHasPostCallGuardrailsForPassthrough:
    """Passthrough buffering must include event_hook=None guardrails.

    Those guardrails run at post_call (should_run_guardrail treats None as
    matching every hook); skipping the buffer would forward the raw upstream
    body and bypass output processing. The check is scoped to the request via
    should_run_guardrail so a guardrail that exists globally but is not
    configured for this key/team does not turn the stream non-streaming.
    """

    @staticmethod
    def _has(data: dict) -> bool:
        return ProxyBaseLLMRequestProcessing(data=data)._has_post_call_guardrails_for_passthrough()

    def test_returns_true_for_event_hook_none(self):
        with patch("litellm.callbacks", [AllEventsGuardrail()]):
            assert self._has({}) is True

    def test_returns_true_for_post_call_guardrail(self):
        with patch("litellm.callbacks", [PostCallGuardrail()]):
            assert self._has({}) is True

    def test_returns_false_for_pre_call_only(self):
        with patch("litellm.callbacks", [PreCallGuardrail()]):
            assert self._has({}) is False

    def test_returns_false_for_no_callbacks(self):
        with patch("litellm.callbacks", []):
            assert self._has({}) is False

    def test_ignores_non_guardrail_callbacks(self):
        with patch("litellm.callbacks", ["langfuse", CustomLogger()]):
            assert self._has({}) is False

    def test_request_scoped_guardrail_not_configured_for_key(self):
        """A non-default-on post_call guardrail must not force buffering for a
        request whose key/team does not reference it."""

        class OptInPostCall(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="opt-in-post",
                    default_on=False,
                    event_hook=GuardrailEventHooks.post_call,
                )

        with patch("litellm.callbacks", [OptInPostCall()]):
            assert self._has({"metadata": {"guardrails": []}}) is False
            assert self._has({"metadata": {"guardrails": ["opt-in-post"]}}) is True


# ---------------------------------------------------------------------------
# 2. Non-streaming: deferral flag → closure stored, create_task skipped
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", (False, True))
async def test_success_logging_waits_for_deferred_closure_when_requested(deferred: bool) -> None:
    recorder: Final = _RecordingLogger()
    sync_recorder: Final = _SyncRecordingLogger()
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="deferred-success",
        function_id="deferred-success",
        dynamic_async_success_callbacks=[recorder],
        dynamic_success_callbacks=[sync_recorder],
    )
    logging_obj.defer_async_logging = deferred
    response: Final = await litellm.acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="Hello!",
        litellm_logging_obj=logging_obj,
    )
    if deferred:
        assert recorder.standard_logging_object is None
        assert sync_recorder.standard_logging_object is None
        logging_obj.record_finalized_cost(finalize_cost(0.125, None))
        assert logging_obj.enqueue_deferred_logging is not None
        logging_obj.enqueue_deferred_logging()
    await asyncio.wait_for(recorder.logged.wait(), timeout=5)
    assert await asyncio.to_thread(sync_recorder.logged.wait, 5)
    assert recorder.standard_logging_object is not None
    assert sync_recorder.standard_logging_object is not None
    assert recorder.standard_logging_object["id"] == response.id
    assert sync_recorder.standard_logging_object["id"] == response.id
    assert recorder.success_calls == sync_recorder.success_calls == 1
    if deferred:
        assert recorder.standard_logging_object["response_cost"] == 0.125
        assert sync_recorder.standard_logging_object["response_cost"] == 0.125
        assert recorder.standard_logging_object["cost_finalized"] is True
        assert sync_recorder.standard_logging_object["cost_finalized"] is True


@pytest.mark.asyncio
async def test_deferred_slot_keeps_the_innermost_wrapper_result():
    """Nested @client wrappers exit through dispatch_success_logging with one shared logging
    object. The deferred slot must keep the first stored result, the way the immediate path's
    has_logged dedupe keeps the first fired task, so the spend log reads usage from the
    innermost provider-shaped response and never from an outer wrapper's translation of it."""
    logging_obj: Final = MagicMock()
    logging_obj.defer_async_logging = True
    logging_obj.enqueue_deferred_logging = None
    logging_obj.async_success_handler = AsyncMock()
    inner_result: Final = object()
    outer_result: Final = object()

    for result in (inner_result, outer_result):
        dispatch_success_logging(
            logging_obj=logging_obj,
            result=result,
            start_time=datetime.now(),
            end_time=datetime.now(),
            is_completion_with_fallbacks=False,
            is_litellm_internal_call=False,
        )

    logging_obj.enqueue_deferred_logging()
    await _wait_until(lambda: logging_obj.async_success_handler.await_count > 0)

    logging_obj.async_success_handler.assert_awaited_once()
    assert logging_obj.async_success_handler.await_args.kwargs["result"] is inner_result
    assert logging_obj.handle_sync_success_callbacks_for_async_calls.call_count == 1


@pytest.mark.asyncio
async def test_deferred_anthropic_messages_bridged_to_the_responses_api_logs_the_provider_usage(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    """/v1/messages on an Azure deployment with function tools and explicit reasoning runs three nested
    wrappers: anthropic_messages, the chat adapter's acompletion, and the Responses bridge
    acompletion hands the call to, which retags the call as ``responses``. With logging
    deferred for a post-call guardrail the stored closure must carry the innermost provider
    response: logging the Anthropic-shaped reply under Responses semantics books this
    7,336-token prompt as 3 tokens, since Anthropic's input_tokens excludes the cache hit."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post(url__regex=r"https://deferred-nested\.openai\.azure\.com/openai/.*responses.*").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp_deferred_nested",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-5.4-nano",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_deferred_nested",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 7336,
                    "input_tokens_details": {"cached_tokens": 7333},
                    "output_tokens": 23,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 7359,
                },
            },
        )
    )
    recorder: Final = _RecordingLogger()
    logging_obj: Final = Logging(
        model="azure/gpt-5.4-nano",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="deferred-nested-anthropic-messages",
        function_id="deferred-nested-anthropic-messages",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.defer_async_logging = True

    response: Final = await litellm.anthropic_messages(
        model="azure/gpt-5.4-nano",
        reasoning_effort="medium",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        tools=[
            {
                "name": "lookup_volume",
                "description": "Look up a storage volume by name",
                "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            }
        ],
        api_key="sk-deferred-nested",
        api_base="https://deferred-nested.openai.azure.com",
        api_version="2025-04-01-preview",
        litellm_logging_obj=logging_obj,
    )
    assert response["content"] == [{"type": "text", "text": "Hello!"}]
    assert response["usage"]["input_tokens"] == 3
    assert response["usage"]["cache_read_input_tokens"] == 7333

    logging_obj.enqueue_deferred_logging()
    await _wait_until(lambda: recorder.standard_logging_object is not None)

    assert recorder.standard_logging_object is not None
    assert recorder.standard_logging_object["prompt_tokens"] == 7336
    assert (
        recorder.standard_logging_object["metadata"]["usage_object"]["prompt_tokens_details"]["cached_tokens"] == 7333
    )
    assert recorder.standard_logging_object["response_cost"] == pytest.approx(3 * 2e-7 + 7333 * 2e-8 + 23 * 1.25e-6)


_REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK: Final = ("pi", "ne", "ap", "ple")


def _responses_sse_stream(
    usage: Mapping[str, object], deltas: tuple[str, ...] = _REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK
) -> httpx.Response:
    message: Final = {
        "id": "msg_bridged",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "".join(deltas), "annotations": []}],
    }
    completed: Final = {
        "id": "resp_bridged",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [message],
        "usage": dict(usage),
    }
    events: Final = (
        {"type": "response.created", "response": {**completed, "status": "in_progress", "output": [], "usage": None}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**message, "content": []}},
        *(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_bridged",
                "output_index": 0,
                "content_index": 0,
                "delta": delta,
            }
            for delta in deltas
        ),
        {"type": "response.completed", "response": completed},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
    )


def _chat_delta(index: int, content: str) -> Mapping[str, str]:
    return {"role": "assistant", "content": content} if index == 0 else {"content": content}


def _chat_sse_stream(deltas: tuple[str, ...] = _REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK) -> httpx.Response:
    chunk: Final[Mapping[str, object]] = {
        "id": "chatcmpl-plain",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
    }
    events: Final[tuple[Mapping[str, object], ...]] = (
        *(
            {**chunk, "choices": [{"index": 0, "delta": _chat_delta(index, delta), "finish_reason": None}]}
            for index, delta in enumerate(deltas)
        ),
        {**chunk, "choices": [{"index": 0, "delta": {"content": None}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
    )


class _AuditOnlyGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="audit-only", default_on=True, event_hook=GuardrailEventHooks.post_call)
        self.audited: tuple[object, ...] = ()
        self.failures: tuple[str, ...] = ()

    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: object
    ) -> object:
        self.audited = (*self.audited, response)
        return response

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.failures = (*self.failures, type(original_exception).__name__)


def _ends_the_answer(chunk: object) -> bool:
    if isinstance(chunk, ModelResponseStream):
        return bool(chunk.choices) and chunk.choices[0].finish_reason is not None
    event_type: Final[object] = getattr(chunk, "type", None)
    return event_type == "response.completed"


class _FinishChunkBlocker(CustomGuardrail):
    def __init__(self, error: Callable[[], Exception]) -> None:
        super().__init__(guardrail_name="finish-blocker", default_on=True, event_hook=GuardrailEventHooks.post_call)
        self.error: Final = error

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[object],
        request_data: dict[str, object],
    ) -> AsyncGenerator[object, None]:
        async for chunk in response:
            if _ends_the_answer(chunk):
                raise self.error()
            yield chunk


_BLOCK_PINEAPPLE: Final = """
def apply_guardrail(inputs, request_data, input_type):
    if input_type == "response":
        for text in inputs.get("texts") or []:
            if contains(lower(text), "pineapple"):
                return block("Blocked pineapple in the response")
    return allow()
"""


class _PassthroughPineappleBlocker(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="passthrough-pineapple", default_on=True, event_hook=GuardrailEventHooks.post_call
        )

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if input_type == "response" and "pineapple" in "".join(inputs.get("texts") or ()):
            self.raise_passthrough_exception(
                violation_message="Blocked pineapple in the response", request_data=request_data
            )
        return inputs


class _SpendRowRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.rows = (*self.rows, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.rows = (*self.rows, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))


@dataclass(frozen=True, slots=True)
class _GuardedChatStream:
    rows: tuple[StandardLoggingPayload, ...]
    audited: int
    failures: tuple[str, ...]
    logging_worker_errors: tuple[str, ...]


class _LoggingWorkerErrors(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: tuple[str, ...] = ()

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("LoggingWorker error"):
            self.messages = (*self.messages, record.getMessage())


_BRIDGED_TO_RESPONSES: Final = "openai/responses/gpt-4o-mini"
_REPORTED_USAGE: Final = MappingProxyType({"input_tokens": 12, "output_tokens": 6, "total_tokens": 18, "cost": 0.0042})
_FINISH_CHUNK_BLOCKS: Final[Mapping[str, Callable[[], Exception]]] = MappingProxyType(
    {
        "blocked_with_http_exception": lambda: HTTPException(status_code=400, detail="blocked"),
        "blocked_with_guardrail_exception": lambda: GuardrailRaisedException(
            guardrail_name="finish-blocker", message="blocked"
        ),
        "blocked_with_value_error": lambda: ValueError("blocked at the finish chunk"),
    }
)
_CLIENT_LEAVES_AFTER: Final[Mapping[str, bytes]] = MappingProxyType(
    {"left_at_finish": b'"finish_reason":"stop"', "left_mid_stream": b'"content":"pi"'}
)


def _stream_guardrails(ending: str) -> tuple[CustomGuardrail, ...]:
    match ending:
        case "blocked_with_custom_code_block":
            return (
                CustomCodeGuardrail(
                    custom_code=_BLOCK_PINEAPPLE,
                    guardrail_name="block-pineapple",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                ),
            )
        case "blocked_with_passthrough_block":
            return (_PassthroughPineappleBlocker(),)
        case _:
            block: Final = _FINISH_CHUNK_BLOCKS.get(ending)
            return () if block is None else (_FinishChunkBlocker(block),)


def _frame_bytes(frame: object) -> bytes:
    return frame if isinstance(frame, bytes) else str(frame).encode()


async def _settle_stream_logging(running_before: frozenset["asyncio.Task[object]"], rounds_left: int = 5) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    unfinished: Final = tuple(task for task in asyncio.all_tasks() - running_before if not task.done())
    if not unfinished or rounds_left == 0:
        return
    await asyncio.wait(unfinished, timeout=5)
    await _settle_stream_logging(running_before, rounds_left - 1)


async def _stream_guarded_chat(
    model: str,
    ending: str,
    usage: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> _GuardedChatStream:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_responses_sse_stream(usage))
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(return_value=_chat_sse_stream())
    audit: Final = _AuditOnlyGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [audit, *_stream_guardrails(ending)])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=f"guarded-chat-{ending}-{len(respx_mock.calls)}",
        function_id=f"guarded-chat-{ending}",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/chat/completions")
    response: Final = await litellm.acompletion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        api_key="<API_KEY>",
        litellm_logging_obj=logging_obj,
    )
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response, "acompletion", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    worker_errors: Final = _LoggingWorkerErrors()
    verbose_logger.addHandler(worker_errors)
    try:
        frames: Final = proxy_server.async_data_generator(response, user_api_key_dict, request_data)
        leave_after: Final = _CLIENT_LEAVES_AFTER.get(ending)
        async for frame in frames:
            if leave_after is not None and leave_after in _frame_bytes(frame):
                break
        await frames.aclose()
        await _settle_stream_logging(running_before)
    finally:
        verbose_logger.removeHandler(worker_errors)
    return _GuardedChatStream(recorder.rows, len(audit.audited), audit.failures, worker_errors.messages)


_PLAIN_CHAT_STREAM_ENDINGS: Final[Mapping[str, tuple[tuple[str, ...], int, tuple[str, ...]]]] = MappingProxyType(
    {
        "full_read": (("success",), 1, ()),
        "blocked_with_http_exception": (("failure",), 0, ("HTTPException",)),
        "blocked_with_guardrail_exception": (("failure",), 0, ("GuardrailRaisedException",)),
        "blocked_with_value_error": ((), 0, ("ValueError",)),
        "blocked_with_custom_code_block": (("failure",), 0, ("HTTPException",)),
        "blocked_with_passthrough_block": ((), 0, ()),
        "left_at_finish": (("success",), 0, ()),
        "left_mid_stream": (("success",), 0, ()),
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", tuple(_PLAIN_CHAT_STREAM_ENDINGS))
@pytest.mark.parametrize("model", ["gpt-4o-mini", _BRIDGED_TO_RESPONSES], ids=["plain_chat", "bridged_to_responses"])
async def test_a_guarded_chat_stream_bridged_to_the_responses_api_logs_and_runs_hooks_like_a_plain_chat_stream(
    model: str, ending: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream: Final = await _stream_guarded_chat(model, ending, _REPORTED_USAGE, respx_mock, monkeypatch)

    assert (
        tuple(row["status"] for row in stream.rows),
        stream.audited,
        stream.failures,
        stream.logging_worker_errors,
    ) == (*_PLAIN_CHAT_STREAM_ENDINGS[ending], ())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending", ["full_read", "left_at_finish", "blocked_with_guardrail_exception", "blocked_with_custom_code_block"]
)
@pytest.mark.parametrize(
    ("usage", "billed"),
    [
        (_REPORTED_USAGE, (12, 6, 18, 0.0042)),
        ({"input_tokens": 12, "output_tokens": None, "total_tokens": 30, "cost": 0.0042}, (12, 18, 30, 0.0042)),
    ],
    ids=["reported_usage", "null_output_tokens"],
)
async def test_a_guarded_chat_stream_bridged_to_the_responses_api_bills_the_responses_usage_however_it_ends(
    ending: str,
    usage: Mapping[str, object],
    billed: tuple[int, int, int, float],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream: Final = await _stream_guarded_chat(_BRIDGED_TO_RESPONSES, ending, usage, respx_mock, monkeypatch)

    assert [
        (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"], row["response_cost"])
        for row in stream.rows
    ] == [pytest.approx(billed)]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-4o-mini", _BRIDGED_TO_RESPONSES], ids=["plain_chat", "bridged_to_responses"])
async def test_a_chat_stream_a_guardrail_blocks_with_an_in_stream_error_logs_one_failure_row_with_its_verdict(
    model: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream: Final = await _stream_guarded_chat(
        model, "blocked_with_custom_code_block", _REPORTED_USAGE, respx_mock, monkeypatch
    )

    assert [
        (
            row["status"],
            [(entry["guardrail_name"], entry["guardrail_status"]) for entry in row["guardrail_information"] or ()],
        )
        for row in stream.rows
    ] == [("failure", [("block-pineapple", "guardrail_intervened")])]
    assert (stream.failures, stream.logging_worker_errors) == (("HTTPException",), ())


_REPLY_PAST_THE_NEXT_SAMPLED_CHUNK: Final = (
    *_REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK,
    " is",
    " a",
    " fruit",
    " that",
    " grows",
    " on",
    " the",
    " ground",
)


async def _stream_guarded_messages(
    bridged_to: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, cache: Cache | None = None
) -> tuple[StandardLoggingPayload, ...]:
    monkeypatch.setattr(litellm, "cache", cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", bridged_to == "chat_completions")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_responses_sse_stream(_REPORTED_USAGE, _REPLY_PAST_THE_NEXT_SAMPLED_CHUNK)
    )
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_chat_sse_stream(_REPLY_PAST_THE_NEXT_SAMPLED_CHUNK)
    )
    monkeypatch.setattr(litellm, "callbacks", list(_stream_guardrails("blocked_with_custom_code_block")))
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=f"guarded-messages-{bridged_to}",
        function_id="guarded-messages",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/messages")
    response: Final = await litellm.anthropic_messages(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        stream=True,
        api_key="<API_KEY>",
        litellm_logging_obj=logging_obj,
    )
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response, "anthropic_messages", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    frames: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response, user_api_key_dict, request_data, proxy_logging
    )
    _ = [frame async for frame in frames]
    await _settle_stream_logging(running_before)
    return recorder.rows


@pytest.mark.asyncio
@pytest.mark.parametrize("bridged_to", ["chat_completions", "responses"])
@pytest.mark.parametrize("cache_configured", [False, True])
async def test_an_anthropic_messages_stream_a_guardrail_blocks_in_stream_bills_its_prompt_like_a_chat_stream(
    bridged_to: str, cache_configured: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_rows: Final = (
        await _stream_guarded_chat(
            "gpt-4o-mini", "blocked_with_custom_code_block", _REPORTED_USAGE, respx_mock, monkeypatch
        )
    ).rows
    messages_rows: Final = await _stream_guarded_messages(
        bridged_to, respx_mock, monkeypatch, Cache(type=LiteLLMCacheType.LOCAL) if cache_configured else None
    )

    assert [(row["status"], row["prompt_tokens"]) for row in messages_rows] == [
        (row["status"], row["prompt_tokens"]) for row in chat_rows
    ]
    assert [row["prompt_tokens"] > 0 for row in messages_rows] == [True]


@pytest.mark.asyncio
async def test_a_replayed_anthropic_messages_stream_a_guardrail_blocks_in_stream_bills_the_usage_it_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
    from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse

    monkeypatch.setattr(litellm, "callbacks", list(_stream_guardrails("blocked_with_custom_code_block")))
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="replayed-messages",
        function_id="replayed-messages",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-5-5", user=None, optional_params={}, litellm_params={}, custom_llm_provider="anthropic"
    )
    request_data: Final[dict[str, object]] = {"model": "claude-sonnet-5-5", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/messages")
    replayed: Final = FakeAnthropicMessagesStreamIterator(
        AnthropicMessagesResponse(
            id="msg_replayed",
            type="message",
            role="assistant",
            model="claude-sonnet-5-5",
            content=[{"type": "text", "text": "a pineapple grows on the ground"}],
            stop_reason="end_turn",
            stop_sequence=None,
            usage={"input_tokens": 120, "output_tokens": 7},
        )
    )
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        replayed, "anthropic_messages", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    frames: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        replayed, user_api_key_dict, request_data, proxy_logging
    )
    _ = [frame async for frame in frames]
    await _settle_stream_logging(running_before)

    assert [(row["status"], row["prompt_tokens"], row["response_cost"] > 0) for row in recorder.rows] == [
        ("failure", 120, True)
    ]


@pytest.mark.asyncio
async def test_a_replayed_anthropic_messages_round_already_logged_as_a_success_is_not_counted_again_when_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
    from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse

    monkeypatch.setattr(litellm, "callbacks", list(_stream_guardrails("blocked_with_custom_code_block")))
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="answered-then-replayed-messages",
        function_id="answered-then-replayed-messages",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-5-5", user=None, optional_params={}, litellm_params={}, custom_llm_provider="anthropic"
    )
    answered: Final = AnthropicMessagesResponse(
        id="msg_answered",
        type="message",
        role="assistant",
        model="claude-sonnet-5-5",
        content=[{"type": "text", "text": "pineapple"}],
        stop_reason="end_turn",
        stop_sequence=None,
        usage={"input_tokens": 366, "output_tokens": 6},
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    dispatch_success_logging(
        logging_obj=logging_obj,
        result=answered,
        start_time=datetime.now(),
        end_time=datetime.now(),
        is_completion_with_fallbacks=False,
        is_litellm_internal_call=False,
    )
    replayed: Final = FakeAnthropicMessagesStreamIterator(answered)
    request_data: Final[dict[str, object]] = {"model": "claude-sonnet-5-5", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/messages")
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        replayed, "anthropic_messages", user_api_key_dict, logging_obj
    )
    frames: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        replayed, user_api_key_dict, request_data, proxy_logging
    )
    wire: Final = b"".join([_frame_bytes(frame) async for frame in frames])
    await _settle_stream_logging(running_before)

    assert b"Blocked pineapple in the response" in wire
    assert sum(row["prompt_tokens"] for row in recorder.rows) == 366


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "cached_call_types", "filled_by"),
    [
        pytest.param("gpt-4o-mini", DEFAULT_CACHING_SUPPORTED_CALL_TYPES, "full_read", id="plain_chat-all_call_types"),
        pytest.param(
            _BRIDGED_TO_RESPONSES, DEFAULT_CACHING_SUPPORTED_CALL_TYPES, "full_read", id="bridged-all_call_types"
        ),
        pytest.param(_BRIDGED_TO_RESPONSES, ("aresponses",), "full_read", id="bridged-aresponses_only"),
        pytest.param(
            _BRIDGED_TO_RESPONSES, ("aresponses",), "left_at_finish", id="bridged-aresponses_only-filled_by_a_leave"
        ),
    ],
)
async def test_a_cached_chat_stream_the_client_leaves_at_its_finish_chunk_is_logged_as_a_cache_hit(
    model: str,
    cached_call_types: tuple[CachingSupportedCallTypes, ...],
    filled_by: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=list(cached_call_types))
    )
    await _stream_guarded_chat(model, filled_by, _REPORTED_USAGE, respx_mock, monkeypatch)

    cached: Final = await _stream_guarded_chat(model, "left_at_finish", _REPORTED_USAGE, respx_mock, monkeypatch)

    assert len(respx_mock.calls) == 1
    assert [(row["cache_hit"], row["response_cost"]) for row in cached.rows] == [(True, 0.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-4o-mini", _BRIDGED_TO_RESPONSES], ids=["plain_chat", "bridged_to_responses"])
async def test_a_cached_chat_stream_a_guardrail_blocks_in_stream_keeps_its_free_cache_hit_row(
    model: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "cache",
        Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=list(DEFAULT_CACHING_SUPPORTED_CALL_TYPES)),
    )
    await _stream_guarded_chat(model, "full_read", _REPORTED_USAGE, respx_mock, monkeypatch)

    cached: Final = await _stream_guarded_chat(
        model, "blocked_with_custom_code_block", _REPORTED_USAGE, respx_mock, monkeypatch
    )

    assert len(respx_mock.calls) == 1
    assert [(row["status"], row["cache_hit"], row["response_cost"]) for row in cached.rows] == [
        ("success", True, 0.0)
    ]


async def _audited_text_completion_streams(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, call_id: str
) -> int:
    audit: Final = _AuditOnlyGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [audit])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="atext_completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/completions")
    response: Final = await litellm.atext_completion(
        model="gpt-4o-mini", prompt="hi", stream=True, api_key="<API_KEY>", litellm_logging_obj=logging_obj
    )
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response, "atext_completion", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    _ = [frame async for frame in proxy_server.async_data_generator(response, user_api_key_dict, request_data)]
    await _settle_stream_logging(running_before)
    return len(audit.audited)


@pytest.mark.asyncio
async def test_a_cached_text_completion_stream_still_reaches_the_after_delivery_guardrails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(return_value=_chat_sse_stream())
    monkeypatch.setattr(
        litellm,
        "cache",
        Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=list(DEFAULT_CACHING_SUPPORTED_CALL_TYPES)),
    )
    await _audited_text_completion_streams(respx_mock, monkeypatch, "text-completion-fills-the-cache")

    audited_on_the_cached_reply: Final = await _audited_text_completion_streams(
        respx_mock, monkeypatch, "text-completion-cache-hit"
    )

    assert len(respx_mock.calls) == 1
    assert audited_on_the_cached_reply == 1


@pytest.mark.asyncio
async def test_a_cached_anthropic_messages_stream_a_guardrail_blocks_in_stream_bills_no_failure_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
    from litellm.llms.anthropic.messages.native.response_cache import CachedAnthropicMessagesStreamIterator
    from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse

    monkeypatch.setattr(litellm, "callbacks", list(_stream_guardrails("blocked_with_custom_code_block")))
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="cached-messages",
        function_id="cached-messages",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-5-5", user=None, optional_params={}, litellm_params={}, custom_llm_provider="anthropic"
    )
    recorded_events: Final = [
        _frame_bytes(chunk).decode()
        async for chunk in FakeAnthropicMessagesStreamIterator(
            AnthropicMessagesResponse(
                id="msg_cached",
                type="message",
                role="assistant",
                model="claude-sonnet-5-5",
                content=[{"type": "text", "text": "a pineapple grows on the ground"}],
                stop_reason="end_turn",
                stop_sequence=None,
                usage={"input_tokens": 120, "output_tokens": 7},
            )
        )
    ]
    cached: Final = CachedAnthropicMessagesStreamIterator(recorded_events, logging_obj, {"model": "claude-sonnet-5-5"})
    request_data: Final[dict[str, object]] = {"model": "claude-sonnet-5-5", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/messages")
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        cached, "anthropic_messages", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    frames: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        cached, user_api_key_dict, request_data, proxy_logging
    )
    wire: Final = b"".join([_frame_bytes(frame) async for frame in frames])
    await _settle_stream_logging(running_before)

    assert b"Blocked pineapple in the response" in wire
    assert [row["status"] for row in recorder.rows if row["status"] == "failure"] == []
    assert sum(row["response_cost"] for row in recorder.rows) == 0.0


@pytest.mark.asyncio
async def test_a_bridged_chat_stream_a_guardrail_error_cuts_off_leaves_no_logging_coroutine_unawaited(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    gc.collect()
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await _stream_guarded_chat(
                _BRIDGED_TO_RESPONSES, "blocked_with_value_error", _REPORTED_USAGE, respx_mock, monkeypatch
            )
            gc.collect()
    finally:
        logging.disable(logging.NOTSET)

    assert [warning for warning in caught if issubclass(warning.category, RuntimeWarning)] == []


@pytest.mark.asyncio
async def test_a_native_responses_stream_a_guardrail_error_ends_after_response_completed_still_logs_its_success_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_responses_sse_stream(_REPORTED_USAGE))
    monkeypatch.setattr(litellm, "callbacks", [_FinishChunkBlocker(_FINISH_CHUNK_BLOCKS["blocked_with_value_error"])])
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="native-responses-hook-error",
        function_id="native-responses-hook-error",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/responses")
    response: Final = await litellm.aresponses(
        model="openai/gpt-4o-mini", input="hi", stream=True, api_key="<API_KEY>", litellm_logging_obj=logging_obj
    )
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response, "aresponses", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    events: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache()).async_post_call_streaming_iterator_hook(
        response, user_api_key_dict, request_data
    )

    with pytest.raises(ValueError, match="blocked at the finish chunk"):
        async for _ in events:
            pass
    await _settle_stream_logging(running_before)

    assert [(row["status"], row["response_cost"]) for row in recorder.rows] == [("success", 0.0042)]


class _StreamEventBlocker(CustomGuardrail):
    def __init__(self, raise_after: str) -> None:
        super().__init__(guardrail_name="event-blocker", default_on=True, event_hook=GuardrailEventHooks.post_call)
        self._raise_after: Final = raise_after

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[object],
        request_data: dict[str, object],
    ) -> AsyncGenerator[object, None]:
        async for event in response:
            yield event
            if getattr(event, "type", None) == self._raise_after:
                raise ValueError(f"raised after {self._raise_after}")


class _FailureSpendRows:
    def __init__(self) -> None:
        self.rows: tuple[Mapping[str, object], ...] = ()

    async def update_database(self, **kwargs: object) -> bool:
        self.rows = (*self.rows, kwargs)
        return False


async def _spend_rows_of_a_guarded_native_responses_stream(
    guardrail: CustomGuardrail,
    usage: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[tuple[StandardLoggingPayload, ...], tuple[Mapping[str, object], ...]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_responses_sse_stream(usage))
    failure_rows: Final = _FailureSpendRows()
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [guardrail, ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, failure_rows))],
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    recorder: Final = _SpendRowRecorder()
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="native-responses-hook-error",
        function_id="native-responses-hook-error",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/responses")
    response: Final = await litellm.aresponses(
        model="openai/gpt-4o-mini", input="hi", stream=True, api_key="<API_KEY>", litellm_logging_obj=logging_obj
    )
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response, "aresponses", user_api_key_dict, logging_obj
    )
    GLOBAL_LOGGING_WORKER.start()
    running_before: Final = frozenset(asyncio.all_tasks())
    frames: Final = proxy_server.async_data_generator(
        response, user_api_key_dict, request_data, responses_stream_errors=True, dispatched_call_type="aresponses"
    )
    async for _ in frames:
        pass
    await _settle_stream_logging(running_before)
    return recorder.rows, failure_rows.rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [_REPORTED_USAGE, MappingProxyType({**_REPORTED_USAGE, "output_tokens": None})],
    ids=["reported_usage", "null_output_tokens"],
)
async def test_a_native_responses_stream_a_hook_error_raised_after_response_completed_writes_only_its_success_row(
    usage: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded, failure_rows = await _spend_rows_of_a_guarded_native_responses_stream(
        _StreamEventBlocker("response.completed"), usage, respx_mock, monkeypatch
    )

    assert ([(row["status"], row["prompt_tokens"], row["response_cost"]) for row in recorded], failure_rows) == (
        [("success", 12, 0.0042)],
        (),
    )


@pytest.mark.asyncio
async def test_a_native_responses_stream_a_hook_error_raised_mid_stream_still_writes_its_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded, failure_rows = await _spend_rows_of_a_guarded_native_responses_stream(
        _StreamEventBlocker("response.created"), _REPORTED_USAGE, respx_mock, monkeypatch
    )

    assert (recorded, len(failure_rows)) == ((), 1)


@pytest.mark.asyncio
async def test_a_native_responses_stream_a_guardrail_blocks_mid_stream_with_an_in_stream_error_logs_one_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks_the_sampled_text_before_response_completed: Final = CustomCodeGuardrail(
        custom_code=_BLOCK_PINEAPPLE.replace('"pineapple"', '"pine"'),
        guardrail_name="block-pine",
        default_on=True,
        event_hook=GuardrailEventHooks.post_call,
    )

    recorded, failure_rows = await _spend_rows_of_a_guarded_native_responses_stream(
        blocks_the_sampled_text_before_response_completed, _REPORTED_USAGE, respx_mock, monkeypatch
    )

    assert [(row["status"], row["guardrail_information"][-1]["guardrail_status"]) for row in recorded] == [
        ("failure", "guardrail_intervened")
    ]
    assert len(failure_rows) == 1


def _chatgpt_reply_stream(identity: str, *, with_deltas: bool = True) -> str:
    message: Final = {
        "type": "message",
        "id": f"msg_{identity}",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Hello there", "annotations": []}],
    }
    response: Final = {"id": identity, "object": "response", "created_at": 1, "model": "gpt-6-luna", "output": []}
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": f"msg_{identity}",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello there",
        },
        {
            "type": "response.completed",
            "sequence_number": 2,
            "response": {
                **response,
                "status": "completed",
                "output": [message],
                "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
            },
        },
    )
    sent: Final = events if with_deltas else tuple(event for event in events if event["type"] != "response.output_text.delta")
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in sent)


def _serve_chatgpt_reply(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("CHATGPT_API_BASE", "https://chatgpt-deferred.test")
    (tmp_path / "auth.json").write_text(
        json.dumps({"access_token": "chatgpt-deferred-token", "account_id": "acct-deferred", "expires_at": 4102444800})
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://chatgpt-deferred.test/responses").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=reply)
    )


async def _chatgpt_stream_with_deferred_dispatch(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, logging_obj: Logging
) -> object:
    _serve_chatgpt_reply(respx_mock, monkeypatch, tmp_path, _chatgpt_reply_stream("resp_chatgpt_deferred"))
    stream: Final = await litellm.acompletion(
        model="chatgpt/gpt-6-luna",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        litellm_logging_obj=logging_obj,
    )
    ProxyBaseLLMRequestProcessing(data={"model": "chatgpt/gpt-6-luna", "metadata": {}})._arm_deferred_stream_dispatch(
        response=stream,
        route_type="acompletion",
        user_api_key_dict=UserAPIKeyAuth(api_key="test"),
        logging_obj=logging_obj,
    )
    return stream


def _chatgpt_logging_obj(*callbacks: CustomLogger) -> Logging:
    return Logging(
        model="chatgpt/gpt-6-luna",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="chatgpt-deferred-stream",
        function_id="chatgpt-deferred-stream",
        dynamic_async_success_callbacks=list(callbacks),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail_blocks_the_finish_frame", "success_logs"),
    ((True, 0), (False, 1)),
    ids=("blocked_at_the_finish_frame", "finished"),
)
async def test_chatgpt_chat_stream_logs_success_only_after_the_post_call_guardrails_pass(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    guardrail_blocks_the_finish_frame: bool,
    success_logs: int,
):
    """A post_call guardrail that blocks a chatgpt/ chat stream at its finish frame bills the call on the failure
    row, so the stream must not log a success of its own as well or the key pays twice"""
    recorder: Final = _RecordingLogger()
    logging_obj: Final = _chatgpt_logging_obj(recorder)

    with patch("litellm.callbacks", []):
        stream: Final = await _chatgpt_stream_with_deferred_dispatch(respx_mock, monkeypatch, tmp_path, logging_obj)
        async for chunk in stream:
            if guardrail_blocks_the_finish_frame and chunk.choices and chunk.choices[0].finish_reason is not None:
                break
        if not guardrail_blocks_the_finish_frame:
            ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
        await drain_logging_tasks()
        await _wait_until(lambda: recorder.success_calls > success_logs)

    assert recorder.success_calls == success_logs


class _ReplyRecordingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="reply-recorder", default_on=True, event_hook=GuardrailEventHooks.post_call)
        self.replies: tuple[str | None, ...] = ()

    async def async_post_call_success_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: litellm.ModelResponse
    ) -> litellm.ModelResponse:
        self.replies = (*self.replies, response.choices[0].message.content)
        return response


@pytest.mark.asyncio
async def test_post_call_guardrail_checks_a_finished_chatgpt_chat_stream(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    guardrail: Final = _ReplyRecordingGuardrail()
    recorder: Final = _RecordingLogger()
    logging_obj: Final = _chatgpt_logging_obj(recorder)

    with patch("litellm.callbacks", [guardrail]):
        stream: Final = await _chatgpt_stream_with_deferred_dispatch(respx_mock, monkeypatch, tmp_path, logging_obj)
        async for _ in stream:
            pass
        ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
        await drain_logging_tasks()
        await _wait_until(lambda: recorder.success_calls > 0)

    assert guardrail.replies == ("Hello there",)
    assert recorder.success_calls == 1


async def _router_stream_of_a_chatgpt_reply_without_deltas(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, logging_obj: Logging
) -> tuple[object, DeferredStreamRelease]:
    _serve_chatgpt_reply(
        respx_mock, monkeypatch, tmp_path, _chatgpt_reply_stream("resp_chatgpt_held", with_deltas=False)
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": "chatgpt-luna", "litellm_params": {"model": "chatgpt/gpt-6-luna"}}]
    )
    hold: Final = _hold_stream_success_until_armed(logging_obj)
    stream: Final = await router.acompletion(
        model="chatgpt-luna",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        litellm_logging_obj=logging_obj,
    )
    return stream, hold


@pytest.mark.asyncio
async def test_a_success_logged_while_the_router_reads_the_first_chunk_waits_for_the_post_call_guardrails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A reply with no delta events finishes the inner Responses stream while the router reads the first chunk,
    so its success must wait for the guardrails, or a guardrail that blocks the stream bills the key twice"""
    recorder: Final = _RecordingLogger()
    logging_obj: Final = _chatgpt_logging_obj(recorder)

    with patch("litellm.callbacks", []):
        stream, hold = await _router_stream_of_a_chatgpt_reply_without_deltas(
            respx_mock, monkeypatch, tmp_path, logging_obj
        )
        ProxyBaseLLMRequestProcessing(data={"model": "chatgpt-luna", "metadata": {}})._arm_deferred_stream_dispatch(
            response=stream,
            route_type="acompletion",
            user_api_key_dict=UserAPIKeyAuth(api_key="test"),
            logging_obj=logging_obj,
        )
        _release_stream_success_held_by(logging_obj, hold)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].finish_reason is not None:
                break
        await drain_logging_tasks()
        await _wait_until(lambda: recorder.success_calls > 0)

    assert recorder.success_calls == 0


@pytest.mark.asyncio
async def test_a_success_held_while_the_router_reads_the_first_chunk_is_logged_when_nothing_defers_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    recorder: Final = _RecordingLogger()
    logging_obj: Final = _chatgpt_logging_obj(recorder)
    GLOBAL_LOGGING_WORKER.start()

    with patch("litellm.callbacks", []):
        _, hold = await _router_stream_of_a_chatgpt_reply_without_deltas(respx_mock, monkeypatch, tmp_path, logging_obj)
        _release_stream_success_held_by(logging_obj, hold)
        await drain_logging_tasks()
        await GLOBAL_LOGGING_WORKER.flush()
        await _wait_until(lambda: recorder.success_calls > 0)

    assert recorder.success_calls == 1


@pytest.mark.asyncio
async def test_a_held_chat_stream_success_is_logged_on_its_request_when_nothing_defers_it():
    recorder: Final = _RecordingLogger()
    logging_obj: Final = _chatgpt_logging_obj(recorder)
    assembled: Final = litellm.ModelResponse(
        id="chatcmpl-held",
        model="chatgpt/gpt-6-luna",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "Hello there"}, "finish_reason": "stop"}],
        usage={"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    )

    with patch("litellm.callbacks", []):
        hold: Final = _hold_stream_success_until_armed(logging_obj)
        setattr(logging_obj, PARKED_DISPATCH, (assembled, False))
        _release_stream_success_held_by(logging_obj, hold)
        await drain_logging_tasks()
        await _wait_until(lambda: recorder.success_calls > 0)

    assert recorder.success_calls == 1


# ---------------------------------------------------------------------------
# 4. Non-streaming: deferred success log is suppressed when guardrail raises
# ---------------------------------------------------------------------------


def test_flush_deferred_async_logging_fires_on_success():
    """
    Happy path: with no exception, the production flush helper invokes the
    deferred async-success closure and clears the slot.
    """
    enqueue_called = False

    def mock_enqueue():
        nonlocal enqueue_called
        enqueue_called = True

    logging_obj = MagicMock()
    logging_obj.enqueue_deferred_logging = mock_enqueue

    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logging_obj,
        exception_raised=False,
    )

    assert enqueue_called is True
    assert logging_obj.enqueue_deferred_logging is None


def test_flush_deferred_async_logging_suppressed_on_exception():
    """
    Regression: when post_call_success_hook raises (e.g. a post-call guardrail
    blocks the response), the production flush helper MUST NOT fire the
    deferred async-success closure. The proxy's error path invokes
    post_call_failure_hook which writes its own failure spend log via
    async_failure_handler; firing both produced a duplicate (Success +
    Failure) entry per request, with the Success row exposing the blocked
    LLM response.

    This test exercises the real helper in
    `ProxyBaseLLMRequestProcessing._flush_deferred_async_logging` so a
    regression that re-fires the closure on exception (or removes the
    `exception_raised` gate) is caught.
    """
    enqueue_called = False

    def mock_enqueue():
        nonlocal enqueue_called
        enqueue_called = True

    logging_obj = MagicMock()
    logging_obj.enqueue_deferred_logging = mock_enqueue

    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logging_obj,
        exception_raised=True,
    )

    assert enqueue_called is False, (
        "Deferred success log must not fire when the post-call hook raised — "
        "post_call_failure_hook writes its own failure log."
    )
    # Slot is still cleared so a follow-up flush does not double-fire.
    assert logging_obj.enqueue_deferred_logging is None


def test_flush_deferred_async_logging_noop_when_no_closure_stored():
    """
    Streaming early-returns and non-deferred paths never store a closure;
    flushing must be a no-op (no AttributeError, no firing).
    """

    class _Bare:
        pass

    logging_obj = _Bare()  # no enqueue_deferred_logging attribute

    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logging_obj,
        exception_raised=False,
    )
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logging_obj,
        exception_raised=True,
    )

    # Helper must not create the attribute as a side effect.
    assert not hasattr(logging_obj, "enqueue_deferred_logging")


def test_proxy_finally_block_routes_through_flush_helper():
    """
    Source-level contract: the proxy's request-processing finally block must
    delegate to `_flush_deferred_async_logging` rather than inlining the gating
    logic. Inlining is what allowed the duplicate Success+Failure spend log to
    slip in originally — this guards the refactor.

    Both halves of the request path are inspected: `base_process_llm_request` is
    the public entry point and `_process_llm_request` holds the body, so neither
    may inline the reset regardless of which one carries the finally block.
    """
    import inspect

    src = inspect.getsource(ProxyBaseLLMRequestProcessing._process_llm_request) + inspect.getsource(
        ProxyBaseLLMRequestProcessing.base_process_llm_request
    )
    assert "_flush_deferred_async_logging" in src, (
        "the request path must call _flush_deferred_async_logging from its "
        "finally block — do not inline the gating logic."
    )
    # Belt-and-braces: the inlined `enqueue_deferred_logging = None` reset
    # was the symptom of the duplicate-log bug; assert it stays inside the
    # helper, not in the request-processing function.
    assert "enqueue_deferred_logging = None" not in src, (
        "Reset of enqueue_deferred_logging must live inside _flush_deferred_async_logging, not in the request path."
    )


def test_flush_deferred_async_logging_swallows_closure_errors():
    """
    The flush helper must not propagate exceptions from the deferred closure —
    a logging failure must not break the request lifecycle for the caller.
    """

    def boom():
        raise RuntimeError("logger failure")

    logging_obj = MagicMock()
    logging_obj.enqueue_deferred_logging = boom

    # Should not raise.
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logging_obj,
        exception_raised=False,
    )
    assert logging_obj.enqueue_deferred_logging is None


# ---------------------------------------------------------------------------
# 5. Streaming: closure defers logging at stream end
# ---------------------------------------------------------------------------


class TestDeferredStreamingClosure:
    @pytest.mark.asyncio
    async def test_streaming_stores_deferred_args(self):
        """When _on_deferred_stream_complete is set, CSW stores the assembled
        response args on logging_obj instead of calling the closure directly."""
        mock_logging_obj = MagicMock()
        mock_logging_obj._on_deferred_stream_complete = MagicMock()

        resp = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello!",
            stream=True,
            litellm_logging_obj=mock_logging_obj,
        )
        async for _ in resp:
            pass

        # CSW should store args, NOT call the closure
        assert hasattr(mock_logging_obj, "_deferred_stream_complete_args")
        args = mock_logging_obj._deferred_stream_complete_args
        assert args is not None, "Deferred args should be stored"
        assert len(args) == 2, "Should be (assembled_response, cache_hit)"
        assert args[0] is not None, "Assembled response should not be None"

    @pytest.mark.asyncio
    async def test_streaming_no_closure_fires_normally(self):
        """Regression: without closure, CSW fires logging immediately."""
        recorder: Final = _RecordingLogger()
        resp = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello!",
            stream=True,
            callbacks=[recorder],
        )
        async for _ in resp:
            pass
        await drain_logging_tasks()

        assert recorder.success_calls == 1

    @pytest.mark.asyncio
    async def test_closure_runs_only_guardrail_hooks(self):
        """The closure must call only CustomGuardrail hooks, not all callbacks.
        This is the key v2 change — PR #23929 called post_call_success_hook
        which ran ALL callbacks, causing behavioral changes for streaming."""
        guardrail_called = False
        logger_called = False

        class TrackingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="tracker",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                nonlocal guardrail_called
                guardrail_called = True
                return response

        class TrackingLogger(CustomLogger):
            async def async_post_call_success_hook(self, user_api_key_dict, data, response):
                nonlocal logger_called
                logger_called = True
                return response

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            pass

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        tracking_guardrail = TrackingGuardrail()
        tracking_logger = TrackingLogger()

        # Use the real production static method via a thin closure
        _captured_data = {"model": "gpt-4", "metadata": {}}
        _captured_user_api_key_dict = UserAPIKeyAuth(api_key="test")

        async def _on_deferred_stream_complete(assembled_response, cache_hit):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data=_captured_data,
                captured_user_api_key_dict=_captured_user_api_key_dict,
                captured_logging_obj=mock_logging_obj,
                assembled_response=assembled_response,
                cache_hit=cache_hit,
            )

        mock_logging_obj._on_deferred_stream_complete = _on_deferred_stream_complete

        with patch("litellm.callbacks", [tracking_guardrail, tracking_logger]):
            resp = await litellm.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "hi"}],
                mock_response="Hello!",
                stream=True,
                litellm_logging_obj=mock_logging_obj,
            )
            async for _ in resp:
                pass

            # CSW stored args; now simulate what ProxyLogging does
            request_data = {"litellm_logging_obj": mock_logging_obj}
            ProxyLogging._fire_deferred_stream_logging(request_data)

            await asyncio.sleep(0)
            await asyncio.sleep(0)

        assert guardrail_called is True, "Guardrail hook should be called"
        assert logger_called is False, "Non-guardrail logger should NOT be called by closure"

    @pytest.mark.asyncio
    async def test_closure_passes_guardrail_modified_response_to_logging(self):
        """The production _run_deferred_stream_guardrails must pass the
        guardrail-modified response to async_success_handler."""
        logged_response = None
        modified_response = MagicMock()

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            nonlocal logged_response
            logged_response = args[0] if args else None

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        class ModifyingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="modifier",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                return modified_response

        guardrail = ModifyingGuardrail()

        with patch("litellm.callbacks", [guardrail]):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert logged_response is modified_response, "Logging must receive the guardrail-modified response"

    @pytest.mark.asyncio
    async def test_closure_logs_even_on_guardrail_exception(self):
        """If a guardrail raises HTTPException, the production
        _run_deferred_stream_guardrails must still fire logging
        and set guardrail_blocked in metadata."""
        from fastapi import HTTPException  # local import for test isolation

        logging_called = False

        class BlockingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="blocker",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                raise HTTPException(status_code=400, detail="Blocked")

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            nonlocal logging_called
            logging_called = True

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        guardrail = BlockingGuardrail()

        with patch("litellm.callbacks", [guardrail]):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert logging_called is True, "Logging must fire even when guardrail raises HTTPException"
        assert mock_logging_obj.model_call_details["metadata"].get("guardrail_blocked") is True, (
            "guardrail_blocked must be set for HTTPException"
        )

    @pytest.mark.asyncio
    async def test_transient_error_does_not_set_guardrail_blocked(self):
        """Transient errors (not HTTPException) should NOT set
        guardrail_blocked. Uses the production _run_deferred_stream_guardrails."""

        class TransientErrorGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="transient",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                raise ConnectionError("Network timeout")

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            pass

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        guardrail = TransientErrorGuardrail()

        with patch("litellm.callbacks", [guardrail]):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)

        assert mock_logging_obj.model_call_details["metadata"].get("guardrail_blocked") is not True, (
            "guardrail_blocked must NOT be set for transient errors"
        )

    @pytest.mark.asyncio
    async def test_production_closure_integration(self):
        """Integration test: CSW stores args, then _fire_deferred_stream_logging
        fires the closure which calls _run_deferred_stream_guardrails."""
        hook_called = False
        logged_response = None
        modified_response = MagicMock()

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            nonlocal logged_response
            logged_response = args[0] if args else None

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="test",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                nonlocal hook_called
                hook_called = True
                return modified_response

        guardrail = TestGuardrail()

        async def _on_deferred_stream_complete(assembled_response, cache_hit):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=assembled_response,
                cache_hit=cache_hit,
            )

        mock_logging_obj._on_deferred_stream_complete = _on_deferred_stream_complete

        with patch("litellm.callbacks", [guardrail]):
            resp = await litellm.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "hi"}],
                mock_response="Hello!",
                stream=True,
                litellm_logging_obj=mock_logging_obj,
            )
            async for _ in resp:
                pass

            # CSW stored args; now simulate what ProxyLogging does
            request_data = {"litellm_logging_obj": mock_logging_obj}
            ProxyLogging._fire_deferred_stream_logging(request_data)

            await asyncio.sleep(0)
            await asyncio.sleep(0)

        assert hook_called is True, "Production closure must call guardrail hook"
        assert logged_response is modified_response, (
            "Production closure must pass guardrail-modified response to logging"
        )

    @pytest.mark.asyncio
    async def test_apply_guardrail_skipped_in_deferred_path(self):
        """Guardrails that define apply_guardrail should be SKIPPED in
        _run_deferred_stream_guardrails (they already ran via unified_guardrail's
        streaming end-of-stream block)."""
        from litellm.types.utils import GenericGuardrailAPIInputs

        apply_guardrail_called = False

        class ApplyGuardrailType(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="apply-type",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def apply_guardrail(
                self, inputs, request_data, input_type, logging_obj=None
            ) -> GenericGuardrailAPIInputs:
                nonlocal apply_guardrail_called
                apply_guardrail_called = True
                return inputs

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            pass

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        guardrail = ApplyGuardrailType()

        with patch("litellm.callbacks", [guardrail]):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)

        assert apply_guardrail_called is False, "apply_guardrail guardrails must be SKIPPED in deferred path"

    @pytest.mark.asyncio
    async def test_streaming_iterator_hook_skipped_in_deferred_path(self):
        """regression test: guardrails that define async_post_call_streaming_iterator_hook must be SKIPPED in _run_deferred_stream_guardrails.
        The iterator hook already scanned the assembled response in the streaming
        pipeline"""
        success_hook_called = False

        class IteratorHookGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="iterator-hook",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
                async for chunk in response:
                    yield chunk

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                nonlocal success_hook_called
                success_hook_called = True
                return response

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            pass

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        guardrail = IteratorHookGuardrail()

        with patch("litellm.callbacks", [guardrail]):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)

        assert success_hook_called is False, (
            "Guardrails that implement async_post_call_streaming_iterator_hook "
            "must be SKIPPED in deferred path — the iterator hook already ran"
        )

    @pytest.mark.asyncio
    async def test_hooks_receive_merged_guardrail_data(self):
        """Hooks must receive guardrail_data (the merged dict from
        _check_and_merge_model_level_guardrails), not the original
        captured_data.  This ensures model-level non-default guardrails
        are visible to any inner should_run_guardrail re-checks.

        Uses a deep-copy mock to break the shallow-copy side-effect that
        would otherwise mask the bug — verifying the code is explicitly
        correct, not correct-by-accident."""
        import copy

        hook_received_data = None

        class InspectingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="inspector",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                nonlocal hook_received_data
                hook_received_data = data
                return response

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            pass

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        guardrail = InspectingGuardrail()

        captured_data = {"model": "gpt-4", "metadata": {"existing_key": "value"}}

        def mock_merge(data, llm_router):
            """Return a fully independent dict (deep copy) so the original
            captured_data is NOT mutated.  This simulates a correct merge
            implementation and proves _run_deferred_stream_guardrails uses
            the return value, not the original data."""
            merged = copy.deepcopy(data)
            merged["metadata"]["guardrails"] = ["model-guardrail"]
            merged["_merged_marker"] = True
            return merged

        with (
            patch("litellm.callbacks", [guardrail]),
            patch(
                "litellm.proxy.utils.check_and_merge_model_level_guardrails",
                side_effect=mock_merge,
            ),
        ):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data=captured_data,
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        assert hook_received_data is not None, "Guardrail hook must be called"
        assert hook_received_data.get("_merged_marker") is True, (
            "Hook must receive guardrail_data (merged), not original captured_data"
        )
        assert "model-guardrail" in hook_received_data.get("metadata", {}).get("guardrails", []), (
            "Hook data must contain model-level guardrails"
        )

    @pytest.mark.asyncio
    async def test_multiple_guardrails_all_receive_merged_data(self):
        """When multiple guardrails are configured, ALL of them must receive
        guardrail_data (merged), not just the first one."""
        import copy

        received_data_per_guardrail = {}

        class TaggedGuardrail(CustomGuardrail):
            def __init__(self, name):
                super().__init__(
                    guardrail_name=name,
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                received_data_per_guardrail[self.guardrail_name] = data
                return response

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            pass

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        guardrail_a = TaggedGuardrail("guardrail-a")
        guardrail_b = TaggedGuardrail("guardrail-b")

        captured_data = {"model": "gpt-4", "metadata": {}}

        def mock_merge(data, llm_router):
            merged = copy.deepcopy(data)
            merged["metadata"]["guardrails"] = ["guardrail-a", "guardrail-b"]
            merged["_merged_marker"] = True
            return merged

        with (
            patch("litellm.callbacks", [guardrail_a, guardrail_b]),
            patch(
                "litellm.proxy.utils.check_and_merge_model_level_guardrails",
                side_effect=mock_merge,
            ),
        ):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data=captured_data,
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        for name in ("guardrail-a", "guardrail-b"):
            assert name in received_data_per_guardrail, f"{name} must be called"
            assert received_data_per_guardrail[name].get("_merged_marker") is True, (
                f"{name} must receive guardrail_data (merged), not captured_data"
            )

    @pytest.mark.asyncio
    async def test_logging_fires_even_if_guardrail_init_raises(self):
        """If _check_and_merge_model_level_guardrails raises during
        initialization, logging must still fire via the try/finally guard.
        This prevents silent logging loss on transient init errors."""
        logging_called = False

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        async def track_async_success(*args, **kwargs):
            nonlocal logging_called
            logging_called = True

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        def exploding_merge(data, llm_router):
            raise RuntimeError("Simulated init failure")

        with patch(
            "litellm.proxy.utils.check_and_merge_model_level_guardrails",
            side_effect=exploding_merge,
        ):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert logging_called is True, "Logging must fire even when guardrail initialization raises"

    @pytest.mark.asyncio
    async def test_deferred_logging_forces_async_for_sync_classified_call_type(self):
        """
        Regression: proxy deferred streaming logging must reach the async success
        handler (which runs the async-only DB/spend logger) even when the call
        type is classified as a sync SDK request by _is_sync_litellm_request.

        Without prefer_async_handlers=True, an async proxy stream whose
        litellm_params lacks a recognized async marker would enter the sync
        branch of dispatch_success_handlers and silently skip spend tracking.

        Uses the real dispatch_success_handlers via the production
        _run_deferred_stream_guardrails entrypoint.
        """
        import time

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        logging_obj = LiteLLMLoggingObj(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",  # not pass_through_endpoint
            start_time=time.time(),
            litellm_call_id="test-id",
            function_id="fn",
        )
        # litellm_params with no recognized async marker -> classified sync.
        logging_obj.model_call_details["litellm_params"] = {}
        assert LiteLLMLoggingObj.is_sync_litellm_request({}) is True

        with (
            patch.object(logging_obj, "async_success_handler", new_callable=AsyncMock) as mock_async,
            patch.object(logging_obj, "success_handler", new_callable=MagicMock) as mock_sync,
            patch.object(
                logging_obj,
                "_should_run_sync_callbacks_for_async_calls",
                return_value=False,
            ),
            patch("litellm.callbacks", [PostCallGuardrail()]),
        ):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data={"model": "gpt-4o-mini", "metadata": {}},
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

            await asyncio.sleep(0)
            await asyncio.sleep(0)

        mock_async.assert_awaited_once()
        mock_sync.assert_not_called()


# ---------------------------------------------------------------------------
# 7. _fire_deferred_stream_logging
# ---------------------------------------------------------------------------


class TestFireDeferredStreamLogging:
    @pytest.mark.asyncio
    async def test_fires_callback_with_stored_args(self):
        """_fire_deferred_stream_logging should call the deferred callback
        with the stored args."""
        callback_called = False
        callback_args = {}

        async def mock_callback(assembled_response, cache_hit):
            nonlocal callback_called, callback_args
            callback_called = True
            callback_args = {"response": assembled_response, "cache_hit": cache_hit}

        mock_logging_obj = MagicMock()
        mock_logging_obj._on_deferred_stream_complete = mock_callback
        mock_logging_obj._deferred_stream_complete_args = ("test_response", True)

        request_data = {"litellm_logging_obj": mock_logging_obj}
        ProxyLogging._fire_deferred_stream_logging(request_data)

        await asyncio.sleep(0)

        assert callback_called is True
        assert callback_args["response"] == "test_response"
        assert callback_args["cache_hit"] is True
        # Attributes should be cleared
        assert mock_logging_obj._on_deferred_stream_complete is None
        assert mock_logging_obj._deferred_stream_complete_args is None

    @pytest.mark.asyncio
    async def test_proxy_chat_stream_success_log_survives_garbage_collection_while_pending(self):
        model: Final = "gpt-4o"
        async with weakly_parked_logger() as logger:
            logging_obj: Final = Logging(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                call_type="acompletion",
                start_time=datetime(2026, 11, 16, 12, 0, 0),
                litellm_call_id="proxy-parked-stream",
                function_id="proxy-parked-stream",
                dynamic_async_success_callbacks=[logger],
            )
            logging_obj.update_environment_variables(
                model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": "proxy-parked-stream"}
            )
            wrapper: Final = CustomStreamWrapper(
                completion_stream=ModelResponseListIterator(
                    model_responses=[
                        ModelResponseStream(id="chatcmpl-parked", created=1763294400, model=model, choices=choices)
                        for choices in (
                            [StreamingChoices(index=0, delta=Delta(role="assistant", content="Hello there"))],
                            [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                        )
                    ]
                ),
                model=model,
                custom_llm_provider="openai",
                logging_obj=logging_obj,
                stream_options=None,
            )
            ProxyBaseLLMRequestProcessing(data={"model": model, "metadata": {}})._arm_deferred_stream_dispatch(
                response=wrapper,
                route_type="acompletion",
                user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                logging_obj=logging_obj,
            )

            with patch("litellm.callbacks", []):
                received: Final = "".join(
                    [chunk.choices[0].delta.content or "" async for chunk in wrapper if chunk.choices]
                )
                ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
                survived: Final = await logger.survives_collection()
                await drain_logging_tasks()

            assert (received, survived, logger.parks, logger.finished.is_set()) == ("Hello there", True, 1, True)

    @pytest.mark.asyncio
    async def test_noop_when_no_deferred_args(self):
        """_fire_deferred_stream_logging should be a no-op when no deferred
        args are stored."""
        mock_logging_obj = MagicMock()
        mock_logging_obj._on_deferred_stream_complete = None

        request_data = {"litellm_logging_obj": mock_logging_obj}
        # Should not raise
        ProxyLogging._fire_deferred_stream_logging(request_data)

    @pytest.mark.asyncio
    async def test_noop_when_no_logging_obj(self):
        """_fire_deferred_stream_logging should be a no-op when
        litellm_logging_obj is missing from request_data."""
        request_data = {}
        # Should not raise
        ProxyLogging._fire_deferred_stream_logging(request_data)

    @pytest.mark.asyncio
    async def test_short_stream_guardrail_info_populated(self):
        """Verify that _run_deferred_stream_guardrails populates
        guardrail_information for guardrails using async_post_call_success_hook
        (non-apply_guardrail path) even with short streams."""
        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"metadata": {}}

        logged_response = None

        async def track_async_success(*args, **kwargs):
            nonlocal logged_response
            logged_response = args[0] if args else None

        _attach_mock_success_dispatch(mock_logging_obj, track_async_success)

        class InfoWritingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="info-writer",
                    default_on=True,
                    event_hook=GuardrailEventHooks.post_call,
                )

            async def async_post_call_success_hook(
                self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
            ) -> Any:
                # Simulate writing guardrail_information
                metadata = data.setdefault("metadata", {})
                info_list = metadata.setdefault("standard_logging_guardrail_information", [])
                info_list.append({"guardrail_name": "info-writer", "status": "success"})
                return response

        guardrail = InfoWritingGuardrail()
        captured_data = {"model": "gpt-4", "metadata": {}}

        with patch("litellm.callbacks", [guardrail]):
            await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                captured_data=captured_data,
                captured_user_api_key_dict=UserAPIKeyAuth(api_key="test"),
                captured_logging_obj=mock_logging_obj,
                assembled_response=MagicMock(),
                cache_hit=False,
            )

        await asyncio.sleep(0)
        await asyncio.sleep(0)

        info = captured_data["metadata"].get("standard_logging_guardrail_information")
        assert info is not None, "guardrail_information should be populated"
        assert len(info) == 1
        assert info[0]["guardrail_name"] == "info-writer"


class TestResponsesIteratorDeferredLogging:
    """Regression for PR #38722 defect 2 on /v1/responses streams: when the
    proxy arms _on_deferred_stream_complete, the responses streaming iterator
    must store the logging coroutine for ProxyLogging._fire_deferred_stream_logging
    (which runs AFTER end-of-stream guardrail scans write guardrail_information)
    instead of dispatching immediately with a premature metadata snapshot."""

    def _iterator(self, logging_obj):
        from litellm.responses.streaming_iterator import (
            BaseResponsesAPIStreamingIterator,
        )

        iterator = object.__new__(BaseResponsesAPIStreamingIterator)
        iterator.logging_obj = logging_obj
        iterator.start_time = None
        iterator.completed_response = None
        iterator._completed_response_logged = False
        iterator._completed_response_cache_hit = None
        iterator._persist_completed_response_before_logging = False
        return iterator

    def _logging_obj(self):
        recorded = {}

        async def dispatch_success_handlers(result=None, **kwargs):
            recorded["dispatched"] = True

        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = dispatch_success_handlers
        return logging_obj, recorded

    @pytest.mark.asyncio
    async def test_armed_iterator_stores_deferred_coroutine(self):
        logging_obj, recorded = self._logging_obj()
        logging_obj._on_deferred_stream_complete = MagicMock()
        iterator = self._iterator(logging_obj)

        with patch("litellm.responses.streaming_iterator.spawn_logging_task") as mock_spawn_logging_task:
            iterator._log_completed_response(is_async=True)

        mock_spawn_logging_task.assert_not_called()
        args = logging_obj._deferred_stream_complete_args
        assert isinstance(args, tuple) and len(args) == 1
        assert "dispatched" not in recorded
        await args[0]
        assert recorded["dispatched"] is True

    @pytest.mark.asyncio
    async def test_unarmed_iterator_dispatches_immediately(self):
        logging_obj, recorded = self._logging_obj()
        logging_obj._on_deferred_stream_complete = None
        iterator = self._iterator(logging_obj)

        from litellm.responses import streaming_iterator

        created: Final[list[asyncio.Task[object]]] = []
        real_spawn_logging_task: Final = streaming_iterator.spawn_logging_task

        def tracking_spawn_logging_task(
            running_loop: asyncio.AbstractEventLoop,
            coroutine: Coroutine[object, object, object],
            *,
            task_name: str,
        ) -> asyncio.Task[object]:
            task: Final = real_spawn_logging_task(running_loop, coroutine, task_name=task_name)
            created.append(task)
            return task

        with patch(
            "litellm.responses.streaming_iterator.spawn_logging_task",
            side_effect=tracking_spawn_logging_task,
        ):
            iterator._log_completed_response(is_async=True)

        assert len(created) == 1
        await created[0]
        assert recorded["dispatched"] is True


class TestArmDeferredStreamDispatch:
    """Regression for PR #38722: the closure shape armed on logging_obj must
    match the args the stream's logging owner stores.  Bridged /v1/responses
    (LiteLLMCompletionStreamingIterator) shares its inner CustomStreamWrapper's
    logging_obj, which stores (assembled_response, cache_hit); arming the
    single-coroutine native closure there made _fire_deferred_stream_logging
    raise TypeError inside the streaming hook, leaking an in-stream 500 error
    frame on every streamed /v1/responses request."""

    def _processor(self):
        return ProxyBaseLLMRequestProcessing(data={"model": "gpt-test"})

    def _dispatch_recording_logging_obj(self):
        recorded = {}

        async def dispatch_success_handlers(
            result=None, start_time=None, end_time=None, cache_hit=None, prefer_async_handlers=False
        ):
            recorded["result"] = result
            recorded["cache_hit"] = cache_hit
            recorded["prefer_async_handlers"] = prefer_async_handlers

        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = dispatch_success_handlers
        logging_obj._on_deferred_stream_complete = None
        logging_obj._deferred_stream_complete_args = None
        return logging_obj, recorded

    @pytest.mark.asyncio
    async def test_bridged_responses_iterator_gets_csw_arg_shape(self):
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        logging_obj, recorded = self._dispatch_recording_logging_obj()
        bridged = object.__new__(LiteLLMCompletionStreamingIterator)

        self._processor()._arm_deferred_stream_dispatch(
            response=bridged,
            route_type="aresponses",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        assembled = object()
        logging_obj._deferred_stream_complete_args = (assembled, False)
        ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
        await asyncio.sleep(0)

        assert recorded["result"] is assembled
        assert recorded["cache_hit"] is False
        assert recorded["prefer_async_handlers"] is True

    @pytest.mark.asyncio
    async def test_text_completion_stream_logs_after_the_guardrails_finish(self):
        from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

        logging_obj, recorded = self._dispatch_recording_logging_obj()

        self._processor()._arm_deferred_stream_dispatch(
            response=TextCompletionStreamWrapper(completion_stream=MagicMock(), model="gpt-test"),
            route_type="atext_completion",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        assembled = object()
        logging_obj._deferred_stream_complete_args = (assembled, False)
        ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
        await asyncio.sleep(0)

        assert recorded["result"] is assembled
        assert recorded["cache_hit"] is False

    @pytest.mark.asyncio
    async def test_router_wrapped_bridged_iterator_gets_csw_arg_shape(self):
        """The router wraps iterators without _hidden_params in
        HiddenParamsAsyncIteratorWrapper before the proxy arms deferral, so
        every production streamed /v1/responses reaches arming wrapped;
        sniffing the wrapper instead of the inner iterator armed the 1-arg
        native closure against the CSW's 2-arg stored shape and leaked a
        TypeError 500 frame into the stream."""
        from litellm.litellm_core_utils.add_retry_fallback_headers import (
            HiddenParamsAsyncIteratorWrapper,
        )
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        logging_obj, recorded = self._dispatch_recording_logging_obj()
        wrapped = HiddenParamsAsyncIteratorWrapper(object.__new__(LiteLLMCompletionStreamingIterator))

        self._processor()._arm_deferred_stream_dispatch(
            response=wrapped,
            route_type="aresponses",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        assembled = object()
        logging_obj._deferred_stream_complete_args = (assembled, False)
        ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
        await asyncio.sleep(0)

        assert recorded["result"] is assembled
        assert recorded["cache_hit"] is False
        assert recorded["prefer_async_handlers"] is True

    @pytest.mark.asyncio
    async def test_native_stream_closure_enqueues_single_coroutine(self):
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        logging_obj, recorded = self._dispatch_recording_logging_obj()

        async def _agen():
            yield b"x"

        self._processor()._arm_deferred_stream_dispatch(
            response=_agen(),
            route_type="anthropic_messages",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )
        assert logging_obj._on_deferred_stream_complete is not None

        async def _logging_coroutine():
            return None

        coro = _logging_coroutine()
        logging_obj._deferred_stream_complete_args = (coro,)
        with (
            patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
                GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue"
            ) as mock_enqueue
        ):
            ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
            await asyncio.sleep(0)
        mock_enqueue.assert_called_once_with(async_coroutine=coro)
        assert recorded == {}
        coro.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route_type", ["anthropic_messages", "aresponses"])
    async def test_raw_generator_stream_storing_csw_arg_shape_dispatches_success(self, route_type):
        """Bridged /v1/messages returns AnthropicStreamWrapper's plain SSE
        generator, which shares its inner CustomStreamWrapper's logging_obj and
        so stores (assembled_response, cache_hit). The closure armed for a raw
        generator must accept that shape too, or _fire_deferred_stream_logging
        raises TypeError and the request loses its spend log and callbacks."""
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        logging_obj, recorded = self._dispatch_recording_logging_obj()

        async def _agen():
            yield b"x"

        self._processor()._arm_deferred_stream_dispatch(
            response=_agen(),
            route_type=route_type,
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        assembled = object()
        logging_obj._deferred_stream_complete_args = (assembled, True)
        with (
            patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
                GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue"
            ) as mock_enqueue
        ):
            ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
            await asyncio.sleep(0)

        mock_enqueue.assert_not_called()
        assert recorded["result"] is assembled
        assert recorded["cache_hit"] is True
        assert recorded["prefer_async_handlers"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stored_args", [(object(),), (object(), object(), object())])
    async def test_raw_generator_stream_with_unknown_arg_shape_logs_and_drops(self, stored_args, caplog):
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        logging_obj, recorded = self._dispatch_recording_logging_obj()

        async def _agen():
            yield b"x"

        self._processor()._arm_deferred_stream_dispatch(
            response=_agen(),
            route_type="anthropic_messages",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        logging_obj._deferred_stream_complete_args = stored_args
        with (
            patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
                GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue"
            ) as mock_enqueue,
            caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        ):
            ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
            await asyncio.sleep(0)

        mock_enqueue.assert_not_called()
        assert recorded == {}
        dropped = [r for r in caplog.records if r.getMessage().startswith("Deferred stream logging dropped")]
        assert len(dropped) == 1

    @pytest.mark.asyncio
    async def test_csw_closure_routes_through_deferred_stream_guardrails(self, monkeypatch):
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

        logging_obj, recorded = self._dispatch_recording_logging_obj()
        csw = object.__new__(CustomStreamWrapper)
        processor = self._processor()

        monkeypatch.setattr(  # test-quality-ok: empty the process-global callback registry so no ambient guardrail runs
            litellm, "callbacks", []
        )
        processor._arm_deferred_stream_dispatch(
            response=csw,
            route_type="acompletion",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )
        assembled = object()
        await logging_obj._on_deferred_stream_complete(assembled, False)
        await asyncio.sleep(0)

        assert recorded["result"] is assembled
        assert recorded["cache_hit"] is False
        assert recorded["prefer_async_handlers"] is True

    def test_non_native_route_generator_not_armed(self):
        logging_obj, _ = self._dispatch_recording_logging_obj()

        async def _agen():
            yield b"x"

        self._processor()._arm_deferred_stream_dispatch(
            response=_agen(),
            route_type="acompletion",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        assert logging_obj._on_deferred_stream_complete is None


@pytest.mark.asyncio
async def test_a_chatgpt_stream_priced_by_its_deployment_logs_its_input_and_output_costs_apart_after_the_guardrails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """litellm's own bill on the terminal usage must not read back as a charge ChatGPT reported, or the deferred
    success row books the whole cost as output for a model the cost map does not price"""
    recorder: Final = _RecordingLogger()
    logging_obj: Final = _chatgpt_logging_obj(recorder)
    _serve_chatgpt_reply(respx_mock, monkeypatch, tmp_path, _chatgpt_reply_stream("resp_chatgpt_priced"))
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    request_data: Final[dict[str, object]] = {"model": "chatgpt-luna", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(request_route="/v1/chat/completions")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chatgpt-luna",
                "litellm_params": {
                    "model": "chatgpt/gpt-6-luna",
                    "input_cost_per_token": 1e-7,
                    "output_cost_per_token": 5e-7,
                },
            }
        ]
    )
    GLOBAL_LOGGING_WORKER.start()

    with patch("litellm.callbacks", []):
        stream: Final = await router.acompletion(
            model="chatgpt-luna", messages=[{"role": "user", "content": "hi"}], stream=True, litellm_logging_obj=logging_obj
        )
        ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
            stream, "acompletion", user_api_key_dict, logging_obj
        )
        running_before: Final = frozenset(asyncio.all_tasks())
        frames: Final = proxy_server.async_data_generator(stream, user_api_key_dict, request_data)
        async for _ in frames:
            pass
        await frames.aclose()
        await _settle_stream_logging(running_before)
        await _wait_until(lambda: recorder.success_calls > 0)

    assert recorder.standard_logging_object is not None
    breakdown: Final = recorder.standard_logging_object["cost_breakdown"]
    assert breakdown is not None
    assert (breakdown["input_cost"], breakdown["output_cost"]) == pytest.approx((11 * 1e-7, 4 * 5e-7))
