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
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any, Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict


import litellm
from litellm.caching.caching import Cache
from litellm.exceptions import GuardrailRaisedException
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.utils import GenericGuardrailAPIInputs, ModelResponseStream, StandardLoggingPayload
from litellm.utils import _dispatch_success_logging
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeGuardrail
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.utils import ProxyLogging
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator
from litellm.types.caching import DEFAULT_CACHING_SUPPORTED_CALL_TYPES, CachingSupportedCallTypes, LiteLLMCacheType
from litellm.types.guardrails import GuardrailEventHooks

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_mock_success_dispatch(mock_logging_obj, async_success_fn):
    """Match production entrypoint: ``_run_deferred_stream_guardrails`` uses dispatch."""

    async def dispatch_success_handlers(
        result=None, start_time=None, end_time=None, cache_hit=None, **kwargs
    ):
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
        self.success_calls: int = 0

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.standard_logging_object = cast(StandardLoggingPayload, kwargs["standard_logging_object"])
        self.success_calls += 1


class PostCallGuardrail(CustomGuardrail):
    """A post-call guardrail."""

    def __init__(self):
        super().__init__(
            guardrail_name="post-call",
            default_on=True,
            event_hook=GuardrailEventHooks.post_call,
        )

    async def async_post_call_success_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: Any
    ) -> Any:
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
        return ProxyBaseLLMRequestProcessing(
            data=data
        )._has_post_call_guardrails_for_passthrough()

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
async def test_deferred_flag_stores_and_executes_closure():
    """
    When defer_async_logging is True on logging_obj:
    1. wrapper_async stores a callable closure instead of calling create_task
    2. Calling the closure fires create_task
    3. Sync callbacks fire immediately (not deferred)
    """
    mock_logging_obj = MagicMock()
    mock_logging_obj.defer_async_logging = True
    mock_logging_obj.enqueue_deferred_logging = None

    await litellm.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="Hello!",
        litellm_logging_obj=mock_logging_obj,
    )

    # Closure was stored
    enqueue_fn = mock_logging_obj.enqueue_deferred_logging
    assert callable(enqueue_fn), "Closure should be stored on logging_obj"

    # Sync callbacks fired immediately
    mock_logging_obj.handle_sync_success_callbacks_for_async_calls.assert_called_once()

    # Calling the closure fires create_task
    created_tasks = []
    real_create_task = asyncio.create_task

    def tracking_create_task(coro):
        task = real_create_task(coro)
        created_tasks.append(task)
        return task

    with patch("asyncio.create_task", side_effect=tracking_create_task):
        enqueue_fn()

    assert len(created_tasks) >= 1, "Closure should fire asyncio.create_task"

    for task in created_tasks:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass


@pytest.mark.asyncio
async def test_deferred_slot_keeps_the_innermost_wrapper_result():
    """Nested @client wrappers exit through _dispatch_success_logging with one shared logging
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
        _dispatch_success_logging(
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
    assert logging_obj.handle_sync_success_callbacks_for_async_calls.call_count == 2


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
    assert recorder.standard_logging_object["metadata"]["usage_object"]["prompt_tokens_details"]["cached_tokens"] == 7333
    assert recorder.standard_logging_object["response_cost"] == pytest.approx(3 * 2e-7 + 7333 * 2e-8 + 23 * 1.25e-6)


_REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK: Final = ("pi", "ne", "ap", "ple")
_REPLY: Final = "".join(_REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK)


def _responses_sse_stream(usage: Mapping[str, object]) -> httpx.Response:
    message: Final = {
        "id": "msg_bridged",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": _REPLY, "annotations": []}],
    }
    completed: Final = {
        "id": "resp_bridged",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [message],
        "usage": usage,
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
            for delta in _REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK
        ),
        {"type": "response.completed", "response": completed},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
    )


_CHAT_DEPLOYMENT: Final = "openai/gpt-4o-mini"
_RESPONSES_DEPLOYMENT: Final = "openai/responses/gpt-4o-mini"
_REPORTED_USAGE: Final[Mapping[str, object]] = {
    "input_tokens": 12,
    "output_tokens": 6,
    "total_tokens": 18,
    "cost": 0.0042,
}
_BLOCKS: Final[Mapping[str, Callable[[], Exception]]] = MappingProxyType(
    {
        "blocked_with_http_exception": lambda: HTTPException(status_code=400, detail="blocked by guardrail"),
        "blocked_with_guardrail_raised_exception": lambda: GuardrailRaisedException(
            guardrail_name="finish-blocker", message="blocked by guardrail"
        ),
        "blocked_with_value_error": lambda: ValueError("blocked at the finish chunk"),
    }
)
_ROUTE_PATHS: Final[Mapping[str, str]] = MappingProxyType(
    {"acompletion": "/chat/completions", "aresponses": "/v1/responses"}
)


def _chat_delta(index: int, content: str) -> Mapping[str, str]:
    return {"role": "assistant", "content": content} if index == 0 else {"content": content}


def _chat_sse_stream() -> httpx.Response:
    chunk: Final[Mapping[str, object]] = {
        "id": "chatcmpl-plain",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
    }
    events: Final[tuple[Mapping[str, object], ...]] = (
        *(
            {**chunk, "choices": [{"index": 0, "delta": _chat_delta(index, delta), "finish_reason": None}]}
            for index, delta in enumerate(_REPLY_DELTAS_BEFORE_THE_SAMPLED_FINISH_CHUNK)
        ),
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
    )


def _reported_responses_stream(_request: httpx.Request) -> httpx.Response:
    return _responses_sse_stream(_REPORTED_USAGE)


def _mock_provider_stream(
    respx_mock: respx.MockRouter, deployment: str, usage: Mapping[str, object] = _REPORTED_USAGE
) -> None:
    url, provider_stream = {
        _CHAT_DEPLOYMENT: ("https://api.openai.com/v1/chat/completions", _chat_sse_stream()),
        _RESPONSES_DEPLOYMENT: ("https://api.openai.com/v1/responses", _responses_sse_stream(usage)),
    }[deployment]
    respx_mock.post(url).mock(return_value=provider_stream)


def _send_provider_calls_through_respx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()


class _AuditOnlyGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="audit-only", default_on=True, event_hook=GuardrailEventHooks.post_call)
        self.audited: tuple[object, ...] = ()
        self.failures: tuple[Exception, ...] = ()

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
        self.failures = (*self.failures, original_exception)


class _FinishChunkBlocker(CustomGuardrail):
    def __init__(self, block: Exception) -> None:
        super().__init__(guardrail_name="finish-blocker", default_on=True, event_hook=GuardrailEventHooks.post_call)
        self.block = block

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[ModelResponseStream],
        request_data: dict[str, object],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        async for chunk in response:
            if chunk.choices and chunk.choices[0].finish_reason is not None:
                raise self.block
            yield chunk


class _LoggedRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    response_cost: float
    cache_hit: bool | None = None
    response: object = None


def _logged_response_kind(response: object) -> str | None:
    match response:
        case {"object": str() as kind}:
            return kind
        case _:
            return None


class _SpendRows(CustomLogger):
    rows: tuple[tuple[str, str | None, int, int, int, float, bool], ...] = ()

    def _record(self, status: str, kwargs: Mapping[str, object]) -> None:
        logged: Final = _LoggedRow.model_validate(kwargs["standard_logging_object"])
        self.rows = (
            *self.rows,
            (
                status,
                _logged_response_kind(logged.response),
                logged.prompt_tokens,
                logged.completion_tokens,
                logged.total_tokens,
                logged.response_cost,
                logged.cache_hit is True,
            ),
        )

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._record("success", kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._record("failure", kwargs)


def _spend_logged_call(model: str, call_type: str, call_id: str, rows: _SpendRows) -> Logging:
    return Logging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type=call_type,
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[rows],
        dynamic_async_failure_callbacks=[rows],
    )


class _RelayedChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    finish_reason: str | None = None


class _RelayedFrame(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str | None = None
    choices: tuple[_RelayedChoice, ...] = ()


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
            block: Final = _BLOCKS.get(ending)
            return () if block is None else (_FinishChunkBlocker(block()),)


def _relays_the_finish_chunk(frame: object) -> bool:
    text: Final = frame.decode() if isinstance(frame, bytes) else str(frame)
    if not text.startswith("data: {"):
        return False
    relayed: Final = _RelayedFrame.model_validate_json(text.removeprefix("data: "))
    return relayed.type == "response.completed" or any(choice.finish_reason is not None for choice in relayed.choices)


async def _settle_tasks_started_since(running: frozenset[asyncio.Task[object]]) -> None:
    started: Final = frozenset(asyncio.all_tasks()) - running
    if not started:
        return
    await asyncio.wait(started, timeout=2)
    await _settle_tasks_started_since(running | started)


async def _read_like_a_client(ending: str, relayed: AsyncGenerator[object, None]) -> None:
    try:
        async for frame in relayed:
            if ending == "left_mid_stream" or (ending == "left_at_finish" and _relays_the_finish_chunk(frame)):
                await relayed.aclose()
                return
    except HTTPException:
        assert ending == "blocked_with_http_exception"


async def _relay_guarded_stream(response: object, call_type: str, ending: str, logging_obj: Logging) -> None:
    from litellm.proxy import proxy_server

    request_data: Final[dict[str, object]] = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="sk-1", request_route=_ROUTE_PATHS[call_type])
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response, call_type, user_api_key_dict, logging_obj
    )

    async def client_gone() -> dict[str, str]:
        return {"type": "http.disconnect"}

    await _read_like_a_client(
        ending,
        proxy_server.async_data_generator(
            response,
            user_api_key_dict,
            request_data,
            Request({"type": "http", "method": "POST", "path": _ROUTE_PATHS[call_type], "headers": []}, client_gone),
        ),
    )


async def _relay_guarded_chat_stream(
    deployment: str, ending: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[_AuditOnlyGuardrail, _SpendRows]:
    running: Final = frozenset(asyncio.all_tasks())
    _send_provider_calls_through_respx(monkeypatch)
    audit: Final = _AuditOnlyGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [audit, *_stream_guardrails(ending)])
    rows: Final = _SpendRows()
    logging_obj: Final = _spend_logged_call(deployment, "acompletion", f"guarded-chat-{ending}", rows)
    response: Final = await litellm.acompletion(
        model=deployment,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        api_key="<API_KEY>",
        litellm_logging_obj=logging_obj,
    )
    await _relay_guarded_stream(response, "acompletion", ending, logging_obj)
    await _settle_tasks_started_since(running)
    return audit, rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "row_statuses", "audited", "failure_hooks"),
    [
        ("full_read", ("success",), 1, 0),
        ("blocked_with_http_exception", ("failure",), 0, 1),
        ("blocked_with_guardrail_raised_exception", ("failure",), 0, 1),
        ("blocked_with_value_error", ("failure",), 0, 1),
        ("blocked_with_custom_code_block", (), 0, 0),
        ("blocked_with_passthrough_block", (), 0, 0),
        ("left_at_finish", ("success",), 0, 0),
        ("left_mid_stream", ("success",), 0, 0),
    ],
)
@pytest.mark.parametrize("deployment", [_CHAT_DEPLOYMENT, _RESPONSES_DEPLOYMENT])
async def test_guarded_chat_stream_on_a_responses_deployment_ends_like_one_on_a_chat_deployment(
    deployment: str,
    ending: str,
    row_statuses: tuple[str, ...],
    audited: int,
    failure_hooks: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_provider_stream(respx_mock, deployment)
    audit, rows = await _relay_guarded_chat_stream(deployment, ending, monkeypatch)

    assert (tuple(row[0] for row in rows.rows), len(audit.audited), len(audit.failures)) == (
        row_statuses,
        audited,
        failure_hooks,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["full_read", "left_at_finish", "blocked_with_value_error"])
@pytest.mark.parametrize(
    ("usage", "billed"),
    [
        ({"input_tokens": 12, "output_tokens": 6, "total_tokens": 18, "cost": 0.0042}, (12, 6, 18, 0.0042)),
        ({"input_tokens": 12, "output_tokens": None, "total_tokens": 30, "cost": 0.0042}, (12, 18, 30, 0.0042)),
    ],
    ids=["reported_usage", "null_output_tokens"],
)
async def test_guarded_chat_stream_bridged_to_the_responses_api_logs_a_chat_completion_billed_at_reported_usage(
    ending: str,
    usage: Mapping[str, object],
    billed: tuple[int, int, int, float],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_provider_stream(respx_mock, _RESPONSES_DEPLOYMENT, usage)
    _, rows = await _relay_guarded_chat_stream(_RESPONSES_DEPLOYMENT, ending, monkeypatch)

    assert tuple(row[2:] for row in rows.rows) == ((*billed, False),)


async def _unguarded_bridged_chat_stream_row(call_id: str) -> StandardLoggingPayload:
    recorder: Final = _RecordingLogger()
    logging_obj: Final = Logging(
        model=_RESPONSES_DEPLOYMENT,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[recorder],
    )
    response: Final = await litellm.acompletion(
        model=_RESPONSES_DEPLOYMENT,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        api_key="<API_KEY>",
        litellm_logging_obj=logging_obj,
    )
    async for _ in response:
        pass
    await _wait_until(lambda: recorder.standard_logging_object is not None)
    assert recorder.standard_logging_object is not None
    return recorder.standard_logging_object


@pytest.mark.asyncio
async def test_bridged_chat_stream_missing_its_output_count_reports_the_breakdown_of_the_counts_it_bills(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _send_provider_calls_through_respx(monkeypatch)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            _responses_sse_stream(_REPORTED_USAGE),
            _responses_sse_stream({**_REPORTED_USAGE, "output_tokens": None}),
        ]
    )

    counted: Final = await _unguarded_bridged_chat_stream_row("bridged-chat-counted")
    missing: Final = await _unguarded_bridged_chat_stream_row("bridged-chat-missing")

    counted_breakdown: Final = counted["cost_breakdown"]
    assert counted_breakdown is not None and counted_breakdown["total_cost"] > 0
    assert (missing["response_cost"], missing["cost_breakdown"]) == (pytest.approx(0.0042), counted_breakdown)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cached_text", "provider_calls", "logged"),
    [
        ("hi", 1, ("success", "chat.completion", 12, 6, 18, 0.0, True)),
        ("bye", 2, ("success", "chat.completion", 12, 6, 18, 0.0042, False)),
    ],
    ids=["cache_hit", "cache_miss"],
)
async def test_cached_bridged_chat_stream_the_client_leaves_at_its_finish_chunk_logs_its_own_cache_status(
    cached_text: str,
    provider_calls: int,
    logged: tuple[str, str, int, int, int, float, bool],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running: Final = frozenset(asyncio.all_tasks())
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["aresponses"]))
    _send_provider_calls_through_respx(monkeypatch)
    provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=_reported_responses_stream
    )
    warm: Final = await litellm.aresponses(
        model=_CHAT_DEPLOYMENT,
        input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": cached_text}]}],
        stream=True,
        api_key="<API_KEY>",
    )
    assert isinstance(warm, ResponsesAPIStreamingIterator)
    async for _ in warm:
        pass
    await _settle_tasks_started_since(running)

    _, rows = await _relay_guarded_chat_stream(_RESPONSES_DEPLOYMENT, "left_at_finish", monkeypatch)

    assert (provider.call_count, rows.rows) == (provider_calls, (logged,))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "cached_call_types"),
    [
        pytest.param(_CHAT_DEPLOYMENT, DEFAULT_CACHING_SUPPORTED_CALL_TYPES, id="plain_chat-all_call_types"),
        pytest.param(_RESPONSES_DEPLOYMENT, DEFAULT_CACHING_SUPPORTED_CALL_TYPES, id="bridged-all_call_types"),
        pytest.param(_RESPONSES_DEPLOYMENT, ("aresponses",), id="bridged-aresponses_only"),
    ],
)
async def test_chat_stream_served_from_a_cache_a_full_read_filled_logs_a_cache_hit_when_the_client_leaves_at_finish(
    deployment: str,
    cached_call_types: tuple[CachingSupportedCallTypes, ...],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=list(cached_call_types))
    )
    _mock_provider_stream(respx_mock, deployment)
    await _relay_guarded_chat_stream(deployment, "full_read", monkeypatch)

    _, rows = await _relay_guarded_chat_stream(deployment, "left_at_finish", monkeypatch)

    assert (len(respx_mock.calls), [(row[0], row[5], row[6]) for row in rows.rows]) == (1, [("success", 0.0, True)])


@pytest.mark.asyncio
@pytest.mark.filterwarnings(
    "error:coroutine 'Logging.dispatch_success_handlers' was never awaited:RuntimeWarning",
    "error:Exception ignored in. <coroutine object Logging.dispatch_success_handlers:"
    "pytest.PytestUnraisableExceptionWarning",
)
@pytest.mark.parametrize(
    ("ending", "row_statuses"), [("blocked_with_value_error", ("failure",)), ("left_at_finish", ("success",))]
)
async def test_bridged_chat_stream_cut_off_before_its_chat_wrapper_finishes_leaves_no_unawaited_logging_coroutine(
    ending: str, row_statuses: tuple[str, ...], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_provider_stream(respx_mock, _RESPONSES_DEPLOYMENT)
    _, rows = await _relay_guarded_chat_stream(_RESPONSES_DEPLOYMENT, ending, monkeypatch)
    gc.collect()

    assert tuple(row[0] for row in rows.rows) == row_statuses


@pytest.mark.asyncio
async def test_guarded_responses_stream_the_client_leaves_once_it_completes_keeps_its_billed_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    running: Final = frozenset(asyncio.all_tasks())
    _mock_provider_stream(respx_mock, _RESPONSES_DEPLOYMENT)
    _send_provider_calls_through_respx(monkeypatch)
    monkeypatch.setattr(litellm, "callbacks", [_AuditOnlyGuardrail()])
    rows: Final = _SpendRows()
    logging_obj: Final = _spend_logged_call(_CHAT_DEPLOYMENT, "aresponses", "guarded-responses-left-at-finish", rows)
    response: Final = await litellm.aresponses(
        model=_CHAT_DEPLOYMENT, input="hi", stream=True, api_key="<API_KEY>", litellm_logging_obj=logging_obj
    )
    await _relay_guarded_stream(response, "aresponses", "left_at_finish", logging_obj)
    await _settle_tasks_started_since(running)

    assert rows.rows == (("success", "response", 12, 6, 18, 0.0042, False),)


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
    rows: tuple[Mapping[str, object], ...] = ()

    async def update_database(self, **kwargs: object) -> bool:
        self.rows = (*self.rows, kwargs)
        return False


async def _spend_rows_of_a_responses_stream_whose_hook_raises(
    raise_after: str, usage: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> tuple[tuple[tuple[object, ...], ...], tuple[Mapping[str, object], ...]]:
    running: Final = frozenset(asyncio.all_tasks())
    _mock_provider_stream(respx_mock, _RESPONSES_DEPLOYMENT, usage)
    _send_provider_calls_through_respx(monkeypatch)
    failure_rows: Final = _FailureSpendRows()
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _StreamEventBlocker(raise_after),
            ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, failure_rows)),
        ],
    )
    rows: Final = _SpendRows()
    logging_obj: Final = _spend_logged_call(_CHAT_DEPLOYMENT, "aresponses", "responses-hook-error", rows)
    response: Final = await litellm.aresponses(
        model=_CHAT_DEPLOYMENT, input="hi", stream=True, api_key="<API_KEY>", litellm_logging_obj=logging_obj
    )
    await _relay_guarded_stream(response, "aresponses", "blocked_with_value_error", logging_obj)
    await _settle_tasks_started_since(running)
    return rows.rows, failure_rows.rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "billed"),
    [
        (_REPORTED_USAGE, (12, 6, 18, 0.0042)),
        ({"input_tokens": 12, "output_tokens": None, "total_tokens": 30, "cost": 0.0042}, (12, 18, 30, 0.0042)),
    ],
    ids=["reported_usage", "null_output_tokens"],
)
async def test_responses_stream_a_hook_error_ends_after_response_completed_writes_only_its_success_row(
    usage: Mapping[str, object],
    billed: tuple[int, int, int, float],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows: Final = await _spend_rows_of_a_responses_stream_whose_hook_raises(
        "response.completed", usage, respx_mock, monkeypatch
    )

    assert rows == ((("success", "response", *billed, False),), ())


@pytest.mark.asyncio
async def test_responses_stream_a_hook_error_raised_mid_stream_still_writes_its_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    success_rows, failure_rows = await _spend_rows_of_a_responses_stream_whose_hook_raises(
        "response.created", _REPORTED_USAGE, respx_mock, monkeypatch
    )

    assert (success_rows, len(failure_rows)) == ((), 1)


async def _bridged_messages_stream_cost(guard: Literal["off", "allows", "blocks"], call_id: str) -> object:
    recorder: Final = _RecordingLogger()
    logging_obj: Final = Logging(
        model="openai/responses/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[recorder],
    )
    request_data: Final = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    response: Final = await litellm.anthropic.messages.acreate(
        model="openai/responses/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        stream=True,
        api_key="<API_KEY>",
        litellm_logging_obj=logging_obj,
    )
    if guard != "off":
        ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
            response, "anthropic_messages", UserAPIKeyAuth(), logging_obj
        )
    async for _ in response:
        pass
    if guard == "blocks":
        assert ProxyLogging._discard_deferred_stream_logging_for_failure(
            request_data, HTTPException(status_code=400, detail="blocked by guardrail")
        )
        return logging_obj.model_call_details["response_cost"]
    if guard == "allows":
        ProxyLogging.fire_deferred_stream_logging(request_data)
    await _wait_until(lambda: recorder.standard_logging_object is not None)
    assert recorder.standard_logging_object is not None
    return recorder.standard_logging_object["response_cost"]


@pytest.mark.asyncio
async def test_guarded_messages_stream_bridged_to_the_responses_api_bills_what_it_bills_unguarded(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _send_provider_calls_through_respx(monkeypatch)
    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=_reported_responses_stream)

    unguarded: Final = await _bridged_messages_stream_cost("off", "bridged-messages-unguarded")
    allowed: Final = await _bridged_messages_stream_cost("allows", "bridged-messages-allowed")
    blocked: Final = await _bridged_messages_stream_cost("blocks", "bridged-messages-blocked")

    assert isinstance(unguarded, float) and unguarded > 0
    assert (allowed, blocked) == pytest.approx((unguarded, unguarded))


# ---------------------------------------------------------------------------
# 3. Non-streaming regression: without flag, create_task fires normally
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_flag_fires_create_task_normally():
    """Without defer_async_logging, wrapper_async calls create_task as before."""
    created_tasks = []
    real_create_task = asyncio.create_task

    def tracking_create_task(coro):
        task = real_create_task(coro)
        created_tasks.append(task)
        return task

    with patch("asyncio.create_task", side_effect=tracking_create_task):
        await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello!",
        )

    assert len(created_tasks) >= 1

    for task in created_tasks:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass


# ---------------------------------------------------------------------------
# 4. Non-streaming: deferred success log is suppressed when guardrail raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("call_type", ["ocr", "aocr", "completion", "acompletion", "embedding", "responses"])
@pytest.mark.parametrize("exception_raised", [False, True])
def test_native_pending_logging_is_released_only_for_ocr(call_type: str, exception_raised: bool) -> None:
    pending: Final = MagicMock()
    enqueue: Final = MagicMock()
    logger: Final = MagicMock(
        call_type=call_type,
        _native_pending_logging=pending,
        enqueue_deferred_logging=enqueue,
    )

    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logger,
        exception_raised=exception_raised,
    )
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
        logging_obj=logger,
        exception_raised=exception_raised,
    )

    if call_type in ("ocr", "aocr"):
        pending.release.assert_called_once_with(not exception_raised)
        assert logger._native_pending_logging is None
    else:
        pending.release.assert_not_called()
        assert logger._native_pending_logging is pending
    if exception_raised:
        enqueue.assert_not_called()
    else:
        enqueue.assert_called_once_with()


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
        "Reset of enqueue_deferred_logging must live inside "
        "_flush_deferred_async_logging, not in the request path."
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
        created_tasks = []
        real_create_task = asyncio.create_task

        def tracking_create_task(coro):
            task = real_create_task(coro)
            created_tasks.append(task)
            return task

        resp = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello!",
            stream=True,
        )
        with patch("asyncio.create_task", side_effect=tracking_create_task):
            async for _ in resp:
                pass

        assert len(created_tasks) >= 1
        for task in created_tasks:
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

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
            async def async_post_call_success_hook(
                self, user_api_key_dict, data, response
            ):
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
        assert (
            logger_called is False
        ), "Non-guardrail logger should NOT be called by closure"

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

        assert (
            logged_response is modified_response
        ), "Logging must receive the guardrail-modified response"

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

        assert (
            logging_called is True
        ), "Logging must fire even when guardrail raises HTTPException"
        assert (
            mock_logging_obj.model_call_details["metadata"].get("guardrail_blocked")
            is True
        ), "guardrail_blocked must be set for HTTPException"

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

        assert (
            mock_logging_obj.model_call_details["metadata"].get("guardrail_blocked")
            is not True
        ), "guardrail_blocked must NOT be set for transient errors"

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
        assert (
            logged_response is modified_response
        ), "Production closure must pass guardrail-modified response to logging"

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

        assert (
            apply_guardrail_called is False
        ), "apply_guardrail guardrails must be SKIPPED in deferred path"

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

            async def async_post_call_streaming_iterator_hook(
                self, user_api_key_dict, response, request_data
            ):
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
        assert (
            hook_received_data.get("_merged_marker") is True
        ), "Hook must receive guardrail_data (merged), not original captured_data"
        assert "model-guardrail" in hook_received_data.get("metadata", {}).get(
            "guardrails", []
        ), "Hook data must contain model-level guardrails"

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
            assert (
                received_data_per_guardrail[name].get("_merged_marker") is True
            ), f"{name} must receive guardrail_data (merged), not captured_data"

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

        assert (
            logging_called is True
        ), "Logging must fire even when guardrail initialization raises"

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
            patch.object(
                logging_obj, "async_success_handler", new_callable=AsyncMock
            ) as mock_async,
            patch.object(
                logging_obj, "success_handler", new_callable=MagicMock
            ) as mock_sync,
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
                info_list = metadata.setdefault(
                    "standard_logging_guardrail_information", []
                )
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

        with patch("asyncio.create_task") as mock_create_task:
            iterator._log_completed_response(is_async=True)

        mock_create_task.assert_not_called()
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

        created = []
        real_create_task = asyncio.create_task

        def tracking_create_task(coro):
            task = real_create_task(coro)
            created.append(task)
            return task

        with patch("asyncio.create_task", side_effect=tracking_create_task):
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
    async def test_router_wrapped_bridged_iterator_gets_csw_arg_shape(self):
        """The router wraps iterators without _hidden_params in
        HiddenParamsAsyncIteratorWrapper before the proxy arms deferral, so
        every production streamed /v1/responses reaches arming wrapped;
        sniffing the wrapper instead of the inner iterator armed the 1-arg
        native closure against the CSW's 2-arg stored shape and leaked a
        TypeError 500 frame into the stream."""
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )
        from litellm.router_utils.add_retry_fallback_headers import (
            HiddenParamsAsyncIteratorWrapper,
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
        with patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
            GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue"
        ) as mock_enqueue:
            ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
            await asyncio.sleep(0)
        mock_enqueue.assert_called_once_with(async_coroutine=coro)
        assert recorded == {}
        coro.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route_type", ["anthropic_messages", "aresponses"])
    async def test_raw_generator_stream_storing_csw_arg_shape_dispatches_success(self, route_type: str):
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
        with patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
            GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue"
        ) as mock_enqueue:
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
