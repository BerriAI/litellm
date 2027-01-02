"""
Regression tests for LIT-4210: the streaming iterators must never run the sync
success_handler on the thread-pool executor concurrently with
async_success_handler. Concurrent mutation of the shared response object /
model_call_details from two threads segfaults pydantic-core (customer pods
crashed with exit 139 whenever any CustomLogger was registered).
"""

import asyncio
import gc
import json
import time
import weakref
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import datetime
from typing import Final, cast

import httpx
import pytest

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils import thread_pool_executor as thread_pool_executor_module
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.llms.xai.responses.transformation import XAIResponsesAPIConfig
from litellm.responses import streaming_iterator as responses_streaming_iterator_module
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator
from litellm.types.llms.openai import (
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamingResponse,
)
from litellm.types.utils import StandardLoggingPayload, Usage


class RecordingCustomLogger(CustomLogger):
    def __init__(self):
        super().__init__()
        self.async_hook_started: float | None = None
        self.async_hook_finished: float | None = None

    async def _record(self):
        self.async_hook_started = time.monotonic()
        await asyncio.sleep(0.2)
        self.async_hook_finished = time.monotonic()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        await self._record()

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        await self._record()


class RecordingExecutor:
    def __init__(self, inner):
        self._inner = inner
        self.submits: list = []

    def submit(self, fn, *args, **kwargs):
        self.submits.append((time.monotonic(), fn))
        return self._inner.submit(fn, *args, **kwargs)

    def submit_times_for(self, logging_obj) -> list:
        return [t for t, fn in self.submits if getattr(fn, "__self__", None) is logging_obj]


@pytest.fixture(autouse=True)
def _isolate_callbacks():
    saved = (
        litellm.callbacks,
        litellm.success_callback,
        litellm._async_success_callback,
        litellm.failure_callback,
        litellm._async_failure_callback,
    )
    yield
    (
        litellm.callbacks,
        litellm.success_callback,
        litellm._async_success_callback,
        litellm.failure_callback,
        litellm._async_failure_callback,
    ) = saved


@pytest.fixture
def recording_executor(monkeypatch):
    recording = RecordingExecutor(thread_pool_executor_module.executor)
    monkeypatch.setattr(thread_pool_executor_module, "executor", recording)
    monkeypatch.setattr(responses_streaming_iterator_module, "executor", recording)
    return recording


def _make_logging_obj() -> LitellmLogging:
    logging_obj = LitellmLogging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="aresponses",
        start_time=time.time(),
        litellm_call_id="lit-4210-test",
        function_id="lit-4210-test",
    )
    logging_obj.model_call_details["litellm_params"] = {"aresponses": True}
    return logging_obj


def _openai_responses_logging_obj() -> LitellmLogging:
    logging_obj: Final = _make_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    return logging_obj


def _make_iterator(logging_obj: LitellmLogging) -> ResponsesAPIStreamingIterator:
    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="gpt-5.4-nano",
        responses_api_provider_config=None,
        logging_obj=logging_obj,
    )
    iterator.completed_response = ResponsesAPIResponse(
        id="resp_lit4210",
        created_at=1700000000.0,
        model="gpt-5.4-nano",
        object="response",
        output=[],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        temperature=1.0,
        top_p=1.0,
    )
    return iterator


async def _await_tasks_spawned_since(existing: set["asyncio.Task[object]"]) -> None:
    spawned = asyncio.all_tasks() - existing
    await asyncio.wait_for(asyncio.gather(*spawned, return_exceptions=True), timeout=5)


@pytest.mark.asyncio
async def test_custom_logger_only_never_submits_sync_success_handler(recording_executor):
    recorder = RecordingCustomLogger()
    litellm.success_callback = [recorder]
    litellm._async_success_callback = [recorder]

    logging_obj = _make_logging_obj()
    iterator = _make_iterator(logging_obj)

    existing_tasks = asyncio.all_tasks()
    iterator._log_completed_response(is_async=True)
    await _await_tasks_spawned_since(existing_tasks)

    assert recorder.async_hook_started is not None
    assert recording_executor.submit_times_for(logging_obj) == []


@pytest.mark.asyncio
async def test_sync_callbacks_run_only_after_async_handler_completes(recording_executor):
    recorder = RecordingCustomLogger()
    sync_events: list = []

    def sync_callback(kwargs, response_obj, start_time, end_time):
        sync_events.append(time.monotonic())

    litellm.success_callback = [recorder, sync_callback]
    litellm._async_success_callback = [recorder]

    logging_obj = _make_logging_obj()
    iterator = _make_iterator(logging_obj)

    existing_tasks = asyncio.all_tasks()
    iterator._log_completed_response(is_async=True)
    await _await_tasks_spawned_since(existing_tasks)

    assert recorder.async_hook_finished is not None
    submit_times = recording_executor.submit_times_for(logging_obj)
    assert len(submit_times) == 1
    assert submit_times[0] >= recorder.async_hook_finished


class FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_payloads: tuple[StandardLoggingPayload, ...] = ()
        self.success_payloads: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failure_payloads = (
            *self.failure_payloads,
            cast(StandardLoggingPayload, kwargs["standard_logging_object"]),
        )

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.success_payloads = (
            *self.success_payloads,
            cast(StandardLoggingPayload, kwargs["standard_logging_object"]),
        )


class _ChunkRecorder:
    def __init__(self) -> None:
        self.chunks: tuple[ResponsesAPIStreamingResponse, ...] = ()

    async def drain(self, iterator: ResponsesAPIStreamingIterator) -> None:
        async for chunk in iterator:
            self.chunks = (*self.chunks, chunk)


_SEA_DELTAS = ("The sea ", "is wide ", "and deep.")
_SEA_PROMPT = "Write a 300 word story about the sea."
_UNREACHABLE_IMAGE_INPUT: list[dict[str, object]] = [
    {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Describe this picture."},
            {"type": "input_image", "image_url": "http://images.invalid/photo.png", "detail": "high"},
        ],
    }
]


_TOOL_ARGUMENT_DELTAS = ('{"city": ', '"Lisbon", ', '"unit": "celsius"}')


class _UpstreamThatTimesOutAfterThreeDeltas:
    headers: dict[str, str] = {}

    def __init__(self, event_type: str = "response.output_text.delta", deltas: tuple[str, ...] = _SEA_DELTAS) -> None:
        self.event_type = event_type
        self.deltas = deltas

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for sequence_number, delta in enumerate(self.deltas):
            event = {
                "type": self.event_type,
                "item_id": "item_1",
                "output_index": 0,
                "content_index": 0,
                "delta": delta,
                "sequence_number": sequence_number,
            }
            yield f"data: {json.dumps(event)}\n\n".encode()
        raise httpx.ReadTimeout("Timeout on reading data from socket")


class _UpstreamThatFailsWithUsageAfterThreeDeltas:
    headers: dict[str, str] = {}

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for sequence_number, delta in enumerate(_SEA_DELTAS):
            event = {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": delta,
                "sequence_number": sequence_number,
            }
            yield f"data: {json.dumps(event)}\n\n".encode()
        failed = {
            "type": "response.failed",
            "sequence_number": len(_SEA_DELTAS),
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 1700000000,
                "status": "failed",
                "model": "gpt-5.4-nano",
                "output": [],
                "error": {"code": "server_error", "message": "The model had an internal error"},
                "usage": {"input_tokens": 400, "output_tokens": 9, "total_tokens": 409},
            },
        }
        yield f"data: {json.dumps(failed)}\n\n".encode()


async def _failure_payload_after_mid_stream_timeout(
    monkeypatch: pytest.MonkeyPatch,
    request_input: str | list[dict[str, object]],
    upstream: _UpstreamThatTimesOutAfterThreeDeltas | None = None,
    background_fields: Mapping[str, object] | None = None,
    replays_stored_stream: bool = False,
) -> tuple[FailureRecorder, StandardLoggingPayload]:
    upstream_response: Final = upstream or _UpstreamThatTimesOutAfterThreeDeltas()
    recorder = FailureRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    logging_obj = _make_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    iterator = ResponsesAPIStreamingIterator(
        response=cast(httpx.Response, upstream_response),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        request_data={"model": "gpt-5.4-nano", "input": request_input, "stream": True, **(background_fields or {})},
        replays_stored_stream=replays_stored_stream,
    )
    received = _ChunkRecorder()

    with pytest.raises(litellm.Timeout, match="Timeout on reading data from socket"):
        await received.drain(iterator)
    assert [getattr(chunk, "delta", None) for chunk in received.chunks] == list(upstream_response.deltas)

    await iterator._await_pending_logging()
    (payload,) = recorder.failure_payloads
    return recorder, payload


@pytest.mark.asyncio
async def test_mid_stream_read_timeout_logs_failure_with_partial_usage_and_no_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, payload = await _failure_payload_after_mid_stream_timeout(monkeypatch, _SEA_PROMPT)

    assert payload["status"] == "failure"
    assert payload["prompt_tokens"] == litellm.token_counter(
        model="gpt-5.4-nano", messages=[{"role": "user", "content": _SEA_PROMPT}]
    )
    assert payload["completion_tokens"] == litellm.token_counter(
        model="gpt-5.4-nano", text="".join(_SEA_DELTAS), count_response_tokens=True
    )
    assert payload["response_cost"] > 0
    assert recorder.success_payloads == ()


@pytest.mark.asyncio
async def test_mid_stream_read_timeout_bills_the_tool_call_arguments_already_streamed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _UpstreamThatTimesOutAfterThreeDeltas(
        event_type="response.function_call_arguments.delta", deltas=_TOOL_ARGUMENT_DELTAS
    )
    _, payload = await _failure_payload_after_mid_stream_timeout(monkeypatch, _SEA_PROMPT, upstream)

    assert payload["status"] == "failure"
    assert payload["completion_tokens"] == litellm.token_counter(
        model="gpt-5.4-nano", text="".join(_TOOL_ARGUMENT_DELTAS), count_response_tokens=True
    )
    assert payload["response_cost"] > 0


@pytest.mark.asyncio
async def test_mid_stream_failure_of_a_background_response_bills_nothing_since_retrieving_it_bills_the_whole_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, payload = await _failure_payload_after_mid_stream_timeout(
        monkeypatch, _SEA_PROMPT, background_fields={"background": True}
    )

    assert payload["status"] == "failure"
    assert payload["completion_tokens"] == 0
    assert payload["response_cost"] == 0


@pytest.mark.asyncio
async def test_mid_stream_failure_of_a_resumed_background_stream_bills_nothing_since_its_create_bills_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, payload = await _failure_payload_after_mid_stream_timeout(monkeypatch, _SEA_PROMPT, replays_stored_stream=True)

    assert payload["status"] == "failure"
    assert payload["completion_tokens"] == 0
    assert payload["response_cost"] == 0


@pytest.mark.asyncio
async def test_mid_stream_failure_usage_estimate_never_fetches_image_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, payload = await _failure_payload_after_mid_stream_timeout(monkeypatch, _UNREACHABLE_IMAGE_INPUT)

    assert payload["status"] == "failure"
    assert payload["prompt_tokens"] == litellm.token_counter(
        model="gpt-5.4-nano",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this picture."},
                    {"type": "image_url", "image_url": {"url": "http://images.invalid/photo.png", "detail": "high"}},
                ],
            }
        ],
        use_default_image_token_count=True,
    )
    assert payload["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_mid_stream_failure_keeps_the_usage_the_provider_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = FailureRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    logging_obj = _make_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    iterator = ResponsesAPIStreamingIterator(
        response=cast(httpx.Response, _UpstreamThatFailsWithUsageAfterThreeDeltas()),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        request_data={"model": "gpt-5.4-nano", "input": _SEA_PROMPT, "stream": True},
    )

    with pytest.raises(MidStreamFallbackError, match="The model had an internal error"):
        await _ChunkRecorder().drain(iterator)
    await iterator._await_pending_logging()

    (payload,) = recorder.failure_payloads
    assert (payload["prompt_tokens"], payload["completion_tokens"]) == (400, 9)


_CREATED_RESPONSE_WITH_PRIORITY_TIER: Final[Mapping[str, object]] = {
    "id": "resp_partial",
    "object": "response",
    "created_at": 1700000000.0,
    "model": "gpt-5.4-nano",
    "status": "in_progress",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "service_tier": "priority",
}
_CREATED_WITH_PRIORITY_TIER: Final[Mapping[str, object]] = {
    "type": "response.created",
    "sequence_number": 0,
    "response": _CREATED_RESPONSE_WITH_PRIORITY_TIER,
}


def _text_delta(text: str, sequence_number: int) -> Mapping[str, object]:
    return {
        "type": "response.output_text.delta",
        "sequence_number": sequence_number,
        "item_id": "msg_partial",
        "output_index": 0,
        "content_index": 0,
        "delta": text,
    }


def _completed_after(text: str) -> Mapping[str, object]:
    return {
        "type": "response.completed",
        "sequence_number": 9,
        "response": {
            **_CREATED_RESPONSE_WITH_PRIORITY_TIER,
            "status": "completed",
            "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12},
        },
    }


def _live_iterator(
    logging_obj: LitellmLogging, upstream: object = None, background: bool = False
) -> ResponsesAPIStreamingIterator:
    return ResponsesAPIStreamingIterator(
        response=cast(httpx.Response, upstream or httpx.Response(200)),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4-nano", "input": "tell me a story", "background": background},
        custom_llm_provider="openai",
    )


class _UpstreamThatTimesOutAfterRelayingText:
    headers: dict[str, str] = {}

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time", 1)):
            yield f"data: {json.dumps(event)}\n\n".encode()
        raise httpx.ReadTimeout("Timeout on reading data from socket")


class _UpstreamThatCompletesThenTimesOut:
    headers: dict[str, str] = {}

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        events: Final = (
            _CREATED_WITH_PRIORITY_TIER,
            *(_text_delta(delta, sequence_number) for sequence_number, delta in enumerate(_SEA_DELTAS, start=1)),
            _completed_after("".join(_SEA_DELTAS)),
        )
        for event in events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        raise httpx.ReadTimeout("Timeout on reading data from socket")


@pytest.mark.asyncio
async def test_timeout_after_completed_response_ends_the_stream_and_bills_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = FailureRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    logging_obj: Final = _make_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    iterator: Final = _live_iterator(logging_obj, upstream=_UpstreamThatCompletesThenTimesOut())

    chunks: Final = _ChunkRecorder()
    await chunks.drain(iterator)
    await iterator._await_pending_logging()

    assert chunks.chunks[-1].type == "response.completed"
    assert len(recorder.success_payloads) == 1
    success_payload: Final = recorder.success_payloads[0]
    response_payload: Final = success_payload["response"]
    assert isinstance(response_payload, dict)
    usage: Final = cast(dict[str, object], response_payload["usage"])
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (5, 7, 12)
    assert recorder.failure_payloads == ()
    assert logging_obj.model_call_details.get("combined_usage_object") is None


class _UpstreamThatTimesOutAfterCreated:
    headers: dict[str, str] = {}

    def __init__(self, **created_fields: object) -> None:
        self.created_fields = created_fields

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        created: Final = {
            **_CREATED_WITH_PRIORITY_TIER,
            "response": {**_CREATED_RESPONSE_WITH_PRIORITY_TIER, **self.created_fields},
        }
        for event in (created, _text_delta("Once upon a time", 1)):
            yield f"data: {json.dumps(event)}\n\n".encode()
        raise httpx.ReadTimeout("Timeout on reading data from socket")


async def _mid_stream_failure_payload(
    monkeypatch: pytest.MonkeyPatch, requested_tier: str | None, **created_fields: object
) -> StandardLoggingPayload:
    recorder: Final = FailureRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    logging_obj: Final = _make_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True}
        if requested_tier is None
        else {"stream": True, "service_tier": requested_tier},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    iterator: Final = _live_iterator(logging_obj, upstream=_UpstreamThatTimesOutAfterCreated(**created_fields))

    with pytest.raises(litellm.Timeout):
        await _ChunkRecorder().drain(iterator)
    await iterator._await_pending_logging()

    (payload,) = recorder.failure_payloads
    return payload


@pytest.mark.asyncio
async def test_mid_stream_failure_bills_the_relayed_text_at_the_tier_the_provider_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flex_requested: Final = await _mid_stream_failure_payload(monkeypatch, "flex", service_tier="default")
    nothing_requested: Final = await _mid_stream_failure_payload(monkeypatch, None, service_tier="default")

    assert nothing_requested["response_cost"] > 0
    assert flex_requested["response_cost"] == nothing_requested["response_cost"]


@pytest.mark.asyncio
async def test_mid_stream_failure_bills_nothing_when_the_provider_runs_the_response_in_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload: Final = await _mid_stream_failure_payload(monkeypatch, None, background=True)

    assert payload["status"] == "failure"
    assert (payload["completion_tokens"], payload["response_cost"]) == (0, 0)


def test_partial_response_on_disconnect_bills_the_relayed_text_at_the_served_service_tier():
    iterator: Final = _live_iterator(_make_logging_obj())
    for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time ", 1), _text_delta("a fox slept.", 2)):
        iterator._process_chunk(json.dumps(event))

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None
    assert incomplete_event.type == "response.incomplete"
    partial: Final = incomplete_event.response
    assert partial.status == "incomplete"
    assert getattr(partial, "service_tier") == "priority"
    assert partial.output[0].content[0].text == "Once upon a time a fox slept."
    assert partial.usage.output_tokens == litellm.token_counter(
        model="gpt-5.4-nano", text="Once upon a time a fox slept."
    )
    assert partial.usage.input_tokens == litellm.token_counter(
        model="gpt-5.4-nano", messages=[{"role": "user", "content": "tell me a story"}]
    )
    assert partial.usage.total_tokens == partial.usage.input_tokens + partial.usage.output_tokens


def _input_tokens_billed_on_disconnect(
    config: OpenAIResponsesAPIConfig, input_items: list[Mapping[str, object]]
) -> int:
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="gpt-5.4-nano",
        responses_api_provider_config=config,
        logging_obj=_make_logging_obj(),
        request_data={"model": "gpt-5.4-nano", "input": input_items},
        custom_llm_provider=config.custom_llm_provider,
    )
    for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("A persimmon.", 1)):
        iterator._process_chunk(json.dumps(event))
    incomplete_event: Final = iterator.partial_response_on_disconnect()
    assert incomplete_event is not None
    return incomplete_event.response.usage.input_tokens


@pytest.mark.parametrize("config", [OpenAIResponsesAPIConfig(), XAIResponsesAPIConfig()], ids=["openai", "xai"])
def test_a_disconnect_bills_no_input_for_resent_gemini_searches(config: OpenAIResponsesAPIConfig) -> None:
    question: Final = {"role": "user", "content": "Find a fruit tree"}
    follow_up: Final = {"role": "user", "content": "Which one fruits first?"}
    searches: Final = [search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon", "fig"])]

    with_searches: Final = _input_tokens_billed_on_disconnect(config, [question, *searches, follow_up])

    assert with_searches == _input_tokens_billed_on_disconnect(config, [question, follow_up])


def _reasoning_delta(event_type: str, text: str, sequence_number: int) -> Mapping[str, object]:
    return {
        "type": event_type,
        "sequence_number": sequence_number,
        "item_id": "rs_partial",
        "output_index": 0,
        "summary_index": 0,
        "content_index": 0,
        "delta": text,
    }


@pytest.mark.parametrize("event_type", ["response.reasoning_summary_text.delta", "response.reasoning_text.delta"])
def test_partial_response_on_disconnect_bills_a_stream_that_relayed_only_reasoning(event_type: str) -> None:
    iterator: Final = _live_iterator(_make_logging_obj())
    reasoning: Final = ("Weighing which fox ", "story fits best.")
    for event in (
        _CREATED_WITH_PRIORITY_TIER,
        *(_reasoning_delta(event_type, text, index) for index, text in enumerate(reasoning, start=1)),
    ):
        iterator._process_chunk(json.dumps(event))

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None, "a stream cut after reasoning deltas must still be billed"
    usage: Final = incomplete_event.response.usage
    assert usage.output_tokens == litellm.token_counter(model="gpt-5.4-nano", text="".join(reasoning))
    assert usage.output_tokens_details is not None, "the billed reasoning must be reported as reasoning tokens"
    assert usage.output_tokens_details.reasoning_tokens == usage.output_tokens
    assert usage.input_tokens == litellm.token_counter(
        model="gpt-5.4-nano", messages=[{"role": "user", "content": "tell me a story"}]
    )
    assert iterator.relayed_no_billable_output is False, "relayed reasoning is output the proxy must settle"


def test_partial_response_on_disconnect_never_fetches_image_dimensions_for_a_reasoning_only_stream() -> None:
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_make_logging_obj(),
        request_data={"model": "gpt-5.4-nano", "input": _UNREACHABLE_IMAGE_INPUT},
        custom_llm_provider="openai",
    )
    for event in (
        _CREATED_WITH_PRIORITY_TIER,
        _reasoning_delta("response.reasoning_summary_text.delta", "Looking at the picture.", 1),
    ):
        iterator._process_chunk(json.dumps(event))

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None, "the estimate must not depend on reaching the caller's image URL"
    assert incomplete_event.response.usage.input_tokens == litellm.token_counter(
        model="gpt-5.4-nano",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this picture."},
                    {"type": "image_url", "image_url": {"url": "http://images.invalid/photo.png", "detail": "high"}},
                ],
            }
        ],
        use_default_image_token_count=True,
    )


def test_partial_response_on_disconnect_bills_at_most_a_million_characters_of_relayed_reasoning() -> None:
    iterator: Final = _live_iterator(_make_logging_obj())
    oversized_reasoning: Final = "fox " * 300_000
    for event in (
        _CREATED_WITH_PRIORITY_TIER,
        _reasoning_delta("response.reasoning_summary_text.delta", oversized_reasoning, 1),
        _reasoning_delta("response.reasoning_summary_text.delta", "one more thought", 2),
    ):
        iterator._process_chunk(json.dumps(event))

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None
    assert incomplete_event.response.usage.output_tokens == litellm.token_counter(
        model="gpt-5.4-nano", text=oversized_reasoning[:1_000_000]
    )


def test_partial_response_on_disconnect_bills_relayed_reasoning_on_top_of_the_relayed_text() -> None:
    iterator: Final = _live_iterator(_make_logging_obj())
    for event in (
        _CREATED_WITH_PRIORITY_TIER,
        _reasoning_delta("response.reasoning_summary_text.delta", "Weighing which fox story fits best.", 1),
        _text_delta("Once upon a time", 2),
    ):
        iterator._process_chunk(json.dumps(event))

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None
    usage: Final = incomplete_event.response.usage
    reasoning_tokens: Final = litellm.token_counter(model="gpt-5.4-nano", text="Weighing which fox story fits best.")
    assert usage.output_tokens_details is not None
    assert usage.output_tokens_details.reasoning_tokens == reasoning_tokens
    assert usage.output_tokens == reasoning_tokens + litellm.token_counter(
        model="gpt-5.4-nano", text="Once upon a time"
    )
    assert incomplete_event.response.output[0].content[0].text == "Once upon a time"


@pytest.mark.asyncio
async def test_a_completed_stream_without_provider_usage_bills_the_relayed_reasoning_as_reasoning_tokens() -> None:
    iterator: Final = _live_iterator(_make_logging_obj())
    completed_without_usage: Final = {
        "type": "response.completed",
        "sequence_number": 9,
        "response": {**_CREATED_RESPONSE_WITH_PRIORITY_TIER, "status": "completed"},
    }
    for event in (
        _CREATED_WITH_PRIORITY_TIER,
        _reasoning_delta("response.reasoning_summary_text.delta", "Weighing which fox story fits best.", 1),
        _text_delta("Once upon a time", 2),
        completed_without_usage,
    ):
        iterator._process_chunk(json.dumps(event))

    usage: Final = iterator.completed_response.response.usage
    reasoning_tokens: Final = litellm.token_counter(model="gpt-5.4-nano", text="Weighing which fox story fits best.")
    assert usage.output_tokens_details.reasoning_tokens == reasoning_tokens
    assert usage.output_tokens == reasoning_tokens + litellm.token_counter(
        model="gpt-5.4-nano", text="Once upon a time"
    )


class _UpstreamThatTimesOutAfterRelayingOnlyReasoning:
    headers: dict[str, str] = {}

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for event in (
            _CREATED_WITH_PRIORITY_TIER,
            _reasoning_delta("response.reasoning_summary_text.delta", "Weighing which fox story fits best.", 1),
        ):
            yield f"data: {json.dumps(event)}\n\n".encode()
        raise httpx.ReadTimeout("Timeout on reading data from socket")


@pytest.mark.asyncio
async def test_mid_stream_failure_bills_a_stream_that_relayed_only_reasoning() -> None:
    logging_obj: Final = _openai_responses_logging_obj()
    iterator: Final = _live_iterator(logging_obj, upstream=_UpstreamThatTimesOutAfterRelayingOnlyReasoning())

    with pytest.raises(litellm.Timeout):
        await _ChunkRecorder().drain(iterator)
    await iterator._await_pending_logging()

    recorded: Final[object] = logging_obj.model_call_details.get("combined_usage_object")
    assert isinstance(recorded, Usage), "a stream that failed after reasoning deltas must still be billed"
    assert recorded.completion_tokens == litellm.token_counter(
        model="gpt-5.4-nano", text="Weighing which fox story fits best."
    )


async def test_native_responses_failure_without_local_counting_bills_zero_tokens_and_the_fixed_margin_before_returning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", {"global": {"fixed_amount": 0.001}})
    logging_obj: Final = _openai_responses_logging_obj()
    iterator: Final = _live_iterator(logging_obj)
    iterator._process_chunk(json.dumps(_CREATED_WITH_PRIORITY_TIER))
    iterator._process_chunk(json.dumps(_text_delta("Once upon a time", 1)))

    iterator._handle_failure(RuntimeError("upstream dropped"))
    recorded: Final[object] = logging_obj.model_call_details.get("combined_usage_object")
    recorded_cost: Final[object] = logging_obj.model_call_details.get("response_cost")
    await iterator._await_pending_logging()

    assert isinstance(recorded, Usage)
    assert (recorded.prompt_tokens, recorded.completion_tokens) == (0, 0)
    assert recorded_cost == pytest.approx(0.001)


def test_native_responses_disconnect_without_local_counting_bills_zero_tokens_and_the_fixed_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", {"global": {"fixed_amount": 0.001}})
    iterator: Final = _live_iterator(_openai_responses_logging_obj())
    created: Final[object] = iterator._process_chunk(json.dumps(_CREATED_WITH_PRIORITY_TIER))
    assert isinstance(created, ResponseCreatedEvent)
    iterator._process_chunk(json.dumps(_text_delta("Once upon a time", 1)))

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None
    assert (incomplete.response.id, incomplete.response.status) == (created.response.id, "incomplete")
    usage: Final = incomplete.response.usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (0, 0)
    assert usage.cost == pytest.approx(0.001)
    assert incomplete.response.output[0].content[0].text == "Once upon a time"


@pytest.mark.parametrize(("reported", "expected"), ((None, (0, 0, 0)), ((5, 7, 12), (5, 7, 12))))
async def test_native_responses_terminal_without_local_counting_preserves_reported_usage_only(
    monkeypatch: pytest.MonkeyPatch,
    reported: tuple[int, int, int] | None,
    expected: tuple[int, int, int],
) -> None:
    def count_tokens(**_kwargs: object) -> int:  # kwargs-ok: matches the tokenizer's two call forms
        return 9

    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "token_counter", count_tokens)
    iterator: Final = _live_iterator(_make_logging_obj())
    terminal: Final = {
        "type": "response.completed",
        "sequence_number": 2,
        "response": {
            **_CREATED_RESPONSE_WITH_PRIORITY_TIER,
            "status": "completed",
            "usage": dict(zip(("input_tokens", "output_tokens", "total_tokens"), reported)) if reported else None,
        },
    }
    for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time", 1), terminal):
        iterator._process_chunk(json.dumps(event))
    await iterator._await_pending_logging()

    completed: Final[object] = iterator.completed_response
    assert isinstance(completed, ResponseCompletedEvent)
    usage: Final = completed.response.usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == expected


def test_disconnecting_from_a_resumed_background_stream_bills_no_partial_answer():
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_make_logging_obj(),
        custom_llm_provider="openai",
        replays_stored_stream=True,
    )
    for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time ", 1), _text_delta("a fox slept.", 2)):
        iterator._process_chunk(json.dumps(event))

    assert iterator.partial_response_on_disconnect() is None


@pytest.mark.parametrize(
    "events",
    [
        (),
        (_CREATED_WITH_PRIORITY_TIER,),
        (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time", 1), _completed_after("Once upon a time")),
    ],
    ids=["nothing_relayed", "created_only", "already_completed"],
)
@pytest.mark.asyncio
async def test_partial_response_on_disconnect_is_none_when_there_is_nothing_to_bill_or_the_stream_billed_itself(
    events: tuple[Mapping[str, object], ...],
):
    iterator: Final = _live_iterator(_make_logging_obj())
    for event in events:
        iterator._process_chunk(json.dumps(event))

    assert iterator.partial_response_on_disconnect() is None
    await iterator._await_pending_logging()


@pytest.mark.asyncio
async def test_partial_response_on_disconnect_is_none_once_the_failure_log_billed_the_relayed_text():
    iterator: Final = _live_iterator(_make_logging_obj(), upstream=_UpstreamThatTimesOutAfterRelayingText())

    with pytest.raises(litellm.Timeout):
        await _ChunkRecorder().drain(iterator)

    assert iterator.partial_response_on_disconnect() is None
    await iterator._await_pending_logging()


def test_partial_response_on_disconnect_reports_the_relayed_text_of_a_background_response():
    iterator: Final = _live_iterator(_make_logging_obj(), background=True)
    for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time", 1)):
        iterator._process_chunk(json.dumps(event))

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None
    assert incomplete_event.response.output[0].content[0].text == "Once upon a time"


_PROVIDER_USAGE_AFTER_THE_CLIENT_LEFT: Final[Mapping[str, object]] = {
    "input_tokens": 1200,
    "input_tokens_details": {"cached_tokens": 1024},
    "output_tokens": 900,
    "output_tokens_details": {"reasoning_tokens": 832},
    "total_tokens": 2100,
}


class _UpstreamThatReasonsUntilReleased:
    """Sends response.created, then nothing until released, then a reasoning item and the provider's terminal usage."""

    headers: dict[str, str] = {}

    def __init__(self, fails_after_release: bool = False) -> None:
        self.released: Final = asyncio.Event()
        self.closed = False
        self._fails_after_release: Final = fails_after_release

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(_CREATED_WITH_PRIORITY_TIER)}\n\n".encode()
        await self.released.wait()
        if self._fails_after_release:
            raise httpx.ReadError("connection reset by peer")
        completed: Final = {
            "type": "response.completed",
            "sequence_number": 9,
            "response": {
                **_CREATED_RESPONSE_WITH_PRIORITY_TIER,
                "status": "completed",
                "usage": _PROVIDER_USAGE_AFTER_THE_CLIENT_LEFT,
            },
        }
        yield f"data: {json.dumps(completed)}\n\n".encode()

    async def aclose(self) -> None:
        self.closed = True


def _recorded_stream(
    monkeypatch: pytest.MonkeyPatch, upstream: _UpstreamThatReasonsUntilReleased
) -> tuple[ResponsesAPIStreamingIterator, FailureRecorder]:
    recorder: Final = FailureRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    logging_obj: Final = _make_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    return _live_iterator(logging_obj, upstream=upstream), recorder


async def _cancel_the_consumer_while_the_provider_is_reasoning(iterator: ResponsesAPIStreamingIterator) -> None:
    """What a client disconnect does: the read waiting on the provider is cancelled, then the wrappers close the stream."""
    assert (await iterator.__anext__()).type == "response.created"
    waiting_on_the_provider: Final = asyncio.ensure_future(iterator.__anext__())
    await asyncio.sleep(0)
    waiting_on_the_provider.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_on_the_provider
    await iterator.aclose()


@pytest.mark.asyncio
async def test_a_stream_cut_before_any_output_bills_the_usage_the_provider_reports_once_it_is_drained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()
    existing_tasks: Final = asyncio.all_tasks()

    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    assert upstream.closed is False, "closing here loses the provider's terminal usage"
    upstream.released.set()
    drained: Final = await iterator.settle_after_consumer_left(drain=True)
    await iterator._await_pending_logging()
    await _await_tasks_spawned_since(existing_tasks)

    assert drained is True
    assert upstream.closed is True
    (success_payload,) = recorder.success_payloads
    assert recorder.failure_payloads == ()
    assert (
        success_payload["prompt_tokens"],
        success_payload["completion_tokens"],
        success_payload["total_tokens"],
    ) == (1200, 900, 2100)
    usage: Final = cast(dict[str, dict[str, object]], cast(dict[str, object], success_payload["response"])["usage"])
    assert usage["prompt_tokens_details"]["cached_tokens"] == 1024
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 832
    assert iterator.partial_response_on_disconnect() is None, "a drained stream must not be billed a second time"


@pytest.mark.asyncio
async def test_a_drained_response_whose_success_logging_raises_stays_billable_with_the_usage_the_provider_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()

    def success_logging_that_raises(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging backend unavailable")

    monkeypatch.setattr(iterator.logging_obj, "dispatch_success_handlers", success_logging_that_raises)

    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    upstream.released.set()
    drained: Final = await iterator.settle_after_consumer_left(drain=True)
    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert drained is False, "True has the proxy skip the bill and the slot release for a success event that never ran"
    assert recorder.success_payloads == ()
    assert incomplete_event is not None
    billed: Final = incomplete_event.response.usage
    assert (billed.input_tokens, billed.output_tokens, billed.total_tokens) == (1200, 900, 2100)


_READ_ON_MODEL: Final = "read-on-failure-margin-model"
_READ_ON_CREATED: Final[Mapping[str, object]] = {
    "id": "resp_read_on",
    "object": "response",
    "created_at": 1700000000.0,
    "model": _READ_ON_MODEL,
    "status": "in_progress",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


class _UpstreamThatFailsTheResponseOnceReleased:
    headers: dict[str, str] = {}

    def __init__(self) -> None:
        self.released: Final = asyncio.Event()
        self.closed = False

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        yield f"data: {json.dumps({'type': 'response.created', 'sequence_number': 0, 'response': _READ_ON_CREATED})}\n\n".encode()
        await self.released.wait()
        failed: Final = {
            "type": "response.failed",
            "sequence_number": 1,
            "response": {
                **_READ_ON_CREATED,
                "status": "failed",
                "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            },
        }
        yield f"data: {json.dumps(failed)}\n\n".encode()

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_a_response_the_provider_failed_while_read_on_bills_the_margin_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            _READ_ON_MODEL: {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "litellm_provider": "openai",
                "mode": "responses",
            }
        }
    )
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"percentage": 0.2, "fixed_amount": 0.001}})
    upstream: Final = _UpstreamThatFailsTheResponseOnceReleased()
    logging_obj: Final = _make_logging_obj()
    logging_obj.update_environment_variables(
        model=_READ_ON_MODEL,
        optional_params={"stream": True},
        litellm_params={"custom_llm_provider": "openai", "aresponses": True},
    )
    iterator: Final = ResponsesAPIStreamingIterator(
        response=cast(httpx.Response, upstream),
        model=_READ_ON_MODEL,
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": _READ_ON_MODEL, "input": "tell me a story"},
        custom_llm_provider="openai",
    )
    iterator.outlive_consumer_until_settled()
    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    upstream.released.set()
    await iterator.settle_after_consumer_left(drain=True)

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None
    usage: Final = incomplete.response.usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (100, 50)
    assert usage.cost == pytest.approx((100 * 1e-6 + 50 * 2e-6) * 1.2 + 0.001)


@pytest.mark.parametrize("loop_turns_before_the_cancel", range(6))
@pytest.mark.asyncio
async def test_a_consumer_cancelled_just_as_the_terminal_event_arrives_still_bills_the_usage_the_provider_reports(
    monkeypatch: pytest.MonkeyPatch, loop_turns_before_the_cancel: int
) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()
    existing_tasks: Final = asyncio.all_tasks()
    assert (await iterator.__anext__()).type == "response.created"
    upstream.released.set()
    reading_the_terminal_event: Final = asyncio.ensure_future(iterator.__anext__())
    for _ in range(loop_turns_before_the_cancel):
        await asyncio.sleep(0)
    reading_the_terminal_event.cancel()
    await asyncio.gather(reading_the_terminal_event, return_exceptions=True)
    await iterator.aclose()

    await iterator.settle_after_consumer_left(drain=True)
    await iterator._await_pending_logging()
    await _await_tasks_spawned_since(existing_tasks)

    (success_payload,) = recorder.success_payloads
    assert recorder.failure_payloads == ()
    assert (
        success_payload["prompt_tokens"],
        success_payload["completion_tokens"],
        success_payload["total_tokens"],
    ) == (1200, 900, 2100), "an event the provider already sent must not be dropped by the cancel"


@pytest.mark.asyncio
async def test_a_stream_cut_after_its_terminal_event_was_logged_reports_that_the_success_event_owns_the_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()
    existing_tasks: Final = asyncio.all_tasks()
    upstream.released.set()
    assert [(await iterator.__anext__()).type for _ in range(2)] == ["response.created", "response.completed"]

    billed_by_the_success_event: Final = await iterator.settle_after_consumer_left(drain=True)
    await iterator._await_pending_logging()
    await _await_tasks_spawned_since(existing_tasks)

    assert billed_by_the_success_event is True, "False has the proxy release the parallel-request slot a second time"
    assert len(recorder.success_payloads) == 1
    assert upstream.closed is True


@pytest.mark.parametrize("outlives_its_consumer", [True, False], ids=["told_to_close", "never_kept_open"])
@pytest.mark.asyncio
async def test_a_cut_stream_that_is_not_drained_closes_the_provider_connection_and_bills_no_success(
    monkeypatch: pytest.MonkeyPatch, outlives_its_consumer: bool
) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    if outlives_its_consumer:
        iterator.outlive_consumer_until_settled()

    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    assert upstream.closed is not outlives_its_consumer
    drained: Final = await iterator.settle_after_consumer_left(drain=outlives_its_consumer is False)

    assert drained is False
    assert upstream.closed is True
    assert recorder.success_payloads == ()


@pytest.mark.asyncio
async def test_a_kept_open_stream_nobody_settles_closes_the_provider_connection_after_the_grace_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(responses_streaming_iterator_module, "RESPONSES_API_UNCLAIMED_STREAM_CLOSE_GRACE_SECONDS", 0)
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, _ = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()
    existing_tasks: Final = asyncio.all_tasks()

    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    await _await_tasks_spawned_since(existing_tasks)

    assert upstream.closed is True


@pytest.mark.asyncio
async def test_a_drained_stream_is_freed_without_a_cycle_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased()
    iterator, _ = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()
    existing_tasks: Final = asyncio.all_tasks()
    gc.collect()
    gc.disable()
    try:
        await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
        upstream.released.set()
        assert await iterator.settle_after_consumer_left(drain=True) is True
        await iterator._await_pending_logging()
        await _await_tasks_spawned_since(existing_tasks)
        freed: Final = weakref.ref(iterator)
        del iterator
        assert freed() is None, "a drained stream that waits for the cycle collector keeps its log record until then"
    finally:
        gc.enable()


@pytest.mark.asyncio
async def test_a_provider_failure_while_draining_a_cut_stream_logs_no_failure_since_the_proxy_bills_it_as_a_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _UpstreamThatReasonsUntilReleased(fails_after_release=True)
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()

    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    upstream.released.set()
    drained: Final = await iterator.settle_after_consumer_left(drain=True)
    await iterator._await_pending_logging()

    assert drained is False
    assert upstream.closed is True
    assert recorder.success_payloads == ()
    assert recorder.failure_payloads == (), (
        "a failure log releases the parallel-request slot the proxy's disconnect cleanup releases too"
    )


_TEXT_READ_WHILE_DRAINING: Final = "Once upon a time there was a stream"


class _UpstreamWhoseProviderFailsTheResponseOnceReleased:
    headers: dict[str, str] = {}

    def __init__(self, usage: dict[str, int | None]) -> None:
        self.released: Final = asyncio.Event()
        self.usage: Final = usage

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(_CREATED_WITH_PRIORITY_TIER)}\n\n".encode()
        await self.released.wait()
        yield f"data: {json.dumps(_text_delta(_TEXT_READ_WHILE_DRAINING, 8))}\n\n".encode()
        failed: Final = {
            "type": "response.failed",
            "sequence_number": 9,
            "response": {
                **_CREATED_RESPONSE_WITH_PRIORITY_TIER,
                "status": "failed",
                "error": {"code": "server_error", "message": "The model had an internal error"},
                "usage": self.usage,
            },
        }
        yield f"data: {json.dumps(failed)}\n\n".encode()

    async def aclose(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_counting", (False, True))
@pytest.mark.parametrize(
    ("usage", "billed_counts"),
    (
        ({"input_tokens": 400, "output_tokens": 9, "total_tokens": 409}, lambda estimated_output: (400, 9, 409)),
        (
            {"input_tokens": 400, "output_tokens": None, "total_tokens": None},
            lambda estimated_output: (400, estimated_output, 400 + estimated_output),
        ),
    ),
    ids=("reported", "null_output_tokens"),
)
async def test_a_response_the_provider_fails_while_draining_is_billable_with_the_usage_that_event_reports(
    monkeypatch: pytest.MonkeyPatch,
    disable_counting: bool,
    usage: dict[str, int | None],
    billed_counts: Callable[[int], tuple[int, int, int]],
) -> None:
    estimated_output: Final = (
        0
        if disable_counting
        else litellm.token_counter(model="gpt-5.4-nano", text=_TEXT_READ_WHILE_DRAINING, count_response_tokens=True)
    )
    monkeypatch.setattr(litellm, "disable_token_counter", disable_counting)
    upstream: Final = _UpstreamWhoseProviderFailsTheResponseOnceReleased(usage)
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()

    await _cancel_the_consumer_while_the_provider_is_reasoning(iterator)
    upstream.released.set()
    drained: Final = await iterator.settle_after_consumer_left(drain=True)
    await iterator._await_pending_logging()
    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert drained is False
    assert (recorder.success_payloads, recorder.failure_payloads) == ((), ())
    assert incomplete_event is not None, "no failure log bills a response that failed after its client left"
    billed: Final = incomplete_event.response.usage
    assert (billed.input_tokens, billed.output_tokens, billed.total_tokens) == billed_counts(estimated_output)


class _UpstreamThatFailsOnceReleasedAfterRelayingText:
    headers: dict[str, str] = {}

    def __init__(self) -> None:
        self.released: Final = asyncio.Event()

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for event in (_CREATED_WITH_PRIORITY_TIER, _text_delta("Once upon a time", 1)):
            yield f"data: {json.dumps(event)}\n\n".encode()
        await self.released.wait()
        raise httpx.ReadError("connection reset by peer")

    async def aclose(self) -> None:
        pass


@pytest.mark.asyncio
async def test_a_provider_failure_while_draining_leaves_the_relayed_text_billable_as_a_cut_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _UpstreamThatFailsOnceReleasedAfterRelayingText()
    iterator, recorder = _recorded_stream(monkeypatch, upstream)
    iterator.outlive_consumer_until_settled()
    assert [(await iterator.__anext__()).type for _ in range(2)] == ["response.created", "response.output_text.delta"]
    waiting_on_the_provider: Final = asyncio.ensure_future(iterator.__anext__())
    await asyncio.sleep(0)
    waiting_on_the_provider.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_on_the_provider
    await iterator.aclose()

    upstream.released.set()
    drained: Final = await iterator.settle_after_consumer_left(drain=True)
    await iterator._await_pending_logging()
    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert drained is False
    assert recorder.failure_payloads == ()
    assert incomplete_event is not None, "nothing else bills the text relayed before the provider failed"
    assert incomplete_event.response.output[0].content[0].text == "Once upon a time"
