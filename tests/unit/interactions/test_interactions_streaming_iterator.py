"""
Regression test for LIT-4210: completing an async Interactions API stream must
not run the sync success_handler on the thread-pool executor concurrently with
async_success_handler (cross-thread pydantic mutation segfaults pydantic-core).
"""

import asyncio
import gc
import json
import time
import weakref
from datetime import datetime
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.interactions import streaming_iterator as interactions_streaming_iterator_module
from litellm.interactions.streaming_iterator import (
    InteractionsAPIStreamingIterator,
    SyncInteractionsAPIStreamingIterator,
)
from litellm.litellm_core_utils import thread_pool_executor as thread_pool_executor_module
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.llms.gemini.interactions.transformation import GoogleAIStudioInteractionsConfig
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.interactions import InteractionsAPIStreamingResponse


class RecordingCustomLogger(CustomLogger):
    def __init__(self):
        super().__init__()
        self.async_hook_fired = False

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.async_hook_fired = True

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        self.async_hook_fired = True


class RecordingExecutor:
    def __init__(self, inner):
        self._inner = inner
        self.submits: list = []

    def submit(self, fn, *args, **kwargs):
        self.submits.append(fn)
        return self._inner.submit(fn, *args, **kwargs)

    def submitted_for(self, logging_obj) -> list:
        return [fn for fn in self.submits if getattr(fn, "__self__", None) is logging_obj]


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


@pytest.mark.asyncio
async def test_custom_logger_only_never_submits_sync_success_handler(monkeypatch):
    recording_executor = RecordingExecutor(thread_pool_executor_module.executor)
    monkeypatch.setattr(thread_pool_executor_module, "executor", recording_executor)
    monkeypatch.setattr(interactions_streaming_iterator_module, "executor", recording_executor)

    recorder = RecordingCustomLogger()
    litellm.success_callback = [recorder]
    litellm._async_success_callback = [recorder]

    logging_obj = LitellmLogging(
        model="gemini/gemini-3-pro-preview",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="ainteraction",
        start_time=time.time(),
        litellm_call_id="lit-4210-test",
        function_id="lit-4210-test",
    )
    iterator = InteractionsAPIStreamingIterator(
        response=httpx.Response(200),
        model="gemini/gemini-3-pro-preview",
        interactions_api_config=None,
        logging_obj=logging_obj,
    )
    iterator.completed_response = InteractionsAPIStreamingResponse()

    existing_tasks = asyncio.all_tasks()
    iterator._handle_logging_completed_response()
    spawned_tasks = asyncio.all_tasks() - existing_tasks
    await asyncio.wait_for(asyncio.gather(*spawned_tasks, return_exceptions=True), timeout=5)

    assert recorder.async_hook_fired is True
    assert recording_executor.submitted_for(logging_obj) == []


class _SuccessRecorder(CustomLogger):
    def __init__(self):
        super().__init__()
        self.logged: list[tuple[datetime, object]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged.append((start_time, kwargs.get("completion_start_time")))


@pytest.mark.asyncio
async def test_stream_logs_its_first_event_time_measured_from_the_call_start():
    call_start: Final = datetime(2026, 10, 9, 12, 0, 0)
    recorder: Final = _SuccessRecorder()
    logging_obj: Final = LitellmLogging(
        model="gemini/gemini-3-pro-preview",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="ainteraction",
        start_time=call_start,
        litellm_call_id="interactions-stream",
        function_id="interactions-stream",
        dynamic_async_success_callbacks=[recorder],
    )
    events: Final = (
        {"event_type": "step.delta", "id": "interaction-1"},
        {"event_type": "interaction.completed", "id": "interaction-1", "status": "completed"},
    )
    response: Final = httpx.Response(200, content="".join(f"data: {json.dumps(e)}\n\n" for e in events).encode())
    iterator: Final = InteractionsAPIStreamingIterator(
        response=response,
        model="gemini/gemini-3-pro-preview",
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
    )
    tasks_before: Final = asyncio.all_tasks()

    _ = await iterator.__anext__()
    first_event_at: Final = logging_obj.completion_start_time
    _ = [event async for event in iterator]
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before))

    assert first_event_at is not None
    assert recorder.logged == [(call_start, first_event_at)]


class _CostRecorder(CustomLogger):
    def __init__(self):
        super().__init__()
        self.costs: list[object] = []
        self.logged_steps: list[object] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.costs.append(kwargs.get("response_cost"))
        self.logged_steps.append(getattr(response_obj, "steps", "not an interaction"))


def _song_stream(audio_deltas: int) -> tuple[dict[str, object], ...]:
    return (
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "lyrics"}},
        *(
            {"event_type": "step.delta", "index": 0, "delta": {"type": "audio", "mime_type": "audio/mpeg", "data": ""}}
            for _ in range(audio_deltas)
        ),
        {"event_type": "step.stop", "index": 0},
        {
            "event_type": "interaction.completed",
            "interaction": {
                "id": "interaction-1",
                "status": "completed",
                "model": "lyria-3-clip-preview",
                "usage": {"total_input_tokens": 11, "total_output_tokens": 0, "total_tokens": 11},
            },
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("audio_deltas", "songs"), [(1, 1), (0, 0), (2, 1)])
async def test_a_streamed_interaction_costs_the_rows_flat_price_for_the_song_it_streams(
    monkeypatch: pytest.MonkeyPatch, audio_deltas: int, songs: int
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    model: Final = "gemini/lyria-3-clip-preview"
    recorder: Final = _CostRecorder()
    logging_obj: Final = LitellmLogging(
        model=model,
        messages=[{"role": "user", "content": "a song"}],
        stream=True,
        call_type="acreate_interaction",
        start_time=datetime(2026, 12, 15, 12, 0, 0),
        litellm_call_id="interactions-song-stream",
        function_id="interactions-song-stream",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model=model, optional_params={}, litellm_params={}, custom_llm_provider="gemini"
    )
    iterator: Final = InteractionsAPIStreamingIterator(
        response=httpx.Response(
            200, content="".join(f"data: {json.dumps(e)}\n\n" for e in _song_stream(audio_deltas)).encode()
        ),
        model=model,
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="gemini",
    )
    tasks_before: Final = asyncio.all_tasks()

    events: Final = [event async for event in iterator]
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before))

    assert recorder.costs == [pytest.approx(songs * litellm.model_cost[model]["output_cost_per_image"])]
    assert events[-1].interaction is not None and "steps" not in events[-1].interaction
    assert events[-1].interaction["usage"].get("cost") == recorder.costs[0]
    assert recorder.logged_steps == [None], "the logged response is the provider's, with no steps added to it"


_LINE_SEPARATED_TEXT: Final = "before\u2028between\u2029after"


async def _first_event(
    iterator: InteractionsAPIStreamingIterator | SyncInteractionsAPIStreamingIterator,
) -> InteractionsAPIStreamingResponse:
    if isinstance(iterator, InteractionsAPIStreamingIterator):
        return await iterator.__anext__()
    return next(iterator)


@pytest.mark.asyncio
@pytest.mark.parametrize("iterator_cls", [InteractionsAPIStreamingIterator, SyncInteractionsAPIStreamingIterator])
async def test_stream_keeps_unicode_line_separators_inside_the_delta_text(
    iterator_cls: type[InteractionsAPIStreamingIterator] | type[SyncInteractionsAPIStreamingIterator],
) -> None:
    delta: Final = {"type": "text", "text": _LINE_SEPARATED_TEXT}
    event: Final = {"event_type": "step.delta", "id": "interaction-1", "delta": delta}
    iterator: Final = iterator_cls(
        response=httpx.Response(
            200, stream=httpx.ByteStream(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())
        ),
        model="gemini/gemini-3.1-pro-preview",
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=LitellmLogging(
            model="gemini/gemini-3.1-pro-preview",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="ainteraction",
            start_time=datetime(2026, 10, 9, 12, 0, 0),
            litellm_call_id="interactions-separators",
            function_id="interactions-separators",
        ),
    )

    first: Final = await _first_event(iterator)

    assert first.delta == delta


class _ParkedSuccessLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.parked: asyncio.Event = asyncio.Event()
        self.gate: weakref.ref[asyncio.Future[None]] | None = None
        self.logged: tuple[object, ...] = ()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        gate: Final[asyncio.Future[None]] = asyncio.get_running_loop().create_future()
        self.gate = weakref.ref(gate)
        self.parked.set()
        await gate
        self.logged = (*self.logged, response_obj)

    def open_gate(self) -> asyncio.Future[None] | None:
        gate: Final = self.gate() if self.gate is not None else None
        if gate is not None and not gate.done():
            gate.set_result(None)
        return gate


@pytest.mark.asyncio
async def test_pending_stream_success_log_survives_gc_and_is_awaited_by_shutdown_drain() -> None:
    recorder: Final = _ParkedSuccessLogger()
    logging_obj: Final = LitellmLogging(
        model="gemini/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="ainteraction",
        start_time=datetime(2026, 10, 9, 12, 0, 0),
        litellm_call_id="interactions-retained-log",
        function_id="interactions-retained-log",
        dynamic_async_success_callbacks=[recorder],
    )
    completed: Final = {"event_type": "interaction.completed", "id": "interaction-1", "status": "completed"}
    iterator: Final = InteractionsAPIStreamingIterator(
        response=httpx.Response(200, content=f"data: {json.dumps(completed)}\n\n".encode()),
        model="gemini/gemini-3.1-pro-preview",
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
    )

    try:
        streamed: Final = [event async for event in iterator]
        await asyncio.wait_for(recorder.parked.wait(), timeout=5)
        _ = gc.collect()

        assert recorder.open_gate() is not None
        await drain_logging_tasks()
        assert len(recorder.logged) == 1
        assert [event.event_type for event in streamed] == ["interaction.completed"]
    finally:
        _ = recorder.open_gate()
        await drain_logging_tasks()


_COST_OPT_IN_HEADER: Final = {"proxy_server_request": {"headers": {"X-LiteLLM-Include-Cost-In-Streaming-Usage": "true"}}}
_COMPLETED_USAGE: Final = {"total_tokens": 1500, "total_input_tokens": 1000, "total_output_tokens": 500}


async def _streamed_terminal_usage(
    iterator_cls: type[InteractionsAPIStreamingIterator] | type[SyncInteractionsAPIStreamingIterator],
    terminal_event: dict[str, object],
    litellm_params: dict[str, object],
) -> tuple[dict[str, object] | None, tuple[object, ...], object]:
    recorder: Final = _CostRecorder()
    logging_obj: Final = LitellmLogging(
        model="gemini/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acreate_interaction",
        start_time=datetime(2026, 10, 9, 12, 0, 0),
        litellm_call_id="interactions-stream-cost",
        function_id="interactions-stream-cost",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gemini/gemini-3.1-pro-preview",
        optional_params={},
        litellm_params=litellm_params,
        custom_llm_provider="gemini",
    )
    iterator: Final = iterator_cls(
        response=httpx.Response(200, stream=httpx.ByteStream(f"data: {json.dumps(terminal_event)}\n\n".encode())),
        model="gemini/gemini-3.1-pro-preview",
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
    )
    terminal: Final = await _first_event(iterator)
    await drain_logging_tasks()
    usage: Final = (terminal.interaction or {}).get("usage") or terminal.usage
    kept: Final = iterator.completed_response
    kept_usage: Final = ((kept.interaction or {}).get("usage") or kept.usage) if kept else None
    return (usage if isinstance(usage, dict) else None), tuple(recorder.costs), kept_usage


@pytest.mark.asyncio
@pytest.mark.parametrize("iterator_cls", [InteractionsAPIStreamingIterator, SyncInteractionsAPIStreamingIterator])
@pytest.mark.parametrize(
    "terminal_event",
    [
        {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": _COMPLETED_USAGE}},
        {"event_type": "interaction.complete", "status": "completed", "usage": _COMPLETED_USAGE},
    ],
    ids=["interaction_completed_event", "legacy_completed_status_chunk"],
)
@pytest.mark.parametrize("opt_in", ["global_flag", "request_header"])
async def test_opted_in_stream_reports_the_logged_cost_on_its_terminal_usage(
    iterator_cls: type[InteractionsAPIStreamingIterator] | type[SyncInteractionsAPIStreamingIterator],
    terminal_event: dict[str, object],
    opt_in: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", opt_in == "global_flag")

    usage, logged_costs, provider_usage = await _streamed_terminal_usage(
        iterator_cls, terminal_event, _COST_OPT_IN_HEADER if opt_in == "request_header" else {}
    )

    assert usage is not None
    assert isinstance(usage.get("cost"), float) and usage["cost"] > 0, usage
    assert {key: value for key, value in usage.items() if key != "cost"} == _COMPLETED_USAGE
    assert provider_usage == _COMPLETED_USAGE
    if iterator_cls is InteractionsAPIStreamingIterator:
        assert logged_costs == (usage["cost"],)


@pytest.mark.asyncio
@pytest.mark.parametrize("iterator_cls", [InteractionsAPIStreamingIterator, SyncInteractionsAPIStreamingIterator])
async def test_stream_without_the_cost_opt_in_leaves_its_terminal_usage_untouched(
    iterator_cls: type[InteractionsAPIStreamingIterator] | type[SyncInteractionsAPIStreamingIterator],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", False)

    usage, _, _ = await _streamed_terminal_usage(
        iterator_cls,
        {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": _COMPLETED_USAGE}},
        {},
    )

    assert usage == _COMPLETED_USAGE


@pytest.mark.asyncio
async def test_opted_in_stream_still_delivers_a_final_event_it_cannot_price(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)

    usage, _, _ = await _streamed_terminal_usage(
        InteractionsAPIStreamingIterator,
        {
            "event_type": "interaction.completed",
            "interaction": {"status": "completed", "steps": "not-a-list", "usage": _COMPLETED_USAGE},
        },
        {},
    )

    assert usage == _COMPLETED_USAGE


_NO_TOKENS: Final = {"total_tokens": 0, "total_input_tokens": 0, "total_output_tokens": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("iterator_cls", [InteractionsAPIStreamingIterator, SyncInteractionsAPIStreamingIterator])
async def test_opted_in_stream_reports_no_cost_for_a_priced_model_that_billed_no_tokens(
    iterator_cls: type[InteractionsAPIStreamingIterator] | type[SyncInteractionsAPIStreamingIterator],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)

    usage, _, _ = await _streamed_terminal_usage(
        iterator_cls,
        {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": _NO_TOKENS}},
        {},
    )

    assert usage == _NO_TOKENS


class _HandOffExecutor:
    def __init__(self) -> None:
        self.handed_off = False
        self.priced_after_hand_off: tuple[bool, ...] = ()
        self.cost_details_at_hand_off: tuple[object, ...] = ()

    def submit(self, *_args: object, **_kwargs: object) -> None:
        self.handed_off = True


def test_sync_stream_prices_its_final_event_before_the_spend_handler_gets_the_logging_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    hand_off: Final = _HandOffExecutor()
    monkeypatch.setattr(interactions_streaming_iterator_module, "executor", hand_off)
    logging_obj: Final = LitellmLogging(
        model="gemini/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="create_interaction",
        start_time=datetime(2026, 10, 9, 12, 0, 0),
        litellm_call_id="interactions-stream-cost-order",
        function_id="interactions-stream-cost-order",
    )
    logging_obj.update_environment_variables(
        model="gemini/gemini-3.1-pro-preview", optional_params={}, litellm_params={}, custom_llm_provider="gemini"
    )
    price: Final = logging_obj.response_cost_calculator
    def recording_price(*args: object, **kwargs: object) -> float | None:
        hand_off.priced_after_hand_off = (*hand_off.priced_after_hand_off, hand_off.handed_off)
        return price(*args, **kwargs)

    log_success: Final = logging_obj.async_success_handler

    async def recording_async_handler(*args: object, **kwargs: object) -> None:
        hand_off.cost_details_at_hand_off = (*hand_off.cost_details_at_hand_off, logging_obj.cost_breakdown)
        await log_success(*args, **kwargs)

    monkeypatch.setattr(logging_obj, "response_cost_calculator", recording_price)
    monkeypatch.setattr(logging_obj, "async_success_handler", recording_async_handler)
    terminal_event: Final = {
        "event_type": "interaction.completed",
        "interaction": {"status": "completed", "usage": _COMPLETED_USAGE},
    }

    terminal: Final = next(
        SyncInteractionsAPIStreamingIterator(
            response=httpx.Response(200, stream=httpx.ByteStream(f"data: {json.dumps(terminal_event)}\n\n".encode())),
            model="gemini/gemini-3.1-pro-preview",
            interactions_api_config=GoogleAIStudioInteractionsConfig(),
            logging_obj=logging_obj,
        )
    )

    assert terminal.interaction is not None and terminal.interaction["usage"]["cost"] > 0
    assert hand_off.handed_off is True
    assert hand_off.priced_after_hand_off and not any(hand_off.priced_after_hand_off)
    assert hand_off.cost_details_at_hand_off == (None,)
