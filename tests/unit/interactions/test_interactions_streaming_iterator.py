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
from litellm.llms.vertex_ai.interactions.transformation import VertexAIInteractionsConfig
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
    assert recorder.logged_steps == [None], "the logged response is the provider's, with no steps added to it"


def _vertex_song_stream(audio_deltas: int) -> tuple[dict[str, object], ...]:
    return (
        {"event_type": "interaction.start", "interaction": {"id": "", "status": "in_progress"}},
        {"event_type": "content.start", "index": 0, "content": {"type": "text"}},
        {"event_type": "content.delta", "index": 0, "delta": {"type": "text", "text": "lyrics"}},
        {"event_type": "content.stop", "index": 0},
        *(
            {
                "event_type": "content.delta",
                "index": 1,
                "delta": {"type": "audio", "mime_type": "audio/mpeg", "data": ""},
            }
            for _ in range(audio_deltas)
        ),
        {
            "event_type": "interaction.complete",
            "interaction": {
                "id": "",
                "status": "completed",
                "usage": {"total_input_tokens": 0, "total_output_tokens": 533, "total_tokens": 533},
            },
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("audio_deltas", "songs"), [(1, 1), (0, 0), (2, 1)])
async def test_a_streamed_vertex_interaction_costs_the_rows_flat_price_for_the_song_it_streams(
    monkeypatch: pytest.MonkeyPatch, audio_deltas: int, songs: int
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    model: Final = "vertex_ai/lyria-3-clip-preview"
    recorder: Final = _CostRecorder()
    logging_obj: Final = LitellmLogging(
        model=model,
        messages=[{"role": "user", "content": "a song"}],
        stream=True,
        call_type="acreate_interaction",
        start_time=datetime(2026, 12, 15, 12, 0, 0),
        litellm_call_id="vertex-interactions-song-stream",
        function_id="vertex-interactions-song-stream",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model=model, optional_params={}, litellm_params={}, custom_llm_provider="vertex_ai"
    )
    iterator: Final = InteractionsAPIStreamingIterator(
        response=httpx.Response(
            200, content="".join(f"data: {json.dumps(e)}\n\n" for e in _vertex_song_stream(audio_deltas)).encode()
        ),
        model=model,
        interactions_api_config=VertexAIInteractionsConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai",
    )
    tasks_before: Final = asyncio.all_tasks()

    events: Final = [event async for event in iterator]
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before))

    assert recorder.costs == [pytest.approx(songs * litellm.model_cost[model]["output_cost_per_image"])]
    assert events[-1].event_type == "interaction.complete", "the client reads the provider's own terminal event"


def _priced_text_stream(usage: dict[str, object] | None, *, legacy: bool) -> tuple[dict[str, object], ...]:
    interaction: Final[dict[str, object]] = {
        "id": "interaction-1",
        "status": "completed",
        **({} if usage is None else {"usage": usage}),
    }
    return (
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "hi"}},
        interaction if legacy else {"event_type": "interaction.completed", "interaction": interaction},
    )


def _terminal_usage(event: InteractionsAPIStreamingResponse) -> object:
    return event.usage if event.interaction is None else event.interaction.get("usage")


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("opt_in", ["setting", "header", None])
async def test_the_terminal_stream_event_reports_the_cost_the_spend_log_bills_when_the_caller_opts_in(
    monkeypatch: pytest.MonkeyPatch, legacy: bool, sync: bool, opt_in: str | None
):
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", opt_in == "setting")
    request_headers: Final = {"X-LiteLLM-Include-Cost-In-Streaming-Usage": "true"} if opt_in == "header" else {}
    model: Final = "gemini/stream-cost-model"
    input_rate: Final = 0.001
    output_rate: Final = 0.002
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            model: {
                "input_cost_per_token": input_rate,
                "output_cost_per_token": output_rate,
                "litellm_provider": "gemini",
                "mode": "chat",
            }
        },
    )
    usage: Final[dict[str, object]] = {"total_input_tokens": 7, "total_output_tokens": 4, "total_tokens": 11}
    recorder: Final = _CostRecorder()
    logging_obj: Final = LitellmLogging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="create_interaction" if sync else "acreate_interaction",
        start_time=datetime(2026, 12, 15, 12, 0, 0),
        litellm_call_id="interactions-cost-stream",
        function_id="interactions-cost-stream",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model=model,
        optional_params={},
        litellm_params={"proxy_server_request": {"headers": request_headers}},
        custom_llm_provider="gemini",
    )
    response: Final = httpx.Response(
        200, content="".join(f"data: {json.dumps(e)}\n\n" for e in _priced_text_stream(usage, legacy=legacy)).encode()
    )
    iterator_class: Final = SyncInteractionsAPIStreamingIterator if sync else InteractionsAPIStreamingIterator
    iterator: Final = iterator_class(
        response=response,
        model=model,
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="gemini",
    )
    tasks_before: Final = asyncio.all_tasks()

    events: Final = list(iterator) if sync else [event async for event in iterator]
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before))

    expected_cost: Final = 7 * input_rate + 4 * output_rate
    assert _terminal_usage(events[-1]) == (usage if opt_in is None else {**usage, "cost": pytest.approx(expected_cost)})
    assert _terminal_usage(events[0]) is None, "only the terminal event carries a cost"
    if not sync:
        assert recorder.costs == [pytest.approx(expected_cost)], "the client reads the cost the spend log records"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row", "usage"),
    [
        pytest.param({}, {"total_input_tokens": 7, "total_output_tokens": 4}, id="unpriced model"),
        pytest.param({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, None, id="no usage reported"),
    ],
)
async def test_the_terminal_stream_event_is_unchanged_when_the_call_cannot_be_priced(
    monkeypatch: pytest.MonkeyPatch, row: dict[str, object], usage: dict[str, object] | None
):
    model: Final = "gemini/stream-cost-model"
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    monkeypatch.setattr(litellm, "model_cost", {model: {**row, "litellm_provider": "gemini", "mode": "chat"}})
    logging_obj: Final = LitellmLogging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acreate_interaction",
        start_time=datetime(2026, 12, 15, 12, 0, 0),
        litellm_call_id="interactions-unpriced-stream",
        function_id="interactions-unpriced-stream",
    )
    logging_obj.update_environment_variables(
        model=model, optional_params={}, litellm_params={}, custom_llm_provider="gemini"
    )
    terminal: Final = _priced_text_stream(usage, legacy=False)[-1]
    iterator: Final = InteractionsAPIStreamingIterator(
        response=httpx.Response(200, content=f"data: {json.dumps(terminal)}\n\n".encode()),
        model=model,
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="gemini",
    )
    tasks_before: Final = asyncio.all_tasks()

    events: Final = [event async for event in iterator]
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before))

    assert events[-1].model_dump(exclude_none=True) == {"object": "interaction", **terminal}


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


@pytest.mark.asyncio
async def test_a_completed_stream_counts_its_success_log_as_in_flight_until_it_is_logged() -> None:
    recorder: Final = _ParkedSuccessLogger()
    logging_obj: Final = LitellmLogging(
        model="gemini/gemini-3.1-pro-preview",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="ainteraction",
        start_time=datetime(2026, 10, 9, 12, 0, 0),
        litellm_call_id="interactions-in-flight-log",
        function_id="interactions-in-flight-log",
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
        _ = [event async for event in iterator]
        await asyncio.wait_for(recorder.parked.wait(), timeout=5)
        in_flight_while_it_runs: Final = logging_obj.stream_success_log_in_flight
        _ = recorder.open_gate()
        await asyncio.wait_for(logging_obj.stream_success_logged(), timeout=5)

        assert in_flight_while_it_runs
        assert len(recorder.logged) == 1
        assert not logging_obj.stream_success_log_in_flight
    finally:
        _ = recorder.open_gate()
        await drain_logging_tasks()
