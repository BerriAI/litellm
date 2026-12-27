import asyncio
import atexit
import json
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Final

import httpx2 as httpx
import pytest
import respx

from litellm.integrations.literal_ai import LiteralAILogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

START: Final = datetime(2026, 9, 1, 12, 0, 0)
ASSISTANT_MESSAGE: Final = {"role": "assistant", "content": "it ships tomorrow"}


@pytest.mark.parametrize(
    ("response", "expected_completion"),
    [
        pytest.param({"choices": [{"message": ASSISTANT_MESSAGE}]}, ASSISTANT_MESSAGE, id="chat-completion"),
        pytest.param({"choices": ["it ships tomorrow"]}, None, id="first-choice-is-text"),
        pytest.param({"choices": []}, None, id="no-choices"),
        pytest.param({"choices": "it ships tomorrow"}, None, id="choices-is-text"),
        pytest.param("it ships tomorrow", None, id="text-response"),
    ],
)
def test_literal_ai_step_carries_the_first_choice_message_only_when_the_response_has_one(
    response: object, expected_completion: object
) -> None:
    logger: Final = LiteralAILogger(literalai_api_key="literal-key")
    kwargs: Final = {
        "model": "gpt-4o",
        "litellm_params": {"metadata": {"step_id": "step-403"}},
        "standard_logging_object": {
            "metadata": {},
            "model_parameters": {"temperature": 0.2},
            "messages": [{"role": "user", "content": "where is my order?"}],
            "response": response,
            "error_str": None,
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
        },
    }

    step: Final = logger._prepare_log_data(kwargs, None, START, START + timedelta(seconds=2))

    assert step["id"] == "step-403"
    assert step["generation"]["messageCompletion"] == expected_completion
    assert step["generation"]["messages"] == [{"role": "user", "content": "where is my order?"}]


def _logged_call(model_parameters: dict[str, object], step_id: str) -> dict[str, object]:
    return {
        "model": "gpt-4o",
        "litellm_params": {"metadata": {"step_id": step_id}},
        "standard_logging_object": {
            "metadata": {},
            "model_parameters": model_parameters,
            "messages": [{"role": "user", "content": "where is my order?"}],
            "response": "it ships tomorrow",
            "error_str": None,
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
        },
    }


def test_literal_ai_reports_tools_without_removing_them_for_the_next_logger() -> None:
    tools: Final = [{"type": "function", "function": {"name": "track_order"}}]
    kwargs: Final = _logged_call({"temperature": 0.2, "tools": tools}, step_id="step-1")

    step: Final = LiteralAILogger(literalai_api_key="literal-key")._prepare_log_data(kwargs, None, START, START)

    assert step["generation"]["tools"] == tools
    assert step["generation"]["settings"] == {"temperature": 0.2}
    assert kwargs["standard_logging_object"]["model_parameters"] == {"temperature": 0.2, "tools": tools}


def test_literal_ai_sync_logging_uploads_each_step_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    monkeypatch.delenv("LITERAL_API_URL", raising=False)
    route: Final = respx_mock.post("https://literal.example/api/graphql").mock(
        return_value=httpx.Response(200, json={})
    )
    logger: Final = LiteralAILogger(literalai_api_key="literal-key", literalai_api_url="https://literal.example")

    for step_id in ("a", "b", "c", "d"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    uploads: Final = [json.loads(call.request.content)["variables"] for call in route.calls]
    assert [(upload["id_0"], upload["id_1"]) for upload in uploads] == [("a", "b"), ("c", "d")]
    assert not any("id_2" in upload for upload in uploads)
    assert logger.log_queue == []


class _HeldTimer:
    """Stands in for threading.Timer so a test decides when the flush interval has passed."""

    def __init__(self, interval: float, function: Callable[..., None], args: tuple[object, ...] = ()) -> None:
        self.interval: Final = interval
        self.daemon = False
        self._function: Final = function
        self._args: Final = args
        self._alive = False

    def start(self) -> None:
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def lose_thread_in_fork(self) -> None:
        """What os.fork does to a running timer in the child: the object is copied, its thread is not."""
        self._alive = False

    def fire(self) -> None:
        self._function(*self._args)
        self._alive = False


@pytest.fixture(autouse=True)
def held_timers(monkeypatch: pytest.MonkeyPatch) -> list[_HeldTimer]:
    timers: Final[list[_HeldTimer]] = []

    def hold(interval: float, function: Callable[..., None], args: tuple[object, ...] = ()) -> _HeldTimer:
        timers.append(_HeldTimer(interval, function, args))
        return timers[-1]

    monkeypatch.setattr(threading, "Timer", hold)
    return timers


def _recording_logger(
    uploaded: list[str], statuses: Sequence[int], flush_interval: float = float("inf")
) -> LiteralAILogger:
    """A logger whose uploads are recorded, and whose flush interval never passes unless a test sets one."""
    remaining_statuses: Final = iter(statuses)

    def record(request: httpx.Request) -> httpx.Response:
        status: Final = next(remaining_statuses, 200)
        if status == 200:
            variables: Final = json.loads(request.content)["variables"]
            uploaded.extend(value for name, value in variables.items() if name.startswith("id_"))
        return httpx.Response(status, json={})

    logger: Final = LiteralAILogger(literalai_api_key="literal-key", flush_interval=flush_interval)
    logger.sync_http_handler.client = httpx.Client(transport=httpx.MockTransport(record))
    return logger


def test_literal_ai_sync_logging_leaves_a_failed_upload_and_its_backlog_to_the_flush_timer(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "1")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[500])

    for step_id in ("a", "b", "c", "d"):
        logger.log_failure_event(_logged_call({}, step_id), None, START, START)
    assert uploaded == [], "a caller that logs after a failed upload must not upload the backlog itself"

    for timer in held_timers:
        timer.fire()
    logger.log_failure_event(_logged_call({}, "e"), None, START, START)

    assert uploaded == ["a", "b", "c", "d", "e"]
    assert logger.log_queue == []


def test_literal_ai_sync_logging_keeps_the_queue_capped_while_a_failed_upload_waits_for_the_timer(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "1")
    logger: Final = _recording_logger([], statuses=[500])
    logger.max_queue_size = 3

    for step_id in ("a", "b", "c", "d", "e"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    assert [step["id"] for step in logger.log_queue] == ["c", "d", "e"]


def test_literal_ai_sync_logging_uploads_one_batch_per_call_when_steps_arrive_during_its_upload(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    uploads: Final[list[list[str]]] = []
    logger: Final = LiteralAILogger(literalai_api_key="literal-key", flush_interval=7)

    def record(request: httpx.Request) -> httpx.Response:
        variables: Final = json.loads(request.content)["variables"]
        uploads.append([value for name, value in variables.items() if name.startswith("id_")])
        if len(uploads) == 1:
            logger.log_success_event(_logged_call({}, "from-another-call"), None, START, START)
        return httpx.Response(200, json={})

    logger.sync_http_handler.client = httpx.Client(transport=httpx.MockTransport(record))

    logger.log_failure_event(_logged_call({}, "a"), None, START, START)
    logger.log_failure_event(_logged_call({}, "b"), None, START, START)
    assert uploads == [["a", "b"]], "the call that filled the batch must not also upload a step logged meanwhile"

    held_timers[0].fire()
    assert uploads == [["a", "b"], ["from-another-call"]]


def test_literal_ai_sync_logging_drops_a_step_that_is_not_json_so_later_steps_still_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "1")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[])

    logger.log_success_event(_logged_call({"response_format": object()}, "not-json"), None, START, START)
    logger.log_success_event(_logged_call({}, "b"), None, START, START)
    logger.log_success_event(_logged_call({}, "c"), None, START, START)

    assert uploaded == ["b", "c"]
    assert logger.log_queue == []


def test_literal_ai_sync_logging_keeps_only_the_newest_steps_while_uploads_keep_failing(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    logger: Final = _recording_logger([], statuses=[500] * 5)
    logger.max_queue_size = 3

    for step_id in ("a", "b", "c", "d", "e"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)
    held_timers[0].fire()

    assert [step["id"] for step in logger.log_queue] == ["c", "d", "e"]


def test_literal_ai_sync_logging_after_a_quiet_period_uploads_on_the_flush_timer_not_in_the_call(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "100")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[], flush_interval=0.001)
    logger.last_flush_time -= 1

    logger.log_failure_event(_logged_call({}, "only"), None, START, START)
    assert uploaded == [], "a call after a quiet period must not wait for an upload"

    held_timers[0].fire()
    assert uploaded == ["only"]
    assert logger.log_queue == []


def test_literal_ai_sync_logging_uploads_a_partial_batch_when_no_further_call_arrives(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "100")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[500], flush_interval=7)
    logger.log_success_event(_logged_call({}, "a"), None, START, START)
    logger.log_success_event(_logged_call({}, "b"), None, START, START)
    assert [timer.interval for timer in held_timers] == [7]
    assert uploaded == []

    held_timers[0].fire()
    assert uploaded == []
    assert [timer.interval for timer in held_timers] == [7, 7]

    held_timers[1].fire()
    assert uploaded == ["a", "b"]
    assert logger.log_queue == []


def test_literal_ai_sync_logging_retries_a_failed_full_batch_when_no_further_call_arrives(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "1")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[500])
    logger.log_success_event(_logged_call({}, "a"), None, START, START)
    assert uploaded == []

    for timer in held_timers:
        timer.fire()

    assert uploaded == ["a"]
    assert logger.log_queue == []


def test_literal_ai_sync_logging_uploads_in_the_call_again_once_the_flush_timer_gets_an_upload_through(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "1")
    uploaded: Final[list[str]] = []
    statuses: Final = iter([500])
    logger: Final = LiteralAILogger(literalai_api_key="literal-key", flush_interval=float("inf"))

    def record(request: httpx.Request) -> httpx.Response:
        if next(statuses, 200) != 200:
            return httpx.Response(500, json={})
        step_id: Final = json.loads(request.content)["variables"]["id_0"]
        if step_id == "queued-behind-failure":
            logger.log_success_event(_logged_call({}, "logged-while-timer-drains"), None, START, START)
            assert "logged-while-timer-drains" in uploaded
        uploaded.append(step_id)
        return httpx.Response(200, json={})

    logger.sync_http_handler.client = httpx.Client(transport=httpx.MockTransport(record))
    logger.log_success_event(_logged_call({}, "failed"), None, START, START)
    logger.log_success_event(_logged_call({}, "queued-behind-failure"), None, START, START)
    assert uploaded == []

    held_timers[0].fire()

    assert uploaded == ["failed", "logged-while-timer-drains", "queued-behind-failure"]
    assert logger.log_queue == []


@pytest.mark.parametrize(
    ("batch_size", "statuses"),
    [
        pytest.param("100", [], id="partial-batch-waiting-for-the-timer"),
        pytest.param("1", [500], id="failed-upload-waiting-for-the-timer"),
    ],
)
def test_literal_ai_sync_logging_uploads_from_a_worker_forked_while_a_flush_timer_was_waiting(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer], batch_size: str, statuses: Sequence[int]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", batch_size)
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=statuses)
    logger.log_success_event(_logged_call({}, "before-fork"), None, START, START)
    assert uploaded == []
    held_timers[0].lose_thread_in_fork()

    logger.log_success_event(_logged_call({}, "in-worker"), None, START, START)
    assert len(held_timers) == 2
    held_timers[1].fire()

    assert uploaded == ["before-fork", "in-worker"]
    assert logger.log_queue == []


def test_literal_ai_sync_logging_retries_a_rejected_batch_without_growing_it(
    monkeypatch: pytest.MonkeyPatch, held_timers: list[_HeldTimer]
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    sizes: Final[list[int]] = []
    logger: Final = _recording_logger([], statuses=[])

    def reject(request: httpx.Request) -> httpx.Response:
        sizes.append(sum(name.startswith("id_") for name in json.loads(request.content)["variables"]))
        return httpx.Response(413, json={})

    logger.sync_http_handler.client = httpx.Client(transport=httpx.MockTransport(reject))

    for step_id in ("a", "b", "c", "d", "e", "f"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    held_timers[0].fire()
    held_timers[1].fire()

    assert sizes == [2, 2, 2]
    assert [step["id"] for step in logger.log_queue] == ["a", "b", "c", "d", "e", "f"]


def test_literal_ai_uploads_steps_still_queued_when_the_program_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "100")
    exit_callbacks: Final[list[tuple[object, tuple[object, ...]]]] = []
    monkeypatch.setattr(atexit, "register", lambda callback, *args: exit_callbacks.append((callback, args)))
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[])
    logger.log_success_event(_logged_call({}, "last"), None, START, START)
    assert uploaded == []

    for callback, args in exit_callbacks:
        callback(*args)

    assert uploaded == ["last"]
    assert logger.log_queue == []


def test_literal_ai_uploads_each_step_once_when_threads_log_together(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "3")
    uploaded: Final[list[str]] = []

    def record(request: httpx.Request) -> httpx.Response:
        variables: Final = json.loads(request.content)["variables"]
        uploaded.extend(value for name, value in variables.items() if name.startswith("id_"))
        return httpx.Response(200, json={})

    logger: Final = LiteralAILogger(literalai_api_key="literal-key")
    logger.sync_http_handler.client = httpx.Client(transport=httpx.MockTransport(record))
    step_ids: Final = [f"step-{number}" for number in range(300)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(lambda step_id: logger.log_success_event(_logged_call({}, step_id), None, START, START), step_ids)
        )
    logger._send_batch()

    assert sorted(uploaded) == sorted(step_ids)
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_literal_ai_keeps_steps_logged_while_a_flush_is_uploading() -> None:
    logger: Final = LiteralAILogger(literalai_api_key="literal-key")

    async def log_another_step(request: httpx.Request) -> httpx.Response:
        logger.log_success_event(_logged_call({}, "late"), None, START, START)
        return httpx.Response(200, json={})

    logger.async_httpx_client = AsyncHTTPHandler()
    logger.async_httpx_client.client = httpx.AsyncClient(transport=httpx.MockTransport(log_another_step))
    logger.log_success_event(_logged_call({}, "first"), None, START, START)

    await logger.flush_queue()

    assert [step["id"] for step in logger.log_queue] == ["late"]
