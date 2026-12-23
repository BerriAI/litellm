import asyncio
import atexit
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Final

import httpx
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
    route: Final = respx_mock.post("https://literal.example/api/graphql").mock(return_value=httpx.Response(200, json={}))
    logger: Final = LiteralAILogger(literalai_api_key="literal-key", literalai_api_url="https://literal.example")

    for step_id in ("a", "b", "c", "d"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    uploads: Final = [json.loads(call.request.content)["variables"] for call in route.calls]
    assert [(upload["id_0"], upload["id_1"]) for upload in uploads] == [("a", "b"), ("c", "d")]
    assert not any("id_2" in upload for upload in uploads)
    assert logger.log_queue == []


def _recording_logger(uploaded: list[str], statuses: list[int]) -> LiteralAILogger:
    def record(request: httpx.Request) -> httpx.Response:
        status: Final = statuses.pop(0) if statuses else 200
        if status == 200:
            variables: Final = json.loads(request.content)["variables"]
            uploaded.extend(value for name, value in variables.items() if name.startswith("id_"))
        return httpx.Response(status, json={})

    logger: Final = LiteralAILogger(literalai_api_key="literal-key")
    logger.sync_http_handler.client = httpx.Client(transport=httpx.MockTransport(record))
    return logger


def test_literal_ai_sync_logging_uploads_a_failed_batch_again_with_the_next_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[500])

    for step_id in ("a", "b", "c", "d"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    assert uploaded == ["a", "b", "c"]
    assert [step["id"] for step in logger.log_queue] == ["d"]


def test_literal_ai_sync_logging_keeps_only_the_newest_steps_while_uploads_keep_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    logger: Final = _recording_logger([], statuses=[500] * 5)
    logger.max_queue_size = 3

    for step_id in ("a", "b", "c", "d", "e"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    assert [step["id"] for step in logger.log_queue] == ["c", "d", "e"]


def test_literal_ai_sync_logging_uploads_a_partial_batch_once_the_flush_interval_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "100")
    uploaded: Final[list[str]] = []
    logger: Final = _recording_logger(uploaded, statuses=[])
    logger.flush_interval = 0

    logger.log_success_event(_logged_call({}, "only"), None, START, START)

    assert uploaded == ["only"]
    assert logger.log_queue == []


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
        list(pool.map(lambda step_id: logger.log_success_event(_logged_call({}, step_id), None, START, START), step_ids))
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
