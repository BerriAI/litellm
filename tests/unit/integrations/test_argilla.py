import asyncio
import json
import re
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.integrations.argilla import ArgillaLogger

ARGILLA_BASE_URL = "https://argilla.example.test"
USER_MESSAGE = {"role": "user", "content": "where is my order?"}


async def _cancel_background_tasks() -> None:
    background_tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in background_tasks:
        task.cancel()
    await asyncio.gather(*background_tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transformation_object", "standard_logging_object", "expected_fields"),
    [
        pytest.param(
            {"prompt": "messages", "answer": "response"},
            {"messages": [USER_MESSAGE], "response": "it ships tomorrow"},
            {"prompt": [USER_MESSAGE], "answer": "it ships tomorrow"},
            id="message-list-and-text-response",
        ),
        pytest.param(
            {"answer": "response", "prompt": "messages"},
            {"messages": USER_MESSAGE, "response": {"choices": [{"message": {"content": "it ships tomorrow"}}]}},
            {"answer": "it ships tomorrow", "prompt": [USER_MESSAGE]},
            id="single-message-and-chat-completion-response",
        ),
        pytest.param(
            {"prompt": "messages", "context": "messages", "answer": "response", "label": "response"},
            {"messages": [USER_MESSAGE, USER_MESSAGE], "response": {"choices": [{"message": {}}]}},
            {
                "prompt": [USER_MESSAGE, USER_MESSAGE],
                "context": [USER_MESSAGE, USER_MESSAGE],
                "answer": "",
                "label": "",
            },
            id="payload-field-reused-by-several-argilla-fields",
        ),
    ],
)
async def test_argilla_logger_sends_the_record_shaped_by_the_configured_field_mapping(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    transformation_object: dict[str, str],
    standard_logging_object: dict[str, object],
    expected_fields: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "argilla_transformation_object", transformation_object)
    respx_mock.get(f"{ARGILLA_BASE_URL}/api/v1/me/datasets", params={"name": "support-chats"}).mock(
        return_value=httpx.Response(200, json={"items": [{"id": "dataset-403"}]})
    )
    bulk_route = respx_mock.post(f"{ARGILLA_BASE_URL}/api/v1/datasets/dataset-403/records/bulk").mock(
        return_value=httpx.Response(200, json={})
    )
    logger = ArgillaLogger(
        argilla_api_key="argilla-key",
        argilla_dataset_name="support-chats",
        argilla_base_url=ARGILLA_BASE_URL,
        batch_size=1,
    )
    try:
        logger.log_success_event({"standard_logging_object": standard_logging_object}, None, None, None)
    finally:
        await _cancel_background_tasks()

    sent_request = bulk_route.calls.last.request
    assert json.loads(sent_request.content) == {"items": [{"fields": expected_fields}]}
    assert sent_request.headers["X-Argilla-Api-Key"] == "argilla-key"
    assert logger.argilla_transformation_object is transformation_object


@pytest.mark.parametrize(
    ("transformation_object", "message"),
    [
        pytest.param(
            None,
            "'litellm.argilla_transformation_object' is required, to log your payload to Argilla.",
            id="mapping-not-configured",
        ),
        pytest.param(
            ["messages", "response"],
            "'argilla_transformation_object' must be a dictionary, to log your payload to Argilla.",
            id="mapping-is-a-list",
        ),
        pytest.param(
            {"prompt": "messages", "spend": "response_cost"},
            "All values in argilla_transformation_object must be a key in SUPPORTED_PAYLOAD_FIELDS, "
            "response_cost is not a valid key.",
            id="mapping-names-an-unsupported-payload-field",
        ),
    ],
)
def test_argilla_logger_refuses_to_start_without_a_supported_field_mapping(
    monkeypatch: pytest.MonkeyPatch, transformation_object: object, message: str
) -> None:
    monkeypatch.setattr(litellm, "argilla_transformation_object", transformation_object)

    with pytest.raises(Exception, match=re.escape(message)):
        ArgillaLogger(argilla_api_key="argilla-key")


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({"choices": ["it ships tomorrow"]}, id="first-choice-is-text"),
        pytest.param({"choices": [{"message": "it ships tomorrow"}]}, id="message-is-text"),
        pytest.param({"choices": "it ships tomorrow"}, id="choices-is-text"),
        pytest.param({"choices": []}, id="no-choices"),
    ],
)
async def test_argilla_logger_names_the_response_it_cannot_read_a_completion_from(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, response: object
) -> None:
    monkeypatch.setattr(litellm, "argilla_transformation_object", {"answer": "response"})
    respx_mock.get(f"{ARGILLA_BASE_URL}/api/v1/me/datasets", params={"name": "support-chats"}).mock(
        return_value=httpx.Response(200, json={"items": [{"id": "dataset-403"}]})
    )
    logger: Final = ArgillaLogger(
        argilla_api_key="argilla-key", argilla_dataset_name="support-chats", argilla_base_url=ARGILLA_BASE_URL
    )

    try:
        with pytest.raises(Exception, match=re.escape(f"Invalid response format: {response}")):
            logger.get_str_response({"response": response})
    finally:
        await _cancel_background_tasks()


async def _logger_from_env(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, env: dict[str, str], batch_size: int | None = None
) -> ArgillaLogger:
    for name in ("ARGILLA_SAMPLING_RATE", "ARGILLA_BATCH_SIZE", "LANGSMITH_SAMPLING_RATE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(litellm, "argilla_transformation_object", {"prompt": "messages", "answer": "response"})
    respx_mock.get(f"{ARGILLA_BASE_URL}/api/v1/me/datasets").mock(return_value=httpx.Response(200, json={}))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    try:
        return ArgillaLogger(argilla_api_key="argilla-key", argilla_base_url=ARGILLA_BASE_URL, batch_size=batch_size)
    finally:
        await _cancel_background_tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env_value", "expected"),
    [("0.25", 0.25), ("0", 0.0), ("1", 1.0), ("", 1.0), ("2", 1.0), ("half", 1.0)],
)
async def test_argilla_sampling_rate_accepts_fractions_and_ignores_invalid_values(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, env_value: str, expected: float
) -> None:
    logger: Final = await _logger_from_env(monkeypatch, respx_mock, {"ARGILLA_SAMPLING_RATE": env_value})

    assert logger.sampling_rate == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("explicit", "expected"), [(None, 3), (7, 7)], ids=["env", "argument wins"])
async def test_argilla_batch_size_comes_from_the_argument_then_the_env(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, explicit: int | None, expected: int
) -> None:
    logger: Final = await _logger_from_env(monkeypatch, respx_mock, {"ARGILLA_BATCH_SIZE": "3"}, batch_size=explicit)

    assert logger.batch_size == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("argument", "env", "setting"),
    [
        (-1, {}, None),
        (0, {"ARGILLA_BATCH_SIZE": "3"}, None),
        (None, {"ARGILLA_BATCH_SIZE": "-1"}, None),
        (None, {"ARGILLA_BATCH_SIZE": "0"}, 3),
        (None, {}, -1),
    ],
    ids=["argument", "zero argument wins over env", "env", "zero env wins over setting", "setting"],
)
async def test_argilla_batch_size_below_one_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    argument: int | None,
    env: dict[str, str],
    setting: int | None,
) -> None:
    monkeypatch.setattr(litellm, "argilla_batch_size", setting)

    logger: Final = await _logger_from_env(monkeypatch, respx_mock, env, batch_size=argument)

    assert logger.batch_size == litellm.DEFAULT_BATCH_SIZE


def _call(answer: str) -> dict[str, object]:
    return {"standard_logging_object": {"messages": [USER_MESSAGE], "response": answer}}


def _uploaded_answers(route: respx.Route) -> list[list[str]]:
    return [
        [item["fields"]["answer"] for item in json.loads(call.request.content)["items"]]
        for call in route.calls
        if call.request.headers.get("content-type") == "application/json"
    ]


@pytest.mark.asyncio
async def test_argilla_keeps_records_logged_while_an_async_upload_is_running(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    logger: Final = await _logger_from_env(monkeypatch, respx_mock, {"ARGILLA_BATCH_SIZE": "2"})
    upload_started: Final = asyncio.Event()
    finish_upload: Final = asyncio.Event()

    async def _slow_upload(request: httpx.Request) -> httpx.Response:
        upload_started.set()
        await finish_upload.wait()
        return httpx.Response(200, json={})

    route: Final = respx_mock.put(url__regex=".*/records/bulk").mock(side_effect=_slow_upload)

    await logger.async_log_success_event(_call("first"), None, None, None)
    full_batch: Final = asyncio.create_task(logger.async_log_success_event(_call("second"), None, None, None))
    await asyncio.wait_for(upload_started.wait(), timeout=5)
    late_call: Final = asyncio.create_task(logger.async_log_success_event(_call("during the upload"), None, None, None))
    await asyncio.sleep(0)
    finish_upload.set()
    await asyncio.gather(full_batch, late_call)
    await logger.flush_queue()

    assert _uploaded_answers(route) == [["first", "second"], ["during the upload"]]
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_argilla_keeps_the_records_of_a_cancelled_upload(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    logger: Final = await _logger_from_env(monkeypatch, respx_mock, {"ARGILLA_BATCH_SIZE": "1"})
    upload_started: Final = asyncio.Event()

    async def _stuck_upload(request: httpx.Request) -> httpx.Response:
        upload_started.set()
        await asyncio.Event().wait()
        return httpx.Response(200, json={})

    route: Final = respx_mock.put(url__regex=".*/records/bulk").mock(side_effect=_stuck_upload)
    upload: Final = asyncio.create_task(logger.async_log_success_event(_call("cancelled"), None, None, None))
    await asyncio.wait_for(upload_started.wait(), timeout=5)
    upload.cancel()
    await asyncio.gather(upload, return_exceptions=True)
    route.mock(return_value=httpx.Response(200, json={}))
    await logger.flush_queue()

    assert _uploaded_answers(route)[-1] == ["cancelled"]
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_argilla_sync_upload_sends_each_record_once_in_the_items_envelope(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    logger: Final = await _logger_from_env(monkeypatch, respx_mock, {"ARGILLA_BATCH_SIZE": "2"})

    late_answers: Final = iter(["during the upload"])

    def _log_during_the_first_upload(request: httpx.Request) -> httpx.Response:
        for answer in late_answers:
            logger.log_success_event(_call(answer), None, None, None)
        return httpx.Response(201, json={})

    route: Final = respx_mock.post(url__regex=".*/records/bulk").mock(side_effect=_log_during_the_first_upload)

    for answer in ("first", "second", "third"):
        logger.log_success_event(_call(answer), None, None, None)

    assert _uploaded_answers(route) == [["first", "second"], ["during the upload", "third"]]
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_argilla_sync_upload_retries_records_argilla_could_not_take(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    logger: Final = await _logger_from_env(monkeypatch, respx_mock, {"ARGILLA_BATCH_SIZE": "1"})
    route: Final = respx_mock.post(url__regex=".*/records/bulk").mock(
        side_effect=[httpx.Response(503), httpx.Response(201, json={})]
    )

    logger.log_success_event(_call("first"), None, None, None)
    logger.log_success_event(_call("second"), None, None, None)

    assert _uploaded_answers(route) == [["first"], ["first", "second"]]
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_argilla_sync_logging_uses_its_own_sampling_rate(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("litellm.integrations.argilla.random.random", lambda: 0.5)
    logger: Final = await _logger_from_env(
        monkeypatch, respx_mock, {"ARGILLA_SAMPLING_RATE": "0.25", "LANGSMITH_SAMPLING_RATE": "1"}
    )

    logger.log_success_event(
        {"standard_logging_object": {"messages": [USER_MESSAGE], "response": "it ships tomorrow"}}, None, None, None
    )

    assert logger.log_queue == []
