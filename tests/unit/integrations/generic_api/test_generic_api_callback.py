import asyncio
import importlib
import json
import logging
import os
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Awaitable, Final, TypedDict, TypeVar
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import TypeAdapter
from typing_extensions import ReadOnly

import litellm
from litellm._logging import verbose_logger
from litellm.constants import LOGGING_WORKER_MAX_TIME_PER_COROUTINE
from litellm.integrations.gcs_pubsub.pub_sub import *
from litellm.integrations.generic_api.generic_api_callback import API_EVENT_TYPES, LOG_FORMAT_TYPES, GenericAPILogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.carried_budget_state import CommittedBudgetSpend, EntitySpendCounterKeys
from litellm.types.utils import StandardLoggingPayload
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


_T = TypeVar("_T")


async def _await_with_spawned_tasks(call: Awaitable[_T]) -> _T:
    before: Final = asyncio.all_tasks()
    result: Final = await call
    spawned: Final = asyncio.all_tasks() - before - {asyncio.current_task()}
    await asyncio.wait_for(asyncio.gather(*spawned), timeout=5)
    return result


@pytest.fixture(autouse=True)
def set_verbose_logger_level() -> Iterator[None]:
    original_level = verbose_logger.level
    verbose_logger.setLevel(logging.DEBUG)
    yield
    verbose_logger.setLevel(original_level)


@pytest.mark.asyncio
async def test_generic_api_callback():
    """
    Test the GenericAPILogger callback with a standard logging payload.
    This test mocks the HTTP client and validates that the logger properly
    formats and sends the expected payload.
    """

    # Create a mock for the async_httpx_client's post method
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    # Set up an endpoint for testing
    test_endpoint = "https://example.com/api/logs"
    test_headers = {"Authorization": "Bearer test_token"}
    os.environ["GENERIC_LOGGER_ENDPOINT"] = test_endpoint

    # Initialize the GenericAPILogger and set the mock
    generic_logger = GenericAPILogger(endpoint=test_endpoint, headers=test_headers, flush_interval=3600)
    generic_logger.async_httpx_client.post = mock_post
    litellm.callbacks = [generic_logger]

    # Make the completion call
    response = await _await_with_spawned_tasks(
        litellm.acompletion(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "Hello, world!"}],
            mock_response="hi",
            user="test_user",
        )
    )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    # Assert httpx post was called
    mock_post.assert_called_once()

    # Get the actual request body from the mock
    actual_url = mock_post.call_args[1]["url"]
    print(
        "logs were flushed to URL",
        actual_url,
        "with the following headers",
        mock_post.call_args[1]["headers"],
    )
    assert actual_url == test_endpoint, f"Expected URL {test_endpoint}, got {actual_url}"

    # Validate headers
    assert mock_post.call_args[1]["headers"]["Content-Type"] == "application/json", (
        "Content-Type should be application/json"
    )

    # For the GenericAPILogger, it sends the payload directly as JSON in the data field
    json_data = mock_post.call_args[1]["data"]
    # Parse the JSON string

    print("##########\n")
    print("json_data", json_data)
    actual_request = json.loads(json_data)

    # The payload is a list of StandardLoggingPayload objects in the log queue
    assert isinstance(actual_request, list), "Request body should be a list"
    assert len(actual_request) > 0, "Request body list should not be empty"

    this_test_messages: Final = [{"role": "user", "content": "Hello, world!"}]
    mine: Final = [item for item in actual_request if item.get("messages") == this_test_messages]
    assert len(mine) == 1, f"Expected this test's single call in the batch, got {len(mine)} of {len(actual_request)}"

    payload_item: StandardLoggingPayload = StandardLoggingPayload(**mine[0])
    print("##########\n")
    print(json.dumps(payload_item, indent=4))
    print("##########\n")

    # Basic assertions for standard logging payload
    assert payload_item["response_cost"] > 0, "Response cost should be greater than 0"
    assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"
    assert payload_item["model_parameters"]["user"] == "test_user", "User should be test_user"
    assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"
    assert payload_item["messages"] == [{"role": "user", "content": "Hello, world!"}], "Messages should be the same"
    assert payload_item["response"]["choices"][0]["message"]["content"] == "hi", "Response should be hi"


@pytest.mark.asyncio
async def test_generic_api_callback_multiple_logs():
    """
    Test the GenericAPILogger callback with multiple chat completions
    """
    # Create a mock for the async_httpx_client's post method
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    # Set up an endpoint for testing
    test_endpoint = "https://example.com/api/logs"
    test_headers = {"Authorization": "Bearer test_token"}
    os.environ["GENERIC_LOGGER_ENDPOINT"] = test_endpoint

    # Initialize the GenericAPILogger and set the mock
    generic_logger = GenericAPILogger(endpoint=test_endpoint, headers=test_headers, flush_interval=3600)
    generic_logger.async_httpx_client.post = mock_post
    litellm.callbacks = [generic_logger]

    # Make the completion call
    for _ in range(10):
        response = await _await_with_spawned_tasks(
            litellm.acompletion(
                model="gpt-5.5",
                messages=[{"role": "user", "content": "Hello, world!"}],
                mock_response="hi",
                user="test_user",
            )
        )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    # Assert httpx post was called
    mock_post.assert_called_once()

    # Get the actual request body from the mock
    actual_url = mock_post.call_args[1]["url"]
    print("##########\n")
    print(
        "logs were flushed to URL",
        actual_url,
        "with the following headers",
        mock_post.call_args[1]["headers"],
    )
    assert actual_url == test_endpoint, f"Expected URL {test_endpoint}, got {actual_url}"

    # For the GenericAPILogger, it sends the payload directly as JSON in the data field
    json_data = mock_post.call_args[1]["data"]
    # Parse the JSON string

    print("##########\n")
    print("json_data", json_data)
    actual_request = json.loads(json_data)

    # The payload is a list of StandardLoggingPayload objects in the log queue
    assert isinstance(actual_request, list), "Request body should be a list"
    assert len(actual_request) > 0, "Request body list should not be empty"
    assert len(actual_request) == 10, "Request body list should be 10 items, since we made 10 calls"

    # Validate all payload items
    for payload_item in actual_request:
        payload_item: StandardLoggingPayload = StandardLoggingPayload(**payload_item)
        print("##########\n")
        print(json.dumps(payload_item, indent=4))
        print("##########\n")

        assert payload_item["response_cost"] > 0, "Response cost should be greater than 0"
        assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"
        assert payload_item["model_parameters"]["user"] == "test_user", "User should be test_user"
        assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"
        assert payload_item["messages"] == [{"role": "user", "content": "Hello, world!"}], "Messages should be the same"
        assert payload_item["response"]["choices"][0]["message"]["content"] == "hi", "Response should be hi"


@pytest.mark.asyncio
async def test_generic_api_callback_ndjson_format():
    """
    Test the GenericAPILogger callback with ndjson log format.
    Validates that logs are sent as newline-delimited JSON.
    """
    # Create a mock for the async_httpx_client's post method
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    # Set up an endpoint for testing
    test_endpoint = "https://example.com/api/logs"
    test_headers = {"Authorization": "Bearer test_token"}
    os.environ["GENERIC_LOGGER_ENDPOINT"] = test_endpoint

    # Initialize the GenericAPILogger with ndjson format
    generic_logger = GenericAPILogger(
        endpoint=test_endpoint,
        headers=test_headers,
        flush_interval=3600,
        log_format="ndjson",  # Set NDJSON format
    )
    generic_logger.async_httpx_client.post = mock_post
    litellm.callbacks = [generic_logger]

    # Make multiple completion calls to generate multiple logs
    for i in range(3):
        response = await _await_with_spawned_tasks(
            litellm.acompletion(
                model="gpt-5.5",
                messages=[{"role": "user", "content": f"Hello, world! {i}"}],
                mock_response="hi",
                user="test_user",
            )
        )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    # Assert httpx post was called
    mock_post.assert_called_once()

    # Get the actual request body from the mock
    actual_url = mock_post.call_args[1]["url"]
    assert actual_url == test_endpoint, f"Expected URL {test_endpoint}, got {actual_url}"

    # Get the data sent
    ndjson_data = mock_post.call_args[1]["data"]
    print("##########\n")
    print("ndjson_data:", ndjson_data)
    print("##########\n")

    # Validate it's NDJSON format (newline-delimited)
    assert isinstance(ndjson_data, str), "Data should be a string for NDJSON"

    # Split by newlines and parse each line
    lines = ndjson_data.strip().split("\n")
    assert len(lines) == 3, f"Expected 3 lines of NDJSON, got {len(lines)}"

    # Validate each line is valid JSON
    for i, line in enumerate(lines):
        payload_item = json.loads(line)
        payload_item = StandardLoggingPayload(**payload_item)

        # Basic assertions
        assert payload_item["response_cost"] > 0, "Response cost should be greater than 0"
        assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"
        assert payload_item["model_parameters"]["user"] == "test_user", "User should be test_user"


@pytest.mark.asyncio
async def test_generic_api_callback_single_format():
    """
    Test the GenericAPILogger callback with single log format.
    Validates that each log is sent as an individual request in parallel.
    """
    # Create a mock for the async_httpx_client's post method
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    # Set up an endpoint for testing
    test_endpoint = "https://example.com/api/logs"
    test_headers = {"Authorization": "Bearer test_token"}
    os.environ["GENERIC_LOGGER_ENDPOINT"] = test_endpoint

    # Initialize the GenericAPILogger with single format
    generic_logger = GenericAPILogger(
        endpoint=test_endpoint,
        headers=test_headers,
        flush_interval=3600,
        log_format="single",  # Set single format
    )
    generic_logger.async_httpx_client.post = mock_post
    litellm.callbacks = [generic_logger]

    # Make 3 completion calls
    for i in range(3):
        response = await _await_with_spawned_tasks(
            litellm.acompletion(
                model="gpt-5.5",
                messages=[{"role": "user", "content": f"Hello, world! {i}"}],
                mock_response="hi",
                user="test_user",
            )
        )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    # Assert httpx post was called 3 times (once per log in batch)
    assert mock_post.call_count == 3, f"Expected 3 calls, got {mock_post.call_count}"

    # Validate each call sent a single log object (not an array)
    for call_idx in range(3):
        call_args = mock_post.call_args_list[call_idx]
        json_data = call_args[1]["data"]

        print(f"########## Call {call_idx} ##########")
        print("json_data:", json_data)

        # Parse and validate - should be a single object, not an array
        actual_request = json.loads(json_data)
        assert isinstance(actual_request, dict), f"Call {call_idx}: Expected dict, got {type(actual_request)}"

        # Validate it's a valid StandardLoggingPayload
        payload_item = StandardLoggingPayload(**actual_request)
        assert payload_item["response_cost"] > 0, "Response cost should be greater than 0"
        assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"


@pytest.mark.asyncio
async def test_generic_api_callback_json_array_format_explicit():
    """
    Test the GenericAPILogger callback with explicit json_array format.
    Validates backward compatibility when explicitly set to json_array.
    """
    # Create a mock for the async_httpx_client's post method
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    # Set up an endpoint for testing
    test_endpoint = "https://example.com/api/logs"
    test_headers = {"Authorization": "Bearer test_token"}
    os.environ["GENERIC_LOGGER_ENDPOINT"] = test_endpoint

    # Initialize the GenericAPILogger with explicit json_array format
    generic_logger = GenericAPILogger(
        endpoint=test_endpoint,
        headers=test_headers,
        flush_interval=3600,
        log_format="json_array",  # Explicitly set json_array
    )
    generic_logger.async_httpx_client.post = mock_post
    litellm.callbacks = [generic_logger]

    # Make multiple completion calls
    for i in range(5):
        response = await _await_with_spawned_tasks(
            litellm.acompletion(
                model="gpt-5.5",
                messages=[{"role": "user", "content": f"Hello, world! {i}"}],
                mock_response="hi",
                user="test_user",
            )
        )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    # Assert httpx post was called once (batched)
    mock_post.assert_called_once()

    # Get the data and validate it's a JSON array
    json_data = mock_post.call_args[1]["data"]
    actual_request = json.loads(json_data)

    assert isinstance(actual_request, list), "Request body should be a list (JSON array)"
    assert len(actual_request) == 5, f"Expected 5 items, got {len(actual_request)}"

    # Validate each item
    for payload_item in actual_request:
        payload_item = StandardLoggingPayload(**payload_item)
        assert payload_item["response_cost"] > 0, "Response cost should be greater than 0"
        assert payload_item["model"] == "gpt-5.5", "Model should be gpt-5.5"


@pytest.mark.asyncio
async def test_generic_api_callback_sumologic_uses_ndjson():
    """
    Test that the sumologic callback uses ndjson format by default
    when loaded from generic_api_compatible_callbacks.json
    """
    # Create a mock for the async_httpx_client's post method
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    # Set environment variable for sumologic
    os.environ["SUMOLOGIC_WEBHOOK_URL"] = "https://collectors.sumologic.com/receiver/v1/http/test123"

    # Initialize using callback_name (loads from JSON config)
    generic_logger = GenericAPILogger(callback_name="sumologic", flush_interval=3600)
    generic_logger.async_httpx_client.post = mock_post
    litellm.callbacks = [generic_logger]

    # Verify the logger has ndjson format
    assert generic_logger.log_format == "ndjson", "Sumologic should use ndjson format"

    # Make completion calls
    for i in range(2):
        await _await_with_spawned_tasks(
            litellm.acompletion(
                model="gpt-5.5",
                messages=[{"role": "user", "content": f"Test {i}"}],
                mock_response="response",
                user="test_user",
            )
        )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    # Assert httpx post was called
    mock_post.assert_called_once()

    # Verify NDJSON format
    ndjson_data = mock_post.call_args[1]["data"]
    assert isinstance(ndjson_data, str), "Data should be a string for NDJSON"

    lines = ndjson_data.strip().split("\n")
    records: Final = [json.loads(line) for line in lines]

    this_test_messages: Final = [[{"role": "user", "content": f"Test {i}"}] for i in range(2)]
    mine: Final = [record for record in records if record.get("messages") in this_test_messages]
    assert len(mine) == 2, f"Expected this test's 2 calls as NDJSON lines, got {len(mine)} of {len(records)}"


@pytest.mark.asyncio
async def test_generic_api_callback_luca_sends_successful_calls_with_its_token(monkeypatch: pytest.MonkeyPatch):
    """
    callbacks: ["luca"] loads its endpoint and token from the environment and sends
    successful calls only, as a JSON array, to that endpoint
    """
    luca_url: Final = "https://luca.example/v1/hooks/litellm/rc_0123abcd"
    monkeypatch.setenv("LUCA_LITELLM_URL", luca_url)
    monkeypatch.setenv("LUCA_LITELLM_TOKEN", "test-ingest-token")

    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    generic_logger = GenericAPILogger(callback_name="luca", flush_interval=3600)
    generic_logger.async_httpx_client.post = mock_post
    monkeypatch.setattr(litellm, "callbacks", [generic_logger])

    assert generic_logger.endpoint == luca_url
    assert generic_logger.headers["Authorization"] == "Bearer test-ingest-token"
    assert generic_logger.event_types == ["llm_api_success"]
    assert generic_logger.log_format == "json_array"

    await _await_with_spawned_tasks(
        litellm.acompletion(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "Luca test"}],
            mock_response="response",
            user="customer_42",
        )
    )

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    await generic_logger.flush_queue()

    mock_post.assert_called_once()
    assert mock_post.call_args[1]["url"] == luca_url
    records: Final = json.loads(mock_post.call_args[1]["data"])
    mine: Final = [r for r in records if r.get("messages") == [{"role": "user", "content": "Luca test"}]]
    assert len(mine) == 1, f"Expected this test's single call in the batch, got {len(mine)} of {len(records)}"
    assert mine[0]["response_cost"] > 0
    assert mine[0]["status"] == "success"


@pytest.mark.asyncio
async def test_generic_api_callback_sends_queued_events_on_its_own(monkeypatch: pytest.MonkeyPatch):
    mock_post = AsyncMock()
    mock_post.return_value.status_code = 200
    mock_post.return_value.text = "OK"

    test_endpoint = "https://example.com/api/logs"
    test_headers = {"Authorization": "Bearer test_token"}
    monkeypatch.setenv("GENERIC_LOGGER_ENDPOINT", test_endpoint)

    generic_logger = GenericAPILogger(endpoint=test_endpoint, headers=test_headers, flush_interval=0.05)
    generic_logger.async_httpx_client.post = mock_post
    monkeypatch.setattr(litellm, "callbacks", [generic_logger])

    for i in range(3):
        await litellm.acompletion(
            model="gpt-5.5",
            messages=[{"role": "user", "content": f"Hello, world! {i}"}],
            mock_response="hi",
            user="test_user",
        )

    async def _poll() -> None:
        while sum(len(json.loads(call.kwargs["data"])) for call in mock_post.call_args_list) < 3:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=10)

    posted_bodies: Final = [json.loads(call.kwargs["data"]) for call in mock_post.call_args_list]
    for body in posted_bodies:
        assert isinstance(body, list), "Each posted body should be a JSON array"
    posted_items: Final = sum(posted_bodies, [])
    contents: Final = sorted(item["messages"][0]["content"] for item in posted_items)
    assert contents == [f"Hello, world! {i}" for i in range(3)]


@pytest.mark.asyncio
async def test_generic_api_callback_invalid_log_format():
    """
    Test that invalid log_format values raise a ValueError
    """
    test_endpoint = "https://example.com/api/logs"
    os.environ["GENERIC_LOGGER_ENDPOINT"] = test_endpoint

    with pytest.raises(ValueError, match="Invalid log_format"):
        GenericAPILogger(
            endpoint=test_endpoint,
            log_format="invalid_format",  # type: ignore  # Intentionally invalid for testing
        )


@pytest.mark.asyncio
async def test_generic_api_callback_retries_timeout_then_succeeds():
    """
    Test that GenericAPILogger retries LiteLLM timeout errors when configured.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(
        endpoint=test_endpoint,
        max_retries=1,
        retry_delay=0,
        timeout=0.2,
    )

    mock_post = AsyncMock()
    mock_post.side_effect = [
        litellm.Timeout(
            message="Connection timed out",
            model="default-model-name",
            llm_provider="litellm-httpx-handler",
        ),
        type("Response", (), {"status_code": 200})(),
    ]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "timeout-retry"}]

    await generic_logger.async_send_batch()

    assert mock_post.call_count == 2
    first_call = mock_post.call_args_list[0][1]
    assert first_call["url"] == test_endpoint
    assert first_call["timeout"] == 0.2
    assert json.loads(first_call["data"]) == [{"event": "timeout-retry"}]


@pytest.mark.asyncio
async def test_generic_api_callback_retries_5xx_then_succeeds():
    """
    Test that GenericAPILogger retries transient HTTP 5xx errors when configured.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(
        endpoint=test_endpoint,
        max_retries=1,
        retry_delay=0,
    )

    request = httpx.Request("POST", test_endpoint)
    response = httpx.Response(status_code=503, request=request)
    mock_post = AsyncMock()
    mock_post.side_effect = [
        httpx.HTTPStatusError(
            "Server error",
            request=request,
            response=response,
        ),
        type("Response", (), {"status_code": 200})(),
    ]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "5xx-retry"}]

    await generic_logger.async_send_batch()

    assert mock_post.call_count == 2


@pytest.mark.asyncio
async def test_generic_api_callback_does_not_retry_4xx():
    """
    Test that GenericAPILogger does not retry non-transient HTTP 4xx errors.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(
        endpoint=test_endpoint,
        max_retries=2,
        retry_delay=0,
    )

    request = httpx.Request("POST", test_endpoint)
    response = httpx.Response(status_code=401, request=request)
    mock_post = AsyncMock()
    mock_post.side_effect = httpx.HTTPStatusError(
        "Unauthorized",
        request=request,
        response=response,
    )
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "4xx-no-retry"}]

    await generic_logger.async_send_batch()

    mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_generic_api_batch_failure_requeues_events():
    """
    Test that a transiently failed batch send (transport error, max_retries=0) puts the
    events back into the queue instead of dropping them.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(endpoint=test_endpoint, max_retries=0, retry_delay=0)

    mock_post = AsyncMock()
    mock_post.side_effect = httpx.ConnectError("connection refused")
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "lost-on-failure"}]

    await generic_logger.async_send_batch()

    mock_post.assert_called_once()
    assert generic_logger.log_queue == [{"event": "lost-on-failure"}]


@pytest.mark.asyncio
async def test_generic_api_5xx_response_is_retried_then_delivered():
    """
    Test that a real 5xx response (not just a raised exception) triggers the configured
    retries and is delivered on the successful attempt.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(endpoint=test_endpoint, max_retries=1, retry_delay=0)

    request = httpx.Request("POST", test_endpoint)
    mock_post = AsyncMock()
    mock_post.side_effect = [httpx.Response(503, request=request), httpx.Response(200, request=request)]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "5xx-response"}]

    await generic_logger.async_send_batch()

    assert mock_post.call_count == 2
    assert generic_logger.log_queue == []


@pytest.mark.asyncio
async def test_generic_api_5xx_response_after_retries_requeues_events():
    """
    Test that events whose batch keeps failing with 5xx responses stay queued for the next flush.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(endpoint=test_endpoint, max_retries=1, retry_delay=0)

    request = httpx.Request("POST", test_endpoint)
    mock_post = AsyncMock()
    mock_post.side_effect = [httpx.Response(503, request=request), httpx.Response(503, request=request)]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "x"}, {"event": "y"}]

    await generic_logger.async_send_batch()

    assert mock_post.call_count == 2
    assert generic_logger.log_queue == [{"event": "x"}, {"event": "y"}]


@pytest.mark.asyncio
async def test_generic_api_4xx_response_drops_events():
    """
    Test that a permanent 4xx response still drops the events (re-queueing them would
    grow the queue without bound on an auth/payload error).
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(endpoint=test_endpoint, max_retries=0, retry_delay=0)

    request = httpx.Request("POST", test_endpoint)
    mock_post = AsyncMock()
    mock_post.side_effect = [httpx.Response(401, request=request)]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "bad-auth"}]

    await generic_logger.async_send_batch()

    mock_post.assert_called_once()
    assert generic_logger.log_queue == []


@pytest.mark.asyncio
async def test_generic_api_single_format_requeues_only_failed_events():
    """
    Test that in 'single' format only the entries whose send failed transiently are
    re-queued, in order, while delivered entries are removed.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(endpoint=test_endpoint, max_retries=0, retry_delay=0, log_format="single")

    request = httpx.Request("POST", test_endpoint)
    mock_post = AsyncMock()
    mock_post.side_effect = [
        httpx.Response(200, request=request),
        httpx.ConnectError("connection refused"),
        httpx.Response(200, request=request),
    ]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "a"}, {"event": "b"}, {"event": "c"}]

    await generic_logger.async_send_batch()

    assert mock_post.call_count == 3
    assert generic_logger.log_queue == [{"event": "b"}]


@pytest.mark.asyncio
async def test_generic_api_requeue_respects_max_queue_size():
    """
    Test that re-queued events are bounded by max_queue_size: the oldest events
    are dropped, mirroring `CustomBatchLogger.flush_queue`'s overflow guard.
    """
    test_endpoint = "https://example.com/api/logs"
    generic_logger = GenericAPILogger(endpoint=test_endpoint, max_retries=0, retry_delay=0, max_queue_size=3)

    mock_post = AsyncMock()
    mock_post.side_effect = [httpx.ConnectError("connection refused")]
    generic_logger.async_httpx_client.post = mock_post
    generic_logger.log_queue = [{"event": "a"}, {"event": "b"}, {"event": "c"}, {"event": "d"}, {"event": "e"}]

    await generic_logger.async_send_batch()

    assert generic_logger.log_queue == [{"event": "c"}, {"event": "d"}, {"event": "e"}]


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest_asyncio.fixture(loop_scope="function", autouse=True)
async def drain_logging_worker(isolate_litellm_state: None) -> AsyncIterator[None]:
    yield
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)


LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS: Final = LOGGING_WORKER_MAX_TIME_PER_COROUTINE + 5.0


@pytest.fixture(scope="function", autouse=True)
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm state to the true defaults captured at conftest import time,
    then restores after the test. This prevents module-level mutations (e.g.
    `litellm.num_retries = 3` at the top of test_langfuse_e2e_test.py) from
    leaking across tests within the same xdist worker.
    """
    from litellm.litellm_core_utils import litellm_logging as ll_logging
    from litellm.proxy.management_helpers import audit_logs as ll_audit_logs

    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])
    yield
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])


_LIST_ATTRS = (
    "callbacks",
    "success_callback",
    "failure_callback",
    "_async_success_callback",
    "_async_failure_callback",
    "service_callback",
    "pre_call_rules",
    "post_call_rules",
)

_SCALAR_ATTRS = (
    "set_verbose",
    "cache",
    "num_retries",
    "num_retries_per_request",
    "turn_off_message_logging",
    "redact_messages_in_exceptions",
    "redact_user_api_key_info",
    "s3_callback_params",
    "s3_audit_callback_params",
    "datadog_params",
    "vector_store_registry",
)

_DEFAULTS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception as e:
            print(f"Error reloading litellm.proxy.proxy_server: {e}")
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


class _QueuedLog(TypedDict):
    id: ReadOnly[str]


_QUEUED_LOG: Final = TypeAdapter(_QueuedLog)
_LOG_BATCH: Final = TypeAdapter(tuple[_QueuedLog, ...])


def _batch_events(body: bytes, log_format: LOG_FORMAT_TYPES) -> tuple[_QueuedLog, ...]:
    match log_format:
        case "json_array":
            return _LOG_BATCH.validate_json(body)
        case "ndjson":
            return tuple(_QUEUED_LOG.validate_json(line) for line in body.splitlines())
        case "single":
            return (_QUEUED_LOG.validate_json(body),)


def _received_log_ids(requests: Sequence[httpx.Request], log_format: LOG_FORMAT_TYPES) -> Iterator[str]:
    for request in requests:
        for event in _batch_events(request.content, log_format):
            yield event["id"]


def _received_log_ids_with_auth(requests: Sequence[httpx.Request]) -> Iterator[tuple[str, str]]:
    for request in requests:
        for event in _batch_events(request.content, "json_array"):
            yield event["id"], request.headers["Authorization"]


class _InProcessLogSink:
    def __init__(self, *, hold_first: bool = False) -> None:
        self.hold_first: Final = hold_first
        self.arrived: Final = asyncio.Event()
        self.release: Final = asyncio.Event()
        self.requests: tuple[httpx.Request, ...] = ()

    async def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        if self.hold_first and len(self.requests) == 1:
            self.arrived.set()
            await self.release.wait()
        return httpx.Response(200)


@pytest.mark.asyncio
@pytest.mark.parametrize("log_format", ("json_array", "ndjson", "single"))
async def test_generic_api_keeps_failure_arriving_during_success_batch(log_format: LOG_FORMAT_TYPES) -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    before_tasks: Final = frozenset(asyncio.all_tasks())
    logger: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        async_httpx_client=handler,
        log_format=log_format,
        batch_size=1000,
        flush_interval=3600,
    )
    owned_tasks: Final = frozenset(asyncio.all_tasks()) - before_tasks
    try:
        async with asyncio.TaskGroup() as flushes:
            await logger.async_log_success_event({"standard_logging_object": {"id": "before"}}, None, None, None)
            first_flush: Final = flushes.create_task(logger.flush_queue())
            try:
                await sink.arrived.wait()
                await logger.async_log_failure_event({"standard_logging_object": {"id": "during"}}, None, None, None)
            finally:
                sink.release.set()
            await first_flush
            await logger.flush_queue()
            assert tuple(_received_log_ids(sink.requests, log_format)) == ("before", "during")
    finally:
        sink.release.set()
        for task in owned_tasks:
            task.cancel()
        await asyncio.gather(*owned_tasks, return_exceptions=True)
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("log_format", ("json_array", "ndjson", "single"))
async def test_generic_api_concurrent_flushes_deliver_each_event_once(log_format: LOG_FORMAT_TYPES) -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    before_tasks: Final = frozenset(asyncio.all_tasks())
    logger: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        async_httpx_client=handler,
        log_format=log_format,
        batch_size=1000,
        flush_interval=3600,
    )
    owned_tasks: Final = frozenset(asyncio.all_tasks()) - before_tasks
    try:
        await logger.async_log_success_event({"standard_logging_object": {"id": "once"}}, None, None, None)
        async with asyncio.TaskGroup() as flushes:
            flushes.create_task(logger.flush_queue())
            flushes.create_task(logger.async_send_batch())
            try:
                await sink.arrived.wait()
            finally:
                sink.release.set()
        assert tuple(_received_log_ids(sink.requests, log_format)) == ("once",)
    finally:
        sink.release.set()
        for task in owned_tasks:
            task.cancel()
        await asyncio.gather(*owned_tasks, return_exceptions=True)
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ("llm_api_success", "llm_api_failure"))
async def test_full_queue_batch_is_delivered_after_its_callback_is_cancelled(event_type: API_EVENT_TYPES) -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    delivered: Final = asyncio.Event()

    async def respond(request: httpx.Request) -> httpx.Response:
        response: Final = await sink.respond(request)
        delivered.set()
        return response

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    logger: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        async_httpx_client=handler,
        batch_size=1,
        flush_interval=3600,
    )
    log_event: Final = (
        logger.async_log_success_event if event_type == "llm_api_success" else logger.async_log_failure_event
    )
    try:
        callback: Final = asyncio.create_task(
            log_event({"standard_logging_object": {"id": "fills-the-queue"}}, None, None, None)
        )
        await asyncio.wait_for(sink.arrived.wait(), timeout=5)
        callback.cancel()
        await asyncio.gather(callback, return_exceptions=True)
        sink.release.set()
        await logger.flush_queue()
        assert delivered.is_set()
        assert tuple(_received_log_ids(sink.requests, "json_array")) == ("fills-the-queue",)
    finally:
        sink.release.set()
        logger.shutdown()
        await logger._flush_task
        await handler.close()


@pytest.mark.asyncio
async def test_events_filling_the_queue_during_a_send_are_each_delivered_once() -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    logger: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        async_httpx_client=handler,
        batch_size=1,
        flush_interval=3600,
    )
    try:
        async with asyncio.TaskGroup() as callbacks:
            callbacks.create_task(
                logger.async_log_success_event({"standard_logging_object": {"id": "first"}}, None, None, None)
            )
            await asyncio.wait_for(sink.arrived.wait(), timeout=5)
            for log_id in ("second", "third"):
                callbacks.create_task(
                    logger.async_log_success_event({"standard_logging_object": {"id": log_id}}, None, None, None)
                )
            await asyncio.sleep(0)
            sink.release.set()
        assert tuple(_received_log_ids(sink.requests, "json_array")) == ("first", "second", "third")
    finally:
        sink.release.set()
        logger.shutdown()
        await logger._flush_task
        await handler.close()


@pytest.mark.asyncio
async def test_v1_payload_of_a_chat_row_never_shows_the_committed_spend_auth_read() -> None:
    counter_keys: Final = EntitySpendCounterKeys.of(
        token="hashed-token", team_id="t1", user_id=None, org_id=None, end_user_id=None
    )
    auth: Final = UserAPIKeyAuth(
        api_key="hashed-token",
        team_id="t1",
        committed_budget_spend=CommittedBudgetSpend(counter_keys=counter_keys, key=0.123456, team=0.654321),
    )
    generic_logger: Final = GenericAPILogger(endpoint="https://example.com/api/logs", flush_interval=3600)

    payload: Final = generic_logger._get_v1_logging_payload(
        kwargs={"litellm_params": {"metadata": {"user_api_key_auth": auth}}},
        response_obj={"usage": {}},
        start_time=None,
        end_time=None,
    )

    assert "team_id='t1'" in payload["metadata"]
    assert "0.123456" not in payload["metadata"]
    assert str(counter_keys.team) not in payload["metadata"]


_TEXT_PART: Final = {"type": "text", "text": "What is in this picture?"}
_IMAGE_PART: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strip_files", "logged_content"),
    [(True, [_TEXT_PART]), (False, [_TEXT_PART, _IMAGE_PART])],
)
async def test_v1_payload_messages_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip_files: bool, logged_content: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip_files)
    generic_logger: Final = GenericAPILogger(endpoint="https://example.com/api/logs", flush_interval=3600)

    payload: Final = generic_logger._get_v1_logging_payload(
        kwargs={
            "messages": [{"role": "user", "content": [_TEXT_PART, _IMAGE_PART]}],
            "litellm_params": {"metadata": {}},
        },
        response_obj={"usage": {}},
        start_time=None,
        end_time=None,
    )

    assert payload["messages"] == str([{"role": "user", "content": logged_content}])


@pytest.mark.asyncio
@pytest.mark.parametrize("log_format", ("json_array", "ndjson", "single"))
async def test_shutdown_finishes_in_flight_batch_and_drains_remaining_logs(log_format: LOG_FORMAT_TYPES) -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    delivered: tuple[str, ...] = ()

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal delivered
        response: Final = await sink.respond(request)
        delivered = (*delivered, *(event["id"] for event in _batch_events(request.content, log_format)))
        return response

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    logger: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        async_httpx_client=handler,
        log_format=log_format,
        batch_size=1000,
        flush_interval=0.001,
    )
    try:
        await logger.async_log_success_event({"standard_logging_object": {"id": "first"}}, None, None, None)
        await asyncio.wait_for(sink.arrived.wait(), timeout=5)
        await logger.async_log_failure_event({"standard_logging_object": {"id": "queued"}}, None, None, None)
        logger.shutdown()
        sink.release.set()
        await logger._flush_task
        await logger.async_log_success_event({"standard_logging_object": {"id": "late"}}, None, None, None)
        assert delivered == ("first", "queued", "late")
        assert logger.log_queue == []
    finally:
        sink.release.set()
        logger.shutdown()
        await logger._flush_task
        await handler.close()


@pytest.mark.asyncio
async def test_header_rotation_replaces_registered_logger_and_forwards_late_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.logging_callback_manager import LoggingCallbackManager

    sink: Final = _InProcessLogSink()
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    monkeypatch.setattr(
        "litellm.integrations.generic_api.generic_api_callback.get_async_httpx_client", lambda **kwargs: handler
    )
    monkeypatch.setattr(
        litellm,
        "callback_settings",
        {
            "rotation": {
                "callback_type": "generic_api",
                "endpoint": "https://owned-logger.invalid",
                "headers": {"Authorization": "old"},
            },
        },
    )
    monkeypatch.setattr("litellm.litellm_core_utils.logging_callback_manager._generic_api_logger_cache", {})
    for name in (
        "callbacks",
        "input_callback",
        "_async_input_callback",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "service_callback",
    ):
        monkeypatch.setattr(litellm, name, [])
    manager: Final = LoggingCallbackManager()
    manager.add_litellm_success_callback("rotation")
    old: Final = litellm.success_callback[0]
    monkeypatch.setattr(
        litellm,
        "callback_settings",
        {
            "rotation": {
                "callback_type": "generic_api",
                "endpoint": "https://owned-logger.invalid",
                "headers": {"Authorization": "new"},
            },
        },
    )
    manager.add_litellm_success_callback("rotation")
    replacement: Final = litellm.success_callback[0]
    try:
        await old._flush_task
        await old.async_log_success_event({"standard_logging_object": {"id": "late"}}, None, None, None)
        await replacement.async_log_failure_event({"standard_logging_object": {"id": "new"}}, None, None, None)
        await replacement.flush_queue()
        assert len(litellm.success_callback) == 1
        assert tuple(_received_log_ids(sink.requests, "json_array")) == ("late", "new")
        assert all(request.headers["Authorization"] == "new" for request in sink.requests)
    finally:
        old.shutdown()
        replacement.shutdown()
        await old._flush_task
        await replacement._flush_task
        await handler.close()


@pytest.mark.asyncio
async def test_shutdown_finishes_the_flush_loop_when_the_log_sink_refuses_connections() -> None:
    attempted: Final = asyncio.Event()

    def refuse(request: httpx.Request) -> httpx.Response:
        attempted.set()
        raise httpx.ConnectError("log sink is down", request=request)

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(refuse))
    logger: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid", async_httpx_client=handler, batch_size=1000, flush_interval=60
    )
    try:
        await logger.async_log_success_event({"standard_logging_object": {"id": "queued"}}, None, None, None)
        logger.shutdown()
        await asyncio.wait_for(logger._flush_task, timeout=5)
        assert attempted.is_set()
    finally:
        await handler.close()


@pytest.mark.asyncio
async def test_retired_logger_finishes_its_in_flight_send_and_hands_queued_logs_to_its_replacement() -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    old: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "old"},
        async_httpx_client=handler,
        batch_size=1,
        flush_interval=3600,
    )
    replacement: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "new"},
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    try:
        in_flight: Final = asyncio.create_task(
            old.async_log_success_event({"standard_logging_object": {"id": "in-flight"}}, None, None, None)
        )
        await asyncio.wait_for(sink.arrived.wait(), timeout=5)
        old.log_queue.append({"id": "queued"})
        old.shutdown(replacement=replacement)
        sink.release.set()
        await in_flight
        await asyncio.wait_for(old._flush_task, timeout=5)
        await replacement.flush_queue()
        delivered: Final = tuple(_received_log_ids_with_auth(sink.requests))
        assert delivered == (("in-flight", "old"), ("queued", "new"))
    finally:
        sink.release.set()
        old.shutdown()
        replacement.shutdown()
        await old._flush_task
        await replacement._flush_task
        await handler.close()


@pytest.mark.asyncio
async def test_logs_waiting_behind_an_in_flight_send_at_rotation_go_out_with_the_replacement() -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    old: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "old"},
        async_httpx_client=handler,
        batch_size=1,
        flush_interval=3600,
    )
    replacement: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "new"},
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    try:
        in_flight: Final = asyncio.create_task(
            old.async_log_success_event({"standard_logging_object": {"id": "in-flight"}}, None, None, None)
        )
        await asyncio.wait_for(sink.arrived.wait(), timeout=5)
        waiting: Final = asyncio.create_task(
            old.async_log_success_event({"standard_logging_object": {"id": "waiting"}}, None, None, None)
        )
        await asyncio.sleep(0)
        old.shutdown(replacement=replacement)
        sink.release.set()
        await asyncio.wait_for(asyncio.gather(in_flight, waiting, old._flush_task), timeout=5)
        await replacement.flush_queue()
        delivered: Final = tuple(_received_log_ids_with_auth(sink.requests))
        assert delivered == (("in-flight", "old"), ("waiting", "new"))
    finally:
        sink.release.set()
        old.shutdown()
        replacement.shutdown()
        await old._flush_task
        await replacement._flush_task
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ("success", "failure"))
@pytest.mark.parametrize("use_v1", (False, True))
async def test_retired_logger_sends_late_events_through_its_replacement(
    monkeypatch: pytest.MonkeyPatch, event: str, use_v1: bool
) -> None:
    monkeypatch.setattr(litellm, "generic_api_use_v1", use_v1)
    sink: Final = _InProcessLogSink()
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    old: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "old"},
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    replacement: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "new"},
        async_httpx_client=handler,
        batch_size=1,
        flush_interval=3600,
    )
    try:
        old.shutdown(replacement=replacement)
        await asyncio.wait_for(old._flush_task, timeout=5)
        log_event: Final = old.async_log_success_event if event == "success" else old.async_log_failure_event
        await log_event({"standard_logging_object": {"id": "late"}}, {"id": "late", "usage": {}}, None, None)
        delivered: Final = tuple(_received_log_ids_with_auth(sink.requests))
        assert delivered == (("late", "new"),)
    finally:
        replacement.shutdown()
        await replacement._flush_task
        await handler.close()


@pytest.mark.asyncio
async def test_queued_logs_stay_with_the_retired_logger_when_a_later_replacement_drops_their_event_type() -> None:
    sink: Final = _InProcessLogSink(hold_first=True)
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    old: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "old"},
        event_types=["llm_api_success"],
        async_httpx_client=handler,
        batch_size=1,
        flush_interval=3600,
    )
    middle: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "middle"},
        event_types=["llm_api_success"],
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    latest: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "latest"},
        event_types=["llm_api_failure"],
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    try:
        in_flight: Final = asyncio.create_task(
            old.async_log_success_event({"standard_logging_object": {"id": "in-flight"}}, None, None, None)
        )
        await asyncio.wait_for(sink.arrived.wait(), timeout=5)
        old.log_queue.append({"id": "queued"})
        old.shutdown(replacement=middle)
        await asyncio.sleep(0)
        middle.shutdown(replacement=latest)
        sink.release.set()
        await in_flight
        await asyncio.wait_for(old._flush_task, timeout=5)
        await asyncio.wait_for(middle._flush_task, timeout=5)
        await latest.flush_queue()
        delivered: Final = tuple(_received_log_ids_with_auth(sink.requests))
        assert delivered == (("in-flight", "old"), ("queued", "old"))
    finally:
        sink.release.set()
        old.shutdown()
        latest.shutdown()
        await old._flush_task
        await middle._flush_task
        await latest._flush_task
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_event_types", "new_event_types", "sent_with"),
    (
        (None, ["llm_api_failure"], "old"),
        (["llm_api_success", "llm_api_failure"], ["llm_api_success"], "old"),
        (["llm_api_success"], ["llm_api_success"], "new"),
        (["llm_api_success"], ["llm_api_failure", "llm_api_success"], "new"),
        (["llm_api_success"], None, "new"),
        (None, ["llm_api_success", "llm_api_failure"], "new"),
    ),
)
async def test_queued_logs_go_to_the_replacement_only_when_it_accepts_every_event_type_of_the_retired_logger(
    old_event_types: list[API_EVENT_TYPES] | None, new_event_types: list[API_EVENT_TYPES] | None, sent_with: str
) -> None:
    sink: Final = _InProcessLogSink()
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sink.respond))
    old: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "old"},
        event_types=old_event_types,
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    replacement: Final = GenericAPILogger(
        endpoint="https://owned-logger.invalid",
        headers={"Authorization": "new"},
        event_types=new_event_types,
        async_httpx_client=handler,
        batch_size=1000,
        flush_interval=3600,
    )
    try:
        await old.async_log_success_event({"standard_logging_object": {"id": "queued-success"}}, None, None, None)
        old.shutdown(replacement=replacement)
        await asyncio.wait_for(old._flush_task, timeout=5)
        await replacement.flush_queue()
        delivered: Final = tuple(_received_log_ids_with_auth(sink.requests))
        assert delivered == (("queued-success", sent_with),)
    finally:
        replacement.shutdown()
        await replacement._flush_task
        await handler.close()
