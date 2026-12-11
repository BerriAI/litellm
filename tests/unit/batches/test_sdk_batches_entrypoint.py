from __future__ import annotations

import json

import httpx
import openai
import pytest
import respx

import litellm
from litellm.types.utils import LiteLLMBatch
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-batches-key"


def _batch_payload(
    *,
    batch_id: str = "batch_sdk_1",
    status: str = "validating",
    input_file_id: str = "file-in-1",
    endpoint: str = "/v1/chat/completions",
    metadata: dict[str, str] | None = None,
) -> dict[str, object]:
    return {
        "id": batch_id,
        "object": "batch",
        "endpoint": endpoint,
        "input_file_id": input_file_id,
        "completion_window": "24h",
        "status": status,
        "created_at": 1700000000,
        "request_counts": {"total": 10, "completed": 0, "failed": 0},
        "metadata": metadata or {},
    }


def test_create_batch_sync_sends_expected_body_and_returns_batch() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/batches").mock(
            return_value=httpx.Response(
                200,
                json=_batch_payload(metadata={"env": "unit"}),
            )
        )

        result = litellm.create_batch(
            completion_window="24h",
            endpoint="/v1/chat/completions",
            input_file_id="file-in-1",
            custom_llm_provider="openai",
            metadata={"env": "unit"},
            extra_headers={"X-Batch-Trace": "b-1"},
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMBatch)
    assert result.id == "batch_sdk_1"
    assert result.status == "validating"
    assert result.metadata == {"env": "unit"}

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert sent.headers["x-batch-trace"] == "b-1"
    body = json.loads(sent.content)
    assert body["completion_window"] == "24h"
    assert body["endpoint"] == "/v1/chat/completions"
    assert body["input_file_id"] == "file-in-1"
    assert body["metadata"] == {"env": "unit"}


@pytest.mark.asyncio
async def test_acreate_batch_sends_request_and_parses_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/batches").mock(
            return_value=httpx.Response(
                200,
                json=_batch_payload(batch_id="batch_async_1", endpoint="/v1/embeddings"),
            )
        )

        result = await litellm.acreate_batch(
            completion_window="24h",
            endpoint="/v1/embeddings",
            input_file_id="file-in-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMBatch)
    assert result.id == "batch_async_1"
    assert json.loads(route.calls[0].request.content)["endpoint"] == "/v1/embeddings"


def test_retrieve_batch_sync_fetches_batch_by_id() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/batches/batch_sdk_1").mock(
            return_value=httpx.Response(200, json=_batch_payload(status="completed"))
        )

        result = litellm.retrieve_batch(
            batch_id="batch_sdk_1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMBatch)
    assert result.id == "batch_sdk_1"
    assert result.status == "completed"
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.asyncio
async def test_aretrieve_batch_fetches_batch_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/batches/batch_sdk_2").mock(
            return_value=httpx.Response(200, json=_batch_payload(batch_id="batch_sdk_2", status="in_progress"))
        )

        result = await litellm.aretrieve_batch(
            batch_id="batch_sdk_2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "batch_sdk_2"
    assert result.status == "in_progress"


def test_cancel_batch_sync_posts_cancel_endpoint() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/batches/batch_sdk_1/cancel").mock(
            return_value=httpx.Response(200, json=_batch_payload(status="cancelling"))
        )

        result = litellm.cancel_batch(
            batch_id="batch_sdk_1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMBatch)
    assert result.status == "cancelling"
    assert route.calls[0].request.method == "POST"


@pytest.mark.asyncio
async def test_acancel_batch_posts_cancel_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/batches/batch_sdk_3/cancel").mock(
            return_value=httpx.Response(200, json=_batch_payload(batch_id="batch_sdk_3", status="cancelling"))
        )

        result = await litellm.acancel_batch(
            batch_id="batch_sdk_3",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "batch_sdk_3"
    assert result.status == "cancelling"


def test_list_batches_sync_passes_pagination_params() -> None:
    payload = {
        "object": "list",
        "data": [_batch_payload(batch_id="batch_1"), _batch_payload(batch_id="batch_2")],
        "first_id": "batch_1",
        "last_id": "batch_2",
        "has_more": False,
    }
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/batches").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = litellm.list_batches(
            after="batch_0",
            limit=2,
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert len(result.data) == 2
    assert result.data[0].id == "batch_1"
    params = route.calls[0].request.url.params
    assert params.get("after") == "batch_0"
    assert params.get("limit") == "2"


@pytest.mark.asyncio
async def test_alist_batches_returns_batches_page(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    payload = {
        "object": "list",
        "data": [_batch_payload(batch_id="batch_a1")],
        "first_id": "batch_a1",
        "last_id": "batch_a1",
        "has_more": False,
    }

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/batches").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = await litellm.alist_batches(
            limit=5,
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert len(result.data) == 1
    assert result.data[0].id == "batch_a1"


def test_batches_azure_retrieve_routes_to_azure_endpoint() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(
            "https://test-batches.openai.azure.com/openai/batches/batch_az_1?api-version=2024-07-01-preview"
        ).mock(return_value=httpx.Response(200, json=_batch_payload(batch_id="batch_az_1")))

        result = litellm.retrieve_batch(
            batch_id="batch_az_1",
            custom_llm_provider="azure",
            api_key=TEST_API_KEY,
            api_base="https://test-batches.openai.azure.com",
            api_version="2024-07-01-preview",
        )

    assert result.id == "batch_az_1"
    assert route.calls[0].request.headers["api-key"] == TEST_API_KEY


def test_retrieve_batch_raises_on_upstream_not_found() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/batches/batch_missing").mock(
            return_value=httpx.Response(
                404,
                json={"error": {"message": "No batch found", "type": "invalid_request_error"}},
            )
        )

        with pytest.raises((litellm.NotFoundError, openai.NotFoundError)):
            litellm.retrieve_batch(
                batch_id="batch_missing",
                custom_llm_provider="openai",
                api_key=TEST_API_KEY,
                max_retries=0,
            )
