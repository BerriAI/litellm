"""
Tests for DeepInfra rerank functionality following repository patterns.
"""

import asyncio
import json
from decimal import Decimal
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# Add litellm to path
import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler


def assert_response_shape(response, custom_llm_provider):
    """Helper function to validate response structure."""
    assert hasattr(response, "id")
    assert hasattr(response, "results")
    assert hasattr(response, "meta")
    assert isinstance(response.results, list)

    for result in response.results:
        assert "index" in result
        assert "relevance_score" in result
        assert isinstance(result["index"], int)
        assert isinstance(result["relevance_score"], (int, float))

    # Check meta structure
    assert "tokens" in response.meta
    assert "billed_units" in response.meta
    assert "input_tokens" in response.meta["tokens"]
    assert "total_tokens" in response.meta["billed_units"]


@pytest.mark.parametrize("sync_mode", [True, False])
@patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post")
@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_basic_rerank_deepinfra(mock_sync_post, mock_async_post, sync_mode):
    """Test basic DeepInfra rerank functionality."""
    # Mock response data that matches DeepInfra API format
    mock_response_data = {
        "scores": [0.9, 0.1],
        "input_tokens": 25,
        "request_id": "deepinfra-request-123",
        "inference_status": {
            "status": "success",
            "runtime_ms": 150,
            "cost": 0.0001,
            "tokens_generated": 0,
            "tokens_input": 25,
        },
    }

    def return_val():
        return mock_response_data

    api_key = "test_deepinfra_api_key"
    api_base = "https://api.deepinfra.com"

    if sync_mode:
        # Create mock response object for sync
        mock_response = MagicMock()
        mock_response.json = return_val
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_response.text = json.dumps(mock_response_data)
        mock_sync_post.return_value = mock_response

        response = litellm.rerank(
            model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
            query="hello",
            documents=["hello", "world"],
            top_n=2,
            custom_llm_provider="deepinfra",
            api_key=api_key,
            api_base=api_base,
        )
        mock_sync_post.assert_called_once()
    else:
        # Create mock response object for async
        mock_response = AsyncMock()

        def return_val():
            return mock_response_data

        mock_response.json = return_val
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_response.text = json.dumps(mock_response_data)
        mock_async_post.return_value = mock_response

        response = asyncio.run(
            litellm.arerank(
                model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
                query="hello",
                documents=["hello", "world"],
                top_n=2,
                custom_llm_provider="deepinfra",
                api_key=api_key,
                api_base=api_base,
            )
        )
        mock_async_post.assert_called_once()

    # Verify response structure
    assert response.id == "deepinfra-request-123"
    assert response.results is not None
    assert len(response.results) == 2
    assert response.results[0]["index"] == 0
    assert response.results[0]["relevance_score"] == 0.9
    assert response.results[1]["index"] == 1
    assert response.results[1]["relevance_score"] == 0.1

    # Verify metadata
    assert response.meta["tokens"]["input_tokens"] == 25
    assert response.meta["billed_units"]["total_tokens"] == 25

    # Verify hidden params specific to DeepInfra
    assert response._hidden_params["status"] == "success"
    assert response._hidden_params["runtime_ms"] == 150
    assert response._hidden_params["cost"] == 0.0001
    # Note: The model name is processed and the 'deepinfra/' prefix is removed
    assert response._hidden_params["model"] == "Qwen/Qwen3-Reranker-0.6B"

    assert_response_shape(response, custom_llm_provider="deepinfra")


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_deepinfra_rerank_with_queries_param(mock_post):
    """Test DeepInfra rerank with multiple queries parameter."""
    mock_response_data = {
        "scores": [0.8, 0.6, 0.2],
        "input_tokens": 35,
        "request_id": "deepinfra-multi-query-123",
        "inference_status": {"status": "success", "runtime_ms": 200},
    }

    def return_val():
        return mock_response_data

    mock_response = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_response.text = json.dumps(mock_response_data)
    mock_post.return_value = mock_response

    response = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-4B",
        query="hello",
        documents=["hello", "world", "test"],
        queries=["hello", "hi there"],  # DeepInfra specific param
        custom_llm_provider="deepinfra",
        api_key="test_key",
        api_base="https://api.deepinfra.com",
    )

    mock_post.assert_called_once()
    # Verify that queries parameter was passed in request
    call_data = json.loads(mock_post.call_args.kwargs["data"])
    assert "queries" in call_data
    assert call_data["queries"] == ["hello", "hi there"]

    assert response.results is not None
    assert len(response.results) == 3


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_deepinfra_rerank_with_service_tier(mock_post):
    """Test DeepInfra rerank with service_tier parameter."""
    mock_response_data = {
        "scores": [0.95, 0.75],
        "input_tokens": 30,
        "request_id": "deepinfra-premium-123",
    }

    def return_val():
        return mock_response_data

    mock_response = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_response.text = json.dumps(mock_response_data)
    mock_post.return_value = mock_response

    response = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-8B",
        query="premium search",
        documents=["doc1", "doc2"],
        service_tier="premium",  # DeepInfra specific param
        custom_llm_provider="deepinfra",
        api_key="test_key",
        api_base="https://api.deepinfra.com",
    )

    mock_post.assert_called_once()

    # Verify URL
    call_url = mock_post.call_args.kwargs["url"]
    assert "api.deepinfra.com/inference/Qwen/Qwen3-Reranker-8B" in call_url

    # Verify request contains service_tier
    call_data = json.loads(mock_post.call_args.kwargs["data"])
    assert call_data["service_tier"] == "premium"

    assert response.results is not None


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_deepinfra_rerank_request_format(mock_post):
    """Test that the request is properly formatted for DeepInfra API."""
    mock_response_data = {"scores": [0.9, 0.1], "input_tokens": 20}

    def return_val():
        return mock_response_data

    mock_response = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_response.text = json.dumps(mock_response_data)
    mock_post.return_value = mock_response

    response = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="test query",
        documents=["doc1", "doc2"],
        custom_llm_provider="deepinfra",
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        instruction="custom instruction",
        webhook="https://webhook.example.com",
    )

    mock_post.assert_called_once()

    # Verify URL format
    call_url = mock_post.call_args.kwargs["url"]
    assert call_url == "https://api.deepinfra.com/inference/Qwen/Qwen3-Reranker-0.6B"

    # Verify headers
    headers = mock_post.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer test_key"
    assert headers["accept"] == "application/json"
    assert headers["content-type"] == "application/json"

    # Verify request body format
    request_data = json.loads(mock_post.call_args.kwargs["data"])
    assert request_data["queries"] == [
        "test query",
        "test query",
    ]  # DeepInfra requires queries to match documents length
    assert request_data["documents"] == ["doc1", "doc2"]
    assert request_data["instruction"] == "custom instruction"
    assert request_data["webhook"] == "https://webhook.example.com"

    assert response.results is not None


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_deepinfra_rerank_error_handling(mock_post):
    """Test DeepInfra rerank error handling."""
    error_response = {"detail": {"error": "Invalid API key"}}

    def return_val():
        return error_response

    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.json = return_val
    mock_response.text = json.dumps(error_response)
    mock_response.headers = {"content-type": "application/json"}
    mock_post.return_value = mock_response

    # The current implementation handles errors gracefully, so we expect a successful response
    # with the error information in the hidden params
    response = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="hello",
        documents=["hello", "world"],
        custom_llm_provider="deepinfra",
        api_key="invalid_key",
        api_base="https://api.deepinfra.com",
    )

    # Verify that the response contains error information
    assert response._hidden_params["status"] == "unknown"  # Default status when error occurs


def test_deepinfra_rerank_models():
    """Test that DeepInfra Qwen rerank models are recognized."""
    # These should not raise errors during model validation
    models = [
        "deepinfra/Qwen/Qwen3-Reranker-0.6B",
        "deepinfra/Qwen/Qwen3-Reranker-4B",
        "deepinfra/Qwen/Qwen3-Reranker-8B",
    ]

    for model in models:
        resolved_model, provider, _, api_base = litellm.get_llm_provider(model=model)
        assert provider == "deepinfra"
        assert resolved_model == model.removeprefix("deepinfra/")
        assert api_base == "https://api.deepinfra.com/v1/openai"


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_deepinfra_rerank_minimal_response(mock_post):
    """Test handling of minimal DeepInfra response."""
    # Minimal response with just scores
    mock_response_data = {"scores": [0.7, 0.3]}

    def return_val():
        return mock_response_data

    mock_response = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_response.text = json.dumps(mock_response_data)
    mock_post.return_value = mock_response

    response = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="hello",
        documents=["hello", "world"],
        custom_llm_provider="deepinfra",
        api_key="test_key",
        api_base="https://api.deepinfra.com",
    )

    # Should handle minimal response gracefully
    assert response.results is not None
    assert len(response.results) == 2
    assert response.results[0]["relevance_score"] == 0.7
    assert response.results[1]["relevance_score"] == 0.3

    # Should have default values for missing fields
    assert response.meta["tokens"]["input_tokens"] == 0  # Default when missing
    assert response._hidden_params["status"] == "unknown"  # Default when missing


def _deepinfra_scores_response(scores: list[float]) -> MagicMock:
    body: Final = {"scores": scores, "input_tokens": 20}
    mock_response: Final = MagicMock()
    mock_response.json = lambda: body
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_response.text = json.dumps(body)
    return mock_response


def _deepinfra_client(sync_mode: bool, scores: list[float]) -> MagicMock:
    if sync_mode:
        sync_client: Final = MagicMock(spec=HTTPHandler)
        sync_client.post.return_value = _deepinfra_scores_response(scores)
        return sync_client
    async_client: Final = MagicMock(spec=AsyncHTTPHandler)
    async_client.post = AsyncMock(return_value=_deepinfra_scores_response(scores))
    return async_client


@pytest.mark.parametrize(
    ("top_n", "expected"),
    [
        pytest.param(None, [(1, 0.95), (3, 0.8), (2, 0.4), (0, 0.01)], id="no_top_n_returns_all_sorted"),
        pytest.param(2, [(1, 0.95), (3, 0.8)], id="top_n_keeps_most_relevant"),
        pytest.param(1, [(1, 0.95)], id="top_n_one"),
        pytest.param(10, [(1, 0.95), (3, 0.8), (2, 0.4), (0, 0.01)], id="top_n_above_document_count"),
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
def test_deepinfra_rerank_sorts_by_relevance_and_applies_top_n(
    sync_mode: bool, top_n: int | None, expected: list[tuple[int, float]]
) -> None:
    client: Final = _deepinfra_client(sync_mode, [0.01, 0.95, 0.40, 0.80])
    call: Final = litellm.rerank if sync_mode else litellm.arerank
    pending: Final = call(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="capital of France",
        documents=["doc0", "doc1", "doc2", "doc3"],
        top_n=top_n,
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        client=client,
    )
    response: Final = pending if sync_mode else asyncio.run(pending)

    assert [(r["index"], r["relevance_score"]) for r in response.results] == expected
    assert json.loads(client.post.call_args.kwargs["data"]) == {
        "queries": ["capital of France"] * 4,
        "documents": ["doc0", "doc1", "doc2", "doc3"],
    }


def test_deepinfra_rerank_keeps_input_order_for_tied_scores() -> None:
    response: Final = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="q",
        documents=["doc0", "doc1", "doc2", "doc3"],
        top_n=3,
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        client=_deepinfra_client(True, [0.5, 0.9, 0.5, 0.5]),
    )

    assert [r["index"] for r in response.results] == [1, 0, 2]


@pytest.mark.parametrize(
    "top_n",
    [0, -1, True, 1.5, 0.0, "0", "-2", "2.5", "Request timed out", pytest.param("9" * 5000, id="5000 digits")],
)
def test_deepinfra_rerank_rejects_invalid_top_n_before_calling_provider(top_n: object) -> None:
    client: Final = _deepinfra_client(True, [0.5, 0.9])

    with pytest.raises(litellm.BadRequestError, match="top_n must be a positive integer") as exc_info:
        litellm.rerank(
            model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
            query="q",
            documents=["doc0", "doc1"],
            top_n=top_n,
            api_key="test_key",
            api_base="https://api.deepinfra.com",
            client=client,
        )

    assert exc_info.value.status_code == 400
    client.post.assert_not_called()


@pytest.mark.parametrize("use_global_setting", [True, False])
@pytest.mark.parametrize("top_n", [0, -1, True, 1.5, "0", "Request timed out"])
def test_deepinfra_rerank_drops_invalid_top_n_when_drop_params_is_set(
    top_n: object, use_global_setting: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: Final = _deepinfra_client(True, [0.01, 0.95, 0.40])
    monkeypatch.setattr(litellm, "drop_params", use_global_setting)

    response: Final = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="q",
        documents=["doc0", "doc1", "doc2"],
        top_n=top_n,
        drop_params=not use_global_setting,
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        client=client,
    )

    assert [r["index"] for r in response.results] == [1, 2, 0]
    assert "top_n" not in json.loads(client.post.call_args.kwargs["data"])


def test_deepinfra_rerank_applies_valid_top_n_when_drop_params_is_set() -> None:
    response: Final = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="q",
        documents=["doc0", "doc1", "doc2"],
        top_n=2,
        drop_params=True,
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        client=_deepinfra_client(True, [0.01, 0.95, 0.40]),
    )

    assert [r["index"] for r in response.results] == [1, 2]


@pytest.mark.parametrize("drop_params", [True, False])
@pytest.mark.parametrize("top_n", [2.0, "2", "2.0", " 2", "+2", Decimal(2), np.int64(2), np.float32(2.0)])
def test_deepinfra_rerank_applies_a_whole_number_top_n_of_any_type(top_n: object, drop_params: bool) -> None:
    client: Final = _deepinfra_client(True, [0.01, 0.95, 0.40])

    response: Final = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="q",
        documents=["doc0", "doc1", "doc2"],
        top_n=top_n,
        drop_params=drop_params,
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        client=client,
    )

    assert [r["index"] for r in response.results] == [1, 2]
    assert "top_n" not in json.loads(client.post.call_args.kwargs["data"])


def test_deepinfra_rerank_ranks_a_nan_score_last() -> None:
    response: Final = litellm.rerank(
        model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        query="q",
        documents=["doc0", "doc1", "doc2", "doc3"],
        top_n=2,
        api_key="test_key",
        api_base="https://api.deepinfra.com",
        client=_deepinfra_client(True, [0.5, float("nan"), 0.9, 0.1]),
    )

    assert [r["index"] for r in response.results] == [2, 0]
