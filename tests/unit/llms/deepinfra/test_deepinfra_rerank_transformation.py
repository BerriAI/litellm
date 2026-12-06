"""
Tests for DeepInfra rerank transformation functionality.
Based on the test patterns from other rerank providers and the current DeepInfra implementation.
"""

import asyncio
import json
from collections.abc import Mapping
from typing import Final, cast
from unittest.mock import MagicMock

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.core_helpers import loads_json_object
from litellm.llms.deepinfra.rerank.transformation import DeepinfraRerankConfig
from litellm.types.rerank import (
    OptionalRerankParams,
    RerankBilledUnits,
    RerankResponse,
)
from litellm.types.utils import ModelInfo


def _rerank_model_info(input_cost_per_token: float | None, input_cost_per_query: float | None) -> ModelInfo:
    return ModelInfo(
        key="deepinfra/Qwen/Qwen3-Reranker-0.6B",
        max_tokens=None,
        max_input_tokens=None,
        max_output_tokens=None,
        input_cost_per_token=input_cost_per_token,
        input_cost_per_query=input_cost_per_query,
        output_cost_per_token=0.0,
        litellm_provider="deepinfra",
        mode="rerank",
        supported_openai_params=None,
    )


@pytest.mark.parametrize(
    ("input_cost_per_token", "input_cost_per_query", "search_units", "total_tokens", "expected_prompt_cost"),
    [
        pytest.param(1e-08, None, None, 1000, 1e-05, id="token_price_charges_total_tokens"),
        pytest.param(1e-08, 2e-03, None, 1000, 1e-05, id="query_price_without_search_units_charges_tokens"),
        pytest.param(1e-08, 2e-03, 3, 1000, 6e-03, id="query_pricing_takes_precedence"),
        pytest.param(1e-08, 0.0, 3, 1000, 0.0, id="zero_query_price_still_takes_precedence"),
        pytest.param(None, 2e-03, 3, None, 6e-03, id="query_price_only"),
        pytest.param(1e-08, None, None, 0, 0.0, id="zero_total_tokens"),
        pytest.param(1e-08, None, None, None, 0.0, id="missing_total_tokens"),
        pytest.param(None, None, 3, 1000, 0.0, id="no_price"),
    ],
)
def test_deepinfra_rerank_cost(
    input_cost_per_token: float | None,
    input_cost_per_query: float | None,
    search_units: int | None,
    total_tokens: int | None,
    expected_prompt_cost: float,
) -> None:
    prompt_cost, completion_cost = DeepinfraRerankConfig().calculate_rerank_cost(
        model="Qwen/Qwen3-Reranker-0.6B",
        custom_llm_provider="deepinfra",
        billed_units=RerankBilledUnits(search_units=search_units, total_tokens=total_tokens),
        model_info=_rerank_model_info(input_cost_per_token, input_cost_per_query),
    )

    assert prompt_cost == pytest.approx(expected_prompt_cost)
    assert completion_cost == 0.0


@pytest.mark.parametrize(
    ("billed_units", "model_info"),
    [
        pytest.param(None, _rerank_model_info(1e-08, None), id="missing_billed_units"),
        pytest.param(RerankBilledUnits(total_tokens=1000), None, id="missing_model_info"),
    ],
)
def test_deepinfra_rerank_cost_without_metadata_is_free(
    billed_units: RerankBilledUnits | None, model_info: ModelInfo | None
) -> None:
    assert DeepinfraRerankConfig().calculate_rerank_cost(
        model="Qwen/Qwen3-Reranker-0.6B",
        custom_llm_provider="deepinfra",
        billed_units=billed_units,
        model_info=model_info,
    ) == (0.0, 0.0)


class TestDeepinfraRerankTransform:
    def setup_method(self):
        self.config = DeepinfraRerankConfig()
        self.model = "deepinfra/Qwen/Qwen3-Reranker-0.6B"

    def test_get_complete_url(self):
        """Test URL generation for DeepInfra rerank API."""
        # Test basic URL generation
        api_base = "https://api.deepinfra.com"
        model = "Qwen/Qwen3-Reranker-0.6B"
        url = self.config.get_complete_url(api_base, model)
        assert url == "https://api.deepinfra.com/inference/Qwen/Qwen3-Reranker-0.6B"

        # Test URL with slash at the end
        api_base_with_slash = "https://api.deepinfra.com/"
        url = self.config.get_complete_url(api_base_with_slash, model)
        assert url == "https://api.deepinfra.com/inference/Qwen/Qwen3-Reranker-0.6B"

        # Test URL with openai replacement
        api_base_openai = "https://api.deepinfra.com/openai"
        url = self.config.get_complete_url(api_base_openai, model)
        assert url == "https://api.deepinfra.com/inference/Qwen/Qwen3-Reranker-0.6B"

        # Test error when api_base is None
        with pytest.raises(ValueError, match="Deepinfra API Base is required"):
            self.config.get_complete_url(None, model)

    def test_map_cohere_rerank_params_basic(self):
        """Test basic parameter mapping for DeepInfra rerank."""
        params = self.config.map_cohere_rerank_params(
            non_default_params={"documents": ["doc1", "doc2"]},
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
        )
        assert params["queries"] == [
            "test query",
            "test query",
        ]  # DeepInfra requires queries to match documents length
        assert params["documents"] == ["doc1", "doc2"]

    def test_map_cohere_rerank_params_with_non_default(self):
        """Test parameter mapping with DeepInfra-specific parameters."""
        non_default_params = {
            "queries": ["custom query"],
            "documents": ["doc1", "doc2", "doc3"],
            "service_tier": "premium",
            "instruction": "custom instruction",
            "webhook": "https://webhook.example.com",
        }

        params = self.config.map_cohere_rerank_params(
            non_default_params=non_default_params,
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
        )

        # queries should override the query parameter (custom queries take precedence)
        assert params["queries"] == ["custom query"]
        assert params["documents"] == ["doc1", "doc2", "doc3"]
        assert params["service_tier"] == "premium"
        assert params["instruction"] == "custom instruction"
        assert params["webhook"] == "https://webhook.example.com"

    def test_transform_rerank_request(self):
        """Test request transformation for DeepInfra format."""
        optional_params = OptionalRerankParams(
            queries=["test query"],
            documents=["doc1", "doc2"],
            service_tier="default",
        )

        request_body = self.config.transform_rerank_request(
            model=self.model, optional_rerank_params=optional_params, headers={}
        )

        assert request_body["queries"] == ["test query"]
        assert request_body["documents"] == ["doc1", "doc2"]
        assert request_body["service_tier"] == "default"

    def test_transform_rerank_request_missing_documents(self):
        """Test that transform_rerank_request handles missing documents gracefully."""
        optional_params = OptionalRerankParams(queries=["test query"])

        # The current implementation doesn't validate documents, it just returns the params
        result = self.config.transform_rerank_request(
            model=self.model, optional_rerank_params=optional_params, headers={}
        )
        assert result == optional_params

    def test_transform_rerank_response_success(self):
        """Test successful response transformation."""
        # Mock DeepInfra response format
        response_data = {
            "scores": [0.9, 0.7, 0.3],
            "input_tokens": 42,
            "request_id": "test-request-123",
            "inference_status": {
                "status": "success",
                "runtime_ms": 150,
                "cost": 0.0001,
                "tokens_generated": 0,
                "tokens_input": 42,
            },
        }

        # Create mock httpx response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = response_data
        mock_response.text = json.dumps(response_data)

        # Create mock logging object
        mock_logging = MagicMock()

        model_response = RerankResponse()

        result = self.config.transform_rerank_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
        )

        # Verify response structure
        assert result.id == "test-request-123"
        assert len(result.results) == 3
        assert result.results[0]["index"] == 0
        assert result.results[0]["relevance_score"] == 0.9
        assert result.results[1]["index"] == 1
        assert result.results[1]["relevance_score"] == 0.7
        assert result.results[2]["index"] == 2
        assert result.results[2]["relevance_score"] == 0.3

        # Verify metadata
        assert result.meta["tokens"]["input_tokens"] == 42
        assert result.meta["tokens"]["output_tokens"] == 0
        assert result.meta["billed_units"]["total_tokens"] == 42

        # Verify hidden params
        assert result._hidden_params["status"] == "success"
        assert result._hidden_params["runtime_ms"] == 150
        assert result._hidden_params["cost"] == 0.0001
        assert result._hidden_params["tokens_generated"] == 0
        assert result._hidden_params["tokens_input"] == 42
        assert result._hidden_params["model"] == self.model

        # Verify logging was called
        mock_logging.post_call.assert_called_once_with(
            original_response=mock_response.text
        )

    def test_transform_rerank_response_minimal(self):
        """Test response transformation with minimal data."""
        response_data = {
            "scores": [0.8, 0.2],
            "input_tokens": 20,
        }

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = response_data
        mock_response.text = json.dumps(response_data)

        mock_logging = MagicMock()
        model_response = RerankResponse()

        result = self.config.transform_rerank_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
        )

        # Should generate UUID when request_id is missing
        assert result.id is not None
        assert len(result.id) > 0

        # Should handle missing inference_status gracefully
        assert result._hidden_params["status"] == "unknown"
        assert result._hidden_params["runtime_ms"] == 0
        assert result._hidden_params["cost"] == 0.0

    def test_transform_rerank_response_error_fallback(self):
        """Test error handling and fallback in response transformation."""
        # Create a response that will cause JSON parsing to fail
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "doc", 0)
        mock_response.text = "Invalid JSON response"

        mock_logging = MagicMock()
        model_response = RerankResponse()

        # The current implementation should handle JSON parsing errors gracefully
        # by falling back to the parent implementation
        result = self.config.transform_rerank_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
        )
        # Should return the original model_response when fallback occurs
        assert result == model_response

    def test_get_supported_cohere_rerank_params(self):
        """Test getting supported parameters for DeepInfra rerank."""
        supported_params = self.config.get_supported_cohere_rerank_params(self.model)
        assert "query" in supported_params
        assert "documents" in supported_params
        assert len(supported_params) == 2

    def test_query_replication_for_deepinfra_requirement(self):
        """Test that queries are replicated to match documents length as required by DeepInfra."""
        # Test with different document lengths
        test_cases = [
            (["doc1"], ["query1"]),
            (["doc1", "doc2"], ["query1", "query1"]),
            (["doc1", "doc2", "doc3"], ["query1", "query1", "query1"]),
        ]

        for documents, expected_queries in test_cases:
            params = self.config.map_cohere_rerank_params(
                non_default_params={},
                model=self.model,
                drop_params=False,
                query="query1",
                documents=documents,
            )
            assert (
                params["queries"] == expected_queries
            ), f"Failed for {len(documents)} documents"
            assert len(params["queries"]) == len(
                documents
            ), "Queries length must match documents length"

    def test_get_error_class_basic(self):
        """Test error class generation for basic error."""
        error_message = "Authentication failed"
        status_code = 401
        headers = {"content-type": "application/json"}

        with pytest.raises(Exception, match='Authentication failed') as exc_info:
            self.config.get_error_class(error_message, status_code, headers)

        # The method should raise a BaseLLMException
        assert exc_info.value.args[0] == error_message

    def test_get_error_class_with_detail(self):
        """Test error class generation with DeepInfra error format."""
        error_data = {"detail": {"error": "Model not found"}}
        error_message = json.dumps(error_data)
        status_code = 404
        headers = {"content-type": "application/json"}

        with pytest.raises(Exception, match='Model not found') as exc_info:
            self.config.get_error_class(error_message, status_code, headers)

        # Should extract the nested error message
        assert "Model not found" in str(exc_info.value)

    def test_get_error_class_with_string_detail(self):
        """Test error class generation with string detail."""
        error_data = {"detail": "Service unavailable"}
        error_message = json.dumps(error_data)
        status_code = 503
        headers = {"content-type": "application/json"}

        with pytest.raises(Exception, match='Service unavailable') as exc_info:
            self.config.get_error_class(error_message, status_code, headers)

        # Should extract the string detail
        assert "Service unavailable" in str(exc_info.value)

    def test_get_error_class_invalid_json(self):
        """Test error class generation with invalid JSON."""
        error_message = "Invalid JSON error message"
        status_code = 500
        headers = {"content-type": "application/json"}

        with pytest.raises(Exception, match='Invalid JSON error message') as exc_info:
            self.config.get_error_class(error_message, status_code, headers)

        # Should use the original error message when JSON parsing fails
        assert "Invalid JSON error message" in str(exc_info.value)


@pytest.mark.parametrize("sync_mode", [True, False])
def test_rerank_returns_the_top_n_most_relevant_documents_first(sync_mode: bool, monkeypatch: pytest.MonkeyPatch):
    """DeepInfra has no top_n and scores documents in input order, so LiteLLM
    sorts by score and keeps top_n itself, like Cohere's /rerank does."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    sent_bodies: Final[list[Mapping[str, object] | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(loads_json_object(request.content))
        return httpx.Response(200, json={"scores": [0.01, 0.95, 0.40, 0.80], "input_tokens": 42})

    documents: Final[list[str | dict[str, object]]] = [
        "bananas",
        "Paris is the capital of France",
        "France is in Europe",
        "The capital is Paris",
    ]

    async def rerank_async() -> RerankResponse:
        reranked: Final = await litellm.arerank(
            model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
            query="capital of France",
            documents=documents,
            top_n=2,
            api_key="fake-key",
            api_base="https://api.deepinfra.com/v1/openai",
        )
        assert isinstance(reranked, RerankResponse)
        return reranked

    with respx.mock:
        respx.post("https://api.deepinfra.com/v1/inference/Qwen/Qwen3-Reranker-0.6B").mock(side_effect=respond)
        response: Final = (
            litellm.rerank(
                model="deepinfra/Qwen/Qwen3-Reranker-0.6B",
                query="capital of France",
                documents=documents,
                top_n=2,
                api_key="fake-key",
                api_base="https://api.deepinfra.com/v1/openai",
            )
            if sync_mode
            else asyncio.run(rerank_async())
        )

    (sent_body,) = sent_bodies
    assert sent_body is not None and "top_n" not in sent_body
    assert isinstance(response, RerankResponse)
    assert [(result["index"], result["relevance_score"]) for result in response.results or []] == [(1, 0.95), (3, 0.80)]


@pytest.mark.parametrize("top_n", [0, -1, True, 2.0, "2"])
def test_rerank_rejects_a_top_n_that_is_not_a_positive_integer(top_n: object):
    with pytest.raises(ValueError, match="top_n must be a positive integer"):
        DeepinfraRerankConfig().map_cohere_rerank_params(
            non_default_params={"top_n": top_n},
            model="Qwen/Qwen3-Reranker-0.6B",
            drop_params=False,
            query="capital of France",
            documents=["bananas", "Paris is the capital of France"],
            top_n=cast(int, top_n),  # cast-ok: the proxy forwards top_n from the request body unvalidated
        )
