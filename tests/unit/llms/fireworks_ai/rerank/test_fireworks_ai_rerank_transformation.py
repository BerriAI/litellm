"""
Tests for Fireworks AI rerank transformation functionality.
"""

import json
import traceback
import uuid
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.llms.fireworks_ai.rerank.transformation import FireworksAIRerankConfig
from litellm.rerank_api.rerank_utils import get_optional_rerank_params
from litellm.types.rerank import RerankResponse
from litellm.types.utils import ModelInfo


class TestFireworksAIRerankTransform:
    def setup_method(self):
        self.config = FireworksAIRerankConfig()
        self.model = "fireworks_ai/fireworks/qwen3-reranker-8b"

    def test_get_complete_url(self):
        """Test URL generation for Fireworks AI rerank API."""
        # Test basic URL generation
        api_base = None
        model = "fireworks/qwen3-reranker-8b"
        url = self.config.get_complete_url(api_base, model)
        assert url == "https://api.fireworks.ai/inference/v1/rerank"

        # Test URL with custom api_base
        api_base = "https://api.fireworks.ai/inference/v1"
        url = self.config.get_complete_url(api_base, model)
        assert url == "https://api.fireworks.ai/inference/v1/rerank"

        # Test URL with trailing slash
        api_base_with_slash = "https://api.fireworks.ai/inference/v1/"
        url = self.config.get_complete_url(api_base_with_slash, model)
        assert url == "https://api.fireworks.ai/inference/v1/rerank"

    def test_map_cohere_rerank_params_basic(self):
        """Test basic parameter mapping for Fireworks AI rerank."""
        params = self.config.map_cohere_rerank_params(
            non_default_params={},
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
            top_n=3,
            return_documents=True,
        )
        assert params["query"] == "test query"
        assert params["documents"] == ["doc1", "doc2"]
        assert params["top_n"] == 3
        assert params["return_documents"] is True

    def test_map_cohere_rerank_params_ignores_unsupported(self):
        """Test that unsupported params are silently ignored."""
        params = self.config.map_cohere_rerank_params(
            non_default_params={},
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
            rank_fields=["field1"],  # Not supported by Fireworks AI
            max_chunks_per_doc=5,  # Not supported by Fireworks AI
            max_tokens_per_doc=100,  # Not supported by Fireworks AI
        )
        assert params["query"] == "test query"
        assert params["documents"] == ["doc1", "doc2"]
        # Unsupported params should not be in the result
        assert "rank_fields" not in params
        assert "max_chunks_per_doc" not in params
        assert "max_tokens_per_doc" not in params

    def test_transform_rerank_request(self):
        """Test request transformation for Fireworks AI format."""
        optional_params = {
            "query": "What is the capital of France?",
            "documents": [
                "Paris is the capital of France.",
                "France is a country in Europe.",
            ],
            "top_n": 2,
            "return_documents": True,
        }

        request_body = self.config.transform_rerank_request(
            model=self.model, optional_rerank_params=optional_params, headers={}
        )

        # Model should be transformed to include "fireworks/" prefix
        assert request_body["model"] == "fireworks/qwen3-reranker-8b"
        assert request_body["query"] == "What is the capital of France?"
        assert request_body["documents"] == optional_params["documents"]
        assert request_body["top_n"] == 2
        assert request_body["return_documents"] is True

    def test_transform_rerank_request_model_prefix_handling(self):
        """Test that model prefix is handled correctly."""
        # Test with fireworks_ai/ prefix
        optional_params = {
            "query": "test",
            "documents": ["doc1"],
        }
        request_body = self.config.transform_rerank_request(
            model="fireworks_ai/fireworks/qwen3-reranker-8b",
            optional_rerank_params=optional_params,
            headers={},
        )
        assert request_body["model"] == "fireworks/qwen3-reranker-8b"

        # Test with model already having fireworks/ prefix
        request_body = self.config.transform_rerank_request(
            model="fireworks/qwen3-reranker-8b",
            optional_rerank_params=optional_params,
            headers={},
        )
        assert request_body["model"] == "fireworks/qwen3-reranker-8b"

    def test_transform_rerank_request_missing_query(self):
        """Test that transform_rerank_request raises error for missing query."""
        optional_params = {
            "documents": ["doc1"],
        }

        with pytest.raises(ValueError, match="query is required"):
            self.config.transform_rerank_request(model=self.model, optional_rerank_params=optional_params, headers={})

    def test_transform_rerank_request_missing_documents(self):
        """Test that transform_rerank_request raises error for missing documents."""
        optional_params = {
            "query": "test query",
        }

        with pytest.raises(ValueError, match="documents is required"):
            self.config.transform_rerank_request(model=self.model, optional_rerank_params=optional_params, headers={})

    def test_transform_rerank_response_success(self):
        """Test successful response transformation."""
        # Mock Fireworks AI response format (uses "data" not "results", and document is a string)
        response_data = {
            "object": "list",
            "model": "accounts/fireworks/models/qwen3-reranker-8b",
            "data": [
                {
                    "index": 0,
                    "relevance_score": 0.95,
                    "document": "Paris is the capital of France.",
                },
                {
                    "index": 1,
                    "relevance_score": 0.75,
                    "document": "France is a country in Europe.",
                },
            ],
            "usage": {
                "total_tokens": 100,
                "prompt_tokens": 50,
                "completion_tokens": 50,
            },
        }

        # Create mock httpx response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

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
        assert uuid.UUID(result.id).version == 4
        assert len(result.results) == 2
        assert result.results[0]["index"] == 0
        assert result.results[0]["relevance_score"] == 0.95
        assert result.results[0]["document"]["text"] == "Paris is the capital of France."
        assert result.results[1]["index"] == 1
        assert result.results[1]["relevance_score"] == 0.75
        assert result.results[1]["document"]["text"] == "France is a country in Europe."

        # Verify metadata
        assert result.meta["tokens"]["input_tokens"] == 50
        assert result.meta["tokens"]["output_tokens"] == 50
        assert result.meta["billed_units"]["search_units"] == 100

    def test_transform_rerank_response_without_documents(self):
        """Test response transformation when return_documents is False."""
        response_data = {
            "object": "list",
            "model": "accounts/fireworks/models/qwen3-reranker-8b",
            "data": [
                {"index": 0, "relevance_score": 0.95},
                {"index": 1, "relevance_score": 0.75},
            ],
            "usage": {
                "total_tokens": 50,
                "prompt_tokens": 30,
                "completion_tokens": 20,
            },
        }

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        mock_logging = MagicMock()
        model_response = RerankResponse()

        result = self.config.transform_rerank_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
        )

        assert uuid.UUID(result.id).version == 4
        assert len(result.results) == 2
        assert result.results[0]["index"] == 0
        assert result.results[0]["relevance_score"] == 0.95
        # Document should not be present
        assert "document" not in result.results[0]

    def test_transform_rerank_response_missing_id_stamps_a_fresh_id_per_call(self):
        response_data = {
            "object": "list",
            "model": "accounts/fireworks/models/qwen3-reranker-8b",
            "data": [
                {"index": 0, "relevance_score": 0.95},
            ],
            "usage": {"total_tokens": 10},
        }

        def transform() -> str:
            mock_response = MagicMock(spec=httpx.Response)
            mock_response.json.return_value = response_data
            mock_response.status_code = 200
            mock_response.headers = {}
            return self.config.transform_rerank_response(
                model=self.model,
                raw_response=mock_response,
                model_response=RerankResponse(),
                logging_obj=MagicMock(),
            ).id

        first, second = transform(), transform()

        assert first != second
        assert "accounts/fireworks/models/qwen3-reranker-8b" not in (first, second)

    def test_transform_rerank_response_missing_results(self):
        """Test that missing results raises ValueError."""
        response_data = {
            "object": "list",
            "model": "accounts/fireworks/models/qwen3-reranker-8b",
            "usage": {"total_tokens": 10},
        }

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        mock_logging = MagicMock()
        model_response = RerankResponse()

        with pytest.raises(ValueError, match="No results found"):
            self.config.transform_rerank_response(
                model=self.model,
                raw_response=mock_response,
                model_response=model_response,
                logging_obj=mock_logging,
            )

    def test_transform_rerank_response_invalid_json(self):
        """Test error handling for invalid JSON response."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "doc", 0)
        mock_response.text = "Invalid JSON response"
        mock_response.status_code = 500
        mock_response.headers = {}

        mock_logging = MagicMock()
        model_response = RerankResponse()

        with pytest.raises(Exception, match="Failed to parse response: Invalid JSON: line") as exc_info:
            self.config.transform_rerank_response(
                model=self.model,
                raw_response=mock_response,
                model_response=model_response,
                logging_obj=mock_logging,
            )

        # Should raise an error with appropriate message
        assert "Failed to parse response" in str(exc_info.value)

    def test_get_supported_cohere_rerank_params(self):
        """Test getting supported parameters for Fireworks AI rerank."""
        supported_params = self.config.get_supported_cohere_rerank_params(self.model)
        assert "query" in supported_params
        assert "documents" in supported_params
        assert "top_n" in supported_params
        assert "return_documents" in supported_params
        assert "instruction" in supported_params
        assert len(supported_params) == 5

    def test_validate_environment_missing_api_key(self):
        """Test that validate_environment raises error when API key is missing."""
        from unittest.mock import patch

        # Mock _get_api_key to return None
        with patch.object(self.config, "_get_api_key", return_value=None):
            with pytest.raises(ValueError, match="FIREWORKS_API_KEY is not set"):
                self.config.validate_environment(
                    headers={},
                    model=self.model,
                    api_key=None,
                )

    def test_validate_environment_with_api_key(self):
        """Test that validate_environment works with API key."""
        headers = self.config.validate_environment(
            headers={},
            model=self.model,
            api_key="test-api-key",
        )

        assert headers["Authorization"] == "Bearer test-api-key"
        assert headers["Content-Type"] == "application/json"


def _transform(payload: object) -> RerankResponse:
    return FireworksAIRerankConfig().transform_rerank_response(
        model="fireworks_ai/fireworks/qwen3-reranker-8b",
        raw_response=httpx.Response(200, json=payload),
        model_response=RerankResponse(),
        logging_obj=MagicMock(),
    )


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"index": "1", "relevance_score": "0.5"}, {"index": 1, "relevance_score": 0.5}),
        ({"index": 2, "relevance_score": 1}, {"index": 2, "relevance_score": 1.0}),
    ],
)
def test_transform_rerank_response_converts_index_and_score_with_int_and_float(
    result: dict[str, object], expected: dict[str, object]
):
    assert _transform({"id": "rerank-1", "data": [result]}).results == [expected]


@pytest.mark.parametrize("usage_fields", [{}, {"usage": {}}])
def test_transform_rerank_response_without_usage_counters_reports_zero_tokens(usage_fields: dict[str, object]):
    response = _transform({"id": "rerank-1", "data": [{"index": 0, "relevance_score": 0.5}], **usage_fields})

    assert response.meta == {"billed_units": {"search_units": 0}, "tokens": {"input_tokens": 0, "output_tokens": 0}}


def test_transform_rerank_response_keeps_provider_id_and_falls_back_to_results_key():
    response = _transform({"id": "rerank-1", "data": [], "results": [{"index": 3, "relevance_score": 0.25}]})

    assert response.id == "rerank-1"
    assert response.results == [{"index": 3, "relevance_score": 0.25}]


def test_transform_rerank_response_empty_results_list_yields_no_results():
    assert _transform({"id": "rerank-1", "results": []}).results == []


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        {"data": [{"index": 0, "relevance_score": 0.5}], "usage": None},
        {"data": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": 1.5}},
        {"data": 7},
        {"data": ["not an object"]},
        {"data": [{"index": None, "relevance_score": 0.5}]},
        {"data": [{"index": 0, "relevance_score": [0.5]}]},
        {"id": 7, "data": [{"index": 0, "relevance_score": 0.5}]},
    ],
)
def test_transform_rerank_response_rejects_malformed_payloads(payload: object):
    with pytest.raises(ValidationError):
        _transform(payload)


def test_transform_rerank_response_shape_errors_do_not_echo_the_payload():
    with pytest.raises(ValidationError) as exc_info:
        _transform({"data": [{"index": {"leaked": "document text"}, "relevance_score": 0.5}]})

    assert "document text" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("model", "sent_model"),
    [
        ("accounts/acme/deployments/abc123", "accounts/acme/deployments/abc123"),
        ("fireworks_ai/accounts/acme/deployments/abc123", "accounts/acme/deployments/abc123"),
        ("accounts/fireworks/models/qwen3-reranker-8b", "accounts/fireworks/models/qwen3-reranker-8b"),
        ("fireworks/qwen3-reranker-8b", "fireworks/qwen3-reranker-8b"),
        ("qwen3-reranker-8b", "fireworks/qwen3-reranker-8b"),
        ("fireworks_ai/fireworks_ai/fireworks_ai/qwen3-reranker-8b", "fireworks/qwen3-reranker-8b"),
        ("fireworks_ai/fireworks_ai/accounts/acme/deployments/abc123", "accounts/acme/deployments/abc123"),
        ("fireworks_ai/fireworks/fireworks_ai/qwen3-reranker-8b", "fireworks/qwen3-reranker-8b"),
    ],
)
def test_transform_rerank_request_sends_full_resource_paths_unchanged(model: str, sent_model: str):
    request_body: Final = FireworksAIRerankConfig().transform_rerank_request(
        model=model,
        optional_rerank_params={"query": "capital of France", "documents": ["Berlin", "Paris"]},
        headers={},
    )

    assert request_body == {"model": sent_model, "query": "capital of France", "documents": ["Berlin", "Paris"]}


def _fireworks_request_body(instruction: str | None) -> dict[str, object]:
    config: Final = FireworksAIRerankConfig()
    model: Final = "fireworks/qwen3-reranker-8b"
    optional_rerank_params: Final = get_optional_rerank_params(
        rerank_provider_config=config,
        model=model,
        drop_params=False,
        query="apple",
        documents=["Apple unveiled a new iPhone.", "Apples are a crunchy fruit."],
        custom_llm_provider="fireworks_ai",
        top_n=1,
        return_documents=False,
        instruction=instruction,
    )
    return config.transform_rerank_request(model=model, optional_rerank_params=optional_rerank_params, headers={})


def test_rerank_instruction_is_sent_to_fireworks_as_task():
    instruction: Final = "Given a query about food, retrieve passages about the edible fruit"

    assert _fireworks_request_body(instruction) == {
        "model": "fireworks/qwen3-reranker-8b",
        "query": "apple",
        "documents": ["Apple unveiled a new iPhone.", "Apples are a crunchy fruit."],
        "top_n": 1,
        "return_documents": False,
        "task": instruction,
    }


@pytest.mark.parametrize("instruction", [None, "", "   "])
def test_rerank_with_missing_or_blank_instruction_sends_no_task_to_fireworks(instruction: str | None):
    assert _fireworks_request_body(instruction) == {
        "model": "fireworks/qwen3-reranker-8b",
        "query": "apple",
        "documents": ["Apple unveiled a new iPhone.", "Apples are a crunchy fruit."],
        "top_n": 1,
        "return_documents": False,
    }


@pytest.mark.parametrize(
    "model",
    [
        "fireworks_ai/fireworks/qwen3-reranker-8b",
        "fireworks_ai/qwen3-reranker-8b",
        "fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b",
    ],
)
def test_token_priced_rerank_call_is_billed_for_the_tokens_fireworks_reports(model: str):
    token_price: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b"][
        "input_cost_per_token"
    ]
    response: Final = _transform(
        {
            "data": [{"index": 0, "relevance_score": 0.5}],
            "usage": {"prompt_tokens": 162, "total_tokens": 162, "completion_tokens": 0},
        }
    )

    cost: Final = litellm.completion_cost(completion_response=response, model=model, call_type="rerank")

    assert cost == pytest.approx(162 * token_price)


def test_rerank_call_on_a_model_without_a_price_costs_nothing():
    response: Final = _transform(
        {"data": [{"index": 0, "relevance_score": 0.5}], "usage": {"prompt_tokens": 162, "total_tokens": 162}}
    )

    assert (
        litellm.completion_cost(
            completion_response=response,
            model="fireworks_ai/accounts/acme/deployments/abc123",
            call_type="rerank",
        )
        == 0.0
    )


_BILLED_RESPONSE: Final = {
    "data": [{"index": 0, "relevance_score": 0.5}],
    "usage": {"prompt_tokens": 162, "total_tokens": 162, "completion_tokens": 0},
}


def test_router_deployment_without_its_own_price_is_billed_at_the_catalog_token_price():
    model: Final = "fireworks_ai/fireworks/qwen3-reranker-8b"
    token_price: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b"][
        "input_cost_per_token"
    ]
    litellm.Router(
        model_list=[{"model_name": "reranker", "litellm_params": {"model": model}, "model_info": {"mode": "rerank"}}]
    )

    cost: Final = litellm.completion_cost(
        completion_response=_transform(_BILLED_RESPONSE), model=model, call_type="rerank"
    )

    assert cost == pytest.approx(162 * token_price)


@pytest.mark.parametrize(
    ("token_price", "expected_cost"),
    [(0.000001, 162 * 0.000001), (0.0, 0.0)],
)
def test_deployment_with_its_own_token_price_is_billed_at_that_price_not_the_catalog_price(
    token_price: float, expected_cost: float
):
    deployment_id: Final = uuid.uuid4().hex

    prompt_cost, completion_cost = FireworksAIRerankConfig().calculate_rerank_cost(
        model=deployment_id,
        custom_llm_provider="fireworks_ai",
        billed_units=_transform(_BILLED_RESPONSE).meta["billed_units"],
        model_info=ModelInfo(key=deployment_id, mode="rerank", input_cost_per_token=token_price),
    )

    assert (prompt_cost, completion_cost) == (pytest.approx(expected_cost), 0.0)


@pytest.mark.parametrize("token_price", [0.000001, 0.0])
def test_price_registered_for_the_reranker_name_replaces_the_catalog_price(token_price: float):
    model: Final = "fireworks_ai/fireworks/qwen3-reranker-8b"
    litellm.register_model({model: {"input_cost_per_token": token_price, "litellm_provider": "fireworks_ai"}})

    cost: Final = litellm.completion_cost(
        completion_response=_transform(_BILLED_RESPONSE), model=model, call_type="rerank"
    )

    assert cost == pytest.approx(162 * token_price)


def test_price_another_provider_registers_under_the_bare_reranker_name_does_not_change_the_fireworks_price():
    token_price: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b"][
        "input_cost_per_token"
    ]
    litellm.register_model({"qwen3-reranker-8b": {"input_cost_per_token": 0.01, "litellm_provider": "openai"}})

    cost: Final = litellm.completion_cost(
        completion_response=_transform(_BILLED_RESPONSE),
        model="qwen3-reranker-8b",
        custom_llm_provider="fireworks_ai",
        call_type="rerank",
    )

    assert cost == pytest.approx(162 * token_price)


def test_price_registered_for_the_reranker_name_without_a_provider_replaces_the_catalog_price():
    model: Final = "fireworks_ai/fireworks/qwen3-reranker-8b"
    litellm.register_model({model: {"input_cost_per_token": 0.000001}})

    cost: Final = litellm.completion_cost(
        completion_response=_transform(_BILLED_RESPONSE), model=model, call_type="rerank"
    )

    assert cost == pytest.approx(162 * 0.000001)


def test_deployment_with_a_query_price_keeps_query_billing_when_it_also_sets_a_token_price():
    billed_units: Final = _transform(_BILLED_RESPONSE).meta["billed_units"]
    config: Final = FireworksAIRerankConfig()
    model: Final = "fireworks_ai/fireworks/qwen3-reranker-8b"

    query_only_cost: Final = config.calculate_rerank_cost(
        model=model,
        custom_llm_provider="fireworks_ai",
        billed_units=billed_units,
        model_info=ModelInfo(key=model, mode="rerank", input_cost_per_query=0.002),
    )
    both_prices_cost: Final = config.calculate_rerank_cost(
        model=model,
        custom_llm_provider="fireworks_ai",
        billed_units=billed_units,
        model_info=ModelInfo(key=model, mode="rerank", input_cost_per_query=0.002, input_cost_per_token=0.00001),
    )

    assert query_only_cost[0] > 0
    assert both_prices_cost == query_only_cost


def test_deployment_without_a_price_ignores_another_model_registered_under_the_short_reranker_name(
    monkeypatch: pytest.MonkeyPatch,
):
    token_price: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b"][
        "input_cost_per_token"
    ]
    monkeypatch.setitem(
        litellm.model_cost,
        "qwen3-reranker-8b",
        {"input_cost_per_token": 9.0, "litellm_provider": "fireworks_ai", "mode": "rerank"},
    )

    cost: Final = FireworksAIRerankConfig().calculate_rerank_cost(
        model="fireworks/qwen3-reranker-8b",
        custom_llm_provider="fireworks_ai",
        billed_units={"search_units": 162},
        model_info=ModelInfo(mode="rerank"),
    )

    assert cost == (pytest.approx(162 * token_price), 0.0)


@pytest.mark.parametrize("model_info", [None, ModelInfo(mode="rerank", input_cost_per_query=0.001)])
def test_negative_token_count_from_the_upstream_returns_the_results_and_costs_nothing(model_info: ModelInfo | None):
    response: Final = _transform(
        {"data": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": -162, "prompt_tokens": -162}}
    )

    cost: Final = FireworksAIRerankConfig().calculate_rerank_cost(
        model="fireworks/qwen3-reranker-8b",
        custom_llm_provider="fireworks_ai",
        billed_units=response.meta["billed_units"],
        model_info=model_info,
    )

    assert response.results == [{"index": 0, "relevance_score": 0.5}]
    assert cost == (0.0, 0.0)


@pytest.mark.parametrize(
    "other_deployment_id",
    [
        "fireworks_ai/qwen3-reranker-8b",
        "fireworks_ai/fireworks/qwen3-reranker-8b",
        "fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b",
    ],
)
def test_deployment_without_a_price_ignores_another_deployment_whose_id_is_the_reranker_name(other_deployment_id: str):
    model: Final = "fireworks_ai/fireworks/qwen3-reranker-8b"
    token_price: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/qwen3-reranker-8b"][
        "input_cost_per_token"
    ]
    litellm.Router(
        model_list=[
            {"model_name": "reranker", "litellm_params": {"model": model}, "model_info": {"mode": "rerank"}},
            {
                "model_name": "other",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": other_deployment_id, "input_cost_per_token": 9.0},
            },
        ]
    )

    cost: Final = litellm.completion_cost(
        completion_response=_transform(_BILLED_RESPONSE), model=model, call_type="rerank"
    )

    assert cost == pytest.approx(162 * token_price)


def test_deployment_whose_own_id_is_the_reranker_name_is_billed_at_its_own_query_price():
    model: Final = "fireworks_ai/qwen3-reranker-8b"
    litellm.Router(
        model_list=[
            {
                "model_name": "reranker",
                "litellm_params": {"model": model},
                "model_info": {"id": model, "mode": "rerank", "input_cost_per_query": 0.0001},
            }
        ]
    )

    cost: Final = litellm.completion_cost(
        completion_response=_transform(_BILLED_RESPONSE), model=model, call_type="rerank"
    )

    assert cost == pytest.approx(162 * 0.0001)


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"


@pytest.mark.parametrize(
    ("payload", "error", "names"),
    [
        pytest.param({"object": "list", "model": _REPLY_TEXT}, ValueError, "'data' or 'results'", id="no-results"),
        pytest.param(
            {"data": [{"index": 0, "document": _REPLY_TEXT}]}, ValueError, "'relevance_score'", id="result-missing-score"
        ),
        pytest.param(
            {"data": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": _REPLY_TEXT}},
            ValidationError,
            "int_parsing",
            id="usage-not-a-number",
        ),
        pytest.param(
            {"id": [_REPLY_TEXT], "data": [{"index": 0, "relevance_score": 0.5}]},
            ValidationError,
            "string_type",
            id="id-not-a-string",
        ),
    ],
)
def test_transform_rerank_response_keeps_the_reply_out_of_the_error(
    payload: dict[str, object], error: type[Exception], names: str
):
    with pytest.raises(error) as exc_info:
        _transform(payload)

    assert names in str(exc_info.value)
    assert _REPLY_TEXT not in str(exc_info.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(exc_info.value))
