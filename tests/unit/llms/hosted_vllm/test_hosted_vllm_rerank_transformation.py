import json
import os
import sys
import traceback
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.unparseable_response import UnparseableReplyError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.hosted_vllm.rerank.transformation import HostedVLLMRerankConfig
from litellm.rerank_api.rerank_utils import get_optional_rerank_params
from litellm.types.rerank import (
    OptionalRerankParams,
    RerankBilledUnits,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)


class TestHostedVLLMRerankTransform:
    def setup_method(self):
        self.config = HostedVLLMRerankConfig()
        self.model = "hosted-vllm-model"

    def test_map_cohere_rerank_params_basic(self):
        params = self.config.map_cohere_rerank_params(
            non_default_params=None,
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
            top_n=2,
            rank_fields=["field1"],
            return_documents=True,
        )
        assert params["query"] == "test query"
        assert params["documents"] == ["doc1", "doc2"]
        assert params["top_n"] == 2
        assert params["rank_fields"] == ["field1"]
        assert params["return_documents"] is True

    def test_map_cohere_rerank_params_omits_instruction_when_absent(self):
        # Backward-compat: when no instruction is supplied, it must not appear
        # in the mapped params (and therefore not in the outgoing request body).
        params = self.config.map_cohere_rerank_params(
            non_default_params=None,
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
        )
        assert "instruction" not in params

    def test_map_cohere_rerank_params_passes_instruction_when_set(self):
        params = self.config.map_cohere_rerank_params(
            non_default_params=None,
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
            instruction="Rank by relevance to genomics",
        )
        assert params["instruction"] == "Rank by relevance to genomics"

    def test_transform_request_includes_instruction_when_set(self):
        body = self.config.transform_rerank_request(
            model=self.model,
            optional_rerank_params={
                "query": "test query",
                "documents": ["doc1", "doc2"],
                "instruction": "Rank by relevance to genomics",
            },
            headers={},
        )
        assert body["instruction"] == "Rank by relevance to genomics"

    def test_transform_request_omits_instruction_when_absent(self):
        # exclude_none must drop the field entirely so the body matches the
        # pre-existing (instruction-less) shape exactly.
        body = self.config.transform_rerank_request(
            model=self.model,
            optional_rerank_params={
                "query": "test query",
                "documents": ["doc1", "doc2"],
            },
            headers={},
        )
        assert "instruction" not in body

    def test_map_cohere_rerank_params_raises_on_max_chunks_per_doc(self):
        with pytest.raises(ValueError, match="Hosted VLLM does not support max_chunks_per_doc"):
            self.config.map_cohere_rerank_params(
                non_default_params=None,
                model=self.model,
                drop_params=False,
                query="test query",
                documents=["doc1"],
                max_chunks_per_doc=5,
            )

    def test_get_complete_url(self):
        base = "https://api.example.com"
        url = self.config.get_complete_url(base, self.model)
        assert url == "https://api.example.com/rerank"
        # Already ends with /rerank
        url2 = self.config.get_complete_url("https://api.example.com/rerank", self.model)
        assert url2 == "https://api.example.com/rerank"
        # Raises if api_base is None
        with pytest.raises(ValueError, match="api_base must be provided for Hosted VLLM rerank"):
            self.config.get_complete_url(None, self.model)

    def test_transform_response(self):
        response_dict = {
            "id": "abc123",
            "results": [
                {"index": 0, "relevance_score": 0.9, "document": {"text": "doc1 text"}},
                {"index": 1, "relevance_score": 0.7, "document": {"text": "doc2 text"}},
            ],
            "usage": {"total_tokens": 42},
        }
        result = self.config._transform_response(response_dict)
        assert result.id == "abc123"
        assert result.results is not None
        assert len(result.results) == 2
        assert result.results[0]["index"] == 0
        assert result.results[0]["relevance_score"] == 0.9
        assert result.results[0]["document"]["text"] == "doc1 text"
        assert result.meta["billed_units"]["total_tokens"] == 42
        assert result.meta["tokens"]["input_tokens"] == 42

    def test_transformed_response_charges_configured_price_per_query(self) -> None:
        price_per_query: Final = 0.002
        response: Final = self.config._transform_response(
            {"results": [{"index": 0, "relevance_score": 0.9}], "usage": {"total_tokens": 42}}
        )

        prompt_cost, completion_cost = self.config.calculate_rerank_cost(
            model=self.model,
            billed_units=response.meta["billed_units"],
            model_info={"input_cost_per_query": price_per_query},
        )

        assert prompt_cost == pytest.approx(price_per_query)
        assert completion_cost == 0.0

    @pytest.mark.parametrize("total_tokens", [42, 1000])
    @pytest.mark.parametrize("price_per_query", [None, 0.002])
    def test_transformed_response_uses_token_price_when_configured(
        self, total_tokens: int, price_per_query: float | None
    ) -> None:
        price_per_token: Final = 0.00005
        response: Final = self.config._transform_response(
            {"results": [{"index": 0, "relevance_score": 0.9}], "usage": {"total_tokens": total_tokens}}
        )

        prompt_cost, completion_cost = self.config.calculate_rerank_cost(
            model=self.model,
            billed_units=response.meta["billed_units"],
            model_info={"input_cost_per_token": price_per_token, "input_cost_per_query": price_per_query},
        )

        assert prompt_cost == pytest.approx(price_per_token * total_tokens)
        assert completion_cost == 0.0

    @pytest.mark.parametrize("price_per_token", [None, 0.0])
    @pytest.mark.parametrize(("price_per_query", "expected_cost"), [(None, 0.0), (0.0, 0.0), (0.002, 0.002)])
    def test_transformed_response_falls_back_to_query_price_without_a_token_price(
        self, price_per_token: float | None, price_per_query: float | None, expected_cost: float
    ) -> None:
        response: Final = self.config._transform_response(
            {"results": [{"index": 0, "relevance_score": 0.9}], "usage": {"total_tokens": 42}}
        )

        prompt_cost, completion_cost = self.config.calculate_rerank_cost(
            model=self.model,
            billed_units=response.meta["billed_units"],
            model_info={"input_cost_per_token": price_per_token, "input_cost_per_query": price_per_query},
        )

        assert prompt_cost == pytest.approx(expected_cost)
        assert completion_cost == 0.0

    @pytest.mark.parametrize("usage", [{}, {"usage": {"total_tokens": 0}}])
    def test_transformed_response_without_a_token_count_bills_the_query_price(
        self, usage: dict[str, dict[str, int]]
    ) -> None:
        response: Final = self.config._transform_response({"results": [{"index": 0, "relevance_score": 0.9}], **usage})

        assert self.config.calculate_rerank_cost(
            model=self.model,
            billed_units=response.meta["billed_units"],
            model_info={"input_cost_per_token": 0.00005, "input_cost_per_query": 0.002},
        ) == (0.002, 0.0)

    @pytest.mark.parametrize("billed_units", [RerankBilledUnits(search_units=1), None])
    def test_token_price_costs_nothing_without_a_token_count(self, billed_units: RerankBilledUnits | None) -> None:
        assert self.config.calculate_rerank_cost(
            model=self.model,
            billed_units=billed_units,
            model_info={"input_cost_per_token": 0.00005},
        ) == (0.0, 0.0)

    def test_transform_response_missing_results(self):
        response_dict = {"id": "abc123", "usage": {"total_tokens": 10}}
        with pytest.raises(ValueError, match=r"^No results found in the response$"):
            self.config._transform_response(response_dict)

    def test_transform_response_missing_required_fields(self):
        response_dict = {
            "id": "abc123",
            "results": [{"relevance_score": 0.5}],
            "usage": {"total_tokens": 10},
        }
        with pytest.raises(ValueError, match=r"^Missing required fields"):
            self.config._transform_response(response_dict)


@pytest.mark.parametrize(
    "meta",
    [
        {
            "api_version": {"version": "2"},
            "tokens": {"input_tokens": 7, "output_tokens": 3},
            "billed_units": {"total_tokens": 12},
        },
        {"tokens": {"input_tokens": 0}, "billed_units": {"input_tokens": 0, "output_tokens": 0}},
        {"tokens": None, "billed_units": None},
        {},
    ],
)
@pytest.mark.parametrize("legacy_usage", [{}, {"usage": {"total_tokens": 99}}])
def test_hosted_vllm_rerank_preserves_native_metadata_over_legacy_usage(
    meta: dict[str, object], legacy_usage: dict[str, object]
) -> None:
    response: Final = HostedVLLMRerankConfig()._transform_response(
        {"id": "rerank-native", "results": [{"index": 0, "relevance_score": 0.9}], "meta": meta, **legacy_usage}
    )
    assert response.meta == meta
    assert response.model_dump() == {
        "id": "rerank-native",
        "results": [{"index": 0, "relevance_score": 0.9}],
        "meta": meta,
    }


def test_hosted_vllm_rerank_null_metadata_uses_legacy_usage() -> None:
    response: Final = HostedVLLMRerankConfig()._transform_response(
        {"results": [], "meta": None, "usage": {"total_tokens": 42}}
    )
    assert response.meta == {"billed_units": {"search_units": 1, "total_tokens": 42}, "tokens": {"input_tokens": 42}}


class TestGetOptionalRerankParamsInstruction:
    """`instruction` is threaded through get_optional_rerank_params only when set."""

    def setup_method(self):
        self.config = HostedVLLMRerankConfig()
        self.model = "hosted-vllm-model"

    def test_instruction_threaded_when_set(self):
        params = get_optional_rerank_params(
            rerank_provider_config=self.config,
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
            instruction="Rank by relevance to genomics",
        )
        assert params["instruction"] == "Rank by relevance to genomics"

    def test_instruction_absent_when_not_set(self):
        params = get_optional_rerank_params(
            rerank_provider_config=self.config,
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
        )
        assert "instruction" not in params


class TestHostedVLLMRerankTruncationParams:
    def setup_method(self):
        self.config = HostedVLLMRerankConfig()
        self.model = "hosted-vllm-model"

    def test_map_cohere_rerank_params_forwards_vllm_truncation_params(self):
        params: Final = self.config.map_cohere_rerank_params(
            non_default_params={
                "truncate_prompt_tokens": 512,
                "truncation_side": "left",
                "max_tokens_per_query": 64,
                "metadata": {"user_api_key": "sk-test"},
            },
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
            max_tokens_per_doc=128,
        )
        assert params["truncate_prompt_tokens"] == 512
        assert params["truncation_side"] == "left"
        assert params["max_tokens_per_query"] == 64
        assert params["max_tokens_per_doc"] == 128
        assert "metadata" not in params

    @pytest.mark.parametrize(
        "bad_params",
        [{"truncation_side": "middle"}, {"truncate_prompt_tokens": "lots"}, {"max_tokens_per_query": -1.5}],
    )
    def test_map_cohere_rerank_params_rejects_invalid_truncation_params_as_400(self, bad_params: dict[str, object]):
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            self.config.map_cohere_rerank_params(
                non_default_params=dict(bad_params),
                model=self.model,
                drop_params=False,
                query="test query",
                documents=["doc1", "doc2"],
            )
        assert raised.value.status_code == 400
        assert next(iter(bad_params)) in str(raised.value)

    def test_map_cohere_rerank_params_omits_truncation_params_when_absent(self):
        params: Final = self.config.map_cohere_rerank_params(
            non_default_params={"metadata": {"user_api_key": "sk-test"}},
            model=self.model,
            drop_params=False,
            query="test query",
            documents=["doc1", "doc2"],
        )
        body: Final = self.config.transform_rerank_request(model=self.model, optional_rerank_params=params, headers={})
        truncation_keys: Final = {
            "truncate_prompt_tokens",
            "truncation_side",
            "max_tokens_per_query",
            "max_tokens_per_doc",
        }
        assert not truncation_keys & body.keys()
        assert body == {
            "model": self.model,
            "query": "test query",
            "documents": ["doc1", "doc2"],
            "return_documents": True,
        }

    def test_transform_request_forwards_truncation_params(self):
        body: Final = self.config.transform_rerank_request(
            model=self.model,
            optional_rerank_params={
                "query": "test query",
                "documents": ["doc1", "doc2"],
                "truncate_prompt_tokens": 512,
                "truncation_side": "left",
                "max_tokens_per_query": 64,
                "max_tokens_per_doc": 128,
            },
            headers={},
        )
        assert body["truncate_prompt_tokens"] == 512
        assert body["truncation_side"] == "left"
        assert body["max_tokens_per_query"] == 64
        assert body["max_tokens_per_doc"] == 128

    def test_transform_request_omits_truncation_params_when_absent(self):
        body: Final = self.config.transform_rerank_request(
            model=self.model,
            optional_rerank_params={"query": "test query", "documents": ["doc1", "doc2"]},
            headers={},
        )
        assert "truncate_prompt_tokens" not in body
        assert "truncation_side" not in body
        assert "max_tokens_per_query" not in body
        assert "max_tokens_per_doc" not in body

    def test_rerank_sends_truncate_prompt_tokens_to_vllm(self):
        client: Final = HTTPHandler()
        mock_response: Final = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "score-1",
            "results": [{"index": 0, "relevance_score": 0.5}],
            "usage": {"total_tokens": 512},
        }
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            litellm.rerank(
                model="hosted_vllm/BAAI/bge-reranker-base",
                api_base="http://vllm.local:8000",
                query="List all the unique case ids",
                documents=["a document longer than the reranker context window"],
                truncate_prompt_tokens=512,
                truncation_side="left",
                client=client,
            )
        sent_body: Final = json.loads(mock_post.call_args.kwargs["data"])
        assert mock_post.call_args.kwargs["url"] == "http://vllm.local:8000/rerank"
        assert sent_body["truncate_prompt_tokens"] == 512
        assert sent_body["truncation_side"] == "left"


def test_hosted_vllm_rerank_unparseable_reply_stays_out_of_the_error() -> None:
    reply_text: Final = "CANARY-REPLY-TEXT"
    raw_response: Final = httpx.Response(
        200,
        content=f'{{"results": [{{"index": 0, "document": {{"text": "{reply_text}'.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid/rerank"),
    )
    logging_obj: Final = Logging(
        model="hosted-vllm-model",
        messages=[],
        stream=False,
        call_type="rerank",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="hosted-vllm-rerank-transform",
        function_id="hosted-vllm-rerank-transform",
    )

    with pytest.raises(UnparseableReplyError, match="200 response could not be parsed") as raised:
        HostedVLLMRerankConfig().transform_rerank_response(
            model="hosted-vllm-model",
            raw_response=raw_response,
            model_response=RerankResponse(),
            logging_obj=logging_obj,
        )

    assert reply_text not in str(raised.value)
    assert reply_text not in "".join(traceback.format_exception(raised.value))


def test_hosted_vllm_rerank_reply_cut_at_429_bytes_is_not_reported_as_a_rate_limit() -> None:
    reply_start: Final = b'{"id": "score-1", "results": [{"index": 0, "relevance_score": 0.5, "document": {"text": "'
    cut_reply: Final = reply_start + b"x" * (429 - len(reply_start))
    client: Final = HTTPHandler()
    reply: Final = httpx.Response(
        200,
        content=cut_reply,
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "http://vllm.local:8000/rerank"),
    )

    with patch.object(client, "post", return_value=reply), pytest.raises(litellm.APIConnectionError) as raised:
        litellm.rerank(
            model="hosted_vllm/BAAI/bge-reranker-base",
            api_base="http://vllm.local:8000",
            query="List all the unique case ids",
            documents=["a document"],
            client=client,
        )

    assert "429 bytes" in str(raised.value)
    assert not isinstance(raised.value, litellm.RateLimitError)
    assert raised.value.status_code != 429


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"id": "abc123", "note": "CANARY-REPLY-TEXT"}, r"^No results found in the response$"),
        (
            {"results": [{"index": 0, "document": {"text": "CANARY-REPLY-TEXT"}}]},
            r"^Missing required fields \(index, relevance_score\) in a rerank result$",
        ),
    ],
    ids=["no_results", "result_missing_fields"],
)
def test_hosted_vllm_rerank_reply_missing_fields_stays_out_of_the_error(body: dict[str, object], message: str) -> None:
    raw_response: Final = httpx.Response(
        200,
        json=body,
        request=httpx.Request("POST", "https://example.invalid/rerank"),
    )
    logging_obj: Final = Logging(
        model="hosted-vllm-model",
        messages=[],
        stream=False,
        call_type="rerank",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="hosted-vllm-rerank-transform",
        function_id="hosted-vllm-rerank-transform",
    )

    with pytest.raises(ValueError, match=message) as raised:
        HostedVLLMRerankConfig().transform_rerank_response(
            model="hosted-vllm-model",
            raw_response=raw_response,
            model_response=RerankResponse(),
            logging_obj=logging_obj,
        )

    assert "CANARY-REPLY-TEXT" not in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(raised.value))


def _cut_rerank_reply() -> httpx.Response:
    return httpx.Response(
        200,
        content=b'{"id": "score-1", "results": [{"index": 0, "relevance_score": 0.5, "document": {"text": "abc',
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "http://vllm.local:8000/rerank"),
    )


@pytest.mark.asyncio
async def test_hosted_vllm_rerank_unparseable_reply_does_not_cool_down_the_deployment() -> None:
    client: Final = AsyncHTTPHandler()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "reranker",
                "litellm_params": {"model": f"hosted_vllm/{name}", "api_base": "http://vllm.local:8000"},
            }
            for name in ("first", "second")
        ],
        num_retries=0,
        allowed_fails=0,
    )

    async def rerank_once() -> str:
        try:
            await router.arerank(model="reranker", query="q", documents=["d"], client=client)
        except Exception as error:
            return type(error).__name__
        return "no error"

    with patch.object(client, "post", AsyncMock(side_effect=lambda *args, **kwargs: _cut_rerank_reply())):
        outcomes: Final = [await rerank_once() for _ in range(6)]

    assert outcomes == ["APIConnectionError"] * 6


@pytest.mark.parametrize(
    ("error", "expected_class"),
    [
        (
            {"message": "Rate limit reached for requests", "type": "requests", "code": "rate_limit_exceeded"},
            litellm.RateLimitError,
        ),
        (
            {
                "message": "This model's maximum context length is 8192 tokens. However, you requested 9000 tokens.",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            },
            litellm.ContextWindowExceededError,
        ),
    ],
    ids=["rate_limit", "context_window"],
)
def test_hosted_vllm_rerank_error_object_in_a_200_reply_keeps_its_error_class(
    error: dict[str, str], expected_class: type[Exception]
) -> None:
    client: Final = HTTPHandler()
    reply: Final = httpx.Response(
        200, json={"error": error}, request=httpx.Request("POST", "http://vllm.local:8000/rerank")
    )

    with patch.object(client, "post", return_value=reply), pytest.raises(expected_class) as raised:
        litellm.rerank(
            model="hosted_vllm/BAAI/bge-reranker-base",
            api_base="http://vllm.local:8000",
            query="q",
            documents=["d"],
            client=client,
        )

    assert error["message"] in str(raised.value)
