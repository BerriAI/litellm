"""
Unit tests for DashScope rerank transformation.
"""

import json
import traceback
from datetime import datetime, timezone
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.dashscope.common_utils import DashScopeError
from litellm.llms.dashscope.rerank.transformation import (
    DEFAULT_RERANK_URL,
    DashScopeRerankConfig,
)
from litellm.types.rerank import RerankResponse


class TestDashScopeRerankURL:
    def setup_method(self):
        self.config = DashScopeRerankConfig()

    def test_default_url(self):
        url = self.config.get_complete_url(api_base=None, model="qwen3-rerank")
        assert url == DEFAULT_RERANK_URL

    def test_domain_root_remaps_to_rerank_route(self):
        url: Final = self.config.get_complete_url(
            api_base="https://llm-abc123.cn-beijing.maas.aliyuncs.com",
            model="qwen3-rerank",
        )
        assert url == "https://llm-abc123.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks"

    def test_explicit_rerank_url_wins_over_the_rerank_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("DASHSCOPE_API_BASE_RERANK", DEFAULT_RERANK_URL)
        explicit_url: Final = "https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks"

        url: Final = self.config.get_complete_url(api_base=explicit_url, model="qwen3-rerank")

        assert url == explicit_url

    def test_chat_shaped_base_remaps_to_rerank_route(self):
        url = self.config.get_complete_url(
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model="qwen3-rerank",
        )
        assert url == "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"

    def test_intl_chat_shaped_base_remaps_to_intl_rerank_route(self):
        url = self.config.get_complete_url(
            api_base="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            model="qwen3-rerank",
        )
        assert url == "https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks"

    def test_chat_shaped_base_with_trailing_slash_remaps(self):
        url = self.config.get_complete_url(
            api_base="https://dashscope-intl.aliyuncs.com/compatible-mode/v1/",
            model="qwen3-rerank",
        )
        assert url == "https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks"

    def test_rerank_env_var_wins_over_chat_shaped_base(self, monkeypatch):
        monkeypatch.setenv("DASHSCOPE_API_BASE_RERANK", "https://rerank.example.com/v1/reranks")
        url = self.config.get_complete_url(
            api_base="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            model="qwen3-rerank",
        )
        assert url == "https://rerank.example.com/v1/reranks"

    def test_non_aliyun_chat_path_base_not_remapped(self):
        url = self.config.get_complete_url(
            api_base="https://gateway.example.com/compatible-mode/v1",
            model="qwen3-rerank",
        )
        assert url == "https://gateway.example.com/compatible-mode/v1/reranks"

    def test_already_complete_url_passthrough(self):
        full = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
        assert self.config.get_complete_url(api_base=full, model="qwen3-rerank") == full

    def test_trailing_slash_stripped(self):
        full = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks/"
        assert self.config.get_complete_url(api_base=full, model="qwen3-rerank") == full.rstrip("/")

    def test_custom_v1_base_appends_reranks(self):
        url = self.config.get_complete_url(api_base="https://my-proxy.example.com/v1", model="qwen3-rerank")
        assert url == "https://my-proxy.example.com/v1/reranks"


class TestDashScopeRerankRequest:
    def setup_method(self):
        self.config = DashScopeRerankConfig()

    def test_validate_environment_with_explicit_key(self):
        headers = self.config.validate_environment(headers={}, model="qwen3-rerank", api_key="sk-test")
        assert headers["Authorization"] == "Bearer sk-test"
        assert headers["content-type"] == "application/json"

    def test_validate_environment_missing_key(self, monkeypatch):
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
            self.config.validate_environment(headers={}, model="qwen3-rerank", api_key=None)

    def test_validate_environment_falls_back_to_env(self, monkeypatch):
        monkeypatch.setenv("DASHSCOPE_API_KEY", "env-key")
        headers = self.config.validate_environment(headers={}, model="qwen3-rerank", api_key=None)
        assert headers["Authorization"] == "Bearer env-key"

    def test_supported_params(self):
        assert self.config.get_supported_cohere_rerank_params("qwen3-rerank") == [
            "query",
            "documents",
            "top_n",
            "return_documents",
        ]

    def test_map_params_drops_unsupported(self):
        # qwen3-rerank accepts query/documents/top_n/return_documents.
        # rank_fields and max_*_per_doc are silently dropped.
        params = self.config.map_cohere_rerank_params(
            non_default_params={},
            model="qwen3-rerank",
            drop_params=False,
            query="什么是文本排序模型",
            documents=["d1", "d2"],
            top_n=2,
            rank_fields=["title"],
            return_documents=True,
            max_chunks_per_doc=5,
            max_tokens_per_doc=100,
        )
        assert params == {
            "query": "什么是文本排序模型",
            "documents": ["d1", "d2"],
            "top_n": 2,
            "return_documents": True,
        }

    def test_transform_request_full(self):
        body = self.config.transform_rerank_request(
            model="qwen3-rerank",
            optional_rerank_params={
                "query": "如何制作美味的苹果派?",
                "documents": ["a", "b"],
                "top_n": 5,
                "return_documents": True,
            },
            headers={},
        )
        assert body == {
            "model": "qwen3-rerank",
            "query": "如何制作美味的苹果派?",
            "documents": ["a", "b"],
            "top_n": 5,
            "return_documents": True,
        }

    def test_transform_request_omits_unset_optional(self):
        body = self.config.transform_rerank_request(
            model="qwen3-rerank",
            optional_rerank_params={"query": "q", "documents": ["a"]},
            headers={},
        )
        assert "top_n" not in body
        assert "return_documents" not in body

    def test_transform_request_requires_query(self):
        with pytest.raises(ValueError, match="query"):
            self.config.transform_rerank_request(
                model="qwen3-rerank",
                optional_rerank_params={"documents": ["a"]},
                headers={},
            )

    def test_transform_request_requires_documents(self):
        with pytest.raises(ValueError, match="documents"):
            self.config.transform_rerank_request(
                model="qwen3-rerank",
                optional_rerank_params={"query": "q"},
                headers={},
            )


class TestDashScopeRerankResponse:
    def setup_method(self):
        self.config = DashScopeRerankConfig()
        self.logging = MagicMock()

    def _resp(self, body, status_code=200):
        return httpx.Response(
            status_code=status_code,
            content=json.dumps(body).encode(),
            request=httpx.Request("POST", "https://example.com"),
        )

    def test_success_response(self):
        body = {
            "object": "list",
            "results": [
                {"index": 0, "relevance_score": 0.93},
                {"index": 2, "relevance_score": 0.34},
            ],
            "model": "qwen3-rerank",
            "id": "85ba5752",
            "usage": {"total_tokens": 79},
        }
        out = self.config.transform_rerank_response(
            model="qwen3-rerank",
            raw_response=self._resp(body),
            model_response=RerankResponse(),
            logging_obj=self.logging,
            api_key="sk",
            request_data={"query": "q"},
        )
        assert out.id == "85ba5752"
        assert out.results == [
            {"index": 0, "relevance_score": 0.93},
            {"index": 2, "relevance_score": 0.34},
        ]
        assert out.meta == {
            "billed_units": {"total_tokens": 79},
            "tokens": {"input_tokens": 79},
        }

    def test_response_with_return_documents_real_payload(self):
        # Verbatim sample from a real qwen3-rerank call with return_documents=true.
        body = {
            "object": "list",
            "results": [
                {
                    "document": {"text": "苹果派的制作步骤包括准备面团、切苹果、调制馅料、组装和烘烤。"},
                    "index": 1,
                    "relevance_score": 0.8304247466067356,
                },
                {
                    "document": {"text": "制作苹果派时，预先煮软苹果可以缩短烘烤时间。"},
                    "index": 3,
                    "relevance_score": 0.7142660211908354,
                },
            ],
            "model": "qwen3-rerank",
            "id": "e191b077-97c4-9929-b121-c2fbd2c7b0af",
            "usage": {"total_tokens": 192},
        }
        out = self.config.transform_rerank_response(
            model="qwen3-rerank",
            raw_response=self._resp(body),
            model_response=RerankResponse(),
            logging_obj=self.logging,
            request_data={"query": "如何制作美味的苹果派?"},
        )
        assert out.id == "e191b077-97c4-9929-b121-c2fbd2c7b0af"
        assert out.results == [
            {
                "index": 1,
                "relevance_score": 0.8304247466067356,
                "document": {"text": "苹果派的制作步骤包括准备面团、切苹果、调制馅料、组装和烘烤。"},
            },
            {
                "index": 3,
                "relevance_score": 0.7142660211908354,
                "document": {"text": "制作苹果派时，预先煮软苹果可以缩短烘烤时间。"},
            },
        ]
        assert out.meta == {
            "billed_units": {"total_tokens": 192},
            "tokens": {"input_tokens": 192},
        }

    def test_response_string_document_normalized(self):
        # Defensive path: if a future API revision returns a bare string,
        # normalize to {"text": ...} so downstream code stays consistent.
        body = {
            "results": [{"index": 0, "relevance_score": 0.9, "document": "hello"}],
            "model": "qwen3-rerank",
            "usage": {"total_tokens": 5},
        }
        out = self.config.transform_rerank_response(
            model="qwen3-rerank",
            raw_response=self._resp(body),
            model_response=RerankResponse(),
            logging_obj=self.logging,
        )
        assert out.results[0]["document"] == {"text": "hello"}

    def test_missing_id_generates_uuid(self):
        body = {"results": [{"index": 0, "relevance_score": 0.5}], "usage": {}}
        out = self.config.transform_rerank_response(
            model="qwen3-rerank",
            raw_response=self._resp(body),
            model_response=RerankResponse(),
            logging_obj=self.logging,
        )
        assert out.id is not None and len(out.id) > 0

    def test_error_envelope_raises(self):
        body = {
            "code": "InvalidApiKey",
            "message": "Invalid API-key provided.",
            "request_id": "fb53",
        }
        with pytest.raises(DashScopeError) as exc_info:
            self.config.transform_rerank_response(
                model="qwen3-rerank",
                raw_response=self._resp(body, status_code=401),
                model_response=RerankResponse(),
                logging_obj=self.logging,
            )
        assert "Invalid API-key provided." in str(exc_info.value)

    def test_non_json_response_raises(self):
        bad = httpx.Response(
            status_code=500,
            content=b"<html>bad gateway</html>",
            request=httpx.Request("POST", "https://example.com"),
        )
        with pytest.raises(DashScopeError):
            self.config.transform_rerank_response(
                model="qwen3-rerank",
                raw_response=bad,
                model_response=RerankResponse(),
                logging_obj=self.logging,
            )

    def test_truncated_success_body_raises_without_echoing_the_reply(self):
        truncated: Final = httpx.Response(
            status_code=200,
            content=b'{"output": {"results": [{"document": {"text": "CANARY-REPLY-TEXT',
            headers={"content-type": "application/json"},
            request=httpx.Request("POST", "https://example.invalid"),
        )
        logging_obj: Final = Logging(
            model="qwen3-rerank",
            messages=[],
            stream=False,
            call_type="rerank",
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="rerank-unparseable",
            function_id="rerank-unparseable",
        )

        with pytest.raises(DashScopeError) as raised:
            self.config.transform_rerank_response(
                model="qwen3-rerank",
                raw_response=truncated,
                model_response=RerankResponse(),
                logging_obj=logging_obj,
            )

        assert raised.value.status_code == 200
        assert "200 response could not be parsed" in str(raised.value)
        assert "CANARY-REPLY-TEXT" not in str(raised.value)
        assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(raised.value))

    def test_get_error_class(self):
        err = self.config.get_error_class(error_message="boom", status_code=500, headers={})
        assert isinstance(err, DashScopeError)
        assert err.status_code == 500


class TestProviderConfigManagerDispatch:
    def test_dashscope_returns_rerank_config(self):
        import litellm
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_rerank_config(
            model="qwen3-rerank",
            provider=litellm.LlmProviders.DASHSCOPE,
            api_base=None,
            present_version_params=[],
        )
        assert isinstance(cfg, DashScopeRerankConfig)


def _transform(payload: object, status_code: int = 200) -> RerankResponse:
    return DashScopeRerankConfig().transform_rerank_response(
        model="qwen3-rerank",
        raw_response=httpx.Response(status_code, json=payload),
        model_response=RerankResponse(),
        logging_obj=MagicMock(),
    )


@pytest.mark.parametrize(
    ("usage", "expected_total_tokens"),
    [
        ({"total_tokens": 79}, 79),
        ({}, None),
        (None, None),
    ],
)
def test_transform_rerank_response_reads_total_tokens_from_usage(usage: object, expected_total_tokens: int | None):
    response = _transform({"id": "rerank-1", "results": [{"index": 0, "relevance_score": 0.5}], "usage": usage})

    assert response.meta == {
        "billed_units": {"total_tokens": expected_total_tokens},
        "tokens": {"input_tokens": expected_total_tokens},
    }


@pytest.mark.parametrize("call_type", ["rerank", "arerank"])
@pytest.mark.parametrize(
    ("token_rate", "usage", "expected_cost"),
    [
        (0.000002, {"prompt_tokens": 79, "total_tokens": 79}, 0.000158),
        (0.0, {"prompt_tokens": 79, "total_tokens": 79}, 0.0),
        (0.000002, {}, 0.0),
        (0.000002, {"total_tokens": -1}, 0.0),
    ],
    ids=["deployment-rate", "free-deployment", "missing-usage", "negative-usage"],
)
def test_dashscope_rerank_bills_reported_tokens_at_the_deployment_rate(
    call_type: str, token_rate: float, usage: dict[str, int], expected_cost: float
) -> None:
    model: Final = "dashscope/qwen3.7-text-rerank"
    litellm.register_model({model: {"mode": "rerank", "litellm_provider": "dashscope", "input_cost_per_token": 0.001}})
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "dashscope-rerank-pricing-test",
                "litellm_params": {"model": model, "input_cost_per_token": token_rate},
                "model_info": {"mode": "rerank"},
            }
        ]
    )
    response: Final = _transform({"id": "rerank-1", "results": [{"index": 0, "relevance_score": 0.9}], "usage": usage})

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="dashscope",
        call_type=call_type,
        custom_pricing=True,
        router_model_id=router.registry().all()[0]["model_info"]["id"],
    )

    assert cost == pytest.approx(expected_cost)


def test_transform_rerank_response_keeps_provider_id_and_drops_unknown_result_fields():
    response = _transform(
        {
            "id": "rerank-1",
            "results": [{"index": 2, "relevance_score": 0.25, "document": {"text": "doc", "extra": 1}, "extra": 2}],
        }
    )

    assert response.id == "rerank-1"
    assert response.results == [{"index": 2, "relevance_score": 0.25, "document": {"text": "doc"}}]


def test_transform_rerank_response_empty_results_list_yields_no_results():
    assert _transform({"id": "rerank-1", "results": []}).results == []


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        {"results": 7},
        {"results": ["not an object"]},
        {"results": [{"index": 0, "relevance_score": 0.5}], "usage": "seventy nine"},
        {"results": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": 1.5}},
        {"results": [{"index": 0, "relevance_score": 0.5}], "id": 7},
    ],
)
def test_transform_rerank_response_rejects_malformed_payloads(payload: object):
    with pytest.raises(ValidationError):
        _transform(payload)


def test_transform_rerank_response_result_without_index_raises_key_error():
    with pytest.raises(KeyError, match="index"):
        _transform({"results": [{"relevance_score": 0.5}]})


def test_transform_rerank_response_error_envelope_raises_with_the_provider_status_and_message():
    with pytest.raises(DashScopeError) as exc_info:
        _transform({"code": "Throttling", "message": "slow down"}, status_code=429)

    assert exc_info.value.status_code == 429
    assert exc_info.value.message == "slow down"


def test_transform_rerank_response_without_results_raises_dashscope_error_naming_the_missing_field():
    with pytest.raises(DashScopeError) as exc_info:
        _transform({"id": "rerank-1"}, status_code=502)

    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "No results in DashScope rerank response, it has no 'results' field"


def test_transform_rerank_response_shape_errors_do_not_echo_the_payload():
    with pytest.raises(ValidationError) as exc_info:
        _transform({"results": [["leaked document text"]]})

    assert "leaked document text" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("provider", "rerank_env"),
    [
        ("dashscope", "DASHSCOPE_API_BASE_RERANK"),
        ("qwencloud", "QWENCLOUD_API_BASE_RERANK"),
        ("qwen_ai_platform", "QWEN_AI_PLATFORM_API_BASE_RERANK"),
    ],
)
@pytest.mark.parametrize(
    "api_base",
    [
        "https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks",
        "https://dashscope-intl.aliyuncs.com/compatible-api/v1",
        "https://dashscope-intl.aliyuncs.com",
        "https://dashscope-intl.aliyuncs.com/api/v1",
    ],
)
def test_rerank_sends_an_explicit_base_over_the_rerank_env(
    monkeypatch: pytest.MonkeyPatch, provider: str, rerank_env: str, api_base: str
):
    monkeypatch.setenv("DASHSCOPE_API_BASE", "https://dashscope-intl.aliyuncs.com")
    monkeypatch.setenv(rerank_env, DEFAULT_RERANK_URL)

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post("https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks").respond(
            200, json={"id": "r1", "results": [{"index": 0, "relevance_score": 0.9}], "usage": {"total_tokens": 5}}
        )
        response: Final = litellm.rerank(
            model=f"{provider}/qwen3-rerank", query="q", documents=["a"], api_base=api_base, api_key="sk-test"
        )

    assert response.results == [{"index": 0, "relevance_score": 0.9}]


@pytest.mark.parametrize(
    ("payload", "error", "names"),
    [
        pytest.param({"request_id": "CANARY-REPLY-TEXT"}, DashScopeError, "'results'", id="no-results"),
        pytest.param(
            {"results": [], "usage": {"total_tokens": "CANARY-REPLY-TEXT"}},
            ValidationError,
            "int_parsing",
            id="usage-not-a-number",
        ),
        pytest.param({"id": ["CANARY-REPLY-TEXT"], "results": []}, ValidationError, "string_type", id="id-not-a-string"),
    ],
)
def test_transform_rerank_response_keeps_the_reply_out_of_the_error(
    payload: dict[str, object], error: type[Exception], names: str
):
    with pytest.raises(error) as exc_info:
        _transform(payload)

    assert names in str(exc_info.value)
    assert "CANARY-REPLY-TEXT" not in str(exc_info.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(exc_info.value))
