from __future__ import annotations

import json

import httpx
import pytest
import respx

import litellm
from litellm.types.rerank import RerankResponse
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-rerank-key"


def _cohere_rerank_payload(*, include_documents: bool = True) -> dict[str, object]:
    first: dict[str, object] = {"index": 1, "relevance_score": 0.96}
    second: dict[str, object] = {"index": 0, "relevance_score": 0.42}
    if include_documents:
        first["document"] = {"text": "Paris is the capital of France."}
        second["document"] = {"text": "Berlin is the capital of Germany."}
    return {
        "id": "rerank-test-1",
        "results": [first, second],
        "meta": {
            "api_version": {"version": "2"},
            "billed_units": {"search_units": 1},
        },
    }


def test_rerank_cohere_sync_with_str_documents_and_optional_params() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.cohere.com/v2/rerank").mock(
            return_value=httpx.Response(200, json=_cohere_rerank_payload())
        )

        response = litellm.rerank(
            model="cohere/rerank-v3.5",
            query="What is the capital of France?",
            documents=[
                "Berlin is the capital of Germany.",
                "Paris is the capital of France.",
            ],
            top_n=2,
            return_documents=True,
            max_tokens_per_doc=256,
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, RerankResponse)
    assert response.id == "rerank-test-1"
    assert len(response.results) == 2
    assert response.results[0]["index"] == 1
    assert response.results[0]["relevance_score"] == pytest.approx(0.96)

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body["model"] == "rerank-v3.5"
    assert body["query"] == "What is the capital of France?"
    assert body["top_n"] == 2
    assert body["max_tokens_per_doc"] == 256


@pytest.mark.asyncio
async def test_arerank_cohere_with_dict_documents_and_max_chunks_per_doc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    docs: list[str | dict[str, object]] = [
        {"title": "Germany", "body": "Berlin is the capital of Germany."},
        {"title": "France", "body": "Paris is the capital of France."},
    ]

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.cohere.com/v2/rerank").mock(
            return_value=httpx.Response(200, json=_cohere_rerank_payload(include_documents=False))
        )

        response = await litellm.arerank(
            model="cohere/rerank-english-v3.0",
            query="Capital of France",
            documents=docs,
            top_n=1,
            rank_fields=["title", "body"],
            return_documents=False,
            max_chunks_per_doc=4,
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, RerankResponse)
    assert response.results[0]["index"] == 1
    body = json.loads(route.calls[0].request.content)
    assert body["return_documents"] is False
    assert body["top_n"] == 1


def test_rerank_jina_ai_sync_and_async_route_and_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JINA_AI_API_KEY", TEST_API_KEY)
    payload = {
        "model": "jina-reranker-v2-base-multilingual",
        "usage": {"total_tokens": 30},
        "results": [
            {"index": 1, "relevance_score": 0.88, "document": {"text": "doc two"}},
            {"index": 0, "relevance_score": 0.21, "document": {"text": "doc one"}},
        ],
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.jina.ai/v1/rerank").mock(
            return_value=httpx.Response(200, json=payload)
        )

        response = litellm.rerank(
            model="jina_ai/jina-reranker-v2-base-multilingual",
            query="second document",
            documents=["doc one", "doc two"],
            top_n=2,
            return_documents=True,
        )

    assert isinstance(response, RerankResponse)
    assert response.results[0]["index"] == 1
    assert response.results[0]["relevance_score"] == pytest.approx(0.88)
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.asyncio
async def test_arerank_together_ai_parses_results(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    payload = {
        "id": "together-rerank-1",
        "model": "Salesforce/Llama-Rank-V1",
        "results": [
            {"index": 0, "relevance_score": 0.91, "document": {"text": "alpha"}},
        ],
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.together.ai/v1/rerank").mock(
            return_value=httpx.Response(200, json=payload)
        )

        response = await litellm.arerank(
            model="together_ai/Salesforce/Llama-Rank-V1",
            query="alpha",
            documents=["alpha", "beta"],
            top_n=1,
            return_documents=True,
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, RerankResponse)
    assert response.results[0]["index"] == 0
    assert response.results[0]["relevance_score"] == pytest.approx(0.91)
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


def test_rerank_bedrock_sync_signs_and_parses_results() -> None:
    payload = {
        "results": [
            {"index": 1, "relevanceScore": 0.95},
            {"index": 0, "relevanceScore": 0.15},
        ]
    }
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://bedrock-agent-runtime.us-west-2.amazonaws.com/rerank").mock(
            return_value=httpx.Response(200, json=payload)
        )

        response = litellm.rerank(
            model="bedrock/cohere.rerank-v3-5:0",
            query="capital of France",
            documents=["Berlin", "Paris"],
            top_n=2,
            aws_access_key_id="TESTACCESSKEYID",
            aws_secret_access_key="test-secret-access-value",
            aws_region_name="us-west-2",
        )

    assert isinstance(response, RerankResponse)
    assert response.results[0]["index"] == 1
    assert response.results[0]["relevance_score"] == pytest.approx(0.95)
    sent = route.calls[0].request
    assert "AWS4-HMAC-SHA256" in sent.headers["authorization"]
    body = json.loads(sent.content)
    assert body["queries"] == [{"textQuery": {"text": "capital of France"}, "type": "TEXT"}]


def test_rerank_hosted_vllm_and_infinity_and_azure_ai_sync() -> None:
    cohere_like = _cohere_rerank_payload()
    infinity_payload = {
        "results": [
            {"index": 1, "relevance_score": 0.96, "document": "b"},
            {"index": 0, "relevance_score": 0.42, "document": "a"},
        ],
        "usage": {"prompt_tokens": 10, "total_tokens": 10},
    }
    with respx.mock(assert_all_called=True) as mock:
        vllm_route = mock.post("https://vllm.example.test/rerank").mock(
            return_value=httpx.Response(200, json=cohere_like)
        )
        inf_route = mock.post("https://infinity.example.test/rerank").mock(
            return_value=httpx.Response(200, json=infinity_payload)
        )
        azure_route = mock.post("https://azure-ai.example.test/v1/rerank").mock(
            return_value=httpx.Response(200, json=cohere_like)
        )

        vllm_resp = litellm.rerank(
            model="hosted_vllm/BAAI/bge-reranker-v2-m3",
            query="q",
            documents=["a", "b"],
            api_base="https://vllm.example.test/rerank",
            api_key=TEST_API_KEY,
        )
        inf_resp = litellm.rerank(
            model="infinity/BAAI/bge-reranker-v2-m3",
            query="q",
            documents=["a", "b"],
            api_base="https://infinity.example.test",
            api_key=TEST_API_KEY,
        )
        azure_resp = litellm.rerank(
            model="azure_ai/cohere-rerank-v3-5",
            query="q",
            documents=["a", "b"],
            api_base="https://azure-ai.example.test",
            api_key=TEST_API_KEY,
        )

    assert isinstance(vllm_resp, RerankResponse)
    assert isinstance(inf_resp, RerankResponse)
    assert isinstance(azure_resp, RerankResponse)
    assert vllm_route.called
    assert inf_route.called
    assert azure_route.called


def test_rerank_missing_config_raises_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("INFINITY_API_BASE", raising=False)
    monkeypatch.delenv("JINA_AI_API_KEY", raising=False)
    monkeypatch.delenv("TOGETHERAI_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "togetherai_api_key", None)

    with pytest.raises(Exception, match="api_base"):
        litellm.rerank(
            model="hosted_vllm/BAAI/bge-reranker-v2-m3",
            query="q",
            documents=["a"],
            api_key=TEST_API_KEY,
        )

    with pytest.raises(Exception, match="api base"):
        litellm.rerank(
            model="infinity/BAAI/bge-reranker-v2-m3",
            query="q",
            documents=["a"],
            api_key=TEST_API_KEY,
        )

    with pytest.raises(Exception, match="Jina AI API key"):
        litellm.rerank(
            model="jina_ai/jina-reranker-v2-base-multilingual",
            query="q",
            documents=["a"],
        )

    with pytest.raises(Exception, match="TogetherAI API key"):
        litellm.rerank(
            model="together_ai/Salesforce/Llama-Rank-V1",
            query="q",
            documents=["a"],
        )


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
    ],
)
def test_rerank_maps_upstream_http_errors(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.cohere.com/v2/rerank").mock(
            return_value=httpx.Response(
                status_code,
                json={"message": f"cohere error {status_code}"},
            )
        )

        with pytest.raises(expected_exc):
            litellm.rerank(
                model="cohere/rerank-v3.5",
                query="q",
                documents=["a", "b"],
                api_key=TEST_API_KEY,
            )
