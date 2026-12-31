import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import BadGatewayError
from litellm.llms.textmine.common_utils import connection
from litellm.llms.textmine.embedding.transformation import TextMineEmbeddingConfig
from litellm.llms.textmine.rerank.transformation import TextMineRerankConfig
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
from litellm.types.rerank import RerankResponse
from litellm.types.utils import EmbeddingResponse

_EMBED: Final = "textmine/document-embed-v1"
_RERANK: Final = "textmine/document-rerank-v1"


def test_textmine_wildcard_lists_both_retrieval_models() -> None:
    expected: Final = frozenset((_EMBED, _RERANK))
    assert expected.issubset(litellm.model_list_set)
    assert expected.issubset(get_known_models_from_wildcard("textmine/*"))


@pytest.mark.parametrize("region", ["eu", "us"])
def test_embedding_routes_the_regional_key_and_bills_prompt_tokens(
    region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    key: Final = f"tdai_{region}_<API_KEY>"
    monkeypatch.setenv("TEXTMINE_DOCUMENT_KEY", key)
    with respx.mock() as transport:
        route: Final = transport.post(f"https://{region}.documents.textmine.com/v1/embeddings").respond(
            200,
            json={
                "model": _EMBED,
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.0, 1.0]}],
                "usage": {"prompt_tokens": 17, "total_tokens": 17},
            },
        )
        response: Final = litellm.embedding(
            model=_EMBED, input=["Renewal clause"], encoding_format="float", dimensions=768
        )
    request: Final = route.calls[0].request
    assert request.headers["authorization"] == f"Bearer {key}"
    assert json.loads(request.content) == {
        "model": _EMBED,
        "input": ["Renewal clause"],
        "encoding_format": "float",
        "dimensions": 768,
    }
    assert isinstance(response, EmbeddingResponse)
    assert response.model_dump()["data"] == [{"object": "embedding", "index": 0, "embedding": [0.0, 1.0]}]
    assert response.hidden_params["response_cost"] == pytest.approx(17 * 0.20 / 1_000_000)


@pytest.mark.parametrize("include", [True, False, None])
def test_rerank_preserves_indices_and_bills_one_search_even_when_text_is_requested(include: bool | None) -> None:
    with respx.mock() as transport:
        route: Final = transport.post("https://us.documents.textmine.com/v1/rerank").respond(
            200,
            json={
                "model": _RERANK,
                "id": "rank",
                "results": [{"index": 1, "relevance_score": 0.81}],
                "usage": {"search_units": 1},
            },
        )
        response: Final = litellm.rerank(
            model=_RERANK,
            query="Renewal?",
            documents=["Payment", {"text": "Renewal"}],
            top_n=1,
            return_documents=include,
            api_key="tdai_us_<API_KEY>",
        )
    assert json.loads(route.calls[0].request.content) == {
        "model": _RERANK,
        "query": "Renewal?",
        "documents": ["Payment", "Renewal"],
        "top_n": 1,
        **({} if include else {"return_documents": False}),
    }
    assert isinstance(response, RerankResponse)
    hit: Final = {"index": 1, "relevance_score": 0.81, **({"document": {"text": "Renewal"}} if include else {})}
    assert response.results == [hit]
    assert response.meta == {"billed_units": {"search_units": 1}}
    assert response.model_dump(by_alias=True)["usage"] == {"search_units": 1}
    assert response._hidden_params["response_cost"] == pytest.approx(0.20 / 1_000)


@pytest.mark.parametrize("base", ["https://us.documents.textmine.com/v1", "https://example.com/v1"])
def test_regional_credential_never_follows_a_base_override(base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXTMINE_DOCUMENT_KEY", "tdai_eu_<API_KEY>")
    assert connection(base, None) == (base, None)
    with pytest.raises(ValueError, match="same region"):
        connection(base, "tdai_eu_<API_KEY>")


def test_unknown_credentials_from_the_environment_cannot_target_a_private_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXTMINE_DOCUMENT_KEY", "<API_KEY>")
    assert connection("https://example.com/v1", None) == ("https://example.com/v1", None)


@pytest.mark.asyncio
async def test_explicit_us_credentials_override_the_default_eu_key_on_async_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXTMINE_DOCUMENT_KEY", "tdai_eu_<API_KEY>")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    base: Final = "https://us.documents.textmine.com/v1"
    key: Final = "tdai_us_<API_KEY>"
    with respx.mock() as transport:
        embed: Final = transport.post(f"{base}/embeddings").respond(
            200,
            json={
                "model": _EMBED,
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
                "usage": {"prompt_tokens": 11, "total_tokens": 11},
            },
        )
        rank: Final = transport.post(f"{base}/rerank").respond(
            200,
            json={
                "id": "rank",
                "results": [{"index": 0, "relevance_score": 0.91}],
                "usage": {"search_units": 1},
            },
        )
        await litellm.aembedding(model=_EMBED, input="Renewal", api_key=key, api_base=base)
        await litellm.arerank(model=_RERANK, documents=["Renewal"], query="Renewal?", api_key=key, api_base=base)
    assert embed.calls[0].request.headers["authorization"] == f"Bearer {key}"
    assert rank.calls[0].request.headers["authorization"] == f"Bearer {key}"


def test_rerank_rejects_arbitrary_document_metadata() -> None:
    with pytest.raises(ValueError, match="single text field"):
        TextMineRerankConfig().map_cohere_rerank_params(
            {}, _RERANK, False, "Payment?", [{"text": "Payment", "private": "Reference"}]
        )


def test_embedding_rejects_pre_tokenized_input() -> None:
    with pytest.raises(ValueError, match="strings"):
        TextMineEmbeddingConfig().transform_embedding_request(_EMBED, [[1, 2]], {}, {})


def _call(operation: str) -> None:
    if operation == "embeddings":
        litellm.embedding(model=_EMBED, input="Payment", api_key="tdai_eu_<API_KEY>", num_retries=0)
    else:
        litellm.rerank(
            model=_RERANK, query="Payment?", documents=["Payment"], api_key="tdai_eu_<API_KEY>", num_retries=0
        )


@pytest.mark.parametrize("operation", ["embeddings", "rerank"])
@pytest.mark.parametrize("status", [401, 429, 503])
def test_provider_errors_keep_the_http_status(operation: str, status: int) -> None:
    with respx.mock() as transport:
        route: Final = transport.post(f"https://eu.documents.textmine.com/v1/{operation}").respond(
            status, json={"error": {"code": "unavailable"}}
        )
        with pytest.raises(
            (litellm.AuthenticationError, litellm.RateLimitError, litellm.ServiceUnavailableError)
        ) as error:
            _call(operation)
    assert error.value.status_code == status
    assert route.call_count == 1


@pytest.mark.parametrize("index", [-1, 2])
def test_out_of_range_ranked_hit_cannot_reattach_a_document(index: int) -> None:
    with respx.mock() as transport:
        transport.post("https://eu.documents.textmine.com/v1/rerank").respond(
            200,
            json={"id": "rank", "results": [{"index": index, "relevance_score": 0.3}], "usage": {"search_units": 1}},
        )
        with pytest.raises(BadGatewayError) as error:
            litellm.rerank(
                model=_RERANK,
                query="Renewal?",
                documents=["Payment", "Renewal"],
                return_documents=True,
                api_key="tdai_eu_<API_KEY>",
                num_retries=0,
            )
    assert error.value.status_code == 502
