import json
from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.mongodb.vector_stores.transformation import MongoDBVectorStoreConfig
from litellm.types.utils import EmbeddingResponse
from litellm.types.vector_stores import VectorStoreSearchOptionalRequestParams, VectorStoreSearchResponse

BASE_PARAMS: Final = {
    "api_base": "https://sidecar.example/prefix",
    "api_key": "test-sidecar-key",
    "litellm_embedding_model": "embedding-alias",
    "mongodb_database": "policies",
    "mongodb_collection": "documents",
}
RESULT: Final = {
    "object": "vector_store.search_results.page",
    "search_query": "travel policy",
    "data": [
        {"score": 0.9, "file_id": "123", "filename": "123", "content": [{"type": "text", "text": "Use code BLUE-42"}]}
    ],
}


class RecordingEmbeddingExecutor:
    def __init__(self) -> None:
        self.call: Final = MagicMock(return_value=EmbeddingResponse(data=[{"embedding": [0.1, 0.2, 0.3]}]))

    def embed(self, model: str, query: str, configuration: Mapping[str, object]) -> EmbeddingResponse:
        return self.call(model, query, configuration)

    async def aembed(self, model: str, query: str, configuration: Mapping[str, object]) -> EmbeddingResponse:
        return self.call(model, query, configuration)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("limit,candidates", [(None, 100), (1, 100), (50, 500)])
@pytest.mark.asyncio
async def test_search_preserves_embedding_and_http_contract(
    asynchronous: bool, limit: int | None, candidates: int
) -> None:
    executor: Final = RecordingEmbeddingExecutor()
    config: Final = MongoDBVectorStoreConfig(executor)
    params: Final = {
        **BASE_PARAMS,
        "mongodb_text_field": "metadata.body",
        "mongodb_embedding_field": "stored_vector",
        "litellm_embedding_config": {"dimensions": 3},
        "timeout": 0.75,
    }
    kwargs: Final = {
        "vector_store_id": "exact index",
        "query": ["travel", "policy"],
        "vector_store_search_optional_params": {"max_num_results": limit},
        "api_base": BASE_PARAMS["api_base"],
        "litellm_logging_obj": MagicMock(),
        "litellm_params": params,
    }
    if asynchronous:
        url, body = await config.atransform_search_vector_store_request(**kwargs)
    else:
        url, body = config.transform_search_vector_store_request(**kwargs)
    assert url == "https://sidecar.example/prefix/v1/vector_stores/exact%20index/search"
    assert body == {
        "query": "travel policy",
        "query_vector": (0.1, 0.2, 0.3),
        "mongodb_database": "policies",
        "mongodb_collection": "documents",
        "mongodb_text_field": "metadata.body",
        "mongodb_embedding_field": "stored_vector",
        "mongodb_num_candidates": candidates,
        "max_num_results": limit or 10,
        "timeout_ms": 750,
    }
    executor.call.assert_called_once_with("embedding-alias", "travel policy", {"dimensions": 3})
    assert config.transform_search_vector_store_response(httpx.Response(200, json=RESULT), MagicMock()) == RESULT


@pytest.mark.parametrize(
    "query,overrides,options",
    [
        ("", {}, {}),
        ("  ", {}, {}),
        ("x" * 32_001, {}, {}),
        ("travel", {"litellm_embedding_model": None}, {}),
        ("travel", {"mongodb_database": None}, {}),
        ("travel", {"mongodb_collection": None}, {}),
        ("travel", {"mongodb_connection_string": "mongodb://obsolete-secret"}, {}),
        ("travel", {"mongodb_filter": {"private": True}}, {}),
        ("travel", {"mongodb_num_candidates": 9}, {}),
        ("travel", {"mongodb_num_candidates": 10_001}, {}),
        ("travel", {}, {"max_num_results": 0}),
        ("travel", {}, {"max_num_results": 51}),
        ("travel", {}, {"filters": {}}),
        ("travel", {}, {"ranking_options": {}}),
        ("travel", {}, {"rewrite_query": False}),
    ],
)
def test_invalid_search_is_rejected_before_embedding(
    query: str, overrides: Mapping[str, object], options: VectorStoreSearchOptionalRequestParams
) -> None:
    executor: Final = RecordingEmbeddingExecutor()
    config: Final = MongoDBVectorStoreConfig(executor)
    with pytest.raises(litellm.BadRequestError) as error:
        config.transform_search_vector_store_request(
            vector_store_id="policy_index",
            query=query,
            vector_store_search_optional_params=options,
            api_base=BASE_PARAMS["api_base"],
            litellm_logging_obj=MagicMock(),
            litellm_params={**BASE_PARAMS, **overrides},
        )
    assert "obsolete-secret" not in str(error.value)
    executor.call.assert_not_called()


@pytest.mark.parametrize(
    "status,body,error_type",
    [
        (400, {"error": {"message": "Index is not queryable"}}, litellm.BadRequestError),
        (401, {}, litellm.AuthenticationError),
        (408, {}, litellm.Timeout),
        (503, {}, litellm.ServiceUnavailableError),
        (200, {}, litellm.ServiceUnavailableError),
        (200, {**RESULT, "data": [{"score": "wrong"}]}, litellm.ServiceUnavailableError),
        (0, {}, litellm.Timeout),
        (-1, {}, litellm.BadRequestError),
        (-2, {"api_base": "http://sidecar.example"}, litellm.BadRequestError),
        (-2, {"api_base": "http://10.0.0.10:8080"}, litellm.BadRequestError),
        (-2, {"api_base": "http://localhost:8080"}, litellm.BadRequestError),
        (200, RESULT, None),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("timeout", [0.75, 120.0])
@pytest.mark.parametrize("api_base", ["https://sidecar.example/prefix", "http://127.0.0.1:8080", "http://[::1]:8080"])
@pytest.mark.asyncio
async def test_public_sdk_preserves_http_errors_response_and_timeout(
    status: int,
    body: Mapping[str, object],
    error_type: type[Exception] | None,
    asynchronous: bool,
    timeout: float,
    api_base: str,
) -> None:
    executor: Final = RecordingEmbeddingExecutor()
    if status == -1:
        if asynchronous:
            with pytest.raises(litellm.BadRequestError, match="search-only"):
                await litellm.vector_stores.acreate(custom_llm_provider="mongodb")
        else:
            with pytest.raises(litellm.BadRequestError, match="search-only"):
                litellm.vector_stores.create(custom_llm_provider="mongodb")
        return
    if status == -2:
        rejected_params: Final = {**BASE_PARAMS, "api_base": str(body["api_base"])}
        if asynchronous:
            with pytest.raises(litellm.BadRequestError, match="requires HTTPS"):
                await litellm.vector_stores.asearch(
                    vector_store_id="policy_index",
                    query="travel policy",
                    custom_llm_provider="mongodb",
                    _direct_vector_store_embedding_executor=executor,
                    **rejected_params,
                )
        else:
            with pytest.raises(litellm.BadRequestError, match="requires HTTPS"):
                litellm.vector_stores.search(
                    vector_store_id="policy_index",
                    query="travel policy",
                    custom_llm_provider="mongodb",
                    _direct_vector_store_embedding_executor=executor,
                    **rejected_params,
                )
        executor.call.assert_not_called()
        return

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == f"{api_base}/v1/vector_stores/policy_index/search"
        assert request.headers["authorization"] == "Bearer test-sidecar-key"
        assert request.extensions["timeout"]["read"] == timeout
        payload: Final = json.loads(request.content)
        assert payload["timeout_ms"] == int(timeout * 1000)
        assert payload["query_vector"] == [0.1, 0.2, 0.3]
        if status == 0:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(status, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as async_transport:
        with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
            client: Final = AsyncHTTPHandler() if asynchronous else HTTPHandler(client=transport)
            if isinstance(client, AsyncHTTPHandler):
                await client.client.aclose()
                client.client = async_transport

            async def search() -> VectorStoreSearchResponse:
                kwargs: Final = {
                    **BASE_PARAMS,
                    "api_base": api_base,
                    "vector_store_id": "policy_index",
                    "query": "travel policy",
                    "custom_llm_provider": "mongodb",
                    "_direct_vector_store_embedding_executor": executor,
                    "client": client,
                    "timeout": timeout,
                }
                if asynchronous:
                    return await litellm.vector_stores.asearch(**kwargs)
                return litellm.vector_stores.search(**kwargs)

            if error_type is not None:
                with pytest.raises(error_type):
                    await search()
            else:
                assert await search() == RESULT
    executor.call.assert_called_once_with("embedding-alias", "travel policy", {})


@pytest.mark.parametrize(
    "status,error_type",
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (408, litellm.Timeout),
        (503, litellm.ServiceUnavailableError),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_sidecar_error_keeps_the_sidecar_reply_body_on_the_raised_exception(
    status: int, error_type: type[Exception], asynchronous: bool
) -> None:
    wire_body: Final = {"error": {"message": "Index is not queryable", "code": "index_not_ready"}}
    transport: Final = httpx.MockTransport(lambda request: httpx.Response(status, json=wire_body))
    kwargs: Final = {
        **BASE_PARAMS,
        "vector_store_id": "policy_index",
        "query": "travel policy",
        "custom_llm_provider": "mongodb",
        "_direct_vector_store_embedding_executor": RecordingEmbeddingExecutor(),
    }

    async def search() -> VectorStoreSearchResponse:
        if asynchronous:
            return await litellm.vector_stores.asearch(**kwargs, client=AsyncHTTPHandler(transport=transport))
        with httpx.Client(transport=transport) as sync_client:
            return litellm.vector_stores.search(**kwargs, client=HTTPHandler(client=sync_client))

    with pytest.raises(error_type) as caught:
        await search()

    assert caught.value.response.json() == wire_body


QUERY_IMAGE: Final = {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQSkZJRg=="}


def _search_with_extra_body(extra_body: dict[str, object], **search_kwargs: object) -> VectorStoreSearchResponse:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=RESULT)

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        return litellm.vector_stores.search(
            **BASE_PARAMS,
            vector_store_id="policy_index",
            query="travel policy",
            custom_llm_provider="mongodb",
            extra_body=extra_body,
            _direct_vector_store_embedding_executor=RecordingEmbeddingExecutor(),
            client=HTTPHandler(client=transport),
            **search_kwargs,
        )


@pytest.mark.parametrize("drop_params_source", ["request", "global"])
def test_search_with_drop_params_drops_an_extra_body_query_image(
    drop_params_source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params_source == "global")
    drop_kwargs: Final = {"drop_params": True} if drop_params_source == "request" else {}

    assert _search_with_extra_body({"query_image": QUERY_IMAGE}, **drop_kwargs) == RESULT


def test_search_with_drop_params_still_rejects_other_extra_body_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)

    with pytest.raises(litellm.BadRequestError, match="does not support extra_body overrides"):
        _search_with_extra_body({"query_image": QUERY_IMAGE, "other": "value"})
