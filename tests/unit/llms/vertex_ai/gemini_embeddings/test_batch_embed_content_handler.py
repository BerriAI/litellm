import asyncio
import itertools
import json
from typing import Final

import httpx
import openai
import pytest
import respx
from google.oauth2.credentials import Credentials

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.common_utils import VertexAIError
from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler import GoogleBatchEmbeddings
from litellm.main import google_batch_embeddings
from litellm.types.utils import EmbeddingResponse

FILES_URI: Final = "https://generativelanguage.googleapis.com/v1beta/files/clip123"
FILE_METADATA_URL: Final = "https://generativelanguage.googleapis.com/v1beta/files/clip123"
GEMINI_BATCH_EMBEDDINGS_URL: Final = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"
)
ERROR_TEST_PROJECT: Final = "embedding-error-tests"
ERROR_TEST_CREDENTIALS: Final = "embedding-error-test-credentials"
VERTEX_EMBED_CONTENT_URL: Final = (
    f"https://us-central1-aiplatform.googleapis.com/v1/projects/{ERROR_TEST_PROJECT}/"
    "locations/us-central1/publishers/google/models/gemini-embedding-2:embedContent"
)
VERTEX_BATCH_EMBED_CONTENTS_URL: Final = VERTEX_EMBED_CONTENT_URL.replace(":embedContent", ":batchEmbedContents")
SHARED_HANDLER_ROUTES: Final = (
    pytest.param("vertex_ai/gemini-embedding-2", VERTEX_EMBED_CONTENT_URL, id="vertex-embedContent"),
    pytest.param("gemini/gemini-embedding-001", GEMINI_BATCH_EMBEDDINGS_URL, id="gemini-batchEmbedContents"),
)


def _files_api_metadata(request: httpx.Request) -> httpx.Response:
    if str(request.url) != FILE_METADATA_URL or request.headers.get("x-goog-api-key") != "gemini-key":
        return httpx.Response(404, json={"error": {"message": "no such file"}})
    return httpx.Response(200, json={"mimeType": "video/mp4", "uri": FILES_URI})


@pytest.mark.parametrize("reference", ["files/clip123", FILES_URI])
def test_resolve_file_references_fetches_the_file_metadata_for_both_reference_forms(reference: str) -> None:
    resolved: Final = GoogleBatchEmbeddings()._resolve_file_references(
        input=[reference, "a red bus"],
        api_key="gemini-key",
        sync_handler=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_files_api_metadata))),
    )
    assert resolved == {reference: {"mime_type": "video/mp4", "uri": FILES_URI}}


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("embedding_input", ["good morning from litellm", ["good morning from litellm"]])
@pytest.mark.parametrize("model", ["gemini/gemini-embedding-001", "vertex_ai/gemini-embedding-2"])
@pytest.mark.asyncio
async def test_google_embedding_applies_timeout_and_parses_vectors(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    embedding_input: str | list[str],
    model: str,
) -> None:
    provider, model_name = model.split("/", 1)
    is_vertex: Final = provider == "vertex_ai"
    timeout: Final = 0.125
    vertex_params: Final = (
        {
            "vertex_project": "embedding-timeout-tests",
            "vertex_location": "us-central1",
            "vertex_credentials": "embedding-timeout-test-credentials",
        }
        if is_vertex
        else {}
    )
    monkeypatch.setitem(
        google_batch_embeddings._credentials_project_mapping,
        ("embedding-timeout-test-credentials", "embedding-timeout-tests"),
        (Credentials(token="test-vertex-token"), "embedding-timeout-tests"),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    url: Final = (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/embedding-timeout-tests/"
        "locations/us-central1/publishers/google/models/gemini-embedding-2:embedContent"
        if is_vertex
        else GEMINI_BATCH_EMBEDDINGS_URL
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(
            200,
            json={"embedding": {"values": [0.1, 0.2, 0.3]}}
            if is_vertex
            else {"embeddings": [{"values": [0.1, 0.2, 0.3]}]},
        )
    )

    response: Final = (
        litellm.embedding(
            model=model, input=embedding_input, api_key="gemini-test-key", timeout=timeout, **vertex_params
        )
        if sync_mode
        else await litellm.aembedding(
            model=model, input=embedding_input, api_key="gemini-test-key", timeout=timeout, **vertex_params
        )
    )

    assert route.call_count == 1
    content: Final = {"parts": [{"text": "good morning from litellm"}]}
    expected_body: Final = (
        {"content": content} if is_vertex else {"requests": [{"model": f"models/{model_name}", "content": content}]}
    )
    assert json.loads(route.calls[0].request.content) == expected_body
    assert [item["embedding"] for item in response.data] == [[0.1, 0.2, 0.3]]
    local_token_count: Final = litellm.token_counter(model=model_name, text="good morning from litellm")
    assert local_token_count > 0
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (
        local_token_count,
        local_token_count,
    )
    assert route.calls[0].request.extensions["timeout"] == httpx.Timeout(timeout).as_dict()


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", ["files/clip123", FILES_URI])
async def test_async_resolve_file_references_fetches_the_file_metadata_for_both_reference_forms(
    reference: str,
) -> None:
    resolved: Final = await GoogleBatchEmbeddings()._async_resolve_file_references(
        input=[reference, "a red bus"],
        api_key="gemini-key",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_files_api_metadata)),
    )
    assert resolved == {reference: {"mime_type": "video/mp4", "uri": FILES_URI}}


@pytest.fixture
def error_test_vertex_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        google_batch_embeddings._credentials_project_mapping,
        (ERROR_TEST_CREDENTIALS, ERROR_TEST_PROJECT),
        (Credentials(token="test-vertex-token"), ERROR_TEST_PROJECT),
    )


def _vertex_params(model: str) -> dict[str, str]:
    if not model.startswith("vertex_ai/"):
        return {}
    return {
        "vertex_project": ERROR_TEST_PROJECT,
        "vertex_location": "us-central1",
        "vertex_credentials": ERROR_TEST_CREDENTIALS,
    }


def _upstream_error(url: str, status: int) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) != url:
            return httpx.Response(404, json={"error": {"message": f"unexpected url {request.url}"}})
        return httpx.Response(
            status,
            headers={"retry-after": "7"},
            stream=httpx.ByteStream(json.dumps({"error": {"code": status, "message": "upstream says no"}}).encode()),
        )

    return httpx.MockTransport(respond)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(
    ("status", "error_type"),
    [(429, litellm.RateLimitError), (503, litellm.ServiceUnavailableError)],
)
@pytest.mark.parametrize(("model", "url"), SHARED_HANDLER_ROUTES)
def test_custom_httpx_client_error_response_keeps_upstream_status(
    model: str, url: str, status: int, error_type: type[litellm.RateLimitError | litellm.ServiceUnavailableError]
) -> None:
    with httpx.Client(transport=_upstream_error(url, status)) as client, pytest.raises(error_type) as exc_info:
        litellm.embedding(
            model=model,
            input=["good morning from litellm"],
            api_key="gemini-test-key",
            client=client,
            **_vertex_params(model),
        )

    assert exc_info.value.status_code == status
    assert exc_info.value.litellm_response_headers["retry-after"] == "7"
    assert "upstream says no" in exc_info.value.message


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(("model", "url"), SHARED_HANDLER_ROUTES)
def test_custom_httpx_client_raising_on_error_status_keeps_upstream_status(model: str, url: str) -> None:
    with (
        httpx.Client(
            transport=_upstream_error(url, 429),
            event_hooks={"response": [lambda response: response.raise_for_status()]},
        ) as raising_client,
        pytest.raises(litellm.RateLimitError) as exc_info,
    ):
        litellm.embedding(
            model=model,
            input=["good morning from litellm"],
            api_key="gemini-test-key",
            client=raising_client,
            **_vertex_params(model),
        )

    assert exc_info.value.status_code == 429
    assert exc_info.value.litellm_response_headers["retry-after"] == "7"
    assert httpx.codes.TOO_MANY_REQUESTS.phrase in exc_info.value.message


async def _embed_with_default_client(model: str, sync_mode: bool) -> EmbeddingResponse:
    if sync_mode:
        return litellm.embedding(
            model=model, input=["good morning from litellm"], api_key="gemini-test-key", **_vertex_params(model)
        )
    return await litellm.aembedding(
        model=model, input=["good morning from litellm"], api_key="gemini-test-key", **_vertex_params(model)
    )


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(("model", "url"), SHARED_HANDLER_ROUTES)
@pytest.mark.asyncio
async def test_default_client_error_response_keeps_upstream_status(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, model: str, url: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    respx_mock.post(url).mock(
        return_value=httpx.Response(
            429, headers={"retry-after": "7"}, json={"error": {"code": 429, "message": "upstream says no"}}
        )
    )

    with pytest.raises(litellm.RateLimitError) as exc_info:
        await _embed_with_default_client(model, sync_mode)

    assert exc_info.value.status_code == 429
    assert exc_info.value.litellm_response_headers["retry-after"] == "7"
    assert "upstream says no" in exc_info.value.message


def _direct_handler_url(use_embed_content: bool) -> str:
    return VERTEX_EMBED_CONTENT_URL if use_embed_content else GEMINI_BATCH_EMBEDDINGS_URL


async def _direct_async_embedding(client: httpx.AsyncClient, use_embed_content: bool) -> EmbeddingResponse:
    return await GoogleBatchEmbeddings().async_batch_embeddings(
        model="gemini-embedding-2" if use_embed_content else "gemini-embedding-001",
        api_base=None,
        url=_direct_handler_url(use_embed_content),
        data=None,
        model_response=EmbeddingResponse(),
        input=["good morning from litellm"],
        timeout=None,
        client=client,
        use_embed_content=use_embed_content,
        api_key=None if use_embed_content else "gemini-test-key",
    )


async def _raise_for_status(response: httpx.Response) -> None:
    response.raise_for_status()


@pytest.mark.parametrize("use_embed_content", [True, False], ids=["vertex-embedContent", "gemini-batchEmbedContents"])
@pytest.mark.asyncio
async def test_async_handler_custom_httpx_client_parses_vectors(use_embed_content: bool) -> None:
    body: Final = (
        {"embedding": {"values": [0.1, 0.2, 0.3]}}
        if use_embed_content
        else {"embeddings": [{"values": [0.1, 0.2, 0.3]}]}
    )
    url: Final = _direct_handler_url(use_embed_content)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body) if str(request.url) == url else httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        response: Final = await _direct_async_embedding(client, use_embed_content)

    assert [item["embedding"] for item in response.data] == [[0.1, 0.2, 0.3]]


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("use_embed_content", [True, False], ids=["vertex-embedContent", "gemini-batchEmbedContents"])
@pytest.mark.asyncio
async def test_async_handler_custom_httpx_client_error_response_keeps_upstream_status(
    use_embed_content: bool, status: int
) -> None:
    async with httpx.AsyncClient(transport=_upstream_error(_direct_handler_url(use_embed_content), status)) as client:
        with pytest.raises(VertexAIError) as exc_info:
            await _direct_async_embedding(client, use_embed_content)

    assert exc_info.value.status_code == status
    assert exc_info.value.headers["retry-after"] == "7"
    assert "upstream says no" in exc_info.value.message


@pytest.mark.parametrize("use_embed_content", [True, False], ids=["vertex-embedContent", "gemini-batchEmbedContents"])
@pytest.mark.asyncio
async def test_async_handler_custom_httpx_client_raising_on_error_status_keeps_upstream_status(
    use_embed_content: bool,
) -> None:
    async with httpx.AsyncClient(
        transport=_upstream_error(_direct_handler_url(use_embed_content), 429),
        event_hooks={"response": [_raise_for_status]},
    ) as client:
        with pytest.raises(VertexAIError) as exc_info:
            await _direct_async_embedding(client, use_embed_content)

    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["retry-after"] == "7"
    assert exc_info.value.message == httpx.codes.TOO_MANY_REQUESTS.phrase


@pytest.mark.asyncio
async def test_async_handler_custom_httpx_client_error_redacts_credentials_echoed_by_upstream() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=f"bad request for {request.url}?key=not-a-real-secret-123")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(VertexAIError) as exc_info:
            await _direct_async_embedding(client, use_embed_content=False)

    assert exc_info.value.status_code == 400
    assert "bad request for" in exc_info.value.message
    assert "not-a-real-secret-123" not in exc_info.value.message


MEDIA_LOOKING_TEXTS: Final = (
    'data:image/png;base64,iVBORw0KGgo="}',
    "gs://bucket/docs is mirrored; the logo is gs://bucket/assets/logo.png",
    "files/README.md explains the build",
)


async def _embed(model: str, sync_mode: bool, embedding_input: list[object]) -> EmbeddingResponse:
    if sync_mode:
        return litellm.embedding(model=model, input=embedding_input, api_key="gemini-test-key", **_vertex_params(model))
    return await litellm.aembedding(
        model=model, input=embedding_input, api_key="gemini-test-key", **_vertex_params(model)
    )


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(("model", "url"), SHARED_HANDLER_ROUTES)
@pytest.mark.asyncio
async def test_text_blocks_are_sent_as_text_without_a_files_api_lookup(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, model: str, url: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route_url: Final = VERTEX_BATCH_EMBED_CONTENTS_URL if model.startswith("vertex_ai/") else url
    route: Final = respx_mock.post(route_url).mock(
        return_value=httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]} for _ in MEDIA_LOOKING_TEXTS]})
    )

    response: Final = await _embed(model, sync_mode, [{"type": "text", "text": text} for text in MEDIA_LOOKING_TEXTS])

    assert len(respx_mock.calls) == route.call_count == 1
    body: Final = json.loads(route.calls[0].request.content)
    assert [request["content"]["parts"] for request in body["requests"]] == [
        [{"text": text}] for text in MEDIA_LOOKING_TEXTS
    ]
    expected_tokens: Final = litellm.token_counter(model=model.split("/", 1)[1], text="".join(MEDIA_LOOKING_TEXTS))
    assert response.usage.prompt_tokens == expected_tokens > 0


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("invalid_media", "named_in_error"),
    [
        ("data:application/octet-stream;base64,AACAvw==", "Unsupported MIME type"),
        ("gs://bucket/build/output.txt", "Unable to infer MIME type"),
    ],
)
@pytest.mark.parametrize("model", ["vertex_ai/gemini-embedding-2", "gemini/gemini-embedding-2"])
@pytest.mark.asyncio
async def test_unparseable_bare_media_answers_400_before_any_request(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    invalid_media: str,
    named_in_error: str,
    model: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())

    with pytest.raises(litellm.BadRequestError, match=named_in_error) as exc_info:
        await _embed(model, sync_mode, [invalid_media])

    assert exc_info.value.status_code == 400
    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_malformed_text_block_answers_400_before_resolving_a_files_reference(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())

    with pytest.raises(litellm.BadRequestError, match="text: Input should be a valid string"):
        await _embed("gemini/gemini-embedding-2", sync_mode, [{"type": "text", "text": 5}, "files/clip123"])

    assert len(respx_mock.calls) == 0


FAN_OUT_TEXTS: Final = ("alpha", "a longer beta", "the longest gamma of all")


def _vector_for(parts: list[dict[str, str]]) -> list[float]:
    return [float(len(parts)), float(len(json.dumps(parts)))]


def _embed_each_request(request: httpx.Request) -> httpx.Response:
    requests: Final = json.loads(request.content)["requests"]
    parts: Final = [embed_request["content"]["parts"] for embed_request in requests]
    if any({"text": "unembeddable"} in request_parts for request_parts in parts):
        return httpx.Response(400, json={"error": {"message": "this input cannot be embedded"}})
    return httpx.Response(
        200,
        json={
            "embeddings": [{"values": _vector_for(request_parts)} for request_parts in parts],
            "usageMetadata": {"promptTokenCount": len(requests), "totalTokenCount": len(requests)},
        },
    )


async def _embed_on_vertex(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, embedding_input: list[object]
) -> tuple[EmbeddingResponse, list[list[list[dict[str, str]]]]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route: Final = respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=_embed_each_request)
    response: Final = await _embed("vertex_ai/gemini-embedding-2", sync_mode, embedding_input)
    return response, [
        [embed_request["content"]["parts"] for embed_request in json.loads(call.request.content)["requests"]]
        for call in route.calls
    ]


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_input_gets_one_embedding_per_element_in_input_order(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, list(FAN_OUT_TEXTS))

    one_part_each: Final = [[{"text": text}] for text in FAN_OUT_TEXTS]
    assert calls == [one_part_each]
    assert [row["index"] for row in response.data] == [0, 1, 2]
    assert [row["embedding"] for row in response.data] == [_vector_for(parts) for parts in one_part_each]
    assert response.usage.prompt_tokens == len(FAN_OUT_TEXTS)
    assert len(response.item_usage) == len(FAN_OUT_TEXTS)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_nested_list_gets_one_combined_embedding_per_inner_list(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    combined, alone = [FAN_OUT_TEXTS[0], FAN_OUT_TEXTS[1]], FAN_OUT_TEXTS[2]
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, [combined, alone])

    expected_parts: Final = [[{"text": text} for text in combined], [{"text": alone}]]
    assert calls == [expected_parts]
    assert [row["embedding"] for row in response.data] == [_vector_for(parts) for parts in expected_parts]


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(("input_count", "chunk_sizes"), [(250, [250]), (251, [250, 1])])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_of_250_or_more_inputs_is_sent_in_chunks_of_250_and_answered_in_order(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    input_count: int,
    chunk_sizes: list[int],
) -> None:
    texts: Final = [f"chunk text {position}" for position in range(input_count)]
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, texts)

    assert [len(call) for call in calls] == chunk_sizes
    assert list(itertools.chain.from_iterable(calls)) == [[{"text": text}] for text in texts]
    assert [row["index"] for row in response.data] == list(range(input_count))
    assert [row["embedding"] for row in response.data] == [_vector_for([{"text": text}]) for text in texts]
    assert response.usage.prompt_tokens == len(texts)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_input_fails_as_a_whole_when_vertex_rejects_one_element(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    with pytest.raises(litellm.BadRequestError, match="this input cannot be embedded"):
        await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, ["alpha", "unembeddable", "a longer beta"])


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_empty_list_answers_400_before_any_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    with pytest.raises(litellm.BadRequestError, match="must not be empty"):
        await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, [])
    assert not respx_mock.calls


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_input_keeps_the_api_base_query_string_after_batch_embed_contents(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route: Final = respx_mock.post(url__regex=r"^https://gateway\.example/").mock(side_effect=_embed_each_request)
    params: Final = {
        "model": "vertex_ai/gemini-embedding-2",
        "input": list(FAN_OUT_TEXTS),
        "api_base": "https://gateway.example/v1?tenant=embedding-tests",
        **_vertex_params("vertex_ai/gemini-embedding-2"),
    }

    response: Final = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    assert [str(call.request.url) for call in route.calls] == [
        f"https://gateway.example/v1/projects/{ERROR_TEST_PROJECT}/locations/us-central1"
        "/publishers/google/models/gemini-embedding-2:batchEmbedContents?tenant=embedding-tests"
    ]
    assert len(response.data) == len(FAN_OUT_TEXTS)


IMAGE_DATA_URL: Final = "data:image/png;base64,aW1hZ2U="


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_image_in_a_later_chunk_is_counted_as_image_tokens_when_vertex_gives_no_token_details(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    texts: Final = [f"chunk text {position}" for position in range(250)]
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, [*texts, IMAGE_DATA_URL])

    assert [len(call) for call in calls] == [250, 1]
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (251, 251)
    assert response.usage.prompt_tokens_details.image_tokens == 1
    assert [usage.prompt_tokens for usage in response.item_usage] == [1] * 251
    assert response.item_usage[250].prompt_tokens_details.image_tokens == 1


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_chunked_input_has_no_item_usage_when_one_chunk_cannot_be_split_between_its_inputs(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    texts: Final = [f"chunk text {position}" for position in range(250)]
    response, calls = await _embed_on_vertex(
        respx_mock, monkeypatch, sync_mode, [*texts, IMAGE_DATA_URL, "a text beside the image"]
    )

    assert [len(call) for call in calls] == [250, 2]
    assert len(response.data) == 252
    assert response.usage.prompt_tokens == 252
    assert response.item_usage == ()


class _FailureSpend(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.billed: Final[list[tuple[int | None, object]]] = []

    def _record(self, kwargs: dict[str, object]) -> None:
        usage: Final = kwargs.get("combined_usage_object")
        self.billed.append((getattr(usage, "prompt_tokens", None), kwargs.get("response_cost")))

    def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_chunks_answered_before_a_failed_chunk_are_billed_on_the_failure_log(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    spend: Final = _FailureSpend()
    monkeypatch.setattr(litellm, "callbacks", [spend])
    respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=_embed_each_request)
    params: Final = {
        "model": "vertex_ai/gemini-embedding-2",
        "input": [*(f"chunk text {position}" for position in range(250)), "unembeddable"],
        "input_cost_per_token": 0.001,
        **_vertex_params("vertex_ai/gemini-embedding-2"),
    }

    with pytest.raises(litellm.BadRequestError, match="this input cannot be embedded"):
        _ = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    for _ in range(50):
        if spend.billed:
            break
        await asyncio.sleep(0.05)
    assert spend.billed[0] == (250, pytest.approx(250 * 0.001))


def _chunk_reply(embedding_count: int, prompt_tokens: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "embeddings": [{"values": [float(position)]} for position in range(embedding_count)],
            "usageMetadata": {"promptTokenCount": prompt_tokens, "totalTokenCount": prompt_tokens},
        },
    )


async def _embed_251_inputs_with_replies(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, replies: list[httpx.Response]
) -> tuple[openai.APIError, int, list[tuple[int | None, object]]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    spend: Final = _FailureSpend()
    monkeypatch.setattr(litellm, "callbacks", [spend])
    route: Final = respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=replies)
    params: Final = {
        "model": "vertex_ai/gemini-embedding-2",
        "input": [f"chunk text {position}" for position in range(251)],
        "input_cost_per_token": 0.001,
        **_vertex_params("vertex_ai/gemini-embedding-2"),
    }

    with pytest.raises(openai.APIError) as caught:
        _ = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    return caught.value, route.call_count, spend.billed


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(
    ("first_chunk_embeddings", "second_chunk_embeddings"),
    [(249, 1), (251, 1), (249, 2)],
    ids=["first-chunk-short", "first-chunk-long", "total-matches-but-boundary-is-wrong"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_chunk_reply_with_the_wrong_embedding_count_fails_before_the_next_chunk_is_sent(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    first_chunk_embeddings: int,
    second_chunk_embeddings: int,
) -> None:
    error, posts, billed = await _embed_251_inputs_with_replies(
        respx_mock,
        monkeypatch,
        sync_mode,
        [_chunk_reply(first_chunk_embeddings, 250), _chunk_reply(second_chunk_embeddings, 1)],
    )

    assert posts == 1
    assert billed == [(None, 0.0)]
    assert type(error) is litellm.APIConnectionError
    assert f"Vertex batchEmbedContents reply has {first_chunk_embeddings} embeddings for 250 requests" in str(error)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(
    ("second_reply", "expected_type", "expected_message"),
    [
        (
            _chunk_reply(0, 1),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply has 0 embeddings for 1 requests",
        ),
        (
            _chunk_reply(2, 1),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply has 2 embeddings for 1 requests",
        ),
        (
            httpx.Response(200, json={"usageMetadata": {"promptTokenCount": 1}}),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply is malformed: embeddings:",
        ),
        (
            httpx.Response(200, json={"embeddings": [{"value": [1.0]}]}),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply is malformed: embeddings.0.values:",
        ),
        (httpx.Response(200, content=b"not json"), litellm.APIConnectionError, None),
        (
            httpx.Response(500, json={"error": {"message": "backend unavailable"}}),
            litellm.InternalServerError,
            "backend unavailable",
        ),
    ],
    ids=["short", "long", "no-embeddings", "entry-missing-values", "not-json", "transport-failure"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_bad_second_chunk_reply_bills_the_answered_first_chunk_once(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    second_reply: httpx.Response,
    expected_type: type[openai.APIError],
    expected_message: str | None,
) -> None:
    error, posts, billed = await _embed_251_inputs_with_replies(
        respx_mock, monkeypatch, sync_mode, [_chunk_reply(250, 250), second_reply]
    )

    assert posts == 2
    assert billed == [(250, pytest.approx(250 * 0.001))]
    assert type(error) is expected_type
    assert expected_message is None or expected_message in str(error)
