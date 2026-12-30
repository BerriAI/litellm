import asyncio
import dataclasses
import datetime
import json
from collections.abc import Iterator, Mapping
from typing import Final

import httpx2 as httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.cohere.embed.transformation import CohereEmbeddingConfig
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import EmbeddingResponse

FLOAT_VECTORS = [[0.1, 0.2], [0.3, 0.4]]
INT8_VECTORS = [[1, -2], [3, 4]]


def _transform(payload: object) -> EmbeddingResponse:
    logging_obj = Logging(
        model="embed-english-v3.0",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )
    logging_obj.model_call_details["input"] = ["hello", "world"]
    return CohereEmbeddingConfig().transform_embedding_response(
        model="embed-english-v3.0",
        raw_response=httpx.Response(200, json=payload),
        model_response=EmbeddingResponse(),
        logging_obj=logging_obj,
        api_key="sk-test",
        request_data={"model": "embed-english-v3.0", "texts": ["hello", "world"]},
        optional_params={},
        litellm_params={},
    )


def _token_counts(response: EmbeddingResponse) -> tuple[int, int, int]:
    assert response.usage is not None
    return (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens)


def test_cohere_embedding_response_lists_every_embedding_type_in_provider_order():
    response = _transform(
        {
            "id": "embed-id",
            "embeddings": {"float": FLOAT_VECTORS, "int8": INT8_VECTORS},
            "meta": {"billed_units": {"input_tokens": 5}},
        }
    )

    assert response.object == "list"
    assert response.model == "embed-english-v3.0"
    assert response.data == [
        {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
        {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
        {"object": "embedding", "index": 0, "embedding": [1, -2]},
        {"object": "embedding", "index": 1, "embedding": [3, 4]},
    ]
    assert _token_counts(response) == (5, 0, 5)


@pytest.mark.parametrize(
    ("meta", "expected_counts", "expected_details"),
    [
        ({"billed_units": {"input_tokens": 5}}, (5, 0, 5), (5, None)),
        ({"billed_units": {"input_tokens": 5, "image_tokens": 0}}, (5, 0, 5), (5, None)),
        ({"billed_units": {"images": 3}}, (3, 0, 3), (None, 3)),
        ({"billed_units": {"input_tokens": 5, "images": 3}}, (8, 0, 8), (5, 3)),
        ({"billed_units": {"input_tokens": 0, "image_tokens": 6}}, (6, 0, 6), (0, 6)),
        ({"billed_units": {"input_tokens": 3, "image_tokens": 6}}, (9, 0, 9), (3, 6)),
        ({"billed_units": {"input_tokens": 0}}, (0, 0, 0), (0, None)),
        (
            {"api_version": {"version": "2"}, "billed_units": {"input_tokens": 2, "output_tokens": 9}},
            (2, 0, 2),
            (2, None),
        ),
    ],
)
def test_cohere_embedding_usage_comes_from_billed_units(
    meta: Mapping[str, object],
    expected_counts: tuple[int, int, int],
    expected_details: tuple[int | None, int | None],
) -> None:
    response: Final = _transform({"embeddings": {"float": FLOAT_VECTORS}, "meta": meta})

    assert response.usage is not None
    details: Final = response.usage.prompt_tokens_details
    assert details is not None
    assert _token_counts(response) == expected_counts
    assert (details.text_tokens, details.image_tokens) == expected_details


@pytest.mark.parametrize(
    "payload",
    [
        {"embeddings": {"float": FLOAT_VECTORS}},
        {"embeddings": {"float": FLOAT_VECTORS}, "meta": {}},
        {"embeddings": {"float": FLOAT_VECTORS}, "meta": {"billed_units": {}}},
        {"embeddings": {"float": FLOAT_VECTORS}, "meta": {"billed_units": {"input_tokens": None, "images": None}}},
    ],
)
def test_cohere_embedding_usage_counts_input_tokens_when_billed_units_are_absent(payload):
    response = _transform(payload)

    assert response.usage is not None
    assert response.usage.prompt_tokens_details is None
    assert _token_counts(response) == (2, 0, 2)


@pytest.mark.parametrize(
    ("embeddings", "expected_vectors"),
    [
        ({}, []),
        ({"float": []}, []),
        ({"float": [], "int8": INT8_VECTORS}, INT8_VECTORS),
        ({"base64": ["AAAA", "BBBB"]}, ["AAAA", "BBBB"]),
        ({"float": [[0.1], "x", None, 3]}, [[0.1], "x", None, 3]),
    ],
)
def test_cohere_embedding_rows_pass_through_whatever_each_type_lists(embeddings, expected_vectors):
    response = _transform({"embeddings": embeddings, "meta": {"billed_units": {"input_tokens": 1}}})

    assert [row["embedding"] for row in response.data] == expected_vectors


@pytest.mark.parametrize("vectors", [FLOAT_VECTORS, []])
def test_cohere_v1_float_embeddings_list_one_row_per_vector(vectors: list[list[float]]) -> None:
    response: Final = _transform(
        {"embeddings": vectors, "meta": {"billed_units": {"input_tokens": 1}}, "response_type": "embeddings_floats"}
    )

    assert response.data == [
        {"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(vectors)
    ]
    assert _token_counts(response) == (1, 0, 1)


@pytest.mark.parametrize("embeddings", [None, "vectors", 3])
def test_cohere_embeddings_that_are_neither_keyed_by_type_nor_a_list_are_rejected(embeddings: object) -> None:
    with pytest.raises(ValidationError):
        _transform({"embeddings": embeddings, "meta": {"billed_units": {"input_tokens": 1}}})


@pytest.mark.parametrize("vectors", [None, 3, False, 1.5])
def test_cohere_embedding_type_without_a_list_of_vectors_is_rejected(vectors):
    with pytest.raises(ValidationError):
        _transform({"embeddings": {"float": vectors}, "meta": {"billed_units": {"input_tokens": 1}}})


@pytest.mark.parametrize("meta", [None, [], "meta", 3])
def test_cohere_embedding_meta_that_is_not_an_object_is_rejected(meta):
    with pytest.raises(ValidationError):
        _transform({"embeddings": {"float": FLOAT_VECTORS}, "meta": meta})


@pytest.mark.parametrize("payload", [[1], "text", 3, True])
def test_cohere_embedding_body_that_is_not_an_object_is_rejected(payload):
    with pytest.raises(ValidationError):
        _transform(payload)


def test_cohere_embedding_body_without_embeddings_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _transform({"meta": {"billed_units": {"input_tokens": 1}}})


COHERE_V2_EMBED_URL: Final = "https://api.cohere.ai/v2/embed"
ONE_PIXEL_PNG: Final = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


@pytest.fixture
def _cohere_httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    yield
    client_cache.flush_cache()


def _cohere_v2_embed_response(vectors: list[list[float]], texts: list[str]) -> dict[str, object]:
    return {
        "id": "da6e531f-83f4-4bcb-8e9a-f1a2c6e7a1b3",
        "embeddings": {"float": vectors},
        "texts": texts,
        "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": 9}},
        "response_type": "embeddings_by_type",
    }


async def _embed(sync_mode: bool, **kwargs: object) -> EmbeddingResponse:
    if sync_mode:
        return litellm.embedding(model="cohere/embed-v4.0", api_key="cohere-test-key", **kwargs)
    return await litellm.aembedding(model="cohere/embed-v4.0", api_key="cohere-test-key", **kwargs)


def _cohere_embedding_logging_obj() -> Logging:
    return Logging(
        model="embed-v4.0",
        messages=["first", "second"],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="cohere-embedding-test-call",
        function_id="cohere-embedding-test-function",
    )


def test_cohere_embed_v4_request_maps_input_options() -> None:
    config: Final = CohereEmbeddingConfig()

    request: Final = config.transform_embedding_request(
        model="embed-v4.0",
        input=["first", "second"],
        optional_params={
            "input_type": "search_document",
            "embedding_types": ["float"],
            "output_dimension": 256,
        },
        headers={},
    )

    assert request == {
        "model": "embed-v4.0",
        "texts": ["first", "second"],
        "input_type": "search_document",
        "embedding_types": ["float"],
        "output_dimension": 256,
    }


def test_cohere_embed_v4_request_routes_base64_images() -> None:
    config: Final = CohereEmbeddingConfig()

    request: Final = config.transform_embedding_request(
        model="embed-v4.0",
        input=["data:image/png;base64,aGVsbG8="],
        optional_params={"input_type": "search_document"},
        headers={},
    )

    assert request == {
        "model": "embed-v4.0",
        "images": ["data:image/png;base64,aGVsbG8="],
        "input_type": "search_document",
    }


def test_cohere_embed_v4_response_parses_multiple_embeddings() -> None:
    config: Final = CohereEmbeddingConfig()
    model_response: Final = EmbeddingResponse()
    raw_response: Final = httpx.Response(
        200,
        json={
            "embeddings": {
                "float": [[0.1, 0.2], [0.3, 0.4]],
                "int8": [[1, 2], [3, 4]],
            },
            "meta": {"billed_units": {"input_tokens": 6}},
        },
    )

    response: Final = config.transform_embedding_response(
        model="embed-v4.0",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=_cohere_embedding_logging_obj(),
        api_key="test-api-key",
        request_data={"texts": ["first", "second"]},
        optional_params={"embedding_types": ["float", "int8"]},
        litellm_params={},
    )

    assert response.object == "list"
    assert response.model == "embed-v4.0"
    assert [item["embedding"] for item in response.data] == [
        [0.1, 0.2],
        [0.3, 0.4],
        [1, 2],
        [3, 4],
    ]
    assert [item["index"] for item in response.data] == [0, 1, 0, 1]
    assert response.usage.prompt_tokens == 6
    assert response.usage.total_tokens == 6


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_cohere_embed_v4_multiple_texts(respx_mock: respx.MockRouter, sync_mode: bool) -> None:
    texts: Final = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning is transforming the world",
        "Python is a versatile programming language",
        "Natural language processing enables human-computer interaction",
    ]
    vectors: Final = [[0.011, -0.022], [0.033, -0.044], [0.055, -0.066], [0.077, -0.088]]
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(vectors, texts))
    )

    response: Final = await _embed(sync_mode, input=texts, input_type="search_document")

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "texts": texts,
        "input_type": "search_document",
    }
    assert response.model == "embed-v4.0"
    assert response.data == [
        {"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(vectors)
    ]
    assert response.usage.prompt_tokens == 9


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("input_type", ["search_document", "search_query", "classification", "clustering"])
async def test_cohere_embed_v4_input_types(respx_mock: respx.MockRouter, input_type: str) -> None:
    text: Final = f"Test text for {input_type}"
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response([[0.5, -0.5]], [text]))
    )

    await _embed(False, input=[text], input_type=input_type)

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "texts": [text],
        "input_type": input_type,
    }


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_embed_v4_encoding_format(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response([[0.25, -0.75, 0.5]], ["Test encoding format"]))
    )

    response: Final = await _embed(True, input=["Test encoding format"], encoding_format="float")

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "texts": ["Test encoding format"],
        "input_type": "search_document",
        "embedding_types": ["float"],
    }
    assert response.data == [{"object": "embedding", "index": 0, "embedding": [0.25, -0.75, 0.5]}]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_embed_v4_with_optional_params(respx_mock: respx.MockRouter) -> None:
    vector: Final = [round(index * 0.001, 3) for index in range(256)]
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response([vector], ["Test with optional parameters"]))
    )

    response: Final = await _embed(
        True,
        input=["Test with optional parameters"],
        input_type="search_query",
        dimensions=256,
        encoding_format="float",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "texts": ["Test with optional parameters"],
        "input_type": "search_query",
        "embedding_types": ["float"],
        "output_dimension": 256,
    }
    assert response.data == [{"object": "embedding", "index": 0, "embedding": vector}]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(("input_tokens", "image_tokens"), [(0, 6), (3, 6)])
async def test_cohere_embed_v4_image_tokens_are_billed_apart_from_input_tokens(
    respx_mock: respx.MockRouter, input_tokens: int, image_tokens: int
) -> None:
    respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "5807ee2e-0cda-445a-9ec8-864c60a06606",
                "embeddings": {"float": [[0.125, -0.375]]},
                "texts": [],
                "images": [{"width": 1, "height": 1, "format": "image/png", "bit_depth": 8}],
                "meta": {
                    "api_version": {"version": "2"},
                    "billed_units": {"input_tokens": input_tokens, "image_tokens": image_tokens},
                },
                "response_type": "embeddings_by_type",
            },
        )
    )
    model_info: Final = litellm.get_model_info("cohere/embed-v4.0")

    response: Final = await _embed(True, input=[ONE_PIXEL_PNG], input_type="image")

    assert model_info["input_cost_per_image_token"] > 0
    assert response._hidden_params["response_cost"] == pytest.approx(
        input_tokens * model_info["input_cost_per_token"] + image_tokens * model_info["input_cost_per_image_token"]
    )


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_cohere_embed_v4_image_embedding(respx_mock: respx.MockRouter, sync_mode: bool) -> None:
    image: Final = ONE_PIXEL_PNG
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "5807ee2e-0cda-445a-9ec8-864c60a06606",
                "embeddings": {"float": [[0.125, -0.375]]},
                "texts": [],
                "images": [{"width": 1, "height": 1, "format": "image/png", "bit_depth": 8}],
                "meta": {"api_version": {"version": "2"}, "billed_units": {"images": 1}},
                "response_type": "embeddings_by_type",
            },
        )
    )

    response: Final = await _embed(sync_mode, input=[image], input_type="image")

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "images": [image],
        "input_type": "image",
    }
    assert response.data == [{"object": "embedding", "index": 0, "embedding": [0.125, -0.375]}]


ONE_PIXEL_PNG_CONTENT: Final = {"type": "image_url", "image_url": {"url": ONE_PIXEL_PNG}}
CAPTION_CONTENT: Final = {"type": "text", "text": "a red pixel"}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("embed_input", "expected_contents"),
    [
        ([ONE_PIXEL_PNG, "a red pixel"], [ONE_PIXEL_PNG_CONTENT, CAPTION_CONTENT]),
        (["a red pixel", ONE_PIXEL_PNG], [CAPTION_CONTENT, ONE_PIXEL_PNG_CONTENT]),
    ],
)
async def test_cohere_embed_v4_sends_a_mixed_image_and_text_list_as_inputs_in_order(
    respx_mock: respx.MockRouter, embed_input: list[str], expected_contents: list[dict[str, object]]
) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response([[0.1, 0.2], [0.3, 0.4]], []))
    )

    await _embed(False, input=embed_input)

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "inputs": [{"content": [content]} for content in expected_contents],
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }


class _OptedOutOfMessageLogging(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.logged: asyncio.Queue[str] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        await self.logged.put(json.dumps(kwargs, default=str))


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_a_logger_opted_out_of_message_logging_never_sees_the_mixed_list_litellm_sent(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS, []))
    )
    opted_out: Final = _OptedOutOfMessageLogging()
    monkeypatch.setattr(litellm, "callbacks", [opted_out])

    await _embed(False, input=[ONE_PIXEL_PNG, "a red pixel"])
    logged: Final = await asyncio.wait_for(opted_out.logged.get(), timeout=5)

    image_base64: Final = ONE_PIXEL_PNG.split(",", 1)[1]
    assert [secret for secret in (image_base64, "a red pixel") if secret in logged] == []


OCTET_STREAM_PNG: Final = ONE_PIXEL_PNG.replace("data:image/png", "data:application/octet-stream", 1)
TEXT_DATA_URI: Final = "data:text/plain;base64,aGVsbG8gd29ybGQ="
SVG_DATA_URI: Final = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnLz4="


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("embed_input", "expected_body"),
    [
        ([OCTET_STREAM_PNG], {"images": [OCTET_STREAM_PNG], "input_type": "image"}),
        (
            [OCTET_STREAM_PNG, "a red pixel"],
            {
                "inputs": [
                    {"content": [{"type": "image_url", "image_url": {"url": OCTET_STREAM_PNG}}]},
                    {"content": [CAPTION_CONTENT]},
                ],
                "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
            },
        ),
        (
            [TEXT_DATA_URI, "a red pixel"],
            {"texts": [TEXT_DATA_URI, "a red pixel"], "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE},
        ),
        (
            [ONE_PIXEL_PNG, TEXT_DATA_URI],
            {"images": [ONE_PIXEL_PNG, TEXT_DATA_URI], "input_type": "image"},
        ),
        (
            [ONE_PIXEL_PNG, TEXT_DATA_URI, "a red pixel"],
            {
                "texts": [ONE_PIXEL_PNG, TEXT_DATA_URI, "a red pixel"],
                "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
            },
        ),
        (
            [ONE_PIXEL_PNG, "a red pixel", SVG_DATA_URI],
            {"images": [ONE_PIXEL_PNG, "a red pixel", SVG_DATA_URI], "input_type": "image"},
        ),
    ],
)
async def test_cohere_embed_counts_a_base64_data_uri_as_an_image_only_when_it_holds_image_bytes(
    respx_mock: respx.MockRouter, embed_input: list[str], expected_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS[: len(embed_input)], []))
    )

    await _embed(False, input=embed_input)

    assert json.loads(route.calls.last.request.content) == {"model": "embed-v4.0", **expected_body}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "data_text", ["data: name,john", "data:2024,abcd", "data:text/plain,hello", "image/png;base64,aGVsbG8="]
)
@pytest.mark.parametrize("model", ["embed-v4.0", "embed-english-v3.0"])
async def test_cohere_embed_sends_text_that_is_no_base64_data_uri_as_text(
    respx_mock: respx.MockRouter, data_text: str, model: str
) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS[:2], []))
    )

    await litellm.aembedding(model=f"cohere/{model}", api_key="cohere-test-key", input=[data_text, "a red pixel"])

    assert json.loads(route.calls.last.request.content) == {
        "model": model,
        "texts": [data_text, "a red pixel"],
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }


UNENCODED_IMAGE_DATA_URI: Final = "data:image/png,%89PNG%0D%0A"


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("embed_input", "expected_body"),
    [
        (
            [UNENCODED_IMAGE_DATA_URI],
            {"texts": [UNENCODED_IMAGE_DATA_URI], "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE},
        ),
        (
            ["a red pixel", UNENCODED_IMAGE_DATA_URI],
            {
                "texts": ["a red pixel", UNENCODED_IMAGE_DATA_URI],
                "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
            },
        ),
        (
            [ONE_PIXEL_PNG, UNENCODED_IMAGE_DATA_URI],
            {
                "inputs": [
                    {"content": [ONE_PIXEL_PNG_CONTENT]},
                    {"content": [{"type": "text", "text": UNENCODED_IMAGE_DATA_URI}]},
                ],
                "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
            },
        ),
    ],
)
async def test_cohere_embed_sends_an_image_data_uri_without_base64_as_text(
    respx_mock: respx.MockRouter, embed_input: list[str], expected_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS[: len(embed_input)], []))
    )

    await _embed(False, input=embed_input)

    assert json.loads(route.calls.last.request.content) == {"model": "embed-v4.0", **expected_body}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("embed_input", "expected_body"),
    [
        (
            [ONE_PIXEL_PNG, "a red pixel"],
            {"texts": [ONE_PIXEL_PNG, "a red pixel"], "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE},
        ),
        (["a red pixel", ONE_PIXEL_PNG], {"images": ["a red pixel", ONE_PIXEL_PNG], "input_type": "image"}),
        (
            [UNENCODED_IMAGE_DATA_URI, "a red pixel"],
            {
                "texts": [UNENCODED_IMAGE_DATA_URI, "a red pixel"],
                "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
            },
        ),
    ],
)
@pytest.mark.parametrize(
    "model",
    [
        "embed-english-v3.0",
        "embed-multilingual-light-v3.0",
        "embed-english-v2.0",
        "Cohere-embed-v3-english",
        "Cohere-embed-v3-multilingual",
        "my-embedder",
    ],
)
async def test_cohere_embed_v3_sends_a_mixed_image_and_text_list_by_its_last_item_like_before(
    respx_mock: respx.MockRouter, embed_input: list[str], expected_body: dict[str, object], model: str
) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS, []))
    )

    await litellm.aembedding(model=f"cohere/{model}", api_key="cohere-test-key", input=embed_input)

    assert json.loads(route.calls.last.request.content) == {"model": model, **expected_body}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("embed_url", "expected_body"),
    [
        (
            "https://gateway.example.com/v1/embed",
            {"texts": [ONE_PIXEL_PNG, "a red pixel"], "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE},
        ),
        (
            "https://gateway.example.com/cohere/V1/embed/",
            {"texts": [ONE_PIXEL_PNG, "a red pixel"], "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE},
        ),
        (
            "https://gateway.example.com/v2/embed",
            {
                "inputs": [{"content": [ONE_PIXEL_PNG_CONTENT]}, {"content": [CAPTION_CONTENT]}],
                "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
            },
        ),
    ],
)
async def test_cohere_embed_sends_a_mixed_list_to_a_v1_embed_url_the_way_main_does(
    respx_mock: respx.MockRouter, embed_url: str, expected_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post(embed_url).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS[:2], []))
    )

    await litellm.aembedding(
        model="cohere/embed-v4.0", api_key="cohere-test-key", api_base=embed_url, input=[ONE_PIXEL_PNG, "a red pixel"]
    )

    assert json.loads(route.calls.last.request.content) == {"model": "embed-v4.0", **expected_body}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("extra_body", "expected_body"),
    [
        ({"texts": ["from the caller"]}, {"texts": ["from the caller"]}),
        (
            {"inputs": [{"content": [{"type": "text", "text": "from the caller"}]}]},
            {"texts": [ONE_PIXEL_PNG, "a red pixel"], "inputs": [{"content": [{"type": "text", "text": "from the caller"}]}]},
        ),
    ],
    ids=["texts", "inputs"],
)
async def test_cohere_embed_sends_a_mixed_list_with_a_callers_extra_body_input_field_the_way_main_does(
    respx_mock: respx.MockRouter, extra_body: dict[str, object], expected_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post(COHERE_V2_EMBED_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_embed_response(FLOAT_VECTORS[:2], []))
    )

    await litellm.aembedding(
        model="cohere/embed-v4.0", api_key="cohere-test-key", input=[ONE_PIXEL_PNG, "a red pixel"], extra_body=extra_body
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "embed-v4.0",
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
        **expected_body,
    }


@pytest.mark.parametrize(
    ("cohere_api_base", "expected_url"),
    [
        (None, "https://api.cohere.ai/v2/embed"),
        ("https://gateway.example.com", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/cohere", "https://gateway.example.com/cohere/v2/embed"),
        ("https://gateway.example.com/cohere-embed", "https://gateway.example.com/cohere-embed/v2/embed"),
        ("https://gateway.example.com/cohere/v2", "https://gateway.example.com/cohere/v2/embed"),
        ("https://gateway.example.com/v2/embed", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/v1/embed", "https://gateway.example.com/v1/embed"),
        ("https://gateway.example.com/cohere/v1/embed/", "https://gateway.example.com/cohere/v1/embed/"),
        ("https://gateway.example.com/v2/chat", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/v1/chat/", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/cohere/v2/chat", "https://gateway.example.com/cohere/v2/embed"),
        ("https://gateway.example.com/v2/rerank", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/cohere/v1/rerank", "https://gateway.example.com/cohere/v2/embed"),
        ("https://gateway.example.com/cohere/chat", "https://gateway.example.com/cohere/v2/embed"),
        ("https://gateway.example.com/rerank", "https://gateway.example.com/v2/embed"),
        ("https://gateway.example.com/cohere?tenant=a", "https://gateway.example.com/cohere/v2/embed?tenant=a"),
        ("https://gateway.example.com/v2/chat?tenant=a", "https://gateway.example.com/v2/embed?tenant=a"),
        ("https://gateway.example.com/v2/embed?tenant=a", "https://gateway.example.com/v2/embed?tenant=a"),
    ],
)
def test_get_complete_url_resolves_the_embed_endpoint_from_cohere_api_base(
    monkeypatch: pytest.MonkeyPatch, cohere_api_base: str | None, expected_url: str
) -> None:
    if cohere_api_base is None:
        monkeypatch.delenv("COHERE_API_BASE", raising=False)
    else:
        monkeypatch.setenv("COHERE_API_BASE", cohere_api_base)
    url: Final = CohereEmbeddingConfig().get_complete_url(
        api_base=None,
        api_key=None,
        model="embed-english-v3.0",
        optional_params={},
        litellm_params={},
    )
    assert url == expected_url


@pytest.mark.parametrize(
    "api_base",
    [
        "https://gateway.example.com/gw/cohere-route",
        "https://gateway.example.com/api/cohere?code=abc",
        "https://gateway.example.com/cohere/v2/chat",
    ],
)
def test_get_complete_url_sends_an_explicit_api_base_as_is(monkeypatch: pytest.MonkeyPatch, api_base: str) -> None:
    monkeypatch.setenv("COHERE_API_BASE", "https://env-gateway.example.com")
    url: Final = CohereEmbeddingConfig().get_complete_url(
        api_base=api_base,
        api_key=None,
        model="embed-english-v3.0",
        optional_params={},
        litellm_params={},
    )
    assert url == api_base


@dataclasses.dataclass(frozen=True, slots=True)
class _VaultSecret:
    value: str


class _VaultAnsweringEveryName:
    def get_secret(self, secret_name: str) -> _VaultSecret:
        return _VaultSecret(value=f"https://vault-gateway.example.com/{secret_name}")


@pytest.mark.parametrize(
    ("env_cohere_api_base", "expected_url"),
    [
        (None, "https://api.cohere.ai/v2/embed"),
        ("https://env-gateway.example.com", "https://env-gateway.example.com/v2/embed"),
    ],
)
def test_get_complete_url_reads_cohere_api_base_from_the_environment_not_the_secret_manager(
    monkeypatch: pytest.MonkeyPatch, env_cohere_api_base: str | None, expected_url: str
) -> None:
    monkeypatch.setattr(litellm, "secret_manager_client", _VaultAnsweringEveryName())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.AZURE_KEY_VAULT)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    if env_cohere_api_base is None:
        monkeypatch.delenv("COHERE_API_BASE", raising=False)
    else:
        monkeypatch.setenv("COHERE_API_BASE", env_cohere_api_base)
    url: Final = CohereEmbeddingConfig().get_complete_url(
        api_base=None,
        api_key=None,
        model="embed-english-v3.0",
        optional_params={},
        litellm_params={},
    )
    assert url == expected_url
