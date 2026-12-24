import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import aembedding, embedding
from litellm.llms.azure_ai.embed.handler import _embedding_api_base

EMBEDDING_PAYLOAD = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 2, "total_tokens": 2},
}


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (
            "https://my-foundry.services.ai.azure.com",
            "https://my-foundry.services.ai.azure.com/models",
        ),
        (
            "https://my-foundry.services.ai.azure.com/",
            "https://my-foundry.services.ai.azure.com/models",
        ),
        (
            "https://my-foundry.services.ai.azure.com?api-version=2024-05-01-preview",
            "https://my-foundry.services.ai.azure.com/models?api-version=2024-05-01-preview",
        ),
        (
            "https://my-foundry.services.ai.azure.com/models",
            "https://my-foundry.services.ai.azure.com/models",
        ),
        (
            "https://my-foundry.services.ai.azure.com/openai/deployments/text-embedding-3-small",
            "https://my-foundry.services.ai.azure.com/openai/deployments/text-embedding-3-small",
        ),
        (
            "https://my-resource.openai.azure.com",
            "https://my-resource.openai.azure.com/openai/v1",
        ),
        (
            "https://my-resource.cognitiveservices.azure.com/openai/",
            "https://my-resource.cognitiveservices.azure.com/openai/v1",
        ),
        (
            "https://my-resource.openai.azure.com/openai/?api-version=2024-10-21",
            "https://my-resource.openai.azure.com/openai/v1",
        ),
        (
            "https://my-foundry.services.ai.azure.com/openai",
            "https://my-foundry.services.ai.azure.com/openai/v1",
        ),
        (
            "https://Mistral-serverless.eastus2.models.ai.azure.com",
            "https://Mistral-serverless.eastus2.models.ai.azure.com",
        ),
        (None, None),
    ],
)
def test_embedding_api_base(api_base, expected):
    assert _embedding_api_base(api_base) == expected


@pytest.mark.parametrize("text_input", [["hello world"], "hello world"], ids=["list", "bare-string"])
@respx.mock
def test_azure_ai_embedding_calls_foundry_models_route(text_input: str | list[str]) -> None:
    route = respx.post("https://my-foundry.services.ai.azure.com/models/embeddings").mock(
        return_value=httpx.Response(200, json=EMBEDDING_PAYLOAD)
    )

    response = embedding(
        model="azure_ai/text-embedding-3-small",
        input=text_input,
        api_base="https://my-foundry.services.ai.azure.com",
        api_key="fake-key",
    )

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["input"] == text_input
    assert [item["embedding"] for item in response.data] == [[0.1, 0.2]]


@pytest.mark.parametrize(
    "api_base",
    [
        "https://my-resource.openai.azure.com/openai/",
        "https://my-resource.openai.azure.com",
        "https://my-resource.cognitiveservices.azure.com",
        "https://my-resource.openai.azure.com/openai/?api-version=2024-10-21",
    ],
)
@respx.mock
def test_azure_ai_embedding_on_azure_openai_resource_calls_v1_route(api_base: str) -> None:
    host: Final = httpx.URL(api_base).host
    route: Final = respx.post(f"https://{host}/openai/v1/embeddings").mock(
        return_value=httpx.Response(200, json=EMBEDDING_PAYLOAD)
    )

    response: Final = embedding(
        model="azure_ai/embedding-deployment",
        input=["hello world"],
        api_base=api_base,
        api_key="fake-key",
    )

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["model"] == "embedding-deployment"
    assert [item["embedding"] for item in response.data] == [[0.1, 0.2]]


@pytest.mark.parametrize(
    "image_input",
    [["data:image/png;base64,aGVsbG8="], "data:image/png;base64,aGVsbG8="],
    ids=["list", "bare-string"],
)
@respx.mock
def test_azure_ai_cohere_image_embedding_calls_image_route(image_input: str | list[str]) -> None:
    route = respx.post("https://my-foundry.services.ai.azure.com/models/images/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                "model": "Cohere-embed-v3-multilingual",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
    )

    response = embedding(
        model="azure_ai/Cohere-embed-v3-multilingual",
        input=image_input,
        api_base="https://my-foundry.services.ai.azure.com",
        api_key="fake-key",
    )

    assert json.loads(route.calls.last.request.read()) == {
        "input": [{"image": "data:image/png;base64,aGVsbG8="}],
        "model": "Cohere-embed-v3-multilingual",
    }
    assert set(dict(response).keys()) == {"object", "data", "model", "usage"}
    assert response.data[0]["embedding"] == [0.1, 0.2]
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (2, 2)


@pytest.mark.parametrize(
    "api_base",
    [
        "https://my-resource.openai.azure.com/openai/",
        "https://my-resource.cognitiveservices.azure.com",
        "https://my-resource.openai.azure.com/openai/?api-version=2024-10-21",
    ],
)
@respx.mock
def test_azure_ai_cohere_image_embedding_on_azure_openai_resource_calls_models_image_route(api_base: str) -> None:
    host: Final = httpx.URL(api_base).host
    route: Final = respx.post(f"https://{host}/models/images/embeddings").mock(
        return_value=httpx.Response(200, json=EMBEDDING_PAYLOAD)
    )

    response: Final = embedding(
        model="azure_ai/embed-v-4-0",
        input=["data:image/png;base64,aGVsbG8="],
        api_base=api_base,
        api_key="fake-key",
    )

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["input"] == [{"image": "data:image/png;base64,aGVsbG8="}]
    assert [item["embedding"] for item in response.data] == [[0.1, 0.2]]


@pytest.mark.parametrize(
    ("bare_input", "route_path", "expected_body_input"),
    [
        ("hello world", "/models/embeddings", "hello world"),
        (
            "data:image/png;base64,aGVsbG8=",
            "/models/images/embeddings",
            [{"image": "data:image/png;base64,aGVsbG8="}],
        ),
    ],
    ids=["text", "image"],
)
@pytest.mark.asyncio
@respx.mock
async def test_azure_ai_aembedding_bare_string_goes_to_its_route_as_sent(
    bare_input: str, route_path: str, expected_body_input: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = respx.post(f"https://my-foundry.services.ai.azure.com{route_path}").mock(
        return_value=httpx.Response(200, json=EMBEDDING_PAYLOAD)
    )

    response: Final = await aembedding(
        model="azure_ai/Cohere-embed-v3-multilingual",
        input=bare_input,
        api_base="https://my-foundry.services.ai.azure.com",
        api_key="fake-key",
    )

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["input"] == expected_body_input
    assert [item["embedding"] for item in response.data] == [[0.1, 0.2]]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
@respx.mock
async def test_azure_ai_mixed_image_and_text_embeds_each_on_its_own_route(
    use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    image: Final = "data:image/png;base64,aGVsbG8="
    image_route: Final = respx.post("https://my-foundry.services.ai.azure.com/models/images/embeddings").mock(
        return_value=httpx.Response(
            200,
            headers={"num_tokens": "44", "x-ratelimit-remaining-tokens": "900"},
            json={
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                "model": "embed-v-4-0",
                "usage": {"prompt_tokens": 44, "total_tokens": 44},
            },
        )
    )
    text_route: Final = respx.post("https://my-foundry.services.ai.azure.com/models/embeddings").mock(
        return_value=httpx.Response(
            200,
            headers={"num_tokens": "16", "x-ratelimit-remaining-tokens": "950"},
            json={
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.3, 0.4], "index": 0}],
                "model": "embed-v-4-0",
                "usage": {"prompt_tokens": 16, "total_tokens": 16},
            },
        )
    )
    request: Final = {
        "model": "azure_ai/embed-v-4-0",
        "input": [image, "hello world"],
        "api_base": "https://my-foundry.services.ai.azure.com",
        "api_key": "fake-key",
    }

    response: Final = await aembedding(**request) if use_async else embedding(**request)

    assert json.loads(image_route.calls.last.request.content)["input"] == [{"image": image}]
    assert json.loads(text_route.calls.last.request.content)["input"] == ["hello world"]
    assert [(item["index"], item["embedding"]) for item in response.data] == [(0, [0.1, 0.2]), (1, [0.3, 0.4])]
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (60, 60)
    headers: Final = response._hidden_params["additional_headers"]
    assert (headers["llm_provider-num_tokens"], headers["x-ratelimit-remaining-tokens"]) == ("60", "900")


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
@respx.mock
async def test_azure_ai_image_embedding_on_a_text_only_deployment_is_a_bad_request(
    use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = respx.post("https://my-foundry.services.ai.azure.com/models/images/embeddings").mock(
        return_value=httpx.Response(
            200,
            headers={
                "content-type": "application/grpc",
                "grpc-status": "12",
                "grpc-message": "Unrecognized endpoint (/v1/images/embeddings)",
            },
        )
    )
    request: Final = {
        "model": "azure_ai/text-embedding-3-small",
        "input": ["data:image/png;base64,aGVsbG8="],
        "api_base": "https://my-foundry.services.ai.azure.com",
        "api_key": "fake-key",
    }

    with pytest.raises(litellm.BadRequestError, match="does not support image embeddings") as error:
        _ = await aembedding(**request) if use_async else embedding(**request)

    assert error.value.status_code == 400
    assert route.call_count == 1


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("embedding_input", "route_path"),
    [("hello world", "/models/embeddings"), ("data:image/png;base64,aGVsbG8=", "/models/images/embeddings")],
    ids=["text", "image"],
)
@pytest.mark.asyncio
@respx.mock
async def test_azure_ai_embedding_with_a_non_ascii_api_key_maps_to_authentication_error(
    use_async: bool, embedding_input: str, route_path: str
) -> None:
    route: Final = respx.post(f"https://my-foundry.services.ai.azure.com{route_path}").mock(
        return_value=httpx.Response(200, json={})
    )
    api_key: Final = "pasted-text-with-ö-in-it"
    request: Final = {
        "model": "azure_ai/Cohere-embed-v3-multilingual",
        "input": [embedding_input],
        "api_base": "https://my-foundry.services.ai.azure.com",
        "api_key": api_key,
        "max_retries": 0,
    }

    with pytest.raises(litellm.AuthenticationError) as error:
        _ = await aembedding(**request) if use_async else embedding(**request)

    assert error.value.status_code == 401
    assert "api_key contains a non-ASCII character at position 17 (counting from 0)" in str(error.value)
    assert api_key not in str(error.value)
    assert not route.called
