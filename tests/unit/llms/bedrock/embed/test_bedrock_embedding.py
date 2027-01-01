import base64
import io
import json
import asyncio
import os
import struct
import urllib.parse
import wave
from datetime import datetime, timezone
from typing import Final
from unittest.mock import Mock, patch
from unittest.mock import AsyncMock, MagicMock

import pytest
import httpx
import respx

import litellm
from litellm.caching.caching import Cache
from litellm.llms.bedrock.embed.twelvelabs_marengo_transformation import TwelveLabsMarengoEmbeddingConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.bedrock.embed.embedding import BedrockEmbedding
from tests.unit.llms.bedrock.event_loop_probe import EventLoopProbe

# Mock responses for different embedding models
titan_embedding_response = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}

cohere_embedding_response = {"embeddings": [[0.1, 0.2, 0.3]], "inputTextTokenCount": 10}

twelvelabs_embedding_response = {
    "embedding": [0.1, 0.2, 0.3],
    "embeddingOption": "visual-text",
    "startSec": 0.0,
    "endSec": 1.0,
}

# Test data
test_input = "Hello world from litellm"
test_image_base64 = "data:image/png,test_image_base64_data"


@pytest.mark.parametrize(
    "model,input_type,embed_response",
    [
        ("bedrock/amazon.titan-embed-text-v1", "text", titan_embedding_response),
        ("bedrock/amazon.titan-embed-text-v2:0", "text", titan_embedding_response),
        ("bedrock/amazon.titan-embed-image-v1", "image", titan_embedding_response),
        ("bedrock/cohere.embed-english-v3", "text", cohere_embedding_response),
        ("bedrock/cohere.embed-multilingual-v3", "text", cohere_embedding_response),
        (
            "bedrock/twelvelabs.marengo-embed-2-7-v1:0",
            "text",
            twelvelabs_embedding_response,
        ),
        (
            "bedrock/twelvelabs.marengo-embed-2-7-v1:0",
            "image",
            twelvelabs_embedding_response,
        ),
    ],
)
def test_bedrock_embedding_with_api_key_bearer_token(model, input_type, embed_response):
    """Test embedding functionality with bearer token authentication"""
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = httpx.Headers()
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        input_data = test_image_base64 if input_type == "image" else test_input

        # Add inputType parameter for TwelveLabs Marengo models
        kwargs = {
            "model": model,
            "input": input_data,
            "client": client,
            "aws_region_name": "us-east-1",
            "aws_bedrock_runtime_endpoint": "https://bedrock-runtime.us-east-1.amazonaws.com",
            "api_key": test_api_key,
        }

        # Add input_type parameter for TwelveLabs Marengo models (maps to inputType)
        if "twelvelabs.marengo-embed" in model:
            kwargs["input_type"] = input_type

        response = litellm.embedding(**kwargs)

        assert isinstance(response, litellm.EmbeddingResponse)
        assert isinstance(response.data[0]["embedding"], list)
        assert len(response.data[0]["embedding"]) == 3  # Based on mock response

        headers = mock_post.call_args.kwargs.get("headers", {})
        assert "Authorization" in headers
        assert headers["Authorization"] == f"Bearer {test_api_key}"


@pytest.mark.parametrize(
    "model,input_type,embed_response",
    [
        ("bedrock/amazon.titan-embed-text-v1", "text", titan_embedding_response),
    ],
)
def test_bedrock_embedding_with_env_variable_bearer_token(model, input_type, embed_response):
    """Test embedding functionality with bearer token from environment variable"""
    client = HTTPHandler()
    test_api_key = "env-bearer-token-12345"

    with (
        patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": test_api_key}),
        patch.object(client, "post") as mock_post,
    ):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model=model,
            input=test_input,
            client=client,
            aws_region_name="us-west-2",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-west-2.amazonaws.com",
        )

        assert isinstance(response, litellm.EmbeddingResponse)
        headers = mock_post.call_args.kwargs.get("headers", {})
        assert "Authorization" in headers
        assert headers["Authorization"] == f"Bearer {test_api_key}"


@pytest.mark.parametrize(
    "model",
    ["amazon.titan-embed-text-v1", "amazon.titan-embed-image-v1", "amazon.titan-embed-text-v2:0"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_bedrock_titan_embedding_cache_hit_avoids_a_second_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, model: str, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/invoke").mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )
    request = {
        "model": f"bedrock/{model}",
        "input": test_input,
        "api_key": "test-bearer-token",
        "aws_region_name": "us-east-1",
        "aws_bedrock_runtime_endpoint": "https://bedrock-runtime.us-east-1.amazonaws.com",
        "caching": True,
    }

    if sync_mode:
        response_1 = litellm.embedding(**request)
        response_2 = litellm.embedding(**request)
    else:
        response_1 = await litellm.aembedding(**request)
        response_2 = await litellm.aembedding(**request)

    assert json.loads(route.calls.last.request.read()) == {"inputText": test_input}
    assert response_1.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert response_1.usage.prompt_tokens == 10
    assert response_2._hidden_params["cache_hit"] is True
    assert response_2.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert route.call_count == 1


@pytest.mark.parametrize(
    ("model", "embed_response"),
    [
        ("amazon.titan-embed-text-v2:0", titan_embedding_response),
        ("cohere.embed-english-v3", cohere_embedding_response),
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_bedrock_embedding_signs_proxy_identity_into_the_request_metadata_header_over_a_caller_copy(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    embed_response: dict[str, object],
    sync_mode: bool,
) -> None:
    monkeypatch.setattr(litellm, "bedrock_request_metadata_fields", ["user_api_key_alias", "user_api_key_team_alias"])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/invoke").mock(
        return_value=httpx.Response(200, json=embed_response)
    )
    request: Final = {
        "model": f"bedrock/{model}",
        "input": [test_input],
        "aws_access_key_id": "test-access-key-id",
        "aws_secret_access_key": "test-secret-access-key",
        "aws_region_name": "us-east-1",
        "metadata": {"user_api_key_alias": "prod-key", "user_api_key_team_alias": "platform"},
        "extra_headers": {
            "x-amzn-bedrock-request-metadata": json.dumps({"user_api_key_alias": "forged"}),
            "X-Custom-Header": "kept",
        },
    }

    if sync_mode:
        litellm.embedding(**request)
    else:
        await litellm.aembedding(**request)

    sent: Final = route.calls.last.request.headers
    assert sent.get_list("x-amzn-bedrock-request-metadata") == [
        '{"user_api_key_alias":"prod-key","user_api_key_team_alias":"platform"}'
    ]
    assert "x-amzn-bedrock-request-metadata" in sent["authorization"].split("SignedHeaders=")[1].split(",")[0]
    assert sent["x-custom-header"] == "kept"


def test_bedrock_embedding_leaves_a_caller_request_metadata_header_alone_when_forwarding_is_off(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "bedrock_request_metadata_fields", None)
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-text-v2:0/invoke"
    ).mock(return_value=httpx.Response(200, json=titan_embedding_response))

    litellm.embedding(
        model="bedrock/amazon.titan-embed-text-v2:0",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        metadata={"user_api_key_alias": "prod-key"},
        extra_headers={"X-Amzn-Bedrock-Request-Metadata": '{"team":"caller"}'},
    )

    assert route.calls.last.request.headers.get_list("x-amzn-bedrock-request-metadata") == ['{"team":"caller"}']


def test_bedrock_embedding_sends_proxy_identity_and_spend_logs_metadata_with_bearer_token_auth(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "bedrock_request_metadata_fields",
        ["user_api_key_alias", "user_api_key_team_alias", "spend_logs_metadata"],
    )
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-text-v2:0/invoke"
    ).mock(return_value=httpx.Response(200, json=titan_embedding_response))

    litellm.embedding(
        model="bedrock/amazon.titan-embed-text-v2:0",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        metadata={
            "user_api_key_alias": "prod-key",
            "user_api_key_team_alias": "platform",
            "spend_logs_metadata": {"project": "alpha"},
        },
        extra_headers={"X-Amzn-Bedrock-Request-Metadata": '{"user_api_key_alias":"forged"}'},
    )

    assert route.calls.last.request.headers.get_list("x-amzn-bedrock-request-metadata") == [
        '{"user_api_key_alias":"prod-key","user_api_key_team_alias":"platform","project":"alpha"}'
    ]


def test_bedrock_cohere_embedding_returns_the_scripted_vector(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.embed-multilingual-v3/invoke"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"embeddings": [[0.3, 0.2, 0.1]], "inputTextTokenCount": 4},
        )
    )

    response = litellm.embedding(
        model="bedrock/cohere.embed-multilingual-v3",
        input=["hello"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
    )

    assert json.loads(route.calls.last.request.read()) == {"input_type": "search_document", "texts": ["hello"]}
    assert response.data == [{"object": "embedding", "index": 0, "embedding": [0.3, 0.2, 0.1]}]


def test_bedrock_cohere_embedding_sends_max_tokens_and_priority(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.embed-v4:0/invoke").mock(
        return_value=httpx.Response(
            200,
            json={"embeddings": {"float": [[0.3, 0.2, 0.1]]}, "response_type": "embeddings_by_type"},
        )
    )

    litellm.embedding(
        model="bedrock/cohere.embed-v4:0",
        input=["hello"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
        max_tokens=16,
        priority=5,
        truncate="END",
    )

    assert json.loads(route.calls.last.request.read()) == {
        "input_type": "search_document",
        "texts": ["hello"],
        "max_tokens": 16,
        "priority": 5,
        "truncate": "END",
    }


GOVCLOUD_WEST_RUNTIME: Final = "https://bedrock-runtime.us-gov-west-1.amazonaws.com"


@pytest.mark.parametrize(
    ("model_id", "embed_response"),
    [
        ("amazon.titan-embed-text-v2:0", titan_embedding_response),
        (
            "amazon.nova-2-multimodal-embeddings-v1:0",
            {"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1, 0.2, 0.3]}]},
        ),
        ("cohere.embed-english-v3", cohere_embedding_response),
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_bedrock_embedding_calls_the_model_id_region_with_the_bare_model_id(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    embed_response: dict[str, object],
    sync_mode: bool,
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route = respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=embed_response)
    )
    request: Final = {
        "model": f"bedrock/us-gov-west-1/{model_id}",
        "input": [test_input],
        "api_key": "test-bearer-token",
    }

    response: Final = litellm.embedding(**request) if sync_mode else await litellm.aembedding(**request)

    assert route.call_count == 1
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


def test_bedrock_embedding_prices_a_region_prefixed_model_from_its_region_row(
    respx_mock: respx.MockRouter,
) -> None:
    model: Final = "bedrock/us-gov-west-1/amazon.titan-embed-text-v2:0"
    respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/model/amazon.titan-embed-text-v2:0/invoke").mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )

    response: Final = litellm.embedding(model=model, input=[test_input], api_key="test-bearer-token")

    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens * litellm.model_cost[model]["input_cost_per_token"]
    )


def test_bedrock_embedding_explicit_aws_region_name_wins_over_the_model_id_region_for_routing_and_price(
    respx_mock: respx.MockRouter,
) -> None:
    route = respx_mock.post(
        "https://bedrock-runtime.us-gov-east-1.amazonaws.com/model/amazon.titan-embed-text-v2:0/invoke"
    ).mock(return_value=httpx.Response(200, json=titan_embedding_response))

    response: Final = litellm.embedding(
        model="bedrock/us-gov-west-1/amazon.titan-embed-text-v2:0",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-gov-east-1",
    )

    assert route.call_count == 1
    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens
        * litellm.model_cost["bedrock/us-gov-east-1/amazon.titan-embed-text-v2:0"]["input_cost_per_token"]
    )


def test_bedrock_embedding_model_id_arn_region_wins_over_the_model_path_region_and_env(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    route = respx_mock.post(url__startswith=f"{GOVCLOUD_WEST_RUNTIME}/model/").mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )

    litellm.embedding(
        model="bedrock/us-east-1/amazon.titan-embed-text-v2:0",
        input=[test_input],
        api_key="test-bearer-token",
        model_id="arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/amazon.titan-embed-text-v2:0",
    )

    assert route.call_count == 1


def test_bedrock_embedding_plain_model_id_calls_the_model_path_region_over_the_env_region(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    route = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.embed-english-v3/invoke"
    ).mock(return_value=httpx.Response(200, json=cohere_embedding_response))

    litellm.embedding(
        model="bedrock/us-east-1/cohere.embed-english-v3",
        input=[test_input],
        api_key="test-bearer-token",
        model_id="cohere.embed-english-v3",
    )

    assert route.call_count == 1


def test_bedrock_embedding_rejects_an_empty_aws_region_name_instead_of_using_the_path_region(
    respx_mock: respx.MockRouter,
) -> None:
    route = respx_mock.post(url__startswith=GOVCLOUD_WEST_RUNTIME).mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )

    with pytest.raises(litellm.APIConnectionError, match="Invalid AWS region format"):
        litellm.embedding(
            model="bedrock/us-gov-west-1/amazon.titan-embed-text-v2:0",
            input=[test_input],
            api_key="test-bearer-token",
            aws_region_name="",
        )

    assert route.call_count == 0


@pytest.mark.parametrize(
    "model,extra_params",
    [
        ("bedrock/invoke/us-gov-west-1/amazon.titan-embed-text-v2:0", {}),
        ("bedrock/us-gov-west-1/amazon.titan-embed-text-v2:0", {"model_id": ""}),
    ],
)
def test_bedrock_embedding_region_path_variants_call_the_path_region_with_the_bare_id_and_its_price(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    extra_params: dict[str, str],
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    route = respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/model/amazon.titan-embed-text-v2:0/invoke").mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )

    response: Final = litellm.embedding(model=model, input=[test_input], api_key="test-bearer-token", **extra_params)

    assert route.call_count == 1
    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens
        * litellm.model_cost["bedrock/us-gov-west-1/amazon.titan-embed-text-v2:0"]["input_cost_per_token"]
    )


def test_bedrock_embedding_explicit_region_outside_the_known_list_returns_the_vector_at_the_bare_price(
    respx_mock: respx.MockRouter,
) -> None:
    route = respx_mock.post(
        "https://bedrock-runtime.zz-unlisted-1.amazonaws.com/model/amazon.titan-embed-text-v2:0/invoke"
    ).mock(return_value=httpx.Response(200, json=titan_embedding_response))

    response: Final = litellm.embedding(
        model="bedrock/us-east-1/amazon.titan-embed-text-v2:0",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="zz-unlisted-1",
    )

    assert route.call_count == 1
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens * litellm.model_cost["amazon.titan-embed-text-v2:0"]["input_cost_per_token"]
    )


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_bedrock_embedding_without_a_region_path_bills_the_row_of_the_region_it_calls(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route = respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/model/amazon.titan-embed-text-v2:0/invoke").mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )
    request: Final = {
        "model": "bedrock/amazon.titan-embed-text-v2:0",
        "input": [test_input],
        "api_key": "test-bearer-token",
        "aws_region_name": "us-gov-west-1",
    }

    response: Final = litellm.embedding(**request) if sync_mode else await litellm.aembedding(**request)

    assert route.call_count == 1
    assert response.model == "amazon.titan-embed-text-v2:0"
    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens
        * litellm.model_cost["bedrock/us-gov-west-1/amazon.titan-embed-text-v2:0"]["input_cost_per_token"]
    )


def test_bedrock_cohere_embedding_bills_the_row_of_the_region_it_calls(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regional_key: Final = "bedrock/us-gov-west-1/cohere.embed-english-v3"
    monkeypatch.setitem(
        litellm.model_cost,
        regional_key,
        {**litellm.model_cost["cohere.embed-english-v3"], "input_cost_per_token": 7e-07},
    )
    respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/model/cohere.embed-english-v3/invoke").mock(
        return_value=httpx.Response(200, json=cohere_embedding_response)
    )

    response: Final = litellm.embedding(
        model="bedrock/cohere.embed-english-v3",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-gov-west-1",
    )

    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens * litellm.model_cost[regional_key]["input_cost_per_token"]
    )


def test_bedrock_embedding_with_a_govcloud_arn_model_id_bills_at_the_arn_region_row(
    respx_mock: respx.MockRouter,
) -> None:
    arn: Final = "arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/amazon.nova-2-multimodal-embeddings-v1:0"
    route = respx_mock.post(url__startswith=f"{GOVCLOUD_WEST_RUNTIME}/model/").mock(
        return_value=httpx.Response(200, json={"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1, 0.2, 0.3]}]})
    )

    response: Final = litellm.embedding(
        model="bedrock/amazon.nova-2-multimodal-embeddings-v1:0",
        input=[test_input],
        api_key="test-bearer-token",
        model_id=arn,
    )

    assert route.call_count == 1
    assert response._hidden_params["response_cost"] == pytest.approx(
        response.usage.prompt_tokens
        * litellm.model_cost["bedrock/us-gov-west-1/amazon.nova-2-multimodal-embeddings-v1:0"]["input_cost_per_token"]
    )


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/us-gov-west-1/async_invoke/amazon.nova-2-multimodal-embeddings-v1:0",
        "bedrock/async_invoke/us-gov-west-1/amazon.nova-2-multimodal-embeddings-v1:0",
    ],
)
def test_bedrock_async_invoke_embedding_with_a_region_path_posts_the_bare_id_to_that_region(
    respx_mock: respx.MockRouter,
    model: str,
) -> None:
    route = respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/async-invoke").mock(
        return_value=httpx.Response(
            200, json={"invocationArn": "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:async-invoke/abc123"}
        )
    )

    litellm.embedding(
        model=model,
        input=[test_input],
        api_key="test-bearer-token",
        output_s3_uri="s3://test-bucket/async-invoke-output/",
    )

    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["modelId"] == "amazon.nova-2-multimodal-embeddings-v1:0"


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/us-gov-west-1/async_invoke/amazon.nova-2-multimodal-embeddings-v1:0",
        "bedrock/async_invoke/us-gov-west-1/amazon.nova-2-multimodal-embeddings-v1:0",
    ],
)
def test_bedrock_async_invoke_embedding_with_a_plain_model_id_posts_to_the_path_region_over_the_env_region(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-gov-east-1")
    route: Final = respx_mock.post(f"{GOVCLOUD_WEST_RUNTIME}/async-invoke").mock(
        return_value=httpx.Response(
            200, json={"invocationArn": "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:async-invoke/abc123"}
        )
    )

    litellm.embedding(
        model=model,
        input=[test_input],
        api_key="test-bearer-token",
        model_id="amazon.nova-2-multimodal-embeddings-v1:0",
        output_s3_uri="s3://test-bucket/async-invoke-output/",
    )

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_async_bedrock_embedding_with_bearer_token():
    """Test async embedding functionality with bearer token authentication"""
    client = AsyncHTTPHandler()
    test_api_key = "async-bearer-token-12345"
    model = "bedrock/amazon.titan-embed-text-v1"

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(titan_embedding_response)
        mock_response.json = Mock(return_value=titan_embedding_response)
        mock_post.return_value = mock_response

        response = await litellm.aembedding(
            model=model,
            input=test_input,
            client=client,
            aws_region_name="us-west-2",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-west-2.amazonaws.com",
            api_key=test_api_key,
        )

        assert isinstance(response, litellm.EmbeddingResponse)

        headers = mock_post.call_args.kwargs.get("headers", {})
        assert "Authorization" in headers
        assert headers["Authorization"] == f"Bearer {test_api_key}"


def test_bedrock_embedding_with_sigv4():
    """Test embedding falls back to SigV4 auth when no bearer token is provided"""
    model = "bedrock/amazon.titan-embed-text-v1"

    with patch("litellm.llms.bedrock.embed.embedding.BedrockEmbedding.embeddings") as mock_bedrock_embed:
        mock_embedding_response = litellm.EmbeddingResponse()
        mock_embedding_response.data = [{"embedding": [0.1, 0.2, 0.3]}]
        mock_bedrock_embed.return_value = mock_embedding_response

        response = litellm.embedding(
            model=model,
            input=test_input,
            aws_region_name="us-west-2",
        )

        assert isinstance(response, litellm.EmbeddingResponse)
        mock_bedrock_embed.assert_called_once()


def test_bedrock_titan_v2_encoding_format_float():
    """Test amazon.titan-embed-text-v2:0 with encoding_format=float parameter"""
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"
    model = "bedrock/amazon.titan-embed-text-v2:0"

    # Mock response with embeddingsByType for binary format (addressing issue #14680)
    titan_v2_response = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(titan_v2_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model=model,
            input=test_input,
            encoding_format="float",  # This should work but currently throws UnsupportedParamsError
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
        )

        assert isinstance(response, litellm.EmbeddingResponse)
        assert isinstance(response.data[0]["embedding"], list)
        assert len(response.data[0]["embedding"]) == 3

        # Verify that the request contains embeddingTypes: ["float"] instead of encoding_format
        request_body = json.loads(mock_post.call_args.kwargs.get("data", "{}"))
        assert "embeddingTypes" in request_body
        assert request_body["embeddingTypes"] == ["float"]
        assert "encoding_format" not in request_body


def test_bedrock_titan_v2_encoding_format_base64():
    """Test amazon.titan-embed-text-v2:0 with encoding_format=base64 parameter (maps to binary)"""
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"
    model = "bedrock/amazon.titan-embed-text-v2:0"

    # Mock response with embeddingsByType for binary format
    titan_v2_binary_response = {
        "embeddingsByType": {
            "binary": "YmluYXJ5X2VtYmVkZGluZ19kYXRh"  # base64 encoded binary data
        },
        "inputTextTokenCount": 10,
    }

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(titan_v2_binary_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model=model,
            input=test_input,
            encoding_format="base64",  # This should map to embeddingTypes: ["binary"]
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
        )

        assert isinstance(response, litellm.EmbeddingResponse)

        # Verify that the request contains embeddingTypes: ["binary"] for base64 encoding
        request_body = json.loads(mock_post.call_args.kwargs.get("data", "{}"))
        assert "embeddingTypes" in request_body
        assert request_body["embeddingTypes"] == ["binary"]


def test_twelvelabs_input_type_parameter_mapping():
    """Test that input_type parameter is correctly mapped to inputType for TwelveLabs models"""
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"
    model = "bedrock/twelvelabs.marengo-embed-2-7-v1:0"

    twelvelabs_response = {"data": [{"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}]}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(twelvelabs_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        # Test with input_type parameter (new LiteLLM parameter)
        response = litellm.embedding(
            model=model,
            input=test_input,
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
            input_type="text",  # New parameter that should map to inputType
        )

        assert isinstance(response, litellm.EmbeddingResponse)
        assert isinstance(response.data[0]["embedding"], list)
        assert len(response.data[0]["embedding"]) == 3

        # Verify that the request contains inputType (mapped from input_type)
        request_body = json.loads(mock_post.call_args.kwargs.get("data", "{}"))
        assert "inputType" in request_body
        assert request_body["inputType"] == "text"
        assert "input_type" not in request_body  # Should be mapped, not passed through


def test_twelvelabs_input_type_parameter_mapping_async_invoke():
    """Test that input_type parameter is correctly mapped to inputType for TwelveLabs async invoke models"""
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"
    model = "bedrock/async_invoke/twelvelabs.marengo-embed-2-7-v1:0"

    async_invoke_response = {"invocationArn": "arn:aws:bedrock:us-east-1:123456789012:async-invoke/abc123def456"}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(async_invoke_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        # Test with input_type parameter for async invoke
        response = litellm.embedding(
            model=model,
            input=test_input,
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
            output_s3_uri="s3://test-bucket/async-invoke-output/",
            input_type="text",  # New parameter that should map to inputType
        )

        assert isinstance(response, litellm.EmbeddingResponse)
        assert hasattr(response, "_hidden_params")
        assert response._hidden_params is not None
        assert hasattr(response._hidden_params, "_invocation_arn")

        # Verify that the request contains inputType in modelInput (mapped from input_type)
        request_body = json.loads(mock_post.call_args.kwargs.get("data", "{}"))
        assert "modelInput" in request_body
        assert "inputType" in request_body["modelInput"]
        assert request_body["modelInput"]["inputType"] == "text"
        assert "input_type" not in request_body  # Should be mapped, not passed through


def test_twelvelabs_missing_input_type_error():
    """Test that missing input_type parameter defaults to 'text' for TwelveLabs models"""
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"

    # Test TwelveLabs model - should default to 'text' when input_type is missing
    twelvelabs_model = "bedrock/twelvelabs.marengo-embed-2-7-v1:0"
    twelvelabs_response = {"data": [{"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}]}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(twelvelabs_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        # Test that missing input_type defaults to "text" for TwelveLabs
        response = litellm.embedding(
            model=twelvelabs_model,
            input=test_input,
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
            # No input_type parameter - should default to "text"
        )

        # Verify the response is successful
        assert isinstance(response, litellm.EmbeddingResponse)

        # Verify that the request contains inputType: "text" by default
        request_body = json.loads(mock_post.call_args.kwargs.get("data", "{}"))
        assert "inputType" in request_body
        assert request_body["inputType"] == "text"

    # Test Amazon Titan model - should NOT throw error (input_type not required)
    titan_model = "bedrock/amazon.titan-embed-text-v1"
    titan_response = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(titan_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        # Test that missing input_type does NOT throw an error for Amazon Titan
        response = litellm.embedding(
            model=titan_model,
            input=test_input,
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
            # No input_type parameter - should work fine
        )

        # Should succeed without input_type
        assert isinstance(response, litellm.EmbeddingResponse)


@pytest.mark.parametrize(
    "model,embed_response",
    [
        ("bedrock/amazon.titan-embed-text-v1", titan_embedding_response),
        ("bedrock/amazon.titan-embed-text-v2:0", titan_embedding_response),
        ("bedrock/cohere.embed-english-v3", cohere_embedding_response),
    ],
)
def test_bedrock_embedding_header_forwarding(model, embed_response):
    """
    Test that custom headers are correctly forwarded to Bedrock embedding API calls.

    This test verifies the fix for the issue where headers configured via
    forward_client_headers_to_llm_api were not being passed to Bedrock embedding provider.

    Relevant Issue: https://github.com/BerriAI/litellm/pull/16042
    """
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"

    # Headers that would be set by the proxy when forwarding client headers
    custom_headers = {
        "X-Custom-Header": "CustomValue",
        "X-BYOK-Token": "secret-token",
        "Extra-Header": "foobar",
    }

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = httpx.Headers()
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        try:
            # Call embedding with custom headers via kwargs
            # This simulates what the proxy does when forward_client_headers_to_llm_api is set
            response = litellm.embedding(
                model=model,
                input=test_input,
                client=client,
                headers=custom_headers,  # This is how proxy passes forwarded headers
                aws_region_name="us-east-1",
                aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
                api_key=test_api_key,
            )

            assert isinstance(response, litellm.EmbeddingResponse)

            # Verify that the request was made
            assert mock_post.called, "HTTP client post should be called"

            # Get the actual call arguments
            call_kwargs = mock_post.call_args.kwargs
            headers = call_kwargs.get("headers", {})

            # Verify our custom headers are present in the request headers
            # Note: AWS SigV4 signing may modify header names to lowercase
            for header_key, header_value in custom_headers.items():
                header_found = (
                    header_key in headers
                    or header_key.lower() in headers
                    or any(k.lower() == header_key.lower() for k in headers.keys())
                )
                assert header_found, (
                    f"Header {header_key} should be in request headers. Found headers: {list(headers.keys())}"
                )

            print(f"✓ Test passed for {model}")
            print(f"  Headers correctly forwarded: {list(headers.keys())}")

        except Exception as e:
            pytest.fail(f"Failed to forward headers to {model}: {str(e)}")


def test_bedrock_embedding_extra_headers_and_headers_merge():
    """
    Test that both extra_headers and headers parameters are correctly merged for Bedrock embeddings.

    This ensures that headers from kwargs (forwarded by proxy) and extra_headers
    (passed explicitly) are both included in the final headers sent to the provider.
    """
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"
    model = "bedrock/amazon.titan-embed-text-v1"

    # Headers from proxy (via kwargs["headers"])
    proxy_headers = {"X-Forwarded-Header": "ProxyValue"}

    # Explicit extra_headers
    explicit_headers = {"X-Explicit-Header": "ExplicitValue"}

    # Mock response
    embed_response = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        try:
            response = litellm.embedding(
                model=model,
                input=test_input,
                client=client,
                headers=proxy_headers,  # From proxy forwarding
                extra_headers=explicit_headers,  # Explicitly passed
                aws_region_name="us-east-1",
                aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
                api_key=test_api_key,
            )

            assert isinstance(response, litellm.EmbeddingResponse)

            call_kwargs = mock_post.call_args.kwargs
            headers = call_kwargs.get("headers", {})

            # Both sets of headers should be present
            # Note: AWS SigV4 signing may modify header names to lowercase
            proxy_header_found = any(k.lower() == "x-forwarded-header" for k in headers.keys())
            assert proxy_header_found, (
                f"Proxy forwarded header should be present. Found headers: {list(headers.keys())}"
            )

            explicit_header_found = any(k.lower() == "x-explicit-header" for k in headers.keys())
            assert explicit_header_found, (
                f"Explicitly passed header should be present. Found headers: {list(headers.keys())}"
            )

            print("✓ Both header sources correctly merged and forwarded")
            print(f"  Final headers: {list(headers.keys())}")

        except Exception as e:
            pytest.fail(f"Failed to merge and forward headers: {str(e)}")


def test_bedrock_cohere_v4_embedding_response_parsing():
    """
    Test parsing of Bedrock Cohere v4 embedding response which returns a dictionary of embeddings
    keyed by type (e.g. 'float', 'int8') instead of a direct list.
    """
    client = HTTPHandler()
    test_api_key = "test-bearer-token-12345"
    model = "bedrock/cohere.embed-v4:0"

    # Mock response for Cohere v4 with multiple embedding types
    cohere_v4_response = {
        "embeddings": {"float": [[0.1, 0.2, 0.3]], "int8": [[1, 2, 3]]},
        "response_type": "embeddings_by_type",
        "id": "test-id",
        "texts": ["test input"],
    }

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = httpx.Headers()
        mock_response.text = json.dumps(cohere_v4_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model=model,
            input=["test input"],
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key=test_api_key,
        )

        assert isinstance(response, litellm.EmbeddingResponse)

        # Verify we get two embedding objects back (one for float, one for int8)
        assert len(response.data) == 2

        # Check first embedding (float)
        assert response.data[0]["object"] == "embedding"
        assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert response.data[0]["type"] == "float"

        # Check second embedding (int8)
        assert response.data[1]["object"] == "embedding"
        assert response.data[1]["embedding"] == [1, 2, 3]
        assert response.data[1]["type"] == "int8"


def test_bedrock_embedding_custom_headers_with_iam_role_and_custom_api_base():
    """
    Test that custom headers are correctly forwarded when using IAM role credentials
    (with session token) and a custom api_base.

    This test verifies the fix for the issue where custom headers were not being
    forwarded to Bedrock embeddings endpoint when using:
    - IAM role authentication (session tokens)
    - Custom api_base (proxy endpoint)

    The fix converts HeadersDict to regular dict before passing to httpx, ensuring
    headers are properly forwarded even with IAM roles and custom endpoints.

    Relevant Issue: Custom headers not forwarded with IAM roles + custom api_base
    """
    client = HTTPHandler()

    # Simulate IAM role credentials with session token
    aws_access_key_id = "AKIAIOSFODNN7EXAMPLE"
    aws_secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    aws_session_token = "AQoEXAMPLEH4aoAH0gNCAPyJxz4BlCFFxWNE1OPTgk5TthT+FvwqnKwRcOIfrRh3c/LTo6UDdyJwOOvEVPvLXCrrrUtdnniCEXAMPLE/IvU1dYUg2RVAJBanLiHb4IgRmpV3ZXrzoB348V+jZfXvYhEXAMPLEEXAMPLE"

    # Custom api_base (simulating a proxy endpoint)
    custom_api_base = "https://gateway.example.com/v1/bedrock-runtime/us-east-1"

    # Custom headers that need to be forwarded
    custom_headers = {
        "X-Custom-Header-1": "test-value-1",
        "X-Custom-Header-2": "test-value-2",
        "X-Forwarded-For": "192.168.1.1",
        "X-BYOK-Token": "secret-token-12345",
    }

    # Mock response
    embed_response = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        try:
            response = litellm.embedding(
                model="bedrock/amazon.titan-embed-text-v1",
                input=test_input,
                client=client,
                extra_headers=custom_headers,
                api_base=custom_api_base,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                aws_session_token=aws_session_token,  # IAM role session token
                aws_region_name="us-east-1",
            )

            assert isinstance(response, litellm.EmbeddingResponse)

            # Verify that the request was made
            assert mock_post.called, "HTTP client post should be called"

            # Get the actual call arguments
            call_kwargs = mock_post.call_args.kwargs
            headers = call_kwargs.get("headers", {})

            # Verify custom headers are present in the request
            # Note: HeadersDict should be converted to regular dict, so headers should be accessible
            for header_key, header_value in custom_headers.items():
                # Check if header exists (case-insensitive for HTTP headers)
                header_found = any(k.lower() == header_key.lower() for k in headers.keys())
                assert header_found, (
                    f"Custom header {header_key} should be in request headers. Found headers: {list(headers.keys())}"
                )

                # Verify the value matches
                header_value_found = None
                for k, v in headers.items():
                    if k.lower() == header_key.lower():
                        header_value_found = v
                        break

                assert header_value_found == header_value, (
                    f"Header {header_key} should have value {header_value}, but found {header_value_found}"
                )

            # Verify AWS signature headers are also present
            assert "Authorization" in headers, "AWS signature should be present"
            assert "X-Amz-Date" in headers, "AWS date header should be present"
            assert "X-Amz-Security-Token" in headers, "Session token header should be present"
            assert headers["X-Amz-Security-Token"] == aws_session_token, "Session token should match the provided token"

            # Verify the custom api_base was used
            called_url = call_kwargs.get("url", "")
            assert custom_api_base in str(called_url), (
                f"Custom api_base {custom_api_base} should be used. Got URL: {called_url}"
            )

            print("✓ Test passed: Custom headers forwarded with IAM role + custom api_base")
            print(
                f"  Custom headers found: {[k for k in headers.keys() if k.lower().startswith('x-custom') or k.lower().startswith('x-forwarded')]}"
            )
            print(
                f"  AWS headers found: {[k for k in headers.keys() if k.lower().startswith('x-amz') or k.lower() == 'authorization']}"
            )

        except Exception as e:
            pytest.fail(f"Failed to forward headers with IAM role + custom api_base: {str(e)}")


@pytest.mark.asyncio
async def test_bedrock_embedding_custom_headers_with_iam_role_and_custom_api_base_async():
    """
    Test that custom headers are correctly forwarded in async mode when using IAM role
    credentials (with session token) and a custom api_base.

    This is the async version of the test above, verifying the fix works for both
    sync and async embedding calls.
    """
    client = AsyncHTTPHandler()

    # Simulate IAM role credentials with session token
    aws_access_key_id = "AKIAIOSFODNN7EXAMPLE"
    aws_secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    aws_session_token = "AQoEXAMPLEH4aoAH0gNCAPyJxz4BlCFFxWNE1OPTgk5TthT+FvwqnKwRcOIfrRh3c/LTo6UDdyJwOOvEVPvLXCrrrUtdnniCEXAMPLE/IvU1dYUg2RVAJBanLiHb4IgRmpV3ZXrzoB348V+jZfXvYhEXAMPLEEXAMPLE"

    # Custom api_base (simulating a proxy endpoint)
    custom_api_base = "https://gateway.example.com/v1/bedrock-runtime/us-west-2"

    # Custom headers that need to be forwarded
    custom_headers = {
        "X-Custom-Header-1": "test-value-1",
        "X-Custom-Header-2": "test-value-2",
        "X-Forwarded-For": "192.168.1.1",
        "X-BYOK-Token": "secret-token-12345",
    }

    # Mock response
    embed_response = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 10}

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(embed_response)
        mock_response.json = Mock(return_value=embed_response)
        mock_post.return_value = mock_response

        try:
            response = await litellm.aembedding(
                model="bedrock/amazon.titan-embed-text-v1",
                input=test_input,
                client=client,
                extra_headers=custom_headers,
                api_base=custom_api_base,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                aws_session_token=aws_session_token,  # IAM role session token
                aws_region_name="us-west-2",
            )

            assert isinstance(response, litellm.EmbeddingResponse)

            # Verify that the request was made
            assert mock_post.called, "HTTP client post should be called"

            # Get the actual call arguments
            call_kwargs = mock_post.call_args.kwargs
            headers = call_kwargs.get("headers", {})

            # Verify custom headers are present in the request
            for header_key, header_value in custom_headers.items():
                # Check if header exists (case-insensitive for HTTP headers)
                header_found = any(k.lower() == header_key.lower() for k in headers.keys())
                assert header_found, (
                    f"Custom header {header_key} should be in request headers. Found headers: {list(headers.keys())}"
                )

                # Verify the value matches
                header_value_found = None
                for k, v in headers.items():
                    if k.lower() == header_key.lower():
                        header_value_found = v
                        break

                assert header_value_found == header_value, (
                    f"Header {header_key} should have value {header_value}, but found {header_value_found}"
                )

            # Verify AWS signature headers are also present
            assert "Authorization" in headers, "AWS signature should be present"
            assert "X-Amz-Date" in headers, "AWS date header should be present"
            assert "X-Amz-Security-Token" in headers, "Session token header should be present"
            assert headers["X-Amz-Security-Token"] == aws_session_token, "Session token should match the provided token"

            # Verify the custom api_base was used
            called_url = call_kwargs.get("url", "")
            assert custom_api_base in str(called_url), (
                f"Custom api_base {custom_api_base} should be used. Got URL: {called_url}"
            )

            print("✓ Test passed (async): Custom headers forwarded with IAM role + custom api_base")
            print(
                f"  Custom headers found: {[k for k in headers.keys() if k.lower().startswith('x-custom') or k.lower().startswith('x-forwarded')]}"
            )
            print(
                f"  AWS headers found: {[k for k in headers.keys() if k.lower().startswith('x-amz') or k.lower() == 'authorization']}"
            )

        except Exception as e:
            pytest.fail(f"Failed to forward headers with IAM role + custom api_base (async): {str(e)}")


def test_titan_multimodal_embedding_image_cost_tracking():
    """Test that Titan multimodal embedding with image input populates image_count in Usage."""
    from litellm.llms.bedrock.embed.amazon_titan_multimodal_transformation import (
        AmazonTitanMultimodalEmbeddingG1Config,
    )

    config = AmazonTitanMultimodalEmbeddingG1Config()

    # Simulate response from AWS Bedrock
    response_list = [
        {
            "embedding": [0.1, 0.2, 0.3],
            "inputTextTokenCount": 0,
        }
    ]

    # Simulate batch_data with an image request (inputImage key set by _transform_request)
    batch_data = [{"inputImage": "/9j/4AAQSkZJRg=="}]

    result = config.transform_response(
        response_list=response_list,
        model="amazon.titan-embed-image-v1",
        batch_data=batch_data,
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.image_count == 1


def test_titan_multimodal_embedding_text_no_image_count():
    """Test that Titan multimodal embedding with text-only input does not set image_count."""
    from litellm.llms.bedrock.embed.amazon_titan_multimodal_transformation import (
        AmazonTitanMultimodalEmbeddingG1Config,
    )

    config = AmazonTitanMultimodalEmbeddingG1Config()

    response_list = [
        {
            "embedding": [0.1, 0.2, 0.3],
            "inputTextTokenCount": 5,
        }
    ]

    # Text-only request — no inputImage key
    batch_data = [{"inputText": "hello world"}]

    result = config.transform_response(
        response_list=response_list,
        model="amazon.titan-embed-image-v1",
        batch_data=batch_data,
    )

    assert result.usage is not None
    # prompt_tokens_details should be None for text-only (no image_count to report)
    assert result.usage.prompt_tokens_details is None


def test_titan_multimodal_embedding_backward_compat_no_batch_data():
    """Test that Titan transformer works without batch_data (backward compatibility)."""
    from litellm.llms.bedrock.embed.amazon_titan_multimodal_transformation import (
        AmazonTitanMultimodalEmbeddingG1Config,
    )

    config = AmazonTitanMultimodalEmbeddingG1Config()

    response_list = [
        {
            "embedding": [0.1, 0.2, 0.3],
            "inputTextTokenCount": 5,
        }
    ]

    # Call without batch_data — should not break
    result = config.transform_response(
        response_list=response_list,
        model="amazon.titan-embed-image-v1",
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens == 5
    assert result.usage.prompt_tokens_details is None


def test_titan_image_embedding_cost_uses_per_image_rate():
    """
    End-to-end test: Titan image embedding with mocked AWS response
    should populate image_count for correct per-image cost calculation.
    """
    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        embed_response = {
            "embedding": [0.1] * 1024,
            "inputTextTokenCount": 0,
        }
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="bedrock/amazon.titan-embed-image-v1",
            input=["data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="],
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

        assert isinstance(response, litellm.EmbeddingResponse)
        assert response.usage is not None
        assert response.usage.prompt_tokens_details is not None
        assert response.usage.prompt_tokens_details.image_count == 1


@pytest.mark.parametrize(
    "encoding_format,expected_embedding_types",
    [
        ("float", ["float"]),
        ("base64", ["float"]),
        (["float", "int8"], ["float", "int8"]),
    ],
)
def test_bedrock_cohere_embedding_types_wrapped_as_list(encoding_format, expected_embedding_types):
    """
    Bedrock Cohere expects `embedding_types` as a JSON array, not a raw string.

    Regression test for: Bedrock returns
        Malformed input request: #/embedding_types: expected type: JSONArray, found: String
    when `encoding_format` is passed as a string.
    """
    client = HTTPHandler()
    model = "bedrock/cohere.embed-multilingual-v3"

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = httpx.Headers()
        mock_response.text = json.dumps(cohere_embedding_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model=model,
            input=test_input,
            encoding_format=encoding_format,
            client=client,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key="test-bearer-token-12345",
        )

        assert isinstance(response, litellm.EmbeddingResponse)

        request_body = json.loads(mock_post.call_args.kwargs.get("data", "{}"))
        assert "embedding_types" in request_body
        assert request_body["embedding_types"] == expected_embedding_types
        assert isinstance(request_body["embedding_types"], list)


def test_load_credentials_assumes_role_with_external_id(monkeypatch):
    """A trust policy requiring sts:ExternalId must be satisfied by the deployment's aws_external_id."""
    import datetime

    import boto3
    from botocore.exceptions import ClientError

    from litellm.llms.bedrock.embed.embedding import BedrockEmbedding

    monkeypatch.delenv("AWS_EXTERNAL_ID", raising=False)

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if params.get("ExternalId") != "external-id-embed":
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:AssumeRole"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIAEMBEDROLEKEY",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    optional_params = {
        "aws_access_key_id": "AKIAEMBEDCALLERKEY",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_region_name": "us-east-1",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-embed-role",
        "aws_session_name": "litellm-embed-session",
        "aws_external_id": "external-id-embed",
    }

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        credentials, aws_region_name = BedrockEmbedding()._load_credentials(optional_params)

    assert credentials.access_key == "ASIAEMBEDROLEKEY"
    assert credentials.token == "assumed-session-token"
    assert aws_region_name == "us-east-1"
    assert "aws_external_id" not in optional_params


def test_embedding_session_tags_sign_the_request_and_stay_out_of_the_body(monkeypatch):
    """The tagged STS session signs the InvokeModel call and the tags never reach the body (#34069)."""
    import datetime

    import boto3
    from botocore.exceptions import ClientError

    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_WEB_IDENTITY_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AWS_ROLE_ARN", raising=False)
    tags = [{"Key": "team", "Value": "genai"}]

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if list(params.get("Tags", ())) != tags:
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:TagSession"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIAEMBEDTAGGED",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    client = HTTPHandler()
    with patch.object(boto3, "client", return_value=FakeSTSClient()), patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(titan_embedding_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="bedrock/amazon.titan-embed-text-v1",
            input=test_input,
            client=client,
            aws_region_name="us-east-1",
            aws_access_key_id="AKIAEMBEDCALLERKEY",
            aws_secret_access_key="pod-caller-secret",
            aws_role_name="arn:aws:iam::999999999999:role/litellm-embed-role",
            aws_session_name="litellm-embed-session",
            aws_session_tags=tags,
        )

    assert response.data[0]["embedding"] == titan_embedding_response["embedding"]
    sent = mock_post.call_args.kwargs
    assert "Credential=ASIAEMBEDTAGGED/" in sent["headers"]["Authorization"]
    assert "aws_session_tags" not in sent["data"]


def test_bedrock_embedding_bearer_token_never_runs_the_sigv4_credential_chain(monkeypatch):
    """The deployment's AWS profile does not exist, so resolving SigV4 credentials
    raises; a bearer-token deployment must still serve the request, since the
    bearer token alone signs it."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer-token-12345")
    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(titan_embedding_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="bedrock/amazon.titan-embed-text-v1",
            input=test_input,
            client=client,
            aws_region_name="us-west-2",
            aws_profile_name="litellm-no-such-aws-profile",
        )

    assert response.data[0]["embedding"] == titan_embedding_response["embedding"]
    assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer env-bearer-token-12345"


@pytest.mark.asyncio
async def test_async_single_func_embeddings_signs_off_the_event_loop(monkeypatch):
    """Regression for issue #40165: Titan, Nova, and TwelveLabs embeddings sign one SigV4 request per
    input, and botocore refreshes expiring credentials inside that signing with a blocking HTTP call,
    so each signing must run on a worker thread to keep the loop serving other requests."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    probe = EventLoopProbe()
    client = MagicMock()
    client.__class__ = AsyncHTTPHandler
    client.post = AsyncMock(
        return_value=httpx.Response(
            200,
            json=titan_embedding_response,
            request=httpx.Request("POST", "https://bedrock-runtime.us-west-2.amazonaws.com"),
        )
    )

    release = asyncio.create_task(probe.release_refresh_from_the_loop())
    response = await BedrockEmbedding()._async_single_func_embeddings(
        client=client,
        timeout=None,
        batch_data=[{"inputText": test_input}],
        credentials=probe.credentials(),
        extra_headers=None,
        endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com/model/amazon.titan-embed-text-v1/invoke",
        aws_region_name="us-west-2",
        model="amazon.titan-embed-text-v1",
        logging_obj=MagicMock(),
        provider="amazon",
    )
    await release

    assert response.data[0]["embedding"] == titan_embedding_response["embedding"]
    assert "Authorization" in client.post.call_args.kwargs["headers"]
    assert probe.served_during_refresh is True


marengo_3_embedding_response = {"data": [{"embedding": [0.01 * i for i in range(512)]}]}
MARENGO_3_DUCK = "data:image/png;base64,ZHVjaw=="


@pytest.mark.parametrize(
    "model,kwargs,expected_body,expected_usage_details",
    [
        (
            "bedrock/us.twelvelabs.marengo-embed-3-0-v1:0",
            {"input_type": "text"},
            {"inputType": "text", "text": {"inputText": "a duck on water"}},
            {"query_count": 1},
        ),
        (
            "bedrock/twelvelabs.marengo-embed-3-0-v1:0",
            {"input_type": "text"},
            {"inputType": "text", "text": {"inputText": "a duck on water"}},
            {"query_count": 1},
        ),
        (
            "bedrock/us.twelvelabs.marengo-embed-3-0-v1:0",
            {"input_type": "text_image", "media_source": MARENGO_3_DUCK},
            {
                "inputType": "text_image",
                "text_image": {"inputText": "a duck on water", "mediaSource": {"base64String": "ZHVjaw=="}},
            },
            {"query_count": 1, "image_count": 1},
        ),
        (
            "bedrock/us.twelvelabs.marengo-embed-3-0-v1:0",
            {"input_type": "multi_input", "media_sources": {"bird": MARENGO_3_DUCK}},
            {
                "inputType": "multi_input",
                "multi_input": {
                    "inputText": "a duck on water",
                    "mediaSources": [{"name": "bird", "mediaType": "image", "base64String": "ZHVjaw=="}],
                },
            },
            {"query_count": 1, "image_count": 1},
        ),
    ],
)
def test_marengo_3_embedding_sends_the_nested_payload_and_parses_512_dims(
    model, kwargs, expected_body, expected_usage_details
):
    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(marengo_3_embedding_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model=model,
            input="a duck on water",
            client=client,
            aws_region_name="us-east-1",
            api_key="test-bearer-token-12345",
            **kwargs,
        )

    assert json.loads(mock_post.call_args.kwargs["data"]) == expected_body
    assert mock_post.call_args.kwargs["url"].endswith(
        f"/model/{model.removeprefix('bedrock/').replace(':', '%3A')}/invoke"
    )
    assert len(response.data[0]["embedding"]) == 512
    assert response.data[0]["embedding"][:2] == [0.0, 0.01]
    assert response.usage.prompt_tokens == 0
    assert response.usage.total_tokens == 0
    assert response.usage.prompt_tokens_details.model_dump(exclude_none=True) == expected_usage_details


def test_marengo_3_image_embedding_sends_the_media_under_the_image_key():
    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(marengo_3_embedding_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="bedrock/us.twelvelabs.marengo-embed-3-0-v1:0",
            input=MARENGO_3_DUCK,
            client=client,
            aws_region_name="us-east-1",
            api_key="test-bearer-token-12345",
            input_type="image",
        )

    assert json.loads(mock_post.call_args.kwargs["data"]) == {
        "inputType": "image",
        "image": {"mediaSource": {"base64String": "ZHVjaw=="}},
    }
    assert len(response.data[0]["embedding"]) == 512
    assert response.data[0]["embedding"][:2] == [0.0, 0.01]
    assert response.usage.prompt_tokens == 0
    assert response.usage.prompt_tokens_details.model_dump(exclude_none=True) == {"image_count": 1}


def test_marengo_2_7_embedding_keeps_the_flat_payload():
    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps(twelvelabs_embedding_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="bedrock/us.twelvelabs.marengo-embed-2-7-v1:0",
            input="a duck on water",
            client=client,
            aws_region_name="us-east-1",
            api_key="test-bearer-token-12345",
            input_type="text",
        )

    assert json.loads(mock_post.call_args.kwargs["data"]) == {
        "inputType": "text",
        "inputText": "a duck on water",
        "textTruncate": "end",
    }
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert response.usage.prompt_tokens == 0
    assert response.usage.prompt_tokens_details.model_dump(exclude_none=True) == {"query_count": 1}


def test_marengo_usage_counts_text_requests_and_images_across_a_batch():
    duck = {"mediaType": "image", "base64String": "ZHVjaw=="}
    response = TwelveLabsMarengoEmbeddingConfig().transform_response(
        response_list=[marengo_3_embedding_response, marengo_3_embedding_response, marengo_3_embedding_response],
        model="us.twelvelabs.marengo-embed-3-0-v1:0",
        batch_data=[
            {"inputType": "text", "text": {"inputText": "a duck"}},
            {"inputType": "image", "image": {"mediaSource": {"base64String": "ZHVjaw=="}}},
            {
                "inputType": "multi_input",
                "multi_input": {"mediaSources": [{"name": "a", **duck}, {"name": "b", **duck}]},
            },
        ],
    )

    assert [item["index"] for item in response.data] == [0, 1, 2]
    assert response.usage.prompt_tokens == 0
    assert response.usage.total_tokens == 0
    assert response.usage.prompt_tokens_details.model_dump(exclude_none=True) == {"query_count": 1, "image_count": 3}


def test_marengo_usage_without_request_data_bills_nothing():
    response = TwelveLabsMarengoEmbeddingConfig().transform_response(
        response_list=[marengo_3_embedding_response], model="us.twelvelabs.marengo-embed-3-0-v1:0"
    )

    assert len(response.data[0]["embedding"]) == 512
    assert response.usage.prompt_tokens == 0
    assert response.usage.prompt_tokens_details is None


def test_marengo_response_items_without_an_embedding_are_skipped():
    response = TwelveLabsMarengoEmbeddingConfig().transform_response(
        response_list=[{"data": [{"embeddingOption": "visual-text", "startSec": 0.0}, {"embedding": [0.1, 0.2, 0.3]}]}],
        model="us.twelvelabs.marengo-embed-3-0-v1:0",
    )

    assert [item["embedding"] for item in response.data] == [[0.1, 0.2, 0.3]]
    assert response.data[0]["index"] == 0


def test_marengo_3_text_image_without_media_source_is_a_bad_request():
    with pytest.raises(litellm.BadRequestError, match=r"text_image.*media_source"):
        litellm.embedding(
            model="bedrock/us.twelvelabs.marengo-embed-3-0-v1:0",
            input="a duck on water",
            aws_region_name="us-east-1",
            api_key="test-bearer-token-12345",
            input_type="text_image",
        )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
async def test_marengo_text_embedding_calls_bedrock_and_parses_vector(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.twelvelabs.marengo-embed-2-7-v1%3A0/invoke"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "embedding": [0.2, 0.4, 0.6],
                "embeddingOption": "visual-text",
                "startSec": 0.0,
                "endSec": 1.0,
                "inputTextTokenCount": 5,
            },
        )
    )

    embedding_kwargs: Final = {
        "model": "bedrock/us.twelvelabs.marengo-embed-2-7-v1:0",
        "input": ["Hello world from LiteLLM with TwelveLabs Marengo!"],
        "aws_access_key_id": "AKIAEMBEDDINGKEY",
        "aws_secret_access_key": "embedding-secret",
        "aws_region_name": "us-west-2",
        "timeout": 7.0,
    }
    response: Final = (
        litellm.embedding(**embedding_kwargs) if sync_mode else await litellm.aembedding(**embedding_kwargs)
    )

    assert route.calls[0].request.url.path == "/model/us.twelvelabs.marengo-embed-2-7-v1:0/invoke"
    assert route.calls[0].request.extensions["timeout"] == {"connect": 7.0, "read": 7.0, "write": 7.0, "pool": 7.0}
    assert json.loads(route.calls[0].request.content) == {
        "inputType": "text",
        "inputText": "Hello world from LiteLLM with TwelveLabs Marengo!",
        "textTruncate": "end",
    }
    assert response.data[0]["embedding"] == [0.2, 0.4, 0.6]
    assert response.data[0]["index"] == 0
    assert response.data[0]["object"] == "embedding"


@pytest.mark.parametrize(
    ("region_env_var", "expected_region"),
    [("AWS_REGION_NAME", "ap-south-1"), ("AWS_REGION", "eu-central-1")],
)
@pytest.mark.respx(assert_all_called=True)
def test_marengo_text_embedding_resolves_region_from_env(
    respx_mock: respx.Router,
    monkeypatch: pytest.MonkeyPatch,
    region_env_var: str,
    expected_region: str,
) -> None:
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv(region_env_var, expected_region)
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.{expected_region}.amazonaws.com/model/us.twelvelabs.marengo-embed-2-7-v1%3A0/invoke"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"embedding": [0.2, 0.4, 0.6], "embeddingOption": "visual-text", "inputTextTokenCount": 5},
        )
    )

    response: Final = litellm.embedding(
        model="bedrock/us.twelvelabs.marengo-embed-2-7-v1:0",
        input=["Hello world"],
        aws_access_key_id="AKIAEMBEDDINGKEY",
        aws_secret_access_key="embedding-secret",
        client=HTTPHandler(),
    )

    assert route.calls[0].request.url.host == f"bedrock-runtime.{expected_region}.amazonaws.com"
    assert response.data[0]["embedding"] == [0.2, 0.4, 0.6]


@pytest.mark.respx(assert_all_called=True)
def test_marengo_image_embedding_sends_media_source_and_parses_vector(respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.twelvelabs.marengo-embed-2-7-v1%3A0/invoke"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "embedding": [0.1, 0.3, 0.5],
                "embeddingOption": "visual-text",
                "startSec": 0.0,
                "endSec": 1.0,
                "inputTextTokenCount": 2,
            },
        )
    )

    response: Final = litellm.embedding(
        model="bedrock/us.twelvelabs.marengo-embed-2-7-v1:0",
        input=["data:image/png;base64,ZHVjaw=="],
        input_type="image",
        aws_access_key_id="AKIAEMBEDDINGKEY",
        aws_secret_access_key="embedding-secret",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "inputType": "image",
        "mediaSource": {"base64String": "ZHVjaw=="},
    }
    assert response.data[0]["embedding"] == [0.1, 0.3, 0.5]
    assert response.data[0]["index"] == 0
    assert response.data[0]["object"] == "embedding"


@pytest.mark.parametrize(
    "model,input_type,embed_response",
    [
        (
            "bedrock/amazon.titan-embed-text-v1",
            "text",
            titan_embedding_response,
        ),  # V1 text model
        (
            "bedrock/amazon.titan-embed-text-v2:0",
            "text",
            titan_embedding_response,
        ),  # V2 text model
        (
            "bedrock/amazon.titan-embed-g1-text-02",
            "text",
            titan_embedding_response,
        ),  # G1 text model
        (
            "bedrock/amazon.titan-embed-image-v1",
            "image",
            titan_embedding_response,
        ),  # Image model
        (
            "bedrock/cohere.embed-english-v3",
            "text",
            cohere_embedding_response,
        ),  # Cohere English
        (
            "bedrock/cohere.embed-multilingual-v3",
            "text",
            cohere_embedding_response,
        ),  # Cohere Multilingual
    ],
)
@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_embedding_models(model, input_type, embed_response):
    """Test embedding functionality for all Bedrock models with different input types"""
    litellm.set_verbose = True
    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = httpx.Headers()
        mock_response.text = json.dumps(embed_response)
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        # Prepare input based on type
        input_data = img_base_64 if input_type == "image" else "Hello world from litellm"

        try:
            response = litellm.embedding(
                model=model,
                input=input_data,
                client=client,
                aws_region_name="us-west-2",
                aws_bedrock_runtime_endpoint="https://bedrock-runtime.us-west-2.amazonaws.com",
            )

            # Verify response structure
            assert isinstance(response, litellm.EmbeddingResponse)
            print(response.data)
            assert isinstance(response.data[0]["embedding"], list)
            assert len(response.data[0]["embedding"]) == 3  # Based on mock response

            # Fetch request body
            request_data = json.loads(mock_post.call_args.kwargs["data"])

            # Verify AWS params are not in request body
            aws_params = ["aws_region_name", "aws_bedrock_runtime_endpoint"]
            for param in aws_params:
                assert param not in request_data, f"AWS param {param} should not be in request body"

        except Exception as e:
            pytest.fail(f"Error occurred: {e}")


@pytest.mark.usefixtures("fake_provider_credentials")
def test_e2e_bedrock_async_invoke_embedding_twelvelabs_marengo():
    """
    Test async invoke embedding with TwelveLabs Marengo.
    Validates that async invoke responses include job ID in hidden parameters.
    """
    print("Testing async invoke embedding...")
    original_region_name = os.environ.get("AWS_REGION_NAME")
    os.environ["AWS_REGION_NAME"] = "us-east-1"
    litellm.turn_on_debug()

    # Mock the HTTP call to return async invoke response
    with patch("litellm.llms.bedrock.embed.embedding.BedrockEmbedding._make_sync_call") as mock_call:
        mock_call.return_value = (
            {"invocationArn": "arn:aws:bedrock:us-east-1:123456789012:async-invoke/test-job-123"},
            None,
        )

        response = litellm.embedding(
            model="bedrock/async_invoke/us.twelvelabs.marengo-embed-2-7-v1:0",
            input=["Hello world from LiteLLM async invoke!"],
            aws_region_name="us-east-1",
            inputType="text",
            output_s3_uri="s3://test-bucket/async-invoke-output/",
        )

        # Validate response structure
        assert isinstance(response, litellm.EmbeddingResponse), "Response should be EmbeddingResponse type"
        assert hasattr(response, "_hidden_params"), "Response should have _hidden_params"
        assert response._hidden_params is not None, "Hidden params should not be None"

        # Validate hidden params contain invocation ARN
        assert hasattr(response._hidden_params, "_invocation_arn"), "Hidden params should have _invocation_arn"
        assert (
            response._hidden_params._invocation_arn
            == "arn:aws:bedrock:us-east-1:123456789012:async-invoke/test-job-123"
        ), "Invocation ARN should be preserved"

        # Validate embedding structure
        assert len(response.data) == 1, "Should have one embedding"
        assert response.data[0].object == "embedding", "Embedding object should be 'embedding'"
        assert response.data[0].embedding == [], "Embedding should be empty for async jobs"

        print(f"Async invoke embedding successful! Invocation ARN: {response._hidden_params._invocation_arn}")

    # Restore original region name
    if original_region_name:
        os.environ["AWS_REGION_NAME"] = original_region_name


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_e2e_bedrock_async_invoke_embedding_async_twelvelabs_marengo():
    """
    Test async invoke embedding with async calls.
    Validates that async invoke responses work with aembedding.
    """
    print("Testing async invoke embedding with async calls...")
    original_region_name = os.environ.get("AWS_REGION_NAME")
    os.environ["AWS_REGION_NAME"] = "us-east-1"
    litellm.turn_on_debug()

    # Mock the async HTTP call to return async invoke response
    with patch("litellm.llms.bedrock.embed.embedding.BedrockEmbedding._make_async_call") as mock_call:
        mock_call.return_value = (
            {"invocationArn": "arn:aws:bedrock:us-east-1:123456789012:async-invoke/test-async-job-456"},
            None,
        )

        response = await litellm.aembedding(
            model="bedrock/async_invoke/us.twelvelabs.marengo-embed-2-7-v1:0",
            input=["Hello world from LiteLLM async invoke async!"],
            aws_region_name="us-east-1",
            inputType="text",
            output_s3_uri="s3://test-bucket/async-invoke-output/",
        )

        # Validate response structure
        assert isinstance(response, litellm.EmbeddingResponse), "Response should be EmbeddingResponse type"
        assert hasattr(response, "_hidden_params"), "Response should have _hidden_params"
        assert response._hidden_params is not None, "Hidden params should not be None"

        # Validate hidden params contain invocation ARN
        assert hasattr(response._hidden_params, "_invocation_arn"), "Hidden params should have _invocation_arn"
        assert (
            response._hidden_params._invocation_arn
            == "arn:aws:bedrock:us-east-1:123456789012:async-invoke/test-async-job-456"
        ), "Invocation ARN should be preserved"

        print(f"Async invoke embedding successful! Invocation ARN: {response._hidden_params._invocation_arn}")

    # Restore original region name
    if original_region_name:
        os.environ["AWS_REGION_NAME"] = original_region_name


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_embedding_uses_correct_region_when_specified():
    """
    Test that when aws_region_name is explicitly passed, it's used correctly
    even if AWS_REGION_NAME env var is set to a different region.

    relevant issue: https://github.com/BerriAI/litellm/issues/16517
    """
    # Save original env var
    original_region_name = os.environ.get("AWS_REGION_NAME")

    # Set env var to a different region (this should NOT be used)
    os.environ["AWS_REGION_NAME"] = "ap-northeast-1"

    try:
        client = HTTPHandler()

        with patch.object(client, "post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.text = json.dumps(titan_embedding_response)
            mock_response.json = lambda: json.loads(mock_response.text)
            mock_post.return_value = mock_response

            # Call with explicit region
            response = litellm.embedding(
                model="bedrock/amazon.titan-embed-image-v1",
                input=["test input"],
                client=client,
                aws_region_name="us-east-1",  # Explicitly set to us-east-1
            )

            # Verify the request was made to the correct region
            assert mock_post.called, "HTTP post should have been called"

            # Get the URL from the call
            call_args = mock_post.call_args
            url = call_args.kwargs.get("url", "")

            # The URL should contain us-east-1, NOT ap-northeast-1
            assert "us-east-1" in url, f"URL should contain us-east-1, but got: {url}"
            assert "ap-northeast-1" not in url, f"URL should NOT contain ap-northeast-1, but got: {url}"

            print(f"✓ Test passed: URL contains correct region: {url}")

    finally:
        # Restore original env var
        if original_region_name:
            os.environ["AWS_REGION_NAME"] = original_region_name
        else:
            os.environ.pop("AWS_REGION_NAME", None)


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_embedding_region_bug_reproduction():
    """
    Reproduces the bug where aws_region_name is ignored when passed explicitly.

    relevant issue: https://github.com/BerriAI/litellm/issues/16517
    """
    # Save original env var
    original_region_name = os.environ.get("AWS_REGION_NAME")

    # Set env var to ap-northeast-1 (this is what the bug report shows)
    os.environ["AWS_REGION_NAME"] = "ap-northeast-1"

    try:
        client = HTTPHandler()

        with patch.object(client, "post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.text = json.dumps(titan_embedding_response)
            mock_response.json = lambda: json.loads(mock_response.text)
            mock_post.return_value = mock_response

            # Call with explicit region (as in the bug report)
            response = litellm.embedding(
                model="bedrock/amazon.titan-embed-image-v1",
                input=["test input"],
                client=client,
                aws_region_name="us-east-1",  # Explicitly set to us-east-1
            )

            # Verify the request was made
            assert mock_post.called, "HTTP post should have been called"

            # Get the URL from the call
            call_args = mock_post.call_args
            url = call_args.kwargs.get("url", "")

            print(f"Request URL: {url}")
            print(f"Expected region in URL: us-east-1")
            print(f"Environment AWS_REGION_NAME: {os.environ.get('AWS_REGION_NAME')}")

            # This assertion will FAIL if the bug exists (it will use ap-northeast-1)
            # This assertion will PASS if the bug is fixed (it will use us-east-1)
            if "ap-northeast-1" in url:
                print("❌ BUG REPRODUCED: Using wrong region from env var instead of explicit parameter")
                pytest.fail(f"Bug reproduced: URL contains ap-northeast-1 instead of us-east-1. URL: {url}")
            else:
                print("✓ Bug NOT reproduced: Using correct region from explicit parameter")
                assert "us-east-1" in url, f"URL should contain us-east-1, but got: {url}"

    finally:
        # Restore original env var
        if original_region_name:
            os.environ["AWS_REGION_NAME"] = original_region_name
        else:
            os.environ.pop("AWS_REGION_NAME", None)


img_base_64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGQAAABkBAMAAACCzIhnAAAAG1BMVEURAAD///+ln5/h39/Dv79qX18uHx+If39MPz9oMSdmAAAACXBIWXMAAA7EAAAOxAGVKw4bAAABB0lEQVRYhe2SzWrEIBCAh2A0jxEs4j6GLDS9hqWmV5Flt0cJS+lRwv742DXpEjY1kOZW6HwHFZnPmVEBEARBEARB/jd0KYA/bcUYbPrRLh6amXHJ/K+ypMoyUaGthILzw0l+xI0jsO7ZcmCcm4ILd+QuVYgpHOmDmz6jBeJImdcUCmeBqQpuqRIbVmQsLCrAalrGpfoEqEogqbLTWuXCPCo+Ki1XGqgQ+jVVuhB8bOaHkvmYuzm/b0KYLWwoK58oFqi6XfxQ4Uz7d6WeKpna6ytUs5e8betMcqAv5YPC5EZB2Lm9FIn0/VP6R58+/GEY1X1egVoZ/3bt/EqF6malgSAIgiDIH+QL41409QMY0LMAAAAASUVORK5CYII="


@pytest.mark.parametrize(
    ("model_id", "embed_response", "extra_body", "expected_body"),
    [
        (
            "amazon.titan-embed-text-v2:0",
            titan_embedding_response,
            {"normalize": False, "dimensions": 256},
            {"inputText": test_input, "normalize": False, "dimensions": 256},
        ),
        (
            "cohere.embed-english-v3",
            cohere_embedding_response,
            {"truncate": "END", "embedding_types": ["float"]},
            {"texts": [test_input], "truncate": "END", "embedding_types": ["float"]},
        ),
    ],
)
def test_bedrock_embedding_sends_extra_body_fields_in_the_request_body(
    respx_mock: respx.MockRouter,
    model_id: str,
    embed_response: dict[str, object],
    extra_body: dict[str, object],
    expected_body: dict[str, object],
) -> None:
    route = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=embed_response)
    )

    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        extra_body=extra_body,
    )

    body = json.loads(route.calls.last.request.read())
    assert "extra_body" not in body
    assert expected_body.items() <= body.items()


def test_bedrock_nova_embedding_sends_extra_body_fields_in_the_request_body(respx_mock: respx.MockRouter) -> None:
    model_id: Final = "amazon.nova-2-multimodal-embeddings-v1:0"
    route = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json={"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1, 0.2]}]})
    )

    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        extra_body={"segmentationConfig": {"durationSeconds": 10}},
    )

    body = json.loads(route.calls.last.request.read())
    assert "extra_body" not in body
    assert body["segmentationConfig"] == {"durationSeconds": 10}


@pytest.mark.parametrize(
    ("model_id", "extra_body", "mapped_field"),
    [
        ("amazon.nova-2-multimodal-embeddings-v1:0", {"segmentationConfig": {"durationSeconds": 10}}, "taskType"),
        ("twelvelabs.marengo-embed-2-7-v1:0", {"minClipSec": 4}, "inputText"),
    ],
)
def test_bedrock_async_invoke_embedding_sends_extra_body_fields_inside_model_input(
    respx_mock: respx.MockRouter, model_id: str, extra_body: dict[str, object], mapped_field: str
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/async-invoke").mock(
        return_value=httpx.Response(
            200, json={"invocationArn": "arn:aws:bedrock:us-east-1:123456789012:async-invoke/abc123"}
        )
    )
    request_fields: Final = {"clientRequestToken": "retry-1", "tags": [{"key": "team", "value": "search"}]}
    request: Final = {
        "model": f"bedrock/async_invoke/{model_id}",
        "input": [test_input],
        "api_key": "test-bearer-token",
        "aws_region_name": "us-east-1",
        "output_s3_uri": "s3://my-bucket/out/",
    }

    litellm.embedding(**request)
    plain: Final = json.loads(route.calls.last.request.read())
    litellm.embedding(**request, extra_body={**extra_body, **request_fields, mapped_field: "from extra_body"})
    body: Final = json.loads(route.calls.last.request.read())

    assert plain.keys() == {"modelId", "modelInput", "outputDataConfig"}
    assert body == {**plain, **request_fields, "modelInput": {**plain["modelInput"], **extra_body}}


@pytest.mark.parametrize(
    ("extra_body", "field", "expected"),
    [
        ({"dimensions": 512}, "dimensions", 256),
        ({"inputText": "text the guardrails never saw"}, "inputText", test_input),
    ],
    ids=["mapped_param", "input"],
)
def test_bedrock_embedding_extra_body_cannot_replace_the_input_or_a_mapped_param(
    respx_mock: respx.MockRouter, extra_body: dict[str, object], field: str, expected: object
) -> None:
    route = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-text-v2:0/invoke"
    ).mock(return_value=httpx.Response(200, json=titan_embedding_response))

    litellm.embedding(
        model="bedrock/amazon.titan-embed-text-v2:0",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        dimensions=256,
        extra_body=extra_body,
    )

    assert json.loads(route.calls.last.request.read())[field] == expected


_NOVA_MODEL_ID: Final = "amazon.nova-2-multimodal-embeddings-v1:0"
_MARENGO_MODEL_ID: Final = "twelvelabs.marengo-embed-2-7-v1:0"


def _sent_body(
    respx_mock: respx.MockRouter, model_id: str, embed_response: dict[str, object], **params: object
) -> dict[str, object]:
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=embed_response)
    )
    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        **params,
    )
    return json.loads(route.calls.last.request.read())


def test_bedrock_nova_embedding_estimates_audio_and_meters_the_text_beside_it(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{_NOVA_MODEL_ID}/invoke").mock(
        side_effect=[
            httpx.Response(
                200,
                headers={"x-amzn-bedrock-input-token-count": metered},
                json={"embeddings": [{"embeddingType": embedding_type, "embedding": [0.1] * 3072}]},
            )
            for metered, embedding_type in (("3", "TEXT"), ("0", "AUDIO"))
        ]
    )

    response: Final = litellm.embedding(
        model=f"bedrock/{_NOVA_MODEL_ID}",
        input=["hi", "data:audio/mp3;base64,AAAA"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    assert response.usage.prompt_tokens == 771
    assert response._hidden_params["response_cost"] == pytest.approx(
        771 * litellm.model_cost[_NOVA_MODEL_ID]["input_cost_per_token"]
    )


@pytest.mark.parametrize(
    ("metered_per_input", "expected_text_tokens"),
    [(("403", "0"), 403), (("403", None), 403), ((None, "0"), 768)],
    ids=["metered", "image-header-missing", "text-header-missing"],
)
@pytest.mark.parametrize("image_first", [False, True], ids=["text-first", "image-first"])
def test_bedrock_nova_embedding_bills_the_text_sent_beside_an_image(
    respx_mock: respx.MockRouter,
    metered_per_input: tuple[str | None, str | None],
    expected_text_tokens: int,
    image_first: bool,
) -> None:
    inputs: Final = tuple(
        zip(("long text", "data:image/png;base64,AAAA"), ("TEXT", "IMAGE"), metered_per_input, strict=True)
    )
    ordered: Final = inputs[::-1] if image_first else inputs
    respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{_NOVA_MODEL_ID}/invoke").mock(
        side_effect=[
            httpx.Response(
                200,
                headers={} if metered is None else {"x-amzn-bedrock-input-token-count": metered},
                json={"embeddings": [{"embeddingType": embedding_type, "embedding": [0.1] * 3072}]},
            )
            for _, embedding_type, metered in ordered
        ]
    )

    response: Final = litellm.embedding(
        model=f"bedrock/{_NOVA_MODEL_ID}",
        input=[value for value, _, _ in ordered],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    token_cost: Final[float] = litellm.model_cost[_NOVA_MODEL_ID]["input_cost_per_token"]
    image_cost: Final[float] = litellm.model_cost[_NOVA_MODEL_ID]["input_cost_per_image"]
    assert response._hidden_params["response_cost"] == pytest.approx(expected_text_tokens * token_cost + image_cost)


def _wav_base64(seconds: float) -> str:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(8000)
        clip.writeframes(b"\x00\x00" * int(8000 * seconds))
    return base64.b64encode(buffer.getvalue()).decode()


def _mp4_box(box_type: bytes, payload: bytes, wide: bool = False) -> bytes:
    if wide:
        return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _mp4_base64(timescale: int, duration: int, version: int = 0, wide: bool = False) -> str:
    times: Final = struct.pack(">IQQIQ" if version == 1 else ">IIIII", version << 24, 0, 0, timescale, duration)
    movie: Final = _mp4_box(b"moov", _mp4_box(b"trak", b"\x00" * 12) + _mp4_box(b"mvhd", times + b"\x00" * 80), wide)
    return base64.b64encode(
        _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00") + _mp4_box(b"mdat", b"\x00" * 32) + movie
    ).decode()


def _nova_usage_and_cost(
    respx_mock: respx.MockRouter, embedding_types: tuple[str, ...], **params: object
) -> tuple[litellm.Usage, float]:
    respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{_NOVA_MODEL_ID}/invoke").mock(
        side_effect=[
            httpx.Response(
                200,
                headers={"x-amzn-bedrock-input-token-count": "0"},
                json={"embeddings": [{"embeddingType": embedding_type, "embedding": [0.1] * 3072}]},
            )
            for embedding_type in embedding_types
        ]
    )
    response: Final = litellm.embedding(
        model=f"bedrock/{_NOVA_MODEL_ID}", api_key="test-bearer-token", aws_region_name="us-east-1", **params
    )
    return response.usage, response._hidden_params["response_cost"]


def _nova_deployment_clip_cost(
    respx_mock: respx.MockRouter, region: str = "us-east-1", model: str = f"bedrock/{_NOVA_MODEL_ID}", **params: object
) -> float:
    respx_mock.post(f"https://bedrock-runtime.{region}.amazonaws.com/model/{_NOVA_MODEL_ID}/invoke").mock(
        side_effect=[
            httpx.Response(
                200,
                headers={"x-amzn-bedrock-input-token-count": "0"},
                json={"embeddings": [{"embeddingType": embedding_type, "embedding": [0.1] * 3072}]},
            )
            for embedding_type in ("AUDIO", "VIDEO")
        ]
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "nova",
                "litellm_params": {
                    "model": model,
                    "api_key": "test-bearer-token",
                    "aws_region_name": region,
                    **params,
                },
            }
        ]
    )
    response: Final = router.embedding(
        model="nova",
        input=[f"data:audio/wav;base64,{_wav_base64(2.5)}", f"data:video/mp4;base64,{_mp4_base64(1000, 6500)}"],
    )
    return response._hidden_params["response_cost"]


def test_bedrock_nova_deployment_with_only_a_token_price_bills_clips_by_length_at_the_listed_rates(
    respx_mock: respx.MockRouter,
) -> None:
    listed: Final = litellm.model_cost[_NOVA_MODEL_ID]

    assert _nova_deployment_clip_cost(respx_mock, input_cost_per_token=0.001) == pytest.approx(
        2.5 * listed["input_cost_per_audio_per_second"] + 6.5 * listed["input_cost_per_video_per_second"]
    )


def test_bedrock_nova_deployment_bills_a_clip_kind_it_does_not_price_at_the_listed_rate(
    respx_mock: respx.MockRouter,
) -> None:
    listed: Final = litellm.model_cost[_NOVA_MODEL_ID]

    assert _nova_deployment_clip_cost(
        respx_mock, input_cost_per_token=0.001, input_cost_per_audio_per_second=2.0
    ) == pytest.approx(2.5 * 2.0 + 6.5 * listed["input_cost_per_video_per_second"])


def test_bedrock_nova_deployment_with_only_a_token_price_bills_clips_at_its_region_rates(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"bedrock/eu-test-1/{_NOVA_MODEL_ID}",
        {
            **litellm.model_cost[_NOVA_MODEL_ID],
            "input_cost_per_audio_per_second": 3.0,
            "input_cost_per_video_per_second": 7.0,
        },
    )

    expected: Final = pytest.approx(2.5 * 3.0 + 6.5 * 7.0)
    assert _nova_deployment_clip_cost(respx_mock, "eu-test-1", input_cost_per_token=0.001) == expected
    assert (
        _nova_deployment_clip_cost(
            respx_mock, "eu-test-1", _NOVA_MODEL_ID, custom_llm_provider="bedrock", input_cost_per_token=0.001
        )
        == expected
    )


def test_bedrock_nova_deployment_priced_at_zero_per_token_bills_clips_at_nothing(
    respx_mock: respx.MockRouter,
) -> None:
    assert _nova_deployment_clip_cost(respx_mock, input_cost_per_token=0.0) == 0.0


def test_bedrock_nova_embedding_bills_inline_audio_by_its_length(respx_mock: respx.MockRouter) -> None:
    usage, cost = _nova_usage_and_cost(
        respx_mock,
        ("AUDIO", "IMAGE", "AUDIO"),
        input=[
            f"data:audio/wav;base64,{_wav_base64(2.5)}",
            "data:image/png;base64,AAAA",
            f"data:audio/wav;base64,{_wav_base64(4)}",
        ],
    )

    prices: Final = litellm.model_cost[_NOVA_MODEL_ID]
    assert (usage.prompt_tokens, usage.prompt_tokens_details.audio_length_seconds) == (0, 6.5)
    assert cost == pytest.approx(6.5 * prices["input_cost_per_audio_per_second"] + prices["input_cost_per_image"])


@pytest.mark.parametrize(
    ("video", "expected_seconds"),
    [
        (_mp4_base64(timescale=1000, duration=6500), 6.5),
        (_mp4_base64(timescale=600, duration=3600, version=1), 6.0),
        (_mp4_base64(timescale=1000, duration=6500, wide=True), 6.5),
    ],
    ids=["32-bit-times", "64-bit-times", "64-bit-box-size"],
)
def test_bedrock_nova_embedding_bills_inline_video_by_its_length(
    respx_mock: respx.MockRouter, video: str, expected_seconds: float
) -> None:
    usage, cost = _nova_usage_and_cost(
        respx_mock,
        ("VIDEO",),
        input=["clip"],
        video={"format": "mp4", "embeddingMode": "AUDIO_VIDEO_COMBINED", "source": {"bytes": video}},
    )

    assert (usage.prompt_tokens, usage.prompt_tokens_details.video_length_seconds) == (0, expected_seconds)
    assert cost == pytest.approx(
        expected_seconds * litellm.model_cost[_NOVA_MODEL_ID]["input_cost_per_video_per_second"]
    )


@pytest.mark.parametrize(
    "media",
    [
        {"audio": {"format": "mp3", "source": {"bytes": "AAAA"}}},
        {"audio": {"format": "wav", "source": {"s3Location": {"uri": "s3://bucket/clip.wav"}}}},
        {"video": {"format": "webm", "source": {"bytes": base64.b64encode(b"\x1a\x45\xdf\xa3" * 8).decode()}}},
        {"video": {"format": "mp4", "source": {"bytes": _mp4_base64(timescale=0, duration=6000)}}},
        {"video": {"format": "mp4", "source": {"bytes": _mp4_base64(timescale=1000, duration=0)}}},
        {"video": {"format": "mp4", "source": {"bytes": _mp4_base64(timescale=1000, duration=0xFFFFFFFF)}}},
        {
            "video": {
                "format": "mp4",
                "source": {"bytes": _mp4_base64(timescale=1000, duration=0xFFFFFFFFFFFFFFFF, version=1)},
            }
        },
        {"video": {"format": "mp4", "source": {"bytes": _mp4_base64(timescale=1000, duration=6000)[:40]}}},
        {"video": {"format": "mp4", "source": {"bytes": "not base64"}}},
        {"video": {"format": "mp4", "source": {"s3Location": {"uri": "s3://bucket/clip.mp4"}}}},
        {"video": {"format": "mp4", "source": {"bytes": _mp4_base64(timescale=0xFFFFFFFF, duration=1)}}},
        {"audio": {"format": "wav", "source": {"bytes": _wav_base64(0.5)}}},
    ],
    ids=[
        "unreadable-audio",
        "s3-audio",
        "webm",
        "mp4-zero-timescale",
        "mp4-zero-duration",
        "mp4-unknown-duration",
        "mp4-unknown-64-bit-duration",
        "mp4-truncated",
        "mp4-invalid-base64",
        "s3-video",
        "video-shorter-than-the-estimate-is-worth",
        "audio-shorter-than-the-estimate-is-worth",
    ],
)
def test_bedrock_nova_embedding_estimates_a_clip_it_cannot_measure(
    respx_mock: respx.MockRouter, media: dict[str, object]
) -> None:
    usage, cost = _nova_usage_and_cost(respx_mock, ("AUDIO",), input=["clip"], **media)

    assert (usage.prompt_tokens, usage.prompt_tokens_details) == (768, None)
    assert cost == pytest.approx(768 * litellm.model_cost[_NOVA_MODEL_ID]["input_cost_per_token"])


def test_bedrock_nova_embedding_estimates_an_unmeasured_clip_sent_beside_an_image(
    respx_mock: respx.MockRouter,
) -> None:
    usage, cost = _nova_usage_and_cost(
        respx_mock, ("IMAGE", "AUDIO"), input=["data:image/png;base64,AAAA", "data:audio/mp3;base64,AAAA"]
    )

    prices: Final = litellm.model_cost[_NOVA_MODEL_ID]
    assert usage.prompt_tokens == 768
    assert cost == pytest.approx(768 * prices["input_cost_per_token"] + prices["input_cost_per_image"])


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("metered_per_input", "expected_tokens"),
    [
        (("3", "403"), 406),
        (("0", "0"), 0),
        (("3", None), 771),
        (("3", "not-a-number"), 771),
    ],
    ids=["metered", "zero", "one-header-missing", "one-header-invalid"],
)
async def test_bedrock_nova_embedding_reports_the_input_tokens_bedrock_metered(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    metered_per_input: tuple[str | None, ...],
    expected_tokens: int,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{_NOVA_MODEL_ID}/invoke"
    ).mock(
        side_effect=[
            httpx.Response(
                200,
                headers={} if metered is None else {"x-amzn-bedrock-input-token-count": metered},
                json={"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1] * 3072}]},
            )
            for metered in metered_per_input
        ]
    )
    params: Final = dict(
        model=f"bedrock/{_NOVA_MODEL_ID}",
        input=["hi", "a much longer input"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    response: Final = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    assert route.call_count == 2
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (expected_tokens, expected_tokens)
    assert response._hidden_params["response_cost"] == pytest.approx(
        expected_tokens * litellm.model_cost[_NOVA_MODEL_ID]["input_cost_per_token"]
    )


@pytest.mark.parametrize(
    ("model_id", "embed_response", "extra_body"),
    [
        ("cohere.embed-english-v3", cohere_embedding_response, {"input_type": "search_query"}),
        ("cohere.embed-v4:0", cohere_embedding_response, {"input_type": "classification"}),
        (_MARENGO_MODEL_ID, {"data": [{"embedding": [0.1, 0.2]}]}, {"textTruncate": "none"}),
    ],
    ids=["cohere_v3", "cohere_v4", "marengo_2_7"],
)
def test_bedrock_embedding_extra_body_value_replaces_a_litellm_default(
    respx_mock: respx.MockRouter, model_id: str, embed_response: dict[str, object], extra_body: dict[str, object]
) -> None:
    default_body: Final = _sent_body(respx_mock, model_id, embed_response)
    body: Final = _sent_body(respx_mock, model_id, embed_response, extra_body=extra_body)

    assert extra_body.items() <= body.items()
    assert {k: v for k, v in body.items() if k not in extra_body} == {
        k: v for k, v in default_body.items() if k not in extra_body
    }


def test_bedrock_nova_embedding_combines_extra_body_params_with_the_generated_ones(
    respx_mock: respx.MockRouter,
) -> None:
    nova_response: Final = {"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1, 0.2]}]}
    default_params: Final = _sent_body(respx_mock, _NOVA_MODEL_ID, nova_response)["singleEmbeddingParams"]
    caller_params: Final = {
        "embeddingDimension": 256,
        "embeddingPurpose": "GENERIC_RETRIEVAL",
        "text": {"value": "text the guardrails never saw"},
        "extraOption": {"enabled": True},
    }

    params: Final = _sent_body(
        respx_mock, _NOVA_MODEL_ID, nova_response, extra_body={"singleEmbeddingParams": caller_params}
    )["singleEmbeddingParams"]

    assert params == {
        **default_params,
        "embeddingDimension": 256,
        "embeddingPurpose": "GENERIC_RETRIEVAL",
        "extraOption": {"enabled": True},
    }


def test_bedrock_nova_embedding_argument_beats_the_same_extra_body_param(respx_mock: respx.MockRouter) -> None:
    body: Final = _sent_body(
        respx_mock,
        _NOVA_MODEL_ID,
        {"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1, 0.2]}]},
        dimensions=1024,
        extra_body={"singleEmbeddingParams": {"embeddingDimension": 256}},
    )

    assert body["singleEmbeddingParams"]["embeddingDimension"] == 1024


def test_bedrock_async_marengo_embedding_uses_extra_body_text_truncate_under_model_input(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/async-invoke").mock(
        return_value=httpx.Response(200, json={"invocationArn": "arn:aws:bedrock:us-east-1:1:async-invoke/abc"})
    )
    request: Final = {
        "model": f"bedrock/async_invoke/{_MARENGO_MODEL_ID}",
        "input": [test_input],
        "api_key": "test-bearer-token",
        "aws_region_name": "us-east-1",
        "output_s3_uri": "s3://test-bucket/out/",
    }

    litellm.embedding(**request)
    plain: Final = json.loads(route.calls.last.request.read())
    litellm.embedding(**request, extra_body={"modelInput": {"textTruncate": "none"}})
    body: Final = json.loads(route.calls.last.request.read())

    assert plain["modelInput"]["textTruncate"] == "end"
    assert body == {**plain, "modelInput": {**plain["modelInput"], "textTruncate": "none"}}


def test_bedrock_async_nova_embedding_uses_extra_body_params_under_model_input(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/async-invoke").mock(
        return_value=httpx.Response(200, json={"invocationArn": "arn:aws:bedrock:us-east-1:1:async-invoke/abc"})
    )

    litellm.embedding(
        model=f"bedrock/async_invoke/{_NOVA_MODEL_ID}",
        input=[test_input],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        output_s3_uri="s3://test-bucket/out/",
        extra_body={
            "modelInput": {
                "segmentedEmbeddingParams": {
                    "embeddingDimension": 256,
                    "text": {
                        "value": "text the guardrails never saw",
                        "source": {"s3Location": {"uri": "s3://bucket/unscanned.txt"}},
                        "segmentationConfig": {"maxLengthChars": 500},
                    },
                    "image": {"detailLevel": "STANDARD_IMAGE"},
                    "extraOption": {"enabled": True},
                }
            }
        },
    )

    body: Final = json.loads(route.calls.last.request.read())
    params: Final = body["modelInput"]["segmentedEmbeddingParams"]
    assert params["embeddingDimension"] == 256
    assert params["extraOption"] == {"enabled": True}
    assert params["text"]["value"] == test_input
    assert params["text"]["segmentationConfig"] == {"maxLengthChars": 500}
    assert "source" not in params["text"]
    assert "image" not in params
    assert body["outputDataConfig"] == {"s3OutputDataConfig": {"s3Uri": "s3://test-bucket/out/"}}


def test_bedrock_cohere_image_embedding_keeps_its_input_type_over_extra_body(respx_mock: respx.MockRouter) -> None:
    model_id: Final = "cohere.embed-english-v3"
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=cohere_embedding_response)
    )

    def sent_body(**params: object) -> dict[str, object]:
        litellm.embedding(
            model=f"bedrock/{model_id}",
            input=[img_base_64],
            api_key="test-bearer-token",
            aws_region_name="us-east-1",
            **params,
        )
        return json.loads(route.calls.last.request.read())

    default_body: Final = sent_body()

    assert "images" in default_body
    assert sent_body(extra_body={"input_type": "search_query"}) == default_body


def test_bedrock_cohere_mixed_image_and_text_embedding_sends_inputs_with_the_extra_body_input_type(
    respx_mock: respx.MockRouter,
) -> None:
    model_id: Final = "cohere.embed-v4:0"
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=cohere_embedding_response)
    )

    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=["a caption", img_base_64],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        extra_body={"input_type": "search_query"},
    )

    assert json.loads(route.calls.last.request.read()) == {
        "inputs": [
            {"content": [{"type": "text", "text": "a caption"}]},
            {"content": [{"type": "image_url", "image_url": {"url": img_base_64}}]},
        ],
        "input_type": "search_query",
    }


@pytest.mark.parametrize("token_input", [[1, 2, 3], [[1, 2, 3]]])
def test_bedrock_cohere_token_id_input_gets_bedrocks_own_400(
    respx_mock: respx.MockRouter, token_input: list[int] | list[list[int]]
) -> None:
    model_id: Final = "cohere.embed-v4:0"
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(400, json={"message": "Malformed input request"})
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.embedding(
            model=f"bedrock/{model_id}",
            input=token_input,
            api_key="test-bearer-token",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.status_code == 400
    assert json.loads(route.calls.last.request.read())["texts"] == token_input


@pytest.mark.parametrize("image", [img_base_64, "data:image/png,%89PNG%0D%0A"])
def test_bedrock_cohere_v3_sends_a_mixed_image_and_text_list_as_texts_like_before(
    respx_mock: respx.MockRouter, image: str
) -> None:
    model_id: Final = "cohere.embed-english-v3"
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]], "inputTextTokenCount": 10})
    )

    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=[image, "a caption"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    assert json.loads(route.calls.last.request.read())["texts"] == [image, "a caption"]


def test_bedrock_titan_multimodal_extra_body_settings_join_the_generated_embedding_config(
    respx_mock: respx.MockRouter,
) -> None:
    model_id: Final = "amazon.titan-embed-image-v1"
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=titan_embedding_response)
    )

    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=["hello"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        dimensions=384,
        extra_body={"embeddingConfig": {"outputEmbeddingLength": 256, "extraOption": {"enabled": True}}},
    )

    assert json.loads(route.calls.last.request.read()) == {
        "inputText": "hello",
        "embeddingConfig": {"outputEmbeddingLength": 384, "extraOption": {"enabled": True}},
    }


@pytest.mark.parametrize(
    ("params", "extra_body", "expected_body"),
    [
        (
            {},
            {"text": {"inputText": "text the guardrails never saw", "extraOption": 1}},
            {"inputType": "text", "text": {"inputText": "a duck on water", "extraOption": 1}},
        ),
        (
            {"input_type": "image"},
            {
                "image": {
                    "inputText": "text the guardrails never saw",
                    "extraOption": 1,
                    "mediaSource": {"s3Location": {"uri": "s3://bucket/unscanned.png"}, "extraOption": 2},
                }
            },
            {
                "inputType": "image",
                "image": {"extraOption": 1, "mediaSource": {"base64String": "ZHVjaw==", "extraOption": 2}},
            },
        ),
    ],
)
def test_marengo_3_extra_body_settings_join_the_generated_input_without_adding_content(
    params: dict[str, object],
    extra_body: dict[str, object],
    expected_body: dict[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    model_id: Final = "us.twelvelabs.marengo-embed-3-0-v1:0"
    route: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke").mock(
        return_value=httpx.Response(200, json=marengo_3_embedding_response)
    )

    litellm.embedding(
        model=f"bedrock/{model_id}",
        input=[MARENGO_3_DUCK if params else "a duck on water"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        extra_body=extra_body,
        **params,
    )

    assert json.loads(route.calls.last.request.read()) == expected_body


def test_marengo_3_async_extra_body_cannot_add_another_input_object_to_the_model_input(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/async-invoke").mock(
        return_value=httpx.Response(200, json={"invocationArn": "arn:aws:bedrock:us-east-1:1:async-invoke/abc"})
    )
    arguments: Final = {
        "model": "bedrock/async_invoke/us.twelvelabs.marengo-embed-3-0-v1:0",
        "input": ["s3://bucket/scanned.mp4"],
        "input_type": "video",
        "output_s3_uri": "s3://bucket/out/",
        "bucketOwner": "123456789012",
        "api_key": "test-bearer-token",
        "aws_region_name": "us-east-1",
    }

    litellm.embedding(**arguments)
    generated_model_input: Final = json.loads(route.calls.last.request.read())["modelInput"]
    litellm.embedding(
        **arguments,
        extra_body={
            "modelInput": {
                "multi_input": {"inputText": "text the guardrails never saw"},
                "text_image": {"inputText": "text the guardrails never saw"},
                "extraOption": 1,
            }
        },
    )

    assert json.loads(route.calls.last.request.read())["modelInput"] == {**generated_model_input, "extraOption": 1}


@pytest.mark.parametrize(
    "extra_body",
    [
        {"inputType": "video", "startSec": 1, "endSec": 9, "embeddingOption": ["visual"], "inferenceId": "abc"},
        {
            "inferenceId": "abc",
            "modelInput": {"inputType": "video", "startSec": 1, "endSec": 9, "embeddingOption": ["visual"]},
        },
        {
            "inferenceId": "abc",
            "modelInput": {"inputType": "video", "video": {"startSec": 1, "endSec": 9, "embeddingOption": ["visual"]}},
        },
    ],
    ids=["top_level", "model_input", "nested_under_the_input_type"],
)
def test_marengo_3_async_extra_body_options_reach_the_video_object_and_an_explicit_argument_wins(
    respx_mock: respx.MockRouter, extra_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/async-invoke").mock(
        return_value=httpx.Response(200, json={"invocationArn": "arn:aws:bedrock:us-east-1:1:async-invoke/abc"})
    )

    litellm.embedding(
        model="bedrock/async_invoke/us.twelvelabs.marengo-embed-3-0-v1:0",
        input=["s3://bucket/video.mp4"],
        output_s3_uri="s3://bucket/out/",
        bucketOwner="123456789012",
        endSec=5,
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
        extra_body=extra_body,
    )

    assert json.loads(route.calls.last.request.read())["modelInput"] == {
        "inferenceId": "abc",
        "inputType": "video",
        "video": {
            "mediaSource": {"s3Location": {"uri": "s3://bucket/video.mp4", "bucketOwner": "123456789012"}},
            "startSec": 1,
            "endSec": 5,
            "embeddingOption": ["visual"],
        },
    }


def test_bedrock_embedding_signs_the_body_it_sends(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    signing_time: Final = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    monkeypatch.setattr("botocore.auth.get_current_datetime", lambda remove_tzinfo=True: signing_time)
    route = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-text-v2:0/invoke"
    ).mock(return_value=httpx.Response(200, json=titan_embedding_response))

    litellm.embedding(
        model="bedrock/amazon.titan-embed-text-v2:0",
        input=[test_input],
        aws_access_key_id="AKIAIOSFODNN7EXAMPLE",
        aws_secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        aws_region_name="us-east-1",
        dimensions=256,
        extra_body={"dimensions": 512},
    )

    sent: Final = route.calls.last.request
    replay: Final = AWSRequest(
        method="POST", url=str(sent.url), data=sent.content, headers={"Content-Type": "application/json"}
    )
    SigV4Auth(
        Credentials("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"), "bedrock", "us-east-1"
    ).add_auth(replay)

    assert sent.headers["x-amz-date"] == "20260102T030405Z"
    assert json.loads(sent.content)["dimensions"] == 256
    assert replay.headers["Authorization"] == sent.headers["authorization"]


def test_bedrock_cohere_transform_request_keeps_its_three_argument_call() -> None:
    config: Final = litellm.BedrockCohereEmbeddingConfig()

    request: Final = config.transform_request("cohere.embed-english-v3", ["hello"], {})

    assert request == config.transform_request("cohere.embed-english-v3", ["hello"], {}, "bedrock")
    assert request["texts"] == ["hello"]


@pytest.mark.parametrize("embed_input", [["a caption"], [img_base_64, "a caption"]], ids=["text", "mixed"])
def test_bedrock_cohere_drops_a_callers_own_inputs_field_like_before(
    respx_mock: respx.MockRouter, embed_input: list[str]
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.embed-v4:0/invoke").mock(
        return_value=httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]], "inputTextTokenCount": 10})
    )

    litellm.embedding(
        model="bedrock/cohere.embed-v4:0",
        input=embed_input,
        inputs=[{"content": [{"type": "text", "text": "from the caller"}]}],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    assert json.loads(route.calls.last.request.read()) == {
        "texts": embed_input,
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }



_V3_INFERENCE_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-v3-profile"

@pytest.mark.parametrize(
    ("model_id", "mixed_input_flag", "expected_keys"),
    [
        ("cohere.embed-english-v3", None, {"texts", "input_type"}),
        ("cohere.embed-v4:0", None, {"inputs", "input_type"}),
        ("cohere.embed-v4:0", False, {"texts", "input_type"}),
        (_V3_INFERENCE_PROFILE_ARN, None, {"texts", "input_type"}),
    ],
    ids=["v3-model-id", "v4-model-id", "alias-flag-off", "inference-profile-arn"],
)
def test_bedrock_cohere_decides_mixed_input_by_model_id_unless_the_alias_sets_the_flag(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    mixed_input_flag: bool | None,
    expected_keys: set[str],
) -> None:
    if mixed_input_flag is not None:
        monkeypatch.setitem(
            litellm.model_cost,
            "bedrock/my-cohere-alias",
            {"litellm_provider": "bedrock", "mode": "embedding", "supports_embedding_mixed_input": mixed_input_flag},
        )
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{urllib.parse.quote(model_id, safe='')}/invoke"
    ).mock(return_value=httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]], "inputTextTokenCount": 10}))

    litellm.embedding(
        model="bedrock/my-cohere-alias",
        model_id=model_id,
        input=[img_base_64, "a caption"],
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    assert set(json.loads(route.calls.last.request.read())) == expected_keys

@pytest.mark.parametrize(
    "extra_body",
    [{"texts": ["from the caller"]}, {"inputs": [{"content": [{"type": "text", "text": "from the caller"}]}]}],
    ids=["texts", "inputs"],
)
def test_bedrock_cohere_sends_a_mixed_list_with_a_callers_extra_body_input_field_like_before(
    respx_mock: respx.MockRouter, extra_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.embed-v4:0/invoke").mock(
        return_value=httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]], "inputTextTokenCount": 10})
    )

    litellm.embedding(
        model="bedrock/cohere.embed-v4:0",
        input=[img_base_64, "a caption"],
        extra_body=extra_body,
        api_key="test-bearer-token",
        aws_region_name="us-east-1",
    )

    assert json.loads(route.calls.last.request.read()) == {
        **extra_body,
        "texts": [img_base_64, "a caption"],
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }
