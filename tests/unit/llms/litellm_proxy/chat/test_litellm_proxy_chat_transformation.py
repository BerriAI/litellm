import json
import re
from io import BytesIO
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest
import respx
from openai import AsyncOpenAI, OpenAI
from openai._legacy_response import LegacyAPIResponse
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage

import litellm
from litellm import completion
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.litellm_proxy.chat.transformation import LiteLLMProxyChatConfig
from tests._vcr_conftest_common import rewound_new_episodes_cassette
from tests.capturing_transport import CapturingTransport
from tests.thinking_after_text import FORWARDED_TURN, MESSAGES, TURN, WRITTEN, assistant_turn_sent_upstream

_GATEWAY_EMBEDDING_RESPONSE: Final = CreateEmbeddingResponse(
    object="list",
    data=(Embedding(object="embedding", index=0, embedding=(0.1, 0.2, 0.3)),),
    model="my-vllm-model",
    usage=Usage(prompt_tokens=2, total_tokens=2),
)


@pytest.mark.parametrize(
    ("base_path", "models_path"),
    [
        ("", "/v1/models"),
        ("/", "/v1/models"),
        ("/v1", "/v1/models"),
        ("/v1/", "/v1/models"),
        ("/gateway/v1", "/gateway/v1/models"),
        ("/gateway/v1/", "/gateway/v1/models"),
    ],
)
@respx.mock
def test_proxy_model_discovery_preserves_the_api_base_path_and_upstream_namespaces(
    base_path: str, models_path: str
) -> None:
    respx.get(
        f"http://upstream-listing.test:4000{models_path}",
        headers={"Authorization": "Bearer test-proxy-key"},
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "chat-model"}, {"id": "vendor/chat-model"}]}))

    assert LiteLLMProxyChatConfig().get_models(
        api_base=f"http://upstream-listing.test:4000{base_path}", api_key="test-proxy-key"
    ) == ["litellm_proxy/chat-model", "litellm_proxy/vendor/chat-model"]


async def _gateway_embedding_via_injected_client(
    is_async: bool,
) -> tuple[CapturingTransport, litellm.EmbeddingResponse]:
    transport: Final = CapturingTransport(_GATEWAY_EMBEDDING_RESPONSE)
    response: Final = (
        await litellm.aembedding(
            model="litellm_proxy/my-vllm-model",
            input="Hello world",
            client=AsyncOpenAI(api_key="fake-key", http_client=httpx.AsyncClient(transport=transport)),
            api_base="my-custom-api-base",
        )
        if is_async
        else litellm.embedding(
            model="litellm_proxy/my-vllm-model",
            input="Hello world",
            client=OpenAI(api_key="fake-key", http_client=httpx.Client(transport=transport)),
            api_base="my-custom-api-base",
        )
    )
    return transport, response


def test_litellm_proxy_chat_transformation():
    """
    Assert messages are not transformed when calling litellm proxy
    """
    config = LiteLLMProxyChatConfig()
    file_content = [
        {"type": "text", "text": "What is this document about?"},
        {
            "type": "file",
            "file": {
                "file_id": "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",
                "format": "application/pdf",
            },
        },
    ]
    messages = [{"role": "user", "content": file_content}]
    assert config.transform_request(
        model="model",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    ) == {"model": "model", "messages": messages}


def test_litellm_gateway_from_sdk_with_user_param():
    from litellm.llms.litellm_proxy.chat.transformation import LiteLLMProxyChatConfig

    supported_params = LiteLLMProxyChatConfig().get_supported_openai_params(
        "openai/gpt-4o"
    )
    print(f"supported_params: {supported_params}")
    assert "user" in supported_params


@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk():
    litellm.set_verbose = True
    messages = [
        {
            "role": "user",
            "content": "Hello world",
        }
    ]
    from openai import OpenAI

    openai_client = OpenAI(api_key="fake-key")

    with patch.object(
        openai_client, "post", new=MagicMock()
    ) as mock_call:
        try:
            completion(
                model="litellm_proxy/my-vllm-model",
                messages=messages,
                response_format={"type": "json_object"},
                client=openai_client,
                api_base="my-custom-api-base",
                hello="world",
            )
        except Exception as e:
            print(e)

        mock_call.assert_called_once()

        print("Call KWARGS - {}".format(mock_call.call_args.kwargs["body"]))

        assert "hello" in mock_call.call_args.kwargs["options"]["extra_json"]


@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_embedding(is_async: bool):
    litellm.set_verbose = True
    litellm.turn_on_debug()

    transport, response = await _gateway_embedding_via_injected_client(is_async)

    request_body: Final = transport.request_bodies[0]
    assert "Hello world" == request_body["input"]
    assert "my-vllm-model" == request_body["model"]
    assert "encoding_format" not in request_body
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_embedding_under_foreign_cassette(tmp_path: Path):
    with rewound_new_episodes_cassette(tmp_path):
        sync_transport, _ = await _gateway_embedding_via_injected_client(is_async=False)
        async_transport, _ = await _gateway_embedding_via_injected_client(is_async=True)

    assert tuple(body["input"] for body in sync_transport.request_bodies) == ("Hello world",)
    assert tuple(body["input"] for body in async_transport.request_bodies) == ("Hello world",)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_image_edit(is_async):
    litellm.turn_on_debug()

    mock_response = {
        "created": 1,
        "data": [{"b64_json": ""}],
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = json.dumps(json_data)
            self.headers = {}

        def json(self):
            return self._json_data

    image_file = BytesIO(b"fake-image")

    if is_async:
        mock_post = AsyncMock(return_value=MockResponse(mock_response, 200))
        patch_target = "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post"
    else:
        mock_post = MagicMock(return_value=MockResponse(mock_response, 200))
        patch_target = "litellm.llms.custom_httpx.http_handler.HTTPHandler.post"

    with patch(patch_target, new=mock_post):
        if is_async:
            await litellm.aimage_edit(
                model="litellm_proxy/gpt-image-1",
                prompt="A test prompt",
                image=[image_file],
                api_base="http://my-proxy",
                api_key="sk-9876",
            )
            mock_post.assert_awaited_once()
        else:
            litellm.image_edit(
                model="litellm_proxy/gpt-image-1",
                prompt="A test prompt",
                image=[image_file],
                api_base="http://my-proxy",
                api_key="sk-9876",
            )
            mock_post.assert_called_once()

    called_kwargs = mock_post.call_args.kwargs
    assert called_kwargs["url"] == "http://my-proxy/images/edits"
    assert called_kwargs["headers"]["Authorization"] == "Bearer sk-9876"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_image_generation(is_async):
    litellm.turn_on_debug()

    if is_async:
        from openai import AsyncOpenAI

        openai_client = AsyncOpenAI(api_key="fake-key")
        mock_method = AsyncMock()
        patch_target = openai_client.images.generate
    else:
        from openai import OpenAI

        openai_client = OpenAI(api_key="fake-key")
        mock_method = MagicMock()
        patch_target = openai_client.images.generate

    with patch.object(patch_target.__self__, patch_target.__name__, new=mock_method):
        try:
            if is_async:
                response = await litellm.aimage_generation(
                    model="litellm_proxy/dall-e-3",
                    prompt="A beautiful sunset over mountains",
                    client=openai_client,
                    api_base="my-custom-api-base",
                )
            else:
                response = litellm.image_generation(
                    model="litellm_proxy/dall-e-3",
                    prompt="A beautiful sunset over mountains",
                    client=openai_client,
                    api_base="my-custom-api-base",
                )
            print("response=", response)
        except Exception as e:
            print("got error", e)

        mock_method.assert_called_once()

        print("Call KWARGS - {}".format(mock_method.call_args.kwargs))

        assert (
            "A beautiful sunset over mountains"
            == mock_method.call_args.kwargs["prompt"]
        )
        assert "dall-e-3" == mock_method.call_args.kwargs["model"]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_litellm_gateway_from_sdk_rerank(is_async):
    litellm.set_verbose = True
    litellm.turn_on_debug()

    if is_async:
        client = AsyncHTTPHandler()
        mock_method = AsyncMock()
        patch_target = client.post
    else:
        client = HTTPHandler()
        mock_method = MagicMock()
        patch_target = client.post

    with patch.object(client, "post", new=mock_method):
        mock_response = MagicMock(spec=LegacyAPIResponse)

        # Create a mock response similar to OpenAI's rerank response
        mock_response.text = json.dumps(
            {
                "id": "rerank-123456",
                "object": "reranking",
                "results": [
                    {
                        "index": 0,
                        "relevance_score": 0.9,
                        "document": {
                            "id": "0",
                            "text": "Machine learning is a field of study in artificial intelligence",
                        },
                    },
                    {
                        "index": 1,
                        "relevance_score": 0.2,
                        "document": {
                            "id": "1",
                            "text": "Biology is the study of living organisms",
                        },
                    },
                ],
                "model": "rerank-english-v2.0",
                "usage": {"prompt_tokens": 10, "total_tokens": 10},
            }
        )

        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.json = lambda: json.loads(mock_response.text)

        if is_async:
            mock_method.return_value = mock_response
        else:
            mock_method.return_value = mock_response

        try:
            if is_async:
                response = await litellm.arerank(
                    model="litellm_proxy/rerank-english-v2.0",
                    query="What is machine learning?",
                    documents=[
                        "Machine learning is a field of study in artificial intelligence",
                        "Biology is the study of living organisms",
                    ],
                    client=client,
                    api_base="my-custom-api-base",
                )
            else:
                response = litellm.rerank(
                    model="litellm_proxy/rerank-english-v2.0",
                    query="What is machine learning?",
                    documents=[
                        "Machine learning is a field of study in artificial intelligence",
                        "Biology is the study of living organisms",
                    ],
                    client=client,
                    api_base="my-custom-api-base",
                )
        except Exception as e:
            print(e)

        # Verify the request
        mock_method.assert_called_once()
        call_args = mock_method.call_args
        print("call_args=", call_args)

        # Check that the URL is correct
        assert "my-custom-api-base/v1/rerank" == call_args.kwargs["url"]

        # Check that the request body contains the expected data
        request_body = json.loads(call_args.kwargs["data"])
        assert request_body["query"] == "What is machine learning?"
        assert request_body["model"] == "rerank-english-v2.0"
        assert len(request_body["documents"]) == 2


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_speech(is_async):
    litellm.set_verbose = True

    if is_async:
        from openai import AsyncOpenAI

        openai_client = AsyncOpenAI(api_key="fake-key")
        mock_method = AsyncMock()
        patch_target = openai_client.audio.speech.create
    else:
        from openai import OpenAI

        openai_client = OpenAI(api_key="fake-key")
        mock_method = MagicMock()
        patch_target = openai_client.audio.speech.create

    with patch.object(patch_target.__self__, patch_target.__name__, new=mock_method):
        try:
            if is_async:
                await litellm.aspeech(
                    model="litellm_proxy/tts-1",
                    input="Hello, this is a test of text to speech",
                    voice="alloy",
                    client=openai_client,
                    api_base="my-custom-api-base",
                )
            else:
                litellm.speech(
                    model="litellm_proxy/tts-1",
                    input="Hello, this is a test of text to speech",
                    voice="alloy",
                    client=openai_client,
                    api_base="my-custom-api-base",
                )
        except Exception as e:
            print(e)

        mock_method.assert_called_once()

        print("Call KWARGS - {}".format(mock_method.call_args.kwargs))

        assert (
            "Hello, this is a test of text to speech"
            == mock_method.call_args.kwargs["input"]
        )
        assert "tts-1" == mock_method.call_args.kwargs["model"]
        assert "alloy" == mock_method.call_args.kwargs["voice"]


@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_structured_output():
    from pydantic import BaseModel

    class Result(BaseModel):
        answer: str

    litellm.set_verbose = True
    from openai import OpenAI

    openai_client = OpenAI(api_key="fake-key")

    with patch.object(
        openai_client, "post", new=MagicMock()
    ) as mock_call:
        try:
            litellm.completion(
                model="litellm_proxy/openai/gpt-4o",
                messages=[
                    {"role": "user", "content": "What is the capital of France?"}
                ],
                api_key="my-test-api-key",
                user="test",
                response_format=Result,
                base_url="https://litellm.ml-serving-internal.scale.com",
                client=openai_client,
            )
        except Exception as e:
            print(e)

        mock_call.assert_called_once()

        print("Call KWARGS - {}".format(mock_call.call_args.kwargs["body"]))
        json_schema = mock_call.call_args.kwargs["body"]["response_format"]
        assert "json_schema" in json_schema


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_litellm_gateway_from_sdk_transcription(is_async):
    litellm.set_verbose = True
    litellm.turn_on_debug()

    if is_async:
        from openai import AsyncOpenAI

        openai_client = AsyncOpenAI(api_key="fake-key")
        mock_method = AsyncMock()
        patch_target = openai_client.audio.transcriptions.create
    else:
        from openai import OpenAI

        openai_client = OpenAI(api_key="fake-key")
        mock_method = MagicMock()
        patch_target = openai_client.audio.transcriptions.create

    with patch.object(patch_target.__self__, patch_target.__name__, new=mock_method):
        try:
            if is_async:
                await litellm.atranscription(
                    model="litellm_proxy/whisper-1",
                    file=b"sample_audio",
                    client=openai_client,
                    api_base="my-custom-api-base",
                )
            else:
                litellm.transcription(
                    model="litellm_proxy/whisper-1",
                    file=b"sample_audio",
                    client=openai_client,
                    api_base="my-custom-api-base",
                )
        except Exception as e:
            print(e)

        mock_method.assert_called_once()

        print("Call KWARGS - {}".format(mock_method.call_args.kwargs))

        assert "whisper-1" == mock_method.call_args.kwargs["model"]


def test_litellm_gateway_from_sdk_with_response_cost_in_additional_headers():
    litellm.set_verbose = True
    litellm.turn_on_debug()

    from openai import OpenAI

    openai_client = OpenAI(api_key="fake-key")

    # Create mock response object
    mock_response = MagicMock(spec=LegacyAPIResponse)
    mock_response.headers = {"x-litellm-response-cost": "120"}
    mock_response.parse.return_value = litellm.ModelResponse(
        **{
            "id": "chatcmpl-BEkxQvRGp9VAushfAsOZCbhMFLsoy",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "logprobs": None,
                    "message": {
                        "content": "Hello! How can I assist you today?",
                        "refusal": None,
                        "role": "assistant",
                        "annotations": [],
                        "audio": None,
                        "function_call": None,
                        "tool_calls": None,
                    },
                }
            ],
            "created": 1742856796,
            "model": "gpt-4o-2024-08-06",
            "object": "chat.completion",
            "service_tier": "default",
            "system_fingerprint": "fp_6ec83003ad",
            "usage": {
                "completion_tokens": 10,
                "prompt_tokens": 9,
                "total_tokens": 19,
                "completion_tokens_details": {
                    "accepted_prediction_tokens": 0,
                    "audio_tokens": 0,
                    "reasoning_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
                "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
            },
        }
    )

    with patch.object(
        openai_client, "post",
        return_value=mock_response,
    ) as mock_call:
        response = litellm.completion(
            model="litellm_proxy/gpt-4o",
            messages=[{"role": "user", "content": "Hello world"}],
            api_base="http://0.0.0.0:4000",
            api_key="sk-PIp1h0RekR",
            client=openai_client,
        )

        # Assert the headers were properly passed through
        print(f"additional_headers: {response._hidden_params['additional_headers']}")
        assert (
            response._hidden_params["additional_headers"][
                "llm_provider-x-litellm-response-cost"
            ]
            == "120"
        )

        assert response._hidden_params["response_cost"] == 120


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_litellm_gateway_image_generation_direct(is_async):
    """Test image generation using the litellm_proxy provider directly."""
    litellm.turn_on_debug()

    # Create mock response that matches OpenAI's response structure
    mock_openai_response = MagicMock()
    mock_openai_response.model_dump.return_value = {
        "created": 1,
        "data": [{"url": "https://example.com/image.png"}],
    }
    mock_raw_response = MagicMock(spec=LegacyAPIResponse)
    mock_raw_response.parse.return_value = mock_openai_response
    mock_raw_response.headers = {}

    if is_async:
        # Mock the AsyncOpenAI client that gets created inside _get_openai_client
        mock_async_client = AsyncMock()
        mock_async_client.images.with_raw_response.generate = AsyncMock(return_value=mock_raw_response)

        with patch(
            "litellm.llms.openai.openai.AsyncOpenAI", return_value=mock_async_client
        ) as mock_async_constructor:
            response = await litellm.aimage_generation(
                model="litellm_proxy/dall-e-3",
                prompt="A beautiful sunset over mountains",
                api_base="http://my-proxy",
                api_key="sk-9876",
            )

            # Verify the AsyncOpenAI client constructor was called with correct parameters
            mock_async_constructor.assert_called_once()
            constructor_kwargs = mock_async_constructor.call_args.kwargs
            print("KWARGS to Async OpenAI constructor=", constructor_kwargs)
            assert constructor_kwargs["api_key"] == "sk-9876"
            assert constructor_kwargs["base_url"] == "http://my-proxy"

            # Verify the AsyncOpenAI client was called correctly
            mock_async_client.images.with_raw_response.generate.assert_awaited_once()
            call_kwargs = mock_async_client.images.with_raw_response.generate.call_args.kwargs
            assert call_kwargs["model"] == "dall-e-3"
            assert call_kwargs["prompt"] == "A beautiful sunset over mountains"
    else:
        # Mock the sync OpenAI client that gets created inside _get_openai_client
        mock_sync_client = MagicMock()
        mock_sync_client.images.with_raw_response.generate.return_value = mock_raw_response

        with patch(
            "litellm.llms.openai.openai.OpenAI", return_value=mock_sync_client
        ) as mock_sync_constructor:
            response = litellm.image_generation(
                model="litellm_proxy/dall-e-3",
                prompt="A beautiful sunset over mountains",
                api_base="http://my-proxy",
                api_key="sk-9876",
            )

            # Verify the OpenAI client constructor was called with correct parameters
            mock_sync_constructor.assert_called_once()
            constructor_kwargs = mock_sync_constructor.call_args.kwargs
            assert constructor_kwargs["api_key"] == "sk-9876"
            assert constructor_kwargs["base_url"] == "http://my-proxy"

            # Verify the OpenAI client was called correctly
            mock_sync_client.images.with_raw_response.generate.assert_called_once()
            call_kwargs = mock_sync_client.images.with_raw_response.generate.call_args.kwargs
            assert call_kwargs["model"] == "dall-e-3"
            assert call_kwargs["prompt"] == "A beautiful sunset over mountains"

    # Verify the response structure
    assert response is not None
    assert hasattr(response, "data") or isinstance(response, dict)


@pytest.mark.respx(assert_all_called=False)
def test_litellm_gateway_from_sdk_with_thinking_param(respx_mock):
    respx_mock.route(host="0.0.0.0", port=4000).mock(side_effect=httpx.ConnectError("[Errno 61] Connection refused"))
    with pytest.raises(Exception, match=re.escape("Connection error.")) as exc_info:
        response = litellm.completion(
            model="litellm_proxy/anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "Hello world"}],
            api_base="http://0.0.0.0:4000",
            api_key="sk-PIp1h0RekR",
            thinking={"type": "enabled", "max_budget": 100},
        )
    e = exc_info.value
    assert "Connection error." in str(e)


def test_translate_developer_role_leaves_a_later_developer_message_in_place_for_the_downstream_proxy() -> None:
    translated: Final = LiteLLMProxyChatConfig().translate_developer_role_to_system_role(
        messages=[
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Hi there"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        model="fireworks-qwen",
        custom_llm_provider="litellm_proxy",
        api_base="http://inner-proxy:4000",
        model_info=None,
    )

    assert list(translated) == [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hi there"},
        {"role": "system", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]


@pytest.mark.parametrize("turn", [TURN, FORWARDED_TURN], ids=["text_offset", "already_forwarded"])
def test_litellm_proxy_gets_plain_thinking_blocks_and_can_restore_the_order(turn: dict[str, object]) -> None:
    sent: Final = assistant_turn_sent_upstream("litellm_proxy/claude", turn)

    assert sent == FORWARDED_TURN
    replayed: Final = anthropic_messages_pt([MESSAGES[0], sent, MESSAGES[2]], "claude-opus-5-6", "anthropic")
    assert replayed[1] == {"role": "assistant", "content": WRITTEN}
