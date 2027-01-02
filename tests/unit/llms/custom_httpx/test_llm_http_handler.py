import asyncio
import base64
import hashlib
import inspect
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from unittest.mock import AsyncMock, Mock, patch

import httpcore
import httpx
import pytest
import respx
import websockets.exceptions
from h2.events import ConnectionTerminated
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import MAX_IMAGE_FAN_OUT_REQUESTS
from litellm.images.fan_out import merge_image_responses
from litellm.integrations.code_interpreter_interception.handler import (
    LITELLM_CODE_EXECUTION_TOOL_NAME,
    CodeInterpreterInterceptionLogger,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, on
from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.llms.anthropic.skills.transformation import AnthropicSkillsConfig
from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig
from litellm.llms.azure.vector_stores.transformation import AzureOpenAIVectorStoreConfig
from litellm.llms.azure.videos.transformation import AzureVideoConfig
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.llms.base_llm.files.transformation import BaseFilesConfig
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.base_llm.image_generation.transformation import BaseImageGenerationConfig
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse
from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig
from litellm.llms.bedrock.base_aws_llm import SignsRequestsWithAWS
from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
from litellm.llms.s3_vectors.vector_stores.transformation import S3VectorsVectorStoreConfig
from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeMessagesConfig,
)
from litellm.llms.brave.search.transformation import BraveSearchConfig
from litellm.llms.chatgpt.authenticator import Authenticator as ChatGPTAuthenticator
from litellm.llms.chatgpt.responses.transformation import ChatGPTResponsesAPIConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler, MaskedHTTPStatusError
from litellm.llms.custom_httpx.llm_http_handler import (
    BaseLLMHTTPHandler,
    _collect_ws_project_quota_callbacks,
    _collect_ws_token_limit_callbacks,
    _google_genai_streaming_hidden_params,
    _has_pre_call_deployment_hook,
    _rust_responses_websocket_enabled,
)
from litellm.llms.gemini.image_edit.transformation import GeminiImageEditConfig
from litellm.llms.gemini.image_generation.transformation import GoogleImageGenConfig
from litellm.llms.minimax.videos.transformation import MinimaxVideoConfig
from litellm.llms.mistral.files.transformation import MistralFilesConfig
from litellm.llms.openai.evals.transformation import OpenAIEvalsConfig
from litellm.llms.openai.vector_store_files.transformation import OpenAIVectorStoreFilesConfig
from litellm.llms.openai.vector_stores.transformation import OpenAIVectorStoreConfig
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.llms.tinyfish.search.transformation import TinyfishSearchConfig
from litellm.llms.vertex_ai.image_edit.vertex_gemini_transformation import VertexAIGeminiImageEditConfig
from litellm.responses.streaming_iterator import (
    BaseResponsesAPIStreamingIterator,
    MockResponsesAPIStreamingIterator,
    ResponsesAPIStreamingIterator,
    SyncResponsesAPIStreamingIterator,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.integrations.custom_logger import (
    WEBSEARCH_INTERCEPTION_PREFIX,
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
)
from litellm.types.llms.openai import (
    HttpxBinaryResponseContent,
    ResponseCompletedEvent,
    ResponseInputParam,
    ResponsesAPIResponse,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    CallTypes,
    ImageObject,
    ImageResponse,
    ModelResponse,
    ProviderSpecificHeader,
    TranscriptionResponse,
)
from tests.unit.llms.bedrock.event_loop_probe import host_in_loop_probing_vault

_ACTIVE_KEY = "_code_interpreter_interception_active"
_SANDBOX_KEY = "_code_interpreter_interception_sandbox_key"


async def _get_search_with_client(
    client: HTTPHandler | AsyncHTTPHandler, provider_config: BaseSearchConfig | None = None
) -> SearchResponse:
    result: Final = BaseLLMHTTPHandler().search(
        query="test",
        optional_params={},
        timeout=5,
        logging_obj=Mock(),
        api_key="test-key",
        api_base="https://search.example.test/",
        custom_llm_provider="tinyfish" if isinstance(provider_config, TinyfishSearchConfig) else "brave",
        client=client,
        asearch=isinstance(client, AsyncHTTPHandler),
        provider_config=provider_config or BraveSearchConfig(),
    )
    return await result if asyncio.iscoroutine(result) else result


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("status_code", (400, 401, 403, 422, 429, 500))
async def test_get_search_raises_provider_http_errors(is_async: bool, status_code: int) -> None:
    upstream_response: Final = httpx.Response(
        status_code, json={"error": "rejected request"}, headers={"retry-after": "7"}
    )
    transport: Final = httpx.MockTransport(lambda request: upstream_response)
    async with httpx.AsyncClient(transport=transport) as async_client:
        with httpx.Client(transport=transport) as sync_client:
            client: Final = AsyncHTTPHandler() if is_async else HTTPHandler(client=sync_client)
            if isinstance(client, AsyncHTTPHandler):
                await client.close()
                client.client = async_client
            with pytest.raises(BaseLLMException) as error:
                await _get_search_with_client(client)
            assert error.value.status_code == status_code
            assert "rejected request" in error.value.message
            assert error.value.headers is not None
            assert error.value.headers["retry-after"] == "7"
            assert error.value.response.json() == {"error": "rejected request"}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("has_results", (False, True))
async def test_get_search_preserves_successful_results(is_async: bool, has_results: bool) -> None:
    results: Final = (
        [{"title": "Example", "url": "https://example.com", "description": "Example snippet"}] if has_results else []
    )
    transport: Final = httpx.MockTransport(lambda request: httpx.Response(200, json={"web": {"results": results}}))
    async with httpx.AsyncClient(transport=transport) as async_client:
        with httpx.Client(transport=transport) as sync_client:
            client: Final = AsyncHTTPHandler() if is_async else HTTPHandler(client=sync_client)
            if isinstance(client, AsyncHTTPHandler):
                await client.close()
                client.client = async_client
            response: Final = await _get_search_with_client(client)
            assert response.object == "search"
            assert len(response.results) == int(has_results)
            if has_results:
                assert response.results[0].title == "Example"
                assert response.results[0].url == "https://example.com"
                assert response.results[0].snippet == "Example snippet"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_get_search_preserves_tinyfish_http_error_formatting(is_async: bool) -> None:
    upstream_response: Final = httpx.Response(
        429,
        json={"error": {"code": "RATE_LIMIT_EXCEEDED", "message": "rate limit exceeded"}},
        headers={"retry-after": "7"},
    )
    transport: Final = httpx.MockTransport(lambda request: upstream_response)
    async with httpx.AsyncClient(transport=transport) as async_client:
        with httpx.Client(transport=transport) as sync_client:
            client: Final = AsyncHTTPHandler() if is_async else HTTPHandler(client=sync_client)
            if isinstance(client, AsyncHTTPHandler):
                await client.close()
                client.client = async_client
            with pytest.raises(BaseLLMException) as error:
                await _get_search_with_client(client, TinyfishSearchConfig())
            assert error.value.status_code == 429
            assert error.value.message == (
                "TinyFish Search: rate limit exceeded. See https://docs.tinyfish.ai/search-api for details."
            )
            assert error.value.headers is not None
            assert error.value.headers["retry-after"] == "7"


def test_a_caller_fake_stream_is_honored_and_kept_off_the_wire(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-fake-stream",
                "object": "chat.completion",
                "created": 1,
                "model": "mistral-small-latest",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    chunks: Final = list(
        litellm.completion(
            model="mistral/mistral-small-latest",
            api_key="fake-mistral-key",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            fake_stream=True,
        )
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert "fake_stream" not in sent, sent
    assert sent.get("stream") is not True, sent
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "ok"


def test_prepare_fake_stream_request():
    # Initialize the BaseLLMHTTPHandler
    handler = BaseLLMHTTPHandler()

    # Test case 1: fake_stream is True
    stream = True
    data = {
        "stream": True,
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    fake_stream = True

    result_stream, result_data = handler._prepare_fake_stream_request(stream=stream, data=data, fake_stream=fake_stream)

    # Verify that stream is set to False
    assert result_stream is False
    # Verify that "stream" key is removed from data
    assert "stream" not in result_data
    # Verify other data remains unchanged
    assert result_data["model"] == "gpt-4"
    assert result_data["messages"] == [{"role": "user", "content": "Hello"}]

    # Test case 2: fake_stream is False
    stream = True
    data = {
        "stream": True,
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    fake_stream = False

    result_stream, result_data = handler._prepare_fake_stream_request(stream=stream, data=data, fake_stream=fake_stream)

    # Verify that stream remains True
    assert result_stream is True
    # Verify that data remains unchanged
    assert "stream" in result_data
    assert result_data["stream"] is True
    assert result_data["model"] == "gpt-4"
    assert result_data["messages"] == [{"role": "user", "content": "Hello"}]

    # Test case 3: data doesn't have stream key but fake_stream is True
    stream = True
    data = {"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}
    fake_stream = True

    result_stream, result_data = handler._prepare_fake_stream_request(stream=stream, data=data, fake_stream=fake_stream)

    # Verify that stream is set to False
    assert result_stream is False
    # Verify that data remains unchanged (since there was no stream key to remove)
    assert "stream" not in result_data
    assert result_data["model"] == "gpt-4"
    assert result_data["messages"] == [{"role": "user", "content": "Hello"}]


def test_response_api_handler_streams_when_provider_transform_adds_stream():
    handler = BaseLLMHTTPHandler()
    config = Mock()
    config.validate_environment.return_value = {}
    config.get_complete_url.return_value = "https://chatgpt.example.com/responses"
    config.transform_responses_api_request.return_value = {
        "model": "gpt-5.3-codex",
        "input": "hi",
        "stream": True,
    }
    config.sign_request.return_value = ({}, None)
    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://chatgpt.example.com/responses"),
        )
    )
    logging_obj = Mock()

    handler.response_api_handler(
        model="gpt-5.3-codex",
        input="hi",
        responses_api_provider_config=config,
        response_api_optional_request_params={},
        custom_llm_provider="chatgpt",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
        client=client,
    )

    assert client.post.call_args.kwargs["stream"] is True
    assert client.post.call_args.kwargs["json"]["stream"] is True


def test_response_api_handler_runs_agentic_hooks_in_sync_path(monkeypatch):
    handler = BaseLLMHTTPHandler()
    config = Mock()
    config.validate_environment.return_value = {}
    config.get_complete_url.return_value = "https://chatgpt.example.com/responses"
    config.transform_responses_api_request.return_value = {
        "model": "gpt-5",
        "input": "hi",
    }
    config.sign_request.return_value = ({}, None)
    initial_response = Mock()
    final_response = Mock()
    config.transform_response_api_response.return_value = initial_response

    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://chatgpt.example.com/responses"),
        )
    )
    logging_obj = Mock()

    monkeypatch.setattr(handler, "_has_agentic_completion_hook", Mock(return_value=True))
    hook_mock = AsyncMock(return_value=final_response)
    monkeypatch.setattr(handler, "_call_agentic_completion_hooks", hook_mock)

    response = handler.response_api_handler(
        model="gpt-5",
        input="hi",
        responses_api_provider_config=config,
        response_api_optional_request_params={},
        custom_llm_provider="openai",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
        client=client,
    )

    assert response is final_response
    hook_mock.assert_awaited_once()
    assert hook_mock.call_args.kwargs["api_surface"] == "responses"
    assert hook_mock.call_args.kwargs["messages"] == [{"role": "user", "content": "hi"}]


def test_response_api_handler_runs_responses_pre_call_hook_before_transform():
    handler = BaseLLMHTTPHandler()
    config = Mock()
    config.validate_environment.return_value = {}
    config.get_complete_url.return_value = "https://api.openai.com/v1/responses"
    config.sign_request.return_value = ({}, None)
    initial_response = ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        output=[],
        status="completed",
        model="gpt-5",
    )
    config.transform_response_api_response.return_value = initial_response

    def transform_responses_api_request(**kwargs):
        return {
            "model": kwargs["model"],
            "input": kwargs["input"],
            **kwargs["response_api_optional_request_params"],
        }

    config.transform_responses_api_request.side_effect = transform_responses_api_request
    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
        )
    )
    logging_obj = Mock()
    logging_obj.dynamic_success_callbacks = []

    old_callbacks = list(litellm.callbacks)
    litellm.callbacks = [CodeInterpreterInterceptionLogger()]
    try:
        response = handler.response_api_handler(
            model="gpt-5",
            input="use code",
            responses_api_provider_config=config,
            response_api_optional_request_params={
                "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}]
            },
            custom_llm_provider="openai",
            litellm_params=GenericLiteLLMParams(api_key="sk-test"),
            logging_obj=logging_obj,
            client=client,
        )
    finally:
        litellm.callbacks = old_callbacks

    assert response is initial_response
    transform_kwargs = config.transform_responses_api_request.call_args.kwargs
    tools = transform_kwargs["response_api_optional_request_params"]["tools"]
    assert not any(tool.get("type") == "code_interpreter" for tool in tools)
    assert any(
        tool.get("type") == "function" and tool.get("name") == LITELLM_CODE_EXECUTION_TOOL_NAME for tool in tools
    )
    hook_litellm_params = transform_kwargs["litellm_params"]
    assert hook_litellm_params.get(_ACTIVE_KEY) is True
    assert hook_litellm_params.get(_SANDBOX_KEY)


class _AgenticLoopKwargsRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen_kwargs: Mapping[str, object] = MappingProxyType({})

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, object],
    ) -> tuple[bool, dict[str, object]]:
        self.seen_kwargs = MappingProxyType(dict(kwargs))
        return False, {}


class _SentRequestRecorder:
    def __init__(self) -> None:
        self.body: Mapping[str, object] = MappingProxyType({})

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.body = MappingProxyType(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "gpt-4o",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        )


def test_response_api_handler_sends_no_stream_options_when_web_search_forces_a_non_streaming_call(
    monkeypatch: pytest.MonkeyPatch,
):
    sent: Final = _SentRequestRecorder()
    recorder: Final = _AgenticLoopKwargsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["azure"]), recorder])
    logging_obj: Final = Mock()
    logging_obj.dynamic_success_callbacks = []

    BaseLLMHTTPHandler().response_api_handler(
        model="gpt-4o",
        input="what is new in litellm?",
        responses_api_provider_config=AzureOpenAIResponsesAPIConfig(),
        response_api_optional_request_params={
            "stream": True,
            "stream_options": {"include_obfuscation": True},
            "tools": [{"type": "web_search"}],
        },
        custom_llm_provider="azure",
        litellm_params=GenericLiteLLMParams(
            api_key="sk-test",
            api_base="https://example.openai.azure.com",
            api_version="2025-04-01-preview",
            stream_options={"include_obfuscation": True},
        ),
        logging_obj=logging_obj,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(sent.respond))),
    )

    assert sent.body["stream"] is False
    assert "stream_options" not in sent.body
    assert "stream_options" not in recorder.seen_kwargs


def _reasoning_answer_without_a_search(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_upstream",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-4o",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_upstream",
                    "encrypted_content": "blob_upstream",
                    "summary": [{"type": "summary_text", "text": "no search needed"}],
                },
                {
                    "type": "message",
                    "id": "msg_upstream",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        },
    )


def _web_search_stream_kwargs(affinity: bool, converted_by_the_client_hook: bool) -> dict[str, object]:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o",
        messages=[{"role": "user", "content": "say hello"}],
        stream=True,
        call_type=CallTypes.responses.value,
        start_time=time.time(),
        litellm_call_id="web-search-stream",
        function_id="web-search-stream",
    )
    return {
        "model": "gpt-4o",
        "input": "say hello",
        "responses_api_provider_config": AzureOpenAIResponsesAPIConfig(),
        "response_api_optional_request_params": {
            "stream": not converted_by_the_client_hook,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "tools": [{"type": "web_search"}],
        },
        "custom_llm_provider": "azure",
        "litellm_params": GenericLiteLLMParams(
            api_key="sk-test",
            api_base="https://example.openai.azure.com",
            api_version="2025-04-01-preview",
            **{f"{WEBSEARCH_INTERCEPTION_PREFIX}_converted_stream": converted_by_the_client_hook},
        ),
        "logging_obj": logging_obj,
        "litellm_metadata": {"encrypted_content_affinity_enabled": affinity, "model_info": {"id": "deploy-b"}},
    }


def _assert_streamed_ids_carry_the_deployment(events: Sequence[object], affinity: bool) -> None:
    done_reasoning: Final = next(
        event.item
        for event in events
        if getattr(event, "type", None) == "response.output_item.done" and event.item.type == "reasoning"
    )
    completed: Final = next(event.response for event in events if getattr(event, "type", None) == "response.completed")
    assert (done_reasoning.id, done_reasoning.encrypted_content) == (
        (completed.output[0].id, completed.output[0].encrypted_content)
    )
    assert ResponsesAPIRequestUtils.decode_encrypted_item_id(done_reasoning.id) == (
        {"model_id": "deploy-b", "item_id": "rs_upstream"} if affinity else None
    )
    assert ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(done_reasoning.encrypted_content) == (
        "deploy-b" if affinity else None,
        "blob_upstream",
    )
    assert ResponsesAPIRequestUtils.decode_responses_api_response_id(completed.id) == {
        "custom_llm_provider": "azure",
        "model_id": "deploy-b",
        "response_id": "resp_upstream",
    }


@pytest.mark.parametrize("affinity", [True, False], ids=["affinity-on", "affinity-off"])
def test_web_search_stream_answered_without_a_search_carries_the_deployment_ids(
    affinity: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["azure"])])

    streamed: Final = BaseLLMHTTPHandler().response_api_handler(
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_reasoning_answer_without_a_search))),
        **_web_search_stream_kwargs(affinity, converted_by_the_client_hook=False),
    )

    assert isinstance(streamed, MockResponsesAPIStreamingIterator)
    _assert_streamed_ids_carry_the_deployment(list(streamed), affinity)


@pytest.mark.asyncio
@pytest.mark.parametrize("affinity", [True, False], ids=["affinity-on", "affinity-off"])
async def test_async_web_search_stream_answered_without_a_search_carries_the_deployment_ids(
    affinity: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["azure"])])

    streamed: Final = await BaseLLMHTTPHandler().async_response_api_handler(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_reasoning_answer_without_a_search)),
        **_web_search_stream_kwargs(affinity, converted_by_the_client_hook=True),
    )

    assert isinstance(streamed, MockResponsesAPIStreamingIterator)
    _assert_streamed_ids_carry_the_deployment([event async for event in streamed], affinity)


class _DeploymentSuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.request_data: dict[str, object] | None = None
        self.called = asyncio.Event()

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, object], response: object, call_type: CallTypes | None
    ) -> None:
        self.request_data = request_data
        self.called.set()


@pytest.mark.asyncio
async def test_web_search_stream_hands_the_request_to_post_success_hooks(monkeypatch: pytest.MonkeyPatch):
    recorder: Final = _DeploymentSuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["azure"]), recorder])

    streamed: Final = await BaseLLMHTTPHandler().async_response_api_handler(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_reasoning_answer_without_a_search)),
        **_web_search_stream_kwargs(affinity=True, converted_by_the_client_hook=True),
    )
    _ = [event async for event in streamed]
    await asyncio.wait_for(recorder.called.wait(), timeout=5)

    assert recorder.request_data is not None
    assert recorder.request_data["tools"] == [{"type": "web_search"}]
    assert recorder.request_data["include"] == ["reasoning.encrypted_content"]


class _LookupLoop(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.runs = 0

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, object],
    ) -> tuple[bool, dict[str, object]]:
        return True, {"tool_calls": [{"id": "call_lookup", "name": "lookup"}]}

    async def async_run_agentic_loop(
        self,
        tools: dict,
        model: str,
        messages: list[dict],
        response: object,
        anthropic_messages_provider_config: object,
        anthropic_messages_optional_request_params: dict,
        logging_obj: object,
        stream: bool,
        kwargs: dict,
    ) -> object:
        self.runs += 1
        return response


def _a_lookup_call(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-4o",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_lookup",
                    "name": "lookup",
                    "arguments": "{}",
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        },
    )


@pytest.mark.parametrize("allowed_name,runs", [("get_time", 0), ("lookup", 1)])
def test_response_api_handler_runs_no_hook_call_the_allowed_tools_choice_excludes(allowed_name: str, runs: int):
    hook: Final = _LookupLoop()

    response: Final = BaseLLMHTTPHandler().response_api_handler(
        model="gpt-4o",
        input="what time is it?",
        responses_api_provider_config=AzureOpenAIResponsesAPIConfig(),
        response_api_optional_request_params={
            "tools": [
                {"type": "function", "name": "get_time", "parameters": {"type": "object", "properties": {}}},
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}},
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": allowed_name}],
            },
        },
        custom_llm_provider="azure",
        litellm_params=GenericLiteLLMParams(
            api_key="sk-test", api_base="https://example.openai.azure.com", api_version="2025-04-01-preview"
        ),
        logging_obj=Mock(litellm_call_id="call-1", dynamic_success_callbacks=[hook], model_call_details={}),
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_a_lookup_call))),
    )

    assert hook.runs == runs
    assert isinstance(response, ResponsesAPIResponse)
    assert len(response.output) == runs


@pytest.mark.asyncio
async def test_async_response_api_handler_streams_when_provider_transform_adds_stream():
    handler = BaseLLMHTTPHandler()
    config = Mock()
    config.validate_environment.return_value = {}
    config.get_complete_url.return_value = "https://chatgpt.example.com/responses"
    config.async_transform_responses_api_request = AsyncMock(
        return_value={"model": "gpt-5.3-codex", "input": "hi", "stream": True}
    )
    config.sign_request.return_value = ({}, None)
    client = AsyncHTTPHandler()
    client.post = AsyncMock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://chatgpt.example.com/responses"),
        )
    )
    logging_obj = Mock()
    logging_obj.dynamic_success_callbacks = None

    await handler.async_response_api_handler(
        model="gpt-5.3-codex",
        input="hi",
        responses_api_provider_config=config,
        response_api_optional_request_params={},
        custom_llm_provider="chatgpt",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
        client=client,
    )

    assert client.post.call_args.kwargs["stream"] is True
    assert client.post.call_args.kwargs["json"]["stream"] is True


@pytest.mark.asyncio
async def test_async_response_api_handler_validates_environment_off_the_event_loop() -> None:
    def validate_environment(**_kwargs: object) -> dict[str, str]:
        return {"validated-on-thread": str(threading.get_ident()), "x-override": "provider"}

    config: Final = Mock()
    config.validate_environment.side_effect = validate_environment
    config.pin_provider_owned_headers.side_effect = lambda headers, _litellm_params: headers
    config.get_complete_url.return_value = "https://responses.example.com/v1/responses"
    config.async_transform_responses_api_request = AsyncMock(return_value={"model": "model", "input": "hi"})
    config.sign_request.return_value = ({}, None)
    client: Final = AsyncMock(spec=AsyncHTTPHandler)
    client.post.return_value = httpx.Response(
        200,
        request=httpx.Request("POST", "https://responses.example.com/v1/responses"),
    )
    logging_obj: Final = Mock()
    logging_obj.dynamic_success_callbacks = None

    await BaseLLMHTTPHandler().async_response_api_handler(
        model="model",
        input="hi",
        responses_api_provider_config=config,
        response_api_optional_request_params={},
        custom_llm_provider="test",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
        client=client,
        extra_headers={"x-override": "caller"},
    )

    validated_headers: Final = config.async_transform_responses_api_request.await_args.kwargs["headers"]
    assert validated_headers["validated-on-thread"] != str(threading.get_ident())
    assert validated_headers["x-override"] == "caller"
    client.post.assert_awaited_once()


_CHATGPT_SSE_BODY = (
    "event: response.output_item.done\n"
    'data: {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", '
    '"id": "msg_1", "status": "completed", "role": "assistant", "content": [{"type": "output_text", '
    '"text": "aggregated", "annotations": []}]}}\n'
    "\n"
    "event: response.completed\n"
    'data: {"type": "response.completed", "response": {"id": "resp_1", "object": "response", '
    '"created_at": 1, "model": "gpt-5.3-codex", "status": "completed", "output": [], '
    '"parallel_tool_calls": false, "tool_choice": "auto", "tools": [], '
    '"usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}}}\n'
    "\n"
)


def _chatgpt_sse_response():
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_CHATGPT_SSE_BODY.encode(),
        request=httpx.Request("POST", "https://chatgpt.example.com/responses"),
    )


def _chatgpt_responses_logging_obj():
    logging_obj = Mock()
    logging_obj.dynamic_success_callbacks = None
    logging_obj.async_success_handler = AsyncMock()
    return logging_obj


def _chatgpt_responses_config():
    authenticator = Mock(spec=ChatGPTAuthenticator)
    authenticator.get_access_token.return_value = "access-test"
    authenticator.get_account_id.return_value = "acct-test"
    return ChatGPTResponsesAPIConfig(authenticator=authenticator)


def _chatgpt_handler_kwargs(caller_params, client):
    return {
        "model": "gpt-5.3-codex",
        "input": "hi",
        "responses_api_provider_config": _chatgpt_responses_config(),
        "response_api_optional_request_params": caller_params,
        "custom_llm_provider": "chatgpt",
        "litellm_params": GenericLiteLLMParams(api_key="sk-test", api_base="https://chatgpt.example.com"),
        "logging_obj": _chatgpt_responses_logging_obj(),
        "client": client,
    }


def _assert_aggregated_chatgpt_response(result):
    assert not isinstance(result, BaseResponsesAPIStreamingIterator)
    assert isinstance(result, ResponsesAPIResponse)
    assert result.id == "resp_1"
    assert result.output[0].content[0].text == "aggregated"


@pytest.mark.parametrize("caller_params", [{}, {"stream": False}])
def test_response_api_handler_aggregates_chatgpt_sse_for_a_non_streaming_caller(caller_params):
    handler = BaseLLMHTTPHandler()
    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(return_value=_chatgpt_sse_response())

    result = handler.response_api_handler(**_chatgpt_handler_kwargs(caller_params, client))

    assert client.post.call_args.kwargs["json"]["stream"] is True
    _assert_aggregated_chatgpt_response(result)


def test_response_api_handler_streams_chatgpt_sse_for_a_streaming_caller():
    handler = BaseLLMHTTPHandler()
    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(return_value=_chatgpt_sse_response())

    result = handler.response_api_handler(**_chatgpt_handler_kwargs({"stream": True}, client))

    assert isinstance(result, BaseResponsesAPIStreamingIterator)
    assert [event.type for event in result][-1] == "response.completed"


def test_response_api_handler_streams_chatgpt_sse_for_an_extra_body_streaming_caller():
    handler = BaseLLMHTTPHandler()
    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(return_value=_chatgpt_sse_response())

    result = handler.response_api_handler(extra_body={"stream": True}, **_chatgpt_handler_kwargs({}, client))

    assert isinstance(result, BaseResponsesAPIStreamingIterator)
    assert [event.type for event in result][-1] == "response.completed"


def test_response_api_handler_fake_streams_only_for_a_streaming_caller():
    handler = BaseLLMHTTPHandler()
    client = HTTPHandler(client=httpx.Client())
    client.post = Mock(return_value=_chatgpt_sse_response())

    streamed = handler.response_api_handler(fake_stream=True, **_chatgpt_handler_kwargs({"stream": True}, client))
    assert isinstance(streamed, MockResponsesAPIStreamingIterator)

    client.post = Mock(return_value=_chatgpt_sse_response())
    aggregated = handler.response_api_handler(fake_stream=True, **_chatgpt_handler_kwargs({}, client))
    _assert_aggregated_chatgpt_response(aggregated)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_params", [{}, {"stream": False}])
async def test_async_response_api_handler_aggregates_chatgpt_sse_for_a_non_streaming_caller(caller_params):
    handler = BaseLLMHTTPHandler()
    client = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=_chatgpt_sse_response())

    result = await handler.async_response_api_handler(**_chatgpt_handler_kwargs(caller_params, client))

    assert client.post.call_args.kwargs["json"]["stream"] is True
    _assert_aggregated_chatgpt_response(result)


@pytest.mark.asyncio
async def test_async_response_api_handler_streams_chatgpt_sse_for_a_streaming_caller():
    handler = BaseLLMHTTPHandler()
    client = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=_chatgpt_sse_response())

    result = await handler.async_response_api_handler(**_chatgpt_handler_kwargs({"stream": True}, client))

    assert isinstance(result, BaseResponsesAPIStreamingIterator)
    assert [event.type async for event in result][-1] == "response.completed"


@pytest.mark.asyncio
async def test_async_response_api_handler_streams_chatgpt_sse_for_an_extra_body_streaming_caller():
    handler = BaseLLMHTTPHandler()
    client = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=_chatgpt_sse_response())

    result = await handler.async_response_api_handler(
        extra_body={"stream": True}, **_chatgpt_handler_kwargs({}, client)
    )

    assert isinstance(result, BaseResponsesAPIStreamingIterator)
    assert [event.type async for event in result][-1] == "response.completed"


@pytest.mark.asyncio
async def test_async_response_api_handler_fake_streams_only_for_a_streaming_caller():
    handler = BaseLLMHTTPHandler()
    client = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=_chatgpt_sse_response())

    streamed = await handler.async_response_api_handler(
        fake_stream=True, **_chatgpt_handler_kwargs({"stream": True}, client)
    )
    assert isinstance(streamed, MockResponsesAPIStreamingIterator)

    client.post = AsyncMock(return_value=_chatgpt_sse_response())
    aggregated = await handler.async_response_api_handler(fake_stream=True, **_chatgpt_handler_kwargs({}, client))
    _assert_aggregated_chatgpt_response(aggregated)


@pytest.mark.asyncio
async def test_async_response_api_handler_streaming_passes_logging_obj_to_post():
    """LIT-5466: @track_llm_api_timing only records llm_api_duration_ms when the POST
    receives logging_obj; without it streaming /v1/responses never gets
    x-litellm-overhead-duration-ms (the non-streaming site is pinned by
    test_async_responses_records_llm_api_duration below)."""
    handler = BaseLLMHTTPHandler()
    config = Mock()
    config.validate_environment.return_value = {}
    config.get_complete_url.return_value = "https://chatgpt.example.com/responses"
    config.async_transform_responses_api_request = AsyncMock(
        return_value={"model": "gpt-5", "input": "hi", "stream": True}
    )
    config.sign_request.return_value = ({}, None)
    client = AsyncHTTPHandler()
    client.post = AsyncMock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://chatgpt.example.com/responses"),
        )
    )
    logging_obj = Mock()

    await handler.async_response_api_handler(
        model="gpt-5",
        input="hi",
        responses_api_provider_config=config,
        response_api_optional_request_params={"stream": True},
        custom_llm_provider="chatgpt",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
        client=client,
    )

    assert client.post.call_args.kwargs["logging_obj"] is logging_obj


@pytest.mark.asyncio
async def test_async_response_api_handler_posts_the_async_transform_hook_result():
    """A provider whose request transform must await (Bedrock inlines remote image URLs)
    overrides the async hook; the async handler has to send that result, not the sync one."""
    handler = BaseLLMHTTPHandler()
    config = Mock()
    config.validate_environment.return_value = {}
    config.get_complete_url.return_value = "https://chatgpt.example.com/responses"
    config.async_transform_responses_api_request = AsyncMock(
        return_value={"model": "gpt-5", "input": "inlined by the async hook", "stream": True}
    )
    config.sign_request.return_value = ({}, None)
    client = AsyncHTTPHandler()
    client.post = AsyncMock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://chatgpt.example.com/responses"),
        )
    )

    await handler.async_response_api_handler(
        model="gpt-5",
        input="hi",
        responses_api_provider_config=config,
        response_api_optional_request_params={"stream": True},
        custom_llm_provider="chatgpt",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=Mock(),
        client=client,
    )

    assert client.post.call_args.kwargs["json"]["input"] == "inlined by the async hook"
    config.transform_responses_api_request.assert_not_called()


@pytest.mark.asyncio
async def test_async_responses_records_llm_api_duration():
    """aresponses must feed the httpx timing into the logging obj, so the proxy can emit
    x-litellm-overhead-duration-ms on /v1/responses (mirrors the arerank regression test)."""

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.aresponses(
        model="openai/gpt-4o-mini",
        input="ping",
        api_key="fake-key",
        client=client,
    )

    assert response._hidden_params["litellm_overhead_time_ms"] is not None
    assert response._hidden_params["_response_ms"] >= response._hidden_params["litellm_overhead_time_ms"]


def test_get_agentic_loop_settings_defaults_and_overrides():
    handler = BaseLLMHTTPHandler()

    depth, max_loops, fingerprints = handler._get_agentic_loop_settings(kwargs={})
    assert depth == 0
    assert max_loops == 3
    assert fingerprints == []

    depth, max_loops, fingerprints = handler._get_agentic_loop_settings(
        kwargs={
            "_agentic_loop_depth": 2,
            "max_agentic_loops": 7,
            "_agentic_loop_fingerprints": ["fp-1", "fp-2"],
        }
    )
    assert depth == 2
    assert max_loops == 7
    assert fingerprints == ["fp-1", "fp-2"]


def test_has_agentic_completion_hook_detection(monkeypatch):
    """The streaming path skips the agentic wrapper only when no callback
    overrides async_should_run_agentic_loop. Verify both directions."""
    from litellm.integrations.custom_logger import CustomLogger

    handler = BaseLLMHTTPHandler()
    logging_obj = Mock()
    logging_obj.dynamic_success_callbacks = []

    # No callbacks at all -> no agentic hook.
    monkeypatch.setattr(litellm, "callbacks", [])
    assert handler._has_agentic_completion_hook(logging_obj) is False

    # A plain CustomLogger that does NOT override the gate -> still no hook
    # (so the wrapper is safely skipped).
    class _PlainLogger(CustomLogger):
        pass

    monkeypatch.setattr(litellm, "callbacks", [_PlainLogger()])
    assert handler._has_agentic_completion_hook(logging_obj) is False

    # A logger that overrides the gate (directly) -> hook present.
    class _AgenticLogger(CustomLogger):
        async def async_should_run_agentic_loop(
            self, response, model, messages, tools, stream, custom_llm_provider, kwargs
        ):
            return True, {}

    monkeypatch.setattr(litellm, "callbacks", [_AgenticLogger()])
    assert handler._has_agentic_completion_hook(logging_obj) is True

    # Override inherited through an intermediate class is still detected
    # (function-identity check, not a leaf __dict__ check).
    class _DerivedAgenticLogger(_AgenticLogger):
        pass

    monkeypatch.setattr(litellm, "callbacks", [_DerivedAgenticLogger()])
    assert handler._has_agentic_completion_hook(logging_obj) is True

    # Hook supplied via logging_obj.dynamic_success_callbacks is detected too.
    monkeypatch.setattr(litellm, "callbacks", [])
    logging_obj.dynamic_success_callbacks = [_AgenticLogger()]
    assert handler._has_agentic_completion_hook(logging_obj) is True

    # String-named callback entry (e.g. "datadog") must be resolved to its
    # CustomLogger instance via get_custom_logger_compatible_class -- the same
    # way ProxyLogging._callback_capabilities handles them. Without that
    # resolution a string-registered agentic callback would be silently
    # skipped and the buffering wrapper would never fire.
    logging_obj.dynamic_success_callbacks = []
    agentic_via_string = _AgenticLogger()
    monkeypatch.setattr(litellm, "callbacks", ["fake_string_callback"])
    monkeypatch.setattr(
        "litellm.litellm_core_utils.litellm_logging.get_custom_logger_compatible_class",
        lambda name: agentic_via_string if name == "fake_string_callback" else None,
    )
    assert handler._has_agentic_completion_hook(logging_obj) is True

    # Unresolvable string (returns None) is skipped, no false positive.
    monkeypatch.setattr(litellm, "callbacks", ["unknown_callback"])
    monkeypatch.setattr(
        "litellm.litellm_core_utils.litellm_logging.get_custom_logger_compatible_class",
        lambda name: None,
    )
    assert handler._has_agentic_completion_hook(logging_obj) is False


def test_fingerprint_agentic_tools_is_deterministic():
    handler = BaseLLMHTTPHandler()
    tools_a = {"tool_calls": [{"id": "1", "input": {"q": "abc"}, "name": "web_search"}]}
    tools_b = {"tool_calls": [{"name": "web_search", "input": {"q": "abc"}, "id": "1"}]}

    assert handler._fingerprint_agentic_tools(tools_a) == handler._fingerprint_agentic_tools(tools_b)


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_extra_headers():
    """
    Test that async_anthropic_messages_handler correctly extracts and merges
    extra_headers from kwargs with proper priority.
    """
    handler = BaseLLMHTTPHandler()

    # Mock the config
    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "test-key"}, "https://api.anthropic.com")
    )
    mock_config.transform_anthropic_messages_request = Mock(
        return_value={"model": "claude-3-opus-20240229", "messages": []}
    )

    # Mock the client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-3-opus-20240229",
        "stop_reason": "end_turn",
    }
    mock_client.post = AsyncMock(return_value=mock_response)

    # Mock logging object
    mock_logging_obj = Mock()
    mock_logging_obj.update_environment_variables = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.stream = False

    # Test case 1: Only extra_headers in kwargs
    kwargs = {
        "extra_headers": {
            "X-Custom-Header": "from-kwargs",
            "X-Auth-Token": "token123",
        }
    }

    with patch(
        "litellm.litellm_core_utils.get_provider_specific_headers.ProviderSpecificHeaderUtils.get_provider_specific_headers"
    ) as mock_provider_headers:
        mock_provider_headers.return_value = None

        # Capture what headers are passed to validate_anthropic_messages_environment
        captured_headers = {}

        def capture_validate(*args, **kwargs):
            captured_headers.update(kwargs.get("headers", {}))
            return ({"x-api-key": "test-key"}, "https://api.anthropic.com")

        mock_config.avalidate_anthropic_messages_environment = AsyncMock(side_effect=capture_validate)

        try:
            await handler.async_anthropic_messages_handler(
                model="claude-3-opus-20240229",
                messages=[{"role": "user", "content": "Hello"}],
                anthropic_messages_provider_config=mock_config,
                anthropic_messages_optional_request_params={},
                custom_llm_provider="anthropic",
                litellm_params=GenericLiteLLMParams(),
                logging_obj=mock_logging_obj,
                client=mock_client,
                kwargs=kwargs,
            )
        except Exception:
            pass  # We're testing header extraction, not the full flow

        # Verify extra_headers were extracted and merged
        assert "X-Custom-Header" in captured_headers
        assert captured_headers["X-Custom-Header"] == "from-kwargs"
        assert "X-Auth-Token" in captured_headers
        assert captured_headers["X-Auth-Token"] == "token123"


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_streaming_forwards_provider_response_headers():
    """
    Regression test for LIT-3724 (issue 2): streaming /v1/messages responses
    dropped the upstream provider's HTTP response headers, so Bedrock's
    x-amzn-requestid / x-amzn-trace-id never reached clients even with
    `return_response_headers: true`. The returned stream object must carry
    them in `_hidden_params["additional_headers"]` (llm_provider-* prefixed),
    which the proxy merges into the client-facing response headers.
    """
    from collections.abc import AsyncIterator as ABCAsyncIterator

    from litellm.llms.anthropic.messages.native.transformation import (
        AnthropicMessagesConfig,
    )

    handler = BaseLLMHTTPHandler()

    sse_body = (
        b'event: message_start\ndata: {"type": "message_start"}\n\n'
        b'event: message_stop\ndata: {"type": "message_stop"}\n\n'
    )
    upstream_response = httpx.Response(
        200,
        headers={
            "x-amzn-requestid": "amzn-req-123",
            "x-amzn-trace-id": "Root=1-abc-def",
        },
        content=sse_body,
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    mock_client = AsyncMock(spec=AsyncHTTPHandler)
    mock_client.post = AsyncMock(return_value=upstream_response)

    mock_logging_obj = Mock()
    mock_logging_obj.model_call_details = {}

    result = await handler.async_anthropic_messages_handler(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_provider_config=AnthropicMessagesConfig(),
        anthropic_messages_optional_request_params={"max_tokens": 32},
        custom_llm_provider="anthropic",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=mock_logging_obj,
        client=mock_client,
        api_key="sk-test",
        stream=True,
        kwargs={},
    )

    assert isinstance(result, ABCAsyncIterator)

    additional_headers = result._hidden_params["additional_headers"]
    assert additional_headers["llm_provider-x-amzn-requestid"] == "amzn-req-123"
    assert additional_headers["llm_provider-x-amzn-trace-id"] == "Root=1-abc-def"
    assert mock_logging_obj.model_call_details["response_headers"] == dict(upstream_response.headers)

    collected = b"".join([chunk async for chunk in result])
    assert b"message_start" in collected
    assert b"message_stop" in collected


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_agentic_streaming_forwards_provider_response_headers():
    """
    Companion to the test above for the agentic branch: when a callback
    overrides async_should_run_agentic_loop, the handler wraps
    AgenticAnthropicStreamingIterator in AnthropicMessagesStreamingResponse.
    That wrapping must still expose the provider headers and delegate
    iteration through the two-phase agentic iterator unchanged.
    """
    from collections.abc import AsyncIterator as ABCAsyncIterator

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import (
        AgenticAnthropicStreamingIterator,
    )
    from litellm.llms.anthropic.messages.native.transformation import (
        AnthropicMessagesConfig,
    )

    class NoOpAgenticCallback(CustomLogger):
        async def async_should_run_agentic_loop(
            self,
            response,
            model,
            messages,
            tools,
            stream,
            custom_llm_provider,
            kwargs,
        ):
            return False, {}

    handler = BaseLLMHTTPHandler()

    sse_body = (
        b'event: message_start\ndata: {"type": "message_start"}\n\n'
        b'event: message_stop\ndata: {"type": "message_stop"}\n\n'
    )
    upstream_response = httpx.Response(
        200,
        headers={"x-amzn-requestid": "amzn-req-456"},
        content=sse_body,
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    mock_client = AsyncMock(spec=AsyncHTTPHandler)
    mock_client.post = AsyncMock(return_value=upstream_response)

    mock_logging_obj = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.dynamic_success_callbacks = [NoOpAgenticCallback()]

    result = await handler.async_anthropic_messages_handler(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_provider_config=AnthropicMessagesConfig(),
        anthropic_messages_optional_request_params={"max_tokens": 32},
        custom_llm_provider="anthropic",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=mock_logging_obj,
        client=mock_client,
        api_key="sk-test",
        stream=True,
        kwargs={},
    )

    assert isinstance(result, ABCAsyncIterator)
    assert isinstance(result.completion_stream, AgenticAnthropicStreamingIterator)
    assert result._hidden_params["additional_headers"]["llm_provider-x-amzn-requestid"] == "amzn-req-456"

    collected = b"".join([chunk async for chunk in result])
    assert b"message_start" in collected
    assert b"message_stop" in collected


@pytest.mark.asyncio
async def test_anthropic_messages_streaming_response_aclose_closes_upstream_stream():
    """
    Regression test: the proxy's streaming cleanup calls aclose on the
    handler's return value (see _finalize_streaming_generator_cleanup's
    hasattr(response, "aclose") check). The wrapper must forward aclose to
    the upstream stream so provider connections are released on client
    disconnect instead of lingering until garbage collection.
    """
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        AnthropicMessagesStreamingResponse,
    )

    class UpstreamTracker:
        def __init__(self):
            self.closed = False

    tracker = UpstreamTracker()

    async def upstream():
        try:
            yield b'data: {"type": "message_start"}\n\n'
            yield b'data: {"type": "message_stop"}\n\n'
        finally:
            tracker.closed = True

    stream = AnthropicMessagesStreamingResponse(
        completion_stream=upstream(),
        hidden_params={"additional_headers": {}},
    )

    first_chunk = await stream.__anext__()
    assert b"message_start" in first_chunk
    assert tracker.closed is False

    await stream.aclose()
    assert tracker.closed is True


@pytest.mark.asyncio
async def test_anthropic_messages_streaming_response_aclose_closes_agentic_upstream_stream():
    from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import (
        AgenticAnthropicStreamingIterator,
    )
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        AnthropicMessagesStreamingResponse,
    )

    class UpstreamTracker:
        def __init__(self):
            self.closed = False

    tracker = UpstreamTracker()

    async def upstream():
        try:
            yield b'data: {"type": "message_start"}\n\n'
            yield b'data: {"type": "message_stop"}\n\n'
        finally:
            tracker.closed = True

    agentic_iterator = AgenticAnthropicStreamingIterator(
        completion_stream=upstream(),
        http_handler=Mock(),
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_provider_config=Mock(),
        anthropic_messages_optional_request_params={},
        logging_obj=Mock(),
        custom_llm_provider="anthropic",
        kwargs={},
    )
    stream = AnthropicMessagesStreamingResponse(
        completion_stream=agentic_iterator,
        hidden_params={"additional_headers": {}},
    )

    first_chunk = await stream.__anext__()
    assert b"message_start" in first_chunk
    assert tracker.closed is False

    await stream.aclose()
    assert tracker.closed is True


_BEDROCK_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "openai.gpt-5.6-sol",
    "output": [],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
_EMPTY_S3_LISTING: Final = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    b"<Name>batch-inputs</Name><KeyCount>0</KeyCount><IsTruncated>false</IsTruncated></ListBucketResult>"
)
_BATCH_LINE: Final = json.dumps(
    {
        "custom_id": "1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "us.anthropic.claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]},
    }
).encode()
_BATCH_FILE_ID: Final = "s3://batch-inputs/litellm-bedrock-files/batch.jsonl"
_BEDROCK_ENTRY_POINTS: Final[tuple[tuple[str, Callable[[], Awaitable[object]], httpx.Response], ...]] = (
    (
        "responses",
        lambda: litellm.aresponses(model="bedrock/us.openai.gpt-5.6-sol", input="hi"),
        httpx.Response(200, json=_BEDROCK_RESPONSE),
    ),
    (
        "compact_responses",
        lambda: litellm.acompact_responses(model="bedrock/us.openai.gpt-5.6-sol", input="hi"),
        httpx.Response(200, json=_BEDROCK_RESPONSE),
    ),
    (
        "search",
        lambda: litellm.asearch(
            query="hi",
            search_provider="agentcore",
            api_base="https://gw.gateway.bedrock-agentcore.us-west-2.amazonaws.com/mcp",
        ),
        httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"content": []}}),
    ),
    (
        "create_file",
        lambda: litellm.acreate_file(
            file=("batch.jsonl", _BATCH_LINE, "application/jsonl"),
            purpose="batch",
            custom_llm_provider="bedrock",
            model="bedrock/us.anthropic.claude-sonnet-5-5",
        ),
        httpx.Response(200),
    ),
    (
        "retrieve_file",
        lambda: litellm.afile_retrieve(file_id=_BATCH_FILE_ID, custom_llm_provider="bedrock"),
        httpx.Response(200, content=_BATCH_LINE),
    ),
    (
        "delete_file",
        lambda: litellm.afile_delete(file_id=_BATCH_FILE_ID, custom_llm_provider="bedrock"),
        httpx.Response(204),
    ),
    (
        "list_files",
        lambda: litellm.afile_list(custom_llm_provider="bedrock"),
        httpx.Response(200, content=_EMPTY_S3_LISTING),
    ),
    (
        "file_content",
        lambda: litellm.afile_content(file_id=_BATCH_FILE_ID, custom_llm_provider="bedrock"),
        httpx.Response(200, content=_BATCH_LINE),
    ),
    (
        "create_batch",
        lambda: litellm.acreate_batch(
            completion_window="24h",
            endpoint="/v1/chat/completions",
            input_file_id=_BATCH_FILE_ID,
            custom_llm_provider="bedrock",
            model="bedrock/us.anthropic.claude-sonnet-5-5",
            aws_batch_role_arn="arn:aws:iam::123456789012:role/batch",
            s3_output_bucket_name="batch-outputs",
        ),
        httpx.Response(200, json={"jobArn": "arn:aws:bedrock:us-west-2:123456789012:model-invocation-job/batch"}),
    ),
    (
        "vector_store_search",
        lambda: litellm.vector_stores.asearch(vector_store_id="KBID12345", query="hi", custom_llm_provider="bedrock"),
        httpx.Response(200, json={"retrievalResults": []}),
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "upstream_answer"),
    [pytest.param(call, answer, id=name) for name, call, answer in _BEDROCK_ENTRY_POINTS],
)
async def test_bedrock_secret_lookups_leave_the_event_loop_free(
    call: Callable[[], Awaitable[object]],
    upstream_answer: httpx.Response,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATESTTESTTESTTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "batch-inputs")
    monkeypatch.setenv("AWS_S3_OUTPUT_BUCKET_NAME", "batch-outputs")
    vault: Final = host_in_loop_probing_vault(
        monkeypatch,
        "AWS_REGION_NAME",
        "AWS_BEDROCK_RUNTIME_ENDPOINT",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_S3_ENCRYPTION_KEY_ID",
        "AWS_S3_BUCKET_OWNER",
        "AGENTCORE_MCP_PROTOCOL_VERSION",
        "AGENTCORE_SEARCH_TOOL_NAME",
        "AGENTCORE_GATEWAY_TOKEN",
    )
    upstream: Final = respx_mock.route().mock(return_value=upstream_answer)

    _ = await call()

    assert vault.read.is_set()
    assert not vault.read_on_loop.is_set()
    assert ".us-west-2." in upstream.calls.last.request.url.host


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_passes_litellm_metadata():
    """Ensure litellm_metadata from kwargs is forwarded via update_from_kwargs.

    Routes like /messages store model_info under kwargs['litellm_metadata'].
    The handler must forward this so that use_custom_pricing_for_model can
    detect custom pricing. Regression test for #23185.
    """
    handler = BaseLLMHTTPHandler()

    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "test-key"}, "https://api.anthropic.com")
    )
    mock_config.transform_anthropic_messages_request = Mock(
        return_value={"model": "claude-sonnet-4-20250514", "messages": []}
    )

    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "end_turn",
    }
    mock_client.post = AsyncMock(return_value=mock_response)

    mock_logging_obj = Mock()
    mock_logging_obj.update_from_kwargs = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.stream = False

    custom_model_info = {
        "id": "claude-sonnet-4-custom-pricing",
        "input_cost_per_token": 0.0003,
        "output_cost_per_token": 0.0015,
    }
    kwargs = {
        "litellm_metadata": {
            "model_info": custom_model_info,
            "deployment": "anthropic/claude-sonnet-4-20250514",
        },
    }

    try:
        await handler.async_anthropic_messages_handler(
            model="claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_provider_config=mock_config,
            anthropic_messages_optional_request_params={},
            custom_llm_provider="anthropic",
            litellm_params=GenericLiteLLMParams(),
            logging_obj=mock_logging_obj,
            client=mock_client,
            kwargs=kwargs,
        )
    except Exception:
        pass

    mock_logging_obj.update_from_kwargs.assert_called_once()
    call_kwargs = mock_logging_obj.update_from_kwargs.call_args
    kwargs_arg = (
        call_kwargs.kwargs.get("kwargs", call_kwargs[1].get("kwargs", {}))
        if call_kwargs.kwargs
        else call_kwargs[1].get("kwargs", {})
    )

    assert "litellm_metadata" in kwargs_arg
    assert kwargs_arg["litellm_metadata"]["model_info"] == custom_model_info


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_forwards_router_model_info():
    """Ensure router deployment model_info is forwarded into litellm_params.

    The Router stamps kwargs['model_info'] on every deployment dispatch via
    _update_kwargs_with_deployment. Downstream cooldown / success callbacks
    (router.deployment_callback_on_failure, deployment_callback_on_success)
    look up the deployment id via kwargs['litellm_params']['model_info']['id'].
    If async_anthropic_messages_handler builds its own litellm_params dict
    without forwarding model_info, the id is missing and cooldown is silently
    skipped for /v1/messages requests under the Router.
    """
    handler = BaseLLMHTTPHandler()

    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "test-key"}, "https://api.anthropic.com")
    )
    mock_config.transform_anthropic_messages_request = Mock(
        return_value={"model": "claude-sonnet-4-20250514", "messages": []}
    )

    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "end_turn",
    }
    mock_client.post = AsyncMock(return_value=mock_response)

    mock_logging_obj = Mock()
    mock_logging_obj.update_from_kwargs = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.stream = False

    deployment_model_info = {
        "id": "deployment-123",
        "db_model": False,
    }

    try:
        await handler.async_anthropic_messages_handler(
            model="claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_provider_config=mock_config,
            anthropic_messages_optional_request_params={},
            custom_llm_provider="anthropic",
            litellm_params=GenericLiteLLMParams(),
            logging_obj=mock_logging_obj,
            client=mock_client,
            kwargs={"model_info": deployment_model_info},
        )
    except Exception:
        pass

    mock_logging_obj.update_from_kwargs.assert_called_once()
    call_kwargs = mock_logging_obj.update_from_kwargs.call_args
    litellm_params_arg = (
        call_kwargs.kwargs.get("litellm_params", call_kwargs[1].get("litellm_params", {}))
        if call_kwargs.kwargs
        else call_kwargs[1].get("litellm_params", {})
    )

    assert litellm_params_arg.get("model_info") == deployment_model_info


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_header_priority():
    """
    Test that async_anthropic_messages_handler respects header priority:
    forwarded < extra_headers < provider_specific
    """
    handler = BaseLLMHTTPHandler()

    # Mock the config
    mock_config = Mock()
    mock_client = AsyncMock()
    mock_logging_obj = Mock()
    mock_logging_obj.update_environment_variables = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.stream = False

    # Test with all three header sources
    kwargs = {
        "headers": {"X-Priority": "forwarded", "X-Forwarded-Only": "keep"},
        "extra_headers": {"X-Priority": "extra", "X-Extra-Only": "also-keep"},
    }

    with patch(
        "litellm.litellm_core_utils.get_provider_specific_headers.ProviderSpecificHeaderUtils.get_provider_specific_headers"
    ) as mock_provider_headers:
        mock_provider_headers.return_value = {
            "X-Priority": "provider",
            "X-Provider-Only": "keep-this-too",
        }

        captured_headers = {}

        def capture_validate(*args, **kwargs):
            captured_headers.update(kwargs.get("headers", {}))
            return ({"x-api-key": "test-key"}, "https://api.anthropic.com")

        mock_config.avalidate_anthropic_messages_environment = AsyncMock(side_effect=capture_validate)
        mock_config.transform_anthropic_messages_request = Mock(
            return_value={"model": "claude-3-opus-20240229", "messages": []}
        )

        try:
            await handler.async_anthropic_messages_handler(
                model="claude-3-opus-20240229",
                messages=[{"role": "user", "content": "Hello"}],
                anthropic_messages_provider_config=mock_config,
                anthropic_messages_optional_request_params={},
                custom_llm_provider="anthropic",
                litellm_params=GenericLiteLLMParams(),
                logging_obj=mock_logging_obj,
                client=mock_client,
                kwargs=kwargs,
            )
        except Exception:
            pass

        # Verify priority: provider_specific should win
        assert captured_headers["X-Priority"] == "provider"
        # Verify all unique headers from different sources are present
        assert captured_headers["X-Forwarded-Only"] == "keep"
        assert captured_headers["X-Extra-Only"] == "also-keep"
        assert captured_headers["X-Provider-Only"] == "keep-this-too"


class _AnthropicMessagesUpstream:
    def __init__(self) -> None:
        self.anthropic_beta: tuple[str, ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.anthropic_beta = tuple(request.headers.get_list("anthropic-beta"))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )


_BOTH_FOUNDRY_BETAS: Final = ("context-1m-2025-08-07,context-management-2025-06-27",)


@pytest.mark.parametrize(
    ("forwarded_headers", "deployment_headers", "client_beta", "expected"),
    [
        pytest.param(
            None,
            {"anthropic-beta": "context-1m-2025-08-07"},
            "context-management-2025-06-27",
            _BOTH_FOUNDRY_BETAS,
            id="deployment-and-client-betas-are-unioned",
        ),
        pytest.param(
            None,
            {"anthropic-beta": ["context-1m-2025-08-07"]},
            "context-management-2025-06-27",
            _BOTH_FOUNDRY_BETAS,
            id="deployment-list-and-client-string-are-unioned",
        ),
        pytest.param(
            {"anthropic-beta": "interleaved-thinking-2025-05-14"},
            {"anthropic-beta": "context-1m-2025-08-07"},
            "context-management-2025-06-27",
            ("context-1m-2025-08-07,context-management-2025-06-27,interleaved-thinking-2025-05-14",),
            id="forwarded-deployment-and-client-betas-are-unioned",
        ),
        pytest.param(
            None,
            {"anthropic-beta": "context-1m-2025-08-07"},
            "mcp-servers-2025-12-04",
            ("context-1m-2025-08-07",),
            id="unsupported-client-beta-is-dropped-and-deployment-beta-kept",
        ),
    ],
)
@pytest.mark.asyncio
async def test_messages_sends_deployment_and_client_anthropic_betas_upstream(
    forwarded_headers: dict[str, str] | None,
    deployment_headers: dict[str, str | list[str]],
    client_beta: str,
    expected: tuple[str, ...],
) -> None:
    upstream: Final = _AnthropicMessagesUpstream()

    await litellm.anthropic.messages.acreate(
        model="azure_ai/claude-sonnet-5-5",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=16,
        api_base="https://test.services.ai.azure.com/anthropic",
        api_key="test-key",
        headers=forwarded_headers,
        extra_headers=deployment_headers,
        provider_specific_header=ProviderSpecificHeader(
            custom_llm_provider="azure_ai", extra_headers={"anthropic-beta": client_beta}
        ),
        client=AsyncHTTPHandler(transport=httpx.MockTransport(upstream.respond)),
    )

    assert upstream.anthropic_beta == expected


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_drops_top_level_and_nested_params():
    """
    Regression for LIT-3988 / GitHub #25931: on the /v1/messages path,
    additional_drop_params must strip plain top-level keys (e.g. `thinking`,
    `context_management`) before the provider transform runs, not only nested
    dotted paths. Bedrock rejects these fields, so leaving them in produces a 400.
    """
    handler = BaseLLMHTTPHandler()

    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "test-key"}, "https://api.anthropic.com")
    )

    captured = {}

    def capture_transform(*args, **kwargs):
        captured["optional_params"] = kwargs["anthropic_messages_optional_request_params"]
        return {"model": "claude-opus-4-7", "messages": []}

    mock_config.transform_anthropic_messages_request = capture_transform

    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-opus-4-7",
        "stop_reason": "end_turn",
    }
    mock_client.post = AsyncMock(return_value=mock_response)

    mock_logging_obj = Mock()
    mock_logging_obj.update_from_kwargs = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.stream = False

    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "context_management": {"edits": [{"type": "clear_thinking_20251015"}]},
        "metadata": {"user_id": "u1", "drop_me": "x"},
    }

    with patch(
        "litellm.litellm_core_utils.get_provider_specific_headers.ProviderSpecificHeaderUtils.get_provider_specific_headers"
    ) as mock_provider_headers:
        mock_provider_headers.return_value = None
        try:
            await handler.async_anthropic_messages_handler(
                model="claude-opus-4-7",
                messages=[{"role": "user", "content": "Hello"}],
                anthropic_messages_provider_config=mock_config,
                anthropic_messages_optional_request_params=optional_params,
                custom_llm_provider="bedrock",
                litellm_params=GenericLiteLLMParams(
                    additional_drop_params=[
                        "thinking",
                        "context_management",
                        "metadata.drop_me",
                    ]
                ),
                logging_obj=mock_logging_obj,
                client=mock_client,
            )
        except Exception:
            pass  # drop runs before the mocked sign_request; the capture is what we assert on

    transformed = captured["optional_params"]
    assert "thinking" not in transformed
    assert "context_management" not in transformed
    assert transformed["max_tokens"] == 1024
    assert transformed["metadata"] == {"user_id": "u1"}


def test_google_genai_streaming_hidden_params_model_info_and_router_fallback():
    logging_obj = Mock()
    logging_obj.get_router_model_id = Mock(return_value="router-model-id")

    from_model_info = _google_genai_streaming_hidden_params(
        api_base="https://generativelanguage.googleapis.com/v1beta",
        litellm_params=GenericLiteLLMParams(model_info={"id": "info-id"}),
        logging_obj=logging_obj,
        response_headers=httpx.Headers({"x-ratelimit-remaining": "10"}),
    )
    assert from_model_info["model_id"] == "info-id"
    assert from_model_info["api_base"] == "https://generativelanguage.googleapis.com/v1beta"
    assert isinstance(from_model_info["additional_headers"], dict)

    from_router = _google_genai_streaming_hidden_params(
        api_base="https://x",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
        response_headers=httpx.Headers({}),
    )
    assert from_router["model_id"] == "router-model-id"


def _build_delete_response_mock(captured: dict):
    """Returns a fake httpx delete that records its kwargs."""

    def _response() -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            content=b'{"id": "resp_x", "object": "response", "deleted": true}',
            request=httpx.Request(method="DELETE", url="https://test.openai.azure.com"),
        )

    async def fake_async_delete(*args, **kwargs):
        captured.update(kwargs)
        return _response()

    def fake_sync_delete(*args, **kwargs):
        captured.update(kwargs)
        return _response()

    return fake_async_delete, fake_sync_delete


def test_async_delete_responses_omits_body_for_azure():
    """Azure responses DELETE rejects requests with any body. Verify the handler
    does not pass `json=` to httpx when the transformer returns an empty dict."""
    captured: dict = {}
    fake_async_delete, _ = _build_delete_response_mock(captured)

    async def run():
        with patch.object(AsyncHTTPHandler, "delete", new=fake_async_delete):
            await litellm.adelete_responses(
                response_id="resp_xyz",
                custom_llm_provider="azure",
                api_base="https://test.openai.azure.com",
                api_key="test-key",
                api_version="2025-03-01-preview",
            )

    asyncio.run(run())

    assert "json" not in captured
    assert "data" not in captured
    assert captured["url"].endswith("/openai/responses/resp_xyz?api-version=2025-03-01-preview")


def test_sync_delete_responses_omits_body_for_azure():
    captured: dict = {}
    _, fake_sync_delete = _build_delete_response_mock(captured)

    with patch.object(HTTPHandler, "delete", new=fake_sync_delete):
        litellm.delete_responses(
            response_id="resp_xyz",
            custom_llm_provider="azure",
            api_base="https://test.openai.azure.com",
            api_key="test-key",
            api_version="2025-03-01-preview",
        )

    assert "json" not in captured
    assert "data" not in captured
    assert captured["url"].endswith("/openai/responses/resp_xyz?api-version=2025-03-01-preview")


def _content_type(headers: dict) -> str:
    for key, value in headers.items():
        if key.lower() == "content-type":
            return value
    return ""


def test_async_delete_responses_sets_json_content_type():
    """OpenAI rejects a responses DELETE with no Content-Type by treating it as
    application/octet-stream. The handler must declare application/json."""
    captured: dict = {}
    fake_async_delete, _ = _build_delete_response_mock(captured)

    async def run():
        with patch.object(AsyncHTTPHandler, "delete", new=fake_async_delete):
            await litellm.adelete_responses(
                response_id="resp_xyz",
                custom_llm_provider="openai",
                api_key="test-key",
            )

    asyncio.run(run())

    assert _content_type(captured["headers"]) == "application/json"


def test_sync_delete_responses_sets_json_content_type():
    captured: dict = {}
    _, fake_sync_delete = _build_delete_response_mock(captured)

    with patch.object(HTTPHandler, "delete", new=fake_sync_delete):
        litellm.delete_responses(
            response_id="resp_xyz",
            custom_llm_provider="openai",
            api_key="test-key",
        )

    assert _content_type(captured["headers"]) == "application/json"


# ---------------------------------------------------------------------------
# Parity tests: request-body is serialized once and reused for the wire.
# (_async_post_anthropic_messages_with_http_error_retry)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "litellm_params_kwargs, stream, global_timeout, expected",
    [
        ({"timeout": 12.0}, False, None, 12.0),
        ({"request_timeout": 30.0}, False, None, 30.0),
        ({}, False, 1500.0, 1500.0),
        ({"timeout": 5.0, "stream_timeout": 50.0}, True, None, 50.0),
        ({"timeout": 5.0, "stream_timeout": 50.0}, False, None, 5.0),
        ({"timeout": 5.0, "request_timeout": 30.0}, False, None, 5.0),
        ({}, False, None, None),
        ({}, True, None, None),
    ],
)
def test_resolve_anthropic_messages_timeout(monkeypatch, litellm_params_kwargs, stream, global_timeout, expected):
    from litellm.constants import DEFAULT_REQUEST_TIMEOUT_SECONDS

    if global_timeout is None:
        monkeypatch.setattr(
            "litellm.request_timeout",
            float(DEFAULT_REQUEST_TIMEOUT_SECONDS),
            raising=False,
        )
        monkeypatch.setattr(
            "litellm.request_timeout_explicitly_set",
            False,
            raising=False,
        )
    else:
        monkeypatch.setattr("litellm.request_timeout", global_timeout, raising=False)
        monkeypatch.setattr("litellm.request_timeout_explicitly_set", True, raising=False)

    resolved = BaseLLMHTTPHandler._resolve_anthropic_messages_timeout(
        litellm_params=GenericLiteLLMParams(**litellm_params_kwargs),
        stream=stream,
        custom_llm_provider="anthropic",
    )

    assert resolved == expected


@pytest.mark.parametrize("wrong", [["12"], {"read": 12}, b"12"])
def test_resolve_anthropic_messages_timeout_reads_a_wrong_typed_model_timeout_as_unset(
    monkeypatch: pytest.MonkeyPatch, wrong: object
) -> None:
    from litellm.constants import DEFAULT_REQUEST_TIMEOUT_SECONDS

    monkeypatch.setattr("litellm.request_timeout", float(DEFAULT_REQUEST_TIMEOUT_SECONDS), raising=False)
    monkeypatch.setattr("litellm.request_timeout_explicitly_set", False, raising=False)

    resolved = BaseLLMHTTPHandler._resolve_anthropic_messages_timeout(
        litellm_params=GenericLiteLLMParams.model_construct(timeout=wrong, request_timeout=30.0),
        stream=False,
        custom_llm_provider="anthropic",
    )

    assert resolved == 30.0


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_forwards_request_timeout(monkeypatch):
    from litellm.constants import DEFAULT_REQUEST_TIMEOUT_SECONDS

    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "request_timeout", float(DEFAULT_REQUEST_TIMEOUT_SECONDS))
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)
    handler = BaseLLMHTTPHandler()

    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "k"}, "https://api.anthropic.com")
    )
    mock_config.should_filter_anthropic_beta_headers = Mock(return_value=False)
    mock_config.transform_anthropic_messages_request = Mock(return_value={"model": "claude", "messages": []})
    mock_config.get_complete_url = Mock(return_value="https://api.anthropic.com/v1/messages")
    mock_config.sign_request = Mock(return_value=({"x-api-key": "k"}, None))
    mock_config.max_retry_on_anthropic_messages_http_error = 1
    expected_response = {"id": "msg_1", "content": []}
    mock_config.transform_anthropic_messages_response = Mock(return_value=expected_response)

    ok_response = httpx.Response(200, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    mock_client = AsyncMock(spec=AsyncHTTPHandler)
    mock_client.post = AsyncMock(return_value=ok_response)

    logging_obj = Mock()
    logging_obj.model_call_details = {}
    logging_obj.dynamic_success_callbacks = []

    result = await handler.async_anthropic_messages_handler(
        model="claude",
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_provider_config=mock_config,
        anthropic_messages_optional_request_params={},
        custom_llm_provider="anthropic",
        litellm_params=GenericLiteLLMParams(request_timeout=0.3),
        logging_obj=logging_obj,
        client=mock_client,
        kwargs={},
    )

    assert result is expected_response
    assert mock_client.post.await_args.kwargs["timeout"] == 0.3


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_forwards_stream_timeout(monkeypatch):
    from litellm.constants import DEFAULT_REQUEST_TIMEOUT_SECONDS

    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "request_timeout", float(DEFAULT_REQUEST_TIMEOUT_SECONDS))
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)
    handler = BaseLLMHTTPHandler()

    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "k"}, "https://api.anthropic.com")
    )
    mock_config.should_filter_anthropic_beta_headers = Mock(return_value=False)
    mock_config.transform_anthropic_messages_request = Mock(return_value={"model": "claude", "messages": []})
    mock_config.get_complete_url = Mock(return_value="https://api.anthropic.com/v1/messages")
    mock_config.sign_request = Mock(return_value=({"x-api-key": "k"}, None))
    mock_config.max_retry_on_anthropic_messages_http_error = 1
    mock_config.get_async_streaming_response_iterator = Mock(return_value=Mock())

    ok_response = Mock()
    ok_response.raise_for_status = Mock(return_value=None)
    ok_response.headers = httpx.Headers({})
    mock_client = AsyncMock(spec=AsyncHTTPHandler)
    mock_client.post = AsyncMock(return_value=ok_response)

    logging_obj = Mock()
    logging_obj.model_call_details = {}
    logging_obj.dynamic_success_callbacks = []

    await handler.async_anthropic_messages_handler(
        model="claude",
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_provider_config=mock_config,
        anthropic_messages_optional_request_params={},
        custom_llm_provider="anthropic",
        litellm_params=GenericLiteLLMParams(timeout=9.0, stream_timeout=0.7),
        logging_obj=logging_obj,
        client=mock_client,
        stream=True,
        kwargs={},
    )

    assert mock_client.post.await_args.kwargs["stream"] is True
    assert mock_client.post.await_args.kwargs["timeout"] == 0.7


@pytest.mark.asyncio
async def test_anthropic_post_uses_prebuilt_body_without_redumping():
    """When the caller passes a pre-serialized (unsigned) body, attempt 0 must
    send exactly those bytes -- no second json.dumps of request_body."""
    import json as _json

    handler = BaseLLMHTTPHandler()
    request_body = {"model": "claude", "messages": [{"role": "user", "content": "hi"}]}
    prebuilt = _json.dumps(request_body)

    ok_resp = Mock()
    ok_resp.raise_for_status = Mock(return_value=None)
    http_client = Mock()
    http_client.post = AsyncMock(return_value=ok_resp)

    provider_config = Mock()
    provider_config.max_retry_on_anthropic_messages_http_error = 2

    logging_obj: Final = Mock(baseline_cache_context=None)
    logging_obj.model_call_details = {}

    out = await handler._async_post_anthropic_messages_with_http_error_retry(
        async_httpx_client=http_client,
        request_url="http://x/v1/messages",
        headers={},
        signed_json_body=prebuilt,
        request_body=request_body,
        stream=False,
        logging_obj=logging_obj,
        provider_config=provider_config,
        litellm_params=GenericLiteLLMParams(),
        api_key="k",
        model="claude",
    )
    assert out is ok_resp
    http_client.post.assert_awaited_once()
    sent = http_client.post.await_args.kwargs["data"]
    # Byte-identical to the legacy wire serialization, and the SAME object the
    # caller already used for the pre-call log (no re-serialization).
    assert sent == prebuilt
    assert sent is prebuilt


@pytest.mark.asyncio
async def test_anthropic_post_falls_back_to_json_dumps_when_unsigned_none():
    """signed_json_body=None keeps the exact legacy behavior."""
    import json as _json

    handler = BaseLLMHTTPHandler()
    request_body = {"model": "claude", "messages": [{"role": "user", "content": "yo"}]}

    ok_resp = Mock()
    ok_resp.raise_for_status = Mock(return_value=None)
    http_client = Mock()
    http_client.post = AsyncMock(return_value=ok_resp)

    provider_config = Mock()
    provider_config.max_retry_on_anthropic_messages_http_error = 1
    logging_obj: Final = Mock(baseline_cache_context=None)
    logging_obj.model_call_details = {}

    await handler._async_post_anthropic_messages_with_http_error_retry(
        async_httpx_client=http_client,
        request_url="http://x/v1/messages",
        headers={},
        signed_json_body=None,
        request_body=request_body,
        stream=False,
        logging_obj=logging_obj,
        provider_config=provider_config,
        litellm_params=GenericLiteLLMParams(),
        api_key="k",
        model="claude",
    )
    sent = http_client.post.await_args.kwargs["data"]
    assert sent == _json.dumps(request_body)


@pytest.mark.asyncio
async def test_anthropic_post_retry_reserializes_mutated_body():
    """On a retryable HTTP error the body is mutated + re-signed; the prebuilt
    body must NOT be reused -- attempt 1 sends the freshly serialized body."""
    import json as _json

    handler = BaseLLMHTTPHandler()
    request_body = {"model": "claude", "messages": [{"role": "user", "content": "a"}]}
    prebuilt = _json.dumps(request_body)

    err_resp = Mock()
    http_error = httpx.HTTPStatusError("bad", request=Mock(), response=Mock(status_code=400))
    err_resp.raise_for_status = Mock(side_effect=http_error)
    ok_resp = Mock()
    ok_resp.raise_for_status = Mock(return_value=None)
    http_client = Mock()
    http_client.post = AsyncMock(side_effect=[err_resp, ok_resp])

    def _mutate(e, request_data, *, final_retry, earlier_errors, caller_messages):
        request_data["messages"][0]["content"] = "MUTATED"

    provider_config = Mock()
    provider_config.max_retry_on_anthropic_messages_http_error = 2
    provider_config.counted_anthropic_messages_http_error_retries = len
    provider_config.should_retry_anthropic_messages_on_http_error = Mock(return_value=True)
    provider_config.transform_anthropic_messages_request_on_http_error = _mutate
    # Re-sign returns no signed body (native anthropic path) -> must re-dump.
    provider_config.sign_request = Mock(return_value=({}, None))

    logging_obj: Final = Mock(baseline_cache_context=None)
    logging_obj.model_call_details = {}

    await handler._async_post_anthropic_messages_with_http_error_retry(
        async_httpx_client=http_client,
        request_url="http://x/v1/messages",
        headers={},
        signed_json_body=prebuilt,
        request_body=request_body,
        stream=False,
        logging_obj=logging_obj,
        provider_config=provider_config,
        litellm_params=GenericLiteLLMParams(),
        api_key="k",
        model="claude",
    )
    assert http_client.post.await_count == 2
    first_sent = http_client.post.await_args_list[0].kwargs["data"]
    second_sent = http_client.post.await_args_list[1].kwargs["data"]
    assert first_sent == prebuilt  # attempt 0 used prebuilt
    assert second_sent == _json.dumps(request_body)  # attempt 1 re-serialized
    assert "MUTATED" in second_sent  # ... the mutated body


_BOUND_THINKING_ERROR: Final = (
    '{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: '
    'Invalid `signature` in `thinking` block. The block is bound to a different conversation."}}'
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thinking",
    (
        {"type": "adaptive"},
        {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
    ),
    ids=("unpinned", "pinned"),
)
async def test_anthropic_post_returns_a_thinking_binding_mismatch_without_stripping_and_retrying(
    thinking: Mapping[str, object],
) -> None:
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

    handler = BaseLLMHTTPHandler()
    thinking_block = {"type": "thinking", "thinking": "", "signature": "sig"}
    request_body = {
        "model": "claude-opus-5-5",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [thinking_block, {"type": "text", "text": "hello"}]},
        ],
        "thinking": thinking,
    }
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    http_client = Mock()
    http_client.post = AsyncMock(
        side_effect=[
            httpx.Response(400, request=request, text=_BOUND_THINKING_ERROR),
            httpx.Response(200, request=request, json={"type": "message", "content": []}),
        ]
    )
    logging_obj: Final = Mock(baseline_cache_context=None)
    logging_obj.model_call_details = {}

    async def _post() -> httpx.Response:
        return await handler._async_post_anthropic_messages_with_http_error_retry(
            async_httpx_client=http_client,
            request_url="https://api.anthropic.com/v1/messages",
            headers={},
            signed_json_body=None,
            request_body=request_body,
            stream=False,
            logging_obj=logging_obj,
            provider_config=AnthropicMessagesConfig(),
            litellm_params=GenericLiteLLMParams(),
            api_key="k",
            model="claude-opus-5-5",
        )

    with pytest.raises(BaseLLMException) as raised:
        await _post()
    assert raised.value.status_code == 400
    assert "bound to a different conversation" in raised.value.message
    assert request_body["messages"][1]["content"][0] == thinking_block
    assert request_body["thinking"] == thinking
    assert http_client.post.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "trigger",
        "error_body",
        "request_body",
        "litellm_params",
        "use_native_output_rebuild",
        "expected_error_type",
        "caller_messages",
    ),
    [
        pytest.param(
            "thinking_strip",
            '{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: '
            'Invalid `signature` in `thinking` block"}}',
            {
                "model": "claude-fable-5-2",
                "max_tokens": 1024,
                "thinking": {"type": "adaptive"},
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "...", "signature": "sig-from-another-prefix"},
                            {"type": "text", "text": "hello"},
                        ],
                    },
                    {"role": "user", "content": "continue"},
                ],
            },
            GenericLiteLLMParams(),
            False,
            "invalid_request_error",
            (),
            id="thinking_strip",
        ),
        pytest.param(
            "strict_tools_drop",
            '{"type":"error","error":{"type":"invalid_request_error","message":"Too many strict tools (25)"}}',
            {
                "model": "claude-fable-5-2",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"name": "t", "input_schema": {"type": "object"}, "strict": True}],
            },
            GenericLiteLLMParams(drop_params=True),
            False,
            "invalid_request_error",
            (),
            id="strict_tools_drop",
        ),
        pytest.param(
            "tool_use_id_rename",
            (
                '{"type":"error","error":{"type":"invalid_request_error","message":'
                "\"messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'\"}}"
            ),
            {
                "model": "claude-fable-5-2",
                "max_tokens": 1024,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "bad.id:1", "name": "t", "input": {}}],
                    },
                ],
            },
            GenericLiteLLMParams(),
            False,
            "invalid_request_error",
            (),
            id="tool_use_id_rename",
        ),
        pytest.param(
            "native_output_rebuild",
            '{"message":"output_config.format is not supported for this model"}',
            {
                "model": "claude-fable-5-2",
                "max_tokens": 1024,
                "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
                "messages": [{"role": "user", "content": "hi"}],
            },
            GenericLiteLLMParams(),
            True,
            None,
            (),
            id="native_output_rebuild",
        ),
        pytest.param(
            "thinking_strip",
            json.dumps(
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            "messages.1.content.0.type: Expected `thinking` or `redacted_thinking`, but found"
                            " `tool_use`. When `thinking` is enabled, a final `assistant` message must start with a"
                            " thinking block"
                        ),
                    },
                }
            ),
            {
                "model": "claude-opus-4-1",
                "max_tokens": 1024,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": [
                    {"role": "user", "content": "What is the weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}],
                    },
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C"}]},
                ],
            },
            GenericLiteLLMParams(),
            False,
            "invalid_request_error",
            (
                {"role": "user", "content": "What is the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Look up Paris.", "signature": ""},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C"}]},
            ),
            id="thinking_strip_after_the_unsigned_strip",
        ),
    ],
)
async def test_anthropic_post_retry_logs_warning_records_error_and_preserves_caller_request(
    caplog: pytest.LogCaptureFixture,
    trigger: str,
    error_body: str,
    request_body: dict[str, object],
    litellm_params: GenericLiteLLMParams,
    use_native_output_rebuild: bool,
    expected_error_type: str | None,
    caller_messages: tuple[dict[str, object], ...],
) -> None:
    import copy as _copy
    import logging as _logging
    from datetime import datetime as _datetime

    from litellm.litellm_core_utils.litellm_logging import Logging, get_standard_logging_object_payload
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

    original_body: Final = _copy.deepcopy(request_body)
    working_body: Final = _copy.deepcopy(request_body)
    logging_obj: Final = Logging(
        model="claude-fable-5-2",
        messages=working_body["messages"],
        stream=False,
        call_type="anthropic_messages",
        start_time=_datetime(2026, 1, 1),
        litellm_call_id="retry-visibility-test",
        function_id="retry-visibility-test",
    )
    logging_obj.model_call_details.update(working_body)
    logging_obj.model_call_details["additional_args"] = {"complete_input_dict": working_body}

    url: Final = "https://api.anthropic.com/v1/messages"
    req: Final = httpx.Request("POST", url)
    http_client: Final = Mock()
    http_client.post = AsyncMock(
        side_effect=[
            httpx.Response(400, request=req, text=error_body),
            httpx.Response(200, request=req, json={"id": "msg_1", "type": "message", "content": []}),
        ]
    )

    provider_config: Final = AnthropicMessagesConfig()
    rebuild_fn: Callable[[], Mapping[str, object]] | None = None
    if use_native_output_rebuild:
        provider_config.should_retry_anthropic_messages_without_native_output = Mock(side_effect=[True, False])
        rebuilt_body: Final[dict[str, object]] = {
            "model": "claude-fable-5-2",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "json_tool", "input_schema": {"type": "object"}}],
        }
        rebuild_fn = lambda: _copy.deepcopy(rebuilt_body)  # noqa: E731

    with caplog.at_level(_logging.WARNING, logger="LiteLLM"):
        resp: Final = await BaseLLMHTTPHandler()._async_post_anthropic_messages_with_http_error_retry(
            async_httpx_client=http_client,
            request_url=url,
            headers={"x-api-key": "test-key"},
            signed_json_body=None,
            request_body=working_body,
            stream=False,
            logging_obj=logging_obj,
            provider_config=provider_config,
            litellm_params=litellm_params,
            api_key="test-key",
            model="claude-fable-5-2",
            rebuild_without_native_output=rebuild_fn,
            caller_messages=caller_messages,
        )

    assert resp.status_code == 200
    assert http_client.post.await_count == 2

    warning_messages: Final = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == _logging.WARNING and "retrying after a recoverable HTTP error" in r.getMessage()
    ]
    assert len(warning_messages) == 1
    assert "status=400" in warning_messages[0]
    assert f"trigger={trigger}" in warning_messages[0]
    assert "model=claude-fable-5-2" in warning_messages[0]

    recorded: Final = logging_obj.model_call_details["recovered_provider_errors"]
    assert len(recorded) == 1
    assert recorded[0]["attempt"] == 1
    assert recorded[0]["status_code"] == 400
    assert recorded[0]["trigger"] == trigger
    assert recorded[0]["error_type"] == expected_error_type
    assert recorded[0]["error_message"]

    assert logging_obj.model_call_details["messages"] == original_body["messages"]
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == original_body
    assert logging_obj.model_call_details["retried_request_body"] == working_body
    assert logging_obj.model_call_details["retried_request_body"] != original_body

    payload: Final = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj={"id": "msg_1", "type": "message", "content": []},
        start_time=_datetime(2026, 1, 1),
        end_time=_datetime(2026, 1, 1),
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload["recovered_provider_errors"] == recorded
    assert payload["messages"] == original_body["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "error_body", "request_body", "expected_retried_body"),
    [
        (
            "tool_call_index_strip",
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "unknown field: parameter index is not a valid field",
                }
            },
            {
                "model": "mistral-large-3",
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "index": 0,
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    }
                ],
            },
            {
                "model": "mistral-large-3",
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                        ],
                    }
                ],
            },
        ),
        (
            "extra_params_drop",
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Extra parameters ['stream_options'] are not allowed when extra-parameters is not set or set to be 'error'. Set extra-parameters to 'pass-through' to pass to the model.",
                }
            },
            {
                "model": "Kimi-K2.6",
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": {"include_usage": True},
            },
            {
                "model": "Kimi-K2.6",
                "messages": [{"role": "user", "content": "hi"}],
            },
        ),
        (
            "tool_extra_fields_drop",
            {
                "error": {
                    "type": "unprocessable_entity",
                    "message": json.dumps(
                        {
                            "detail": [
                                {
                                    "type": "extra_forbidden",
                                    "loc": ["body", "tools", 0, "strict"],
                                    "msg": "Extra inputs are not permitted: tools[0].strict",
                                }
                            ]
                        }
                    ),
                }
            },
            {
                "model": "mistral-large-3",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "strict": True, "function": {"name": "f", "parameters": {}}}],
            },
            {
                "model": "mistral-large-3",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            },
        ),
    ],
)
async def test_common_async_call_records_recovered_provider_4xx_and_preserves_original_request(
    caplog: pytest.LogCaptureFixture,
    trigger: str,
    error_body: dict[str, object],
    request_body: dict[str, object],
    expected_retried_body: dict[str, object],
) -> None:
    import copy as _copy
    import logging as _logging
    from datetime import datetime as _datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig

    url: Final = "https://example.services.ai.azure.com/models/chat/completions"
    original_body: Final = _copy.deepcopy(request_body)
    working_body: Final = _copy.deepcopy(request_body)
    first_response: Final = httpx.Response(422, json=error_body, request=httpx.Request("POST", url))
    second_response: Final = httpx.Response(
        200,
        json={"id": "chatcmpl-1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
        request=httpx.Request("POST", url),
    )
    http_client: Final = AsyncMock(spec=AsyncHTTPHandler)
    http_client.post = AsyncMock(
        side_effect=[
            httpx.HTTPStatusError("422", request=first_response.request, response=first_response),
            second_response,
        ]
    )

    logging_obj: Final = LiteLLMLoggingObj(
        model=str(working_body["model"]),
        messages=working_body["messages"],
        stream=False,
        call_type="acompletion",
        start_time=_datetime(2026, 1, 1),
        litellm_call_id="call-http-async-1",
        function_id="fn-http-async-1",
    )
    logging_obj.model_call_details["messages"] = working_body["messages"]
    logging_obj.model_call_details["input"] = working_body["messages"]
    logging_obj.model_call_details["additional_args"] = {"complete_input_dict": working_body}

    with caplog.at_level(_logging.WARNING, logger="LiteLLM"):
        resp: Final = await BaseLLMHTTPHandler()._make_common_async_call(
            async_httpx_client=http_client,
            provider_config=AzureAIStudioConfig(),
            api_base=url,
            headers={},
            data=working_body,
            timeout=5.0,
            litellm_params={"drop_params": True},
            logging_obj=logging_obj,
        )

    assert resp.status_code == 200
    assert http_client.post.await_count == 2

    retry_warnings: Final = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == _logging.WARNING and "retrying after a recoverable HTTP error" in r.getMessage()
    ]
    assert len(retry_warnings) == 1
    assert "status=422" in retry_warnings[0]
    assert f"trigger={trigger}" in retry_warnings[0]
    assert f"model={original_body['model']}" in retry_warnings[0]
    assert "attempt=2/2" in retry_warnings[0]

    recorded: Final = logging_obj.model_call_details["recovered_provider_errors"]
    assert len(recorded) == 1
    assert recorded[0]["attempt"] == 1
    assert recorded[0]["status_code"] == 422
    assert recorded[0]["trigger"] == trigger
    assert recorded[0]["error_message"]

    assert working_body == original_body
    assert logging_obj.model_call_details["messages"] == original_body["messages"]
    assert logging_obj.model_call_details["input"] == original_body["messages"]
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == original_body
    assert logging_obj.model_call_details["retried_request_body"] == expected_retried_body

    payload: Final = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj={"id": "chatcmpl-1", "choices": []},
        start_time=_datetime(2026, 1, 1),
        end_time=_datetime(2026, 1, 1),
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload["recovered_provider_errors"] == recorded
    assert payload["messages"] == original_body["messages"]


def test_common_sync_call_records_recovered_provider_4xx_and_preserves_original_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import copy as _copy
    import logging as _logging
    from datetime import datetime as _datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig

    url: Final = "https://example.services.ai.azure.com/models/chat/completions"
    original_body: Final[dict[str, object]] = {
        "model": "Kimi-K2.6",
        "messages": [{"role": "user", "content": "hi"}],
        "stream_options": {"include_usage": True},
    }
    working_body: Final = _copy.deepcopy(original_body)
    first_response: Final = httpx.Response(
        422,
        json={
            "error": {
                "type": "invalid_request_error",
                "message": "Extra parameters ['stream_options'] are not allowed when extra-parameters is not set or set to be 'error'. Set extra-parameters to 'pass-through' to pass to the model.",
            }
        },
        request=httpx.Request("POST", url),
    )
    second_response: Final = httpx.Response(
        200,
        json={"id": "chatcmpl-2", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
        request=httpx.Request("POST", url),
    )
    http_client: Final = Mock(spec=HTTPHandler)
    http_client.post = Mock(
        side_effect=[
            httpx.HTTPStatusError("422", request=first_response.request, response=first_response),
            second_response,
        ]
    )

    logging_obj: Final = LiteLLMLoggingObj(
        model="Kimi-K2.6",
        messages=working_body["messages"],
        stream=False,
        call_type="completion",
        start_time=_datetime(2026, 1, 1),
        litellm_call_id="call-http-sync-1",
        function_id="fn-http-sync-1",
    )
    logging_obj.model_call_details["messages"] = working_body["messages"]
    logging_obj.model_call_details["additional_args"] = {"complete_input_dict": working_body}

    with caplog.at_level(_logging.WARNING, logger="LiteLLM"):
        resp: Final = BaseLLMHTTPHandler()._make_common_sync_call(
            sync_httpx_client=http_client,
            provider_config=AzureAIStudioConfig(),
            api_base=url,
            headers={},
            data=working_body,
            timeout=5.0,
            litellm_params={"drop_params": True},
            logging_obj=logging_obj,
        )

    assert resp.status_code == 200
    assert http_client.post.call_count == 2
    assert any(
        r.levelno == _logging.WARNING
        and "status=422" in r.getMessage()
        and "trigger=extra_params_drop" in r.getMessage()
        and "attempt=2/2" in r.getMessage()
        for r in caplog.records
    )
    assert working_body == original_body
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == original_body
    assert logging_obj.model_call_details["retried_request_body"] == {
        "model": "Kimi-K2.6",
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert len(logging_obj.model_call_details["recovered_provider_errors"]) == 1
    assert logging_obj.model_call_details["recovered_provider_errors"][0]["trigger"] == "extra_params_drop"


@pytest.mark.asyncio
async def test_common_async_call_does_not_retry_signed_json_body() -> None:
    from datetime import datetime as _datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    handler: Final = BaseLLMHTTPHandler()
    provider_config: Final = AzureAIStudioConfig()
    request_body: Final[dict[str, object]] = {
        "model": "Llama-3.3-70B-Instruct",
        "messages": [{"role": "user", "content": "hi"}],
        "extra_param": "bad",
    }
    signed_bytes: Final = json.dumps(request_body).encode("utf-8")
    logging_obj: Final = Logging(
        model="Llama-3.3-70B-Instruct",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=_datetime(2026, 1, 1),
        litellm_call_id="call-signed-no-retry",
        function_id="fn-signed-no-retry",
    )
    req: Final = httpx.Request("POST", "https://example.azure.ai/chat/completions")
    err_resp: Final = httpx.Response(
        422,
        json={"error": {"message": "Extra inputs are not permitted: extra_param"}},
        request=req,
    )
    post_calls: Final[list[object]] = []

    async def fake_post(*args: object, **kwargs: object) -> httpx.Response:
        post_calls.append(kwargs.get("data"))
        raise httpx.HTTPStatusError("422", request=req, response=err_resp)

    async_client: Final = AsyncHTTPHandler()
    setattr(async_client, "post", fake_post)

    with pytest.raises(BaseLLMException):
        await handler._make_common_async_call(
            async_httpx_client=async_client,
            provider_config=provider_config,
            api_base="https://example.azure.ai/chat/completions",
            headers={"Authorization": "AWS4-HMAC-SHA256 ..."},
            data=request_body,
            timeout=5.0,
            litellm_params={"drop_params": True},
            logging_obj=logging_obj,
            signed_json_body=signed_bytes,
        )

    assert post_calls == [signed_bytes]
    assert "recovered_provider_errors" not in logging_obj.model_call_details
    assert "retried_request_body" not in logging_obj.model_call_details


def test_base_responses_config_sign_request_is_noop_by_default():
    """Default responses sign_request must be a no-op: unchanged headers, no signed body.

    Guards the 15 existing responses providers from accidental signing when the
    handler starts calling sign_request.
    """
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    cfg = OpenAIResponsesAPIConfig()
    headers = {"Authorization": "Bearer sk-existing"}
    out_headers, signed_body = cfg.sign_request(
        headers=headers,
        optional_params={},
        request_data={"input": "hi"},
        api_base="https://api.openai.com/v1/responses",
    )
    assert out_headers == {"Authorization": "Bearer sk-existing"}
    assert signed_body is None


def _make_responses_handler_call(signed_body):
    """Drive BaseLLMHTTPHandler.response_api_handler with a fully mocked provider
    config + sync client, returning the kwargs the client.post was called with.

    signed_body=None simulates a no-op (non-signing) provider; bytes simulates a
    signing provider (e.g. Bedrock Mantle).
    """
    from unittest.mock import MagicMock

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
    from litellm.types.router import GenericLiteLLMParams

    provider_config = MagicMock()
    provider_config.validate_environment.return_value = {}
    provider_config.get_complete_url.return_value = "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"
    provider_config.transform_responses_api_request.return_value = {"input": "hi"}
    provider_config.should_fake_stream.return_value = False
    provider_config.sign_request.return_value = ({"X-Signed": "1"}, signed_body)

    mock_client = MagicMock(spec=HTTPHandler)
    mock_client.post.return_value = MagicMock()

    handler = BaseLLMHTTPHandler()
    handler.response_api_handler(
        model="openai.gpt-5.5",
        input="hi",
        responses_api_provider_config=provider_config,
        response_api_optional_request_params={},
        custom_llm_provider="bedrock_mantle",
        litellm_params=GenericLiteLLMParams(aws_region_name="us-east-2"),
        logging_obj=MagicMock(),
        client=mock_client,
        _is_async=False,
    )
    return mock_client.post.call_args.kwargs


def test_responses_handler_sends_json_when_not_signed():
    """No-op provider (signed_body is None) -> handler posts json=data, no data= bytes."""
    kwargs = _make_responses_handler_call(signed_body=None)
    assert kwargs.get("json") == {"input": "hi"}
    assert "data" not in kwargs


def test_responses_handler_sends_signed_bytes_when_signed():
    """Signing provider -> handler posts the exact signed bytes via data=, not json=."""
    kwargs = _make_responses_handler_call(signed_body=b'{"input": "hi"}')
    assert kwargs.get("data") == b'{"input": "hi"}'
    assert "json" not in kwargs
    assert kwargs["headers"] == {"X-Signed": "1"}


def test_responses_handler_signs_after_fake_stream_prep_strips_stream():
    """Fake-stream signing-order invariant: the bytes SIGNED must equal the bytes SENT.

    In the streaming + fake-stream path the handler first runs
    _prepare_fake_stream_request, which pops "stream" out of the body, and only
    then calls sign_request. If signing ran before that pop, the signed body
    would still carry "stream" while the body sent over the wire would not,
    producing a SigV4 payload-hash mismatch (401) for a real Mantle deployment.
    We snapshot request_data at sign time and assert "stream" is already gone.
    """
    from unittest.mock import MagicMock

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.router import GenericLiteLLMParams

    provider_config = MagicMock()
    provider_config.validate_environment.return_value = {}
    provider_config.get_complete_url.return_value = "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"
    provider_config.transform_responses_api_request.return_value = {
        "input": "hi",
        "stream": True,
    }
    provider_config.should_fake_stream.return_value = True
    provider_config.transform_response_api_response.return_value = ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        output=[],
        status="completed",
        model="openai.gpt-5.5",
    )

    captured = {}

    def _capture_sign(**kwargs):
        captured["request_data"] = dict(kwargs["request_data"])
        return ({"X-Signed": "1"}, b'{"input": "hi"}')

    provider_config.sign_request.side_effect = _capture_sign

    mock_client = MagicMock(spec=HTTPHandler)
    mock_client.post.return_value = MagicMock()

    handler = BaseLLMHTTPHandler()
    handler.response_api_handler(
        model="openai.gpt-5.5",
        input="hi",
        responses_api_provider_config=provider_config,
        response_api_optional_request_params={"stream": True},
        custom_llm_provider="bedrock_mantle",
        litellm_params=GenericLiteLLMParams(aws_region_name="us-east-2"),
        logging_obj=MagicMock(),
        client=mock_client,
        _is_async=False,
        fake_stream=True,
    )

    assert "stream" not in captured["request_data"]
    assert "input" in captured["request_data"]

    post_kwargs = mock_client.post.call_args.kwargs
    assert post_kwargs.get("data") == b'{"input": "hi"}'
    assert "json" not in post_kwargs
    assert "stream" in post_kwargs


def _make_compact_handler_call(signed_body, is_async):
    """Drive (async_)compact_response_api_handler with a fully mocked provider config
    + client, returning the kwargs the client.post was called with.

    signed_body=None simulates a no-op (non-signing) provider; bytes simulates a
    signing provider (e.g. Bedrock Mantle SigV4 / bearer).
    """
    from unittest.mock import MagicMock

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
    from litellm.types.router import GenericLiteLLMParams

    compact_url = "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses/compact"
    provider_config = MagicMock()
    provider_config.validate_environment.return_value = {}
    provider_config.get_complete_url.return_value = "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"
    provider_config.transform_compact_response_api_request.return_value = (
        compact_url,
        {"model": "openai.gpt-5.5", "input": "hi"},
    )
    provider_config.sign_request.return_value = ({"X-Signed": "1"}, signed_body)
    provider_config.transform_compact_response_api_response.return_value = "ok"

    spec = AsyncHTTPHandler if is_async else HTTPHandler
    mock_client = MagicMock(spec=spec)
    if is_async:
        mock_client.post = AsyncMock(return_value=MagicMock())
    else:
        mock_client.post.return_value = MagicMock()

    handler = BaseLLMHTTPHandler()
    result = handler.compact_response_api_handler(
        model="openai.gpt-5.5",
        input="hi",
        responses_api_provider_config=provider_config,
        response_api_optional_request_params={},
        custom_llm_provider="bedrock_mantle",
        litellm_params=GenericLiteLLMParams(aws_region_name="us-east-2"),
        logging_obj=MagicMock(),
        client=mock_client,
        _is_async=is_async,
    )
    if is_async:
        asyncio.run(result)
    return provider_config, mock_client.post.call_args.kwargs


def test_compact_handler_sends_json_when_not_signed():
    """No-op provider on compact (signed_body is None) -> posts json=data, no data= bytes."""
    provider_config, kwargs = _make_compact_handler_call(signed_body=None, is_async=False)
    provider_config.sign_request.assert_called_once()
    assert kwargs.get("json") == {"model": "openai.gpt-5.5", "input": "hi"}
    assert "data" not in kwargs


def test_compact_handler_sends_signed_bytes_when_signed():
    """Signing provider on compact -> posts the signed bytes via data=, not json=.

    Regression for the adversarial-review finding that /responses/compact bypassed
    the SigV4 signing hook, so IAM-only Mantle callers sent unsigned bodies.
    """
    provider_config, kwargs = _make_compact_handler_call(
        signed_body=b'{"model": "openai.gpt-5.5", "input": "hi"}', is_async=False
    )
    assert kwargs.get("data") == b'{"model": "openai.gpt-5.5", "input": "hi"}'
    assert "json" not in kwargs
    assert kwargs["headers"] == {"X-Signed": "1"}
    # signing must use the compact endpoint as api_base, not the create URL
    assert provider_config.sign_request.call_args.kwargs["api_base"].endswith("/openai/v1/responses/compact")


def test_async_compact_handler_sends_signed_bytes_when_signed():
    """Async compact must sign identically to sync (same omission in the async twin)."""
    provider_config, kwargs = _make_compact_handler_call(
        signed_body=b'{"model": "openai.gpt-5.5", "input": "hi"}', is_async=True
    )
    assert kwargs.get("data") == b'{"model": "openai.gpt-5.5", "input": "hi"}'
    assert "json" not in kwargs
    assert kwargs["headers"] == {"X-Signed": "1"}


def test_async_compact_handler_sends_json_when_not_signed():
    """Async no-op provider on compact -> posts json=data, no data= bytes."""
    _provider_config, kwargs = _make_compact_handler_call(signed_body=None, is_async=True)
    assert kwargs.get("json") == {"model": "openai.gpt-5.5", "input": "hi"}
    assert "data" not in kwargs


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_passes_api_key_to_agentic_hooks():
    """
    Regression: async_anthropic_messages_handler must inject api_key into the
    kwargs dict forwarded to _call_agentic_completion_hooks.

    Without this, follow-up calls made by agentic hooks (e.g. websearch
    interception's second LLM call after executing searches) have no api_key
    and fail with "x-api-key header is required".
    """
    handler = BaseLLMHTTPHandler()

    mock_config = Mock()
    mock_config.avalidate_anthropic_messages_environment = AsyncMock(
        return_value=({"x-api-key": "sk-test"}, "https://api.anthropic.com")
    )
    mock_config.transform_anthropic_messages_request = Mock(
        return_value={"model": "claude-haiku", "messages": [], "max_tokens": 16}
    )
    mock_config.sign_request = Mock(return_value=({}, None))

    fake_raw_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [],
        "stop_reason": "end_turn",
    }
    mock_config.transform_anthropic_messages_response = Mock(return_value=fake_raw_response)

    mock_logging_obj = Mock()
    mock_logging_obj.update_environment_variables = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.stream = False
    mock_logging_obj.dynamic_success_callbacks = None

    captured_kwargs: dict = {}
    sentinel_response = object()

    async def fake_agentic_hooks(**call_kwargs):
        captured_kwargs.update(call_kwargs)
        return sentinel_response

    mock_httpx_response = httpx.Response(200, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    with (
        patch.object(
            handler,
            "_async_post_anthropic_messages_with_http_error_retry",
            new=AsyncMock(return_value=mock_httpx_response),
        ),
        patch.object(handler, "_call_agentic_completion_hooks", side_effect=fake_agentic_hooks),
        patch("litellm.llms.custom_httpx.llm_http_handler.get_async_httpx_client"),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.litellm_core_utils.get_provider_specific_headers.ProviderSpecificHeaderUtils.get_provider_specific_headers",
            return_value=None,
        ),
    ):
        result = await handler.async_anthropic_messages_handler(
            model="claude-haiku",
            messages=[{"role": "user", "content": "hi"}],
            anthropic_messages_provider_config=mock_config,
            anthropic_messages_optional_request_params={"stream": False},
            custom_llm_provider="anthropic",
            litellm_params=GenericLiteLLMParams(api_key="sk-real-anthropic-key"),
            logging_obj=mock_logging_obj,
            api_key="sk-real-anthropic-key",
            stream=False,
        )

    assert result is sentinel_response
    assert "kwargs" in captured_kwargs, "_call_agentic_completion_hooks not called"
    forwarded = captured_kwargs["kwargs"]
    assert forwarded.get("api_key") == "sk-real-anthropic-key", (
        "api_key must be injected into kwargs passed to _call_agentic_completion_hooks "
        "so follow-up calls in agentic hooks (e.g. websearch) can authenticate"
    )


_FOUNDRY_API_BASE: Final = "https://lit5418.services.ai.azure.com/anthropic"
_FOUNDRY_SSE_BODY: Final = (
    b'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_1", "type": "message", '
    b'"role": "assistant", "model": "claude-fable-5-1", "content": [], "stop_reason": null, '
    b'"usage": {"input_tokens": 1, "output_tokens": 0}}}\n\n'
    b'event: content_block_start\ndata: {"type": "content_block_start", "index": 0, '
    b'"content_block": {"type": "text", "text": ""}}\n\n'
    b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, '
    b'"delta": {"type": "text_delta", "text": "ready"}}\n\n'
    b'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 0}\n\n'
    b'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, '
    b'"usage": {"output_tokens": 1}}\n\n'
    b'event: message_stop\ndata: {"type": "message_stop"}\n\n'
)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_passes_deployment_api_base_to_agentic_hooks(stream, monkeypatch):
    """
    Regression for LIT-5418: an azure_ai deployment carries its Foundry endpoint as
    ``api_base``, a named parameter that never lands in kwargs. The agentic hooks
    (websearch interception's follow-up call after the search) must receive it on
    both the non-streaming and the streaming path, or the follow-up fails with
    "Missing Azure API Base" and the client gets the dangling tool_use back.
    """
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig

    monkeypatch.delenv("AZURE_API_BASE", raising=False)

    class CapturingAgenticCallback(CustomLogger):
        def __init__(self):
            super().__init__()
            self.hook_kwargs: dict | None = None

        async def async_should_run_agentic_loop(
            self, response, model, messages, tools, stream, custom_llm_provider, kwargs
        ):
            self.hook_kwargs = dict(kwargs)
            return False, {}

    callback = CapturingAgenticCallback()
    handler = BaseLLMHTTPHandler()
    upstream_request = httpx.Request("POST", f"{_FOUNDRY_API_BASE}/v1/messages")
    upstream_response = (
        httpx.Response(200, content=_FOUNDRY_SSE_BODY, request=upstream_request)
        if stream
        else httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5-1",
                "content": [{"type": "text", "text": "ready"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            request=upstream_request,
        )
    )
    mock_client = AsyncMock(spec=AsyncHTTPHandler)
    mock_client.post = AsyncMock(return_value=upstream_response)

    mock_logging_obj = Mock()
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.dynamic_success_callbacks = [callback]

    result = await handler.async_anthropic_messages_handler(
        model="claude-fable-5-1",
        messages=[{"role": "user", "content": "Say ready"}],
        anthropic_messages_provider_config=AzureAnthropicMessagesConfig(),
        anthropic_messages_optional_request_params={"max_tokens": 32},
        custom_llm_provider="azure_ai",
        litellm_params=GenericLiteLLMParams(api_key="foundry-key", api_base=_FOUNDRY_API_BASE),
        logging_obj=mock_logging_obj,
        client=mock_client,
        api_key="foundry-key",
        api_base=_FOUNDRY_API_BASE,
        stream=stream,
        kwargs={},
    )
    if stream:
        _ = [chunk async for chunk in result]

    assert mock_client.post.call_args.kwargs["url"] == f"{_FOUNDRY_API_BASE}/v1/messages"
    assert callback.hook_kwargs is not None, "agentic hook never ran"
    assert callback.hook_kwargs.get("api_base") == _FOUNDRY_API_BASE
    assert callback.hook_kwargs.get("api_key") == "foundry-key"


class _FakeWSExceptions:
    class WebSocketException(Exception):
        pass

    class InvalidStatusCode(WebSocketException):
        def __init__(self) -> None:
            super().__init__("HTTP 403")

    # websockets>=15 raises InvalidStatus (not InvalidStatusCode) for a rejected
    # client handshake; both must be treated as deterministic.
    class InvalidStatus(WebSocketException):
        def __init__(self) -> None:
            super().__init__("HTTP 401")


class _FakeWebsocketsModule:
    """Stand-in for the ``websockets`` module so the realtime backend-open retry
    can be exercised without a real network handshake (dependency injection,
    no monkeypatching)."""

    def __init__(self, outcomes):
        # outcomes: list where each item is either an Exception to raise or a
        # sentinel object to return as the "connected" websocket.
        self._outcomes = list(outcomes)
        self.exceptions = _FakeWSExceptions
        self.attempts = 0
        self.open_timeouts: list = []

    async def connect(self, *args, **kwargs):
        self.attempts += 1
        self.open_timeouts.append(kwargs.get("open_timeout"))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.mark.asyncio
async def test_realtime_backend_open_retries_then_succeeds():
    """A hung/slow open handshake is retried; a later fresh attempt connects.

    Regression for intermittent ``1011 timed out during opening handshake``:
    the proxy used to surface a single slow upstream handshake to the caller as
    a fatal 1011 with no retry.
    """
    sentinel = object()
    fake = _FakeWebsocketsModule([TimeoutError("timed out during opening handshake"), sentinel])

    result = await BaseLLMHTTPHandler._open_realtime_backend_ws(
        fake, "wss://backend.example/live", {"Authorization": "Bearer x"}, None
    )

    assert result is sentinel
    assert fake.attempts == 2
    # Each attempt must be bounded by a finite open_timeout (not the default/None).
    assert all(t is not None and t > 0 for t in fake.open_timeouts)


@pytest.mark.asyncio
async def test_realtime_backend_open_raises_after_max_attempts():
    """When every attempt times out, the final error propagates (so the caller
    still closes the client socket) rather than looping forever."""
    fake = _FakeWebsocketsModule([TimeoutError("hang")] * 2)

    with pytest.raises(TimeoutError):
        await BaseLLMHTTPHandler._open_realtime_backend_ws(fake, "wss://backend.example/live", {}, None, max_attempts=2)

    assert fake.attempts == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection",
    [_FakeWSExceptions.InvalidStatusCode, _FakeWSExceptions.InvalidStatus],
)
async def test_realtime_backend_open_does_not_retry_auth_failure(rejection):
    """A deterministic handshake-status rejection (auth/4xx) must not be retried;
    retrying cannot help and the upstream status must surface, not a 1011. Both
    the websockets<15 (InvalidStatusCode) and >=15 (InvalidStatus) shapes apply."""
    fake = _FakeWebsocketsModule([rejection()])

    with pytest.raises(_FakeWSExceptions.WebSocketException):
        await BaseLLMHTTPHandler._open_realtime_backend_ws(fake, "wss://backend.example/live", {}, None)

    assert fake.attempts == 1


class _FakeClientWebSocket:
    def __init__(self, send_error=None):
        self.events = []
        self._send_error = send_error

    async def send_text(self, payload):
        if self._send_error is not None:
            raise self._send_error
        self.events.append(("send_text", payload))

    async def close(self, code=None, reason=None):
        self.events.append(("close", (code, reason)))


async def _run_async_realtime_with_backend_failure(client_ws):
    import websockets.exceptions  # noqa: F401  # binds the submodule so async_realtime's except clause resolves, as in the proxy process

    handler = BaseLLMHTTPHandler()
    provider_config = Mock()
    provider_config.get_complete_url.return_value = "wss://backend.example/live"
    provider_config.validate_environment.return_value = {}
    provider_config.open_backend = AsyncMock(return_value=None)

    with patch.object(
        handler,
        "_open_realtime_backend_ws",
        AsyncMock(side_effect=Exception("vertex token refresh exploded")),
    ):
        await handler.async_realtime(
            model="gemini-live-2.5-flash",
            websocket=client_ws,
            logging_obj=Mock(),
            provider_config=provider_config,
            headers={},
        )


@pytest.mark.asyncio
async def test_async_realtime_generic_failure_sends_error_event_then_reasoned_close():
    """Regression for the realtime accept-then-silence hang: a generic backend
    failure used to close the client socket without any error event, so callers
    only saw a bare 1011. The client must receive an OpenAI-style error event
    before the reasoned close."""
    client_ws = _FakeClientWebSocket()

    await _run_async_realtime_with_backend_failure(client_ws)

    assert [name for name, _ in client_ws.events] == ["send_text", "close"]

    error_event = json.loads(client_ws.events[0][1])
    assert error_event["type"] == "error"
    assert error_event["error"]["type"] == "server_error"
    assert "vertex token refresh exploded" in error_event["error"]["message"]

    assert client_ws.events[1][1] == (1011, "Internal server error: vertex token refresh exploded")


@pytest.mark.asyncio
async def test_async_realtime_error_event_send_failure_still_closes():
    """A client socket that already dropped must not turn the loud-failure path
    into a new exception: the error-event send may fail, but the reasoned close
    must still be attempted."""
    client_ws = _FakeClientWebSocket(send_error=RuntimeError("client already disconnected"))

    await _run_async_realtime_with_backend_failure(client_ws)

    assert client_ws.events == [("close", (1011, "Internal server error: vertex token refresh exploded"))]


_GEMINI_LIVE_SETUP_COMPLETE = json.dumps({"setupComplete": {}})
_GEMINI_LIVE_TEXT_TURN = json.dumps({"serverContent": {"modelTurn": {"parts": [{"text": "Blue."}]}}})
_GEMINI_LIVE_TURN_COMPLETE = json.dumps({"serverContent": {"turnComplete": True}})


class _ScriptedRealtimeBackend:
    """Backend socket that answers the first setup frame with the scripted replies
    and closes once the client is done, so both bridge loops run to completion."""

    def __init__(self, replies_after_setup):
        self.sent = []
        self.closed = asyncio.Event()
        self._replies_after_setup = list(replies_after_setup)
        self._inbox = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def send(self, payload):
        self.sent.append(payload)
        if "setup" in json.loads(payload):
            for reply in self._replies_after_setup:
                self._inbox.put_nowait(reply)

    def close_after_replies(self):
        self._inbox.put_nowait(None)

    async def recv(self, decode=True):
        reply = await self._inbox.get()
        if reply is None:
            self.closed.set()
            raise websockets.exceptions.ConnectionClosedOK(None, None)
        return reply


class _ScriptedRealtimeClient:
    def __init__(self, messages, backend):
        self.scope = {"headers": []}
        self.exceptions = websockets.exceptions
        self.sent = []
        self._messages = list(messages)
        self._backend = backend

    async def send_text(self, payload):
        self.sent.append(payload)

    async def receive_text(self):
        if self._messages:
            return self._messages.pop(0)
        self._backend.close_after_replies()
        await self._backend.closed.wait()
        raise websockets.exceptions.ConnectionClosedOK(None, None)

    async def close(self, code=None, reason=None):
        return None


def _realtime_logging_obj():
    logging_obj = Mock()
    logging_obj.litellm_trace_id = "trace-lit-6974"
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.dispatch_failure_handlers = AsyncMock()
    return logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, session, backend_modality, client_modality, backend_turn, drop_params",
    [
        (
            "gemini-live-2.5-flash",
            {"type": "realtime", "output_modalities": ["text"]},
            "TEXT",
            "text",
            [_GEMINI_LIVE_TEXT_TURN],
            False,
        ),
        ("gemini-live-2.5-flash", {"modalities": ["text"]}, "TEXT", "text", [_GEMINI_LIVE_TEXT_TURN], False),
        (
            "gemini-live-2.5-flash-native-audio",
            {"type": "realtime", "output_modalities": ["text"]},
            "AUDIO",
            "audio",
            [],
            True,
        ),
    ],
)
async def test_async_realtime_vertex_first_session_update_builds_the_only_setup(
    model, session, backend_modality, client_modality, backend_turn, drop_params: bool, monkeypatch
):
    """Regression for text-only Vertex Live sessions answered in audio: the
    connect-time default setup (AUDIO) used to go out before the client's
    session.update, and Gemini accepts only one setup per connection, so the
    requested modality was dropped and billed at the audio rate. The setup now
    goes out on the client's first message, built from session.update when that
    comes first. Under drop_params an audio-only model still gets AUDIO, and the
    client learns the downgrade from session.updated."""
    from litellm.llms.vertex_ai.realtime.transformation import VertexAIRealtimeConfig

    monkeypatch.setattr(litellm, "gemini_live_defer_setup", False, raising=False)
    backend = _ScriptedRealtimeBackend([_GEMINI_LIVE_SETUP_COMPLETE, *backend_turn, _GEMINI_LIVE_TURN_COMPLETE])
    client_ws = _ScriptedRealtimeClient(
        [
            json.dumps({"type": "session.update", "session": session}),
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "What color is the sky? One word."}],
                    },
                }
            ),
            json.dumps({"type": "response.create"}),
        ],
        backend,
    )
    handler = BaseLLMHTTPHandler()

    with patch.object(handler, "_open_realtime_backend_ws", AsyncMock(return_value=backend)):
        await asyncio.wait_for(
            handler.async_realtime(
                model=model,
                websocket=client_ws,
                logging_obj=_realtime_logging_obj(),
                provider_config=VertexAIRealtimeConfig(
                    access_token="fake-token", project="fake-project", location="us-central1", drop_params=drop_params
                ),
                headers={},
            ),
            timeout=10,
        )

    backend_frames = [json.loads(frame) for frame in backend.sent]
    setups = [frame["setup"] for frame in backend_frames if "setup" in frame]
    assert len(setups) == 1
    assert "setup" in backend_frames[0]
    assert setups[0]["generationConfig"]["responseModalities"] == [backend_modality]
    assert any("clientContent" in frame for frame in backend_frames[1:])

    client_events = [json.loads(frame) for frame in client_ws.sent]
    event_types = [event["type"] for event in client_events]
    assert event_types[:2] == ["session.created", "session.updated"]
    assert client_events[1]["session"]["modalities"] == [client_modality]
    if backend_turn:
        assert "response.output_text.delta" in event_types
        assert "response.output_audio_transcript.delta" not in event_types


@pytest.mark.asyncio
async def test_async_realtime_sends_setup_at_connect_when_provider_cannot_build_it_from_session_update():
    """Bedrock Nova Sonic style providers keep the connect-time setup and get no
    synthetic session.created."""
    setup = json.dumps({"event": {"sessionStart": {}}})
    backend = _ScriptedRealtimeBackend([])
    client_ws = _ScriptedRealtimeClient([], backend)
    provider_config = Mock()
    provider_config.get_complete_url.return_value = "wss://backend.example/live"
    provider_config.validate_environment.return_value = {}
    provider_config.requires_session_configuration.return_value = True
    provider_config.builds_setup_from_session_update.return_value = False
    provider_config.session_configuration_request.return_value = setup
    provider_config.unbilled_usage_on_session_close.return_value = None
    provider_config.open_backend = AsyncMock(return_value=None)
    provider_config.wrap_backend.side_effect = lambda opened: opened
    handler = BaseLLMHTTPHandler()

    with patch.object(handler, "_open_realtime_backend_ws", AsyncMock(return_value=backend)):
        await asyncio.wait_for(
            handler.async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=client_ws,
                logging_obj=_realtime_logging_obj(),
                provider_config=provider_config,
                headers={},
            ),
            timeout=10,
        )

    assert backend.sent == [setup]
    assert client_ws.sent == []


class _JSONBodyAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(self, model):
        return []

    def map_openai_params(self, non_default_params, optional_params, model, drop_params):
        return optional_params

    def validate_environment(
        self,
        headers,
        model,
        messages,
        optional_params,
        litellm_params,
        api_key=None,
        api_base=None,
    ):
        return {**headers, "Authorization": "Bearer test-token"}

    def get_complete_url(self, api_base, api_key, model, optional_params, litellm_params, stream=None):
        return "https://transcription.example/recognize"

    def transform_audio_transcription_request(self, model, audio_file, optional_params, litellm_params):
        return AudioTranscriptionRequestData(data={"config": {"model": model}, "content": "YXVkaW8="})

    def transform_audio_transcription_response(self, raw_response):
        return TranscriptionResponse(text=raw_response.json()["text"])

    def get_error_class(self, error_message, status_code, headers):
        return BaseLLMException(message=error_message, status_code=status_code, headers=headers)


def _json_transcription_call_kwargs(provider_config):
    return {
        "model": "test-model",
        "audio_file": b"raw-audio",
        "optional_params": {},
        "litellm_params": {},
        "model_response": TranscriptionResponse(),
        "timeout": 10.0,
        "max_retries": 0,
        "logging_obj": Mock(),
        "api_key": None,
        "api_base": None,
        "custom_llm_provider": "custom",
        "headers": {},
        "provider_config": provider_config,
    }


def _capture_json_transcription_request(captured):
    def respond(request):
        captured["content_type"] = request.headers.get("content-type")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"text": "transcribed"})

    return respond


def test_audio_transcriptions_sends_dict_data_as_json_body():
    """Regression: dict request data was passed to httpx's data= param, which
    form-encodes it and silently ignores json=; JSON-body providers (e.g.
    Google Speech-to-Text) need an application/json body."""
    captured = {}
    client = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(_capture_json_transcription_request(captured)))
    )

    response = BaseLLMHTTPHandler().audio_transcriptions(
        client=client,
        atranscription=False,
        **_json_transcription_call_kwargs(_JSONBodyAudioTranscriptionConfig()),
    )

    assert captured["content_type"] == "application/json"
    assert captured["body"] == {"config": {"model": "test-model"}, "content": "YXVkaW8="}
    assert response.text == "transcribed"


@pytest.mark.asyncio
async def test_async_audio_transcriptions_sends_dict_data_as_json_body():
    captured = {}
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_capture_json_transcription_request(captured)))

    response = await BaseLLMHTTPHandler().async_audio_transcriptions(
        client=client,
        **_json_transcription_call_kwargs(_JSONBodyAudioTranscriptionConfig()),
    )

    assert captured["content_type"] == "application/json"
    assert captured["body"] == {"config": {"model": "test-model"}, "content": "YXVkaW8="}
    assert response.text == "transcribed"


class _WordTimestampAudioTranscriptionConfig(_JSONBodyAudioTranscriptionConfig):
    def transform_audio_transcription_response(self, raw_response):
        payload = raw_response.json()
        response = TranscriptionResponse(text=payload["text"])
        response["words"] = payload["words"]
        return response


def test_transform_audio_transcription_response_without_subtitle_opt_in_keeps_text_and_words():
    words = [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": "world", "start": 0.5, "end": 1.0},
    ]
    raw_response = httpx.Response(200, json={"text": "hello world", "words": words})

    response = BaseLLMHTTPHandler()._transform_audio_transcription_response(
        provider_config=_WordTimestampAudioTranscriptionConfig(),
        model="test-model",
        response=raw_response,
        model_response=TranscriptionResponse(),
        logging_obj=Mock(),
        optional_params={"response_format": "srt"},
        api_key=None,
    )

    assert response.text == "hello world"
    assert response["words"] == words


class _SubtitleSynthesisAudioTranscriptionConfig(_JSONBodyAudioTranscriptionConfig):
    @property
    def supports_subtitle_synthesis(self) -> bool:
        return True

    def transform_audio_transcription_response(self, raw_response):
        payload = raw_response.json()
        response = TranscriptionResponse(text=payload["text"])
        if "words" in payload:
            response["words"] = payload["words"]
        return response


def _transform_subtitle_response(payload):
    return BaseLLMHTTPHandler()._transform_audio_transcription_response(
        provider_config=_SubtitleSynthesisAudioTranscriptionConfig(),
        model="test-model",
        response=httpx.Response(200, json=payload),
        model_response=TranscriptionResponse(),
        logging_obj=Mock(),
        optional_params={"response_format": "srt"},
        api_key=None,
    )


def test_subtitle_synthesis_fallback_without_timings_drops_words():
    response = _transform_subtitle_response({"text": "hello world", "words": [{"word": "hello"}, {"word": "world"}]})

    assert response.text == "hello world"
    assert "words" not in response


def test_subtitle_synthesis_without_words_keeps_plain_text():
    response = _transform_subtitle_response({"text": "hello world"})

    assert response.text == "hello world"
    assert "words" not in response


@pytest.mark.asyncio
async def test_async_retrieve_file_content_raises_on_http_error():
    """
    LIT-4008 regression: a provider error response (e.g. Anthropic's 400
    "File id must have `file_` prefix") must raise instead of being wrapped
    as file content, which downstream batch cost tracking would parse as an
    empty results file and bill $0.
    """
    from litellm.llms.anthropic.common_utils import AnthropicError
    from litellm.llms.anthropic.files.transformation import AnthropicFilesConfig

    handler = BaseLLMHTTPHandler()
    client = Mock(spec=AsyncHTTPHandler)
    client.get = AsyncMock(
        return_value=httpx.Response(
            status_code=400,
            content=b'{"type":"error","error":{"type":"invalid_request_error","message":"File id must have `file_` prefix."}}',
        )
    )

    with pytest.raises(AnthropicError) as exc_info:
        await handler.async_retrieve_file_content(
            file_content_request={"file_id": "msgbatch_123"},
            provider_config=AnthropicFilesConfig(),
            litellm_params={"api_key": "sk-test"},
            headers={},
            logging_obj=Mock(),
            client=client,
        )

    assert exc_info.value.status_code == 400
    assert "file_" in str(exc_info.value)


def test_sync_retrieve_file_content_raises_on_http_error():
    from litellm.llms.anthropic.common_utils import AnthropicError
    from litellm.llms.anthropic.files.transformation import AnthropicFilesConfig

    handler = BaseLLMHTTPHandler()
    client = Mock(spec=HTTPHandler)
    client.get = Mock(
        return_value=httpx.Response(
            status_code=404,
            content=b'{"type":"error","error":{"type":"not_found_error","message":"not found"}}',
        )
    )

    with pytest.raises(AnthropicError) as exc_info:
        handler.retrieve_file_content(
            file_content_request={"file_id": "file-abc"},
            provider_config=AnthropicFilesConfig(),
            litellm_params={"api_key": "sk-test"},
            headers={},
            logging_obj=Mock(),
            client=client,
        )

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_handle_error_surfaces_provider_error_raised_while_aiohttp_streams_the_body(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.files.transformation import VertexAIFilesConfig

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    message: Final = "Batch input file line 3 is not valid JSON: Expecting value at column 1"

    async def read_until_client_hangs_up(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read()
        writer.close()

    async def body_with_bad_third_row():
        yield b'{"custom_id": "r1"}\n'
        raise VertexAIError(status_code=400, message=message)

    server: Final = await asyncio.start_server(read_until_client_hangs_up, "127.0.0.1", 0)
    port: Final = server.sockets[0].getsockname()[1]
    handler: Final = AsyncHTTPHandler()
    try:
        async with server:
            with pytest.raises(httpx.HTTPError) as sent:
                await handler.post(f"http://127.0.0.1:{port}/upload", content=body_with_bad_third_row())
    finally:
        await handler.close()

    with pytest.raises(VertexAIError) as surfaced:
        BaseLLMHTTPHandler()._handle_error(e=sent.value, provider_config=VertexAIFilesConfig())

    assert surfaced.value.status_code == 400
    assert surfaced.value.message == message


def _runtime_error_caused_by(cause: Exception) -> RuntimeError:
    try:
        raise RuntimeError("upload bookkeeping failed") from cause
    except RuntimeError as outer:
        return outer


def test_handle_error_reports_its_own_failure_when_it_is_not_a_transport_error():
    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.files.transformation import VertexAIFilesConfig

    outer: Final = _runtime_error_caused_by(VertexAIError(status_code=400, message="inner provider error"))

    with pytest.raises(VertexAIError) as surfaced:
        BaseLLMHTTPHandler()._handle_error(e=outer, provider_config=VertexAIFilesConfig())

    assert surfaced.value.status_code == 500
    assert "upload bookkeeping failed" in surfaced.value.message


_FILE_CONTENT_WIF_ENV = {
    "ANTHROPIC_FEDERATION_RULE_ID": "fdrl_llm_http_handler_seam",
    "ANTHROPIC_ORGANIZATION_ID": "org-llm-http-handler-seam",
    "ANTHROPIC_IDENTITY_TOKEN": "llm-http-handler-seam-inline-jwt",
}


class _BlockingWifPoster:
    """A token-endpoint poster that blocks until released, so the test can prove
    the exchange ran off the event loop's own thread instead of freezing it."""

    def __init__(self):
        self.release = threading.Event()
        self.thread_ids = []

    def post(self, url, *, content, headers, timeout):
        self.thread_ids.append(threading.get_ident())
        self.release.wait(timeout=5)
        return httpx.Response(
            200,
            json={
                "access_token": "sk-ant-oat01-llm-http-handler-seam",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
        )


@pytest.mark.asyncio
async def test_async_retrieve_file_content_wif_exchange_does_not_block_event_loop(monkeypatch):
    """Regression (Greptile P1): async_retrieve_file_content called the synchronous
    validate_environment directly, so a cold WIF mint on this call site froze the
    event loop until the exchange finished. It must resolve credentials through the
    async facade instead."""
    from litellm.llms.anthropic import common_utils as anthropic_common_utils
    from litellm.llms.anthropic.files.transformation import AnthropicFilesConfig
    from litellm.llms.anthropic.wif import aget_anthropic_wif_token, get_anthropic_wif_token
    from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine

    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in _FILE_CONTENT_WIF_ENV.items():
        monkeypatch.setenv(name, value)

    poster = _BlockingWifPoster()
    engine = JwtBearerTokenExchangeEngine(poster=poster)
    sync_calls = []

    def sync_shim(litellm_params, api_base, model):
        sync_calls.append(model)
        return get_anthropic_wif_token(litellm_params, api_base, model, engine)

    async def async_shim(litellm_params, api_base, model):
        return await aget_anthropic_wif_token(litellm_params, api_base, model, engine)

    monkeypatch.setattr(anthropic_common_utils, "get_anthropic_wif_token", sync_shim)
    monkeypatch.setattr(anthropic_common_utils, "aget_anthropic_wif_token", async_shim)

    handler = BaseLLMHTTPHandler()
    client = Mock(spec=AsyncHTTPHandler)
    client.get = AsyncMock(return_value=httpx.Response(status_code=200, content=b"file bytes"))

    ticks = []

    async def ticker():
        for i in range(20):
            await asyncio.sleep(0.005)
            ticks.append(i)

    ticker_task = asyncio.create_task(ticker())
    await asyncio.sleep(0.02)

    retrieve_task = asyncio.create_task(
        handler.async_retrieve_file_content(
            file_content_request={"file_id": "file-abc"},
            provider_config=AnthropicFilesConfig(),
            litellm_params={},
            headers={},
            logging_obj=Mock(),
            client=client,
        )
    )
    await asyncio.sleep(0.05)
    # The ticker kept advancing while the token exchange was still blocked on
    # poster.release, proving the exchange did not run inline on the event loop.
    assert len(ticks) > 0
    assert not retrieve_task.done()

    poster.release.set()
    await retrieve_task
    await ticker_task

    assert sync_calls == []
    assert poster.thread_ids
    assert poster.thread_ids[0] != threading.get_ident()
    sent_headers = client.get.call_args.kwargs["headers"]
    assert sent_headers["authorization"] == "Bearer sk-ant-oat01-llm-http-handler-seam"


_UPSTREAM_NOT_FOUND_BODY = {
    "error": {
        "message": "Response with id 'resp_abc' not found.",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }
}


def _async_handler_returning(status_code: int, body: dict) -> AsyncHTTPHandler:
    handler = AsyncHTTPHandler()
    handler.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status_code, json=body))
    )
    return handler


def _sync_handler_returning(status_code: int, body: dict) -> HTTPHandler:
    handler = HTTPHandler()
    handler.client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status_code, json=body)))
    return handler


@pytest.mark.asyncio
async def test_aget_responses_surfaces_upstream_error_status_instead_of_500():
    client = _async_handler_returning(404, _UPSTREAM_NOT_FOUND_BODY)

    with pytest.raises(litellm.NotFoundError) as excinfo:
        await litellm.aget_responses(
            response_id="resp_abc",
            custom_llm_provider="azure",
            api_base="https://test.openai.azure.com",
            api_key="test-key",
            api_version="2025-03-01-preview",
            client=client,
        )

    assert excinfo.value.status_code == 404
    assert "Response with id 'resp_abc' not found." in excinfo.value.message


def test_get_responses_surfaces_upstream_error_status_instead_of_500():
    client = _sync_handler_returning(404, _UPSTREAM_NOT_FOUND_BODY)

    with pytest.raises(litellm.NotFoundError) as excinfo:
        litellm.get_responses(
            response_id="resp_abc",
            custom_llm_provider="azure",
            api_base="https://test.openai.azure.com",
            api_key="test-key",
            api_version="2025-03-01-preview",
            client=client,
        )

    assert excinfo.value.status_code == 404
    assert "Response with id 'resp_abc' not found." in excinfo.value.message


def test_list_input_items_surfaces_upstream_error_status():
    client = _sync_handler_returning(404, _UPSTREAM_NOT_FOUND_BODY)

    with pytest.raises(litellm.NotFoundError) as excinfo:
        litellm.list_input_items(
            response_id="resp_abc",
            custom_llm_provider="azure",
            api_base="https://test.openai.azure.com",
            api_key="test-key",
            api_version="2025-03-01-preview",
            client=client,
        )

    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_alist_input_items_surfaces_upstream_error_status():
    client = _async_handler_returning(404, _UPSTREAM_NOT_FOUND_BODY)

    with pytest.raises(litellm.NotFoundError) as excinfo:
        await litellm.alist_input_items(
            response_id="resp_abc",
            custom_llm_provider="azure",
            api_base="https://test.openai.azure.com",
            api_key="test-key",
            api_version="2025-03-01-preview",
            client=client,
        )

    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_anthropic_invalid_thinking_signature_retry_resigns_bedrock_request(monkeypatch):
    """Regression: after Bedrock rejects a replayed thinking block (400 invalid signature),
    the strip-and-retry re-sign must not inherit attempt 1's SigV4 Authorization/X-Amz-Date;
    reusing them over the new stripped body makes AWS return 403 SignatureDoesNotMatch."""

    for env_var in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(env_var, raising=False)

    handler = BaseLLMHTTPHandler()
    provider_config = AmazonAnthropicClaudeMessagesConfig()
    litellm_params = GenericLiteLLMParams(
        aws_access_key_id="AKIAIOSFODNN7EXAMPLE",
        aws_secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        aws_region_name="us-east-1",
    )
    request_url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/test-model/invoke"
    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 100,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "x", "signature": ""},
                    {"type": "text", "text": "ok"},
                ],
            },
            {"role": "user", "content": "continue"},
        ],
    }
    first_attempt_headers, signed_json_body = provider_config.sign_request(
        headers={"Content-Type": "application/json"},
        optional_params=dict(litellm_params),
        request_data=request_body,
        api_base=request_url,
        api_key=None,
        stream=False,
        fake_stream=False,
        model="test-model",
    )

    posts: list = []
    invalid_signature_response = httpx.Response(
        400,
        text='{"message": "messages.1.content.0: Invalid `signature` in `thinking` block"}',
        request=httpx.Request("POST", request_url),
    )
    ok_response = httpx.Response(200, json={"id": "msg_1"}, request=httpx.Request("POST", request_url))

    class FakeAsyncClient:
        async def post(self, url, headers, data, stream=False, logging_obj=None, timeout=None):
            posts.append({"headers": dict(headers), "data": data})
            return invalid_signature_response if len(posts) == 1 else ok_response

    logging_obj: Final = Mock(baseline_cache_context=None)
    logging_obj.model_call_details = {}

    response = await handler._async_post_anthropic_messages_with_http_error_retry(
        async_httpx_client=FakeAsyncClient(),
        request_url=request_url,
        headers=dict(first_attempt_headers),
        signed_json_body=signed_json_body,
        request_body=request_body,
        stream=False,
        logging_obj=logging_obj,
        provider_config=provider_config,
        litellm_params=litellm_params,
        api_key=None,
        model="test-model",
    )

    assert response.status_code == 200
    assert len(posts) == 2
    retry_payload = json.loads(posts[1]["data"])
    retry_blocks = [
        block
        for message in retry_payload["messages"]
        if isinstance(message.get("content"), list)
        for block in message["content"]
    ]
    assert retry_blocks and all(block["type"] != "thinking" for block in retry_blocks)
    retry_authorization = posts[1]["headers"]["Authorization"]
    assert retry_authorization.startswith("AWS4-HMAC-SHA256")
    assert retry_authorization != first_attempt_headers["Authorization"]


def test_aws_signing_overrides_only_fills_missing_credentials():
    from litellm.llms.custom_httpx.llm_http_handler import _aws_signing_overrides

    overrides = _aws_signing_overrides(
        {"temperature": 0.2, "aws_region_name": "us-west-2"},
        {
            "aws_role_name": "arn:aws:iam::000000000000:role/attributed",
            "aws_session_name": "user-123",
            "aws_region_name": "us-east-1",
            "api_key": "not-an-aws-param",
        },
    )

    assert dict(overrides) == {
        "aws_role_name": "arn:aws:iam::000000000000:role/attributed",
        "aws_session_name": "user-123",
    }


class TestServerFulfilledToolsInRequest:
    """_server_fulfilled_tools_in_request gates the buffered (non-leaking) streaming
    mode for server-fulfilled tools like headroom_retrieve."""

    @staticmethod
    def _logging_obj_with(callbacks):
        logging_obj = Mock()
        logging_obj.dynamic_success_callbacks = callbacks
        return logging_obj

    def test_should_hold_back_when_callback_owns_tool_in_request(self):
        from litellm.integrations.custom_logger import CustomLogger

        class RetrievalCallback(CustomLogger):
            server_fulfilled_tool_names = frozenset({"headroom_retrieve"})

        tools = [
            {"name": "Bash", "input_schema": {"type": "object"}},
            {"name": "headroom_retrieve", "input_schema": {"type": "object"}},
        ]
        assert BaseLLMHTTPHandler._server_fulfilled_tools_in_request(
            logging_obj=self._logging_obj_with([RetrievalCallback()]), tools=tools
        ) == frozenset({"headroom_retrieve"})

    def test_should_stream_live_when_tool_absent_from_request(self):
        from litellm.integrations.custom_logger import CustomLogger

        class RetrievalCallback(CustomLogger):
            server_fulfilled_tool_names = frozenset({"headroom_retrieve"})

        tools = [{"name": "Bash", "input_schema": {"type": "object"}}]
        assert (
            BaseLLMHTTPHandler._server_fulfilled_tools_in_request(
                logging_obj=self._logging_obj_with([RetrievalCallback()]), tools=tools
            )
            == frozenset()
        )

    def test_should_stream_live_when_no_callback_declares_tool_names(self):
        from litellm.integrations.custom_logger import CustomLogger

        tools = [{"name": "headroom_retrieve", "input_schema": {"type": "object"}}]
        assert (
            BaseLLMHTTPHandler._server_fulfilled_tools_in_request(
                logging_obj=self._logging_obj_with([CustomLogger()]), tools=tools
            )
            == frozenset()
        )

    def test_should_stream_live_without_tools(self):
        assert (
            BaseLLMHTTPHandler._server_fulfilled_tools_in_request(logging_obj=self._logging_obj_with([]), tools=None)
            == frozenset()
        )

    @pytest.mark.parametrize("hook", ["compression", "headroom", "compresr"])
    def test_a_retrieval_hook_holds_back_a_stream_carrying_its_retrieve_tool(self, hook):
        from litellm.integrations.compression_interception.handler import (
            LITELLM_CONTENT_RETRIEVE_TOOL_NAME,
            CompressionInterceptionLogger,
        )
        from litellm.proxy.guardrails.guardrail_hooks.compresr.compresr import (
            COMPRESR_RETRIEVE_TOOL_NAME,
            CompresrGuardrail,
        )
        from litellm.proxy.guardrails.guardrail_hooks.headroom.headroom import (
            HEADROOM_RETRIEVE_TOOL_NAME,
            HeadroomGuardrail,
        )

        callback, retrieve_tool_name = {
            "compression": (CompressionInterceptionLogger(), LITELLM_CONTENT_RETRIEVE_TOOL_NAME),
            "headroom": (
                HeadroomGuardrail(api_base="https://headroom.test", api_key="hr-test", guardrail_name="headroom"),
                HEADROOM_RETRIEVE_TOOL_NAME,
            ),
            "compresr": (
                CompresrGuardrail(api_base="https://compresr.test", api_key="cr-test", guardrail_name="compresr"),
                COMPRESR_RETRIEVE_TOOL_NAME,
            ),
        }[hook]
        tools = [
            {"name": "Bash", "input_schema": {"type": "object"}},
            {"name": retrieve_tool_name, "input_schema": {"type": "object"}},
        ]

        assert BaseLLMHTTPHandler._server_fulfilled_tools_in_request(
            logging_obj=self._logging_obj_with([callback]), tools=tools
        ) == frozenset({retrieve_tool_name})


def _make_stub_direct_vector_store_config(response):
    from litellm.llms.base_llm.vector_store.transformation import (
        BaseDirectVectorStoreConfig,
    )

    class StubDirectVectorStoreConfig(BaseDirectVectorStoreConfig):
        def __init__(self):
            super().__init__()
            self.sync_calls = []
            self.async_calls = []

        def execute_search_vector_store_request(self, **kwargs):
            self.sync_calls.append(kwargs)
            return response

        async def aexecute_search_vector_store_request(self, **kwargs):
            self.async_calls.append(kwargs)
            return response

    return StubDirectVectorStoreConfig()


def test_vector_store_search_handler_direct_config_sync_skips_http():
    handler = BaseLLMHTTPHandler()
    stub_response = {"object": "vector_store.search_results.page", "search_query": "q", "data": []}
    config = _make_stub_direct_vector_store_config(stub_response)
    logging_obj = Mock()

    with patch("litellm.llms.custom_httpx.llm_http_handler.get_httpx_client") as mock_get_client:
        result = handler.vector_store_search_handler(
            vector_store_id="vs_direct",
            query="q",
            vector_store_search_optional_params={"max_num_results": 4},
            vector_store_provider_config=config,
            custom_llm_provider="valkey",
            litellm_params=GenericLiteLLMParams(valkey_host="localhost"),
            logging_obj=logging_obj,
            timeout=12.5,
            _is_async=False,
        )

    assert result is stub_response
    mock_get_client.assert_not_called()
    assert len(config.sync_calls) == 1
    call = config.sync_calls[0]
    assert call["vector_store_id"] == "vs_direct"
    assert call["query"] == "q"
    assert call["timeout"] == 12.5
    assert call["vector_store_search_optional_params"] == {"max_num_results": 4}
    assert isinstance(call["litellm_params"], dict)
    assert call["litellm_params"]["valkey_host"] == "localhost"
    pre_call_args = logging_obj.pre_call.call_args.kwargs["additional_args"]
    assert pre_call_args["query"] == "q"
    assert pre_call_args["vector_store_id"] == "vs_direct"


@pytest.mark.asyncio
async def test_vector_store_search_handler_direct_config_async_skips_http():
    handler = BaseLLMHTTPHandler()
    stub_response = {"object": "vector_store.search_results.page", "search_query": "q", "data": []}
    config = _make_stub_direct_vector_store_config(stub_response)
    logging_obj = Mock()

    with patch("litellm.llms.custom_httpx.llm_http_handler.get_async_httpx_client") as mock_get_client:
        result = await handler.vector_store_search_handler(
            vector_store_id="vs_direct",
            query=["q1", "q2"],
            vector_store_search_optional_params={},
            vector_store_provider_config=config,
            custom_llm_provider="valkey",
            litellm_params=GenericLiteLLMParams(valkey_host="localhost"),
            logging_obj=logging_obj,
            timeout=7.0,
            _is_async=True,
        )

    assert result is stub_response
    mock_get_client.assert_not_called()
    assert len(config.async_calls) == 1
    assert config.async_calls[0]["query"] == ["q1", "q2"]
    assert config.async_calls[0]["litellm_params"]["valkey_host"] == "localhost"
    assert config.async_calls[0]["timeout"] == 7.0
    pre_call_args = logging_obj.pre_call.call_args.kwargs["additional_args"]
    assert pre_call_args["query"] == ["q1", "q2"]
    assert pre_call_args["vector_store_id"] == "vs_direct"


def _direct_vector_store_debug_logging_obj():
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging

    logging_obj = LitellmLogging(
        model="valkey",
        messages=[{"role": "user", "content": "q"}],
        stream=False,
        call_type="vector_store_search",
        start_time=time.time(),
        litellm_call_id="vs-debug-call-id",
        function_id="vs-debug-function-id",
        log_raw_request_response=True,
    )
    logging_obj.update_environment_variables(
        model="valkey",
        optional_params={"vector_store_id": "vs_direct", "query": "q"},
        litellm_params={
            "litellm_call_id": "vs-debug-call-id",
            "vector_store_id": "vs_direct",
            "litellm_request_debug": True,
            "metadata": {"user_api_key_alias": "vs-test-key"},
            "valkey_host": "valkey.internal",
            "valkey_password": "sup3r-s3cret-valkey-pw",
            "litellm_embedding_config": {"api_key": "sk-embedding-s3cret"},
        },
    )
    return logging_obj


@pytest.mark.parametrize("is_async", [False, True])
def test_direct_vector_store_search_debug_log_omits_stored_credentials(caplog, is_async):
    """Regression: an empty api_base made pre_call dump the whole model_call_details, so every
    search shipped the stored valkey_password / embedding api_key into the raw_request metadata."""
    handler = BaseLLMHTTPHandler()
    stub_response = {"object": "vector_store.search_results.page", "search_query": "q", "data": []}
    config = _make_stub_direct_vector_store_config(stub_response)
    logging_obj = _direct_vector_store_debug_logging_obj()

    with caplog.at_level(logging.DEBUG, logger=verbose_logger.name):
        result = handler.vector_store_search_handler(
            vector_store_id="vs_direct",
            query="q",
            vector_store_search_optional_params={"max_num_results": 4},
            vector_store_provider_config=config,
            custom_llm_provider="valkey",
            litellm_params=GenericLiteLLMParams(
                valkey_host="valkey.internal",
                valkey_password="sup3r-s3cret-valkey-pw",
            ),
            logging_obj=logging_obj,
            _is_async=is_async,
        )
        if is_async:
            result = asyncio.run(result)

    assert result is stub_response
    raw_request = logging_obj.model_call_details["litellm_params"]["metadata"]["raw_request"]
    assert "sup3r-s3cret-valkey-pw" not in raw_request
    assert "sk-embedding-s3cret" not in raw_request
    assert "valkey://vs_direct" in raw_request
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "sup3r-s3cret-valkey-pw" not in logged
    assert "sk-embedding-s3cret" not in logged


@pytest.mark.asyncio
async def test_async_retrieve_batch_masks_presigned_auth_header_in_raw_request_log():
    """Regression: a pre-signed retrieve-batch request (Mistral, Bedrock) embeds its auth
    header inside the transformed request, which pre_call logs verbatim as the raw request
    body, so the provider key landed unmasked in raw_request_typed_dict and every
    raw-request callback."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
    from litellm.llms.mistral.batches.transformation import MistralBatchesConfig

    provider_key = "mistral-s3cret-provider-key-123456"
    job_payload = {
        "id": "batch-1",
        "input_files": ["file-1"],
        "endpoint": "/v1/ocr",
        "model": "mistral-ocr-latest",
        "status": "SUCCESS",
        "created_at": 1_757_400_000,
    }
    sent_requests = []

    def _capture(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200, json=job_payload)

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_capture))

    logging_obj = LitellmLogging(
        model="mistral/mistral-ocr-latest",
        messages=[],
        stream=False,
        call_type="batch_retrieve",
        start_time=time.time(),
        litellm_call_id="batch-retrieve-call-id",
        function_id="batch-retrieve-function-id",
        log_raw_request_response=True,
    )
    logging_obj.update_environment_variables(
        model="mistral/mistral-ocr-latest",
        optional_params={},
        litellm_params={"litellm_call_id": "batch-retrieve-call-id", "metadata": {}},
    )

    result = await BaseLLMHTTPHandler().retrieve_batch(
        batch_id="batch-1",
        litellm_params={"api_key": provider_key},
        provider_config=MistralBatchesConfig(),
        headers={},
        api_base=None,
        api_key=provider_key,
        logging_obj=logging_obj,
        _is_async=True,
        client=client,
        model="mistral/mistral-ocr-latest",
    )

    assert result.id == "batch-1"
    assert sent_requests[0].headers["Authorization"] == f"Bearer {provider_key}"
    raw_request_body = logging_obj.model_call_details["raw_request_typed_dict"]["raw_request_body"]
    assert provider_key not in json.dumps(raw_request_body)


def _mistral_batch_logging_obj(call_type: str):
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging

    logging_obj = LitellmLogging(
        model="mistral/mistral-ocr-latest",
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=time.time(),
        litellm_call_id=f"{call_type}-call-id",
        function_id=f"{call_type}-function-id",
        log_raw_request_response=True,
    )
    logging_obj.update_environment_variables(
        model="mistral/mistral-ocr-latest",
        optional_params={},
        litellm_params={"litellm_call_id": f"{call_type}-call-id", "metadata": {}},
    )
    return logging_obj


def _mistral_job(job_id: str, status: str) -> dict:
    return {
        "id": job_id,
        "input_files": ["file-1"],
        "endpoint": "/v1/ocr",
        "model": "mistral-ocr-latest",
        "status": status,
        "created_at": 1_757_400_000,
    }


def _mock_batch_client(handler, is_async: bool):
    sent_requests = []

    def _respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return handler(request)

    if is_async:
        client = AsyncHTTPHandler()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(_respond))
    else:
        client = HTTPHandler()
        client.client = httpx.Client(transport=httpx.MockTransport(_respond))
    return client, sent_requests


async def _maybe_await(value):
    return await value if asyncio.iscoroutine(value) else value


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_cancel_batch_posts_provider_cancel_request_and_maps_job(is_async):
    from litellm.llms.mistral.batches.transformation import MistralBatchesConfig

    provider_key = "mistral-s3cret-provider-key-123456"
    client, sent_requests = _mock_batch_client(
        lambda request: httpx.Response(200, json=_mistral_job("job-1", "CANCELLATION_REQUESTED"), request=request),
        is_async,
    )
    logging_obj = _mistral_batch_logging_obj("batch_cancel")

    result = await _maybe_await(
        BaseLLMHTTPHandler().cancel_batch(
            batch_id="job-1",
            litellm_params={"api_key": provider_key},
            provider_config=MistralBatchesConfig(),
            logging_obj=logging_obj,
            headers={},
            _is_async=is_async,
            client=client,
            model="mistral/mistral-ocr-latest",
        )
    )

    assert sent_requests[0].method == "POST"
    assert str(sent_requests[0].url) == "https://api.mistral.ai/v1/batch/jobs/job-1/cancel"
    assert sent_requests[0].headers["Authorization"] == f"Bearer {provider_key}"
    assert result.id == "job-1"
    assert result.status == "cancelling"
    raw_request_body = logging_obj.model_call_details["raw_request_typed_dict"]["raw_request_body"]
    assert provider_key not in json.dumps(raw_request_body)


def _gemini_operation(state: str) -> dict:
    return {
        "name": "batches/la6",
        "metadata": {
            "displayName": "nightly-eval",
            "inputConfig": {"fileName": "files/in1"},
            "createTime": "2026-12-25T01:39:30.822056074Z",
            "batchStats": {"requestCount": "1", "pendingRequestCount": "1"},
            "state": state,
        },
    }


def _gemini_batch_client(states_by_read: list[str], cancel_status: int, is_async: bool):
    reads = iter(states_by_read)

    def _respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(cancel_status, json={} if cancel_status == 200 else {"error": {}}, request=request)
        return httpx.Response(200, json=_gemini_operation(next(reads)), request=request)

    return _mock_batch_client(_respond, is_async)


async def _cancel_gemini_batch(client, is_async: bool):
    from litellm.llms.gemini.batches.transformation import GeminiBatchesConfig

    return await _maybe_await(
        BaseLLMHTTPHandler().cancel_batch(
            batch_id="la6",
            litellm_params={"api_key": "AIza-test"},
            provider_config=GeminiBatchesConfig(),
            logging_obj=_mistral_batch_logging_obj("batch_cancel"),
            headers={},
            _is_async=is_async,
            client=client,
            model="gemini/gemini-3.8-flash",
        )
    )


_GEMINI_BATCH_URL: Final = "https://generativelanguage.googleapis.com/v1beta/batches/la6"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "read_after,expected_status", [("BATCH_STATE_CANCELLED", "cancelled"), ("BATCH_STATE_RUNNING", "in_progress")]
)
async def test_cancel_batch_reads_the_batch_around_a_cancel_that_answers_none(is_async, read_after, expected_status):
    """Gemini answers a cancel with an empty object, so the handler returns the batch it reads
    after the cancel, never a parse of the empty cancel answer."""
    client, sent_requests = _gemini_batch_client(["BATCH_STATE_RUNNING", read_after], 200, is_async)

    result = await _cancel_gemini_batch(client, is_async)

    assert [(r.method, str(r.url)) for r in sent_requests] == [
        ("GET", _GEMINI_BATCH_URL),
        ("POST", f"{_GEMINI_BATCH_URL}:cancel"),
        ("GET", _GEMINI_BATCH_URL),
    ]
    assert result.id == "la6"
    assert result.input_file_id == "in1"
    assert result.status == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "finished_state,status",
    [
        ("BATCH_STATE_SUCCEEDED", "completed"),
        ("BATCH_STATE_FAILED", "failed"),
        ("BATCH_STATE_EXPIRED", "expired"),
    ],
)
async def test_cancel_batch_refuses_a_batch_that_already_finished_without_cancelling_it(
    is_async, finished_state, status
):
    """Gemini accepts a cancel on a succeeded batch and drops its results, so a batch the first
    read finds finished gets OpenAI's 409 with no cancel sent, and nothing about it changes."""
    from litellm.llms.gemini.common_utils import GeminiError

    client, sent_requests = _gemini_batch_client([finished_state], 200, is_async)

    with pytest.raises(GeminiError) as excinfo:
        await _cancel_gemini_batch(client, is_async)

    assert excinfo.value.status_code == 409
    assert excinfo.value.message == f"Cannot cancel a batch with status '{status}'."
    assert [r.method for r in sent_requests] == ["GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_cancel_batch_cancels_again_a_batch_already_cancelled(is_async):
    client, sent_requests = _gemini_batch_client(["BATCH_STATE_CANCELLED", "BATCH_STATE_CANCELLED"], 200, is_async)

    result = await _cancel_gemini_batch(client, is_async)

    assert [r.method for r in sent_requests] == ["GET", "POST", "GET"]
    assert result.status == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("finished_status,status", [("SUCCESS", "completed"), ("FAILED", "failed")])
async def test_cancel_batch_refuses_a_cancel_the_provider_answered_with_a_finished_batch(
    is_async, finished_status, status
):
    """Mistral answers a cancel on a finished job with the job unchanged, so the handler reports
    OpenAI's 409 for it rather than a batch a caller would save as the cancel's result."""
    from litellm.llms.mistral.batches.transformation import MistralBatchesConfig
    from litellm.llms.mistral.common_utils import MistralError

    client, sent_requests = _mock_batch_client(
        lambda request: httpx.Response(200, json=_mistral_job("job-1", finished_status), request=request), is_async
    )

    with pytest.raises(MistralError) as excinfo:
        await _maybe_await(
            BaseLLMHTTPHandler().cancel_batch(
                batch_id="job-1",
                litellm_params={"api_key": "sk-test"},
                provider_config=MistralBatchesConfig(),
                logging_obj=_mistral_batch_logging_obj("batch_cancel"),
                headers={},
                _is_async=is_async,
                client=client,
                model="mistral/mistral-small-latest",
            )
        )

    assert excinfo.value.status_code == 409
    assert excinfo.value.message == f"Cannot cancel a batch with status '{status}'."
    assert [r.method for r in sent_requests] == ["POST"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_cancel_batch_raises_the_provider_error_and_skips_the_read_after_a_failed_cancel(is_async):
    from litellm.llms.gemini.common_utils import GeminiError

    client, sent_requests = _gemini_batch_client(["BATCH_STATE_RUNNING"], 400, is_async)

    with pytest.raises(GeminiError) as excinfo:
        await _cancel_gemini_batch(client, is_async)

    assert excinfo.value.status_code == 400
    assert [r.method for r in sent_requests] == ["GET", "POST"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_cancel_batch_maps_provider_errors_through_config(is_async):
    """A non-2xx provider reply (a GET never raises on its own in HTTPHandler) becomes the
    config's error class with the provider's status and body, not a parse failure."""
    from litellm.llms.mistral.batches.transformation import MistralBatchesConfig
    from litellm.llms.mistral.common_utils import MistralError

    client, _ = _mock_batch_client(
        lambda request: httpx.Response(404, json={"detail": "job not found"}, request=request), is_async
    )

    with pytest.raises(MistralError) as excinfo:
        await _maybe_await(
            BaseLLMHTTPHandler().cancel_batch(
                batch_id="job-missing",
                litellm_params={"api_key": "sk-test"},
                provider_config=MistralBatchesConfig(),
                logging_obj=_mistral_batch_logging_obj("batch_error"),
                headers={},
                _is_async=is_async,
                client=client,
                model="mistral/mistral-ocr-latest",
            )
        )

    assert excinfo.value.status_code == 404
    assert "job not found" in excinfo.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_cancel_batch_sends_through_the_shared_client_when_none_is_injected(
    is_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.llms.mistral.batches.transformation import MistralBatchesConfig

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    cancel_route: Final = respx_mock.post("https://api.mistral.ai/v1/batch/jobs/job-1/cancel").mock(
        return_value=httpx.Response(200, json=_mistral_job("job-1", "CANCELLATION_REQUESTED"))
    )
    cancelled = await _maybe_await(
        BaseLLMHTTPHandler().cancel_batch(
            batch_id="job-1",
            litellm_params={"api_key": "sk-test"},
            provider_config=MistralBatchesConfig(),
            logging_obj=_mistral_batch_logging_obj("batch_cancel"),
            headers={},
            _is_async=is_async,
        )
    )

    assert cancelled.status == "cancelling"
    assert cancel_route.call_count == 1


@pytest.mark.asyncio
async def test_async_anthropic_messages_handler_carries_deployment_vertex_location_for_pricing(monkeypatch):
    """
    The proxy pre-creates the logging object before the router picks a deployment, so the
    native /v1/messages path must copy the deployment's vertex_location into the logging
    params it updates; otherwise cost resolution falls back to the environment and every
    call on this surface prices with the regional uplift (#34393).
    """
    import contextlib
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import (
        Logging,
        resolve_vertex_location_for_cost,
    )

    monkeypatch.setenv("VERTEXAI_LOCATION", "us-east5")
    monkeypatch.setattr(litellm, "vertex_location", None)

    handler = BaseLLMHTTPHandler()

    async def logging_obj_after_handler(generic_params):
        logging_obj = Logging(
            model="vertex_ai/claude-haiku-4-5@20251001",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="anthropic_messages",
            start_time=datetime.now(),
            litellm_call_id="vertex-messages-location",
            function_id="f",
        )
        logging_obj.update_environment_variables(
            model="vertex_ai/claude-haiku-4-5@20251001",
            user="",
            optional_params={},
            litellm_params={"api_base": ""},
            custom_llm_provider="vertex_ai",
        )
        mock_config = Mock()
        mock_config.avalidate_anthropic_messages_environment = AsyncMock(
            return_value=({"authorization": "Bearer t"}, "https://us-east5-aiplatform.googleapis.com")
        )
        mock_config.transform_anthropic_messages_request = Mock(
            return_value={"model": "claude-haiku-4-5@20251001", "messages": []}
        )
        with contextlib.suppress(Exception):
            await handler.async_anthropic_messages_handler(
                model="claude-haiku-4-5@20251001",
                messages=[{"role": "user", "content": "hi"}],
                anthropic_messages_provider_config=mock_config,
                anthropic_messages_optional_request_params={"max_tokens": 10},
                custom_llm_provider="vertex_ai",
                litellm_params=generic_params,
                logging_obj=logging_obj,
                client=AsyncMock(),
                kwargs={},
            )
        return logging_obj

    global_deployment = await logging_obj_after_handler(GenericLiteLLMParams(vertex_location="global"))
    assert global_deployment.litellm_params["vertex_location"] == "global"
    assert (
        resolve_vertex_location_for_cost(
            custom_llm_provider="vertex_ai",
            litellm_params=global_deployment.litellm_params,
            optional_params=global_deployment.optional_params,
            model="claude-haiku-4-5@20251001",
        )
        == "global"
    )

    unconfigured_deployment = await logging_obj_after_handler(GenericLiteLLMParams())
    assert "vertex_location" not in unconfigured_deployment.litellm_params


_GENERIC_STREAM_SSE = (
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
    b'"model":"test-model","choices":[{"index":0,"delta":{"content":"hi"},'
    b'"finish_reason":null}]}\n\n'
    b"data: [DONE]\n\n"
)


def _generic_stream_upstream_response() -> httpx.Response:
    return httpx.Response(
        200,
        headers={
            "x-request-id": "generic-req-123",
            "x-ratelimit-remaining-requests": "42",
        },
        content=_GENERIC_STREAM_SSE,
        request=httpx.Request("POST", "https://fake-vllm.test/v1/chat/completions"),
    )


def test_generic_http_handler_sync_streaming_forwards_provider_response_headers():
    """
    Regression test for the generic BaseLLMHTTPHandler streaming path used by
    ~30 providers (deepseek, groq, hosted_vllm, databricks, openrouter, ...).

    The sync `completion()` streaming branch builds the CustomStreamWrapper from
    `make_sync_call`, which returns the upstream response headers alongside the
    stream. Those headers must reach the caller as `llm_provider-*` entries in
    `_hidden_params["additional_headers"]`, which is what the proxy merges into
    the client-facing response headers.
    """
    mock_client = Mock(spec=HTTPHandler)
    mock_client.post = Mock(return_value=_generic_stream_upstream_response())

    response = litellm.completion(
        model="hosted_vllm/test-model",
        messages=[{"role": "user", "content": "Hello"}],
        api_base="https://fake-vllm.test/v1",
        api_key="sk-test",
        stream=True,
        client=mock_client,
    )

    additional_headers = response._hidden_params["additional_headers"]
    assert additional_headers["llm_provider-x-request-id"] == "generic-req-123"
    assert additional_headers["llm_provider-x-ratelimit-remaining-requests"] == "42"

    assert "".join([chunk.choices[0].delta.content or "" for chunk in response]) == "hi"


@pytest.mark.asyncio
async def test_generic_http_handler_async_streaming_forwards_provider_response_headers():
    """
    Companion to the sync test above for `acompletion_stream_function`, which
    builds its CustomStreamWrapper from `make_async_call_stream_helper`.
    """
    mock_client = AsyncMock(spec=AsyncHTTPHandler)
    mock_client.post = AsyncMock(return_value=_generic_stream_upstream_response())

    response = await litellm.acompletion(
        model="hosted_vllm/test-model",
        messages=[{"role": "user", "content": "Hello"}],
        api_base="https://fake-vllm.test/v1",
        api_key="sk-test",
        stream=True,
        client=mock_client,
    )

    additional_headers = response._hidden_params["additional_headers"]
    assert additional_headers["llm_provider-x-request-id"] == "generic-req-123"
    assert additional_headers["llm_provider-x-ratelimit-remaining-requests"] == "42"

    collected = [chunk async for chunk in response]
    assert "".join([chunk.choices[0].delta.content or "" for chunk in collected]) == "hi"


@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure", "hosted_vllm", None])
def test_the_rust_responses_websocket_stays_on_python_with_the_switch_on(custom_llm_provider, monkeypatch):
    from litellm.rust_bridge import configuration

    configuration.reset_rust_configuration()
    monkeypatch.setenv("LITELLM_RUST", "1")
    assert _rust_responses_websocket_enabled(custom_llm_provider) is False


def test_a_plain_callback_does_not_advertise_a_pre_call_deployment_hook(monkeypatch):
    from litellm.integrations.custom_logger import CustomLogger

    class _PlainLogger(CustomLogger):
        pass

    logging_obj = Mock()
    logging_obj.dynamic_success_callbacks = []

    monkeypatch.setattr(litellm, "callbacks", [])
    assert _has_pre_call_deployment_hook(logging_obj) is False

    monkeypatch.setattr(litellm, "callbacks", [_PlainLogger()])
    assert _has_pre_call_deployment_hook(logging_obj) is False


def test_a_callback_that_overrides_the_deployment_hook_is_detected(monkeypatch):
    from litellm.integrations.custom_logger import CustomLogger

    class _DeploymentHookLogger(CustomLogger):
        async def async_pre_call_deployment_hook(self, kwargs, call_type):
            return None

    class _InheritsTheHook(_DeploymentHookLogger):
        pass

    logging_obj = Mock()
    logging_obj.dynamic_success_callbacks = []

    monkeypatch.setattr(litellm, "callbacks", [_DeploymentHookLogger()])
    assert _has_pre_call_deployment_hook(logging_obj) is True

    monkeypatch.setattr(litellm, "callbacks", [_InheritsTheHook()])
    assert _has_pre_call_deployment_hook(logging_obj) is True

    monkeypatch.setattr(litellm, "callbacks", [])
    logging_obj.dynamic_success_callbacks = [_DeploymentHookLogger()]
    assert _has_pre_call_deployment_hook(logging_obj) is True


@pytest.mark.parametrize(
    "collect, frame_check",
    [
        (_collect_ws_project_quota_callbacks, "enforce_project_io_token_quota_for_frame"),
        (_collect_ws_token_limit_callbacks, "enforce_token_limits_for_frame"),
    ],
    ids=["project-quota", "token-limits"],
)
def test_only_callbacks_that_can_check_a_frame_are_collected_for_ws_turns(monkeypatch, collect, frame_check):
    from litellm.integrations.custom_logger import CustomLogger

    async def check_frame(self, *args, **kwargs):
        return None

    plain: Final = CustomLogger()
    checker: Final = type("_FrameChecker", (CustomLogger,), {frame_check: check_frame})()
    decoy: Final = type("_NotCallableAttribute", (), {frame_check: "not a method"})()

    monkeypatch.setattr(litellm, "callbacks", [plain, decoy])
    assert collect() == ()

    monkeypatch.setattr(litellm, "callbacks", [plain, checker, decoy])
    assert collect() == (checker,)


@pytest.mark.asyncio
async def test_async_rerank_records_llm_api_duration():
    """arerank must feed the httpx timing into the logging obj, so the proxy can emit
    x-litellm-overhead-duration-ms / x-litellm-timing-* on /rerank."""

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "rerank-1",
                "results": [{"index": 0, "relevance_score": 0.9}],
                "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": 1}},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.arerank(
        model="cohere/rerank-v3.5",
        query="what is the capital of france",
        documents=["paris", "berlin"],
        top_n=1,
        api_key="fake-key",
        client=client,
    )

    assert response._hidden_params["litellm_overhead_time_ms"] is not None
    assert response._hidden_params["_response_ms"] >= response._hidden_params["litellm_overhead_time_ms"]


class _JSONBodyVideoConfig(OpenAIVideoConfig):
    def use_multipart_form_data(self) -> bool:
        return False


def _video_create_call_kwargs(config, **optional_params):
    return {
        "model": "sora-2",
        "prompt": "a cat surfing",
        "video_generation_provider_config": config,
        "video_generation_optional_request_params": {"seconds": "4", **optional_params},
        "custom_llm_provider": "openai",
        "litellm_params": GenericLiteLLMParams(api_key="sk-test", api_base="https://video.example/v1"),
        "logging_obj": Mock(),
        "timeout": 10.0,
    }


def _capture_video_create_request(captured):
    def respond(request):
        captured["content_type"] = request.headers.get("content-type")
        captured["body"] = request.content
        return httpx.Response(
            200,
            json={
                "id": "video_123",
                "object": "video",
                "status": "queued",
                "created_at": 1712697600,
                "model": "sora-2",
            },
        )

    return respond


def _multipart_text_fields(content_type: str, body: bytes) -> dict:
    boundary = content_type.split("boundary=")[1].encode()
    return {
        part.split(b'name="')[1].split(b'"')[0].decode(): part.partition(b"\r\n\r\n")[2].rstrip(b"\r\n-").decode()
        for part in body.split(b"--" + boundary)
        if b'name="' in part and b"filename=" not in part
    }


def test_video_generation_without_file_sends_multipart_form_data():
    """Regression for #36493: the OpenAI SDK always sends /videos requests as
    multipart/form-data, so OpenAI-compatible backends (SGLang Diffusion,
    vLLM-Omni) reject the JSON body LiteLLM used to send when no
    input_reference file was attached."""
    captured = {}
    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_capture_video_create_request(captured))))

    result = BaseLLMHTTPHandler().video_generation_handler(
        client=client, **_video_create_call_kwargs(OpenAIVideoConfig())
    )

    assert captured["content_type"].startswith("multipart/form-data")
    assert _multipart_text_fields(captured["content_type"], captured["body"]) == {
        "model": "sora-2",
        "prompt": "a cat surfing",
        "seconds": "4",
    }
    assert result.status == "queued"


@pytest.mark.asyncio
async def test_async_video_generation_without_file_sends_multipart_form_data():
    captured = {}
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_capture_video_create_request(captured)))

    result = await BaseLLMHTTPHandler().async_video_generation_handler(
        client=client, **_video_create_call_kwargs(OpenAIVideoConfig())
    )

    assert captured["content_type"].startswith("multipart/form-data")
    assert _multipart_text_fields(captured["content_type"], captured["body"]) == {
        "model": "sora-2",
        "prompt": "a cat surfing",
        "seconds": "4",
    }
    assert result.status == "queued"


def test_azure_video_generation_without_file_sends_multipart_form_data():
    """AzureVideoConfig subclasses OpenAIVideoConfig, so it inherits the
    file-less multipart behavior. Azure's /openai/v1/videos surface is
    OpenAI-SDK-compatible (the SDK sends multipart there too), so this is
    intentional; lock it so the inherited flip can't silently regress to JSON."""
    assert AzureVideoConfig().use_multipart_form_data() is True

    captured = {}
    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_capture_video_create_request(captured))))

    result = BaseLLMHTTPHandler().video_generation_handler(
        client=client, **_video_create_call_kwargs(AzureVideoConfig())
    )

    assert captured["content_type"].startswith("multipart/form-data")
    assert _multipart_text_fields(captured["content_type"], captured["body"]) == {
        "model": "sora-2",
        "prompt": "a cat surfing",
        "seconds": "4",
    }
    assert result.status == "queued"


def test_video_generation_json_provider_keeps_json_body():
    captured = {}
    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_capture_video_create_request(captured))))

    result = BaseLLMHTTPHandler().video_generation_handler(
        client=client, **_video_create_call_kwargs(_JSONBodyVideoConfig())
    )

    assert captured["content_type"] == "application/json"
    assert json.loads(captured["body"]) == {"model": "sora-2", "prompt": "a cat surfing", "seconds": "4"}
    assert result.status == "queued"


def test_video_generation_with_input_reference_keeps_file_multipart():
    captured = {}
    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_capture_video_create_request(captured))))

    result = BaseLLMHTTPHandler().video_generation_handler(
        client=client,
        **_video_create_call_kwargs(OpenAIVideoConfig(), input_reference=b"\x89PNG\r\n\x1a\nfakepng"),
    )

    assert captured["content_type"].startswith("multipart/form-data")
    assert b'name="input_reference"' in captured["body"]
    assert b'filename="input_reference.png"' in captured["body"]
    assert _multipart_text_fields(captured["content_type"], captured["body"]) == {
        "model": "sora-2",
        "prompt": "a cat surfing",
        "seconds": "4",
    }
    assert result.status == "queued"


AZURE_AI_BASE = "https://myfoundry.services.ai.azure.com"
AZURE_AI_CHAT_COMPLETIONS_URL = f"{AZURE_AI_BASE}/models/chat/completions"


def _a_tool_with_an_unsupported_field() -> dict:
    return {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
        "strict": True,
    }


A_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "grok-3",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "sent"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

TOOL_LEVEL_REJECTION = "Extra inputs are not permitted: tools[0].strict"
UNRELATED_REJECTION = "Extra inputs are not permitted: temperature"
A_REJECTION_THE_PROVIDER_CANNOT_FIX = "The model is not available in this region"


class _RecordedAzureAI:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = responses
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return self._responses[min(len(self.bodies) - 1, len(self._responses) - 1)]


@pytest.fixture
def httpx_transport(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def _rejection(message: str) -> httpx.Response:
    return httpx.Response(422, json={"error": {"message": message}})


def _call_azure_ai(recorder: _RecordedAzureAI, **overrides):
    import respx

    with respx.mock(assert_all_called=True) as router:
        router.post(AZURE_AI_CHAT_COMPLETIONS_URL).mock(side_effect=recorder)
        return litellm.completion(
            model="azure_ai/grok-3",
            messages=[{"role": "user", "content": "hi"}],
            tools=[_a_tool_with_an_unsupported_field()],
            api_base=AZURE_AI_BASE,
            api_key="fake-key",
            **overrides,
        )


def test_a_tool_field_the_provider_rejects_is_dropped_and_the_call_retried():
    recorder = _RecordedAzureAI([_rejection(TOOL_LEVEL_REJECTION), httpx.Response(200, json=A_COMPLETION)])

    response = _call_azure_ai(recorder)

    assert len(recorder.bodies) == 2
    assert recorder.bodies[0]["tools"][0]["strict"] is True
    assert "strict" not in recorder.bodies[1]["tools"][0]
    assert response.choices[0].message.content == "sent"


def test_the_retry_changes_only_the_field_the_provider_named():
    recorder = _RecordedAzureAI([_rejection(TOOL_LEVEL_REJECTION), httpx.Response(200, json=A_COMPLETION)])

    _call_azure_ai(recorder)

    first, second = recorder.bodies
    assert second["messages"] == first["messages"]
    assert second["model"] == first["model"]
    assert second["tools"][0]["function"] == first["tools"][0]["function"]


def test_a_provider_that_keeps_rejecting_is_not_retried_forever():
    recorder = _RecordedAzureAI([_rejection(TOOL_LEVEL_REJECTION)])

    with pytest.raises(litellm.BadRequestError) as raised:
        _call_azure_ai(recorder)

    assert len(recorder.bodies) == 2
    assert raised.value.status_code == 422


def test_a_rejection_the_provider_cannot_fix_is_not_retried_at_all():
    recorder = _RecordedAzureAI([_rejection(A_REJECTION_THE_PROVIDER_CANNOT_FIX)])

    with pytest.raises(litellm.BadRequestError):
        _call_azure_ai(recorder)

    assert len(recorder.bodies) == 1


def test_an_extra_input_outside_a_tool_is_not_retried_unless_dropping_params_was_asked_for():
    recorder = _RecordedAzureAI([_rejection(UNRELATED_REJECTION)])

    with pytest.raises(litellm.BadRequestError):
        _call_azure_ai(recorder)

    assert len(recorder.bodies) == 1


def test_an_extra_input_outside_a_tool_is_retried_when_dropping_params_was_asked_for():
    recorder = _RecordedAzureAI([_rejection(UNRELATED_REJECTION), httpx.Response(200, json=A_COMPLETION)])

    response = _call_azure_ai(recorder, drop_params=True)

    assert len(recorder.bodies) == 2
    assert response.choices[0].message.content == "sent"


@pytest.mark.asyncio
async def test_a_tool_field_the_provider_rejects_is_dropped_and_retried_on_the_async_path(
    httpx_transport,
):
    import respx

    recorder = _RecordedAzureAI([_rejection(TOOL_LEVEL_REJECTION), httpx.Response(200, json=A_COMPLETION)])

    with respx.mock(assert_all_called=True) as router:
        router.post(AZURE_AI_CHAT_COMPLETIONS_URL).mock(side_effect=recorder)
        response = await litellm.acompletion(
            model="azure_ai/grok-3",
            messages=[{"role": "user", "content": "hi"}],
            tools=[_a_tool_with_an_unsupported_field()],
            api_base=AZURE_AI_BASE,
            api_key="fake-key",
        )

    assert len(recorder.bodies) == 2
    assert recorder.bodies[0]["tools"][0]["strict"] is True
    assert "strict" not in recorder.bodies[1]["tools"][0]
    assert response.choices[0].message.content == "sent"


@pytest.mark.asyncio
async def test_a_provider_that_keeps_rejecting_is_not_retried_forever_on_the_async_path(
    httpx_transport,
):
    import respx

    recorder = _RecordedAzureAI([_rejection(TOOL_LEVEL_REJECTION)])

    with respx.mock(assert_all_called=True) as router:
        router.post(AZURE_AI_CHAT_COMPLETIONS_URL).mock(side_effect=recorder)
        with pytest.raises(litellm.BadRequestError):
            await litellm.acompletion(
                model="azure_ai/grok-3",
                messages=[{"role": "user", "content": "hi"}],
                tools=[_a_tool_with_an_unsupported_field()],
                api_base=AZURE_AI_BASE,
                api_key="fake-key",
            )

    assert len(recorder.bodies) == 2


def _async_client_returning(response: Mock) -> AsyncMock:
    client = AsyncMock(spec=AsyncHTTPHandler)
    client.post.return_value = response
    return client


@pytest.mark.asyncio
async def test_create_file_async_awaits_the_provider_credential_hook_instead_of_blocking():
    provider_config = Mock(spec=BaseFilesConfig)
    provider_config.validate_environment.side_effect = AssertionError("sync validate_environment ran on the event loop")
    provider_config.avalidate_environment = AsyncMock(return_value={"x-api-key": "federated"})
    provider_config.get_complete_file_url.return_value = "https://files.example/v1/files"
    provider_config.transform_create_file_request.return_value = {"file": ("batch.jsonl", b"{}", "application/jsonl")}
    file_object = object()
    provider_config.transform_create_file_response.return_value = file_object
    client = _async_client_returning(Mock(spec=httpx.Response))

    result = await BaseLLMHTTPHandler().create_file(
        create_file_data={"file": b"{}", "purpose": "batch"},
        litellm_params={},
        provider_config=provider_config,
        headers={},
        api_base=None,
        api_key=None,
        logging_obj=Mock(),
        _is_async=True,
        client=client,
    )

    assert result is file_object
    provider_config.validate_environment.assert_not_called()
    provider_config.avalidate_environment.assert_awaited_once()
    assert client.post.call_args.kwargs["headers"] == {"x-api-key": "federated"}
    assert client.post.call_args.kwargs["url"] == "https://files.example/v1/files"


def test_create_file_sync_sends_a_presigned_upload_with_its_own_method_url_headers_and_body():
    provider_config = Mock(spec=BaseFilesConfig)
    provider_config.validate_environment.return_value = {"x-api-key": "unused-for-presigned"}
    provider_config.get_complete_file_url.return_value = "https://files.example/v1/files"
    provider_config.transform_create_file_request.return_value = {
        "method": "PUT",
        "url": "https://bucket.s3.example/batch.jsonl",
        "headers": {"Authorization": "AWS4-HMAC-SHA256 signed"},
        "data": b'{"recordId": "req-1"}',
    }
    file_object = object()
    provider_config.transform_create_file_response.return_value = file_object
    upload_response = Mock(spec=httpx.Response)
    client = Mock(spec=HTTPHandler)
    client.put.return_value = upload_response

    result = BaseLLMHTTPHandler().create_file(
        create_file_data={"file": b"{}", "purpose": "batch"},
        litellm_params={},
        provider_config=provider_config,
        headers={},
        api_base=None,
        api_key=None,
        logging_obj=Mock(),
        client=client,
        timeout=30,
    )

    assert result is file_object
    client.post.assert_not_called()
    client.put.assert_called_once_with(
        url="https://bucket.s3.example/batch.jsonl",
        headers={"Authorization": "AWS4-HMAC-SHA256 signed"},
        data=b'{"recordId": "req-1"}',
        timeout=30,
    )
    assert provider_config.transform_create_file_response.call_args.kwargs["raw_response"] is upload_response


@pytest.mark.asyncio
async def test_create_batch_async_validates_credentials_off_the_event_loop():
    provider_config = Mock(spec=BaseBatchesConfig)
    provider_config.validate_environment.side_effect = lambda **_: {"x-validated-on": str(threading.get_ident())}
    provider_config.get_complete_batch_url.return_value = "https://batches.example/v1/messages/batches"
    provider_config.transform_create_batch_request.return_value = {"requests": []}
    batch = object()
    provider_config.transform_create_batch_response.return_value = batch
    client = _async_client_returning(Mock(spec=httpx.Response))

    result = await BaseLLMHTTPHandler().create_batch(
        create_batch_data={"input_file_id": "file_1", "endpoint": "/v1/chat/completions", "completion_window": "24h"},
        litellm_params={},
        provider_config=provider_config,
        headers={},
        api_base=None,
        api_key=None,
        logging_obj=Mock(),
        _is_async=True,
        client=client,
        model="claude-sonnet-4-5",
    )

    assert result is batch
    validated_on = client.post.call_args.kwargs["headers"]["x-validated-on"]
    assert validated_on != str(threading.get_ident())
    assert client.post.call_args.kwargs["url"] == "https://batches.example/v1/messages/batches"


@pytest.mark.asyncio
async def test_create_file_says_which_setting_is_missing_when_the_provider_resolves_no_url():
    """A provider that cannot work out where its files endpoint lives returns no URL, which used to
    be posted as-is: the caller saw an httpx error about an invalid URL and no mention of api_base."""
    provider_config = Mock(spec=BaseFilesConfig)
    provider_config.avalidate_environment = AsyncMock(return_value={})
    provider_config.get_complete_file_url.return_value = None
    client = _async_client_returning(Mock(spec=httpx.Response))

    with pytest.raises(ValueError, match="api_base is required for create_file"):
        await BaseLLMHTTPHandler().create_file(
            create_file_data={"file": b"{}", "purpose": "batch"},
            litellm_params={},
            provider_config=provider_config,
            headers={},
            api_base=None,
            api_key=None,
            logging_obj=Mock(),
            _is_async=True,
            client=client,
        )

    client.post.assert_not_called()
    provider_config.transform_create_file_request.assert_not_called()


@pytest.mark.asyncio
async def test_create_batch_says_which_setting_is_missing_when_the_provider_resolves_no_url():
    """Same on the batches path, which resolves its URL the same way."""
    provider_config = Mock(spec=BaseBatchesConfig)
    provider_config.validate_environment.return_value = {}
    provider_config.get_complete_batch_url.return_value = None
    client = _async_client_returning(Mock(spec=httpx.Response))

    with pytest.raises(ValueError, match="api_base is required for create_batch"):
        await BaseLLMHTTPHandler().create_batch(
            create_batch_data={
                "input_file_id": "file_1",
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            },
            litellm_params={},
            provider_config=provider_config,
            headers={},
            api_base=None,
            api_key=None,
            logging_obj=Mock(),
            _is_async=True,
            client=client,
            model="claude-sonnet-4-5",
        )

    client.post.assert_not_called()
    provider_config.transform_create_batch_request.assert_not_called()


CONTAINER_NOT_FOUND_BODY = {
    "error": {
        "message": "Container with id 'cntr_gone' not found.",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }
}

INVALID_API_KEY_BODY = {
    "error": {
        "message": "Incorrect API key provided: sk-proj-***. You can find your API key at https://platform.openai.com/account/api-keys.",
        "type": "invalid_request_error",
        "param": None,
        "code": "invalid_api_key",
    },
    "status": 401,
}

CONTAINER_LIST_BODY = {
    "object": "list",
    "data": [{"id": "cntr_a", "object": "container", "created_at": 1, "status": "running", "name": "a"}],
    "first_id": "cntr_a",
    "last_id": "cntr_a",
    "has_more": True,
}


def _container_sync_client(response: httpx.Response) -> HTTPHandler:
    client = HTTPHandler()
    client.client = httpx.Client(transport=httpx.MockTransport(lambda _request: response))
    return client


def _container_async_client(response: httpx.Response) -> AsyncHTTPHandler:
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: response))
    return client


def test_container_retrieve_handler_raises_upstream_error_status_and_message():
    from litellm.llms.openai.containers.transformation import OpenAIContainerConfig

    with pytest.raises(BaseLLMException) as exc_info:
        BaseLLMHTTPHandler().container_retrieve_handler(
            container_id="cntr_gone",
            container_provider_config=OpenAIContainerConfig(),
            litellm_params=GenericLiteLLMParams(api_key="sk-test"),
            logging_obj=Mock(),
            client=_container_sync_client(httpx.Response(404, json=CONTAINER_NOT_FOUND_BODY)),
        )

    assert exc_info.value.status_code == 404
    assert exc_info.value.message == "Container with id 'cntr_gone' not found."


@pytest.mark.asyncio
async def test_async_container_list_handler_raises_upstream_error_status_and_message():
    from litellm.llms.openai.containers.transformation import OpenAIContainerConfig

    with pytest.raises(BaseLLMException) as exc_info:
        await BaseLLMHTTPHandler().async_container_list_handler(
            container_provider_config=OpenAIContainerConfig(),
            litellm_params=GenericLiteLLMParams(api_key="sk-rejected"),
            logging_obj=Mock(),
            client=_container_async_client(httpx.Response(401, json=INVALID_API_KEY_BODY)),
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.message == INVALID_API_KEY_BODY["error"]["message"]


@pytest.mark.asyncio
async def test_async_container_list_handler_transforms_success_response():
    from litellm.llms.openai.containers.transformation import OpenAIContainerConfig

    response = await BaseLLMHTTPHandler().async_container_list_handler(
        container_provider_config=OpenAIContainerConfig(),
        litellm_params=GenericLiteLLMParams(api_key="sk-test"),
        logging_obj=Mock(),
        limit=1,
        client=_container_async_client(httpx.Response(200, json=CONTAINER_LIST_BODY)),
    )

    assert [container.id for container in response.data] == ["cntr_a"]
    assert response.has_more is True


class _TransformRecordingConfig(BaseConfig):
    def __init__(self, transform_async: bool):
        self.transform_async = transform_async
        self.transform_calls = []
        self.sign_threads = []

    @property
    def uses_async_transform_request(self) -> bool:
        return self.transform_async

    def get_supported_openai_params(self, model):
        return []

    def map_openai_params(self, non_default_params, optional_params, model, drop_params):
        return optional_params

    def validate_environment(
        self, headers, model, messages, optional_params, litellm_params, api_key=None, api_base=None
    ):
        return {}

    def transform_request(self, model, messages, optional_params, litellm_params, headers):
        self.transform_calls.append("sync")
        return {"transformed_by": "sync"}

    async def async_transform_request(self, model, messages, optional_params, litellm_params, headers):
        self.transform_calls.append("async")
        return {"transformed_by": "async"}

    def sign_request(
        self, headers, optional_params, request_data, api_base, api_key=None, model=None, stream=None, fake_stream=None
    ):
        self.sign_threads.append(threading.current_thread())
        return headers, None

    def transform_response(
        self,
        model,
        raw_response,
        model_response,
        logging_obj,
        request_data,
        messages,
        optional_params,
        litellm_params,
        encoding,
        api_key=None,
        json_mode=None,
    ):
        model_response.choices[0].message.content = raw_response.json()["transformed_by"]
        return model_response

    def get_error_class(self, error_message, status_code, headers):
        return BaseLLMException(status_code=status_code, message=error_message, headers=headers)

    def get_model_response_iterator(self, streaming_response, sync_stream, json_mode=False):
        return litellm.OpenAIGPTConfig().get_model_response_iterator(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode
        )


def _start_async_completion(config, logging_obj=None):
    captured = {}

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=captured["body"])

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    pending = BaseLLMHTTPHandler().completion(
        model="stub-model",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://llm.example/v1/chat",
        custom_llm_provider="openai",
        model_response=ModelResponse(),
        encoding=None,
        logging_obj=logging_obj
        if logging_obj is not None
        else Mock(dynamic_success_callbacks=None, model_call_details={}),
        optional_params={},
        timeout=10.0,
        litellm_params={},
        acompletion=True,
        client=client,
        provider_config=config,
    )
    return pending, captured


async def test_completion_awaits_async_transform_request_when_config_opts_in():
    config = _TransformRecordingConfig(transform_async=True)

    pending, captured = _start_async_completion(config)
    assert config.transform_calls == []

    response = await pending

    assert config.transform_calls == ["async"]
    assert captured["body"] == {"transformed_by": "async"}
    assert response.choices[0].message.content == "async"


async def test_completion_signs_and_logs_off_the_event_loop_after_the_async_transform():
    config = _TransformRecordingConfig(transform_async=True)
    loop_thread = threading.current_thread()
    pre_call_threads = []
    logging_obj = Mock(dynamic_success_callbacks=None, model_call_details={})
    logging_obj.pre_call.side_effect = lambda **kwargs: pre_call_threads.append(threading.current_thread())

    pending, captured = _start_async_completion(config, logging_obj)
    response = await pending

    assert response.choices[0].message.content == "async"
    assert captured["body"] == {"transformed_by": "async"}
    assert config.sign_threads and all(thread is not loop_thread for thread in config.sign_threads)
    assert pre_call_threads and all(thread is not loop_thread for thread in pre_call_threads)
    assert not any(thread.name.startswith("aws-signing") for thread in config.sign_threads + pre_call_threads)


class _AWSTransformRecordingConfig(SignsRequestsWithAWS, _TransformRecordingConfig):
    pass


async def test_completion_signs_aws_configs_on_the_aws_signing_pool_after_the_async_transform():
    config = _AWSTransformRecordingConfig(transform_async=True)
    pre_call_threads = []
    logging_obj = Mock(dynamic_success_callbacks=None, model_call_details={})
    logging_obj.pre_call.side_effect = lambda **kwargs: pre_call_threads.append(threading.current_thread())

    pending, captured = _start_async_completion(config, logging_obj)
    response = await pending

    assert response.choices[0].message.content == "async"
    assert captured["body"] == {"transformed_by": "async"}
    assert config.sign_threads and all(thread.name.startswith("aws-signing") for thread in config.sign_threads)
    assert pre_call_threads and all(thread.name.startswith("aws-signing") for thread in pre_call_threads)


async def test_completion_keeps_sync_transform_request_before_returning_by_default():
    config = _TransformRecordingConfig(transform_async=False)

    pending, captured = _start_async_completion(config)
    assert config.transform_calls == ["sync"]

    response = await pending

    assert config.transform_calls == ["sync"]
    assert captured["body"] == {"transformed_by": "sync"}
    assert response.choices[0].message.content == "sync"


def _sse_echoing_transformed_by(request):
    transformed_by = json.loads(request.content)["transformed_by"]
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "stub-model",
        "choices": [{"index": 0, "delta": {"content": transformed_by}, "finish_reason": None}],
    }
    return httpx.Response(
        200,
        content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
        headers={"content-type": "text/event-stream"},
        request=request,
    )


def _streaming_logging_obj():
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="stub-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="async-transform-stream",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model="stub-model", user="", optional_params={}, litellm_params={}, custom_llm_provider="openai"
    )
    return logging_obj


async def test_completion_streams_after_the_async_transform_request():
    config = _TransformRecordingConfig(transform_async=True)
    loop_thread = threading.current_thread()
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_sse_echoing_transformed_by))

    stream = await BaseLLMHTTPHandler().completion(
        model="stub-model",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://llm.example/v1/chat",
        custom_llm_provider="openai",
        model_response=ModelResponse(),
        encoding=None,
        logging_obj=_streaming_logging_obj(),
        optional_params={},
        timeout=10.0,
        litellm_params={},
        acompletion=True,
        stream=True,
        client=client,
        provider_config=config,
    )
    collected = [chunk async for chunk in stream]

    assert config.transform_calls == ["async"]
    assert config.sign_threads and all(thread is not loop_thread for thread in config.sign_threads)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in collected) == "async"


class _IteratorRecordingConfig(_TransformRecordingConfig):
    def __init__(self):
        super().__init__(transform_async=False)
        self.iterator_requests = []

    def get_model_response_iterator(self, streaming_response, sync_stream, json_mode=False):
        self.iterator_requests.append({"sync_stream": sync_stream, "json_mode": json_mode})
        return super().get_model_response_iterator(streaming_response, sync_stream, json_mode)


def _json_mode_stream(config, **transport):
    return BaseLLMHTTPHandler().completion(
        model="stub-model",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://llm.example/v1/chat",
        custom_llm_provider="openai",
        model_response=ModelResponse(),
        encoding=None,
        logging_obj=_streaming_logging_obj(),
        optional_params={"json_mode": True},
        timeout=10.0,
        litellm_params={},
        stream=True,
        provider_config=config,
        **transport,
    )


def _streamed_text(chunks):
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)


async def test_json_mode_stream_reaches_the_iterator_of_a_config_without_a_request_hook_only_when_sync():
    config = _IteratorRecordingConfig()
    sync_client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_sse_echoing_transformed_by)))
    async_client = AsyncHTTPHandler()
    async_client.client = httpx.AsyncClient(transport=httpx.MockTransport(_sse_echoing_transformed_by))

    sync_chunks = list(_json_mode_stream(config, acompletion=False, client=sync_client))
    async_chunks = [chunk async for chunk in await _json_mode_stream(config, acompletion=True, client=async_client)]

    assert (_streamed_text(sync_chunks), _streamed_text(async_chunks)) == ("sync", "sync")
    assert config.iterator_requests == [
        {"sync_stream": True, "json_mode": True},
        {"sync_stream": False, "json_mode": False},
    ]


class _PlainStreamRouteConfig(_TransformRecordingConfig):
    def __init__(self):
        super().__init__(transform_async=False)

    def get_complete_url(self, api_base, api_key, model, optional_params, litellm_params, stream=None):
        return f"{api_base}/{'stream' if stream else 'answer'}"


class _StreamRouteConfig(_PlainStreamRouteConfig):
    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True


def _answers_only_the_non_streaming_route(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/answer"):
        return httpx.Response(200, json=json.loads(request.content))
    return httpx.Response(403, json={"message": "not authorized to stream"})


def _fake_streamed_completion(
    acompletion: bool,
    client: HTTPHandler | AsyncHTTPHandler,
    fake_stream: object = True,
    provider_config: BaseConfig | None = None,
):
    return BaseLLMHTTPHandler().completion(
        model="stub-model",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://llm.example/v1/chat",
        custom_llm_provider="openai",
        model_response=ModelResponse(),
        encoding=None,
        logging_obj=_streaming_logging_obj(),
        optional_params={"fake_stream": fake_stream},
        timeout=10.0,
        litellm_params={},
        acompletion=acompletion,
        stream=True,
        client=client,
        provider_config=provider_config or _StreamRouteConfig(),
    )


async def test_a_fake_streamed_completion_is_sent_to_the_non_streaming_route():
    sync_client: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(_answers_only_the_non_streaming_route))
    )
    async_client: Final = AsyncHTTPHandler()
    async_client.client = httpx.AsyncClient(transport=httpx.MockTransport(_answers_only_the_non_streaming_route))

    sync_chunks: Final = list(_fake_streamed_completion(acompletion=False, client=sync_client))
    async_chunks: Final = [
        chunk async for chunk in await _fake_streamed_completion(acompletion=True, client=async_client)
    ]

    assert (_streamed_text(sync_chunks), _streamed_text(async_chunks)) == ("sync", "sync")


def _answers_only_the_streaming_route(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/stream"):
        return _sse_echoing_transformed_by(request)
    return httpx.Response(403, json={"message": "only streaming is allowed"})


@pytest.mark.parametrize("fake_stream", ["true", 1], ids=["string", "int"])
async def test_a_fake_stream_value_other_than_true_still_streams_from_the_streaming_route(fake_stream: object):
    sync_client: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(_answers_only_the_streaming_route))
    )
    async_client: Final = AsyncHTTPHandler()
    async_client.client = httpx.AsyncClient(transport=httpx.MockTransport(_answers_only_the_streaming_route))

    sync_chunks: Final = list(
        _fake_streamed_completion(
            acompletion=False, client=sync_client, fake_stream=fake_stream, provider_config=_PlainStreamRouteConfig()
        )
    )
    async_chunks: Final = [
        chunk
        async for chunk in await _fake_streamed_completion(
            acompletion=True, client=async_client, fake_stream=fake_stream, provider_config=_PlainStreamRouteConfig()
        )
    ]

    assert (_streamed_text(sync_chunks), _streamed_text(async_chunks)) == ("sync", "sync")


class _ImageEditRecordingConfig(BaseImageEditConfig):
    def __init__(self):
        self.transform_calls = []

    def get_supported_openai_params(self, model):
        return []

    def map_openai_params(self, image_edit_optional_params, model, drop_params):
        return dict(image_edit_optional_params)

    def validate_environment(self, headers, model, api_key=None, litellm_params=None, api_base=None):
        return {}

    def get_complete_url(self, model, api_base, litellm_params):
        return "https://images.example/v1/edits"

    def use_multipart_form_data(self):
        return False

    def transform_image_edit_request(
        self, model, prompt, image, image_edit_optional_request_params, litellm_params, headers
    ):
        self.transform_calls.append("sync")
        return {"transformed_by": "sync"}, []

    async def async_transform_image_edit_request(
        self, model, prompt, image, image_edit_optional_request_params, litellm_params, headers
    ):
        self.transform_calls.append("async")
        return {"transformed_by": "async"}, []

    def transform_image_edit_response(self, model, raw_response, logging_obj):
        return ImageResponse(data=[ImageObject(b64_json=raw_response.json()["transformed_by"])])


def _echo_json_transport(captured):
    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=captured["body"])

    return httpx.MockTransport(handle)


async def test_async_image_edit_handler_awaits_the_async_transform():
    config = _ImageEditRecordingConfig()
    captured = {}
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_echo_json_transport(captured))

    response = await BaseLLMHTTPHandler().async_image_edit_handler(
        model="edit-model",
        image=b"raw-image",
        prompt="add a hat",
        image_edit_provider_config=config,
        image_edit_optional_request_params={},
        custom_llm_provider="openai",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=Mock(),
        timeout=10.0,
        client=client,
    )

    assert config.transform_calls == ["async"]
    assert captured["body"] == {"transformed_by": "async"}
    assert response.data[0].b64_json == "async"


def test_image_edit_handler_keeps_the_sync_transform():
    config = _ImageEditRecordingConfig()
    captured = {}
    client = HTTPHandler()
    client.client = httpx.Client(transport=_echo_json_transport(captured))

    response = BaseLLMHTTPHandler().image_edit_handler(
        model="edit-model",
        image=b"raw-image",
        prompt="add a hat",
        image_edit_provider_config=config,
        image_edit_optional_request_params={},
        custom_llm_provider="openai",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=Mock(),
        timeout=10.0,
        client=client,
    )

    assert config.transform_calls == ["sync"]
    assert captured["body"] == {"transformed_by": "sync"}
    assert response.data[0].b64_json == "sync"


class _ScriptedClientWebSocket(_FakeClientWebSocket):
    def __init__(self, messages: list[str], last_event_type: str) -> None:
        super().__init__()
        self._messages: Final = list(messages)
        self._last_event_type: Final = last_event_type
        self._backend_done: Final = asyncio.Event()

    async def receive_text(self) -> str:
        if self._messages:
            return self._messages.pop(0)
        await asyncio.wait_for(self._backend_done.wait(), timeout=5)
        raise RuntimeError("client went away")

    async def send_text(self, payload: str) -> None:
        await super().send_text(payload)
        if json.loads(payload).get("type") == self._last_event_type:
            self._backend_done.set()

    def sent_events(self) -> list[dict[str, object]]:
        return [json.loads(payload) for name, payload in self.events if name == "send_text"]


@pytest.mark.asyncio
async def test_async_realtime_bridges_a_transcription_session_through_the_provider_backend():
    from datetime import timedelta

    import websockets.exceptions  # noqa: F401  # binds the submodule so async_realtime's except clause resolves, as in the proxy process
    from google.cloud.speech_v2.types import (
        RecognitionResponseMetadata,
        SpeechRecognitionAlternative,
        StreamingRecognitionResult,
        StreamingRecognizeResponse,
    )

    from litellm.llms.vertex_ai.audio_transcription.realtime_backend import SpeechStreamingBackend
    from litellm.llms.vertex_ai.audio_transcription.realtime_transformation import VertexChirpRealtimeConfig

    def google_response(transcript: str, is_final: bool, billed: float) -> StreamingRecognizeResponse:
        return StreamingRecognizeResponse(
            results=[
                StreamingRecognitionResult(
                    alternatives=[SpeechRecognitionAlternative(transcript=transcript)], is_final=is_final
                )
            ],
            metadata=RecognitionResponseMetadata(total_billed_duration=timedelta(seconds=billed)),
        )

    class FakeTransport:
        async def close(self) -> None:
            return None

    class FakeSpeechClient:
        transport = FakeTransport()

        def __init__(self) -> None:
            self.requests: Final[list[object]] = []

        async def streaming_recognize(self, requests=None):
            return self._respond(requests)

        async def _respond(self, requests):
            script = [google_response("four score", False, 0.0), google_response("Four score and seven", True, 2.0)]
            async for request in requests:
                self.requests.append(request)
                if request.audio and script:
                    yield script.pop(0)

    speech_client = FakeSpeechClient()

    async def resolve_access_token() -> str:
        return "token"

    provider_config = VertexChirpRealtimeConfig(
        resolve_access_token=resolve_access_token,
        project="proj-1",
        location="us",
        backend_factory=lambda target: SpeechStreamingBackend(
            target, client_factory=lambda target, access_token: speech_client
        ),
    )
    audio = base64.b64encode(b"\x00\x01" * 800).decode()
    client_ws = _ScriptedClientWebSocket(
        [
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": 16000},
                                "transcription": {"model": "chirp_3", "language": "en"},
                                "turn_detection": {"type": "server_vad"},
                            }
                        },
                    },
                }
            ),
            json.dumps({"type": "input_audio_buffer.append", "audio": audio}),
            json.dumps({"type": "input_audio_buffer.append", "audio": audio}),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
        last_event_type="conversation.item.input_audio_transcription.completed",
    )
    logging_obj = Mock()
    logging_obj.litellm_trace_id = "trace_1"
    logging_obj.model_call_details = {}
    logging_obj.dispatch_success_handlers = AsyncMock()
    logging_obj.dispatch_failure_handlers = AsyncMock()
    handler = BaseLLMHTTPHandler()

    with patch.object(
        handler, "_open_realtime_backend_ws", AsyncMock(side_effect=AssertionError("dialed a websocket"))
    ) as dial:
        await handler.async_realtime(
            model="chirp_3",
            websocket=client_ws,
            logging_obj=logging_obj,
            provider_config=provider_config,
            headers={},
            query_params={"model": "chirp_3", "intent": "transcription"},
        )

    dial.assert_not_awaited()
    events = client_ws.sent_events()
    assert [event["type"] for event in events] == [
        "session.created",
        "session.updated",
        "input_audio_buffer.speech_started",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.delta",
        "input_audio_buffer.speech_stopped",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert events[0]["session"]["audio"]["input"]["transcription"] == {"model": "chirp_3"}
    assert events[1]["session"]["audio"]["input"] == {
        "format": {"type": "audio/pcm", "rate": 16000},
        "transcription": {"model": "chirp_3", "language": "en-US"},
        "turn_detection": {"type": "server_vad"},
    }
    assert [event["delta"] for event in events[3:5]] == ["four score", " and seven"]
    assert events[6]["transcript"] == "Four score and seven"
    assert events[6]["usage"] == {"type": "duration", "seconds": 2.0}
    assert speech_client.requests[0].streaming_config.config.model == "chirp_3"
    assert [bytes(request.audio) for request in speech_client.requests[1:]] == [b"\x00\x01" * 800, b"\x00\x01" * 800]


class _FakeSonioxSocket:
    def __init__(self) -> None:
        self.sent: Final[list[str | bytes]] = []
        self._responses: Final[asyncio.Queue[str]] = asyncio.Queue()

    async def __aenter__(self) -> "_FakeSonioxSocket":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        return None

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)
        if message == '{"type":"finalize"}':
            tokens = [{"text": "Hello", "is_final": True}, {"text": "<fin>", "is_final": True}]
            await self._responses.put(json.dumps({"tokens": tokens, "total_audio_proc_ms": 1200}))

    async def recv(self, decode: bool | None = None) -> str:
        return await self._responses.get()

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_async_realtime_bridges_a_soniox_transcription_through_the_wrapped_websocket():
    import websockets.exceptions  # noqa: F401  # binds the submodule so async_realtime's except clause resolves, as in the proxy process

    from litellm.llms.soniox.realtime.transformation import SonioxRealtimeBackend, SonioxRealtimeConfig

    upstream = _FakeSonioxSocket()
    wrapped: list[object] = []
    provider_config = SonioxRealtimeConfig(
        wrap=lambda backend: wrapped.append(backend) or SonioxRealtimeBackend(backend)
    )
    audio = b"\x00\x01" * 800
    client_ws = _ScriptedClientWebSocket(
        [
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": 16000},
                                "transcription": {"model": "stt-rt-v5", "language": "en"},
                                "turn_detection": None,
                            }
                        },
                    },
                }
            ),
            json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()}),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
        last_event_type="conversation.item.input_audio_transcription.completed",
    )
    logging_obj = Mock()
    logging_obj.litellm_trace_id = "trace_1"
    logging_obj.model_call_details = {}
    logging_obj.dispatch_success_handlers = AsyncMock()
    logging_obj.dispatch_failure_handlers = AsyncMock()
    handler = BaseLLMHTTPHandler()

    with patch.object(handler, "_open_realtime_backend_ws", AsyncMock(return_value=upstream)) as dial:
        await handler.async_realtime(
            model="stt-rt-v5",
            websocket=client_ws,
            logging_obj=logging_obj,
            provider_config=provider_config,
            headers={},
            api_key="soniox-key",
            query_params={"model": "stt-rt-v5", "intent": "transcription"},
        )

    assert dial.await_args.args[1:3] == (
        "wss://stt-rt.soniox.com/transcribe-websocket",
        {"Authorization": "Bearer soniox-key"},
    )
    assert wrapped == [upstream]
    assert json.loads(upstream.sent[0]) == {
        "model": "stt-rt-v5",
        "audio_format": "pcm_s16le",
        "sample_rate": 16000,
        "num_channels": 1,
        "enable_endpoint_detection": False,
        "language_hints": ["en"],
    }
    assert upstream.sent[1:] == [audio, '{"type":"finalize"}']
    events = client_ws.sent_events()
    assert [event["type"] for event in events] == [
        "session.created",
        "session.updated",
        "input_audio_buffer.speech_started",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert events[-1]["transcript"] == "Hello"
    assert events[-1]["usage"] == {"type": "duration", "seconds": 1.2}


@pytest.mark.asyncio
async def test_async_realtime_soniox_push_to_talk_stays_push_to_talk_under_a_transcript_guardrail_without_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import websockets.exceptions  # noqa: F401  # binds the submodule so async_realtime's except clause resolves, as in the proxy process

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.llms.base_llm.realtime.transformation import RealtimeBackend
    from litellm.llms.soniox.realtime.transformation import SonioxRealtimeConfig
    from litellm.types.guardrails import GuardrailEventHooks
    from litellm.types.utils import GenericGuardrailAPIInputs

    class _TranscriptGuardrail(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: LiteLLMLoggingObj | None = None,
        ) -> GenericGuardrailAPIInputs:
            return inputs

    upstream: Final = _FakeSonioxSocket()

    class _SonioxOverScriptedUpstream(SonioxRealtimeConfig):
        async def open_backend(self, url: str, headers: Mapping[str, str]) -> RealtimeBackend:
            return upstream

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _TranscriptGuardrail(
                guardrail_name="transcript-filter",
                event_hook=GuardrailEventHooks.realtime_input_transcription,
                default_on=True,
            )
        ],
    )
    audio: Final = b"\x00\x01" * 800
    client_ws: Final = _ScriptedClientWebSocket(
        [
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "transcription", "audio": {"input": {"turn_detection": None}}},
                }
            ),
            json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()}),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
        last_event_type="conversation.item.input_audio_transcription.completed",
    )
    logging_obj: Final = Mock()
    logging_obj.litellm_trace_id = "trace_1"
    logging_obj.model_call_details = {}
    logging_obj.dispatch_success_handlers = AsyncMock()
    logging_obj.dispatch_failure_handlers = AsyncMock()

    await BaseLLMHTTPHandler().async_realtime(
        model="stt-rt-v5",
        websocket=client_ws,
        logging_obj=logging_obj,
        provider_config=_SonioxOverScriptedUpstream(),
        headers={},
        api_key="soniox-key",
        query_params={"model": "stt-rt-v5"},
    )

    assert json.loads(upstream.sent[0])["enable_endpoint_detection"] is False
    assert upstream.sent[1:] == [audio, '{"type":"finalize"}']
    assert client_ws.sent_events()[-1]["transcript"] == "Hello"


@pytest.mark.asyncio
async def test_async_realtime_soniox_rejects_a_bad_session_update_and_still_transcribes_audio_sent_without_one():
    import websockets.exceptions  # noqa: F401  # binds the submodule so async_realtime's except clause resolves, as in the proxy process

    from litellm.llms.soniox.realtime.transformation import SonioxRealtimeConfig

    upstream = _FakeSonioxSocket()
    audio = b"\x00\x01" * 800
    client_ws = _ScriptedClientWebSocket(
        [
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcmu"}}}},
                }
            ),
            json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()}),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
        last_event_type="conversation.item.input_audio_transcription.completed",
    )
    logging_obj = Mock()
    logging_obj.litellm_trace_id = "trace_1"
    logging_obj.model_call_details = {}
    logging_obj.dispatch_success_handlers = AsyncMock()
    logging_obj.dispatch_failure_handlers = AsyncMock()
    handler = BaseLLMHTTPHandler()

    with patch.object(handler, "_open_realtime_backend_ws", AsyncMock(return_value=upstream)):
        await handler.async_realtime(
            model="stt-rt-v5",
            websocket=client_ws,
            logging_obj=logging_obj,
            provider_config=SonioxRealtimeConfig(),
            headers={},
            api_key="soniox-key",
            query_params={"model": "stt-rt-v5", "intent": "transcription"},
        )

    assert json.loads(upstream.sent[0])["sample_rate"] == 24_000
    assert upstream.sent[1:] == [audio, '{"type":"finalize"}']
    events = client_ws.sent_events()
    errors = [event for event in events if event["type"] == "error"]
    assert errors == [
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "Soniox realtime requires pcm16 input audio"},
        }
    ]
    assert events[-1]["transcript"] == "Hello"


@pytest.mark.asyncio
async def test_responses_agentic_followup_does_not_repeat_request_params_from_plan_kwargs(monkeypatch):
    """A plan whose kwargs repeat a request param must not crash the Responses follow-up with a duplicate keyword"""
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch

    followup_calls: list[dict[str, object]] = []

    async def fake_aresponses(**kwargs: object) -> str:
        followup_calls.append(kwargs)
        return "followup-response"

    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    request_kwargs: Final = {"prompt_cache_key": "thread-1", "metadata": {"user": "u1"}}
    plan: Final = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(
            model="gpt-5",
            messages=[{"role": "user", "content": "x"}],
            optional_params={"prompt_cache_key": "thread-1"},
            kwargs=dict(request_kwargs),
        ),
    )

    response: Final = await BaseLLMHTTPHandler()._execute_responses_agentic_plan(
        plan=plan,
        model="gpt-5",
        response_api_optional_request_params={"prompt_cache_key": "thread-1"},
        logging_obj=Mock(litellm_call_id="call-1", model_call_details={}),
        kwargs=dict(request_kwargs),
        depth=0,
        max_loops=3,
        fingerprints=[],
        fingerprint="fp",
        callback=CustomLogger(),
    )

    assert response == "followup-response"
    assert len(followup_calls) == 1
    assert followup_calls[0]["prompt_cache_key"] == "thread-1"
    assert followup_calls[0]["metadata"] == {"user": "u1"}
    assert followup_calls[0]["_agentic_loop_depth"] == 1


@pytest.mark.asyncio
async def test_responses_agentic_followup_model_time_is_not_reported_as_request_overhead(monkeypatch):
    """The request waits for its follow-up's model call, so that time is provider time in the request's overhead"""
    import datetime

    from litellm.litellm_core_utils.llm_response_utils.response_metadata import response_timing_metrics
    from litellm.litellm_core_utils.logging_utils import _set_duration_in_model_call_details
    from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch

    received_at: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    def after(seconds: float) -> datetime.datetime:
        return received_at + datetime.timedelta(seconds=seconds)

    request_metadata: Final[dict[str, object]] = {"litellm_received_at": received_at, "generation_id": "gen-1"}
    request_logging: Final = Mock(
        litellm_call_id="call-1",
        caching_details=None,
        model_call_details={"litellm_params": {"litellm_metadata": request_metadata}},
    )
    _set_duration_in_model_call_details(request_logging, after(0.1), after(1.1))

    async def fake_aresponses(**kwargs: object) -> str:
        follow_up_logging: Final = Mock(
            model_call_details={"litellm_params": {"litellm_metadata": kwargs["litellm_metadata"]}}
        )
        _set_duration_in_model_call_details(follow_up_logging, after(1.2), after(3.2))
        return "followup-response"

    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

    await BaseLLMHTTPHandler()._execute_responses_agentic_plan(
        plan=AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(model="gpt-5", messages=[{"role": "user", "content": "x"}]),
        ),
        model="gpt-5",
        response_api_optional_request_params={},
        logging_obj=request_logging,
        kwargs={"litellm_metadata": request_metadata},
        depth=0,
        max_loops=3,
        fingerprints=[],
        fingerprint="fp",
    )

    timing: Final = response_timing_metrics(after(0.1), after(3.3), request_logging)
    assert timing["_response_ms"] == pytest.approx(3300.0)
    assert timing["litellm_overhead_time_ms"] == pytest.approx(300.0), (
        f"3.3s request with 1s + 2s of model calls, windows={request_metadata.get('llm_api_timing_windows')}"
    )
    assert request_metadata["generation_id"] == "gen-1"


@pytest.mark.asyncio
async def test_responses_agentic_followup_sends_the_plans_request_param_over_a_stale_kwargs_copy(monkeypatch):
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch

    followup_calls: list[dict[str, object]] = []

    async def fake_aresponses(**kwargs: object) -> str:
        followup_calls.append(kwargs)
        return "followup-response"

    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

    await BaseLLMHTTPHandler()._execute_responses_agentic_plan(
        plan=AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                model="gpt-5",
                messages=[{"role": "user", "content": "x"}],
                optional_params={"prompt_cache_key": "from-plan-params"},
                kwargs={"prompt_cache_key": "stale-copy"},
            ),
        ),
        model="gpt-5",
        response_api_optional_request_params={"prompt_cache_key": "from-request"},
        logging_obj=Mock(litellm_call_id="call-1", model_call_details={}),
        kwargs={},
        depth=0,
        max_loops=3,
        fingerprints=[],
        fingerprint="fp",
        callback=CustomLogger(),
    )

    assert followup_calls[0]["prompt_cache_key"] == "from-plan-params"


def _responses_round(response_id: str, input_tokens: int, output_tokens: int) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "model": "served-model",
        "status": "completed",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


class _FailingPostLoopHook(CustomLogger):
    async def async_post_agentic_loop_response_hook(
        self, response: object, plan: AgenticLoopPlan, kwargs: Mapping[str, object]
    ) -> object:
        raise RuntimeError("post hook failed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback", [CustomLogger(), _FailingPostLoopHook()], ids=["post_hook_answers", "post_hook_raises"]
)
async def test_responses_agentic_followup_keeps_its_own_usage_for_a_plan_that_does_not_bill_every_round(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, callback: CustomLogger
):
    from datetime import timezone

    from litellm.types.integrations.custom_logger import AgenticLoopRequestPatch

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [])
    provider: Final = respx_mock.post("https://fake-vllm.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_responses_round("resp_follow_up", 11, 4))
    )

    served: Final = await BaseLLMHTTPHandler()._execute_responses_agentic_plan(
        plan=AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                model="hosted_vllm/served-model",
                messages=[{"role": "user", "content": "x"}],
                kwargs={
                    "api_base": "https://fake-vllm.test/v1",
                    "api_key": "transport-only",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
            ),
        ),
        model="hosted_vllm/served-model",
        response_api_optional_request_params={},
        logging_obj=LiteLLMLoggingObj(
            model="served-model",
            messages=[{"role": "user", "content": "x"}],
            stream=False,
            call_type="aresponses",
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="call-1",
            function_id="call-1",
        ),
        kwargs={},
        depth=0,
        max_loops=3,
        fingerprints=[],
        fingerprint="fp",
        callback=callback,
        first_round=ResponsesAPIResponse.model_validate(_responses_round("resp_first", 5, 3)),
    )

    assert provider.call_count == 1
    assert isinstance(served, ResponsesAPIResponse)
    assert (served.usage.input_tokens, served.usage.output_tokens) == (11, 4)
    assert served.usage.cost == pytest.approx(11 * 0.001 + 4 * 0.002)
    assert served._hidden_params["response_cost"] == pytest.approx(11 * 0.001 + 4 * 0.002)


def _messages_reply(message_id: str, input_tokens: int, output_tokens: int) -> dict[str, object]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "answer"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


@pytest.mark.asyncio
async def test_anthropic_agentic_follow_up_keeps_the_first_rounds_spend_row_on_its_own_id() -> None:
    from datetime import datetime, timezone

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id

    request_messages: Final = [{"role": "user", "content": "search"}]
    first_round: Final = Logging(
        model="claude-sonnet-5-5",
        messages=request_messages,
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="first-round",
        function_id="first-round",
    )
    first_round.optional_params = {}
    first_round.model_call_details["httpx_response"] = httpx.Response(
        200,
        json=_messages_reply("msg_first_round", 100, 10),
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    follow_up_upstream: Final = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_messages_reply("msg_follow_up", 300, 30))
    )

    served: Final = await BaseLLMHTTPHandler()._execute_anthropic_agentic_plan(
        plan=AgenticLoopPlan(run_agentic_loop=True, request_patch=AgenticLoopRequestPatch(messages=request_messages)),
        model="anthropic/claude-sonnet-5-5",
        messages=request_messages,
        anthropic_messages_optional_request_params={},
        logging_obj=first_round,
        kwargs={"api_key": "test-key", "client": AsyncHTTPHandler(transport=follow_up_upstream)},
        depth=0,
        max_loops=3,
        fingerprints=[],
        fingerprint="fp",
    )

    assert isinstance(served, dict)
    assert served["id"] == "msg_follow_up"
    first_round_row: Final = first_round._anthropic_messages_logged_response(result=served).model_dump()
    first_round_id: Final = get_spend_logs_id("anthropic_messages", first_round_row, {"litellm_call_id": "first-round"})
    assert first_round_id == "msg_first_round"


class _PlannedChatLoop(CustomLogger):
    def __init__(self, plan: AgenticLoopPlan, claimed_call_name: str = "litellm_web_search") -> None:
        super().__init__()
        self._plan = plan
        self._claimed_call_name = claimed_call_name
        self.logging_objs: list[object] = []

    async def async_should_run_chat_completion_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        claimed: Final = [
            {"id": call.id, "name": call.function.name}
            for call in _tool_calls_of(response)
            if call.function.name == self._claimed_call_name
        ]
        return True, {"tool_calls": claimed or [{"id": "call_search", "name": self._claimed_call_name}]}

    async def async_build_chat_completion_agentic_loop_plan(
        self,
        tools: Mapping[str, object],
        model: str,
        messages: Sequence[Mapping[str, object]],
        response: object,
        optional_params: Mapping[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        self.logging_objs.append(logging_obj)
        return self._plan


class _RunOnlyChatLoop(CustomLogger):
    def __init__(self, result: ModelResponse) -> None:
        super().__init__()
        self._result = result

    async def async_should_run_chat_completion_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        return True, {"tool_calls": [{"id": "call_search", "name": "litellm_web_search"}]}

    async def async_run_chat_completion_agentic_loop(
        self,
        tools: Mapping[str, object],
        model: str,
        messages: Sequence[Mapping[str, object]],
        response: object,
        optional_params: Mapping[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> object:
        return self._result


def _tool_calls_of(response: object) -> list:
    if not isinstance(response, ModelResponse) or not response.choices:
        return []
    return response.choices[0].message.tool_calls or []


async def _run_chat_completion_agentic_hooks(
    response: ModelResponse, *callbacks: CustomLogger, kwargs: Mapping[str, object] = MappingProxyType({})
) -> object:
    logging_obj: Final = Mock(
        litellm_call_id="call-1", dynamic_success_callbacks=list(callbacks), model_call_details={}
    )
    return await BaseLLMHTTPHandler()._call_agentic_chat_completion_hooks(
        response=response,
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "what is new in litellm?"}],
        optional_params={},
        logging_obj=logging_obj,
        stream=False,
        custom_llm_provider="openai",
        kwargs=dict(kwargs),
    )


@pytest.mark.asyncio
async def test_chat_completion_agentic_hooks_surface_a_failed_follow_up_instead_of_the_tool_call_turn():
    rate_limited_follow_up: Final = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(
            messages=[{"role": "user", "content": "here are the search results"}],
            kwargs={"mock_response": "litellm.RateLimitError"},
        ),
    )

    with pytest.raises(litellm.RateLimitError):
        await _run_chat_completion_agentic_hooks(ModelResponse(), _PlannedChatLoop(rate_limited_follow_up))


@pytest.mark.asyncio
async def test_chat_completion_agentic_hooks_return_the_tool_call_turn_when_the_plan_terminates():
    response: Final = ModelResponse()

    assert (
        await _run_chat_completion_agentic_hooks(response, _PlannedChatLoop(AgenticLoopPlan(terminate=True)))
        is response
    )


@pytest.mark.asyncio
async def test_chat_completion_agentic_hooks_move_past_a_plan_that_declines_the_loop():
    override: Final = ModelResponse()
    declined: Final = _PlannedChatLoop(AgenticLoopPlan(run_agentic_loop=False))
    overriding: Final = _PlannedChatLoop(AgenticLoopPlan(response_override=override))

    assert await _run_chat_completion_agentic_hooks(ModelResponse(), declined, overriding) is override


@pytest.mark.asyncio
async def test_chat_completion_agentic_hooks_return_a_run_only_loops_result():
    loop_result: Final = ModelResponse()

    assert await _run_chat_completion_agentic_hooks(ModelResponse(), _RunOnlyChatLoop(loop_result)) is loop_result


@pytest.mark.asyncio
async def test_chat_completion_agentic_hooks_at_the_cap_drop_every_hooks_internal_call_and_keep_the_clients():
    response: Final = ModelResponse(
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}}
                        for name in ("litellm_web_search", "litellm_code_execution", "lookup")
                    ],
                },
            }
        ]
    )
    searching: Final = _PlannedChatLoop(AgenticLoopPlan(run_agentic_loop=True))
    running_code: Final = _PlannedChatLoop(
        AgenticLoopPlan(run_agentic_loop=True), claimed_call_name="litellm_code_execution"
    )

    result: Final = await _run_chat_completion_agentic_hooks(
        response, searching, running_code, kwargs={"_agentic_loop_depth": 1, "max_agentic_loops": 1}
    )

    assert [call.id for call in _tool_calls_of(result)] == ["call_lookup"]


@pytest.mark.asyncio
async def test_chat_completion_agentic_followup_does_not_repeat_request_params_from_plan_kwargs(monkeypatch):
    """A plan whose kwargs repeat a request param, or the explicitly passed model, must not crash the chat follow-up with a duplicate keyword"""
    from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch

    followup_calls: list[dict[str, object]] = []

    async def fake_acompletion(**kwargs: object) -> str:
        followup_calls.append(kwargs)
        return "followup-response"

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    request_kwargs: Final = {"temperature": 0.2, "api_base": "https://a", "model": "gpt-5"}
    plan: Final = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(
            model="gpt-5",
            messages=[{"role": "user", "content": "x"}],
            optional_params={"temperature": 0.2},
            kwargs=dict(request_kwargs),
        ),
    )

    response: Final = await BaseLLMHTTPHandler()._call_agentic_chat_completion_hooks(
        response=ModelResponse(),
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        optional_params={"temperature": 0.2},
        logging_obj=Mock(
            litellm_call_id="call-1", dynamic_success_callbacks=[_PlannedChatLoop(plan)], model_call_details={}
        ),
        stream=False,
        custom_llm_provider="openai",
        kwargs=dict(request_kwargs),
    )

    assert response == "followup-response"
    assert len(followup_calls) == 1
    assert followup_calls[0]["temperature"] == 0.2
    assert followup_calls[0]["api_base"] == "https://a"
    assert followup_calls[0]["model"] == "openai/gpt-5"


def _a_search_tool_call_turn(call_number: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": f"chatcmpl-{call_number}",
            "object": "chat.completion",
            "created": 0,
            "model": "served-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{call_number}",
                                "type": "function",
                                "function": {"name": "litellm_web_search", "arguments": '{"query": "weather"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        },
    )


class _SearchAgainLoop(CustomLogger):
    def __init__(self, client: AsyncHTTPHandler) -> None:
        super().__init__()
        self._client = client

    async def async_should_run_chat_completion_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        searches: Final = [
            {"id": call.id, "name": call.function.name}
            for call in response.choices[0].message.tool_calls or []
            if call.function.name == "litellm_web_search"
        ]
        return bool(searches), {"tool_calls": searches}

    async def async_build_chat_completion_agentic_loop_plan(
        self,
        tools: Mapping[str, object],
        model: str,
        messages: Sequence[Mapping[str, object]],
        response: object,
        optional_params: Mapping[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                messages=[*messages, {"role": "user", "content": "here are the search results"}],
                kwargs={"client": self._client},
            ),
        )


@pytest.mark.asyncio
async def test_hosted_vllm_bills_the_first_call_on_the_failure_log_when_the_follow_up_fails(monkeypatch):
    loop: Final = _PlannedChatLoop(
        AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                messages=[{"role": "user", "content": "here are the search results"}],
                kwargs={"mock_response": "litellm.RateLimitError"},
            ),
        )
    )
    monkeypatch.setattr(litellm, "callbacks", [loop])

    with pytest.raises(litellm.RateLimitError):
        await litellm.acompletion(
            model="hosted_vllm/served-model",
            api_base="https://fake-vllm.test/v1",
            api_key="transport-only",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(lambda request: _a_search_tool_call_turn(1))),
            messages=[{"role": "user", "content": "search the web for the weather"}],
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
            num_retries=0,
            max_retries=0,
        )

    (logging_obj,) = loop.logging_objs
    assert logging_obj.model_call_details["combined_usage_object"].total_tokens == 8
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(5 * 0.001 + 3 * 0.002)


@pytest.mark.asyncio
async def test_hosted_vllm_ends_the_turn_at_max_agentic_loops_without_the_internal_search_call(monkeypatch):
    upstream_calls: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()

    def always_search(request: httpx.Request) -> httpx.Response:
        upstream_calls.put_nowait(request)
        return _a_search_tool_call_turn(upstream_calls.qsize())

    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(always_search))
    monkeypatch.setattr(litellm, "callbacks", [_SearchAgainLoop(client)])

    response: Final = await asyncio.wait_for(
        litellm.acompletion(
            model="hosted_vllm/served-model",
            api_base="https://fake-vllm.test/v1",
            api_key="transport-only",
            client=client,
            messages=[{"role": "user", "content": "search the web for the weather"}],
            max_agentic_loops=1,
            num_retries=0,
            max_retries=0,
        ),
        timeout=10,
    )

    assert upstream_calls.qsize() == 2
    assert not response.choices[0].message.tool_calls


_UPSTREAM_HEADERS: Final = {"x-request-id": "req_upstream", "x-ratelimit-remaining-requests": "41"}


def _assert_upstream_headers_recorded(response) -> None:
    assert response._hidden_params["headers"]["x-request-id"] == "req_upstream"
    assert response._hidden_params["additional_headers"]["llm_provider-x-request-id"] == "req_upstream"
    assert response._hidden_params["additional_headers"]["x-ratelimit-remaining-requests"] == "41"


def _json_with_upstream_headers(payload: dict) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, json=payload, headers=_UPSTREAM_HEADERS))


def _binary_with_upstream_headers() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=b"audio-bytes", headers={**_UPSTREAM_HEADERS, "content-type": "audio/mpeg"}
        )
    )


def test_audio_transcriptions_records_upstream_response_headers():
    client = HTTPHandler(client=httpx.Client(transport=_json_with_upstream_headers({"text": "transcribed"})))

    response = BaseLLMHTTPHandler().audio_transcriptions(
        client=client,
        atranscription=False,
        **_json_transcription_call_kwargs(_JSONBodyAudioTranscriptionConfig()),
    )

    _assert_upstream_headers_recorded(response)


@pytest.mark.asyncio
async def test_async_audio_transcriptions_records_upstream_response_headers():
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_json_with_upstream_headers({"text": "transcribed"}))

    response = await BaseLLMHTTPHandler().async_audio_transcriptions(
        client=client,
        **_json_transcription_call_kwargs(_JSONBodyAudioTranscriptionConfig()),
    )

    _assert_upstream_headers_recorded(response)


def _image_edit_call_kwargs() -> dict:
    return {
        "model": "edit-model",
        "image": b"raw-image",
        "prompt": "add a hat",
        "image_edit_provider_config": _ImageEditRecordingConfig(),
        "image_edit_optional_request_params": {},
        "custom_llm_provider": "openai",
        "litellm_params": GenericLiteLLMParams(),
        "logging_obj": Mock(),
        "timeout": 10.0,
    }


def test_image_edit_handler_records_upstream_response_headers():
    client = HTTPHandler()
    client.client = httpx.Client(transport=_json_with_upstream_headers({"transformed_by": "sync"}))

    response = BaseLLMHTTPHandler().image_edit_handler(client=client, **_image_edit_call_kwargs())

    _assert_upstream_headers_recorded(response)


@pytest.mark.asyncio
async def test_async_image_edit_handler_records_upstream_response_headers():
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_json_with_upstream_headers({"transformed_by": "async"}))

    response = await BaseLLMHTTPHandler().async_image_edit_handler(client=client, **_image_edit_call_kwargs())

    _assert_upstream_headers_recorded(response)


class _HeaderImageGenerationConfig(BaseImageGenerationConfig):
    def get_supported_openai_params(self, model):
        return []

    def map_openai_params(self, non_default_params, optional_params, model, drop_params):
        return optional_params

    def get_complete_url(self, api_base, api_key, model, optional_params, litellm_params, stream=None):
        return "https://images.example/v1/generations"

    def transform_image_generation_request(self, model, prompt, optional_params, litellm_params, headers):
        return {"prompt": prompt}

    def transform_image_generation_response(
        self,
        model,
        raw_response,
        model_response,
        logging_obj,
        request_data,
        optional_params,
        litellm_params,
        encoding,
        api_key=None,
        json_mode=None,
    ):
        return ImageResponse(data=[ImageObject(b64_json=raw_response.json()["b64_json"])])


def _image_generation_call_kwargs() -> dict:
    return {
        "model": "image-model",
        "prompt": "a cat",
        "image_generation_provider_config": _HeaderImageGenerationConfig(),
        "image_generation_optional_request_params": {},
        "custom_llm_provider": "openai",
        "litellm_params": {},
        "logging_obj": Mock(),
        "timeout": 10.0,
    }


def test_image_generation_handler_records_upstream_response_headers():
    client = HTTPHandler()
    client.client = httpx.Client(transport=_json_with_upstream_headers({"b64_json": "abc"}))

    response = BaseLLMHTTPHandler().image_generation_handler(client=client, **_image_generation_call_kwargs())

    assert response.data[0].b64_json == "abc"
    _assert_upstream_headers_recorded(response)


@pytest.mark.asyncio
async def test_async_image_generation_handler_records_upstream_response_headers():
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_json_with_upstream_headers({"b64_json": "abc"}))

    response = await BaseLLMHTTPHandler().async_image_generation_handler(
        client=client, **_image_generation_call_kwargs()
    )

    assert response.data[0].b64_json == "abc"
    _assert_upstream_headers_recorded(response)


class _HeaderTextToSpeechConfig(BaseTextToSpeechConfig):
    def get_supported_openai_params(self, model):
        return []

    def map_openai_params(self, model, optional_params, voice=None, drop_params=False, kwargs=None):
        return voice, optional_params

    def validate_environment(self, headers, model, api_key=None, api_base=None):
        return {}

    def get_complete_url(self, model, api_base, litellm_params):
        return "https://tts.example/v1/speech"

    def transform_text_to_speech_request(self, model, input, voice, optional_params, litellm_params, headers):
        return {"dict_body": {"input": input}}

    def transform_text_to_speech_response(self, model, raw_response, logging_obj):
        return HttpxBinaryResponseContent(response=raw_response)


def _text_to_speech_call_kwargs() -> dict:
    return {
        "model": "tts-model",
        "input": "hello",
        "voice": "alloy",
        "text_to_speech_provider_config": _HeaderTextToSpeechConfig(),
        "text_to_speech_optional_params": {},
        "custom_llm_provider": "openai",
        "litellm_params": {},
        "logging_obj": Mock(),
        "timeout": 10.0,
    }


def test_text_to_speech_handler_records_upstream_response_headers():
    client = HTTPHandler()
    client.client = httpx.Client(transport=_binary_with_upstream_headers())

    response = BaseLLMHTTPHandler().text_to_speech_handler(client=client, **_text_to_speech_call_kwargs())

    assert response.content == b"audio-bytes"
    _assert_upstream_headers_recorded(response)


@pytest.mark.asyncio
async def test_async_text_to_speech_handler_records_upstream_response_headers():
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_binary_with_upstream_headers())

    response = await BaseLLMHTTPHandler().async_text_to_speech_handler(client=client, **_text_to_speech_call_kwargs())

    assert response.content == b"audio-bytes"
    _assert_upstream_headers_recorded(response)


class _RecordingSyncAudioStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], produced: list[bytes]):
        self._chunks = chunks
        self._produced = produced

    def __iter__(self):
        for chunk in self._chunks:
            self._produced.append(chunk)
            yield chunk


def _sync_audio_chunk_transport(produced: list[bytes]) -> httpx.MockTransport:
    def _respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"content-type": "audio/mpeg"},
            stream=_RecordingSyncAudioStream([b"one", b"two", b"three"], produced),
        )

    return httpx.MockTransport(_respond)


class _StreamingTextToSpeechConfig(_HeaderTextToSpeechConfig):
    supports_streaming = True


class _RecordingAudioStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], produced: list[bytes]):
        self._chunks = chunks
        self._produced = produced

    async def __aiter__(self):
        for chunk in self._chunks:
            self._produced.append(chunk)
            yield chunk


def _audio_chunk_transport(produced: list[bytes]) -> httpx.MockTransport:
    def _respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"content-type": "audio/mpeg"},
            stream=_RecordingAudioStream([b"one", b"two", b"three"], produced),
        )

    return httpx.MockTransport(_respond)


@pytest.mark.asyncio
async def test_async_text_to_speech_handler_yields_chunks_before_upstream_finishes():
    produced: Final[list[bytes]] = []
    client: Final = AsyncHTTPHandler(transport=_audio_chunk_transport(produced))

    response: Final = await BaseLLMHTTPHandler().async_text_to_speech_handler(
        client=client,
        stream=True,
        **{
            **_text_to_speech_call_kwargs(),
            "text_to_speech_provider_config": _StreamingTextToSpeechConfig(),
        },
    )
    audio: Final = await response.aiter_bytes()

    assert await anext(audio) == b"one"
    assert produced == [b"one"]


@pytest.mark.asyncio
async def test_async_text_to_speech_handler_buffers_when_provider_does_not_support_streaming():
    produced: Final[list[bytes]] = []
    client: Final = AsyncHTTPHandler(transport=_audio_chunk_transport(produced))

    response: Final = await BaseLLMHTTPHandler().async_text_to_speech_handler(
        client=client, stream=True, **_text_to_speech_call_kwargs()
    )

    assert produced == [b"one", b"two", b"three"]
    assert response.content == b"onetwothree"


def test_text_to_speech_handler_yields_chunks_before_upstream_finishes():
    produced: Final[list[bytes]] = []
    client: Final = HTTPHandler()
    client.client = httpx.Client(transport=_sync_audio_chunk_transport(produced))

    response: Final = BaseLLMHTTPHandler().text_to_speech_handler(
        client=client,
        stream=True,
        **{
            **_text_to_speech_call_kwargs(),
            "text_to_speech_provider_config": _StreamingTextToSpeechConfig(),
        },
    )

    assert next(response.iter_bytes()) == b"one"
    assert produced == [b"one"]


async def _get_by_id_with_upstream(handler_name: str, upstream_response: httpx.Response) -> object:
    async_client: Final = AsyncHTTPHandler()
    await async_client.close()
    async_client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: upstream_response))
    handler: Final = BaseLLMHTTPHandler()
    if handler_name == "get_eval":
        return await handler.async_get_eval_handler(
            url="https://api.example.test/v1/evals/eval_missing",
            evals_api_provider_config=OpenAIEvalsConfig(),
            custom_llm_provider="openai",
            litellm_params=GenericLiteLLMParams(),
            logging_obj=Mock(),
            client=async_client,
        )
    return await handler.async_get_skill_handler(
        url="https://api.example.test/v1/skills/skill_missing",
        skills_api_provider_config=AnthropicSkillsConfig(),
        custom_llm_provider="anthropic",
        litellm_params=GenericLiteLLMParams(),
        logging_obj=Mock(),
        client=async_client,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("handler_name", ("get_eval", "get_skill"))
@pytest.mark.parametrize("status_code", (400, 401, 404, 429, 503))
async def test_get_by_id_handlers_raise_the_provider_error_status(handler_name: str, status_code: int) -> None:
    upstream_response: Final = httpx.Response(status_code, json={"error": {"message": "No such object"}})

    with pytest.raises(BaseLLMException) as error:
        await _get_by_id_with_upstream(handler_name, upstream_response)

    assert error.value.status_code == status_code
    assert "No such object" in error.value.message


def _clients_answering_with(upstream_response: httpx.Response) -> tuple[HTTPHandler, AsyncHTTPHandler]:
    sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(lambda _: upstream_response)))
    async_client: Final = AsyncHTTPHandler()
    async_client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: upstream_response))
    return sync_client, async_client


def _call_lookup_handler(name: str, is_async: bool, client: HTTPHandler | AsyncHTTPHandler) -> object:
    handler: Final = BaseLLMHTTPHandler()
    vector_store_params: Final = GenericLiteLLMParams(api_base="https://api.example.test/v1", api_key="sk-test")
    files_params: Final = {"api_base": "https://api.example.test", "api_key": "sk-test"}
    match name:
        case "vector_store_retrieve":
            return handler.vector_store_retrieve_handler(
                vector_store_id="vs_missing",
                vector_store_provider_config=OpenAIVectorStoreConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "vector_store_list":
            return handler.vector_store_list_handler(
                after=None,
                before=None,
                limit=None,
                order=None,
                vector_store_provider_config=OpenAIVectorStoreConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "vector_store_file_list":
            return handler.vector_store_file_list_handler(
                vector_store_id="vs_missing",
                query_params={},
                vector_store_files_provider_config=OpenAIVectorStoreFilesConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "vector_store_file_retrieve":
            return handler.vector_store_file_retrieve_handler(
                vector_store_id="vs_missing",
                file_id="file_missing",
                vector_store_files_provider_config=OpenAIVectorStoreFilesConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "file_retrieve":
            return handler.retrieve_file(
                file_id="file_missing",
                provider_config=MistralFilesConfig(),
                litellm_params=files_params,
                headers={},
                logging_obj=Mock(),
                _is_async=is_async,
                client=client,
            )
        case "file_content":
            return handler.retrieve_file_content(
                file_content_request={"file_id": "file_missing"},
                provider_config=MistralFilesConfig(),
                litellm_params=files_params,
                headers={},
                logging_obj=Mock(),
                _is_async=is_async,
                client=client,
            )
        case "vector_store_file_content":
            return handler.vector_store_file_content_handler(
                vector_store_id="vs_missing",
                file_id="file_missing",
                vector_store_files_provider_config=OpenAIVectorStoreFilesConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "eval_list":
            return handler.list_evals_handler(
                url="https://api.example.test/v1/evals",
                query_params={},
                evals_api_provider_config=OpenAIEvalsConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "eval_get":
            return handler.get_eval_handler(
                url="https://api.example.test/v1/evals/eval_missing",
                evals_api_provider_config=OpenAIEvalsConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "eval_run_list":
            return handler.list_runs_handler(
                url="https://api.example.test/v1/evals/eval_missing/runs",
                query_params={},
                evals_api_provider_config=OpenAIEvalsConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "eval_run_get":
            return handler.get_run_handler(
                url="https://api.example.test/v1/evals/eval_missing/runs/run_missing",
                evals_api_provider_config=OpenAIEvalsConfig(),
                custom_llm_provider="openai",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "skill_list":
            return handler.list_skills_handler(
                url="https://api.example.test/v1/skills",
                query_params={},
                skills_api_provider_config=AnthropicSkillsConfig(),
                custom_llm_provider="anthropic",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case "skill_get":
            return handler.get_skill_handler(
                url="https://api.example.test/v1/skills/skill_missing",
                skills_api_provider_config=AnthropicSkillsConfig(),
                custom_llm_provider="anthropic",
                litellm_params=vector_store_params,
                logging_obj=Mock(),
                client=client,
                _is_async=is_async,
            )
        case _:
            return handler.list_files(
                purpose=None,
                provider_config=MistralFilesConfig(),
                litellm_params=files_params,
                headers={},
                logging_obj=Mock(),
                _is_async=is_async,
                client=client,
            )


async def _run_lookup_handler(name: str, is_async: bool, client: HTTPHandler | AsyncHTTPHandler) -> object:
    result: Final = _call_lookup_handler(name, is_async, client)
    return await result if inspect.isawaitable(result) else result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    (
        "vector_store_retrieve",
        "vector_store_list",
        "vector_store_file_list",
        "vector_store_file_retrieve",
        "vector_store_file_content",
        "file_retrieve",
        "file_content",
        "file_list",
        "eval_list",
        "eval_get",
        "eval_run_list",
        "eval_run_get",
        "skill_list",
        "skill_get",
    ),
)
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("status_code", (404, 503))
async def test_lookup_handlers_raise_the_provider_error_status(name: str, is_async: bool, status_code: int) -> None:
    wire_body: Final = {"error": {"message": "No such object"}}
    sync_client, async_client = _clients_answering_with(httpx.Response(status_code, json=wire_body))

    with pytest.raises(BaseLLMException) as error:
        await _run_lookup_handler(name, is_async, async_client if is_async else sync_client)

    assert error.value.status_code == status_code
    assert "No such object" in error.value.message
    assert error.value.response.json() == wire_body


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (404, 503))
async def test_streamed_file_content_error_keeps_the_provider_reply(status_code: int) -> None:
    wire_body: Final = {"error": {"message": "No such object"}}
    _, async_client = _clients_answering_with(httpx.Response(status_code, json=wire_body))

    with pytest.raises(BaseLLMException) as error:
        await BaseLLMHTTPHandler().async_retrieve_file_content_streaming(
            file_content_request={"file_id": "file_missing"},
            provider_config=MistralFilesConfig(),
            litellm_params={"api_base": "https://api.example.test", "api_key": "sk-test"},
            headers={},
            logging_obj=Mock(),
            chunk_size=16,
            client=async_client,
        )

    assert error.value.status_code == status_code
    assert "No such object" in error.value.message
    assert error.value.response.json() == wire_body


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize(
    ("status_code", "content", "headers", "expected_bytes"),
    (
        (
            416,
            b"<Error><Code>InvalidRange</Code><ActualObjectSize>0</ActualObjectSize></Error>",
            {},
            0,
        ),
        (206, b"", {"Content-Range": "bytes 0-0/4321"}, 4321),
    ),
)
async def test_retrieve_file_accepts_bedrock_successful_range_responses(
    is_async: bool,
    status_code: int,
    content: bytes,
    headers: dict[str, str],
    expected_bytes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
    file_id = "s3://my-bucket/litellm-batch-outputs/job-123/output.jsonl"
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            status_code,
            content=content,
            headers=headers,
            request=request,
        )
    )
    params = {
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "secret",
        "aws_region_name": "us-west-2",
    }
    handler = BaseLLMHTTPHandler()

    if is_async:
        client = AsyncHTTPHandler()
        await client.close()
        async_client = httpx.AsyncClient(transport=transport)
        client.client = async_client
        try:
            result = await handler.async_retrieve_file(
                file_id=file_id,
                provider_config=BedrockFilesConfig(),
                litellm_params=params,
                headers={},
                logging_obj=Mock(),
                client=client,
            )
        finally:
            await async_client.aclose()
    else:
        sync_client = httpx.Client(transport=transport)
        client = HTTPHandler(client=sync_client)
        try:
            result = handler.retrieve_file(
                file_id=file_id,
                provider_config=BedrockFilesConfig(),
                litellm_params=params,
                headers={},
                logging_obj=Mock(),
                client=client,
            )
        finally:
            sync_client.close()

    assert result.bytes == expected_bytes
    assert result.filename == "output.jsonl"
    assert result.purpose == "batch_output"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_retrieve_file_rejects_unverified_bedrock_range_error(
    is_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
    file_id = "s3://my-bucket/litellm-batch-outputs/job-123/output.jsonl"
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            416,
            content=b"<Error><Code>InvalidRange</Code></Error>",
            request=request,
        )
    )
    params = {
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "secret",
        "aws_region_name": "us-west-2",
    }
    handler = BaseLLMHTTPHandler()

    if is_async:
        client = AsyncHTTPHandler()
        await client.close()
        async_client = httpx.AsyncClient(transport=transport)
        client.client = async_client
        try:
            with pytest.raises(BaseLLMException, match="InvalidRange"):
                await handler.async_retrieve_file(
                    file_id=file_id,
                    provider_config=BedrockFilesConfig(),
                    litellm_params=params,
                    headers={},
                    logging_obj=Mock(),
                    client=client,
                )
        finally:
            await async_client.aclose()
    else:
        sync_client = httpx.Client(transport=transport)
        client = HTTPHandler(client=sync_client)
        try:
            with pytest.raises(BaseLLMException, match="InvalidRange"):
                handler.retrieve_file(
                    file_id=file_id,
                    provider_config=BedrockFilesConfig(),
                    litellm_params=params,
                    headers={},
                    logging_obj=Mock(),
                    client=client,
                )
        finally:
            sync_client.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_beta_headers_config")
async def test_anthropic_messages_dropped_safeguards_send_neither_the_field_nor_its_beta() -> None:
    received: Final[list[httpx.Request]] = []

    def anthropic_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(
            status_code=200,
            json={
                "id": "msg_dropped_safeguards",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
            request=request,
        )

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(anthropic_answers))
    try:
        await python_messages.anthropic_messages(
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            model="anthropic/claude-sonnet-4-6",
            api_key="sk-ant-test",
            safeguards=({"type": "dangerous_tool_use"},),
            additional_drop_params=["safeguards"],
            client=upstream,
        )
    finally:
        await upstream.close()

    assert len(received) == 1, received
    sent: Final = received[0]
    assert "safeguards" not in json.loads(sent.content)
    assert "dangerous-tool-use-2026-09-03" not in sent.headers.get("anthropic-beta", ""), dict(sent.headers)


_EMPTY_SEARCH_PAGE: Final = {
    "object": "vector_store.search_results.page",
    "search_query": "q",
    "data": [],
    "has_more": False,
    "next_page": None,
}


def _close_with_goaway(request: httpx.Request) -> httpx.Response:
    raise httpx.RemoteProtocolError("GOAWAY", request=request) from httpcore.RemoteProtocolError(ConnectionTerminated())


def _hang_up(request: httpx.Request) -> httpx.Response:
    raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=request)


def _answer_search(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=_EMPTY_SEARCH_PAGE)


async def _search_through(transport: httpx.MockTransport, is_async: bool) -> object:
    search_kwargs: Final = {
        "vector_store_id": "vs_1",
        "query": "q",
        "custom_llm_provider": "openai",
        "api_key": "sk-test",
    }
    if not is_async:
        with httpx.Client(transport=transport) as sync_client:
            return litellm.vector_stores.search(**search_kwargs, client=HTTPHandler(client=sync_client))
    async with httpx.AsyncClient(transport=transport) as async_client:
        client: Final = AsyncHTTPHandler()
        await client.close()
        client.client = async_client
        return await litellm.vector_stores.asearch(**search_kwargs, client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("api_base", "configured_header", "explicit_header", "expected_header", "expected_session"),
    [
        ("https://opencode.ai/inference/go/anthropic", None, None, "x-opencode-session", "conversation-123"),
        (
            "https://opencode.ai/inference/go/anthropic",
            None,
            "caller-override",
            "x-opencode-session",
            "caller-override",
        ),
        ("https://other.example", None, None, "x-opencode-session", None),
        ("https://other.example", "x-session-affinity", None, "x-session-affinity", "conversation-123"),
        ("https://other.example", "anthropic-beta", None, "anthropic-beta", None),
        (
            "https://opencode.ai/inference/go/anthropic",
            "x-session-affinity",
            None,
            "x-session-affinity",
            "conversation-123",
        ),
    ],
)
async def test_messages_sends_the_session_in_the_configured_or_default_affinity_header(
    stream: bool,
    api_base: str,
    configured_header: str | None,
    explicit_header: str | None,
    expected_header: str,
    expected_session: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    received: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    payload: Final = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "OK"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def respond(request: httpx.Request) -> httpx.Response:
        received.put_nowait(request)
        return (
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': payload})}\n\n"
                'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            )
            if stream
            else httpx.Response(200, json=payload)
        )

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    try:
        result: Final = await python_messages.anthropic_messages(
            model="anthropic/claude-haiku-5-5",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=128000,
            api_base=api_base,
            api_key="test-key",
            stream=stream,
            litellm_session_id="conversation-123",
            provider_affinity_header=configured_header,
            client=upstream,
            extra_headers={"X-OpenCode-Session": explicit_header} if explicit_header else {"x-existing": "unchanged"},
        )
        if stream:
            chunks: Final = b"".join([chunk async for chunk in result])
            assert b'"text": "OK"' in chunks
            assert b"message_stop" in chunks
        else:
            assert result["content"] == [{"type": "text", "text": "OK"}]
    finally:
        await upstream.close()
    sent: Final = received.get_nowait()
    assert str(sent.url) == f"{api_base}/v1/messages"
    assert sent.headers.get(expected_header) == expected_session
    assert sent.headers["x-api-key"] == "test-key"
    assert json.loads(sent.content) == {
        "model": "claude-haiku-5-5",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 128000,
        "stream": stream,
    }
    assert received.empty()


def test_vector_store_retrieve_handler_sends_id_before_azure_api_version_query() -> None:
    received: Final[list[httpx.Request]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(200, json={"id": "vs_abc", "object": "vector_store"})

    handler: Final = BaseLLMHTTPHandler()
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer)))

    handler.vector_store_retrieve_handler(
        vector_store_id="vs_abc",
        vector_store_provider_config=AzureOpenAIVectorStoreConfig(),
        custom_llm_provider="azure",
        litellm_params=GenericLiteLLMParams(
            api_base="https://x.openai.azure.com",
            api_key="azure-test-key",
            api_version="2025-04-01-preview",
        ),
        logging_obj=Mock(),
        client=client,
        _is_async=False,
    )

    sent: Final = received[0]
    assert str(sent.url) == "https://x.openai.azure.com/openai/vector_stores/vs_abc?api-version=2025-04-01-preview"
    assert len(received) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_vector_store_search_sends_again_once_after_an_http2_goaway(is_async: bool) -> None:
    sends: Final = iter((_close_with_goaway, _answer_search))
    response: Final = await _search_through(httpx.MockTransport(lambda request: next(sends)(request)), is_async)
    assert response["search_query"] == "q"
    assert next(sends, None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_vector_store_search_sends_once_when_the_connection_drops_without_a_goaway(is_async: bool) -> None:
    sends: Final = iter((_hang_up, _answer_search))
    with pytest.raises(litellm.InternalServerError, match="Server disconnected"):
        await _search_through(httpx.MockTransport(lambda request: next(sends)(request)), is_async)
    assert next(sends) is _answer_search


def _responses_body(model: str) -> Mapping[str, object]:
    return {
        "id": "resp_headers",
        "object": "response",
        "created_at": 1,
        "model": model,
        "status": "completed",
        "output": [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }


@asynccontextmanager
async def _responses_http_client(is_async: bool) -> AsyncIterator[AsyncHTTPHandler | HTTPHandler]:
    client: Final = (
        AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()) if is_async else HTTPHandler(client=httpx.Client())
    )
    try:
        yield client
    finally:
        if isinstance(client, AsyncHTTPHandler):
            await client.close()
        else:
            client.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize(
    ("provider", "upstream_model"),
    (("openai", "gpt-6-luna"), ("azure", "gpt-6-luna"), ("bigmodel", "glm-5.3-flash")),
)
@pytest.mark.parametrize(
    "caller_authorization_headers",
    (
        {"authorization": "Bearer fake-caller-key"},
        {"Authorization": "Bearer fake-stale-key", "authorization": "Bearer fake-caller-key"},
    ),
    ids=("single-case", "case-variant-duplicates"),
)
async def test_non_chatgpt_responses_preserves_caller_headers_after_validation(
    is_async: bool,
    provider: str,
    upstream_model: str,
    caller_authorization_headers: Mapping[str, str],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://responses\.example\.com/.*").respond(
        200, json=_responses_body(upstream_model)
    )
    async with _responses_http_client(is_async) as client:
        kwargs: Final = {
            "model": f"{provider}/{upstream_model}",
            "input": "hello",
            "api_key": "fake-configured-key",
            "api_base": "https://responses.example.com/v1",
            "api_version": "2025-04-01-preview",
            "extra_headers": {
                **caller_authorization_headers,
                "content-type": "application/vnd.example+json",
            },
            "client": client,
        }
        response: Final = await litellm.aresponses(**kwargs) if is_async else litellm.responses(**kwargs)
    assert response.status == "completed"
    assert route.calls[0].request.headers.get_list("authorization") == ["Bearer fake-caller-key"]
    assert route.calls[0].request.headers.get_list("content-type") == ["application/vnd.example+json"]


_STORED_RESPONSE_CALLS: Final = MappingProxyType(
    {
        "get": (litellm.get_responses, litellm.aget_responses, {"response_id": "resp_headers"}),
        "delete": (litellm.delete_responses, litellm.adelete_responses, {"response_id": "resp_headers"}),
        "cancel": (litellm.cancel_responses, litellm.acancel_responses, {"response_id": "resp_headers"}),
        "input_items": (litellm.list_input_items, litellm.alist_input_items, {"response_id": "resp_headers"}),
        "compact": (litellm.compact_responses, litellm.acompact_responses, {"model": "gpt-6-luna", "input": "hello"}),
    }
)


async def _send_stored_response_call(
    respx_mock: respx.MockRouter, is_async: bool, call_name: str, custom_llm_provider: str, authorization_name: str
) -> httpx.Request:
    route: Final = respx_mock.route(url__regex=r"https://responses\.example\.com/.*").respond(
        200, json={**_responses_body("gpt-6-luna"), "deleted": True, "data": [], "has_more": False}
    )
    sync_call, async_call, call_kwargs = _STORED_RESPONSE_CALLS[call_name]
    async with _responses_http_client(is_async) as client:
        kwargs: Final = {
            **call_kwargs,
            "custom_llm_provider": custom_llm_provider,
            "api_key": "fake-configured-key",
            "api_base": "https://responses.example.com/v1",
            "extra_headers": {authorization_name: "Bearer fake-caller-key"},
            "client": client,
        }
        await async_call(**kwargs) if is_async else sync_call(**kwargs)
    return route.calls[0].request


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("call_name", tuple(_STORED_RESPONSE_CALLS))
@pytest.mark.parametrize("authorization_name", ("authorization", "Authorization"))
async def test_stored_response_calls_send_only_the_caller_authorization(
    is_async: bool, call_name: str, authorization_name: str, respx_mock: respx.MockRouter
) -> None:
    request: Final = await _send_stored_response_call(respx_mock, is_async, call_name, "openai", authorization_name)
    assert request.headers.get_list("authorization") == ["Bearer fake-caller-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("call_name", tuple(_STORED_RESPONSE_CALLS))
@pytest.mark.parametrize("authorization_name", ("authorization", "Authorization"))
async def test_chatgpt_stored_response_calls_send_only_the_configured_token_over_a_caller_api_key(
    is_async: bool, call_name: str, authorization_name: str, respx_mock: respx.MockRouter
) -> None:
    request: Final = await _send_stored_response_call(respx_mock, is_async, call_name, "chatgpt", authorization_name)
    assert request.headers.get_list("authorization") == ["Bearer fake-configured-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("call_name", tuple(_STORED_RESPONSE_CALLS))
async def test_responses_after_a_stored_response_call_on_the_same_extra_headers_sends_its_own_key(
    is_async: bool, call_name: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.route(url__regex=r"https://responses\.example\.com/.*").respond(
        200, json={**_responses_body("gpt-6-luna"), "deleted": True, "data": [], "has_more": False}
    )
    reused_extra_headers: Final = {"x-default": "1"}
    sync_call, async_call, call_kwargs = _STORED_RESPONSE_CALLS[call_name]
    async with _responses_http_client(is_async) as client:
        stored_kwargs: Final = {
            **call_kwargs,
            "custom_llm_provider": "openai",
            "api_key": "fake-first-deployment-key",
            "api_base": "https://responses.example.com/v1",
            "extra_headers": reused_extra_headers,
            "client": client,
        }
        await async_call(**stored_kwargs) if is_async else sync_call(**stored_kwargs)
        create_kwargs: Final = {
            "model": "openai/gpt-6-luna",
            "input": "hello",
            "api_key": "fake-second-deployment-key",
            "api_base": "https://responses.example.com/v1",
            "extra_headers": reused_extra_headers,
            "client": client,
        }
        await litellm.aresponses(**create_kwargs) if is_async else litellm.responses(**create_kwargs)
    assert route.calls[-1].request.headers.get_list("authorization") == ["Bearer fake-second-deployment-key"]


_MANTLE_RESPONSES_CALLS: Final = MappingProxyType(
    {
        "create": (litellm.responses, litellm.aresponses),
        "compact": (litellm.compact_responses, litellm.acompact_responses),
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("call_name", tuple(_MANTLE_RESPONSES_CALLS))
@pytest.mark.parametrize(
    "caller_header_names", (("authorization", "openai-project"), ("Authorization", "OpenAI-Project"))
)
@pytest.mark.parametrize(
    ("auth_params", "configured_authorization_prefix"),
    (
        ({"api_key": "fake-configured-key"}, "Bearer fake-configured-key"),
        (
            {"aws_access_key_id": "AKIAFAKEFAKEFAKEFAKE", "aws_secret_access_key": "fake-secret"},
            "AWS4-HMAC-SHA256 Credential=AKIAFAKEFAKEFAKEFAKE/",
        ),
    ),
    ids=("bearer", "sigv4"),
)
async def test_bedrock_mantle_responses_send_only_the_configured_key_and_project_over_caller_headers(
    is_async: bool,
    call_name: str,
    caller_header_names: tuple[str, str],
    auth_params: Mapping[str, str],
    configured_authorization_prefix: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    route: Final = respx_mock.post(url__regex=r"https://responses\.example\.com/.*").respond(
        200, json=_responses_body("openai.gpt-6.1-sol")
    )
    authorization_name, project_name = caller_header_names
    sync_call, async_call = _MANTLE_RESPONSES_CALLS[call_name]
    async with _responses_http_client(is_async) as client:
        kwargs: Final = {
            **auth_params,
            "model": "bedrock_mantle/openai.gpt-6.1-sol",
            "input": "hello",
            "api_base": "https://responses.example.com",
            "aws_region_name": "us-east-1",
            "aws_bedrock_project_id": "proj_configured",
            "extra_headers": {authorization_name: "Bearer fake-caller-key", project_name: "proj_caller"},
            "client": client,
        }
        await async_call(**kwargs) if is_async else sync_call(**kwargs)
    request: Final = route.calls[0].request
    authorization: Final = request.headers.get_list("authorization")
    assert len(authorization) == 1
    assert authorization[0].startswith(configured_authorization_prefix)
    assert request.headers.get_list("openai-project") == ["proj_configured"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_responses_sends_a_bytes_caller_header_value_as_given(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://responses\.example\.com/.*").respond(
        200, json=_responses_body("gpt-6-luna")
    )
    async with _responses_http_client(is_async) as client:
        kwargs: Final = {
            "model": "openai/gpt-6-luna",
            "input": "hello",
            "api_key": "fake-configured-key",
            "api_base": "https://responses.example.com/v1",
            "extra_headers": {"x-trace": b"abc"},
            "client": client,
        }
        await litellm.aresponses(**kwargs) if is_async else litellm.responses(**kwargs)
    assert route.calls[0].request.headers.get_list("x-trace") == ["abc"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_responses_rejects_a_none_caller_header_value(is_async: bool, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url__regex=r"https://responses\.example\.com/.*").respond(
        200, json=_responses_body("gpt-6-luna")
    )
    async with _responses_http_client(is_async) as client:
        kwargs: Final = {
            "model": "openai/gpt-6-luna",
            "input": "hello",
            "api_key": "fake-configured-key",
            "api_base": "https://responses.example.com/v1",
            "extra_headers": {"x-trace": None},
            "client": client,
        }
        with pytest.raises(litellm.InternalServerError, match="Header value must be str or bytes"):
            await litellm.aresponses(**kwargs) if is_async else litellm.responses(**kwargs)
    assert not route.called


_BETA_THE_TABLE_DOES_NOT_LIST: Final = "not-in-the-beta-table-2099-01-01"


def _anthropic_messages_logging_obj():
    from datetime import datetime, timezone

    from litellm.litellm_core_utils.litellm_logging import Logging

    return Logging(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="foundry-beta-row",
        function_id="foundry-beta-row",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("custom_llm_provider", "messages_config", "foundry_api_base", "forwarded_betas"),
    [
        pytest.param(
            "azure_ai",
            "azure_ai",
            "https://my-resource.services.ai.azure.com/anthropic",
            "thinking-binding-controls-2026-08-01",
            id="azure-ai-keeps-dropping-unlisted-betas",
        ),
        pytest.param(
            "openai",
            "pass_through",
            "https://my-resource.services.ai.azure.com/anthropic",
            f"advisor-tool-2026-03-01,thinking-binding-controls-2026-08-01,{_BETA_THE_TABLE_DOES_NOT_LIST}",
            id="messages-pass-through-forwards-as-sent",
        ),
    ],
)
async def test_async_anthropic_messages_handler_picks_the_beta_row_by_deployment_on_a_foundry_api_base(
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: str,
    messages_config: str,
    foundry_api_base: str,
    forwarded_betas: str,
) -> None:
    from litellm import anthropic_beta_headers_manager
    from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig
    from litellm.llms.openai_like.messages.transformation import OpenAILikeAnthropicMessagesConfig

    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    assert _BETA_THE_TABLE_DOES_NOT_LIST not in anthropic_beta_headers_manager._load_beta_headers_config()["azure_ai"]
    configs: Final = {
        "azure_ai": AzureAnthropicMessagesConfig,
        "pass_through": OpenAILikeAnthropicMessagesConfig,
    }
    upstream: Final = _AnthropicMessagesUpstream()

    await BaseLLMHTTPHandler().async_anthropic_messages_handler(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_provider_config=configs[messages_config](),
        anthropic_messages_optional_request_params={"max_tokens": 8},
        custom_llm_provider=custom_llm_provider,
        litellm_params=GenericLiteLLMParams(api_base=foundry_api_base),
        logging_obj=_anthropic_messages_logging_obj(),
        api_key="sk-test",
        api_base=foundry_api_base,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(upstream.respond)),
        kwargs={
            "extra_headers": {
                "anthropic-beta": (
                    f"advisor-tool-2026-03-01,thinking-binding-controls-2026-08-01,{_BETA_THE_TABLE_DOES_NOT_LIST}"
                )
            }
        },
    )

    assert set(",".join(upstream.anthropic_beta).split(",")) == set(forwarded_betas.split(","))


@pytest.mark.asyncio
async def test_first_foundry_request_with_betas_fetches_the_beta_table_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import anthropic_beta_headers_manager, anthropic_beta_headers_url
    from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig

    monkeypatch.delenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", raising=False)
    monkeypatch.delenv("LITELLM_OFFLINE_MODE", raising=False)
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    bundled_table: Final = anthropic_beta_headers_manager.GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()
    foundry_api_base: Final = "https://my-resource.services.ai.azure.com/anthropic"
    upstream: Final = _AnthropicMessagesUpstream()

    with respx.mock(assert_all_called=True) as router:
        table_route: Final = router.get(anthropic_beta_headers_url).mock(
            side_effect=lambda request: httpx.Response(
                200, json=bundled_table, headers={"x-fetch-thread": str(threading.get_ident())}
            )
        )
        await BaseLLMHTTPHandler().async_anthropic_messages_handler(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_provider_config=AzureAnthropicMessagesConfig(),
            anthropic_messages_optional_request_params={"max_tokens": 8},
            custom_llm_provider="azure_ai",
            litellm_params=GenericLiteLLMParams(api_base=foundry_api_base),
            logging_obj=_anthropic_messages_logging_obj(),
            api_key="sk-test",
            api_base=foundry_api_base,
            client=AsyncHTTPHandler(transport=httpx.MockTransport(upstream.respond)),
            kwargs={"extra_headers": {"anthropic-beta": "advisor-tool-2026-03-01,compact-2026-01-12"}},
        )

    assert table_route.calls.last.response.headers["x-fetch-thread"] != str(threading.get_ident())
    assert upstream.anthropic_beta == ("compact-2026-01-12",)


@pytest.mark.asyncio
async def test_a_stream_answered_with_one_json_body_is_not_replayed_for_a_provider_that_does_not_opt_in(
    httpx_transport: None,
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.openai.com/v1/responses").respond(json={"error": {"message": "quota exceeded"}})
        stream: Final = await litellm.aresponses(model="openai/gpt-5.5", input="Hello", api_key="fake-key", stream=True)
        with pytest.raises(litellm.exceptions.MidStreamFallbackError, match="before any terminal event"):
            _ = tuple([event async for event in stream])


@pytest.mark.parametrize("with_v2", [False, True])
def test_sync_responses_send_the_params_the_pre_deployment_hook_returned(
    monkeypatch: pytest.MonkeyPatch, with_v2: bool
) -> None:
    seen: Final[list[str]] = []

    class TemperatureRewriter(CustomLogger):
        async def async_pre_call_deployment_hook(
            self, kwargs: dict[str, object], call_type: CallTypes | None
        ) -> dict[str, object] | None:
            seen.append("legacy")
            return {**kwargs, "temperature": 0.25}

    class Gate(CustomLoggerV2):
        @on(Hook.pre_deployment_call, may_abort=True)
        async def gate(self, view: object, ctx: CallContext[object]) -> None:
            seen.append("v2")

    monkeypatch.setattr(litellm, "callbacks", [*([Gate()] if with_v2 else []), TemperatureRewriter()])
    logging_obj: Final = Mock()
    logging_obj.dynamic_success_callbacks = []

    _, _, _, response_params, _ = BaseLLMHTTPHandler()._run_sync_responses_pre_call_deployment_hook(
        model="gpt-5.5",
        input="hi",
        custom_llm_provider="openai",
        response_api_optional_request_params={"temperature": 1.0},
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
    )

    assert response_params["temperature"] == 0.25
    assert seen == (["v2", "legacy"] if with_v2 else ["legacy"])


@pytest.mark.parametrize("with_v2", [False, True])
def test_sync_responses_run_a_v2_callback_pre_deployment_hook_without_any_legacy_override(
    monkeypatch: pytest.MonkeyPatch, with_v2: bool
) -> None:
    seen: Final[list[object]] = []

    class Gate(CustomLoggerV2):
        @on(Hook.pre_deployment_call, reads={Field.model}, may_abort=True)
        async def gate(self, view: object, ctx: CallContext[object]) -> None:
            seen.append(getattr(view, "model"))  # noqa: B009  # the view's declared field

    monkeypatch.setattr(litellm, "callbacks", [CustomLogger(), *([Gate()] if with_v2 else [])])
    logging_obj: Final = Mock()
    logging_obj.dynamic_success_callbacks = []
    params: Final[dict[str, object]] = {"temperature": 1.0}

    _, _, _, response_params, _ = BaseLLMHTTPHandler()._run_sync_responses_pre_call_deployment_hook(
        model="gpt-5.5",
        input="hi",
        custom_llm_provider="openai",
        response_api_optional_request_params=params,
        litellm_params=GenericLiteLLMParams(),
        logging_obj=logging_obj,
    )

    assert seen == (["gpt-5.5"] if with_v2 else [])
    assert response_params["temperature"] == 1.0


class _GeminiImageUpstream:
    def __init__(self, failing_request: int | None = None, prompt_tokens: int = 8) -> None:
        self.failing_request: Final = failing_request
        self.prompt_tokens: Final = prompt_tokens
        self.bodies: Final[
            list[Mapping[str, object]]
        ] = []  # mutable-ok: records each upstream request the handler sends
        self.wire_bodies: Final[list[bytes]] = []  # mutable-ok: retains the actual HTTP request buffers

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        self.wire_bodies.append(request.content)
        if len(self.bodies) == self.failing_request:
            return httpx.Response(429, json={"error": {"message": "quota exceeded"}}, request=request)
        if request.url.path.endswith(":predict"):
            return httpx.Response(200, request=request, json={"predictions": [{"bytesBase64Encoded": "image-1"}]})
        return httpx.Response(
            200,
            request=request,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"inlineData": {"mimeType": "image/png", "data": f"image-{len(self.bodies)}"}}]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": self.prompt_tokens,
                    "candidatesTokenCount": 1120,
                    "totalTokenCount": self.prompt_tokens + 1120,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": self.prompt_tokens}],
                    "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
                },
            },
        )

    def client(self, is_async: bool) -> HTTPHandler | AsyncHTTPHandler:
        if not is_async:
            return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(self.respond)))
        handler: Final = AsyncHTTPHandler()
        handler.client = httpx.AsyncClient(transport=httpx.MockTransport(self.respond))
        return handler


def _gemini_image_log(
    route: str, model: str = "gemini-3.1-flash-lite-image", priced_as: str = "gemini"
) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model=model,
        messages=[],
        stream=False,
        call_type="image_generation" if route == "generation" else "image_edit",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="gemini-image-fan-out",
        function_id="gemini-image-fan-out",
    )
    logging_obj.update_environment_variables(
        model=model, optional_params={}, litellm_params={}, custom_llm_provider=priced_as
    )
    return logging_obj


async def _gemini_images(
    upstream: _GeminiImageUpstream,
    route: str,
    is_async: bool,
    openai_params: dict[str, object],
    logging_obj: LiteLLMLoggingObj | None = None,
    model: str = "gemini-3.1-flash-lite-image",
) -> ImageResponse:
    logging_obj = logging_obj or _gemini_image_log(route, model)  # rebind-ok: tests that do not read the log
    if route == "edit":
        edit_config: Final = GeminiImageEditConfig()
        edited: Final = BaseLLMHTTPHandler().image_edit_handler(
            model=model,
            image=b"\x89PNG\r\n\x1a\n",
            prompt="add a blue circle",
            image_edit_provider_config=edit_config,
            image_edit_optional_request_params=edit_config.map_openai_params(openai_params, model, drop_params=False),
            custom_llm_provider="gemini",
            litellm_params=GenericLiteLLMParams(api_key="test-key"),
            logging_obj=logging_obj,
            timeout=30,
            client=upstream.client(is_async),
            _is_async=is_async,
        )
        return await edited if inspect.isawaitable(edited) else edited
    generation_config: Final = GoogleImageGenConfig()
    generated: Final = BaseLLMHTTPHandler().image_generation_handler(
        model=model,
        prompt="a lighthouse",
        image_generation_provider_config=generation_config,
        image_generation_optional_request_params=generation_config.map_openai_params(
            openai_params, {}, model, drop_params=False
        ),
        custom_llm_provider="gemini",
        litellm_params={"api_key": "test-key"},
        logging_obj=logging_obj,
        timeout=30,
        client=upstream.client(is_async),
        _is_async=is_async,
        api_key="test-key",
    )
    return await generated if inspect.isawaitable(generated) else generated


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.asyncio
async def test_vertex_image_edit_sends_replayable_bounded_body_without_changing_logging(is_async: bool, n: int) -> None:
    upstream: Final = _GeminiImageUpstream()
    model: Final = "gemini-3.1-flash-image"
    config: Final = VertexAIGeminiImageEditConfig()
    prompt: Final = 'add a café sign saying "open"'
    image: Final = b"\x89PNG\r\n\x1a\n" + b"x" * (1024 * 1024)
    logging_obj: Final = _gemini_image_log("edit", model, priced_as="vertex_ai")
    encoded_image: Final = base64.b64encode(image).decode("ascii")
    expected: Final = json.dumps(
        {
            "contents": {
                "role": "USER",
                "parts": [
                    {"inlineData": {"mimeType": "image/png", "data": encoded_image}},
                    {"text": prompt},
                ],
            },
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }
    )

    def verify_stream(request: httpx.Request, chunks: Sequence[bytes]) -> None:
        assert request.headers["content-length"] == str(len(expected))
        assert "transfer-encoding" not in request.headers
        assert b"".join(chunks) == expected.encode()
        assert max(map(len, chunks)) <= 1024 * 1024

    def check_sync(request: httpx.Request) -> None:
        assert isinstance(request.stream, httpx.SyncByteStream)
        verify_stream(request, tuple(request.stream))

    async def check_async(request: httpx.Request) -> None:
        assert isinstance(request.stream, httpx.AsyncByteStream)
        verify_stream(request, [chunk async for chunk in request.stream])

    client: Final = upstream.client(is_async)
    if isinstance(client, AsyncHTTPHandler):
        client.client.event_hooks = {"request": [check_async]}
    else:
        client.client.event_hooks = {"request": [check_sync]}

    edited: Final = BaseLLMHTTPHandler().image_edit_handler(
        model=model,
        image=image,
        prompt=prompt,
        image_edit_provider_config=config,
        image_edit_optional_request_params={"n": n},
        custom_llm_provider="vertex_ai",
        litellm_params=GenericLiteLLMParams(
            api_base="https://vertex.test/edit:generateContent",
            vertex_project="image-test",
            vertex_location="us-central1",
        ),
        logging_obj=logging_obj,
        timeout=30,
        client=client,
        _is_async=is_async,
    )
    response: Final = await edited if inspect.isawaitable(edited) else edited

    assert sorted(image.b64_json for image in response.data) == [f"image-{i + 1}" for i in range(n)]
    assert upstream.wire_bodies == [expected.encode()] * n
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == (expected if is_async else [])


@pytest.mark.parametrize("route", ["generation", "edit"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_gemini_image_n_returns_n_images_from_n_single_image_requests(route: str, is_async: bool) -> None:
    upstream: Final = _GeminiImageUpstream()

    response: Final = await _gemini_images(upstream, route, is_async, {"n": 3})

    assert sorted(image.b64_json for image in response.data) == ["image-1", "image-2", "image-3"]
    assert [body["generationConfig"].get("candidateCount") for body in upstream.bodies] == [None, None, None]
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.total_tokens) == (
        3 * 8,
        3 * 1120,
        3 * 1128,
    )
    assert response.usage.input_tokens_details.text_tokens == 3 * 8
    assert response.model_dump()["usage"]["output_tokens_details"]["image_tokens"] == 3 * 1120


@pytest.mark.parametrize("route", ["generation", "edit"])
@pytest.mark.parametrize("openai_params", [{}, {"n": 1}])
@pytest.mark.asyncio
async def test_gemini_image_without_multiple_n_sends_one_request(route: str, openai_params: dict[str, object]) -> None:
    upstream: Final = _GeminiImageUpstream()

    response: Final = await _gemini_images(upstream, route, True, openai_params)

    assert [image.b64_json for image in response.data] == ["image-1"]
    assert len(upstream.bodies) == 1


@pytest.mark.parametrize("route", ["generation", "edit"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_gemini_image_n_above_the_cap_is_rejected_before_any_upstream_request(route: str, is_async: bool) -> None:
    upstream: Final = _GeminiImageUpstream()

    with pytest.raises(litellm.BadRequestError, match="maximum of") as raised:
        await _gemini_images(upstream, route, is_async, {"n": MAX_IMAGE_FAN_OUT_REQUESTS + 1})

    assert raised.value.status_code == 400
    assert upstream.bodies == []


@pytest.mark.parametrize("route", ["generation", "edit"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_gemini_image_fan_out_bills_the_served_images_when_one_request_fails(route: str, is_async: bool) -> None:
    upstream: Final = _GeminiImageUpstream(failing_request=2)
    logging_obj: Final = _gemini_image_log(route)

    with pytest.raises(BaseLLMException) as raised:
        await _gemini_images(upstream, route, is_async, {"n": 3}, logging_obj)

    assert raised.value.status_code == 429
    assert len(upstream.bodies) == 3
    billed: Final = logging_obj.model_call_details["combined_usage_object"]
    assert (billed.prompt_tokens, billed.completion_tokens, billed.total_tokens) == (2 * 8, 2 * 1120, 2 * 1128)
    assert logging_obj.model_call_details["response_cost"] > 0


@pytest.mark.parametrize("route", ["generation", "edit"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_gemini_image_fan_out_prices_each_request_on_its_own_tokens(route: str, is_async: bool) -> None:
    """Three 150k-token calls sum past the Vertex 200k pricing tier that no single call reached."""
    tiered_model: Final = "gemini-3-pro-image"

    async def cost(n: int) -> float:
        logging_obj: Final = _gemini_image_log(route, tiered_model, priced_as="vertex_ai")
        response: Final = await _gemini_images(
            _GeminiImageUpstream(prompt_tokens=150_000), route, is_async, {"n": n}, logging_obj, tiered_model
        )
        return logging_obj.response_cost_calculator(result=response) or 0.0

    one_image: Final = await cost(1)

    assert one_image > 0
    assert await cost(3) == pytest.approx(3 * one_image)


@pytest.mark.parametrize("route", ["generation", "edit"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_gemini_image_fan_out_charges_the_fixed_margin_once_per_caller_request(
    route: str, is_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cost(n: int) -> float:
        logging_obj: Final = _gemini_image_log(route)
        response: Final = await _gemini_images(_GeminiImageUpstream(), route, is_async, {"n": n}, logging_obj)
        return logging_obj.response_cost_calculator(result=response) or 0.0

    one_image_without_margin: Final = await cost(1)
    monkeypatch.setattr(litellm, "cost_margin_config", {"gemini": {"percentage": 0.1, "fixed_amount": 0.5}})

    assert one_image_without_margin > 0
    assert await cost(3) == pytest.approx(3 * one_image_without_margin * 1.1 + 0.5)


def test_merged_image_response_keeps_billing_metadata_without_sharing_it_with_the_first_response() -> None:
    def served(image: str) -> ImageResponse:
        response: Final = ImageResponse(data=[ImageObject(b64_json=image)])
        response.hidden_params = {"provider_specific_fields": {"traffic_type": "ON_DEMAND"}}
        return response

    first: Final = served("image-1")
    merged: Final = merge_image_responses([first, served("image-2")])
    merged.hidden_params["response_cost"] = 1.0

    assert merged.hidden_params["provider_specific_fields"] == {"traffic_type": "ON_DEMAND"}
    assert "response_cost" not in first.hidden_params
    assert "response_cost" not in ImageResponse(data=[]).hidden_params


_WIRE_REJECTION: Final = json.dumps(
    {"error": {"message": "wire says no", "type": "invalid_request_error", "param": "model", "code": "nope"}},
    separators=(",", ":"),
).encode()
_WIRE_RATE_LIMIT: Final = b'{"error":{"message":"slow down","type":"tokens","code":"rate_limit_exceeded"}}'
_WIRE_GUARDRAIL_BLOCK: Final = json.dumps(
    {
        "error": {
            "message": "Blocked by guardrail",
            "type": "None",
            "param": "None",
            "code": "400",
            "provider_specific_fields": {"guardrail_name": "block-secret-project"},
        }
    },
    separators=(",", ":"),
).encode()
_WIRE_SECRET: Final = "sk-wire-secret-value"


class _UnreadWireBody(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, content: bytes) -> None:
        self._content = content

    def __iter__(self):
        yield self._content

    async def __aiter__(self):
        yield self._content


def _replying(status_code: int, content: bytes, headers: Mapping[str, str] | None = None) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(status_code, content=content, headers=headers))


def _replying_unread(status_code: int, content: bytes) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(status_code, stream=_UnreadWireBody(content)))


def _sync_client(transport: httpx.MockTransport) -> HTTPHandler:
    handler: Final = HTTPHandler()
    handler.client = httpx.Client(transport=transport)
    return handler


def _async_client(transport: httpx.MockTransport) -> AsyncHTTPHandler:
    handler: Final = AsyncHTTPHandler()
    handler.client = httpx.AsyncClient(transport=transport)
    return handler


_RESPONSES_REJECTIONS: Final = (
    ("openai/gpt-5.6", _WIRE_REJECTION),
    ("litellm_proxy/gpt-5.6", _WIRE_REJECTION),
    ("litellm_proxy/gpt-5.6", _WIRE_GUARDRAIL_BLOCK),
)


@pytest.mark.parametrize(("model", "wire_body"), _RESPONSES_REJECTIONS)
def test_responses_error_exposes_the_provider_reply(model: str, wire_body: bytes):
    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.responses(
            model=model,
            input="hi",
            api_key=_WIRE_SECRET,
            api_base="https://provider.example/v1",
            client=_sync_client(_replying(400, wire_body)),
        )

    assert caught.value.response.status_code == 400
    assert caught.value.response.text == wire_body.decode()
    assert caught.value.response.json() == json.loads(wire_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "wire_body"), _RESPONSES_REJECTIONS)
async def test_aresponses_error_exposes_the_provider_reply(model: str, wire_body: bytes):
    with pytest.raises(litellm.BadRequestError) as caught:
        await litellm.aresponses(
            model=model,
            input="hi",
            api_key=_WIRE_SECRET,
            api_base="https://provider.example/v1",
            client=_async_client(_replying(400, wire_body)),
        )

    assert caught.value.response.status_code == 400
    assert caught.value.response.text == wire_body.decode()
    assert caught.value.response.json() == json.loads(wire_body)


@pytest.mark.parametrize("model", ["openai/gpt-5.6", "litellm_proxy/gpt-5.6"])
def test_streaming_responses_error_is_mapped_and_exposes_the_unread_provider_reply(model: str):
    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.responses(
            model=model,
            input="hi",
            stream=True,
            api_key=_WIRE_SECRET,
            api_base="https://provider.example/v1",
            client=_sync_client(_replying_unread(400, _WIRE_REJECTION)),
        )

    assert caught.value.status_code == 400
    assert caught.value.response.json() == json.loads(_WIRE_REJECTION)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["openai/gpt-5.6", "litellm_proxy/gpt-5.6"])
async def test_async_streaming_responses_error_is_mapped_and_exposes_the_unread_provider_reply(model: str):
    with pytest.raises(litellm.BadRequestError) as caught:
        await litellm.aresponses(
            model=model,
            input="hi",
            stream=True,
            api_key=_WIRE_SECRET,
            api_base="https://provider.example/v1",
            client=_async_client(_replying_unread(400, _WIRE_REJECTION)),
        )

    assert caught.value.status_code == 400
    assert caught.value.response.json() == json.loads(_WIRE_REJECTION)


def test_shared_handler_chat_error_exposes_the_provider_reply():
    with pytest.raises(litellm.RateLimitError) as caught:
        litellm.completion(
            model="groq/llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "hi"}],
            api_key=_WIRE_SECRET,
            client=_sync_client(_replying(429, _WIRE_RATE_LIMIT)),
            max_retries=0,
        )

    assert caught.value.response.status_code == 429
    assert caught.value.response.json() == json.loads(_WIRE_RATE_LIMIT)


@pytest.mark.asyncio
async def test_shared_handler_async_chat_error_exposes_the_provider_reply():
    with pytest.raises(litellm.RateLimitError) as caught:
        await litellm.acompletion(
            model="groq/llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "hi"}],
            api_key=_WIRE_SECRET,
            client=_async_client(_replying(429, _WIRE_RATE_LIMIT)),
            max_retries=0,
        )

    assert caught.value.response.status_code == 429
    assert caught.value.response.json() == json.loads(_WIRE_RATE_LIMIT)


def test_shared_handler_streaming_chat_error_exposes_the_unread_provider_reply():
    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.completion(
            model="groq/llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            api_key=_WIRE_SECRET,
            client=_sync_client(_replying_unread(400, _WIRE_REJECTION)),
            max_retries=0,
        )

    assert caught.value.response.json() == json.loads(_WIRE_REJECTION)


def test_provider_reply_on_an_error_never_carries_the_outbound_credentials():
    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.responses(
            model="openai/gpt-5.6",
            input="hi",
            api_key=_WIRE_SECRET,
            api_base="https://provider.example/v1",
            client=_sync_client(_replying(400, _WIRE_REJECTION)),
        )

    reply: Final = caught.value.response
    assert reply.json() == json.loads(_WIRE_REJECTION)
    assert "authorization" not in reply.request.headers
    assert _WIRE_SECRET not in repr(reply.request.headers.raw)
    assert _WIRE_SECRET not in str(reply.request.url)
    assert reply.request.content == b""


def test_provider_reply_decodes_with_the_charset_the_provider_declared():
    wire_text: Final = '{"error":{"message":"caf\u00e9 ferm\u00e9"}}'

    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.responses(
            model="openai/gpt-5.6",
            input="hi",
            api_key=_WIRE_SECRET,
            api_base="https://provider.example/v1",
            client=_sync_client(
                _replying(400, wire_text.encode("latin-1"), {"content-type": "application/json; charset=latin-1"})
            ),
        )

    assert caught.value.response.text == wire_text


def _rejected_call(wire_body: bytes = _WIRE_REJECTION) -> httpx.HTTPStatusError:
    request: Final = httpx.Request(
        "POST", "https://provider.example/v1/chat", headers={"authorization": f"Bearer {_WIRE_SECRET}"}
    )
    return httpx.HTTPStatusError(
        "rejected", request=request, response=httpx.Response(400, content=wire_body, request=request)
    )


def test_handle_error_without_a_provider_config_keeps_the_provider_reply():
    with pytest.raises(BaseLLMException) as caught:
        BaseLLMHTTPHandler()._handle_error(e=_rejected_call(), provider_config=None)

    assert caught.value.response.json() == json.loads(_WIRE_REJECTION)
    assert "authorization" not in caught.value.response.request.headers


def test_handle_error_keeps_the_provider_reply_when_the_config_raises_its_error():
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    with pytest.raises(BaseLLMException) as caught:
        BaseLLMHTTPHandler()._handle_error(e=_rejected_call(), provider_config=OpenAIResponsesAPIConfig())

    assert caught.value.response.json() == json.loads(_WIRE_REJECTION)


def test_handle_error_fills_only_a_response_the_provider_config_left_empty():
    populated: Final = httpx.Response(
        418, content=b"from the config", request=httpx.Request("POST", "https://provider.example/v1/chat")
    )

    class _ConfigWithItsOwnResponse:
        def __init__(self, response: httpx.Response | None) -> None:
            self._response = response

        def get_error_class(self, error_message: str, status_code: int, headers: object) -> BaseLLMException:
            return BaseLLMException(status_code=status_code, message=error_message, response=self._response)

    with pytest.raises(BaseLLMException) as left_empty:
        BaseLLMHTTPHandler()._handle_error(e=_rejected_call(), provider_config=_ConfigWithItsOwnResponse(None))
    with pytest.raises(BaseLLMException) as already_populated:
        BaseLLMHTTPHandler()._handle_error(e=_rejected_call(), provider_config=_ConfigWithItsOwnResponse(populated))

    assert left_empty.value.response.json() == json.loads(_WIRE_REJECTION)
    assert already_populated.value.response is populated


def test_handle_error_attaches_only_a_provider_reply_that_has_a_body():
    with pytest.raises(BaseLLMException) as with_body:
        BaseLLMHTTPHandler()._handle_error(e=_rejected_call(), provider_config=None)
    with pytest.raises(BaseLLMException) as without_body:
        BaseLLMHTTPHandler()._handle_error(e=_rejected_call(wire_body=b""), provider_config=None)

    assert with_body.value.response.json() == json.loads(_WIRE_REJECTION)
    assert without_body.value.status_code == 400
    assert without_body.value.response.text == ""
    assert without_body.value.response.request.url == "https://docs.litellm.ai/docs"


def test_handle_error_keeps_the_status_a_provider_config_remapped():
    wire_body: Final = b'{"base_resp":{"status_code":1000,"status_msg":"record not found"}}'
    request: Final = httpx.Request("GET", "https://provider.example/v1/query/video_generation")
    rejected: Final = httpx.HTTPStatusError(
        "rejected", request=request, response=httpx.Response(500, content=wire_body, request=request)
    )

    with pytest.raises(BaseLLMException) as caught:
        BaseLLMHTTPHandler()._handle_error(e=rejected, provider_config=MinimaxVideoConfig())

    assert caught.value.status_code == 400
    assert caught.value.response.status_code == 400
    assert caught.value.response.content == wire_body


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_S3_CANONICAL_REQUEST: Final = (
    f"PUT\n/qa-bucket/batch.jsonl\n\nhost:s3.us-west-2.amazonaws.com\nx-amz-security-token:{_AWS_SESSION_TOKEN}\n\n"
    "host;x-amz-security-token\nUNSIGNED-PAYLOAD"
)
_S3_ACCESS_KEY_ID: Final = "".join(("ASIA", "EXAMPLEKEYID1234"))
_S3_STRING_TO_SIGN: Final = "AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-west-2/s3/aws4_request\n5d672d79"
_S3_SIGNATURE: Final = "9f2c41d0b7e5a3c8"


_S3_REJECTIONS: Final = (
    pytest.param(
        400,
        "<Error><Code>InvalidToken</Code><Message>The provided token is malformed or otherwise invalid.</Message>"
        f"<Token-0>{_AWS_SESSION_TOKEN}</Token-0><RequestId>R1</RequestId></Error>",
        "<Code>InvalidToken</Code>",
        id="invalid_token",
    ),
    pytest.param(
        403,
        "<Error><Code>SignatureDoesNotMatch</Code><Message>The request signature we calculated does not match"
        f"</Message><AWSAccessKeyId>{_S3_ACCESS_KEY_ID}</AWSAccessKeyId><StringToSign>{_S3_STRING_TO_SIGN}"
        f"</StringToSign><SignatureProvided>{_S3_SIGNATURE}</SignatureProvided><StringToSignBytes>"
        f"{_S3_STRING_TO_SIGN.encode().hex(' ')}</StringToSignBytes><CanonicalRequest>{_S3_CANONICAL_REQUEST}"
        f"</CanonicalRequest><CanonicalRequestBytes>{_S3_CANONICAL_REQUEST.encode().hex(' ')}"
        "</CanonicalRequestBytes></Error>",
        "<Code>SignatureDoesNotMatch</Code>",
        id="signature_mismatch",
    ),
)


def _assert_keeps_only_the_aws_error(message: str, kept: str) -> None:
    assert kept in message
    for signing_detail in (_AWS_SESSION_TOKEN, _S3_ACCESS_KEY_ID, _S3_SIGNATURE, "PUT\n/qa-bucket", "AWS4-HMAC-SHA256"):
        assert signing_detail not in message
        assert signing_detail.encode().hex(" ") not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code, s3_rejection, kept", _S3_REJECTIONS)
async def test_a_rejected_bedrock_file_upload_keeps_the_signing_credential_out_of_the_error(
    status_code: int, s3_rejection: str, kept: str
) -> None:
    row: Final = json.dumps(
        {
            "custom_id": "r1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "bedrock/us.anthropic.claude-sonnet-5-6",
                "messages": [{"role": "user", "content": "hi"}],
            },
        }
    ).encode()
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_replying(status_code, s3_rejection.encode()))

    with pytest.raises(MaskedHTTPStatusError) as caught:
        await litellm.acreate_file(
            file=("batch.jsonl", row, "application/jsonl"),
            purpose="batch",
            custom_llm_provider="bedrock",
            s3_bucket_name="qa-bucket",
            aws_region_name="us-west-2",
            aws_access_key_id="AKIDEXAMPLE",
            aws_secret_access_key="test-secret-key",
            aws_session_token=_AWS_SESSION_TOKEN,
            client=client,
        )

    assert caught.value.status_code == status_code
    _assert_keeps_only_the_aws_error(caught.value.message, kept)


@pytest.mark.parametrize(
    "provider_config", [pytest.param(None, id="no_provider_config"), pytest.param(BedrockFilesConfig(), id="bedrock")]
)
@pytest.mark.parametrize("status_code, s3_rejection, kept", _S3_REJECTIONS)
def test_handle_error_keeps_the_signing_credential_out_of_a_bedrock_rejection(
    status_code: int, s3_rejection: str, kept: str, provider_config: BedrockFilesConfig | None
) -> None:
    request: Final = httpx.Request("PUT", "https://s3.us-west-2.amazonaws.com/qa-bucket/batch.jsonl")
    rejected: Final = httpx.HTTPStatusError(
        "rejected", request=request, response=httpx.Response(status_code, text=s3_rejection, request=request)
    )

    with pytest.raises(BaseLLMException) as caught:
        BaseLLMHTTPHandler()._handle_error(e=rejected, provider_config=provider_config)

    assert caught.value.status_code == status_code
    _assert_keeps_only_the_aws_error(caught.value.message, kept)


_PAYLOAD_HASH: Final = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_JSON_SERVICE_CANONICAL_REQUEST: Final = (
    "POST\n/QueryVectors\n\nhost:s3vectors.us-west-2.api.aws\n"
    f"x-amz-security-token:{_AWS_SESSION_TOKEN}\n\nhost;x-amz-security-token\n{_PAYLOAD_HASH}"
)
_JSON_SERVICE_REJECTION: Final = json.dumps(
    {
        "message": "The request signature we calculated does not match the signature you provided.\n\n"
        f"The Canonical String for this request should have been\n'{_JSON_SERVICE_CANONICAL_REQUEST}'\n"
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read",
    (
        pytest.param(
            lambda: litellm.afile_retrieve(file_id=_BATCH_FILE_ID, custom_llm_provider="bedrock"), id="retrieve_file"
        ),
        pytest.param(
            lambda: litellm.afile_content(file_id=_BATCH_FILE_ID, custom_llm_provider="bedrock"), id="file_content"
        ),
    ),
)
@pytest.mark.parametrize("status_code, s3_rejection, kept", _S3_REJECTIONS)
async def test_a_rejected_bedrock_file_read_keeps_the_signing_credential_out_of_the_error(
    read: Callable[[], Awaitable[object]],
    status_code: int,
    s3_rejection: str,
    kept: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", _S3_ACCESS_KEY_ID)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.setenv("AWS_SESSION_TOKEN", _AWS_SESSION_TOKEN)
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "batch-inputs")
    _ = respx_mock.route().mock(return_value=httpx.Response(status_code, content=s3_rejection.encode()))

    with pytest.raises(BaseLLMException) as caught:
        _ = await read()

    assert caught.value.status_code == status_code
    _assert_keeps_only_the_aws_error(caught.value.message, kept)
    _assert_keeps_only_the_aws_error(caught.value.response.text, kept)


def test_an_aws_rejection_the_provider_config_raises_keeps_the_signing_credential_out_of_the_error() -> None:
    request: Final = httpx.Request("POST", "https://s3vectors.us-west-2.api.aws/QueryVectors")
    rejected: Final = httpx.Response(403, content=_JSON_SERVICE_REJECTION.encode(), request=request)

    with pytest.raises(BaseLLMException) as caught:
        BaseLLMHTTPHandler()._raise_for_provider_error_status(
            response=rejected, provider_config=S3VectorsVectorStoreConfig()
        )

    for shown in (caught.value.message, caught.value.response.text):
        assert json.loads(shown)["message"].startswith("The request signature we calculated does not match")
        assert _AWS_SESSION_TOKEN not in shown
        assert _JSON_SERVICE_CANONICAL_REQUEST not in shown


@pytest.mark.parametrize("status_code, s3_rejection, kept", _S3_REJECTIONS)
def test_a_redacted_bedrock_file_rejection_reports_the_length_of_the_body_it_carries(
    status_code: int, s3_rejection: str, kept: str
) -> None:
    request: Final = httpx.Request("GET", "https://qa-bucket.s3.us-west-2.amazonaws.com/batch.jsonl")
    body: Final = s3_rejection.encode()
    rejected: Final = httpx.Response(
        status_code,
        headers={"content-type": "application/xml", "content-length": str(len(body))},
        content=body,
        request=request,
    )

    with pytest.raises(BaseLLMException) as caught:
        BaseLLMHTTPHandler()._raise_for_provider_error_status(response=rejected, provider_config=BedrockFilesConfig())

    reply: Final = caught.value.response
    _assert_keeps_only_the_aws_error(reply.text, kept)
    assert reply.headers["content-length"] == str(len(reply.content))


_CALL_ID_LIMIT: Final = 64
_OVERLONG_FUNCTION_ID: Final = "call_" + "f" * 80
_OVERLONG_CUSTOM_ID: Final = "call_" + "c" * 80
_OPENAI_BASE: Final = "https://api.openai.com/v1"
_CUSTOM_BASE: Final = "https://llm.example.test/v1"
_BRIDGED_MODEL: Final = "openai/responses/gpt-6.2-sol"
_SHORT_FUNCTION_ID: Final = "call_" + "f" * 59
_SHORT_CUSTOM_ID: Final = "call_" + "c" * 59
_DESTINATION_BASES: Final = (
    "https://api.openai.com/v1",
    "https://example.openai.azure.com/openai/v1",
    "https://openrouter.ai/api/v1",
    "http://127.0.0.1:4770/v1",
    "https://llm.example.test/v1",
)


def _tool_items(call_id: str) -> list[dict[str, object]]:
    return [
        {"type": "function_call", "call_id": call_id, "name": "get_weather", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": "sunny"},
    ]


def _custom_tool_items(call_id: str) -> list[dict[str, object]]:
    return [
        {"type": "custom_tool_call", "call_id": call_id, "name": "apply_patch", "input": "*** Begin Patch"},
        {"type": "custom_tool_call_output", "call_id": call_id, "output": "applied"},
    ]


def _overlong_tool_history() -> list[dict[str, object]]:
    return [*_tool_items(_OVERLONG_FUNCTION_ID), *_custom_tool_items(_OVERLONG_CUSTOM_ID)]


def _logging_obj(*, bridged: bool) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-6.2-sol",
        messages=[],
        stream=False,
        call_type=(CallTypes.completion if bridged else CallTypes.responses).value,
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-id-bounds",
        function_id="call-id-bounds",
    )
    logging_obj.update_environment_variables(
        model="gpt-6.2-sol", optional_params={}, litellm_params={}, custom_llm_provider="openai"
    )
    if bridged:
        logging_obj.record_bridged_chat_request({}, {})
    return logging_obj


def _dispatched_input(input_items: list[dict[str, object]], api_base: str, *, bridged: bool) -> list[object]:
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    sent: Final = _SentRequestRecorder()
    with httpx.Client(transport=httpx.MockTransport(sent.respond)) as http_client:
        BaseLLMHTTPHandler().response_api_handler(
            model="gpt-6.2-sol",
            input=input_items,
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            response_api_optional_request_params={},
            custom_llm_provider="openai",
            litellm_params=GenericLiteLLMParams(api_key="sk-test", api_base=api_base),
            logging_obj=_logging_obj(bridged=bridged),
            client=HTTPHandler(client=http_client),
        )
    sent_input: Final = sent.body["input"]
    assert isinstance(sent_input, list), sent.body
    return sent_input


@pytest.mark.parametrize("api_base", _DESTINATION_BASES)
def test_a_bridged_dispatch_bounds_overlong_call_ids_whatever_the_destination(api_base: str) -> None:
    original: Final = _overlong_tool_history()
    snapshot: Final = json.loads(json.dumps(original))

    sent: Final = _dispatched_input(original, api_base, bridged=True)

    function_id: Final = sent[0]["call_id"]
    custom_id: Final = sent[2]["call_id"]
    assert isinstance(function_id, str) and len(function_id) <= _CALL_ID_LIMIT, sent
    assert isinstance(custom_id, str) and len(custom_id) <= _CALL_ID_LIMIT and custom_id != function_id, sent
    assert sent == [*_tool_items(function_id), *_custom_tool_items(custom_id)], sent
    assert original == snapshot, "the caller's input must not be mutated"


@pytest.mark.parametrize("api_base", [_OPENAI_BASE, _CUSTOM_BASE])
def test_a_native_responses_dispatch_keeps_overlong_call_ids(api_base: str) -> None:
    assert _dispatched_input(_overlong_tool_history(), api_base, bridged=False) == _overlong_tool_history()


@pytest.mark.parametrize(("length", "bounded"), [(64, False), (65, True)])
def test_a_bridged_dispatch_bounds_call_ids_only_past_64_chars(length: int, bounded: bool) -> None:
    call_id: Final = "call_" + "a" * (length - 5)

    sent: Final = _dispatched_input(_tool_items(call_id), _OPENAI_BASE, bridged=True)

    sent_id: Final = sent[0]["call_id"]
    assert isinstance(sent_id, str) and len(sent_id) <= _CALL_ID_LIMIT, sent
    assert sent == _tool_items(sent_id), sent
    assert (sent_id != call_id) is bounded, sent


def test_a_bridged_dispatch_never_reuses_a_short_call_id_already_in_the_request() -> None:
    colliding_short_id: Final = hashlib.sha256(_OVERLONG_FUNCTION_ID.encode()).hexdigest()
    in_order: Final = [*_tool_items(_OVERLONG_FUNCTION_ID), *_tool_items(colliding_short_id)]
    reordered: Final = in_order[::-1]

    sent: Final = _dispatched_input(in_order, _OPENAI_BASE, bridged=True)
    sent_reordered: Final = _dispatched_input(reordered, _OPENAI_BASE, bridged=True)

    bounded: Final = sent[0]["call_id"]
    assert isinstance(bounded, str) and len(bounded) <= _CALL_ID_LIMIT and bounded != colliding_short_id, sent
    assert sent == [*_tool_items(bounded), *_tool_items(colliding_short_id)], sent
    assert sent_reordered == sent[::-1], "the mapping must not depend on item order"


def test_a_bridged_dispatch_keeps_overlong_ids_sharing_a_prefix_distinct_and_paired() -> None:
    prefix: Final = "call_" + "p" * 75
    original: Final = list(chain.from_iterable(_tool_items(prefix + suffix) for suffix in ("_a", "_b", "_c")))

    sent: Final = _dispatched_input(original, _OPENAI_BASE, bridged=True)

    bounded: Final = [item["call_id"] for item in sent[::2]]
    assert len(set(bounded)) == 3, bounded
    assert all(isinstance(call_id, str) and len(call_id) <= _CALL_ID_LIMIT for call_id in bounded), bounded
    assert sent == list(chain.from_iterable(_tool_items(call_id) for call_id in bounded)), sent


def _chat_tool_turn(
    function_id: str = _OVERLONG_FUNCTION_ID, custom_id: str = _OVERLONG_CUSTOM_ID
) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Weather, then patch."},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": function_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
                {"id": custom_id, "type": "custom", "custom": {"name": "apply_patch", "input": "*** Begin Patch"}},
            ],
        },
        {"role": "tool", "tool_call_id": function_id, "content": "sunny"},
        {"role": "tool", "tool_call_id": custom_id, "content": "applied"},
    ]


_ANSWER_MESSAGE: Final = {
    "type": "message",
    "id": "msg_bridged",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
}


def _completed_responses_body() -> dict[str, object]:
    return {
        "id": "resp_bridged",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-6.2-sol",
        "output": [_ANSWER_MESSAGE],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def _sse_events() -> tuple[Mapping[str, object], ...]:
    return (
        {
            "type": "response.created",
            "response": {**_completed_responses_body(), "status": "in_progress", "output": []},
        },
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**_ANSWER_MESSAGE, "status": "in_progress", "content": []},
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg_bridged",
            "output_index": 0,
            "content_index": 0,
            "delta": "Done.",
        },
        {"type": "response.output_item.done", "output_index": 0, "item": _ANSWER_MESSAGE},
        {"type": "response.completed", "response": _completed_responses_body()},
    )


def _upstream_answer(stream: bool) -> httpx.Response:
    if not stream:
        return httpx.Response(200, json=_completed_responses_body())
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _sse_events())
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def _upstream_answer_in_the_requested_mode(request: httpx.Request) -> httpx.Response:
    return _upstream_answer(json.loads(request.content).get("stream") is True)


def _answer_text(response: object) -> str:
    assert isinstance(response, ModelResponse), response
    content: Final = response.choices[0].message.content
    assert isinstance(content, str), response
    return content


def _sync_answer(api_base: str, *, stream: bool) -> str:
    response: Final = litellm.completion(
        model=_BRIDGED_MODEL, messages=_chat_tool_turn(), api_base=api_base, api_key="sk-test", stream=stream
    )
    if not stream:
        return _answer_text(response)
    assert isinstance(response, CustomStreamWrapper), response
    return _streamed_text(list(response))


def _sent_tool_call_ids(request: httpx.Request) -> list[tuple[object, object]]:
    sent_input: Final = json.loads(request.content)["input"]
    return [(item["type"], item["call_id"]) for item in sent_input if "call_id" in item]


def _assert_bounded_and_paired(sent: list[tuple[object, object]]) -> None:
    function_id: Final = sent[0][1]
    custom_id: Final = sent[1][1]
    assert sent == [
        ("function_call", function_id),
        ("custom_tool_call", custom_id),
        ("function_call_output", function_id),
        ("custom_tool_call_output", custom_id),
    ], sent
    assert isinstance(function_id, str) and len(function_id) <= _CALL_ID_LIMIT, sent
    assert isinstance(custom_id, str) and len(custom_id) <= _CALL_ID_LIMIT and custom_id != function_id, sent


def _without_call_id(item: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in item.items() if key != "call_id"}


def _input_without_call_ids(request: httpx.Request) -> list[Mapping[str, object]]:
    return [_without_call_id(item) for item in json.loads(request.content)["input"]]


@pytest.fixture
def no_ambient_openai_base(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "api_base", None)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_BASE", "LITELLM_PROXY_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_a_sync_bridged_chat_completion_bounds_ids_the_same_way_for_openai_and_a_custom_host(
    respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    official: Final = respx_mock.route(host="api.openai.com").mock(return_value=_upstream_answer(False))
    custom: Final = respx_mock.route(host="llm.example.test").mock(return_value=_upstream_answer(False))

    answers: Final = [_sync_answer(base, stream=False) for base in (_OPENAI_BASE, _CUSTOM_BASE)]

    assert answers == ["Done.", "Done."]
    _assert_bounded_and_paired(_sent_tool_call_ids(official.calls.last.request))
    assert _sent_tool_call_ids(custom.calls.last.request) == _sent_tool_call_ids(official.calls.last.request)


def test_a_sync_streamed_bridged_chat_completion_bounds_ids_the_same_way_for_openai_and_a_custom_host(
    respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    official: Final = respx_mock.route(host="api.openai.com").mock(return_value=_upstream_answer(True))
    custom: Final = respx_mock.route(host="llm.example.test").mock(return_value=_upstream_answer(True))

    texts: Final = [_sync_answer(base, stream=True) for base in (_OPENAI_BASE, _CUSTOM_BASE)]

    assert texts == ["Done.", "Done."]
    _assert_bounded_and_paired(_sent_tool_call_ids(official.calls.last.request))
    assert _sent_tool_call_ids(custom.calls.last.request) == _sent_tool_call_ids(official.calls.last.request)


async def _async_answer(api_base: str, stream: bool) -> str:
    response: Final = await litellm.acompletion(
        model=_BRIDGED_MODEL, messages=_chat_tool_turn(), api_base=api_base, api_key="sk-test", stream=stream
    )
    if not stream:
        return _answer_text(response)
    assert isinstance(response, CustomStreamWrapper), response
    return _streamed_text([chunk async for chunk in response])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_an_async_bridged_chat_completion_bounds_ids_the_same_way_for_openai_and_a_custom_host(
    stream: bool, respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    official: Final = respx_mock.route(host="api.openai.com").mock(return_value=_upstream_answer(stream))
    custom: Final = respx_mock.route(host="llm.example.test").mock(return_value=_upstream_answer(stream))

    answers: Final = (await _async_answer(_OPENAI_BASE, stream), await _async_answer(_CUSTOM_BASE, stream))

    assert answers == ("Done.", "Done.")
    _assert_bounded_and_paired(_sent_tool_call_ids(official.calls.last.request))
    assert _sent_tool_call_ids(custom.calls.last.request) == _sent_tool_call_ids(official.calls.last.request)


def _completion_with_endpoint_set_by(mechanism: str, base: str, monkeypatch: pytest.MonkeyPatch) -> object:
    import openai

    request: Final = {"model": _BRIDGED_MODEL, "messages": _chat_tool_turn(), "api_key": "sk-test"}
    match mechanism:
        case "base_url":
            return litellm.completion(**request, base_url=base)
        case "litellm.api_base":
            monkeypatch.setattr(litellm, "api_base", base)
            return litellm.completion(**request)
        case "OPENAI_BASE_URL" | "OPENAI_API_BASE":
            monkeypatch.setenv(mechanism, base)
            return litellm.completion(**request)
        case "openai_client":
            with openai.OpenAI(api_key="sk-test", base_url=base) as client:
                return litellm.completion(**request, client=client)
        case _:
            raise AssertionError(mechanism)


@pytest.mark.parametrize(
    "mechanism", ["base_url", "litellm.api_base", "OPENAI_BASE_URL", "OPENAI_API_BASE", "openai_client"]
)
@pytest.mark.parametrize(("base", "host"), [(_OPENAI_BASE, "api.openai.com"), (_CUSTOM_BASE, "llm.example.test")])
def test_every_way_of_setting_the_endpoint_still_bounds_bridged_call_ids(
    mechanism: str, base: str, host: str, respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    upstream: Final = respx_mock.route(host=host).mock(return_value=_upstream_answer(False))

    assert _answer_text(_completion_with_endpoint_set_by(mechanism, base, no_ambient_openai_base)) == "Done."
    _assert_bounded_and_paired(_sent_tool_call_ids(upstream.calls.last.request))


class _ResponsesApiBaseOverride(CustomLogger):
    def __init__(self, api_base: str) -> None:
        super().__init__()
        self.api_base = api_base

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if call_type not in (CallTypes.responses, CallTypes.aresponses):
            return None
        return {**kwargs, "api_base": self.api_base}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_deployment_hook_that_reroutes_a_bridged_call_still_gets_bounded_call_ids(
    mode: str, respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    no_ambient_openai_base.setattr(litellm, "callbacks", [_ResponsesApiBaseOverride(_CUSTOM_BASE)])
    upstream: Final = respx_mock.route(host="llm.example.test").mock(return_value=_upstream_answer(False))
    request: Final = {
        "model": _BRIDGED_MODEL,
        "messages": _chat_tool_turn(),
        "api_base": _OPENAI_BASE,
        "api_key": "sk-test",
    }

    response: Final = litellm.completion(**request) if mode == "sync" else asyncio.run(litellm.acompletion(**request))

    assert _answer_text(response) == "Done."
    _assert_bounded_and_paired(_sent_tool_call_ids(upstream.calls.last.request))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_deployment_hook_that_reroutes_a_native_responses_call_keeps_its_call_ids(
    mode: str, respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    no_ambient_openai_base.setattr(litellm, "callbacks", [_ResponsesApiBaseOverride(_CUSTOM_BASE)])
    upstream: Final = respx_mock.route(host="llm.example.test").mock(return_value=_upstream_answer(False))
    request: Final = {
        "model": "openai/gpt-6.2-sol",
        "input": _overlong_tool_history(),
        "api_base": _OPENAI_BASE,
        "api_key": "sk-test",
    }

    response: Final = litellm.responses(**request) if mode == "sync" else asyncio.run(litellm.aresponses(**request))

    assert isinstance(response, ResponsesAPIResponse), response
    assert _sent_tool_call_ids(upstream.calls.last.request) == [
        (item["type"], item["call_id"]) for item in _overlong_tool_history()
    ]


def test_an_ordinary_chat_completion_keeps_overlong_tool_call_ids(
    respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    upstream: Final = respx_mock.post(f"{_OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-ordinary",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6.2-sol",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Done."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model="openai/gpt-6.2-sol", messages=_chat_tool_turn(), api_base=_OPENAI_BASE, api_key="sk-test"
    )

    assert _answer_text(response) == "Done."
    sent_messages: Final = json.loads(upstream.calls.last.request.content)["messages"]
    assert [call["id"] for call in sent_messages[1]["tool_calls"]] == [_OVERLONG_FUNCTION_ID, _OVERLONG_CUSTOM_ID]
    assert [message["tool_call_id"] for message in sent_messages[2:]] == [_OVERLONG_FUNCTION_ID, _OVERLONG_CUSTOM_ID]


_BRIDGED_PROVIDER_ROUTES: Final = (
    pytest.param("openrouter/responses/openai/gpt-6.2-sol", None, "openrouter.ai", id="openrouter-openai"),
    pytest.param("openrouter/responses/anthropic/claude-sonnet-5.5", None, "openrouter.ai", id="openrouter-claude"),
    pytest.param("openrouter/responses/x-ai/grok-4.7", None, "openrouter.ai", id="openrouter-xai"),
    pytest.param("litellm_proxy/responses/inner-openai", "http://127.0.0.1:4770", "127.0.0.1", id="nested-proxy"),
)


def _assert_only_overlong_call_ids_changed(upstream: respx.Route) -> None:
    long_request, short_request = (call.request for call in upstream.calls)
    _assert_bounded_and_paired(_sent_tool_call_ids(long_request))
    assert _sent_tool_call_ids(short_request) == [
        ("function_call", _SHORT_FUNCTION_ID),
        ("custom_tool_call", _SHORT_CUSTOM_ID),
        ("function_call_output", _SHORT_FUNCTION_ID),
        ("custom_tool_call_output", _SHORT_CUSTOM_ID),
    ], "a 64-char id is sent unchanged"
    assert _input_without_call_ids(long_request) == _input_without_call_ids(short_request)


def _route_conversations() -> tuple[list[dict[str, object]], ...]:
    return (_chat_tool_turn(), _chat_tool_turn(_SHORT_FUNCTION_ID, _SHORT_CUSTOM_ID))


@pytest.mark.parametrize(("model", "api_base", "host"), _BRIDGED_PROVIDER_ROUTES)
def test_a_bridged_provider_route_changes_only_overlong_call_ids(
    model: str,
    api_base: str | None,
    host: str,
    respx_mock: respx.MockRouter,
    no_ambient_openai_base: pytest.MonkeyPatch,
) -> None:
    upstream: Final = respx_mock.route(host=host).mock(return_value=_upstream_answer(False))

    answers: Final = [
        _answer_text(litellm.completion(model=model, messages=messages, api_base=api_base, api_key="sk-test"))
        for messages in _route_conversations()
    ]

    assert answers == ["Done.", "Done."]
    _assert_only_overlong_call_ids_changed(upstream)


async def _streamed_route_answer(model: str, api_base: str | None, messages: list[dict[str, object]]) -> str:
    response: Final = await litellm.acompletion(
        model=model, messages=messages, api_base=api_base, api_key="sk-test", stream=True
    )
    assert isinstance(response, CustomStreamWrapper), response
    return _streamed_text([chunk async for chunk in response])


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "api_base", "host"), _BRIDGED_PROVIDER_ROUTES)
async def test_an_async_streamed_bridged_provider_route_changes_only_overlong_call_ids(
    model: str,
    api_base: str | None,
    host: str,
    respx_mock: respx.MockRouter,
    no_ambient_openai_base: pytest.MonkeyPatch,
) -> None:
    upstream: Final = respx_mock.route(host=host).mock(side_effect=_upstream_answer_in_the_requested_mode)

    answers: Final = [await _streamed_route_answer(model, api_base, messages) for messages in _route_conversations()]

    assert answers == ["Done.", "Done."]
    _assert_only_overlong_call_ids_changed(upstream)


def test_a_native_responses_call_sends_overlong_call_ids_unchanged(
    respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    upstream: Final = respx_mock.route(host="api.openai.com").mock(return_value=_upstream_answer(False))
    original: Final = [{"type": "message", "role": "user", "content": "Weather?"}, *_tool_items(_OVERLONG_FUNCTION_ID)]

    response: Final = litellm.responses(
        model="openai/gpt-6.2-sol", input=original, api_base=_OPENAI_BASE, api_key="sk-test"
    )

    assert isinstance(response, ResponsesAPIResponse) and response.id is not None, response
    assert _sent_tool_call_ids(upstream.calls.last.request) == [
        ("function_call", _OVERLONG_FUNCTION_ID),
        ("function_call_output", _OVERLONG_FUNCTION_ID),
    ]


def _replayed_assistant_turn(function_id: str, custom_id: str) -> dict[str, object]:
    from litellm.completion_extras.litellm_responses_transformation import history

    assistant: Final = {
        "role": "assistant",
        "content": "Checking.Done.",
        "tool_calls": [
            {"id": function_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            {"id": custom_id, "type": "function", "function": {"name": "apply_patch", "arguments": "*** Begin Patch"}},
        ],
    }
    output_items: Final = (
        {
            "type": "message",
            "role": "assistant",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Checking."}],
        },
        {"type": "function_call", "call_id": function_id, "name": "get_weather", "arguments": "{}"},
        {"type": "custom_tool_call", "call_id": custom_id, "name": "apply_patch", "input": "*** Begin Patch"},
        {
            "type": "message",
            "role": "assistant",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": "Done."}],
        },
    )
    return {
        **assistant,
        "provider_specific_fields": dict(
            history.replay_fields(output_items, assistant, completed=True, first_message_only=False)
        ),
    }


def test_a_three_turn_bridged_conversation_maps_each_overlong_id_the_same_way_every_turn(
    respx_mock: respx.MockRouter, no_ambient_openai_base: pytest.MonkeyPatch
) -> None:
    upstream: Final = respx_mock.route(host="api.openai.com").mock(return_value=_upstream_answer(False))
    later_id: Final = "call_" + "l" * 80
    first_turn: Final = [
        {"role": "user", "content": "Weather, then patch."},
        _replayed_assistant_turn(_OVERLONG_FUNCTION_ID, _OVERLONG_CUSTOM_ID),
        {"role": "tool", "tool_call_id": _OVERLONG_FUNCTION_ID, "content": "sunny"},
        {"role": "tool", "tool_call_id": _OVERLONG_CUSTOM_ID, "content": "applied"},
    ]
    second_turn: Final = [
        *first_turn,
        {"role": "assistant", "content": "Sunny, and the patch is applied."},
        {"role": "user", "content": "Check again."},
    ]
    third_turn: Final = [
        *second_turn,
        {
            "role": "assistant",
            "tool_calls": [
                {"id": later_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": later_id, "content": "still sunny"},
    ]

    answers: Final = [
        _answer_text(
            litellm.completion(model=_BRIDGED_MODEL, messages=messages, api_base=_OPENAI_BASE, api_key="sk-test")
        )
        for messages in (first_turn, second_turn, third_turn)
    ]

    assert answers == ["Done."] * 3
    first_input: Final = json.loads(upstream.calls[0].request.content)["input"]
    assert [item["type"] for item in first_input] == [
        "message",
        "message",
        "function_call",
        "custom_tool_call",
        "message",
        "function_call_output",
        "custom_tool_call_output",
    ], "the saved replay must drive the first turn"
    sent: Final = [_sent_tool_call_ids(call.request) for call in upstream.calls]
    assert [turn[:4] for turn in sent] == [sent[0][:4]] * 3, "an id must map to the same value on every turn"
    _assert_bounded_and_paired(sent[0][:4])
    later_call, later_output = sent[2][4:]
    assert (later_call[0], later_output) == ("function_call", ("function_call_output", later_call[1])), sent
    assert isinstance(later_call[1], str) and len(later_call[1]) <= _CALL_ID_LIMIT, sent
    assert len({call_id for _, call_id in sent[2]}) == 3, sent


_OVERLONG_HISTORY_IDS: Final = [_OVERLONG_FUNCTION_ID] * 2 + [_OVERLONG_CUSTOM_ID] * 2


def _assert_fake_streamed_call_ids(sent_body: Mapping[str, object], event_types: list[object], bounded: bool) -> None:
    assert "stream" not in sent_body and event_types[-1] == "response.completed", (sent_body, event_types)
    sent_input: Final = sent_body["input"]
    assert isinstance(sent_input, list), sent_body
    sent_ids: Final = [item["call_id"] for item in sent_input]
    assert sent_ids[0::2] == sent_ids[1::2], "every output keeps the id of its own call"
    assert (sent_ids != _OVERLONG_HISTORY_IDS) is bounded, sent_ids
    assert all(isinstance(call_id, str) and len(call_id) <= _CALL_ID_LIMIT for call_id in sent_ids) is bounded, sent_ids


@pytest.mark.parametrize("bridged", [True, False], ids=["bridged-chat", "native-responses"])
def test_a_fake_streamed_responses_dispatch_bounds_call_ids_only_for_a_bridged_chat(bridged: bool) -> None:
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    sent: Final = _SentRequestRecorder()
    with httpx.Client(transport=httpx.MockTransport(sent.respond)) as http_client:
        stream: Final = BaseLLMHTTPHandler().response_api_handler(
            model="gpt-6.2-sol",
            input=_overlong_tool_history(),
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            response_api_optional_request_params={"stream": True},
            custom_llm_provider="openai",
            litellm_params=GenericLiteLLMParams(api_key="sk-test", api_base=_OPENAI_BASE),
            logging_obj=_logging_obj(bridged=bridged),
            client=HTTPHandler(client=http_client),
            fake_stream=True,
        )
        assert isinstance(stream, MockResponsesAPIStreamingIterator), stream
        event_types: Final = [event.type for event in stream]

    _assert_fake_streamed_call_ids(sent.body, event_types, bounded=bridged)


@pytest.mark.asyncio
@pytest.mark.parametrize("bridged", [True, False], ids=["bridged-chat", "native-responses"])
async def test_an_async_fake_streamed_responses_dispatch_bounds_call_ids_only_for_a_bridged_chat(
    bridged: bool,
) -> None:
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    sent: Final = _SentRequestRecorder()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(sent.respond))
    try:
        stream: Final = await BaseLLMHTTPHandler().async_response_api_handler(
            model="gpt-6.2-sol",
            input=_overlong_tool_history(),
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            response_api_optional_request_params={"stream": True},
            custom_llm_provider="openai",
            litellm_params=GenericLiteLLMParams(api_key="sk-test", api_base=_OPENAI_BASE),
            logging_obj=_logging_obj(bridged=bridged),
            client=client,
            fake_stream=True,
        )
        assert isinstance(stream, MockResponsesAPIStreamingIterator), stream
        event_types: Final = [event.type async for event in stream]
    finally:
        await client.close()

    _assert_fake_streamed_call_ids(sent.body, event_types, bounded=bridged)


_FOREIGN_REASONING_BLOB: Final = "gAAAA_minted_by_another_account"
_STRIPPED_SWITCHED_THREAD: Final[tuple[Mapping[str, object], ...]] = (
    MappingProxyType({"role": "user", "content": "read the file"}),
    MappingProxyType({"type": "reasoning", "summary": [{"type": "summary_text", "text": "I should read the file"}]}),
    MappingProxyType({"role": "assistant", "content": "The value is 42"}),
    MappingProxyType({"role": "user", "content": "what was the value?"}),
)
_ENCRYPTED_CONTENT_REJECTION: Final[Mapping[str, object]] = MappingProxyType(
    {
        "error": {
            "message": "The encrypted content for item rs_azure could not be verified. "
            "Reason: Encrypted content could not be decrypted or parsed.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_encrypted_content",
        }
    }
)
_ORGANIZATION_REJECTION: Final[Mapping[str, object]] = MappingProxyType(
    {"error": {"message": "The organization could not be verified.", "type": "invalid_request_error", "code": None}}
)
_SENT_BODY: Final = TypeAdapter(Mapping[str, object])
_SentInput: TypeAlias = "str | tuple[Mapping[str, object], ...]"
_SENT_INPUT: Final = TypeAdapter[_SentInput](str | tuple[Mapping[str, object], ...])


def _switched_thread() -> ResponseInputParam:
    return [
        {"role": "user", "content": "read the file"},
        {
            "type": "reasoning",
            "id": "rs_azure",
            "encrypted_content": _FOREIGN_REASONING_BLOB,
            "summary": [{"type": "summary_text", "text": "I should read the file"}],
        },
        {"type": "reasoning", "id": "rs_azure_hidden", "encrypted_content": _FOREIGN_REASONING_BLOB, "summary": []},
        {"role": "assistant", "content": "The value is 42"},
        {"role": "user", "content": "what was the value?"},
    ]


def _carries_foreign_reasoning(sent_input: _SentInput) -> bool:
    return not isinstance(sent_input, str) and any(
        item.get("encrypted_content") == _FOREIGN_REASONING_BLOB for item in sent_input
    )


def _refuses_everything(sent_input: _SentInput) -> bool:
    return True


class _UpstreamThatOnlyDecryptsItsOwnReasoning:
    def __init__(
        self,
        rejection: Mapping[str, object] = _ENCRYPTED_CONTENT_REJECTION,
        refuses: Callable[[_SentInput], bool] = _carries_foreign_reasoning,
    ) -> None:
        self.rejection: Final = rejection
        self.refuses: Final = refuses
        self.inputs: tuple[_SentInput, ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        sent_input: Final = _SENT_INPUT.validate_python(_SENT_BODY.validate_json(request.content)["input"])
        self.inputs = (*self.inputs, sent_input)
        if self.refuses(sent_input):
            return httpx.Response(400, json=dict(self.rejection))
        answer: Final = _SENT_BODY.validate_json(_reasoning_answer_without_a_search(request).content)
        if not _SENT_BODY.validate_json(request.content).get("stream"):
            return httpx.Response(200, json=dict(answer))
        completed: Final = json.dumps({"type": "response.completed", "response": dict(answer)})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"event: response.completed\ndata: {completed}\n\n".encode(),
        )


@dataclass(frozen=True, slots=True)
class _SwitchedThreadCall:
    provider: Literal["openai", "azure"]
    stream: bool
    request_input: str | ResponseInputParam

    def provider_config(self) -> BaseResponsesAPIConfig:
        from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

        return AzureOpenAIResponsesAPIConfig() if self.provider == "azure" else OpenAIResponsesAPIConfig()

    def litellm_params(self) -> GenericLiteLLMParams:
        if self.provider == "azure":
            return GenericLiteLLMParams(
                api_key="test-key", api_base="https://example.openai.azure.com", api_version="2025-04-01-preview"
            )
        return GenericLiteLLMParams(api_key="test-key")

    def optional_params(self) -> dict[str, object]:  # mutable-ok: the handler takes the caller's dict
        return {"stream": self.stream, "store": False, "include": ["reasoning.encrypted_content"]}

    def logging_obj(self) -> LiteLLMLoggingObj:
        return LiteLLMLoggingObj(
            model="gpt-6.1-terra",
            messages=[{"role": "user", "content": "what was the value?"}],
            stream=self.stream,
            call_type=CallTypes.responses.value,
            start_time=datetime.now(),
            litellm_call_id="switched-thread",
            function_id="switched-thread",
        )


def _completed_text(events: Sequence[object]) -> str:
    completed: Final = next(event.response for event in events if isinstance(event, ResponseCompletedEvent))
    return completed.output_text


def _sync_switched_thread_answer(call: _SwitchedThreadCall, transport: httpx.MockTransport) -> str:
    result: Final = BaseLLMHTTPHandler().response_api_handler(
        model="gpt-6.1-terra",
        input=call.request_input,
        responses_api_provider_config=call.provider_config(),
        response_api_optional_request_params=call.optional_params(),
        custom_llm_provider=call.provider,
        litellm_params=call.litellm_params(),
        logging_obj=call.logging_obj(),
        client=HTTPHandler(client=httpx.Client(transport=transport)),
    )
    if isinstance(result, ResponsesAPIResponse):
        return result.output_text
    assert isinstance(result, SyncResponsesAPIStreamingIterator)
    return _completed_text(list(result))


async def _async_switched_thread_answer(call: _SwitchedThreadCall, transport: httpx.MockTransport) -> str:
    result: Final = await BaseLLMHTTPHandler().async_response_api_handler(
        model="gpt-6.1-terra",
        input=call.request_input,
        responses_api_provider_config=call.provider_config(),
        response_api_optional_request_params=call.optional_params(),
        custom_llm_provider=call.provider,
        litellm_params=call.litellm_params(),
        logging_obj=call.logging_obj(),
        client=AsyncHTTPHandler(transport=transport),
    )
    if isinstance(result, ResponsesAPIResponse):
        return result.output_text
    assert isinstance(result, ResponsesAPIStreamingIterator)
    return _completed_text([event async for event in result])


async def _switched_thread_answer(
    upstream: _UpstreamThatOnlyDecryptsItsOwnReasoning, call: _SwitchedThreadCall, *, is_async: bool
) -> str:
    transport: Final = httpx.MockTransport(upstream.respond)
    if is_async:
        return await _async_switched_thread_answer(call, transport)
    return _sync_switched_thread_answer(call, transport)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_thread_switched_from_another_account_resends_once_without_the_reasoning_it_cannot_decrypt(
    provider: Literal["openai", "azure"], stream: bool, is_async: bool
) -> None:
    upstream: Final = _UpstreamThatOnlyDecryptsItsOwnReasoning()

    answer: Final = await _switched_thread_answer(
        upstream, _SwitchedThreadCall(provider, stream, _switched_thread()), is_async=is_async
    )

    assert answer == "hello"
    assert upstream.inputs == (tuple(_switched_thread()), _STRIPPED_SWITCHED_THREAD)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_rejected_resend_is_not_retried_again(is_async: bool) -> None:
    upstream: Final = _UpstreamThatOnlyDecryptsItsOwnReasoning(refuses=_refuses_everything)

    with pytest.raises(BaseLLMException) as rejection:
        await _switched_thread_answer(
            upstream, _SwitchedThreadCall("openai", False, _switched_thread()), is_async=is_async
        )

    assert rejection.value.status_code == 400
    assert upstream.inputs == (tuple(_switched_thread()), _STRIPPED_SWITCHED_THREAD)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_bad_request_for_another_reason_keeps_the_encrypted_reasoning_and_is_not_resent(
    is_async: bool,
) -> None:
    upstream: Final = _UpstreamThatOnlyDecryptsItsOwnReasoning(rejection=_ORGANIZATION_REJECTION)

    with pytest.raises(BaseLLMException) as rejection:
        await _switched_thread_answer(
            upstream, _SwitchedThreadCall("openai", False, _switched_thread()), is_async=is_async
        )

    assert "organization could not be verified" in rejection.value.message
    assert upstream.inputs == (tuple(_switched_thread()),)


def _thread_without_encrypted_reasoning() -> ResponseInputParam:
    return [
        {"role": "user", "content": "read the file"},
        {"type": "reasoning", "id": "rs_readable", "summary": [{"type": "summary_text", "text": "read it"}]},
        {"role": "user", "content": "what was the value?"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_input",
    [pytest.param("what was the value?", id="text"), pytest.param(_thread_without_encrypted_reasoning(), id="items")],
)
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_an_encrypted_content_rejection_without_replayed_reasoning_is_not_resent(
    request_input: str | ResponseInputParam, is_async: bool
) -> None:
    upstream: Final = _UpstreamThatOnlyDecryptsItsOwnReasoning(refuses=_refuses_everything)

    with pytest.raises(BaseLLMException):
        await _switched_thread_answer(upstream, _SwitchedThreadCall("openai", False, request_input), is_async=is_async)

    assert len(upstream.inputs) == 1


def _switched_thread_replaying_sdk_output() -> ResponseInputParam:
    azure_turn: Final = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_azure",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-6.1-sol",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_azure",
                    "encrypted_content": _FOREIGN_REASONING_BLOB,
                    "summary": [{"type": "summary_text", "text": "I should read the file"}],
                },
                {
                    "type": "message",
                    "id": "msg_azure",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "The value is 42", "annotations": []}],
                },
            ],
        }
    )
    return [
        {"role": "user", "content": "read the file"},
        *azure_turn.output,  # pyright: ignore[reportAssignmentType]  # SDK callers replay output objects as input
        {"role": "user", "content": "what was the value?"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_switched_thread_replaying_sdk_output_objects_resends_without_the_reasoning(is_async: bool) -> None:
    upstream: Final = _UpstreamThatOnlyDecryptsItsOwnReasoning()

    answer: Final = await _switched_thread_answer(
        upstream, _SwitchedThreadCall("openai", False, _switched_thread_replaying_sdk_output()), is_async=is_async
    )

    assert answer == "hello"
    assert len(upstream.inputs) == 2
    resent: Final = upstream.inputs[1]
    assert not isinstance(resent, str)
    assert [item.get("summary") for item in resent if item.get("type") == "reasoning"] == [
        [{"type": "summary_text", "text": "I should read the file"}]
    ]
    assert not _carries_foreign_reasoning(resent)


def test_snapshot_original_request_before_retry_survives_uncopyable_messages() -> None:
    from pydantic import BaseModel, ConfigDict, PrivateAttr

    class _UncopyableMessage(BaseModel):
        model_config = ConfigDict(frozen=True)
        role: str = "user"
        content: str = "hi"
        _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    uncopyable_msg: Final = _UncopyableMessage()
    uncopyable_messages: Final[list[object]] = [uncopyable_msg]
    request_body: Final[dict[str, object]] = {
        "model": "claude-sonnet-4-6",
        "messages": uncopyable_messages,
        "thinking": {"type": "enabled"},
    }
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-6",
        messages=uncopyable_messages,
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-anthropic-uncopyable-messages",
        function_id="fn-anthropic-uncopyable-messages",
    )
    logging_obj.model_call_details["messages"] = uncopyable_messages
    logging_obj.model_call_details["additional_args"] = {"complete_input_dict": request_body}

    BaseLLMHTTPHandler._snapshot_original_request_before_retry(logging_obj, request_body)

    assert logging_obj.model_call_details["messages"] is uncopyable_messages
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] is request_body

    copyable_messages: Final[list[dict[str, str]]] = [{"role": "user", "content": "hi"}]
    mixed_body: Final[dict[str, object]] = {
        "model": "claude-sonnet-4-6",
        "messages": copyable_messages,
        "custom": uncopyable_msg,
    }
    mixed_logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-6",
        messages=copyable_messages,
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-anthropic-uncopyable-body",
        function_id="fn-anthropic-uncopyable-body",
    )
    mixed_logging_obj.model_call_details["messages"] = copyable_messages
    mixed_logging_obj.model_call_details["additional_args"] = {"complete_input_dict": mixed_body}

    BaseLLMHTTPHandler._snapshot_original_request_before_retry(mixed_logging_obj, mixed_body)
    copyable_messages.append({"role": "assistant", "content": "mutated"})

    assert mixed_logging_obj.model_call_details["messages"] == [{"role": "user", "content": "hi"}]
    assert mixed_logging_obj.model_call_details["additional_args"]["complete_input_dict"] is mixed_body


@pytest.mark.asyncio
async def test_a_binding_mismatch_retry_after_a_strip_is_recorded_as_a_thinking_strip() -> None:
    from datetime import datetime as _datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

    def answered(signature: str) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": f"Question {signature}"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "plan", "signature": signature},
                    {"type": "text", "text": "answer"},
                ],
            },
        ]

    body: Final[dict[str, object]] = {
        "model": "claude-fable-5-2",
        "max_tokens": 1024,
        "thinking": {"type": "adaptive"},
        "messages": [*answered("a"), *answered("b"), {"role": "user", "content": "continue"}],
    }
    logging_obj: Final = Logging(
        model="claude-fable-5-2",
        messages=body["messages"],
        stream=False,
        call_type="anthropic_messages",
        start_time=_datetime(2026, 1, 1),
        litellm_call_id="binding-retry-test",
        function_id="binding-retry-test",
    )
    logging_obj.model_call_details.update(body)
    url: Final = "https://api.anthropic.com/v1/messages"
    req: Final = httpx.Request("POST", url)

    def rejection(message: str) -> httpx.Response:
        return httpx.Response(
            400, request=req, json={"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        )

    http_client: Final = Mock()
    http_client.post = AsyncMock(
        side_effect=[
            rejection("messages.1.content.0: Invalid `signature` in `thinking` block"),
            rejection(
                "messages.3.content.0: Invalid `signature` in `thinking` block. "
                "The block is bound to a different conversation."
            ),
            httpx.Response(200, request=req, json={"id": "msg_1", "type": "message", "content": []}),
        ]
    )

    await BaseLLMHTTPHandler()._async_post_anthropic_messages_with_http_error_retry(
        async_httpx_client=http_client,
        request_url=url,
        headers={"x-api-key": "<API_KEY>"},
        signed_json_body=None,
        request_body=body,
        stream=False,
        logging_obj=logging_obj,
        provider_config=AnthropicMessagesConfig(),
        litellm_params=GenericLiteLLMParams(),
        api_key="<API_KEY>",
        model="claude-fable-5-2",
    )

    assert [record["trigger"] for record in logging_obj.model_call_details["recovered_provider_errors"]] == [
        "thinking_strip",
        "thinking_strip",
    ]
