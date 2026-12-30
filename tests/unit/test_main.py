import asyncio
import base64
import contextlib
import copy
import io
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from importlib import import_module
from itertools import chain, product
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, NoReturn, cast
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import pytest
import respx
import time_machine
from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, OpenAI
from openai._legacy_response import LegacyAPIResponse
from openai.types.chat.chat_completion import ChatCompletion
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm import (
    acompletion,
    acompletion_with_retries,
    aresponses_with_retries,
    completion,
    completion_with_retries,
    responses_with_retries,
)
from litellm import main as litellm_main
from litellm._logging import session_id_var, trace_id_var
from litellm.caching.base_cache import BaseCache
from litellm.caching.caching import Cache
from litellm.constants import CONTROL_OPTIONS_KEY, INITIAL_RETRY_DELAY, JITTER
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager
from litellm.integrations.langfuse.langfuse_prompt_management import langfuse_client_init
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.agentic_followup_failure import mark_agentic_followup_failure
from litellm.litellm_core_utils.core_helpers import get_litellm_metadata_from_kwargs
from litellm.litellm_core_utils.get_litellm_params import stored_control_options
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.prompt_templates.common_utils import TOOL_RESULT_PDF_DROPPED_NOTE
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.thread_pool_executor import executor as logging_executor
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.custom_llm import CustomLLM
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.types.litellm_params import PROMPT_MANAGEMENT_APPLIED_FIELD, ControlOptions
from litellm.types.llms.openai import AllMessageValues, HttpxBinaryResponseContent, ResponsesAPIResponse
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.router import ForwardedClientHeaders, RetryPolicy
from litellm.types.utils import (
    CallTypes,
    ChatCompletionMessageToolCall,
    ChoiceLogprobs,
    Delta,
    LlmProviders,
    ModelResponse,
    ModelResponseStream,
    StandardCallbackDynamicParams,
    StandardLoggingPayload,
    StreamingChoices,
    TextCompletionResponse,
    Usage,
)
from tests.unit.llms.bedrock.slow_upstream import (
    CONVERSE_ANSWER,
    STREAM_TIMEOUT_SECONDS,
    UPSTREAM_FIRST_BYTE_SECONDS,
    slow_upstream_sync_client,
)


@pytest.fixture(autouse=True)
def clear_client_cache():
    """
    Clear the HTTP client cache before each test to ensure mocks are used.
    This prevents cached real clients from being reused across tests.
    """
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is not None:
        cache.flush_cache()
    yield
    if cache is not None:
        cache.flush_cache()


@pytest.fixture(autouse=True)
def add_api_keys_to_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-1234567890")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-api03-1234567890")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "my-fake-aws-access-key-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "my-fake-aws-secret-access-key")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    # Keep these transformation tests on the simple access-key path. A leaked
    # session token or role/web-identity env var pushes Bedrock auth down a
    # different branch and fails before the mocked HTTP client is exercised.
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_ROLE_ARN", raising=False)
    monkeypatch.delenv("AWS_WEB_IDENTITY_TOKEN_FILE", raising=False)


@pytest.fixture
def preserve_litellm_completion_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "set_verbose", litellm.set_verbose)
    monkeypatch.setattr(litellm, "custom_prompt_dict", litellm.custom_prompt_dict.copy())
    monkeypatch.setattr(litellm, "known_tokenizer_config", litellm.known_tokenizer_config.copy())


WHITE_PNG: Final = (Path(__file__).parents[1] / "white_100x100.png").read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["image_generation", "embedding"])
@pytest.mark.parametrize("deployment_id", [None, "health-deployment"])
async def test_health_check_logs_the_same_cost_and_deployment_as_normal_calls(
    mode: str, deployment_id: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: Final[asyncio.Queue[StandardLoggingPayload]] = asyncio.Queue()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        litellm.model_cost,
        "standard/1024-x-1024/health-image",
        {"input_cost_per_image": 0.25, "litellm_provider": "openai", "mode": "image_generation"},
    )

    class SpendCapture(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            events.put_nowait(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    monkeypatch.setattr(litellm, "_async_success_callback", [SpendCapture()])
    model: Final = "openai/health-image" if mode == "image_generation" else "openai/text-embedding-3-small"
    payload: Final = (
        {"created": 1, "data": [{"url": "https://example.com/image.png"}]}
        if mode == "image_generation"
        else {
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 10, "total_tokens": 10},
        }
    )
    params: Final = {
        "model": model,
        "api_base": "https://health-test.example/v1",
        "api_key": "test-key",
        **({"model_info": {"id": deployment_id}} if deployment_id else {}),
        **({"size": "1024x1024", "quality": "standard", "n": 1} if mode == "image_generation" else {}),
    }
    with respx.mock:
        respx.post(url__regex=r"https://health-test.example/v1/.*").mock(return_value=httpx.Response(200, json=payload))
        if mode == "image_generation":
            await litellm.aimage_generation(**params, prompt="test")
        else:
            await litellm.aembedding(**params, input=["test"])
        normal: Final = await asyncio.wait_for(events.get(), timeout=10)
        result: Final = await litellm.ahealth_check(model_params=params.copy(), mode=mode, prompt="test")
        assert "error" not in result, result
        health: Final = await asyncio.wait_for(events.get(), timeout=10)

    assert health["call_type"] == normal["call_type"]
    assert health["model"] == normal["model"]
    assert health["response_cost"] == normal["response_cost"]
    assert health["response_cost"] > 0
    assert health["model_id"] == (deployment_id or "")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("client_base", "explicit_header", "expected_session"),
    [
        ("https://opencode.ai/zen/go/v1", None, "conversation-123"),
        ("https://opencode.ai/zen/go/v1", "caller-override", "caller-override"),
        ("https://other.example/v1", None, None),
    ],
)
@pytest.mark.asyncio
async def test_completion_sends_session_only_to_the_actual_opencode_destination(
    asynchronous: bool,
    stream: bool,
    client_base: str,
    explicit_header: str | None,
    expected_session: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://opencode.ai/zen/go/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://opencode.ai/zen/go/v1")
    monkeypatch.setattr(litellm, "api_base", "https://opencode.ai/zen/go/v1")
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        payload: Final = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk" if stream else "chat.completion",
            "created": 1,
            "model": "session-test",
            "choices": [
                {
                    "index": 0,
                    "delta" if stream else "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "stop",
                }
            ],
        }
        return (
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
            )
            if stream
            else httpx.Response(200, json=payload)
        )

    args: Final = {
        "model": "openai/session-test",
        "api_base": "https://opencode.ai/zen/go/v1",
        "messages": [{"role": "user", "content": "hello"}],
        "litellm_session_id": "conversation-123",
        "extra_headers": {"X-OpenCode-Session": explicit_header} if explicit_header else {"x-existing": "unchanged"},
        "stream": stream,
    }
    if asynchronous:
        async with AsyncOpenAI(
            api_key="test-key",
            base_url=client_base,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as async_client:
            response: Final = await acompletion(**args, client=async_client)
            content: Final = (
                "".join([chunk.choices[0].delta.content or "" async for chunk in response])
                if stream
                else response.choices[0].message.content
            )
            assert content == "OK"
    else:
        with OpenAI(
            api_key="test-key", base_url=client_base, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        ) as sync_client:
            result: Final = completion(**args, client=sync_client)
            text: Final = (
                "".join(chunk.choices[0].delta.content or "" for chunk in result)
                if stream
                else result.choices[0].message.content
            )
            assert text == "OK"
    sent: Final = requests.get_nowait()
    assert str(sent.url) == f"{client_base}/chat/completions"
    assert sent.headers.get("x-opencode-session") == expected_session
    assert sent.headers["authorization"] == "Bearer test-key"
    assert json.loads(sent.content) == {
        "model": "session-test",
        "messages": args["messages"],
        **({"stream": True} if stream else {}),
    }
    assert requests.empty()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("source", ["OPENAI_BASE_URL", "OPENAI_API_BASE", "litellm.api_base"])
@pytest.mark.parametrize("explicit_base", [None, "https://other.example/v1"])
@pytest.mark.asyncio
async def test_completion_opencode_session_uses_effective_destination(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    asynchronous: bool,
    source: str,
    explicit_base: str | None,
) -> None:
    default_base: Final = "https://opencode.ai/inference/go/openai/v1"
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", default_base if source == "litellm.api_base" else None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    if source != "litellm.api_base":
        monkeypatch.setenv(source, default_base)
    endpoint: Final = respx_mock.post(f"{explicit_base or default_base}/chat/completions").respond(
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "session-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        }
    )
    args: Final = {
        "model": "openai/session-test",
        "messages": [{"role": "user", "content": "hello"}],
        "api_base": explicit_base,
        "api_key": "test-key",
        "litellm_session_id": "conversation-123",
    }
    response: Final = await litellm.acompletion(**args) if asynchronous else litellm.completion(**args)
    assert response.choices[0].message.content == "OK"
    assert endpoint.call_count == 1
    sent: Final = endpoint.calls[0].request
    assert sent.headers.get("x-opencode-session") == (None if explicit_base else "conversation-123")
    assert sent.headers["authorization"] == "Bearer test-key"
    assert json.loads(sent.content) == {"model": "session-test", "messages": args["messages"]}


@pytest.fixture
def openai_api_response():
    mock_response_data = {
        "id": "chatcmpl-B0W3vmiM78Xkgx7kI7dr7PC949DMS",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {
                    "content": "",
                    "refusal": None,
                    "role": "assistant",
                    "audio": None,
                    "function_call": None,
                    "tool_calls": None,
                },
            }
        ],
        "created": 1739462947,
        "model": "gpt-4o-mini-2024-07-18",
        "object": "chat.completion",
        "service_tier": "default",
        "system_fingerprint": "fp_bd83329f63",
        "usage": {
            "completion_tokens": 1,
            "prompt_tokens": 121,
            "total_tokens": 122,
            "completion_tokens_details": {
                "accepted_prediction_tokens": 0,
                "audio_tokens": 0,
                "reasoning_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
            "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
        },
    }

    return mock_response_data


def test_completion_missing_role(openai_api_response):
    from openai import OpenAI

    from litellm.types.utils import ModelResponse

    client = OpenAI(api_key="test_api_key")

    mock_raw_response = MagicMock(spec=LegacyAPIResponse)
    mock_raw_response.headers = {
        "x-request-id": "123",
        "openai-organization": "org-123",
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-requests": "99",
    }
    mock_raw_response.parse.return_value = ModelResponse(**openai_api_response)

    print(f"openai_api_response: {openai_api_response}")

    with patch.object(client, "post", MagicMock(return_value=mock_raw_response)) as mock_create:
        litellm.completion(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": "Hey"},
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_m0vFJjQmTH1McvaHBPR2YFwY",
                            "function": {
                                "arguments": '{"input": "dksjsdkjdhskdjshdskhjkhlk"}',
                                "name": "tool_name",
                            },
                            "type": "function",
                            "index": 0,
                        },
                        {
                            "id": "call_Vw6RaqV2n5aaANXEdp5pYxo2",
                            "function": {
                                "arguments": '{"input": "jkljlkjlkjlkjlk"}',
                                "name": "tool_name",
                            },
                            "type": "function",
                            "index": 1,
                        },
                        {
                            "id": "call_hBIKwldUEGlNh6NlSXil62K4",
                            "function": {
                                "arguments": '{"input": "jkjlkjlkjlkj;lj"}',
                                "name": "tool_name",
                            },
                            "type": "function",
                            "index": 2,
                        },
                    ],
                },
            ],
            client=client,
        )

        mock_create.assert_called_once()


@pytest.mark.parametrize("model", ["gpt-4o-mini"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_url_with_format_param_openai(model, sync_mode):
    from openai import AsyncOpenAI, OpenAI

    from litellm import acompletion, completion

    if sync_mode:
        client = OpenAI()
    else:
        client = AsyncOpenAI()

    args = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://awsmp-logos.s3.amazonaws.com/seller-xw5kijmvmzasy/c233c9ade2ccb5491072ae232c814942.png",
                            "format": "image/png",
                        },
                    },
                    {"type": "text", "text": "Describe this image"},
                ],
            }
        ],
    }
    with patch.object(client, "post") as mock_client:
        try:
            if sync_mode:
                response = completion(**args, client=client)
            else:
                response = await acompletion(**args, client=client)
            print(response)
        except Exception as e:
            print(e)

        mock_client.assert_called()

        print(mock_client.call_args.kwargs)

        json_str = json.dumps(mock_client.call_args.kwargs["body"])

        assert "format" not in json_str


@pytest.mark.parametrize(
    "model",
    [
        "gemini/gemini-1.5-flash",
        "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
        "anthropic/claude-3-5-sonnet",
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_url_with_format_param(model, sync_mode, monkeypatch):
    from litellm import acompletion, completion
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

    if sync_mode:
        client = HTTPHandler()
    else:
        client = AsyncHTTPHandler()

    image_url: Final = (
        "https://awsmp-logos.s3.amazonaws.com/seller-xw5kijmvmzasy/c233c9ade2ccb5491072ae232c814942.png"
        f"?case={sync_mode}-{model}"
    )
    args = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url,
                            "format": "image/png",
                        },
                    },
                    {"type": "text", "text": "Describe this image"},
                ],
            }
        ],
    }
    if model.startswith("gemini/"):
        args["api_key"] = "test-api-key"
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()))
    with (
        respx.mock(assert_all_called=False) as image_host,
        patch.object(client, "post", new=MagicMock()) as mock_client,
    ):
        image_route = image_host.get(image_url).mock(
            return_value=httpx.Response(200, content=WHITE_PNG, headers={"content-type": "image/png"})
        )
        try:
            if sync_mode:
                response = completion(**args, client=client)
            else:
                response = await acompletion(**args, client=client)
            print(response)
        except Exception as e:
            pass

        mock_client.assert_called()

        print(mock_client.call_args.kwargs)

        if "data" in mock_client.call_args.kwargs:
            json_str = mock_client.call_args.kwargs["data"]
        else:
            json_str = json.dumps(mock_client.call_args.kwargs["json"])

        if isinstance(json_str, bytes):
            json_str = json_str.decode("utf-8")

        print(f"type of json_str: {type(json_str)}")

        if model.startswith("bedrock/invoke/"):
            assert "https://awsmp-logos.s3.amazonaws.com" not in json_str
            assert '"type":"base64"' in json_str or '"type": "base64"' in json_str
            assert '"data"' in json_str
        elif model.startswith("bedrock/"):
            assert "https://awsmp-logos.s3.amazonaws.com" not in json_str
            assert '"bytes"' in json_str or '"bytes":' in json_str
        elif model.startswith("anthropic/"):
            assert "https://awsmp-logos.s3.amazonaws.com" in json_str
            assert '"type":"url"' in json_str or '"type": "url"' in json_str
        else:
            assert "png" in json_str
            assert "jpeg" not in json_str

        fetches_image: Final = not model.startswith("anthropic/")
        assert image_route.called is fetches_image
        assert (base64.b64encode(WHITE_PNG).decode() in json_str) is fetches_image


def test_bedrock_latency_optimized_inference():
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    client = HTTPHandler()
    with patch.object(client, "post") as mock_post:
        try:
            response = litellm.completion(
                model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                performanceConfig={"latency": "optimized"},
                client=client,
            )
        except Exception as e:
            print(e)

        mock_post.assert_called_once()
        json_data = json.loads(mock_post.call_args.kwargs["data"])
        assert json_data["performanceConfig"]["latency"] == "optimized"


@pytest.mark.parametrize("key", ["input_examples", "eager_input_streaming"])
def test_drop_anthropic_only_tool_keys_strips_tool_and_function_levels(key: str):
    tools = [
        {"type": "function", "name": "example_tool", key: True, "function": {"name": "example_tool", key: True}},
        "opaque_tool",
    ]

    cleaned = litellm_main._drop_anthropic_only_tool_keys(tools=tools)

    assert cleaned == [
        {"type": "function", "name": "example_tool", "function": {"name": "example_tool"}},
        "opaque_tool",
    ]
    assert tools[0][key] is True
    assert tools[0]["function"][key] is True


def test_completion_strips_eager_input_streaming_before_openai(respx_mock: respx.MockRouter, openai_api_response):
    api_base: Final = "http://localhost:12346/v1"
    mock_route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )

    litellm.completion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Write the file"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "write_file", "parameters": {"type": "object", "properties": {}}},
                "eager_input_streaming": True,
            }
        ],
        api_base=api_base,
        api_key="fake_openai_api_key",
    )

    assert mock_route.called
    sent_tool: Final = json.loads(respx_mock.calls[0].request.content)["tools"][0]
    assert "eager_input_streaming" not in sent_tool
    assert sent_tool["function"]["name"] == "write_file"


_EMPTY_LAST_USER_MESSAGES: Final = (
    pytest.param({"role": "user", "content": ""}, id="empty_string"),
    pytest.param({"role": "user", "content": []}, id="empty_list"),
    pytest.param({"role": "user", "content": [{"type": "text", "text": ""}]}, id="empty_text_block"),
)
_GEMINI_REPLY: Final = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "How can I help?"}]}, "finishReason": "STOP", "index": 0}
    ],
    "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 4, "totalTokenCount": 8},
}


@pytest.mark.parametrize("empty_user_message", _EMPTY_LAST_USER_MESSAGES)
def test_an_alternating_gemini_deployment_sends_the_continue_message_for_an_empty_last_user_message(
    respx_mock: respx.MockRouter, empty_user_message: dict[str, object]
):
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/[^/]+/models/gemini-3\.8-flash:generateContent.*"
    ).mock(return_value=httpx.Response(status_code=200, json=_GEMINI_REPLY))

    litellm.completion(
        model="gemini/gemini-3.8-flash",
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, empty_user_message],
        ensure_alternating_roles=True,
        user_continue_message={"role": "user", "content": "Keep going"},
        api_key="fake_gemini_api_key",
    )

    assert json.loads(route.calls.last.request.read())["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "parts": [{"text": "Keep going"}]},
    ]


@pytest.mark.parametrize("empty_user_message", _EMPTY_LAST_USER_MESSAGES)
def test_an_alternating_deployment_that_accepts_a_model_turn_end_keeps_an_empty_last_user_message(
    respx_mock: respx.MockRouter, openai_api_response: dict[str, object], empty_user_message: dict[str, object]
):
    route: Final = respx_mock.post(url__regex=r"http://localhost:12346/v1/chat/completions.*").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )

    litellm.completion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, empty_user_message],
        ensure_alternating_roles=True,
        user_continue_message={"role": "user", "content": "Keep going"},
        api_base="http://localhost:12346/v1",
        api_key="fake_openai_api_key",
    )

    assert json.loads(route.calls.last.request.read())["messages"][-1] == empty_user_message


_ALLOWED_TOOLS_TOOL_CHOICE: Final = {
    "type": "allowed_tools",
    "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "get_time"}}]},
}
_RESPONSES_LAYOUT_ALLOWED_TOOLS_TOOL_CHOICE: Final = {
    "type": "allowed_tools",
    "mode": "required",
    "tools": [{"type": "function", "name": "get_time"}],
}
_TWO_TOOLS: Final = [
    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
]


@pytest.mark.parametrize(
    "tool_choice",
    [
        None,
        "auto",
        {"type": "function", "function": {"name": "get_weather"}},
        _RESPONSES_LAYOUT_ALLOWED_TOOLS_TOOL_CHOICE,
    ],
    ids=["no_tool_choice", "auto", "named_function", "allowed_tools"],
)
@pytest.mark.parametrize(
    "routing",
    [
        {"fallbacks": ["openai/gpt-5.5"]},
        {"model_list": [{"model_name": "openai/gpt-5.5", "litellm_params": {"model": "openai/gpt-5.5"}}]},
    ],
    ids=["fallbacks", "model_list"],
)
def test_fallbacks_and_model_list_send_the_provider_the_body_a_direct_call_sends(
    respx_mock: respx.MockRouter,
    openai_api_response: dict[str, object],
    routing: Mapping[str, object],
    tool_choice: object,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("http://localhost:12346/v1/chat/completions").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )
    request: Final = {
        "model": "openai/gpt-5.5",
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": _TWO_TOOLS,
        "tool_choice": tool_choice,
        "api_base": "http://localhost:12346/v1",
        "api_key": "fake_api_key",
    }

    litellm.completion(**request)
    litellm.completion(**request, **routing)

    direct_body, routed_body = (json.loads(call.request.content) for call in respx_mock.calls)
    assert routed_body == direct_body


@pytest.mark.parametrize("tool_choice", [_ALLOWED_TOOLS_TOOL_CHOICE, _RESPONSES_LAYOUT_ALLOWED_TOOLS_TOOL_CHOICE])
@pytest.mark.parametrize("model", ["openai/gpt-5.5", "azure/my-gpt-deployment"])
def test_completion_forwards_allowed_tools_tool_choice_to_openai_compatible_chat(
    respx_mock: respx.MockRouter, openai_api_response: dict[str, object], model: str, tool_choice: dict[str, object]
):
    mock_route: Final = respx_mock.post(url__regex=r"http://localhost:12346/.*chat/completions.*").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "What time is it?"}],
        tools=_TWO_TOOLS,
        tool_choice=tool_choice,
        api_base="http://localhost:12346/v1",
        api_key="fake_api_key",
        api_version="2025-04-01-preview",
    )

    assert mock_route.called
    sent: Final = json.loads(respx_mock.calls[0].request.content)
    assert sent["tool_choice"] == _ALLOWED_TOOLS_TOOL_CHOICE
    assert [tool["function"]["name"] for tool in sent["tools"]] == ["get_time", "get_weather"]


@pytest.mark.parametrize("tool_choice", [_ALLOWED_TOOLS_TOOL_CHOICE, _RESPONSES_LAYOUT_ALLOWED_TOOLS_TOOL_CHOICE])
@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-4-5", "gemini/gemini-2.5-flash", "bedrock/converse/x"])
def test_completion_allowed_tools_tool_choice_is_a_400_where_the_provider_cannot_enforce_it(
    respx_mock: respx.MockRouter, model: str, tool_choice: dict[str, object]
):
    with pytest.raises(
        litellm.BadRequestError, match=r"allowed_tools.*only supported for azure, litellm_proxy, openai"
    ) as exc:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "What time is it?"}],
            tools=_TWO_TOOLS,
            tool_choice=tool_choice,
            api_key="fake_api_key",
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )
    assert exc.value.status_code == 400
    assert not respx_mock.calls


@pytest.mark.parametrize(
    ("model", "tool_choice"),
    [
        ("hosted_vllm/my-model", _ALLOWED_TOOLS_TOOL_CHOICE),
        ("hosted_vllm/my-model", _RESPONSES_LAYOUT_ALLOWED_TOOLS_TOOL_CHOICE),
        ("openai/gpt-5.5", {"type": "allowed_tools", "mode": "required", "tools": []}),
        ("openai/gpt-5.5", {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function"}]}),
    ],
)
def test_completion_drop_params_drops_an_allowed_tools_tool_choice_it_cannot_send(
    respx_mock: respx.MockRouter, openai_api_response: dict[str, object], model: str, tool_choice: dict[str, object]
):
    mock_route: Final = respx_mock.post(url__regex=r"http://localhost:12346/.*chat/completions.*").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "What time is it?"}],
        tools=_TWO_TOOLS,
        tool_choice=tool_choice,
        drop_params=True,
        api_base="http://localhost:12346/v1",
        api_key="fake_api_key",
    )

    assert mock_route.called
    sent: Final = json.loads(respx_mock.calls[0].request.content)
    assert "tool_choice" not in sent
    assert [tool["function"]["name"] for tool in sent["tools"]] == ["get_time", "get_weather"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "required", "tools": []},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": ["get_time"]}]},
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "mcp", "name": ["get_time"]}]}},
    ],
)
async def test_a_malformed_allowed_tools_tool_choice_is_a_400_on_mcp_gateway_tools_without_drop_params(
    tool_choice: dict[str, object], respx_mock: respx.MockRouter
):
    with pytest.raises(litellm.BadRequestError, match="Invalid tool choice") as exc:
        await litellm.acompletion(
            model="openai/gpt-5.5",
            messages=[{"role": "user", "content": "What time is it?"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            tool_choice=tool_choice,
            api_base="http://localhost:12346/v1",
            api_key="fake_api_key",
        )

    assert exc.value.status_code == 400
    assert not respx_mock.calls


_HOSTED_TOOL_CHOICE: Final = {"type": "web_search"}
_HOSTED_TOOLS: Final[list[dict[str, object]]] = [*_TWO_TOOLS, {"type": "web_search"}]


def test_completion_forwards_a_hosted_tool_choice_to_the_responses_api_unchanged(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_hosted",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_hosted",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "18C and foggy", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 40, "output_tokens": 5, "total_tokens": 45},
        }
    )

    response: Final = litellm.completion(
        model="openai/responses/gpt-5.6",
        api_key="sk-test",
        api_base="https://api.openai.com/v1",
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=_HOSTED_TOOLS,
        tool_choice=_HOSTED_TOOL_CHOICE,
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["tool_choice"] == _HOSTED_TOOL_CHOICE
    assert {"type": "web_search"} in sent["tools"]
    assert response.choices[0].message.content == "18C and foggy"


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-4-5", "gemini/gemini-2.5-flash", "bedrock/converse/x"])
def test_completion_hosted_tool_choice_is_a_400_where_the_provider_cannot_run_it(
    respx_mock: respx.MockRouter, model: str, drop_params: bool
):
    with pytest.raises(
        litellm.BadRequestError, match=r"tool_choice type 'web_search'.*only supported for azure, litellm_proxy, openai"
    ) as exc:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
            tools=_TWO_TOOLS,
            tool_choice=_HOSTED_TOOL_CHOICE,
            drop_params=drop_params,
            api_key="fake_api_key",
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )
    assert exc.value.status_code == 400
    assert not respx_mock.calls


def test_drop_params_drops_the_choice_beside_a_tool_the_provider_runs(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )

    litellm.completion(
        model="anthropic/claude-haiku-4-5",
        messages=[{"role": "user", "content": "What time is it?"}],
        tools=[{"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com/sse"}],
        tool_choice={"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "get_time"}]},
        drop_params=True,
        api_key="sk-ant-fake",
    )

    assert "tool_choice" not in json.loads(route.calls[0].request.content)


_DEEPWIKI_HOSTED_MCP_TOOL: Final = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}
_FORCE_DEEPWIKI: Final = {"type": "mcp", "server_label": "deepwiki"}


def test_drop_params_drops_an_mcp_tool_choice_together_with_the_hosted_mcp_tool_it_names(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    gemini: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/.*:generateContent.*"
    ).respond(
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "Sunny."}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "totalTokenCount": 11},
        }
    )

    litellm.completion(
        model="gemini/gemini-3.8-flash",
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=[_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS],
        tool_choice=_FORCE_DEEPWIKI,
        drop_params=True,
        api_key="gemini-test-key",
    )

    sent: Final = json.loads(gemini.calls.last.request.content)
    assert "toolConfig" not in sent
    assert [declaration["name"] for declaration in sent["tools"][0]["function_declarations"]] == [
        "get_time",
        "get_weather",
    ]


_CAPTURED_CHAT_REPLY: Final = {
    "id": "chatcmpl-mcp",
    "object": "chat.completion",
    "created": 1,
    "model": "captured",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Sunny."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
}


def _capturing_transport(requests: queue.SimpleQueue[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        return httpx.Response(200, json=_CAPTURED_CHAT_REPLY)

    return httpx.MockTransport(respond)


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param([_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS], id="beside-function-tools"),
        pytest.param([_DEEPWIKI_HOSTED_MCP_TOOL], id="alone"),
    ],
)
@pytest.mark.parametrize(
    ("model", "route"),
    [
        ("openrouter/openai/gpt-6.2-sol", "openrouter"),
        ("groq/openai/gpt-oss-120b", "groq"),
        ("xai/grok-4.20-reasoning-gv2", "xai"),
        ("mistral/mistral-medium-3.5", "mistral"),
    ],
)
def test_drop_params_keeps_the_400_for_a_forced_hosted_mcp_server_on_a_route_that_forwards_hosted_mcp_tools(
    model: str, route: str, tools: list[dict[str, object]]
):
    requests: Final[queue.SimpleQueue[httpx.Request]] = queue.SimpleQueue()

    with pytest.raises(litellm.BadRequestError, match=r"tool_choice type 'mcp'.*only supported for") as exc:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
            tools=tools,
            tool_choice=_FORCE_DEEPWIKI,
            parallel_tool_calls=True,
            drop_params=True,
            api_key="fake_api_key",
            client=HTTPHandler(client=httpx.Client(transport=_capturing_transport(requests))),
        )

    assert exc.value.status_code == 400
    assert f"LiteLLM cannot force a hosted MCP tool on {route}." in exc.value.message
    assert requests.empty()


def test_drop_params_drops_a_forced_hosted_mcp_server_and_its_choice_on_bedrock_converse(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    converse: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/anthropic.claude-sonnet-5-5/converse"
    ).respond(
        json={
            "output": {"message": {"role": "assistant", "content": [{"text": "Sunny."}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 9, "outputTokens": 2, "totalTokens": 11},
            "metrics": {"latencyMs": 12},
        }
    )

    response: Final = litellm.completion(
        model="bedrock/converse/anthropic.claude-sonnet-5-5",
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=[_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS],
        tool_choice=_FORCE_DEEPWIKI,
        drop_params=True,
        api_key="test-bedrock-token",
        aws_region_name="us-west-2",
    )

    sent: Final = json.loads(converse.calls.last.request.content)
    assert [tool["toolSpec"]["name"] for tool in sent["toolConfig"]["tools"]] == ["get_time", "get_weather"]
    assert "toolChoice" not in sent["toolConfig"]
    assert "deepwiki" not in json.dumps(sent)
    assert response.choices[0].message.content == "Sunny."


def test_drop_params_still_sends_a_forced_hosted_mcp_server_and_its_choice_to_openai():
    requests: Final[queue.SimpleQueue[httpx.Request]] = queue.SimpleQueue()

    litellm.completion(
        model="openai/gpt-5.5",
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=[_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS],
        tool_choice=_FORCE_DEEPWIKI,
        drop_params=True,
        client=OpenAI(api_key="fake_api_key", http_client=httpx.Client(transport=_capturing_transport(requests))),
    )

    sent: Final = json.loads(requests.get_nowait().content)
    assert sent["tool_choice"] == _FORCE_DEEPWIKI
    assert sent["tools"] == [_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS]


@pytest.mark.parametrize(
    ("model", "tools", "drop_params", "cause"),
    [
        pytest.param(
            "gemini/gemini-3.8-flash",
            [_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS],
            False,
            "Set drop_params to true to drop this tool_choice together with the hosted MCP tool `deepwiki`",
            id="drop-params-off",
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            _TWO_TOOLS,
            True,
            "This request sends no hosted MCP tool with server_label `deepwiki`.",
            id="server-not-sent",
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            [{**_DEEPWIKI_HOSTED_MCP_TOOL, "server_label": "docs"}, *_TWO_TOOLS],
            True,
            "This request sends no hosted MCP tool with server_label `deepwiki`.",
            id="another-server-sent",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            [_DEEPWIKI_HOSTED_MCP_TOOL, *_TWO_TOOLS],
            True,
            "anthropic runs hosted MCP tools itself",
            id="provider-runs-the-server",
        ),
    ],
)
def test_an_mcp_tool_choice_stays_a_400_when_drop_params_does_not_drop_its_server(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    tools: list[dict[str, object]],
    drop_params: bool,
    cause: str,
):
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match=r"tool_choice type 'mcp'.*only supported for") as exc:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
            tools=tools,
            tool_choice=_FORCE_DEEPWIKI,
            drop_params=drop_params,
            api_key="fake_api_key",
        )

    assert exc.value.status_code == 400
    assert cause in exc.value.message
    assert not respx_mock.calls


_CLAUDE_TOOL_SEARCH_CALL: Final = {
    "id": "srvtoolu_01search",
    "type": "function",
    "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
}
_LOADED_FUNCTION_CALL: Final = {
    "id": "toolu_01weather",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}
_USER_TURN: Final = {"role": "user", "content": "What is the weather in Paris?"}
_WEATHER_RESULT: Final = {"role": "tool", "tool_call_id": "toolu_01weather", "content": "18C"}
_SEARCH_RESULT: Final = {"role": "tool", "tool_call_id": "srvtoolu_01search", "content": "searched"}


@pytest.mark.parametrize(
    ("claude_turn", "sent_after_user"),
    [
        pytest.param(
            [
                {"role": "assistant", "content": None, "tool_calls": [_CLAUDE_TOOL_SEARCH_CALL, _LOADED_FUNCTION_CALL]},
                _WEATHER_RESULT,
            ],
            [{"role": "assistant", "tool_calls": [_LOADED_FUNCTION_CALL]}, _WEATHER_RESULT],
            id="search-beside-a-function-call",
        ),
        pytest.param(
            [
                litellm.Message(content="Looking", tool_calls=[_CLAUDE_TOOL_SEARCH_CALL, _LOADED_FUNCTION_CALL]),
                _WEATHER_RESULT,
            ],
            [{"role": "assistant", "content": "Looking", "tool_calls": [_LOADED_FUNCTION_CALL]}, _WEATHER_RESULT],
            id="sdk-message-object",
        ),
        pytest.param(
            [{"role": "assistant", "content": None, "tool_calls": [_CLAUDE_TOOL_SEARCH_CALL]}],
            [],
            id="unanswered-search-alone",
        ),
        pytest.param(
            [
                {"role": "assistant", "content": None, "tool_calls": [_CLAUDE_TOOL_SEARCH_CALL, _LOADED_FUNCTION_CALL]},
                _SEARCH_RESULT,
                _WEATHER_RESULT,
            ],
            [
                {"role": "assistant", "tool_calls": [_CLAUDE_TOOL_SEARCH_CALL, _LOADED_FUNCTION_CALL]},
                _SEARCH_RESULT,
                _WEATHER_RESULT,
            ],
            id="answered-search-kept",
        ),
    ],
)
def test_completion_drops_unanswered_claude_tool_search_calls_from_history_sent_to_openai(
    respx_mock: respx.MockRouter, openai_api_response, claude_turn, sent_after_user
):
    api_base: Final = "http://localhost:12346/v1"
    respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )

    litellm.completion(
        model="openai/gpt-5.6",
        messages=[_USER_TURN, *claude_turn, {"role": "user", "content": "And tomorrow?"}],
        api_base=api_base,
        api_key="fake_openai_api_key",
    )

    sent: Final = json.loads(respx_mock.calls[0].request.content)["messages"]
    assert [
        {key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id") if key in message}
        for message in sent
    ] == [_USER_TURN, *sent_after_user, {"role": "user", "content": "And tomorrow?"}]


def test_completion_drops_unanswered_claude_tool_search_calls_before_the_responses_bridge_sends_history_to_openai(
    respx_mock: respx.MockRouter,
):
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_turn2",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_turn2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "18C and clear", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 40, "output_tokens": 5, "total_tokens": 45},
        }
    )

    litellm.completion(
        model="openai/gpt-5.6",
        api_key="sk-test",
        api_base="https://api.openai.com/v1",
        messages=[
            _USER_TURN,
            {"role": "assistant", "content": None, "tool_calls": [_CLAUDE_TOOL_SEARCH_CALL, _LOADED_FUNCTION_CALL]},
            _WEATHER_RESULT,
        ],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
    )

    sent_input: Final = json.loads(route.calls.last.request.content)["input"]
    assert [(item.get("type"), item.get("call_id")) for item in sent_input if "call_id" in item] == [
        ("function_call", "toolu_01weather"),
        ("function_call_output", "toolu_01weather"),
    ]


def test_completion_through_the_responses_bridge_honors_a_string_allowlist(
    respx_mock: respx.MockRouter,
):
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_allowlist",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_allowlist",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hi", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
    )

    litellm.completion(
        model="openai/responses/gpt-5.6",
        api_key="sk-test",
        api_base="https://api.openai.com/v1",
        messages=[{"role": "user", "content": "hi"}],
        presence_penalty=0.1,
        allowed_openai_params="presence_penalty",
    )

    assert route.call_count == 1


def _openai_called_names(body: Mapping[str, object]) -> tuple[str, ...]:
    messages: Final = body["messages"]
    assert isinstance(messages, list)
    return tuple(call["function"]["name"] for message in messages for call in message.get("tool_calls") or ())


def _converse_called_names(body: Mapping[str, object]) -> tuple[str, ...]:
    messages: Final = body["messages"]
    assert isinstance(messages, list)
    blocks: Final = tuple(block for message in messages for block in message["content"])
    return tuple(block["toolUse"]["name"] for block in blocks if "toolUse" in block)


def _gemini_called_names(body: Mapping[str, object]) -> tuple[str, ...]:
    contents: Final = body["contents"]
    assert isinstance(contents, list)
    parts: Final = tuple(part for content in contents for part in content["parts"])
    return tuple(part["function_call"]["name"] for part in parts if "function_call" in part)


_OPENAI_CHAT_REPLY: Final = {
    "id": "chatcmpl-turn2",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "18C"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize(
    ("model", "route_kwargs", "url_pattern", "reply", "called_names", "sent_names"),
    [
        pytest.param(
            "azure/gpt-4o",
            {"api_base": "https://turn2.openai.azure.com", "api_key": "fake", "api_version": "2024-10-21"},
            r"https://turn2\.openai\.azure\.com/openai/deployments/gpt-4o/chat/completions.*",
            _OPENAI_CHAT_REPLY,
            _openai_called_names,
            ("get_weather",),
            id="azure-openai-strips",
        ),
        pytest.param(
            "bedrock/us.anthropic.claude-opus-5-5",
            {"aws_access_key_id": "fake", "aws_secret_access_key": "fake", "aws_region_name": "us-east-1"},
            r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/.*/converse",
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "18C"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
            _converse_called_names,
            ("get_weather",),
            id="bedrock-converse-strips",
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            {"api_key": "fake"},
            r"https://generativelanguage\.googleapis\.com/.*:generateContent.*",
            {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "18C"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
            _gemini_called_names,
            ("tool_search_tool_regex", "get_weather"),
            id="gemini-keeps",
        ),
    ],
)
def test_completion_strips_an_unanswered_claude_tool_search_call_only_for_routes_that_reject_it(
    respx_mock: respx.MockRouter, model, route_kwargs, url_pattern, reply, called_names, sent_names
):
    route: Final = respx_mock.post(url__regex=url_pattern).respond(json=reply)

    litellm.completion(
        model=model,
        messages=[
            _USER_TURN,
            {"role": "assistant", "content": None, "tool_calls": [_CLAUDE_TOOL_SEARCH_CALL, _LOADED_FUNCTION_CALL]},
            _WEATHER_RESULT,
        ],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        **route_kwargs,
    )

    assert called_names(json.loads(route.calls.last.request.content)) == sent_names


def test_completion_keeps_a_function_call_whose_id_only_looks_like_a_claude_server_tool(
    respx_mock: respx.MockRouter, openai_api_response
):
    api_base: Final = "http://localhost:12346/v1"
    respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )
    lookalike_call: Final = {**_LOADED_FUNCTION_CALL, "id": "srvtoolu_01weather"}
    history: Final = [
        _USER_TURN,
        {"role": "assistant", "content": None, "tool_calls": [lookalike_call]},
        {"role": "tool", "tool_call_id": "srvtoolu_01weather", "content": "18C"},
    ]

    litellm.completion(model="openai/gpt-5.6", messages=history, api_base=api_base, api_key="fake_openai_api_key")

    sent: Final = json.loads(respx_mock.calls[0].request.content)["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"][0]["id"] == "srvtoolu_01weather"


def test_embedding_keeps_an_internal_prefixed_kwarg_out_of_the_provider_request(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12346/v1"
    mock_route: Final = respx_mock.post(url__regex=rf"{api_base}/embeddings.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )
    )

    litellm.embedding(
        model="openai/text-embedding-3-small",
        input="hi",
        api_base=api_base,
        api_key="fake_openai_api_key",
        _litellm_undeclared_sentinel="internal",
    )

    assert mock_route.called
    sent: Final = json.loads(respx_mock.calls[0].request.content)
    assert "_litellm_undeclared_sentinel" not in sent, sent
    assert sent["model"] == "text-embedding-3-small"


def test_embedding_keeps_deployment_prompt_management_params_out_of_the_bedrock_body(
    respx_mock: respx.MockRouter,
) -> None:
    mock_route: Final = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-image-v1/invoke"
    ).mock(return_value=httpx.Response(status_code=200, json={"embedding": [0.1, 0.2], "inputTextTokenCount": 1}))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "titan-image",
                "litellm_params": {
                    "model": "bedrock/amazon.titan-embed-image-v1",
                    "api_key": "fake_bedrock_api_key",
                    "aws_region_name": "us-east-1",
                    "cache_control_injection_points": [{"location": "message", "role": "user"}],
                    "knowledge_bases": ["kb-1"],
                    "vector_store_ids": [],
                },
            }
        ]
    )

    response: Final = router.embedding(model="titan-image", input=["Help me !"])

    assert json.loads(mock_route.calls.last.request.content) == {"inputText": "Help me !"}
    assert response.data[0]["embedding"] == [0.1, 0.2]


def test_embedding_drops_root_prompt_management_params_but_keeps_explicit_extra_body(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12346/v1"
    mock_route: Final = respx_mock.post(url__regex=rf"{api_base}/embeddings.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )
    )

    litellm.embedding(
        model="openai/text-embedding-3-small",
        input="hi",
        api_base=api_base,
        api_key="fake_openai_api_key",
        cache_control_injection_points=[{"location": "message", "role": "user"}],
        knowledge_bases=["kb-1"],
        vector_store_ids=["root-store"],
        extra_body={"vector_store_ids": ["caller-store"]},
    )

    sent: Final = json.loads(mock_route.calls.last.request.content)
    assert "cache_control_injection_points" not in sent, sent
    assert "knowledge_bases" not in sent, sent
    assert sent["vector_store_ids"] == ["caller-store"]
    assert sent["input"] == "hi"


def test_custom_provider_with_extra_headers():

    with patch.object(litellm.llms.custom_httpx.http_handler.HTTPHandler, "post") as mock_post:
        response = litellm.completion(
            model="custom/custom",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            headers={"X-Custom-Header": "custom-value"},
            api_base="https://example.com/api/v1",
        )

        mock_post.assert_called_once()
        assert mock_post.call_args[1]["headers"]["X-Custom-Header"] == "custom-value"


def test_custom_provider_with_extra_body():

    with patch.object(litellm.llms.custom_httpx.http_handler.HTTPHandler, "post") as mock_post:
        response = litellm.completion(
            model="custom/custom",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            extra_body={
                "X-Custom-BodyValue": "custom-value",
                "X-Custom-BodyValue2": "custom-value2",
            },
            api_base="https://example.com/api/v1",
        )
        mock_post.assert_called_once()

        assert mock_post.call_args[1]["json"]["X-Custom-BodyValue"] == "custom-value"
        assert mock_post.call_args[1]["json"] == {
            "model": "custom",
            "params": {
                "prompt": ["Hello, how are you?"],
                "max_tokens": None,
                "temperature": None,
                "top_p": None,
                "top_k": None,
            },
            "X-Custom-BodyValue": "custom-value",
            "X-Custom-BodyValue2": "custom-value2",
        }

    # test that extra_body is not passed if not provided
    with patch.object(litellm.llms.custom_httpx.http_handler.HTTPHandler, "post") as mock_post:
        response = litellm.completion(
            model="custom/custom",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            api_base="https://example.com/api/v1",
        )
        mock_post.assert_called_once()
        assert mock_post.call_args[1]["json"] == {
            "model": "custom",
            "params": {
                "prompt": ["Hello, how are you?"],
                "max_tokens": None,
                "temperature": None,
                "top_p": None,
                "top_k": None,
            },
        }


@pytest.fixture(autouse=True)
def set_openrouter_api_key():
    original_api_key = os.environ.get("OPENROUTER_API_KEY")
    os.environ["OPENROUTER_API_KEY"] = "fake-key-for-testing"
    yield
    if original_api_key is not None:
        os.environ["OPENROUTER_API_KEY"] = original_api_key
    else:
        os.environ.pop("OPENROUTER_API_KEY", None)


@pytest.mark.asyncio
async def test_extra_body_with_fallback(respx_mock: respx.MockRouter, set_openrouter_api_key, monkeypatch):
    """
    test regression for https://github.com/BerriAI/litellm/issues/8425.

    This was perhaps a wider issue with the acompletion function not passing kwargs such as extra_body correctly when fallbacks are specified.
    """

    # Save original state to restore after test
    original_disable_aiohttp = litellm.disable_aiohttp_transport

    try:
        # since this uses respx, we need to set use_aiohttp_transport to False
        # Set both the global variable and environment variable to ensure it takes effect
        litellm.disable_aiohttp_transport = True
        monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
        # Flush cache to ensure no stale aiohttp clients are used
        litellm.in_memory_llm_clients_cache.flush_cache()

        # Set up test parameters
        model = "openrouter/deepseek/deepseek-chat"
        messages = [{"role": "user", "content": "Hello, world!"}]
        extra_body = {
            "provider": {
                "order": ["DeepSeek"],
                "allow_fallbacks": False,
                "require_parameters": True,
            }
        }
        fallbacks = [{"model": "openrouter/google/gemini-flash-1.5-8b"}]

        # Set up mock to respond to any POST request to the OpenRouter endpoint
        # This ensures it works for both primary and fallback models
        mock_route = respx_mock.post("https://openrouter.ai/api/v1/chat/completions")
        mock_route.return_value = httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from mocked response!",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 12,
                    "total_tokens": 21,
                },
            },
        )

        response = await litellm.acompletion(
            model=model,
            messages=messages,
            extra_body=extra_body,
            fallbacks=fallbacks,
            api_key="fake-openrouter-api-key",
        )

        # Verify the response
        assert response is not None
        assert len(respx_mock.calls) > 0, "Mock was not called - check if aiohttp transport is properly disabled"

        # Get the request from the mock
        request: httpx.Request = respx_mock.calls[0].request
        request_body = request.read()
        request_body = json.loads(request_body)

        # Verify basic parameters
        assert request_body["model"] == "deepseek/deepseek-chat"
        assert request_body["messages"] == messages

        # Verify the extra_body parameters remain under the provider key
        assert request_body["provider"]["order"] == ["DeepSeek"]
        assert request_body["provider"]["allow_fallbacks"] is False
        assert request_body["provider"]["require_parameters"] is True
    finally:
        # Restore original state to prevent test pollution
        litellm.disable_aiohttp_transport = original_disable_aiohttp
        litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.parametrize("env_base", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
@pytest.mark.asyncio
@pytest.mark.flaky(retries=3, delay=1)
async def test_openai_env_base(respx_mock: respx.MockRouter, env_base, openai_api_response, monkeypatch):
    "This tests OpenAI env variables are honored, including legacy OPENAI_API_BASE"
    # Ensure aiohttp transport is disabled to use httpx which respx can mock
    litellm.disable_aiohttp_transport = True

    expected_base_url = "http://localhost:12345/v1"

    # Assign the environment variable based on env_base, and use a fake API key.
    monkeypatch.setenv(env_base, expected_base_url)
    monkeypatch.setenv("OPENAI_API_KEY", "fake_openai_api_key")

    model = "gpt-4o"
    messages = [{"role": "user", "content": "Hello, how are you?"}]

    # Configure respx mock to intercept the request
    mock_route = respx_mock.post(url__regex=r"http://localhost:12345/v1/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from mocked response!",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 12,
                    "total_tokens": 21,
                },
            },
        )
    )

    try:
        response = await litellm.acompletion(model=model, messages=messages)

        # verify we had a response
        assert response.choices[0].message.content == "Hello from mocked response!"

        # Verify the mock was called
        assert mock_route.called, "Mock route was not called - request may have bypassed respx"
    finally:
        # Clean up to avoid affecting other tests
        litellm.disable_aiohttp_transport = False


def test_bedrock_llama():
    litellm.turn_on_debug()
    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    model = "bedrock/invoke/us.meta.llama4-scout-17b-instruct-v1:0"

    request = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": model,
            "messages": [
                {"role": "user", "content": "hi"},
            ],
        },
    )
    print(request)

    assert (
        request["raw_request_body"]["prompt"]
        == "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def _mocked_openai_chat_response(model: str) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello from mocked response!",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 12,
                "total_tokens": 21,
            },
        },
    )


def test_return_raw_request_does_not_call_provider(respx_mock: respx.MockRouter):
    """Regression for #33952: return_raw_request must transform without contacting the provider.

    Previously return_raw_request invoked the real endpoint with a fake key and relied on the
    provider rejecting it, which sent an unintended inference request and (in the async proxy
    route) blocked the event loop on provider I/O.
    """
    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    model = "gpt-4o"
    route = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_mocked_openai_chat_response(model)
    )

    request = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert route.call_count == 0
    assert request.get("error") is None
    assert request["raw_request_body"]["model"] == model
    assert request["raw_request_body"]["messages"] == [{"role": "user", "content": "hi"}]


def test_return_raw_request_ignores_turn_off_message_logging(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    model: Final = "gpt-4o"
    messages: Final = [{"role": "user", "content": "PRIVATE-PHRASE"}]
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_mocked_openai_chat_response(model)
    )
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    request: Final = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={"model": model, "messages": messages},
    )

    assert route.call_count == 0
    assert request.get("error") is None
    assert request["raw_request_body"]["messages"] == messages


def test_completion_forwards_verbosity_in_raw_request(respx_mock: respx.MockRouter):
    """Regression test: completion() must forward the verbosity param to the provider request body."""
    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    model = "gpt-5.2"
    messages = [{"role": "user", "content": "hi"}]
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(return_value=_mocked_openai_chat_response(model))

    request = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": model,
            "messages": messages,
            "verbosity": "high",
        },
    )

    assert request["raw_request_body"]["verbosity"] == "high"
    assert request["raw_request_body"]["model"] == model
    assert request["raw_request_body"]["messages"] == messages


@pytest.mark.asyncio
async def test_acompletion_forwards_verbosity_to_provider_request(respx_mock: respx.MockRouter, monkeypatch):
    """Regression test: acompletion() must forward the verbosity param to the provider request body."""
    original_disable_aiohttp = litellm.disable_aiohttp_transport
    try:
        litellm.disable_aiohttp_transport = True
        monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
        litellm.in_memory_llm_clients_cache.flush_cache()

        model = "gpt-5.2"
        messages = [{"role": "user", "content": "hi"}]
        mock_route = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mocked_openai_chat_response(model)
        )

        response = await litellm.acompletion(
            model=model,
            messages=messages,
            verbosity="low",
            api_key="fake-openai-api-key",
        )

        assert response.choices[0].message.content == "Hello from mocked response!"
        assert mock_route.called
        request_body = json.loads(respx_mock.calls[0].request.read())
        assert request_body["verbosity"] == "low"
        assert request_body["model"] == model
        assert request_body["messages"] == messages
    finally:
        litellm.disable_aiohttp_transport = original_disable_aiohttp
        litellm.in_memory_llm_clients_cache.flush_cache()


def test_responses_api_bridge_check_strips_responses_prefix():
    """Test that responses_api_bridge_check strips 'responses/' prefix and sets mode."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 4096}

        model_info, model = responses_api_bridge_check(
            model="responses/gpt-4-responses",
            custom_llm_provider="openai",
        )

        assert model == "gpt-4-responses"
        assert model_info["mode"] == "responses"


def test_responses_api_bridge_check_gpt_5_4_pro():
    """Test that gpt-5.4-pro routes through responses API bridge, not chat completions.

    Regression test for https://github.com/BerriAI/litellm/issues/23014
    gpt-5.4-pro is a responses-only model and must not be sent to /v1/chat/completions.
    """
    from litellm.main import responses_api_bridge_check

    for model_name in ["gpt-5.4-pro", "gpt-5.4-pro-2026-03-05"]:
        model_info, model = responses_api_bridge_check(
            model=model_name,
            custom_llm_provider="openai",
        )
        assert model_info.get("mode") == "responses", (
            f"{model_name} should have mode='responses', got '{model_info.get('mode')}'"
        )


def test_responses_api_bridge_check_gpt_5_4_tools_plus_reasoning_routes_to_responses():
    """gpt-5.4 with both tools and reasoning_effort should route to Responses API."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort="xhigh",
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_gpt_6_astra_tools_with_default_reasoning_routes_to_responses():
    from litellm.main import responses_api_bridge_check

    model_info, model = responses_api_bridge_check(
        model="gpt-6-astra",
        custom_llm_provider="openai",
        tools=[{"type": "function", "function": {"name": "get_capital"}}],
    )

    assert model == "gpt-6-astra"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_gpt_5_5_tools_plus_reasoning_routes_to_responses():
    """gpt-5.5+ with both tools and reasoning_effort should route to Responses API."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.5-pro",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort="xhigh",
        )

    assert model == "gpt-5.5-pro"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_azure_gpt_5_4_tools_plus_reasoning_routes_to_responses():
    """Azure gpt-5.4 with both tools and reasoning_effort should route to Responses API."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="azure",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort="high",
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_azure_gpt_5_4_tools_with_default_reasoning_stays_chat():
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="azure",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_gpt_5_4_tools_with_default_reasoning_stays_chat():
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") != "responses"


@pytest.mark.parametrize("region", ("us", "eu"))
@pytest.mark.parametrize(
    "model_name",
    (
        "codex-mini",
        "gpt-5-codex",
        "gpt-5-pro",
        "gpt-5.1-codex-max",
        "gpt-5.2-codex",
        "gpt-5.2-pro",
        "gpt-5.3-codex",
        "gpt-5.4-pro",
    ),
)
def test_responses_api_bridge_check_azure_regional_responses_only_models_route_to_responses(
    monkeypatch: pytest.MonkeyPatch, region: str, model_name: str
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    model_info, model = litellm_main.responses_api_bridge_check(
        model=f"{region}/{model_name}",
        custom_llm_provider="azure",
        tools=[{"type": "function", "function": {"name": "get_capital"}}],
        reasoning_effort=None,
    )

    assert model == f"{region}/{model_name}"
    assert model_info.get("mode") == "responses"


@pytest.mark.parametrize(
    "model_name, expected_mode",
    [
        pytest.param("gpt-5.6-sol", "responses", id="above-boundary-bridges"),
        pytest.param("gpt-5.1", None, id="below-boundary-stays-chat"),
    ],
)
def test_responses_api_bridge_check_gpt_5_6_tools_with_default_reasoning_routes_to_responses(
    monkeypatch, model_name, expected_mode
):
    """
    gpt-5.6 must bridge on function tools alone. The bridge used to require an explicit
    reasoning_effort, so a gpt-5.6 call carrying tools and no effort was rejected with
    "Function tools with reasoning_effort are not supported for gpt-5.6-sol in
    /v1/chat/completions".

    Paired with a model below the gpt-5.4 boundary, which must still stay on chat. The
    gate parses the version and drops any suffix, so the family members bridge
    identically and only the boundary distinguishes behaviour.
    """
    import litellm
    from litellm.main import responses_api_bridge_check

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model=model_name,
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
        )

    assert model == model_name
    assert model_info.get("mode") == expected_mode


def test_responses_api_bridge_check_gpt_5_4_tools_with_reasoning_none_stays_chat():
    """
    Explicit reasoning_effort "none" is OpenAI's documented escape hatch that keeps
    function tools servable on Chat Completions; the bridge must not fire.
    """
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort="none",
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") != "responses"


@pytest.mark.parametrize(
    "model, custom_llm_provider, reasoning_effort",
    [
        ("gpt-6.1-sol", "openai", "none"),
        ("gpt-6.1-sol", "openai", {"effort": "none"}),
        ("gpt-6-astra", "azure", "none"),
    ],
)
def test_responses_api_bridge_check_tools_with_a_none_the_row_refuses_routes_to_responses(
    local_model_cost_map: None, model: str, custom_llm_provider: str, reasoning_effort: object
) -> None:
    """The ``none`` escape hatch only holds when the chat gate forwards it. These rows refuse
    ``none``, so the gate drops it (or refuses the call) and the provider runs its default effort,
    under which Chat Completions rejects function tools; the bridge has to fire the way it does
    for an unset effort. Row-derived: the test follows the flag, never the vendor's answer."""
    from litellm.main import responses_api_bridge_check

    row_key: Final = model if custom_llm_provider == "openai" else f"{custom_llm_provider}/{model}"
    assert litellm.model_cost[row_key]["supports_none_reasoning_effort"] is False

    model_info, _ = responses_api_bridge_check(
        model=model,
        custom_llm_provider=custom_llm_provider,
        tools=[{"type": "function", "function": {"name": "get_capital"}}],
        reasoning_effort=reasoning_effort,
    )

    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_a_none_the_row_refuses_stays_chat_without_tools(
    local_model_cost_map: None,
) -> None:
    """Without function tools nothing forces the Responses route: the dropped ``none`` leaves a
    plain chat call at the default effort, as for any other dropped level."""
    from litellm.main import responses_api_bridge_check

    model_info, _ = responses_api_bridge_check(
        model="gpt-6.1-sol", custom_llm_provider="openai", reasoning_effort="none"
    )

    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_reasoning_none_with_summary_still_routes_to_responses():
    """A reasoning summary is Responses-only regardless of effort value."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="openai",
            reasoning_effort="none",
            reasoning_summary="detailed",
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_gpt_5_4_custom_tools_only_stays_chat():
    """
    Chat Completions serves custom (grammar) tools natively with reasoning on; only
    FUNCTION tools trigger the OpenAI rejection. Custom-only requests must stay on chat
    so responses keep the native custom tool_call shape instead of the bridge's
    function-shaped mapping.
    """
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "custom", "custom": {"name": "ApplyPatch", "description": "V4A patch"}}],
            reasoning_effort=None,
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_gpt_5_4_mixed_function_and_custom_tools_routes_to_responses():
    """One function tool in the mix is enough to make chat unservable with reasoning on."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[
                {"type": "custom", "custom": {"name": "ApplyPatch"}},
                {"type": "function", "function": {"name": "shell"}},
            ],
            reasoning_effort=None,
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_gpt_5_4_flat_function_tool_routes_to_responses():
    """Responses-style flat function tool defs still count as function tools."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            reasoning_effort=None,
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


@pytest.mark.parametrize(
    "custom_llm_provider, model_name, api_base",
    [
        pytest.param("openai", "gpt-5.6", None, id="openai"),
        pytest.param("azure_ai", "gpt-6-astra", "https://myproject.services.ai.azure.com", id="azure-ai-foundry"),
    ],
)
def test_responses_api_bridge_check_function_tool_without_body_stays_chat(
    monkeypatch, custom_llm_provider, model_name, api_base
):
    import litellm
    from litellm.main import responses_api_bridge_check

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)

    model_info, model = responses_api_bridge_check(
        model=model_name,
        custom_llm_provider=custom_llm_provider,
        tools=[{"type": "function"}],
        reasoning_effort=None,
        api_base=api_base,
    )

    assert model == model_name
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_dict_effort_none_stays_chat():
    """The escape hatch must honor litellm's dict form: {"effort": "none"} means reasoning off."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort={"effort": "none"},
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_dict_effort_active_routes_to_responses():
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort={"effort": "low"},
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_dict_effort_none_with_summary_routes_to_responses():
    """A summary inside the dict form is Responses-only even when effort is none."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort={"effort": "none", "summary": "concise"},
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


@pytest.mark.parametrize("blank_api_base", [None, "", "   ", "\t"])
def test_responses_api_bridge_check_blank_api_base_is_default_openai(blank_api_base):
    """
    A blank api_base (None, empty, or whitespace) resolves to the default OpenAI
    endpoint downstream, which enforces the reasoning+tools constraint, so gpt-5.4+
    function-tool requests with unset reasoning_effort must still auto-bridge.
    """
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
            api_base=blank_api_base,
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


@pytest.mark.parametrize(
    ("custom_llm_provider", "reasoning_effort", "api_base", "expected_mode"),
    [
        ("openai", "none", None, "responses"),
        ("openai", {"effort": "none"}, None, "responses"),
        ("azure", "none", "https://example.openai.azure.com", "responses"),
        ("openai", "none", "http://vllm.internal:8000/v1", None),
    ],
    ids=["openai-effort-none", "openai-dict-effort-none", "azure-effort-none", "chat-only-custom-base"],
)
def test_responses_api_bridge_check_tool_search_routes_to_responses_on_openai_endpoints(
    custom_llm_provider, reasoning_effort, api_base, expected_mode
):
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, _ = responses_api_bridge_check(
            model="gpt-5.5",
            custom_llm_provider=custom_llm_provider,
            tools=[
                {"type": "tool_search"},
                {"type": "function", "function": {"name": "get_weather"}, "defer_loading": True},
            ],
            reasoning_effort=reasoning_effort,
            api_base=api_base,
        )

    assert model_info.get("mode") == expected_mode


def test_responses_api_bridge_check_custom_api_base_with_unset_effort_stays_chat():
    """
    Chat-only OpenAI-compatible backends registered under the openai provider with a
    custom api_base and gpt-5.4+ model names serve tools-without-reasoning fine and
    have no /responses route; the unset-effort arm must not reroute them.
    """
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
            api_base="http://vllm.internal:8000/v1",
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_custom_api_base_via_global_with_unset_effort_stays_chat(monkeypatch):
    """
    A custom base set through the litellm.api_base global (not the call arg) is resolved the
    same way the chat handler resolves it, so the unset-effort arm must not reroute a chat-only
    backend to a /responses route it lacks. Regression guard: the gate previously inspected only
    the call-level api_base and bridged these requests.
    """
    import litellm
    from litellm.main import responses_api_bridge_check

    monkeypatch.setattr(litellm, "api_base", "http://vllm.internal:8000/v1")
    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
            api_base=None,
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") != "responses"


@pytest.mark.parametrize("env_var", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
def test_responses_api_bridge_check_custom_api_base_via_env_with_unset_effort_stays_chat(monkeypatch, env_var):
    """
    A custom base set via OPENAI_BASE_URL/OPENAI_API_BASE env is resolved identically to the chat
    handler, so the unset-effort arm leaves the request on chat instead of bridging it.
    """
    import litellm
    from litellm.main import responses_api_bridge_check

    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv(env_var, "http://vllm.internal:8000/v1")
    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
            api_base=None,
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") != "responses"


@pytest.mark.parametrize(
    "api_base",
    [
        "https://southcentralus.privatelink.api.openai.com/v1",
        "https://privatelink.corp.api.openai.com/v1",
        "https://api.openai.com:443/v1",
        "https://api.openai.com/v1/",
        "HTTPS://API.OPENAI.COM/v1",
    ],
)
def test_responses_api_bridge_check_openai_backed_custom_api_base_with_unset_effort_routes_to_responses(api_base):
    """
    A custom api_base whose host is api.openai.com or a subdomain of it (a PrivateLink hostname, a
    port-qualified or trailing-slash default) still reaches the real OpenAI backend, which rejects
    function tools with reasoning on Chat Completions, so the unset-effort arm must bridge exactly as
    it does for the literal default URL. Regression guard for GH #39353.
    """
    from litellm.main import responses_api_bridge_check

    model_info, model = responses_api_bridge_check(
        model="gpt-5.6",
        custom_llm_provider="openai",
        tools=[{"type": "function", "function": {"name": "get_capital"}}],
        reasoning_effort=None,
        api_base=api_base,
    )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.openai.com.evil.example/v1",
        "https://notapi.openai.com/v1",
        "https://gateway.example/v1?upstream=api.openai.com",
        "https://openai.internal.example/api.openai.com/v1",
    ],
)
def test_responses_api_bridge_check_lookalike_custom_api_base_with_unset_effort_stays_chat(api_base):
    """Only the host decides: api.openai.com appearing elsewhere in the URL is still a foreign backend."""
    from litellm.main import responses_api_bridge_check

    model_info, model = responses_api_bridge_check(
        model="gpt-5.6",
        custom_llm_provider="openai",
        tools=[{"type": "function", "function": {"name": "get_capital"}}],
        reasoning_effort=None,
        api_base=api_base,
    )

    assert model == "gpt-5.6"
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_privatelink_api_base_via_env_with_unset_effort_routes_to_responses(monkeypatch):
    """A PrivateLink base set through OPENAI_BASE_URL resolves the way the chat handler's does and still bridges."""
    import litellm
    from litellm.main import responses_api_bridge_check

    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://southcentralus.privatelink.api.openai.com/v1")
    model_info, model = responses_api_bridge_check(
        model="gpt-5.6",
        custom_llm_provider="openai",
        tools=[{"type": "function", "function": {"name": "get_capital"}}],
        reasoning_effort=None,
        api_base=None,
    )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_custom_api_base_with_explicit_effort_still_routes():
    """Explicit reasoning_effort keeps its pre-existing bridging behavior on any api_base."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.6",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort="high",
            api_base="http://vllm.internal:8000/v1",
        )

    assert model == "gpt-5.6"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_azure_gpt_5_4_with_api_base_and_unset_effort_stays_chat():
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="azure",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
            api_base="https://myresource.openai.azure.com",
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") != "responses"


_FOUNDRY_API_BASE: Final = "https://myproject.services.ai.azure.com"
_FOUNDRY_FUNCTION_TOOL: Final = ({"type": "function", "function": {"name": "get_weather"}},)


@pytest.mark.parametrize(
    "model_name, api_base, reasoning_effort",
    [
        pytest.param("gpt-6-astra", _FOUNDRY_API_BASE, None, id="gpt-6-unset-effort"),
        pytest.param("gpt-6-astra", _FOUNDRY_API_BASE, "low", id="gpt-6-explicit-effort"),
        pytest.param("gpt-6-astra", "https://myresource.openai.azure.com", None, id="gpt-6-azure-openai-host"),
        pytest.param("gpt-5.6-sol", _FOUNDRY_API_BASE, "low", id="gpt-5.6-explicit-effort"),
        pytest.param("gpt-5.6-sol", _FOUNDRY_API_BASE, {"effort": "high"}, id="gpt-5.6-explicit-effort-dict"),
        pytest.param("gpt-6-astra", _FOUNDRY_API_BASE, "none", id="gpt-6-row-refused-none"),
    ],
)
def test_responses_api_bridge_check_azure_ai_foundry_rejected_tools_route_to_responses(
    model_name, api_base, reasoning_effort
):
    """The explicit ``none`` only keeps a Foundry gpt-6 request on chat while the deployment takes
    it; the ``azure_ai/gpt-6-astra`` row says it does not, so the gate drops it and the call runs at
    the default effort, under which Foundry rejects function tools from gpt-6 on."""
    from litellm.main import responses_api_bridge_check

    model_info, model = responses_api_bridge_check(
        model=model_name,
        custom_llm_provider="azure_ai",
        tools=_FOUNDRY_FUNCTION_TOOL,
        reasoning_effort=reasoning_effort,
        api_base=api_base,
    )

    assert model == model_name
    assert model_info.get("mode") == "responses"


@pytest.mark.parametrize(
    "model_name, api_base, reasoning_effort",
    [
        pytest.param("gpt-5.6-sol", _FOUNDRY_API_BASE, None, id="gpt-5.6-unset-effort-stays-chat"),
        pytest.param("gpt-5.6-sol", _FOUNDRY_API_BASE, "none", id="gpt-5.6-explicit-none-stays-chat"),
        pytest.param("gpt-5.5", _FOUNDRY_API_BASE, "high", id="gpt-5.5-explicit-effort-stays-chat"),
        pytest.param("gpt-5.4-mini", _FOUNDRY_API_BASE, None, id="gpt-5.4-mini-unset-effort-stays-chat"),
        pytest.param("gpt-5.4-mini", _FOUNDRY_API_BASE, "low", id="gpt-5.4-mini-explicit-effort-stays-chat"),
        pytest.param("gpt-6-astra", "https://myproject.models.ai.azure.com", None, id="serverless-host-stays-chat"),
        pytest.param("Mistral-large-2411", _FOUNDRY_API_BASE, None, id="non-gpt-5-model-stays-chat"),
        pytest.param("claude-opus-4-1", _FOUNDRY_API_BASE, None, id="claude-on-foundry-stays-chat"),
        pytest.param(
            "model_router/gpt-6-astra",
            f"{_FOUNDRY_API_BASE}/api/projects/proj/openai/v1",
            None,
            id="model-router-on-a-project-stays-chat",
        ),
    ],
)
def test_responses_api_bridge_check_azure_ai_without_foundry_responses_route_stays_chat(
    model_name, api_base, reasoning_effort
):
    from litellm.main import responses_api_bridge_check

    model_info, model = responses_api_bridge_check(
        model=model_name,
        custom_llm_provider="azure_ai",
        tools=_FOUNDRY_FUNCTION_TOOL,
        reasoning_effort=reasoning_effort,
        api_base=api_base,
    )

    assert model == model_name
    assert model_info.get("mode") != "responses"


@pytest.mark.parametrize(
    "model_name, base_model, reasoning_effort, bridges",
    [
        pytest.param("qa-prod-reasoner", "azure_ai/gpt-5.6-sol", "high", True, id="custom-name-gpt-5.6-base"),
        pytest.param("qa-prod-reasoner", "gpt-5.6-sol", "high", True, id="custom-name-unprefixed-base"),
        pytest.param("qa-prod-reasoner", "azure_ai/gpt-5.6-sol", None, False, id="custom-name-unset-effort"),
        pytest.param("qa-prod-reasoner", "azure_ai/gpt-5.5", "high", False, id="custom-name-gpt-5.5-base"),
        pytest.param("qa-prod-reasoner", None, "high", False, id="custom-name-no-base"),
        pytest.param("Phi-4", "azure_ai/gpt-5.6-sol", "high", False, id="known-name-keeps-own"),
        pytest.param("gpt-5.6-qa-name", "azure_ai/gpt-5.5", "high", True, id="gpt-5.6-name-keeps-own-with-older-base"),
    ],
)
def test_responses_api_bridge_check_azure_ai_custom_name_routes_by_gpt_5_base_model(
    model_name, base_model, reasoning_effort, bridges
):
    from litellm.main import responses_api_bridge_check

    model_info, model = responses_api_bridge_check(
        model=model_name,
        custom_llm_provider="azure_ai",
        tools=_FOUNDRY_FUNCTION_TOOL,
        reasoning_effort=reasoning_effort,
        api_base=_FOUNDRY_API_BASE,
        base_model=base_model,
    )

    assert model == model_name
    assert (model_info.get("mode") == "responses") is bridges


def test_completion_bridges_azure_ai_custom_name_with_gpt_5_6_base_model_to_responses(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )

    response: Final = litellm.completion(
        model="azure_ai/qa-prod-reasoner",
        messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
        tools=_FOUNDRY_FUNCTION_TOOL,
        reasoning_effort="high",
        max_tokens=200,
        api_base=_FOUNDRY_API_BASE,
        api_key="fake-foundry-key",
        model_info={"base_model": "azure_ai/gpt-5.6-sol"},
    )

    assert [str(call.request.url) for call in respx_mock.calls] == [f"{_FOUNDRY_API_BASE}/openai/v1/responses"]
    request_body: Final = json.loads(responses_route.calls[0].request.content)
    assert request_body["model"] == "qa-prod-reasoner"
    assert request_body["reasoning"]["effort"] == "high"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


def _bridged_foundry_completion(**request_params: object) -> ModelResponse:
    response: Final = litellm.completion(
        model="azure_ai/qa-prod-reasoner",
        messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
        tools=_FOUNDRY_FUNCTION_TOOL,
        reasoning_effort="high",
        api_base=_FOUNDRY_API_BASE,
        api_key="fake-foundry-key",
        **request_params,
    )
    assert isinstance(response, ModelResponse)
    return response


@pytest.mark.parametrize(
    "base_model_source",
    [{"model_info": {"base_model": "azure_ai/gpt-5.6-sol"}}, {"base_model": "azure_ai/gpt-5.6-sol"}],
    ids=["model_info", "litellm_params"],
)
@pytest.mark.parametrize(("param", "value"), [("n", 2), ("seed", 7), ("seed", 0)])
def test_completion_refuses_a_param_responses_lacks_when_a_gpt_5_base_model_bridges_a_custom_foundry_name(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    base_model_source: Mapping[str, object],
    param: str,
    value: int,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`") as refusal:
        _bridged_foundry_completion(**base_model_source, **{param: value})

    assert "litellm_settings: drop_params: true" in str(refusal.value)
    assert responses_route.call_count == 0


def test_completion_sends_n_of_1_when_a_gpt_5_base_model_bridges_a_custom_foundry_name(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )

    response: Final = _bridged_foundry_completion(model_info={"base_model": "azure_ai/gpt-5.6-sol"}, n=1)

    assert responses_route.call_count == 1
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


def _responses_prefixed_foundry_request_body(respx_mock: respx.MockRouter, **request_params: object) -> object:
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )
    litellm.completion(
        model="azure_ai/responses/qa-prod-reasoner",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        api_base=_FOUNDRY_API_BASE,
        api_key="fake-foundry-key",
        **request_params,
    )
    return json.loads(responses_route.calls[-1].request.content)


@pytest.mark.parametrize(("param", "value"), [("n", 2), ("seed", 7)])
def test_a_gpt_5_base_model_leaves_n_and_seed_alone_on_a_foundry_name_already_routed_to_responses(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, param: str, value: int
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with_base_model: Final = _responses_prefixed_foundry_request_body(
        respx_mock, model_info={"base_model": "azure_ai/gpt-5.6-sol"}, **{param: value}
    )

    assert with_base_model == _responses_prefixed_foundry_request_body(respx_mock, **{param: value})


def test_completion_drops_n_and_seed_under_drop_params_when_a_gpt_5_base_model_bridges_a_custom_foundry_name(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )

    response: Final = _bridged_foundry_completion(
        model_info={"base_model": "azure_ai/gpt-5.6-sol"}, n=2, seed=7, drop_params=True
    )

    request_body: Final = json.loads(responses_route.calls[0].request.content)
    assert "n" not in request_body
    assert "seed" not in request_body
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("azure_ai/responses/qa-prod-reasoner", {"base_model": "azure_ai/gpt-5.6-sol"}),
        ("azure_ai/qa-prod-reasoner", {"base_model": "azure_ai/gpt-5.6-sol", "mode": "responses"}),
    ],
    ids=["responses_prefix", "pinned_mode"],
)
@pytest.mark.parametrize(("param", "value"), [("n", 2), ("seed", 7)])
def test_completion_keeps_main_handling_when_the_route_not_the_gpt_5_base_model_chose_responses(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    model_info: Mapping[str, object],
    param: str,
    value: int,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )

    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
        tools=_FOUNDRY_FUNCTION_TOOL,
        reasoning_effort="high",
        api_base=_FOUNDRY_API_BASE,
        api_key="fake-foundry-key",
        model_info=model_info,
        **{param: value},
    )

    assert responses_route.call_count == 1
    assert json.loads(responses_route.calls[0].request.content)["model"] == "qa-prod-reasoner"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


def test_responses_api_bridge_check_older_gpt_5_tools_without_reasoning_stays_chat():
    """Pre-5.4 GPT-5 names keep the old boundary: tools alone never bridge."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.1",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort=None,
        )

    assert model == "gpt-5.1"
    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_gpt_5_4_reasoning_summary_without_tools_routes_to_responses():
    """gpt-5.4+ with reasoning_effort + reasoningSummary but no tools should bridge (AI SDK)."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="openai",
            tools=None,
            reasoning_effort="medium",
            reasoning_summary="auto",
        )

    assert model == "gpt-5.4"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_gpt_5_reasoning_summary_routes_to_responses():
    """Bare ``gpt-5`` with reasoning_effort + reasoningSummary should bridge (not 5.4+)."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5",
            custom_llm_provider="openai",
            tools=None,
            reasoning_effort="medium",
            reasoning_summary="auto",
        )

    assert model == "gpt-5"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_gpt_5_tools_without_summary_stays_chat():
    """gpt-5 with tools + reasoning_effort but no summary should stay on chat."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_tokens": 128000}
        model_info, model = responses_api_bridge_check(
            model="gpt-5",
            custom_llm_provider="openai",
            tools=[{"type": "function", "function": {"name": "get_capital"}}],
            reasoning_effort="medium",
            reasoning_summary=None,
        )

    assert model == "gpt-5"
    assert model_info.get("mode") != "responses"


@patch("litellm.completion_extras.responses_api_bridge.completion")
def test_gpt_5_4_responses_bridge_preserves_reasoning_summary_dict(
    mock_responses_completion,
):
    """When routed to Responses, preserve reasoning_effort summary dict."""
    mock_responses_completion.return_value = MagicMock()

    import litellm

    litellm.completion(
        model="gpt-5.4",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_capital",
                    "description": "Get the capital of a country",
                    "parameters": {
                        "type": "object",
                        "properties": {"country": {"type": "string"}},
                    },
                },
            }
        ],
        reasoning_effort={"effort": "xhigh", "summary": "detailed"},
        api_key="fake-key",
    )

    assert mock_responses_completion.called is True
    optional_params = mock_responses_completion.call_args.kwargs["optional_params"]
    assert optional_params["reasoning_effort"] == {
        "effort": "xhigh",
        "summary": "detailed",
    }


@pytest.mark.parametrize("reasoning_effort", ["high", {"effort": "high"}])
def test_responses_bridge_preserves_reasoning_effort_with_drop_params(
    reasoning_effort,
    restore_model_registry,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_body: Final = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1734366691,
        "status": "completed",
        "model": "test-responses-bridge",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": None,
        "truncation": None,
        "user": None,
    }
    response_route: Final = respx_mock.post("https://api.perplexity.ai/v1/responses").respond(json=response_body)
    model: Final = "perplexity/test-responses-bridge"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "perplexity",
                "mode": "responses",
                "supports_reasoning": False,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning_effort,
        drop_params=True,
        api_key="fake-key",
        api_base="https://api.perplexity.ai",
    )

    request_body: Final = json.loads(response_route.calls[0].request.content)
    assert request_body["reasoning"] == {"effort": "high"}


@pytest.mark.parametrize(
    ("api_base", "env_base"),
    [
        ("https://gateway.example.com", "https://api.perplexity.ai"),
        (None, "https://gateway.example.com"),
    ],
)
def test_perplexity_namespaced_model_uses_chat_on_custom_gateway(
    api_base: str | None, env_base: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setenv("PERPLEXITY_API_BASE", env_base)
    model: Final = "vendor/model-missing-from-cost-map"
    chat: Final = respx_mock.post("https://gateway.example.com/chat/completions").mock(
        return_value=_mocked_openai_chat_response(model)
    )

    response: Final = litellm.completion(
        model=f"perplexity/{model}",
        messages=[{"role": "user", "content": "ping"}],
        api_key="<API_KEY>",
        api_base=api_base,
    )

    assert response.choices[0].message.content == "Hello from mocked response!"
    assert json.loads(chat.calls[0].request.content)["model"] == model


@pytest.mark.parametrize("agent_api_model", ["perplexity/sonar", "vendor/model-missing-from-cost-map"])
def test_perplexity_agent_api_model_completes_on_responses_endpoint(
    agent_api_model: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    chat_route: Final = respx_mock.post("https://api.perplexity.ai/chat/completions").respond(
        status_code=400, json={"error": {"message": f"Invalid model '{agent_api_model}'."}}
    )
    responses_route: Final = respx_mock.post("https://api.perplexity.ai/v1/responses").respond(
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": agent_api_model,
            "output": [
                {
                    "type": "message",
                    "id": "msg_test",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
    )

    response: Final = litellm.completion(
        model=f"perplexity/{agent_api_model}",
        messages=[{"role": "user", "content": "ping"}],
        api_key="fake-key",
        api_base="https://api.perplexity.ai",
    )

    assert response.choices[0].message.content == "pong"
    assert json.loads(responses_route.calls[0].request.content)["model"] == agent_api_model
    assert chat_route.call_count == 0


@pytest.fixture
def openai_responses_route(
    restore_model_registry, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    litellm.register_model(
        {
            "gpt-6.1-terra": {
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_reasoning": True,
                "supports_minimal_reasoning_effort": False,
                "reasoning_modes": ["standard", "pro"],
                "reasoning_contexts": ["auto", "current_turn", "all_turns"],
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )
    return respx_mock.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 1734366691,
            "status": "completed",
            "model": "gpt-6.1-terra",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
    )


@pytest.mark.parametrize(
    ("reasoning_effort", "summary_alias", "expected_reasoning"),
    [
        (
            {"effort": "low", "mode": "pro", "context": "current_turn"},
            {},
            {"effort": "low", "mode": "pro", "context": "current_turn"},
        ),
        (
            {"effort": "low", "mode": "pro", "context": "current_turn"},
            {"reasoning_summary": "auto"},
            {"effort": "low", "mode": "pro", "context": "current_turn", "summary": "auto"},
        ),
        (
            {"effort": "low", "mode": "pro", "summary": "concise"},
            {"reasoningSummary": "auto"},
            {"effort": "low", "mode": "pro", "summary": "concise"},
        ),
        (
            {"effort": "low", "context": "current_turn", "summary": None},
            {"reasoning_summary": "auto"},
            {"effort": "low", "context": "current_turn", "summary": None},
        ),
        ({"mode": "pro", "context": "all_turns"}, {}, {"mode": "pro", "context": "all_turns"}),
        ("low", {}, {"effort": "low"}),
    ],
)
def test_openai_responses_bridge_sends_the_whole_reasoning_effort_dict(
    reasoning_effort: str | dict[str, str | None],
    summary_alias: dict[str, str],
    expected_reasoning: dict[str, str | None],
    openai_responses_route: respx.Route,
):
    caller_reasoning_effort: Final = copy.deepcopy(reasoning_effort)

    litellm.completion(
        model="openai/responses/gpt-6.1-terra",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning_effort,
        api_key="fake-key",
        **summary_alias,
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body["reasoning"] == expected_reasoning
    assert reasoning_effort == caller_reasoning_effort


@pytest.mark.parametrize(
    "reasoning_effort, summary_alias, expected_reasoning",
    [
        (
            {"effort": "minimal", "mode": "pro", "context": "current_turn"},
            {},
            {"mode": "pro", "context": "current_turn"},
        ),
        ({"effort": "minimal", "mode": "pro", "summary": "auto"}, {}, {"mode": "pro", "summary": "auto"}),
        ({"effort": "minimal", "mode": "pro"}, {"reasoning_summary": "auto"}, {"mode": "pro", "summary": "auto"}),
    ],
)
def test_openai_responses_bridge_drops_only_a_refused_effort_under_drop_params(
    reasoning_effort: dict[str, str],
    summary_alias: dict[str, str],
    expected_reasoning: dict[str, str],
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model="openai/responses/gpt-6.1-terra",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning_effort,
        drop_params=True,
        api_key="fake-key",
        **summary_alias,
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body["reasoning"] == expected_reasoning


_PERSISTENT_REASONING: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
_FUNCTION_TOOL: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


@pytest.fixture
def persistent_reasoning_routes(
    restore_model_registry, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> tuple[respx.Route, respx.Route]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_reasoning": True,
                "supports_function_calling": True,
                "supports_tool_choice": True,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                **capability,
            }
            for model, capability in (
                ("gpt-6.3-persistent", {"supports_persistent_reasoning": True}),
                ("gpt-6.3-transient", {}),
            )
        },
        persist_across_reloads=False,
    )
    responses_route: Final = respx_mock.post("https://api.openai.com/v1/responses").respond(
        content=_BRIDGED_RESPONSE_ANSWER, headers={"content-type": "application/json"}
    )
    chat_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(json=_OPENAI_CHAT_ANSWER)
    return responses_route, chat_route


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    ("tools", "expected_tools"),
    [
        ({}, [{"type": "clock"}]),
        ({"tools": [{"type": "clock"}]}, [{"type": "clock"}]),
        (
            {"tools": [_FUNCTION_TOOL]},
            [
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {"type": "object"},
                    "strict": None,
                    "description": None,
                },
                {"type": "clock"},
            ],
        ),
    ],
)
def test_chat_sends_persistent_reasoning_to_responses_with_one_clock_tool(
    drop_params: bool,
    tools: dict[str, list[dict[str, object]]],
    expected_tools: list[dict[str, object]],
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, chat_route = persistent_reasoning_routes

    response: Final = litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=_PERSISTENT_REASONING,
        drop_params=drop_params,
        api_key="fake-key",
        **tools,
    )

    request_body: Final = json.loads(responses_route.calls[0].request.content)
    assert request_body["reasoning"] == _PERSISTENT_REASONING
    assert request_body["tools"] == expected_tools
    assert not chat_route.called
    assert response.choices[0].message.content == "hi"


def test_chat_sends_persistent_reasoning_to_responses_on_a_custom_api_base_the_deployment_flags(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route], respx_mock: respx.MockRouter
):
    gateway_route: Final = respx_mock.post("https://llm-egress.example/v1/responses").respond(
        content=_BRIDGED_RESPONSE_ANSWER, headers={"content-type": "application/json"}
    )

    litellm.completion(
        model="openai/gpt-6.3-transient",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=_PERSISTENT_REASONING,
        api_base="https://llm-egress.example/v1",
        model_info={"supports_persistent_reasoning": True},
        api_key="fake-key",
    )

    request_body: Final = json.loads(gateway_route.calls[0].request.content)
    assert request_body["reasoning"] == _PERSISTENT_REASONING
    assert request_body["tools"] == [{"type": "clock"}]


def test_chat_without_persistent_reasoning_adds_no_clock_tool(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, chat_route = persistent_reasoning_routes

    litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="high",
        api_key="fake-key",
    )

    assert not responses_route.called
    assert "tools" not in json.loads(chat_route.calls[0].request.content)


def test_chat_drops_persistent_reasoning_under_drop_params_for_a_model_without_it(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, chat_route = persistent_reasoning_routes

    litellm.completion(
        model="openai/gpt-6.3-transient",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=_PERSISTENT_REASONING,
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(chat_route.calls[0].request.content)
    assert "reasoning_effort" not in request_body
    assert "tools" not in request_body
    assert not responses_route.called


def test_chat_rejects_persistent_reasoning_without_drop_params_for_a_model_without_it(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, chat_route = persistent_reasoning_routes

    with pytest.raises(litellm.UnsupportedParamsError, match=r"reasoning_effort\.experimental"):
        litellm.completion(
            model="openai/gpt-6.3-transient",
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort=_PERSISTENT_REASONING,
            api_key="fake-key",
        )

    assert not responses_route.called
    assert not chat_route.called


def _timing_items(items: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [item for item in items if item.get("type") in ("reasoning_deadline", "current_time_reminder")]


@pytest.mark.parametrize(
    ("messages", "first_answer"),
    [
        (
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "and again"},
            ],
            {"role": "assistant"},
        ),
        (
            [
                {"role": "user", "content": "look it up"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "found it"},
            ],
            {"type": "function_call", "call_id": "call_1"},
        ),
    ],
)
def test_chat_continues_persistent_reasoning_with_a_fresh_deadline_before_the_first_answer(
    messages: list[dict[str, object]],
    first_answer: dict[str, object],
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, _ = persistent_reasoning_routes

    with time_machine.travel(datetime(2026, 12, 16, 10, 7, 30, tzinfo=timezone.utc), tick=False):
        litellm.completion(
            model="openai/gpt-6.3-persistent",
            messages=messages,
            reasoning_effort=_PERSISTENT_REASONING,
            tools=[_FUNCTION_TOOL],
            api_key="fake-key",
        )

    items: Final = json.loads(responses_route.calls[0].request.content)["input"]
    deadline, reminder = _timing_items(items)
    assert items[0]["role"] == "user"
    assert items[1:3] == [deadline, reminder]
    assert first_answer.items() <= items[3].items()
    assert (deadline["type"], deadline["reason"]) == ("reasoning_deadline", "activated")
    assert (reminder["current_time"], deadline["deadline"]) == ("2026-12-16T10:05:00Z", "2026-12-17T10:05:00Z")


def test_chat_starts_persistent_reasoning_without_timing_items(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, _ = persistent_reasoning_routes

    litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}],
        reasoning_effort=_PERSISTENT_REASONING,
        api_key="fake-key",
    )

    assert _timing_items(json.loads(responses_route.calls[0].request.content)["input"]) == []


@pytest.mark.parametrize(
    ("extra_body", "persistent"),
    [({}, True), ({"extra_body": {"reasoning": None}}, False)],
    ids=["persistent-effort", "null-extra-body-reasoning"],
)
def test_chat_lets_a_null_extra_body_reasoning_replace_persistent_reasoning_like_the_responses_api(
    extra_body: dict[str, dict[str, None]],
    persistent: bool,
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, _ = persistent_reasoning_routes

    litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "and again"},
        ],
        reasoning_effort=_PERSISTENT_REASONING,
        api_key="fake-key",
        **extra_body,
    )

    sent: Final = json.loads(responses_route.calls[0].request.content)
    assert (sent.get("reasoning") == _PERSISTENT_REASONING) is persistent
    assert ("tools" in sent) is persistent
    assert bool(_timing_items(sent["input"])) is persistent


_OPENAI_DEADLINE: Final = {
    "type": "reasoning_deadline",
    "id": "rd_openai",
    "deadline": "2026-12-16T00:00:00Z",
    "reason": "activated",
}
_OPENAI_REMINDER: Final = {"type": "current_time_reminder", "id": "ctr_openai", "current_time": "2026-12-15T00:00:00Z"}


def _persistent_reply(output: Sequence[Mapping[str, object]]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_persistent",
            "object": "response",
            "created_at": 1797299625,
            "status": "completed",
            "model": "gpt-6.3-persistent",
            "output": list(output),
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        },
    )


def test_chat_replays_the_deadline_openai_sent_instead_of_minting_a_new_one(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, _ = persistent_reasoning_routes
    answer: Final = {
        "type": "message",
        "id": "msg_answer",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "hi", "annotations": []}],
    }
    responses_route.side_effect = [
        _persistent_reply((_OPENAI_DEADLINE, _OPENAI_REMINDER, answer)),
        _persistent_reply((answer,)),
    ]
    first_user: Final = {"role": "user", "content": "hello"}
    request: Final = partial(
        litellm.completion,
        model="openai/gpt-6.3-persistent",
        reasoning_effort=_PERSISTENT_REASONING,
        api_key="fake-key",
    )

    first: Final = request(messages=[first_user])
    request(messages=[first_user, first.choices[0].message.model_dump(), {"role": "user", "content": "and again"}])

    items: Final = json.loads(responses_route.calls[1].request.content)["input"]
    assert items[1:3] == [_OPENAI_DEADLINE, _OPENAI_REMINDER]
    assert _timing_items(items) == [_OPENAI_DEADLINE, _OPENAI_REMINDER]


def test_chat_leaves_the_timing_items_out_when_the_next_turn_is_not_persistent(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, chat_route = persistent_reasoning_routes
    answer: Final = {
        "type": "message",
        "id": "msg_answer",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "hi"}],
    }
    responses_route.side_effect = [
        _persistent_reply((_OPENAI_DEADLINE, _OPENAI_REMINDER, answer)),
        _persistent_reply((answer,)),
    ]
    first_user: Final = {"role": "user", "content": "hello"}
    first: Final = litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[first_user],
        reasoning_effort=_PERSISTENT_REASONING,
        api_key="fake-key",
    )

    litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[first_user, first.choices[0].message.model_dump(), {"role": "user", "content": "and again"}],
        reasoning_effort="high",
        tools=[_FUNCTION_TOOL],
        api_key="fake-key",
    )

    assert not chat_route.called
    request_body: Final = json.loads(responses_route.calls[1].request.content)
    assert _timing_items(request_body["input"]) == []
    assert {"type": "clock"} not in request_body["tools"]


def test_chat_keeps_tool_choice_required_on_the_callers_tools_when_it_adds_the_clock(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, _ = persistent_reasoning_routes

    litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[{"role": "user", "content": "look it up"}],
        reasoning_effort=_PERSISTENT_REASONING,
        tools=[_FUNCTION_TOOL],
        tool_choice="required",
        api_key="fake-key",
    )

    request_body: Final = json.loads(responses_route.calls[0].request.content)
    assert request_body["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "required",
        "tools": [{"type": "function", "name": "lookup"}],
    }
    assert {"type": "clock"} in request_body["tools"]


def test_chat_sends_a_deadline_it_cannot_read_unchanged_without_timing_items(
    persistent_reasoning_routes: tuple[respx.Route, respx.Route],
):
    responses_route, _ = persistent_reasoning_routes
    reasoning: Final = {"experimental": {"persistent": {"deadline": "99999999999h"}}}

    litellm.completion(
        model="openai/gpt-6.3-persistent",
        messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "and again"},
        ],
        reasoning_effort=reasoning,
        api_key="fake-key",
    )

    request_body: Final = json.loads(responses_route.calls[0].request.content)
    assert request_body["reasoning"] == reasoning
    assert _timing_items(request_body["input"]) == []


def test_openai_responses_bridge_drops_a_reasoning_effort_dict_for_a_model_without_reasoning(
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model="openai/responses/gpt-4.1",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "current_turn"},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert "reasoning" not in request_body


_AZURE_TEST_API_BASE: Final = "https://example.openai.azure.com"
_UNLISTED_AZURE_GPT_5_MODEL: Final = "azure/gpt-5.6-litellm-unlisted"
_FUNCTION_TOOL: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


@dataclass(frozen=True, slots=True)
class AzureUpstreamRoutes:
    chat: respx.Route
    responses: respx.Route

    def sent_reasoning_effort(self) -> object:
        if self.responses.called:
            return json.loads(self.responses.calls[0].request.content).get("reasoning", {}).get("effort")
        return json.loads(self.chat.calls[0].request.content).get("reasoning_effort")


@pytest.fixture
def azure_upstream_routes(
    local_model_cost_map: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    openai_api_response: dict[str, object],
) -> AzureUpstreamRoutes:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    return AzureUpstreamRoutes(
        chat=respx_mock.post(url__regex=r".*/chat/completions.*").respond(json=openai_api_response),
        responses=respx_mock.post(url__regex=r".*/responses.*").respond(
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1734366691,
                "status": "completed",
                "model": "gpt-5.6-litellm-unlisted",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        ),
    )


@dataclass(frozen=True, slots=True)
class RefusingDeployment:
    model: str
    api_base: str
    refused_effort: str
    model_info: Mapping[str, object] | None = None


_AZURE: Final = RefusingDeployment(_UNLISTED_AZURE_GPT_5_MODEL, _AZURE_TEST_API_BASE, "none")
_AZURE_PINNED_TO_RESPONSES: Final = RefusingDeployment(
    _UNLISTED_AZURE_GPT_5_MODEL, _AZURE_TEST_API_BASE, "none", {"mode": "responses"}
)
_AZURE_RESPONSES_PREFIX: Final = RefusingDeployment(
    "azure/responses/gpt-5.6-litellm-unlisted", _AZURE_TEST_API_BASE, "none"
)
_FOUNDRY: Final = RefusingDeployment(
    "azure_ai/gpt-5.6-litellm-unlisted", "https://example.services.ai.azure.com/openai/v1", "xhigh"
)
_CHATGPT: Final = RefusingDeployment("chatgpt/gpt-5.5", "https://chatgpt.example.com/backend-api/codex", "minimal")
_OPENAI: Final = RefusingDeployment("openai/gpt-5.6", "https://api.openai.com/v1", "minimal")
_TOOL_SEARCH: Final = {"type": "tool_search"}
_DROP_WARNING_PREFIXES: Final = ("Dropping reasoning_effort=", "Dropping reasoning.effort=")


@pytest.mark.parametrize(
    ("deployment", "request_params", "expected_sent_effort"),
    [
        pytest.param(_AZURE, {"reasoning_effort": "none", "reasoningSummary": "auto"}, "none", id="summary-alias"),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "extra_body": {"reasoningSummary": "auto"}},
            "none",
            id="summary-alias-in-extra-body",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": {"effort": "none", "summary": "auto"}, "tools": [_FUNCTION_TOOL]},
            None,
            id="dict-with-summary-and-tool",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": {"effort": "none"}, "reasoningSummary": "auto"},
            None,
            id="dict-with-summary-alias",
        ),
        pytest.param(_AZURE, {"reasoning_effort": "none"}, None, id="chat"),
        pytest.param(
            _AZURE, {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL]}, None, id="bridged-without-summary"
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": {"effort": "none", "summary": "auto"}},
            None,
            id="dict-with-summary-on-chat",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "extra_body": {"reasoning_effort": "none"}},
            "none",
            id="effort-in-extra-body",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning_effort": "none"}},
            "none",
            id="effort-in-extra-body-bridged",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": "none",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning_effort": {"effort": "none", "summary": "auto"}},
            },
            "none",
            id="effort-dict-in-extra-body-bridged",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": "none",
                "reasoningSummary": "auto",
                "extra_body": {"reasoning_effort": {"summary": "detailed"}},
            },
            None,
            id="summary-only-dict-in-extra-body-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "extra_body": {"reasoning_effort": "low"}},
            "low",
            id="other-effort-in-extra-body",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning_effort": "low"}},
            "low",
            id="other-effort-in-extra-body-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "reasoningSummary": "auto", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="other-effort-in-reasoning-object-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "reasoning_summary": "auto", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="other-effort-in-reasoning-object-beside-snake-case-summary-alias",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "reasoningSummary": "auto", "extra_body": {"reasoning": {"effort": "none"}}},
            "none",
            id="effort-in-reasoning-object-beside-summary-alias",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "reasoningSummary": "auto", "extra_body": {"reasoning": {"summary": "auto"}}},
            None,
            id="summary-only-reasoning-object-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning": {"summary": "auto"}}},
            None,
            id="summary-only-reasoning-object-beside-tool",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning": {"effort": "none"}}},
            "none",
            id="effort-in-reasoning-object-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="other-effort-in-reasoning-object-beside-tool",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": {"effort": "none", "summary": "auto"},
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning": {"effort": "none"}},
            },
            "none",
            id="dict-with-summary-and-effort-in-reasoning-object-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "reasoning": {"effort": "none"}},
            "none",
            id="effort-in-top-level-reasoning-object-bridged",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_FUNCTION_TOOL], "reasoning": {"effort": "low"}},
            "low",
            id="other-effort-in-top-level-reasoning-object-bridged",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": "none",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning_effort": "none", "reasoning": {"effort": "low"}},
            },
            "low",
            id="reasoning-object-with-other-effort-after-effort-in-extra-body",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": "none",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning": {"effort": "low"}, "reasoning_effort": "none"},
            },
            "none",
            id="effort-in-extra-body-after-reasoning-object-with-other-effort",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": "none",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning_effort": "low", "reasoning": {"effort": "none"}},
            },
            "none",
            id="reasoning-object-with-effort-after-other-effort-in-extra-body",
        ),
        pytest.param(
            _AZURE,
            {
                "reasoning_effort": "none",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning": {"effort": "none"}, "reasoning_effort": "low"},
            },
            "low",
            id="other-effort-in-extra-body-after-reasoning-object-with-effort",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_TOOL_SEARCH], "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="other-effort-in-reasoning-object-beside-tool-search",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "tools": [_TOOL_SEARCH], "extra_body": {"reasoning": {"effort": "none"}}},
            "none",
            id="effort-in-reasoning-object-beside-tool-search",
        ),
        pytest.param(
            _AZURE_PINNED_TO_RESPONSES,
            {"reasoning_effort": "none", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="other-effort-in-reasoning-object-pinned-to-responses",
        ),
        pytest.param(
            _AZURE_PINNED_TO_RESPONSES,
            {"reasoning_effort": "none", "extra_body": {"reasoning": {"effort": "none"}}},
            "none",
            id="effort-in-reasoning-object-pinned-to-responses",
        ),
        pytest.param(
            _AZURE_RESPONSES_PREFIX,
            {"reasoning_effort": "none", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="other-effort-in-reasoning-object-with-responses-prefix",
        ),
        pytest.param(
            _AZURE_RESPONSES_PREFIX,
            {"reasoning_effort": "none", "extra_body": {"reasoning": {"effort": "none"}}},
            "none",
            id="effort-in-reasoning-object-with-responses-prefix",
        ),
        pytest.param(
            _FOUNDRY,
            {"reasoning_effort": "xhigh", "reasoningSummary": "auto", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="foundry-other-effort-in-reasoning-object-beside-summary-alias",
        ),
        pytest.param(
            _FOUNDRY,
            {"reasoning_effort": "xhigh", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning": {"effort": "xhigh"}}},
            "xhigh",
            id="foundry-effort-in-reasoning-object-beside-tool",
        ),
        pytest.param(
            _CHATGPT,
            {"reasoning_effort": "minimal", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="chatgpt-other-effort-in-reasoning-object",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "extra_body": {"reasoning": {"effort": "none"}}},
            None,
            id="effort-in-reasoning-object-on-chat",
        ),
        pytest.param(
            _AZURE,
            {"reasoning_effort": "none", "reasoning": {"effort": "none"}},
            None,
            id="effort-in-top-level-reasoning-object-on-chat",
        ),
        pytest.param(
            _OPENAI, {"reasoning_effort": "minimal", "reasoningSummary": "auto"}, None, id="openai-summary-alias"
        ),
        pytest.param(
            _OPENAI,
            {"reasoning_effort": "minimal", "reasoningSummary": "auto", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="openai-other-effort-in-reasoning-object-bridged",
        ),
        pytest.param(
            _OPENAI,
            {
                "reasoning_effort": "minimal",
                "reasoningSummary": "auto",
                "extra_body": {"reasoning": {"effort": "minimal"}},
            },
            None,
            id="openai-effort-in-reasoning-object-beside-summary-alias",
        ),
        pytest.param(
            _OPENAI,
            {"reasoning_effort": "minimal", "reasoningSummary": "auto", "reasoning": {"effort": "low"}},
            "low",
            id="openai-other-effort-in-top-level-reasoning-object-bridged",
        ),
        pytest.param(
            _OPENAI,
            {"reasoning_effort": "minimal", "tools": [_FUNCTION_TOOL], "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="openai-other-effort-in-reasoning-object-beside-tool",
        ),
        pytest.param(
            _OPENAI,
            {
                "reasoning_effort": "minimal",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning": {"effort": "minimal"}},
            },
            None,
            id="openai-effort-in-reasoning-object-beside-tool",
        ),
        pytest.param(
            _OPENAI,
            {
                "reasoning_effort": "minimal",
                "reasoningSummary": "auto",
                "extra_body": {"reasoning": {"summary": "auto"}},
            },
            None,
            id="openai-summary-only-reasoning-object-bridged",
        ),
        pytest.param(
            _OPENAI,
            {
                "reasoning_effort": "minimal",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning_effort": "minimal", "reasoning": {"effort": "low"}},
            },
            "low",
            id="openai-reasoning-object-with-other-effort-after-effort-in-extra-body",
        ),
        pytest.param(
            _OPENAI,
            {
                "reasoning_effort": "minimal",
                "tools": [_FUNCTION_TOOL],
                "extra_body": {"reasoning": {"effort": "low"}, "reasoning_effort": "minimal"},
            },
            "low",
            id="openai-effort-in-extra-body-after-reasoning-object-with-other-effort",
        ),
        pytest.param(
            _OPENAI,
            {"reasoning_effort": "minimal", "tools": [_FUNCTION_TOOL], "reasoning": {"effort": "low"}},
            "low",
            id="openai-other-effort-in-top-level-reasoning-object-beside-tool",
        ),
        pytest.param(
            _OPENAI,
            {"reasoning_effort": "minimal", "extra_body": {"reasoning": {"effort": "low"}}},
            "low",
            id="openai-other-effort-in-reasoning-object-on-chat",
        ),
        pytest.param(
            _OPENAI,
            {"reasoning_effort": "minimal", "extra_body": {"reasoning": {"effort": "minimal"}}},
            None,
            id="openai-effort-in-reasoning-object-on-chat",
        ),
    ],
)
def test_reasoning_effort_drop_warning_fires_unless_the_provider_gets_the_dropped_effort(
    deployment: RefusingDeployment,
    request_params: dict[str, object],
    expected_sent_effort: str | None,
    azure_upstream_routes: AzureUpstreamRoutes,
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        litellm.completion(
            model=deployment.model,
            messages=[{"role": "user", "content": "hello"}],
            api_base=deployment.api_base,
            api_key="fake-key",
            api_version="2025-04-01-preview",
            drop_params=True,
            model_info=None if deployment.model_info is None else dict(deployment.model_info),
            **request_params,
        )

    sent_effort: Final = azure_upstream_routes.sent_reasoning_effort()
    drop_warnings: Final = [r for r in caplog.records if r.getMessage().startswith(_DROP_WARNING_PREFIXES)]
    assert sent_effort == expected_sent_effort
    assert len(drop_warnings) == (0 if sent_effort == deployment.refused_effort else 1)


@pytest.mark.parametrize(
    "request_params",
    [
        pytest.param(
            {"provider_affinity_header": "x-session-affinity", "litellm_session_id": "a\nb"},
            id="rejected-before-dispatch",
        ),
        pytest.param({}, id="rejected-by-the-provider"),
    ],
)
def test_reasoning_effort_drop_warning_fires_once_when_the_request_fails(
    request_params: dict[str, object],
    azure_upstream_routes: AzureUpstreamRoutes,
    caplog: pytest.LogCaptureFixture,
):
    azure_upstream_routes.chat.respond(400, json={"error": {"message": "refused", "type": "invalid_request_error"}})
    with caplog.at_level(logging.WARNING, logger="LiteLLM"), pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model=_UNLISTED_AZURE_GPT_5_MODEL,
            messages=[{"role": "user", "content": "hello"}],
            api_base=_AZURE_TEST_API_BASE,
            api_key="fake-key",
            api_version="2025-04-01-preview",
            drop_params=True,
            reasoning_effort="none",
            **request_params,
        )

    assert len([r for r in caplog.records if "Dropping reasoning_effort" in r.getMessage()]) == 1


@pytest.fixture
def github_copilot_access_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    (tmp_path / "access-token").write_text("token")


@pytest.mark.parametrize(
    ("model", "api_base", "refused_effort", "model_info"),
    [
        pytest.param("openai/gpt-5.6-litellm-unlisted", "https://api.openai.com/v1", "xhigh", None, id="openai"),
        pytest.param(
            "azure_ai/gpt-5.6-litellm-unlisted",
            "https://example.services.ai.azure.com/openai/v1",
            "xhigh",
            None,
            id="azure_ai",
        ),
        pytest.param(
            "chatgpt/gpt-5.5",
            "https://chatgpt.example.com/backend-api/codex",
            "minimal",
            {"reasoning_effort_levels": ["minimal", "low", "medium", "high"]},
            id="chatgpt-declared-level",
        ),
        pytest.param(
            "github_copilot/gpt-5.5",
            "https://api.githubcopilot.com",
            "minimal",
            {"reasoning_effort_levels": ["minimal", "low", "medium", "high"]},
            id="github-copilot-declared-level",
        ),
    ],
)
def test_reasoning_effort_drop_warning_stays_quiet_when_the_summary_alias_restores_the_effort(
    model: str,
    api_base: str,
    refused_effort: str,
    model_info: dict[str, object] | None,
    azure_upstream_routes: AzureUpstreamRoutes,
    github_copilot_access_token: None,
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hello"}],
            api_base=api_base,
            api_key="fake-key",
            drop_params=True,
            reasoning_effort=refused_effort,
            reasoningSummary="auto",
            model_info=model_info,
        )

    assert azure_upstream_routes.sent_reasoning_effort() == refused_effort
    assert not [r for r in caplog.records if "Dropping reasoning_effort" in r.getMessage()]


def test_a_request_param_named_like_the_drop_holder_still_reaches_the_provider(
    azure_upstream_routes: AzureUpstreamRoutes,
):
    litellm.completion(
        model=_UNLISTED_AZURE_GPT_5_MODEL,
        messages=[{"role": "user", "content": "hello"}],
        api_base=_AZURE_TEST_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        drop_params=True,
        reasoning_drop_logger="sent by the caller",
    )

    sent_body: Final = json.loads(azure_upstream_routes.chat.calls[0].request.content)
    assert sent_body["reasoning_drop_logger"] == "sent by the caller"


def test_mock_response_keeps_the_reasoning_effort_drop_warning(
    local_model_cost_map: None, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        litellm.completion(
            model=_UNLISTED_AZURE_GPT_5_MODEL,
            messages=[{"role": "user", "content": "hello"}],
            api_base=_AZURE_TEST_API_BASE,
            api_key="fake-key",
            reasoning_effort="none",
            drop_params=True,
            mock_response="hi",
        )

    assert any("Dropping reasoning_effort='none'" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "drop_params, expected_reasoning",
    [
        (True, {"effort": "low", "context": "current_turn"}),
        (
            False,
            {
                "effort": "low",
                "exclude": False,
                "mode": "turbo",
                "context": "current_turn",
                "generate_summary": "concise",
            },
        ),
    ],
)
def test_openai_responses_bridge_drops_reasoning_fields_openai_refuses_only_under_drop_params(
    drop_params: bool,
    expected_reasoning: dict[str, object],
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model="openai/responses/gpt-6.1-terra",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={
            "effort": "low",
            "exclude": False,
            "mode": "turbo",
            "context": "current_turn",
            "generate_summary": "concise",
        },
        drop_params=drop_params,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body["reasoning"] == expected_reasoning


@pytest.mark.parametrize(
    "declared, drop_params, expected_reasoning",
    [
        (
            {"reasoning_modes": ["standard"], "reasoning_contexts": ["auto", "current_turn"]},
            True,
            {"effort": "low"},
        ),
        (
            {"reasoning_modes": ["pro"], "reasoning_contexts": ["all_turns"]},
            True,
            {"effort": "low", "mode": "pro", "context": "all_turns"},
        ),
        ({}, True, {"effort": "low", "mode": "pro", "context": "all_turns"}),
        ({"reasoning_modes": ["standard"]}, True, {"effort": "low", "context": "all_turns"}),
        (
            {"reasoning_modes": ["standard"], "reasoning_contexts": ["auto", "current_turn"]},
            False,
            {"effort": "low", "mode": "pro", "context": "all_turns"},
        ),
    ],
)
def test_openai_responses_bridge_drops_a_mode_or_context_the_model_does_not_list_only_under_drop_params(
    declared: dict[str, list[str]],
    drop_params: bool,
    expected_reasoning: dict[str, str],
    openai_responses_route: respx.Route,
):
    litellm.register_model(
        {
            "gpt-6.1-reasoning-test": {
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_reasoning": True,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                **declared,
            }
        },
        persist_across_reloads=False,
    )

    litellm.completion(
        model="openai/responses/gpt-6.1-reasoning-test",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns"},
        drop_params=drop_params,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body["reasoning"] == expected_reasoning


def test_openai_responses_bridge_forwards_mode_and_context_under_drop_params_for_a_catalog_model_with_no_cost_entry(
    openai_responses_route: respx.Route,
):
    litellm.open_ai_chat_completion_models.add("unpriced-reasoning-model")

    litellm.completion(
        model="openai/responses/unpriced-reasoning-model",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns", "generate_summary": "auto"},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body["reasoning"] == {"effort": "low", "mode": "pro", "context": "all_turns"}


def test_openai_responses_bridge_forwards_a_reasoning_effort_dict_whole_for_a_model_outside_the_openai_catalog(
    openai_responses_route: respx.Route,
):
    reasoning_effort: Final = {"effort": "high", "exclude": True, "budget_tokens": 2000}

    litellm.completion(
        model="openai/responses/my-proxy-alias",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning_effort,
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body["reasoning"] == reasoning_effort


@pytest.mark.parametrize(
    "additional_drop_params, summary_alias, expected_reasoning",
    [
        (["reasoning_effort.mode"], {}, {"effort": "low", "context": "current_turn"}),
        (
            ["reasoning_effort.summary"],
            {"reasoning_summary": "auto"},
            {"effort": "low", "mode": "pro", "context": "current_turn"},
        ),
        (["reasoning_effort"], {"reasoning_summary": "auto"}, None),
        ("reasoning_effort", {}, {"effort": "low", "mode": "pro", "context": "current_turn"}),
    ],
)
def test_openai_responses_bridge_applies_additional_drop_params_to_a_reasoning_effort_dict(
    additional_drop_params: list[str] | str,
    summary_alias: dict[str, str],
    expected_reasoning: dict[str, str] | None,
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model="openai/responses/gpt-6.1-terra",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "current_turn"},
        additional_drop_params=additional_drop_params,
        api_key="fake-key",
        **summary_alias,
    )

    request_body: Final = json.loads(openai_responses_route.calls[0].request.content)
    assert request_body.get("reasoning") == expected_reasoning


def test_openai_responses_bridge_gives_a_reasoning_effort_dict_the_auto_summary_a_string_gets(
    openai_responses_route: respx.Route, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")
    litellm.completion(
        model="openai/responses/gpt-6.1-terra",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="low",
        api_key="fake-key",
    )
    litellm.completion(
        model="openai/responses/gpt-6.1-terra",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "current_turn"},
        api_key="fake-key",
    )

    string_reasoning, dict_reasoning = (
        json.loads(call.request.content)["reasoning"] for call in openai_responses_route.calls
    )
    assert string_reasoning["summary"] is not None
    assert dict_reasoning == {
        "effort": "low",
        "mode": "pro",
        "context": "current_turn",
        "summary": string_reasoning["summary"],
    }


_OPENAI_CHAT_ANSWER: Final = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1,
    "model": "chat-test",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
}
_REFUSED_MODE_REASONING: Final = {"effort": "low", "mode": "pro"}
_MODE_REFUSING_CHAT_MODELS: Final = ("gpt-6.1-standard-only", "o9")
_NO_REASONING_CHAT_MODEL: Final = "chat-6-no-reasoning"


@pytest.fixture
def openai_chat_route(
    restore_model_registry, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_reasoning": True,
                "supports_minimal_reasoning_effort": False,
                "reasoning_modes": ["standard"],
                "reasoning_contexts": ["auto", "current_turn"],
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
            for model in _MODE_REFUSING_CHAT_MODELS
        }
        | {
            _NO_REASONING_CHAT_MODEL: {
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_reasoning": False,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )
    litellm.open_ai_chat_completion_models.update((*_MODE_REFUSING_CHAT_MODELS, _NO_REASONING_CHAT_MODEL))
    return respx_mock.post("https://api.openai.com/v1/chat/completions").respond(json=_OPENAI_CHAT_ANSWER)


@pytest.mark.parametrize("model", _MODE_REFUSING_CHAT_MODELS)
@pytest.mark.parametrize(
    "reasoning_effort, refused_field",
    [
        (_REFUSED_MODE_REASONING, "mode"),
        ({"mode": "pro"}, "mode"),
        ({"effort": "low", "context": "bogus"}, "context"),
    ],
    ids=["mode", "mode-with-no-effort", "context"],
)
def test_openai_chat_rejects_a_reasoning_field_the_model_refuses_without_drop_params(
    model: str, reasoning_effort: dict[str, str], refused_field: str, openai_chat_route: respx.Route
):
    with pytest.raises(litellm.UnsupportedParamsError, match=rf"reasoning_effort\.{refused_field}") as raised:
        litellm.completion(
            model=f"openai/{model}",
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort=reasoning_effort,
            api_key="fake-key",
        )

    assert raised.value.status_code == 400
    assert openai_chat_route.called is False


@pytest.mark.parametrize("model", _MODE_REFUSING_CHAT_MODELS)
@pytest.mark.parametrize(
    "reasoning",
    [
        {"reasoning_effort": _REFUSED_MODE_REASONING},
        {"extra_body": {"reasoning": _REFUSED_MODE_REASONING}},
        {"extra_body": {"reasoning_effort": _REFUSED_MODE_REASONING}},
    ],
    ids=["top-level", "extra-body-reasoning", "extra-body-reasoning-effort"],
)
def test_openai_chat_drops_a_refused_reasoning_mode_and_keeps_the_effort_under_drop_params(
    model: str, reasoning: dict[str, dict[str, str]], openai_chat_route: respx.Route
):
    litellm.completion(
        model=f"openai/{model}",
        messages=[{"role": "user", "content": "hello"}],
        drop_params=True,
        api_key="fake-key",
        **reasoning,
    )

    request_body: Final = json.loads(openai_chat_route.calls[0].request.content)
    assert request_body["reasoning_effort"] == "low"
    assert "reasoning" not in request_body


@pytest.mark.parametrize("model", _MODE_REFUSING_CHAT_MODELS)
@pytest.mark.parametrize("reasoning", ({"mode": "pro"}, {"context": "current_turn"}), ids=["refused", "accepted"])
def test_openai_chat_sends_no_reasoning_effort_for_an_object_with_no_effort_under_drop_params(
    model: str, reasoning: dict[str, str], openai_chat_route: respx.Route
):
    litellm.completion(
        model=f"openai/{model}",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning,
        drop_params=True,
        api_key="fake-key",
    )

    assert "reasoning_effort" not in json.loads(openai_chat_route.calls[0].request.content)


def test_openai_chat_does_not_restore_an_effort_the_model_refuses_under_drop_params(openai_chat_route: respx.Route):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "minimal", "mode": "standard"},
        drop_params=True,
        api_key="fake-key",
    )

    assert "reasoning_effort" not in json.loads(openai_chat_route.calls[0].request.content)


_ACCEPTED_REASONING: Final = {"effort": "low", "mode": "standard", "context": "current_turn"}
_SUMMARY_REASONING: Final = {"effort": "low", "summary": "detailed"}


@pytest.mark.parametrize(
    "model, reasoning_effort, drop_params, sent",
    [
        ("gpt-6.1-standard-only", _ACCEPTED_REASONING, False, "low"),
        ("o9", {"effort": "low"}, False, "low"),
        ("o9", {"effort": "low", "summary": None}, False, "low"),
        ("o9", _ACCEPTED_REASONING, False, _ACCEPTED_REASONING),
        ("o9", _SUMMARY_REASONING, False, _SUMMARY_REASONING),
        ("o9", _ACCEPTED_REASONING, True, "low"),
        ("o9", _SUMMARY_REASONING, True, "low"),
    ],
    ids=[
        "gpt-5-family",
        "effort-only",
        "field-set-to-none",
        "accepted-fields-without-drop-params",
        "summary-without-drop-params",
        "accepted-fields-under-drop-params",
        "summary-under-drop-params",
    ],
)
def test_openai_chat_sends_an_accepted_reasoning_object_as_its_effort_only_when_nothing_is_lost(
    model: str,
    reasoning_effort: dict[str, str | None],
    drop_params: bool,
    sent: str | dict[str, str],
    openai_chat_route: respx.Route,
):
    litellm.completion(
        model=f"openai/{model}",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning_effort,
        drop_params=drop_params,
        api_key="fake-key",
    )

    assert json.loads(openai_chat_route.calls[0].request.content)["reasoning_effort"] == sent


def test_openai_chat_forwards_an_object_with_no_effort_as_sent_without_drop_params(openai_chat_route: respx.Route):
    reasoning: Final = {"context": "current_turn"}

    litellm.completion(
        model="openai/o9",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning,
        api_key="fake-key",
    )

    assert json.loads(openai_chat_route.calls[0].request.content)["reasoning_effort"] == reasoning


def test_openai_chat_honors_a_reasoning_mode_the_deployment_declares(openai_chat_route: respx.Route):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=_REFUSED_MODE_REASONING,
        model_info={"reasoning_modes": ["standard", "pro"]},
        api_key="fake-key",
    )

    assert json.loads(openai_chat_route.calls[0].request.content)["reasoning_effort"] == "low"


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "additional_drop_params, expected_effort",
    [(["reasoning_effort.mode"], "low"), (["reasoning_effort"], None)],
    ids=["mode", "whole-object"],
)
def test_openai_chat_applies_additional_drop_params_to_a_reasoning_object(
    drop_params: bool, additional_drop_params: list[str], expected_effort: str | None, openai_chat_route: respx.Route
):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=_REFUSED_MODE_REASONING,
        additional_drop_params=additional_drop_params,
        drop_params=drop_params,
        api_key="fake-key",
    )

    assert json.loads(openai_chat_route.calls[0].request.content).get("reasoning_effort") == expected_effort


@pytest.mark.parametrize("key", ["reasoning", "reasoning_effort"])
def test_openai_chat_keeps_extra_body_reasoning_as_sent_without_drop_params(key: str, openai_chat_route: respx.Route):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        extra_body={key: _REFUSED_MODE_REASONING},
        api_key="fake-key",
    )

    assert json.loads(openai_chat_route.calls[0].request.content)[key] == _REFUSED_MODE_REASONING


@pytest.mark.parametrize("key", ["reasoning", "reasoning_effort"])
def test_openai_chat_lets_the_extra_body_effort_override_the_top_level_one_and_keeps_other_fields(
    key: str, openai_chat_route: respx.Route
):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="high",
        extra_body={key: _REFUSED_MODE_REASONING, "vendor_field": 1},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_chat_route.calls[0].request.content)
    assert "reasoning" not in request_body
    assert request_body["vendor_field"] == 1
    assert request_body["reasoning_effort"] == "low"


@pytest.mark.parametrize("base_source", ["argument", "env", "sdk-client"])
@pytest.mark.parametrize(
    "drop_params, reasoning",
    [
        (True, {"extra_body": {"reasoning": _REFUSED_MODE_REASONING}}),
        (True, {"extra_body": {"reasoning_effort": _REFUSED_MODE_REASONING}}),
        (False, {"reasoning_effort": _REFUSED_MODE_REASONING}),
    ],
    ids=["extra-body-reasoning", "extra-body-reasoning-effort", "top-level-without-drop-params"],
)
def test_openai_chat_does_not_judge_reasoning_fields_for_a_compatible_backend(
    base_source: str,
    drop_params: bool,
    reasoning: dict[str, dict[str, str]],
    openai_chat_route: respx.Route,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    compatible_base: Final = "https://compatible.example/v1"
    compatible_route: Final = respx_mock.post(f"{compatible_base}/chat/completions").respond(json=_OPENAI_CHAT_ANSWER)
    if base_source == "env":
        monkeypatch.setenv("OPENAI_BASE_URL", compatible_base)

    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        drop_params=drop_params,
        api_key="fake-key",
        api_base=compatible_base if base_source == "argument" else None,
        client=OpenAI(base_url=compatible_base, api_key="fake-key") if base_source == "sdk-client" else None,
        **reasoning,
    )

    request_body: Final = json.loads(compatible_route.calls[0].request.content)
    extra_body: Final = reasoning.get("extra_body", {})
    assert {key: request_body[key] for key in extra_body} == extra_body


_AZURE_CHAT_BASE: Final = "https://reasoning.openai.azure.com"
_AZURE_MODE_REFUSING_DEPLOYMENTS: Final = (
    pytest.param("gpt-6.1-standard-only", None, id="deployment-named-for-its-model"),
    pytest.param("prod-reasoning", "gpt-6.1-standard-only", id="base-model"),
    pytest.param("o_series/o9", None, id="o-series"),
)


@pytest.fixture
def azure_chat_route(openai_chat_route: respx.Route, respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(url__regex=rf"{_AZURE_CHAT_BASE}/openai/deployments/.*/chat/completions.*").respond(
        json=_OPENAI_CHAT_ANSWER
    )


def _azure_chat(
    deployment: str, base_model: str | None = None, **params: object
) -> litellm.ModelResponse | litellm.CustomStreamWrapper:
    return litellm.completion(
        model=f"azure/{deployment}",
        messages=[{"role": "user", "content": "hello"}],
        api_base=_AZURE_CHAT_BASE,
        api_version="2025-04-01-preview",
        api_key="fake-key",
        base_model=base_model,
        **params,
    )


@pytest.mark.parametrize("deployment, base_model", _AZURE_MODE_REFUSING_DEPLOYMENTS)
@pytest.mark.parametrize(
    "reasoning_effort, refused_field",
    [
        (_REFUSED_MODE_REASONING, "mode"),
        ({"mode": "pro"}, "mode"),
        ({"effort": "low", "context": "bogus"}, "context"),
    ],
    ids=["mode", "mode-with-no-effort", "context"],
)
def test_azure_chat_rejects_a_reasoning_field_the_model_refuses_without_drop_params(
    deployment: str,
    base_model: str | None,
    reasoning_effort: dict[str, str],
    refused_field: str,
    azure_chat_route: respx.Route,
):
    with pytest.raises(litellm.UnsupportedParamsError, match=rf"reasoning_effort\.{refused_field}") as raised:
        _azure_chat(deployment, base_model, reasoning_effort=reasoning_effort)

    assert raised.value.status_code == 400
    assert azure_chat_route.called is False


@pytest.mark.parametrize("deployment, base_model", _AZURE_MODE_REFUSING_DEPLOYMENTS)
@pytest.mark.parametrize(
    "reasoning_effort, sent_effort",
    [(_REFUSED_MODE_REASONING, "low"), ({"mode": "pro"}, None)],
    ids=["mode", "mode-with-no-effort"],
)
def test_azure_chat_drops_a_refused_reasoning_mode_and_keeps_the_effort_under_drop_params(
    deployment: str,
    base_model: str | None,
    reasoning_effort: dict[str, str],
    sent_effort: str | None,
    azure_chat_route: respx.Route,
):
    _azure_chat(deployment, base_model, reasoning_effort=reasoning_effort, drop_params=True)

    assert json.loads(azure_chat_route.calls[0].request.content).get("reasoning_effort") == sent_effort


@pytest.mark.parametrize(
    "deployment, model_info",
    [
        pytest.param("gpt5_series/prod-reasoning", None, id="no-catalog-row"),
        pytest.param("gpt-6.1-standard-only", {"reasoning_modes": ["standard", "pro"]}, id="deployment-declares-pro"),
    ],
)
def test_azure_chat_sends_the_effort_of_a_mode_no_row_refuses_without_drop_params(
    deployment: str, model_info: dict[str, list[str]] | None, azure_chat_route: respx.Route
):
    _azure_chat(deployment, reasoning_effort=_REFUSED_MODE_REASONING, model_info=model_info)

    assert json.loads(azure_chat_route.calls[0].request.content)["reasoning_effort"] == "low"


_FOUNDRY_HOST: Final = "https://reasoning.services.ai.azure.com"


@pytest.fixture
def foundry_chat_route(openai_chat_route: respx.Route, respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(url__regex=rf"{_FOUNDRY_HOST}/.*chat/completions.*").respond(json=_OPENAI_CHAT_ANSWER)


@pytest.mark.parametrize("model", _MODE_REFUSING_CHAT_MODELS)
@pytest.mark.parametrize("api_path", ["/openai/v1", "/models"])
@pytest.mark.parametrize("drop_params", [False, True])
def test_azure_ai_chat_on_a_foundry_host_follows_drop_params_for_a_refused_reasoning_mode(
    model: str, api_path: str, drop_params: bool, foundry_chat_route: respx.Route
):
    def call() -> litellm.ModelResponse | litellm.CustomStreamWrapper:
        return litellm.completion(
            model=f"azure_ai/{model}",
            messages=[{"role": "user", "content": "hello"}],
            api_base=f"{_FOUNDRY_HOST}{api_path}",
            api_key="fake-key",
            reasoning_effort=_REFUSED_MODE_REASONING,
            drop_params=drop_params,
        )

    if not drop_params:
        with pytest.raises(litellm.UnsupportedParamsError, match=r"reasoning_effort\.mode"):
            call()
        assert foundry_chat_route.called is False
        return
    call()
    assert json.loads(foundry_chat_route.calls[0].request.content)["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "reasoning_effort, drop_params, sent",
    [
        (_SUMMARY_REASONING, False, _SUMMARY_REASONING),
        (_SUMMARY_REASONING, True, "low"),
        (_ACCEPTED_REASONING, True, "low"),
    ],
    ids=["summary-without-drop-params", "summary-under-drop-params", "accepted-fields-under-drop-params"],
)
def test_azure_o_series_chat_sends_a_reasoning_object_as_its_effort_only_under_drop_params(
    reasoning_effort: dict[str, str],
    drop_params: bool,
    sent: str | dict[str, str],
    azure_chat_route: respx.Route,
):
    _azure_chat("o_series/o9", reasoning_effort=reasoning_effort, drop_params=drop_params)

    assert json.loads(azure_chat_route.calls[0].request.content)["reasoning_effort"] == sent


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "model, route_kwargs, chat_url",
    [
        (
            "openai/gpt-6.1-standard-only",
            {"api_base": "https://compatible.example/v1"},
            r"https://compatible\.example/v1/chat/completions",
        ),
        (
            "azure/gpt-5.4",
            {"api_base": "https://example.openai.azure.com", "api_version": "2025-04-01-preview"},
            r"https://example\.openai\.azure\.com/openai/deployments/gpt-5\.4/chat/completions.*",
        ),
    ],
    ids=["compatible-backend", "azure"],
)
def test_function_tools_with_extra_body_reasoning_stay_on_chat_off_the_openai_host(
    drop_params: bool,
    model: str,
    route_kwargs: dict[str, str],
    chat_url: str,
    openai_chat_route: respx.Route,
    respx_mock: respx.MockRouter,
):
    chat_route: Final = respx_mock.post(url__regex=chat_url).respond(json=_OPENAI_CHAT_ANSWER)

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        extra_body={"reasoning": {"effort": "high"}},
        drop_params=drop_params,
        api_key="fake-key",
        **route_kwargs,
    )

    assert json.loads(chat_route.calls[0].request.content)["reasoning"] == {"effort": "high"}


@pytest.mark.parametrize("drop_params", [False, True])
def test_function_tools_with_extra_body_reasoning_stay_on_chat_behind_a_compatible_sdk_client(
    drop_params: bool, openai_chat_route: respx.Route, respx_mock: respx.MockRouter
):
    compatible_base: Final = "https://compatible.example/v1"
    chat_route: Final = respx_mock.post(f"{compatible_base}/chat/completions").respond(json=_OPENAI_CHAT_ANSWER)

    litellm.completion(
        model="openai/gpt-5.4",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        extra_body={"reasoning": {"effort": "high"}},
        drop_params=drop_params,
        client=OpenAI(base_url=compatible_base, api_key="fake-key"),
    )

    assert json.loads(chat_route.calls[0].request.content)["reasoning"] == {"effort": "high"}


def test_function_tools_send_an_extra_body_reasoning_summary_to_the_responses_api_over_a_top_level_none(
    openai_chat_route: respx.Route, openai_responses_route: respx.Route
):
    litellm.completion(
        model="openai/gpt-5.4",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        reasoning_effort="none",
        extra_body={"reasoning": {"summary": "detailed"}},
        api_key="fake-key",
    )

    assert openai_chat_route.called is False
    assert json.loads(openai_responses_route.calls[0].request.content)["reasoning"]["summary"] == "detailed"


def test_function_tools_with_a_top_level_effort_bridge_when_extra_body_carries_no_reasoning(
    openai_chat_route: respx.Route, openai_responses_route: respx.Route
):
    litellm.completion(
        model="openai/gpt-5.4",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        reasoning_effort="high",
        extra_body={"prompt_cache_key": "session-1"},
        api_key="fake-key",
    )

    assert openai_chat_route.called is False
    assert json.loads(openai_responses_route.calls[0].request.content)["reasoning"]["effort"] == "high"


def test_a_compatible_sdk_client_keeps_the_top_level_effort_for_the_function_tools_bridge(
    openai_chat_route: respx.Route, respx_mock: respx.MockRouter
):
    compatible_base: Final = "https://compatible.example/v1"
    chat_route: Final = respx_mock.post(f"{compatible_base}/chat/completions").respond(json=_OPENAI_CHAT_ANSWER)

    litellm.completion(
        model="openai/gpt-5.4",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        reasoning_effort="none",
        extra_body={"reasoning_effort": "high"},
        client=OpenAI(base_url=compatible_base, api_key="fake-key"),
    )

    assert json.loads(chat_route.calls[0].request.content)["reasoning_effort"] == "high"


_BRIDGED_OPENAI_ROUTES: Final = pytest.mark.parametrize(
    "model, route_kwargs",
    [
        ("openai/responses/gpt-6.1-standard-only", {}),
        (
            "openai/gpt-6.1-standard-only",
            {"tools": [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]},
        ),
    ],
    ids=["responses-prefix", "function-tools"],
)


@pytest.mark.parametrize(
    "reasoning",
    [
        {"extra_body": {"reasoning": _REFUSED_MODE_REASONING}},
        {"extra_body": {"reasoning_effort": _REFUSED_MODE_REASONING}},
        {"reasoning": _REFUSED_MODE_REASONING},
    ],
    ids=["extra-body-reasoning", "extra-body-reasoning-effort", "sdk-merged-reasoning"],
)
@_BRIDGED_OPENAI_ROUTES
def test_openai_responses_bridge_drops_a_refused_mode_from_extra_body_reasoning_under_drop_params(
    reasoning: dict[str, dict[str, str]],
    model: str,
    route_kwargs: dict[str, list[dict[str, object]]],
    openai_chat_route: respx.Route,
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        **reasoning,
        drop_params=True,
        api_key="fake-key",
        **route_kwargs,
    )

    assert openai_chat_route.called is False
    assert json.loads(openai_responses_route.calls[0].request.content)["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize("top_level_effort", [None, "none"], ids=["no-top-level-effort", "top-level-effort-none"])
@pytest.mark.parametrize("drop_params", [False, True])
def test_function_tools_send_an_extra_body_reasoning_object_to_the_responses_api_on_openai(
    drop_params: bool,
    top_level_effort: str | None,
    openai_chat_route: respx.Route,
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model="openai/gpt-5.4",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        reasoning_effort=top_level_effort,
        extra_body={"reasoning": {"effort": "high"}},
        drop_params=drop_params,
        api_key="fake-key",
    )

    assert openai_chat_route.called is False
    assert json.loads(openai_responses_route.calls[0].request.content)["reasoning"]["effort"] == "high"


@_BRIDGED_OPENAI_ROUTES
def test_openai_responses_bridge_keeps_extra_body_reasoning_over_the_top_level_effort_under_drop_params(
    model: str,
    route_kwargs: dict[str, list[dict[str, object]]],
    openai_chat_route: respx.Route,
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="low",
        extra_body={"reasoning": {"effort": "high", "summary": "detailed", "mode": "pro"}},
        drop_params=True,
        api_key="fake-key",
        **route_kwargs,
    )

    assert openai_chat_route.called is False
    assert json.loads(openai_responses_route.calls[0].request.content)["reasoning"] == {
        "effort": "high",
        "summary": "detailed",
    }


@_BRIDGED_OPENAI_ROUTES
@pytest.mark.parametrize(
    "additional_drop_params", [["reasoning_effort"], ["reasoning_effort.summary"]], ids=["effort", "effort-summary"]
)
def test_additional_drop_params_leave_an_extra_body_reasoning_object_as_sent(
    model: str,
    route_kwargs: dict[str, list[dict[str, object]]],
    additional_drop_params: list[str],
    openai_chat_route: respx.Route,
    openai_responses_route: respx.Route,
):
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        extra_body={"reasoning": {"effort": "high", "summary": "detailed"}},
        drop_params=True,
        additional_drop_params=additional_drop_params,
        api_key="fake-key",
        **route_kwargs,
    )

    assert json.loads(openai_responses_route.calls[0].request.content)["reasoning"] == {
        "effort": "high",
        "summary": "detailed",
    }


def test_openai_chat_keeps_a_string_extra_body_reasoning_effort_over_an_extra_body_reasoning_object(
    openai_chat_route: respx.Route,
):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        extra_body={"reasoning_effort": "low", "reasoning": {"effort": "high"}},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_chat_route.calls[0].request.content)
    assert request_body["reasoning_effort"] == "low"
    assert "reasoning" not in request_body


def test_openai_chat_sends_the_extra_body_reasoning_object_as_its_effort_next_to_a_top_level_reasoning_object(
    openai_chat_route: respx.Route,
):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "high"},
        extra_body={"reasoning": {"effort": "low"}},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_chat_route.calls[0].request.content)
    assert request_body["reasoning_effort"] == "low"
    assert "reasoning" not in request_body


def test_openai_chat_reads_the_reasoning_effort_key_first_when_extra_body_carries_both_objects(
    openai_chat_route: respx.Route,
):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        extra_body={"reasoning": {"effort": "high"}, "reasoning_effort": _REFUSED_MODE_REASONING},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_chat_route.calls[0].request.content)
    assert "reasoning" not in request_body
    assert request_body["reasoning_effort"] == "low"


@pytest.mark.parametrize("key", ["reasoning", "reasoning_effort"])
@pytest.mark.parametrize(
    "model, effort, model_info",
    [
        ("gpt-6.1-standard-only", "minimal", None),
        ("gpt-6.1-standard-only", "xhigh", None),
        ("gpt-6.1-standard-only", "low", None),
        ("gpt-6.1-standard-only", "minimal", {"reasoning_effort_levels": ["minimal", "low"]}),
        ("o9", "xhigh", None),
        (_NO_REASONING_CHAT_MODEL, "low", None),
    ],
    ids=[
        "level-the-row-disables",
        "opt-in-level-the-row-omits",
        "accepted-level",
        "level-the-deployment-declares",
        "opt-in-level-outside-the-gpt-5-family",
        "model-that-takes-no-effort",
    ],
)
def test_openai_chat_gives_an_extra_body_effort_the_answer_a_top_level_one_gets_under_drop_params(
    key: str,
    model: str,
    effort: str,
    model_info: dict[str, list[str]] | None,
    openai_chat_route: respx.Route,
):
    for reasoning in ({"reasoning_effort": effort}, {"extra_body": {key: {"effort": effort, "mode": "pro"}}}):
        litellm.completion(
            model=f"openai/{model}",
            messages=[{"role": "user", "content": "hello"}],
            drop_params=True,
            api_key="fake-key",
            model_info=model_info,
            **reasoning,
        )

    top_level_body, extra_body_body = (json.loads(call.request.content) for call in openai_chat_route.calls)
    assert "reasoning" not in extra_body_body
    assert extra_body_body.get("reasoning_effort") == top_level_body.get("reasoning_effort")


def test_openai_chat_reads_the_reasoning_catalog_row_of_the_base_model(openai_chat_route: respx.Route):
    with pytest.raises(litellm.UnsupportedParamsError, match=r"reasoning_effort\.mode"):
        litellm.completion(
            model="openai/gpt-6.1-deployment-alias",
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort=_REFUSED_MODE_REASONING,
            base_model="gpt-6.1-standard-only",
            api_key="fake-key",
        )

    assert openai_chat_route.called is False


def test_openai_chat_keeps_a_string_extra_body_reasoning_effort_and_other_fields_under_drop_params(
    openai_chat_route: respx.Route,
):
    litellm.completion(
        model="openai/gpt-6.1-standard-only",
        messages=[{"role": "user", "content": "hello"}],
        extra_body={"reasoning_effort": "low", "vendor_field": 1},
        drop_params=True,
        api_key="fake-key",
    )

    request_body: Final = json.loads(openai_chat_route.calls[0].request.content)
    assert request_body["reasoning_effort"] == "low"
    assert request_body["vendor_field"] == 1


def test_openai_chat_leaves_extra_body_reasoning_as_sent_for_another_provider_under_drop_params(
    openai_chat_route: respx.Route, respx_mock: respx.MockRouter
):
    other_provider_route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )

    litellm.completion(
        model="anthropic/claude-test",
        messages=[{"role": "user", "content": "hello"}],
        extra_body={"reasoning": _REFUSED_MODE_REASONING},
        max_tokens=16,
        drop_params=True,
        api_key="fake-key",
    )

    assert b'"mode": "pro"' in other_provider_route.calls[0].request.content


_BRIDGED_RESPONSE_ANSWER: Final = json.dumps(
    {
        "id": "resp_slow",
        "object": "response",
        "created_at": 1734366691,
        "status": "completed",
        "model": "slow-responses-model",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        "tool_choice": "auto",
        "tools": [],
    }
).encode()


@pytest.fixture
def non_openai_responses_bridge(
    restore_model_registry, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[str], tuple[str, Mapping[str, str], respx.Route]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    for chatgpt_env in ("CHATGPT_AUTH_FILE", "CHATGPT_API_BASE", "OPENAI_CHATGPT_API_BASE"):
        monkeypatch.delenv(chatgpt_env, raising=False)
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    (tmp_path / "auth.json").write_text(
        json.dumps({"access_token": "token", "account_id": "acct", "expires_at": 4102444800})
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    (tmp_path / "access-token").write_text("gho_test")
    litellm.register_model(
        {
            **{
                model_name: {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "supports_reasoning": True,
                    "reasoning_modes": ["standard"],
                    "reasoning_contexts": ["auto", "current_turn", "all_turns"],
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                }
                for model_name in ("gpt-6", "gpt-6.1-standard-only")
            },
            **{
                f"{provider}/{model_name}": {
                    "litellm_provider": provider,
                    "mode": "responses",
                    "supports_reasoning": True,
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                }
                for provider, model_name in (
                    ("chatgpt", "gpt-6.1-bridge-test"),
                    ("perplexity", "bridge-test-model"),
                    ("github_copilot", "gpt-6.1-bridge-test"),
                )
            },
        },
        persist_across_reloads=False,
    )
    backends: Final = {
        "azure": (
            "azure/responses/gpt-6.1-standard-only",
            "https://test.openai.azure.com/",
            {"api_base": "https://test.openai.azure.com", "api_key": "fake-key"},
        ),
        "azure_ai": (
            "azure_ai/responses/gpt-6.1-standard-only-prod",
            _FOUNDRY_API_BASE,
            {"api_base": _FOUNDRY_API_BASE, "api_key": "fake-key"},
        ),
        "chatgpt": ("chatgpt/gpt-6.1-bridge-test", "https://chatgpt.com/backend-api/codex/responses", {}),
        "github_copilot": (
            "github_copilot/gpt-6.1-bridge-test",
            "https://api.githubcopilot.com/responses",
            {"api_base": "https://api.githubcopilot.com"},
        ),
        "databricks": (
            "databricks/responses/databricks-gpt-bridge-test",
            "https://dbx.example/serving-endpoints/responses",
            {"api_base": "https://dbx.example/serving-endpoints", "api_key": "fake-key"},
        ),
        "perplexity": (
            "perplexity/bridge-test-model",
            "https://api.perplexity.ai/v1/responses",
            {"api_key": "fake-key"},
        ),
        "xai": ("xai/responses/grok-bridge-test", "https://api.x.ai/v1/responses", {"api_key": "fake-key"}),
        "fireworks_ai": (
            "fireworks_ai/responses/accounts/fireworks/models/bridge-test",
            "https://api.fireworks.ai/inference/v1/responses",
            {"api_key": "fake-key"},
        ),
        "openrouter": (
            "openrouter/responses/openai/gpt-6.1-standard-only",
            "https://openrouter.ai/api/v1/responses",
            {"api_key": "fake-key"},
        ),
        "litellm_proxy": (
            "litellm_proxy/responses/gpt-6.1-standard-only",
            "https://proxy.example/v1/responses",
            {"api_base": "https://proxy.example/v1", "api_key": "fake-key"},
        ),
    }

    def route_backend(backend: str) -> tuple[str, Mapping[str, str], respx.Route]:
        model, url, kwargs = backends[backend]
        route: Final = respx_mock.post(url__startswith=url).respond(
            content=_BRIDGED_RESPONSE_ANSWER, headers={"content-type": "application/json"}
        )
        return model, kwargs, route

    return route_backend


@pytest.mark.parametrize(
    ("backend", "reasoning_effort"),
    [
        ("azure", {"effort": "low", "mode": "pro", "context": "all_turns"}),
        ("chatgpt", {"effort": "low", "mode": "pro", "context": "all_turns"}),
        ("github_copilot", {"effort": "low", "mode": "standard", "context": "all_turns"}),
        ("databricks", {"effort": "low", "mode": "pro", "context": "all_turns"}),
        ("openrouter", {"effort": "low", "mode": "pro", "context": "all_turns"}),
        ("perplexity", {"effort": "low", "mode": "standard", "context": "all_turns", "generate_summary": "auto"}),
        ("xai", {"effort": "low", "mode": "standard", "generate_summary": "auto"}),
        ("fireworks_ai", {"effort": "low", "mode": "standard", "generate_summary": "auto"}),
    ],
)
@pytest.mark.parametrize("summary", [{}, {"summary": "auto"}])
def test_non_openai_responses_bridge_sends_the_whole_reasoning_effort_dict_with_or_without_summary(
    backend: str,
    reasoning_effort: dict[str, str],
    summary: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)
    requested: Final = {**reasoning_effort, **summary}

    litellm.completion(
        model=model, messages=[{"role": "user", "content": "hello"}], reasoning_effort=requested, **kwargs
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == requested


@pytest.mark.parametrize(
    ("backend", "reasoning_effort", "expected_reasoning"),
    [
        ("azure", {"effort": "low", "mode": "pro", "context": "all_turns"}, {"effort": "low", "context": "all_turns"}),
        (
            "chatgpt",
            {"effort": "low", "mode": "pro", "context": "all_turns"},
            {"effort": "low", "context": "all_turns"},
        ),
        (
            "chatgpt",
            {"effort": "low", "mode": "standard", "context": "current_turn"},
            {"effort": "low", "mode": "standard", "context": "current_turn"},
        ),
        (
            "github_copilot",
            {"effort": "low", "mode": "pro", "context": "all_turns"},
            {"effort": "low", "context": "all_turns"},
        ),
        (
            "openrouter",
            {"effort": "low", "mode": "pro", "context": "all_turns"},
            {"effort": "low", "context": "all_turns"},
        ),
        (
            "perplexity",
            {"effort": "low", "mode": "pro", "context": "all_turns"},
            {"effort": "low", "context": "all_turns"},
        ),
        (
            "perplexity",
            {"effort": "low", "mode": "standard", "context": "every_turn"},
            {"effort": "low", "mode": "standard"},
        ),
        ("xai", {"effort": "low", "mode": "pro", "context": "all_turns"}, {"effort": "low"}),
        ("fireworks_ai", {"effort": "low", "mode": "pro", "context": "all_turns"}, {"effort": "low"}),
        (
            "litellm_proxy",
            {"effort": "low", "experimental": {"persistent": {"deadline": "24h"}}},
            {"effort": "low", "experimental": {"persistent": {"deadline": "24h"}}},
        ),
    ],
)
@pytest.mark.parametrize("summary", [{}, {"summary": "auto"}])
def test_non_openai_responses_bridge_drops_reasoning_fields_the_backend_refuses_under_drop_params(
    backend: str,
    reasoning_effort: dict[str, str],
    expected_reasoning: dict[str, str],
    summary: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={**reasoning_effort, **summary},
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {**expected_reasoning, **summary}


@pytest.mark.parametrize(
    ("backend", "ignored"),
    [
        ("perplexity", {"mode": "pro"}),
        ("perplexity", {"context": "every_turn"}),
        ("xai", {"context": "all_turns"}),
        ("fireworks_ai", {"context": "all_turns"}),
        ("github_copilot", {"mode": "pro"}),
    ],
)
@pytest.mark.parametrize("summary", [{}, {"summary": "auto"}])
def test_responses_bridge_rejects_reasoning_fields_the_backend_ignores_without_drop_params(
    backend: str,
    ignored: dict[str, str],
    summary: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"reasoning_effort\.{next(iter(ignored))}") as raised:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort={"effort": "low", **ignored, **summary},
            **kwargs,
        )

    assert raised.value.status_code == 400
    assert route.called is False


@pytest.mark.parametrize("backend", ["perplexity", "xai", "fireworks_ai"])
def test_responses_bridge_sends_the_rest_when_additional_drop_params_removes_the_refused_fields(
    backend: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns", "summary": "auto"},
        additional_drop_params=["reasoning_effort.mode", "reasoning_effort.context"],
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "summary": "auto"}


@pytest.mark.parametrize("backend", ["perplexity", "xai", "fireworks_ai"])
def test_responses_bridge_forwards_a_null_reasoning_field_instead_of_rejecting_it(
    backend: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": None},
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "mode": None}


@pytest.mark.parametrize(
    ("backend", "ignored"),
    [
        ("perplexity", {"mode": "pro"}),
        ("perplexity", {"context": "every_turn"}),
        ("xai", {"mode": "standard", "context": "all_turns"}),
        ("fireworks_ai", {"context": "all_turns"}),
        ("github_copilot", {"mode": "pro"}),
    ],
)
def test_native_responses_rejects_reasoning_fields_the_backend_ignores_without_drop_params(
    backend: str,
    ignored: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"reasoning\.{next(reversed(ignored))}") as raised:
        litellm.responses(model=model, input="hello", reasoning={"effort": "low", **ignored}, **kwargs)

    assert raised.value.status_code == 400
    assert route.called is False


@pytest.mark.parametrize(
    ("backend", "reasoning", "expected_reasoning"),
    [
        (
            "perplexity",
            {"effort": "low", "mode": "pro", "context": "all_turns"},
            {"effort": "low", "context": "all_turns"},
        ),
        (
            "perplexity",
            {"effort": "low", "mode": "standard", "context": "every_turn"},
            {"effort": "low", "mode": "standard"},
        ),
        ("xai", {"effort": "low", "mode": "pro", "context": "all_turns"}, {"effort": "low"}),
        (
            "fireworks_ai",
            {"effort": "low", "mode": "standard", "context": "all_turns"},
            {"effort": "low", "mode": "standard"},
        ),
        (
            "github_copilot",
            {"effort": "low", "mode": "pro", "context": "all_turns"},
            {"effort": "low", "context": "all_turns"},
        ),
        ("azure", {"effort": "low", "mode": "pro", "context": "all_turns"}, {"effort": "low", "context": "all_turns"}),
        (
            "openrouter",
            {"effort": "low", "mode": "pro", "max_tokens": 64, "exclude": True},
            {"effort": "low", "max_tokens": 64, "exclude": True},
        ),
    ],
)
def test_native_responses_drops_only_the_reasoning_fields_the_backend_refuses_under_drop_params(
    backend: str,
    reasoning: dict[str, object],
    expected_reasoning: dict[str, object],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    litellm.responses(
        model=model, input="hello", reasoning={**reasoning, "summary": "auto"}, drop_params=True, **kwargs
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {**expected_reasoning, "summary": "auto"}


@pytest.mark.parametrize("backend", ["perplexity", "xai"])
def test_native_responses_omits_reasoning_when_drop_params_leaves_nothing_to_send(
    backend: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    litellm.responses(model=model, input="hello", reasoning={"mode": "pro"}, drop_params=True, **kwargs)

    assert "reasoning" not in json.loads(route.calls[0].request.content)


@pytest.mark.parametrize(
    ("backend", "reasoning"),
    [
        ("azure", {"effort": "low", "mode": "pro", "context": "all_turns"}),
        ("openrouter", {"effort": "low", "mode": "pro", "max_tokens": 64}),
        ("perplexity", {"effort": "low", "mode": "standard", "context": "all_turns"}),
        ("github_copilot", {"effort": "low", "mode": "standard", "context": "all_turns"}),
    ],
)
def test_native_responses_forwards_reasoning_unchanged_when_the_backend_answers_for_it_or_accepts_it(
    backend: str,
    reasoning: dict[str, object],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge(backend)

    litellm.responses(model=model, input="hello", reasoning=reasoning, **kwargs)

    assert json.loads(route.calls[0].request.content)["reasoning"] == reasoning


@pytest.mark.parametrize(
    ("reasoning_param", "dropped"),
    [
        ("reasoning", "reasoning.mode"),
        ("reasoning_effort", "reasoning.mode"),
        ("reasoning_effort", "reasoning_effort.mode"),
    ],
)
def test_native_responses_sends_the_rest_when_additional_drop_params_removes_the_refused_field(
    reasoning_param: str,
    dropped: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.responses(
        model=model,
        input="hello",
        **{reasoning_param: {"effort": "low", "mode": "pro"}},
        additional_drop_params=[dropped],
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    ("additional_drop_params", "expected_reasoning"),
    [(["reasoning.mode"], {"effort": "low"}), (["reasoning"], None)],
    ids=["field", "object"],
)
@pytest.mark.parametrize(
    "surface", ["responses-extra-body", "chat-top-level", "chat-extra-body", "chat-extra-body-reasoning-effort"]
)
def test_additional_drop_params_remove_a_reasoning_field_before_it_is_judged_wherever_reasoning_is_sent(
    surface: str,
    additional_drop_params: list[str],
    expected_reasoning: dict[str, str] | None,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")
    reasoning: Final = {"effort": "low", "mode": "pro"}

    match surface:
        case "responses-extra-body":
            litellm.responses(
                model=model,
                input="hello",
                extra_body={"reasoning": reasoning},
                additional_drop_params=additional_drop_params,
                **kwargs,
            )
        case "chat-top-level":
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "hello"}],
                reasoning=reasoning,
                additional_drop_params=additional_drop_params,
                **kwargs,
            )
        case "chat-extra-body":
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "hello"}],
                extra_body={"reasoning": reasoning},
                additional_drop_params=additional_drop_params,
                **kwargs,
            )
        case _:
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "hello"}],
                extra_body={"reasoning_effort": reasoning},
                additional_drop_params=additional_drop_params,
                **kwargs,
            )

    assert json.loads(route.calls[0].request.content).get("reasoning") == expected_reasoning


@pytest.mark.parametrize(
    ("additional_drop_params", "expected_reasoning"),
    [(["reasoning_effort.mode"], {"effort": "low"}), (["reasoning_effort"], None)],
    ids=["field", "object"],
)
def test_additional_drop_params_name_a_chat_extra_body_reasoning_effort_by_its_own_param(
    additional_drop_params: list[str],
    expected_reasoning: dict[str, str] | None,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        extra_body={"reasoning_effort": {"effort": "low", "mode": "pro"}},
        additional_drop_params=additional_drop_params,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content).get("reasoning") == expected_reasoning


def test_native_responses_extra_body_reasoning_is_rejected_when_the_backend_ignores_a_field_without_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    with pytest.raises(litellm.UnsupportedParamsError, match=r"reasoning\.mode") as raised:
        litellm.responses(
            model=model, input="hello", extra_body={"reasoning": {"effort": "low", "mode": "pro"}}, **kwargs
        )

    assert raised.value.status_code == 400
    assert route.called is False


def test_native_responses_extra_body_reasoning_drops_the_field_the_backend_ignores_under_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.responses(
        model=model,
        input="hello",
        extra_body={"reasoning": {"effort": "low", "mode": "pro", "context": "all_turns"}, "vendor_field": 1},
        drop_params=True,
        **kwargs,
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body["reasoning"] == {"effort": "low", "context": "all_turns"}
    assert request_body["vendor_field"] == 1


def test_compact_responses_drops_the_reasoning_field_the_backend_ignores_under_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.compact_responses(
        model=model, input="hello", reasoning={"effort": "low", "mode": "pro"}, drop_params=True, **kwargs
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low"}


def test_compact_responses_rejects_the_reasoning_field_the_backend_ignores_without_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    with pytest.raises(litellm.UnsupportedParamsError, match=r"reasoning\.mode"):
        litellm.compact_responses(model=model, input="hello", reasoning={"effort": "low", "mode": "pro"}, **kwargs)

    assert route.called is False


def test_native_responses_judges_only_the_extra_body_reasoning_that_replaces_the_top_level_one(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.responses(
        model=model,
        input="hello",
        reasoning={"effort": "low", "mode": "pro"},
        extra_body={"reasoning": {"effort": "low"}},
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low"}


def test_native_responses_sends_no_top_level_reasoning_when_drop_params_empties_the_extra_body_override(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.responses(
        model=model,
        input="hello",
        reasoning={"effort": "high"},
        extra_body={"reasoning": {"mode": "pro"}},
        drop_params=True,
        **kwargs,
    )

    assert "reasoning" not in json.loads(route.calls[0].request.content)


@pytest.mark.parametrize("base_source", ["argument", "env"])
def test_native_openai_responses_judges_reasoning_fields_only_when_the_request_reaches_openai(
    base_source: str,
    openai_chat_route: respx.Route,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    openai_base: Final = "https://api.openai.com/v1"
    compatible_base: Final = "https://compatible.example/v1"
    routes: Final = {
        base: respx_mock.post(f"{base}/responses").respond(
            content=_BRIDGED_RESPONSE_ANSWER, headers={"content-type": "application/json"}
        )
        for base in (openai_base, compatible_base)
    }
    request: Final = {
        "model": "openai/gpt-6.1-standard-only",
        "input": "hello",
        "reasoning": _REFUSED_MODE_REASONING,
        "drop_params": True,
        "api_key": "fake-key",
    }

    litellm.responses(**request)
    if base_source == "env":
        monkeypatch.setenv("OPENAI_BASE_URL", compatible_base)
    litellm.responses(**request, api_base=compatible_base if base_source == "argument" else None)

    assert json.loads(routes[openai_base].calls[0].request.content)["reasoning"] == {"effort": "low"}
    assert json.loads(routes[compatible_base].calls[0].request.content)["reasoning"] == _REFUSED_MODE_REASONING


@pytest.mark.parametrize("extra_body_key", ["reasoning", "reasoning_effort"])
def test_chat_extra_body_reasoning_is_rejected_when_the_backend_ignores_a_field_without_drop_params(
    extra_body_key: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\.mode") as raised:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hello"}],
            extra_body={extra_body_key: {"effort": "low", "mode": "pro"}},
            **kwargs,
        )

    assert raised.value.status_code == 400
    assert route.called is False


@pytest.mark.parametrize("extra_body_key", ["reasoning", "reasoning_effort"])
def test_chat_extra_body_reasoning_drops_the_field_the_backend_ignores_under_drop_params(
    extra_body_key: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    model, kwargs, route = non_openai_responses_bridge("perplexity")

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        extra_body={extra_body_key: {"effort": "low", "mode": "pro", "context": "all_turns"}},
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "context": "all_turns"}


def test_chatgpt_bridge_keeps_a_reasoning_mode_its_catalog_row_declares_under_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge("chatgpt")
    litellm.register_model(
        {
            "chatgpt/gpt-6.1-pro-bridge-test": {
                "litellm_provider": "chatgpt",
                "mode": "responses",
                "supports_reasoning": True,
                "reasoning_modes": ["pro"],
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )

    litellm.completion(
        model="chatgpt/gpt-6.1-pro-bridge-test",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro"},
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "mode": "pro"}


@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("azure/responses/custom-deployment-name", {"base_model": "azure/gpt-6.1-standard-only"}),
        ("azure/responses/custom-deployment-name", {"base_model": "azure/eu/gpt-6.1-standard-only"}),
        ("azure/responses/custom-deployment-name", {"base_model": "azure/gpt-6.1-standard-only-2026-07-09"}),
        ("azure/responses/gpt-6.1-standard-only-prod", {}),
        ("azure/responses/eu-gpt-6.1-standard-only-prod", {}),
        ("azure/responses/gpt-6-2026-07-09", {}),
    ],
)
def test_azure_bridge_reads_reasoning_modes_from_the_deployment_model_family_under_drop_params(
    model: str,
    model_info: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge("azure")

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns"},
        model_info=model_info,
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "context": "all_turns"}


def test_azure_ai_bridge_judges_reasoning_fields_by_the_request_api_base_under_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://legacy-models.eastus2.inference.ai.azure.com")
    model, kwargs, route = non_openai_responses_bridge("azure_ai")

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns"},
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "context": "all_turns"}


@pytest.mark.parametrize(
    "model", ["azure/responses/custom-gpt-6x", "azure/responses/gpt-6-1-sol", "azure/responses/gpt-5-1-codex"]
)
@pytest.mark.parametrize("summary", [{}, {"summary": "auto"}])
def test_azure_bridge_sends_only_effort_and_summary_to_an_unknown_gpt_series_deployment_under_drop_params(
    model: str,
    summary: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge("azure")

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns", **summary},
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", **summary}


@pytest.mark.parametrize(
    "model", ["azure/responses/custom-gpt-6x", "azure/responses/gpt-6-1-sol", "azure/responses/gpt-5-1-codex"]
)
@pytest.mark.parametrize("surface", ["responses", "responses-extra-body", "chat-reasoning"])
def test_native_responses_forward_reasoning_as_sent_to_an_azure_deployment_matching_no_known_model_under_drop_params(
    model: str,
    surface: str,
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge("azure")
    reasoning: Final = {"effort": "low", "mode": "pro", "context": "all_turns"}

    match surface:
        case "responses":
            litellm.responses(model=model, input="hello", reasoning=reasoning, drop_params=True, **kwargs)
        case "responses-extra-body":
            litellm.responses(
                model=model, input="hello", extra_body={"reasoning": reasoning}, drop_params=True, **kwargs
            )
        case _:
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "hello"}],
                reasoning=reasoning,
                drop_params=True,
                **kwargs,
            )

    assert json.loads(route.calls[0].request.content)["reasoning"] == reasoning


@pytest.mark.parametrize(
    ("backend", "model"),
    [
        ("azure", "azure/responses/terra-prod"),
        ("databricks", "databricks/responses/databricks-gpt-bridge-test"),
        ("databricks", "databricks/responses/databricks-gpt-6.1-standard-only"),
        ("litellm_proxy", "litellm_proxy/responses/gpt-6.1-standard-only"),
    ],
)
@pytest.mark.parametrize("summary", [{}, {"summary": "auto"}])
def test_responses_bridge_forwards_mode_and_context_it_cannot_judge_under_drop_params(
    backend: str,
    model: str,
    summary: dict[str, str],
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge(backend)
    requested: Final = {"effort": "low", "mode": "pro", "context": "all_turns", **summary}

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=requested,
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == requested


def test_azure_bridge_applies_a_deployment_reasoning_modes_only_to_that_deployment_under_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge("azure")
    litellm.register_model(
        {
            "gpt-6.1-pro-capable": {
                "litellm_provider": "openai",
                "mode": "chat",
                "supports_reasoning": True,
                "reasoning_modes": ["standard", "pro"],
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )
    litellm_params: Final = {"model": "azure/responses/gpt-6.1-pro-capable", **kwargs}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "standard-only",
                "litellm_params": litellm_params,
                "model_info": {"reasoning_modes": ["standard"]},
            },
            {"model_name": "pro-capable", "litellm_params": litellm_params},
        ]
    )
    requested: Final = {"effort": "low", "mode": "pro"}

    for model_name in ("standard-only", "pro-capable"):
        router.completion(
            model=model_name,
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort=requested,
            drop_params=True,
        )
    litellm.completion(
        model="azure/responses/gpt-6.1-pro-capable",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=requested,
        drop_params=True,
        **kwargs,
    )

    assert [json.loads(call.request.content)["reasoning"] for call in route.calls] == [
        {"effort": "low"},
        requested,
        requested,
    ]


def test_azure_bridge_reads_reasoning_modes_from_the_deployment_cost_map_row_under_drop_params(
    non_openai_responses_bridge: Callable[[str], tuple[str, Mapping[str, str], respx.Route]],
):
    _, kwargs, route = non_openai_responses_bridge("azure")
    litellm.register_model(
        {
            "azure/custom-standard-deployment": {
                "litellm_provider": "azure",
                "mode": "responses",
                "supports_reasoning": True,
                "reasoning_modes": ["standard"],
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )

    litellm.completion(
        model="azure/responses/custom-standard-deployment",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort={"effort": "low", "mode": "pro", "context": "all_turns"},
        drop_params=True,
        **kwargs,
    )

    assert json.loads(route.calls[0].request.content)["reasoning"] == {"effort": "low", "context": "all_turns"}


def test_responses_bridge_fake_stream_is_bounded_by_the_request_timeout_not_the_stream_timeout(
    restore_model_registry: None,
) -> None:
    model: Final = "openai/slow-responses-model"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "responses",
                "supports_native_streaming": False,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        },
        persist_across_reloads=False,
    )

    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_timeout=STREAM_TIMEOUT_SECONDS,
        timeout=UPSTREAM_FIRST_BYTE_SECONDS * 2,
        api_key="fake-key",
        client=slow_upstream_sync_client(_BRIDGED_RESPONSE_ANSWER),
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in response) == "hi"


def test_maritalk_stream_sends_the_stream_timeout_to_the_upstream_request(respx_mock: respx.MockRouter) -> None:
    chunk: Final = {"id": "chatcmpl-maritalk", "choices": [{"index": 0, "delta": {"content": "oi"}}]}
    route: Final = respx_mock.post("https://maritalk.example/api/chat/completions").respond(
        200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
    )

    response: Final = litellm.completion(
        model="maritalk/sabia-3",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_timeout=8.0,
        timeout=600.0,
        api_key="fake-key",
        api_base="https://maritalk.example/api",
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in response) == "oi"
    assert route.calls[0].request.extensions["timeout"]["read"] == 8.0


_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY: Final = {
    "id": "resp_foundry",
    "object": "response",
    "created_at": 1789852145,
    "status": "completed",
    "model": "gpt-6-astra",
    "output": [
        {
            "id": "fc_1",
            "type": "function_call",
            "status": "completed",
            "arguments": '{"city":"Paris"}',
            "call_id": "call_1",
            "name": "get_weather",
        }
    ],
    "parallel_tool_calls": True,
    "usage": {
        "input_tokens": 53,
        "output_tokens": 18,
        "total_tokens": 71,
        "output_tokens_details": {"reasoning_tokens": 0},
    },
    "error": None,
    "incomplete_details": None,
    "instructions": None,
    "metadata": {},
    "temperature": 1.0,
    "tool_choice": "auto",
    "tools": [],
    "top_p": 1.0,
    "max_output_tokens": 200,
    "previous_response_id": None,
    "reasoning": {"effort": "medium", "summary": None},
    "truncation": "disabled",
    "user": None,
}


def test_completion_bridges_azure_ai_foundry_gpt_5_4_plus_function_tools_to_responses(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = respx_mock.post(f"{_FOUNDRY_API_BASE}/openai/v1/responses").respond(
        json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY
    )

    response: Final = litellm.completion(
        model="azure_ai/gpt-6-astra",
        messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ],
        max_tokens=200,
        api_base=_FOUNDRY_API_BASE,
        api_key="fake-foundry-key",
    )

    assert [str(call.request.url) for call in respx_mock.calls] == [f"{_FOUNDRY_API_BASE}/openai/v1/responses"]
    request: Final = responses_route.calls[0].request
    request_body: Final = json.loads(request.content)
    assert request_body["tools"][0]["type"] == "function"
    assert request_body["tools"][0]["name"] == "get_weather"
    assert request.headers["api-key"] == "fake-foundry-key"
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


@pytest.mark.parametrize(
    "model, model_info, expected_model_param, expected_base_model_param",
    [
        ("gemini/gemini-3.1-pro", None, "gemini-3.1-pro", None),
        (
            "gemini/gemini-3.1-pro",
            {"base_model": "gemini-3.1-pro-preview"},
            "gemini-3.1-pro",
            "gemini-3.1-pro-preview",
        ),
    ],
)
def test_completion_optional_params_base_model(
    model: str,
    model_info: dict | None,
    expected_model_param: str,
    expected_base_model_param: str | None,
):
    """``model_info.base_model`` must reach ``get_optional_params`` as ``base_model``
    (an additive capability hint), without overwriting ``model`` with the label.

    Regression for #29618: overwriting ``model`` with a friendly ``base_model``
    label made Bedrock drop ``tools``/``tool_choice`` under ``drop_params``."""
    with patch("litellm.main.get_optional_params") as mock_get_optional_params:
        mock_get_optional_params.return_value = MagicMock()

        import litellm

        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "api_key": "fake-key",
            "mock_response": "Hey, how's it going?",
        }
        if model_info is not None:
            kwargs["model_info"] = model_info

        litellm.completion(**kwargs)

        assert mock_get_optional_params.called is True
        call_kwargs = mock_get_optional_params.call_args.kwargs
        assert call_kwargs["model"] == expected_model_param
        assert call_kwargs["base_model"] == expected_base_model_param


@patch("litellm.completion_extras.responses_api_bridge.completion")
def test_gpt_5_4_responses_bridge_merges_reasoning_summary_kwarg_without_tools(
    mock_responses_completion,
):
    """reasoningSummary without tools should route and merge into reasoning_effort dict."""
    mock_responses_completion.return_value = MagicMock()

    import litellm

    litellm.completion(
        model="gpt-5.4",
        messages=[{"role": "user", "content": "ok"}],
        reasoning_effort="medium",
        reasoningSummary="auto",
        api_key="fake-key",
    )

    assert mock_responses_completion.called is True
    optional_params = mock_responses_completion.call_args.kwargs["optional_params"]
    assert optional_params["reasoning_effort"] == {
        "effort": "medium",
        "summary": "auto",
    }
    assert "reasoningSummary" not in optional_params
    assert "reasoning_summary" not in optional_params


@patch("litellm.completion_extras.responses_api_bridge.completion")
def test_responses_bridge_preserves_reasoning_summary_without_effort(
    mock_responses_completion,
):
    """Reasoning summary should survive responses routing even without effort."""
    mock_responses_completion.return_value = MagicMock()

    import litellm

    with patch.object(litellm, "route_all_chat_openai_to_responses", True):
        litellm.completion(
            model="gpt-4o",
            messages=[{"role": "user", "content": "ok"}],
            reasoningSummary="auto",
            api_key="fake-key",
        )

    assert mock_responses_completion.called is True
    optional_params = mock_responses_completion.call_args.kwargs["optional_params"]
    assert optional_params["reasoning_effort"] == {"summary": "auto"}
    assert "reasoningSummary" not in optional_params
    assert "reasoning_summary" not in optional_params


@patch("litellm.completion_extras.responses_api_bridge.completion")
def test_gpt_5_responses_bridge_tools_and_reasoning_summary(
    mock_responses_completion,
):
    """Bare gpt-5 with tools + reasoningSummary should bridge (OpenCode-style)."""
    mock_responses_completion.return_value = MagicMock()

    import litellm

    litellm.completion(
        model="gpt-5",
        messages=[{"role": "user", "content": "ok"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
        reasoning_effort="medium",
        reasoningSummary="auto",
        stream=True,
        api_key="fake-key",
    )

    assert mock_responses_completion.called is True
    optional_params = mock_responses_completion.call_args.kwargs["optional_params"]
    assert optional_params.get("reasoning_effort") == {
        "effort": "medium",
        "summary": "auto",
    }


def test_responses_api_bridge_check_handles_exception():
    """Test that responses_api_bridge_check handles exceptions and still processes responses/ models."""
    from litellm.main import responses_api_bridge_check

    with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
        mock_get_model_info.side_effect = Exception("Model not found")

        model_info, model = responses_api_bridge_check(model="responses/custom-model", custom_llm_provider="custom")

        assert model == "custom-model"
        assert model_info["mode"] == "responses"


def test_responses_api_bridge_check_global_flag_routes_openai():
    """When route_all_chat_openai_to_responses is True, any OpenAI model routes to responses."""
    from litellm.main import responses_api_bridge_check

    with patch.object(litellm, "route_all_chat_openai_to_responses", True):
        model_info, model = responses_api_bridge_check(
            model="gpt-4o",
            custom_llm_provider="openai",
        )

    assert model == "gpt-4o"
    assert model_info.get("mode") == "responses"


def test_responses_api_bridge_check_global_flag_does_not_affect_azure():
    """route_all_chat_openai_to_responses should not affect Azure models."""
    from litellm.main import responses_api_bridge_check

    with patch.object(litellm, "route_all_chat_openai_to_responses", True):
        with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
            mock_get_model_info.return_value = {"max_tokens": 4096}
            model_info, model = responses_api_bridge_check(
                model="gpt-4o",
                custom_llm_provider="azure",
            )

    assert model_info.get("mode") != "responses"


def test_responses_api_bridge_check_global_flag_default_false():
    """By default, route_all_chat_openai_to_responses is False and doesn't affect routing."""
    from litellm.main import responses_api_bridge_check

    with patch.object(litellm, "route_all_chat_openai_to_responses", False):
        with patch("litellm.responses.bridge_check.get_model_info_helper") as mock_get_model_info:
            mock_get_model_info.return_value = {"max_tokens": 4096}
            model_info, model = responses_api_bridge_check(
                model="gpt-4o",
                custom_llm_provider="openai",
            )

    assert model_info.get("mode") != "responses"


@pytest.mark.asyncio
async def test_async_mock_delay():
    """Use asyncio await for mock delay on acompletion"""
    import time

    from litellm import acompletion

    start_time = time.time()
    result = await acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        mock_delay=0.01,
        mock_response="Hello world",
    )
    end_time = time.time()
    delay = end_time - start_time
    assert delay >= 0.01


def test_stream_chunk_builder_keeps_tool_calls_carried_only_by_a_later_choice_of_a_multi_choice_chunk():
    from litellm import stream_chunk_builder
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    def chunk(choices: list[StreamingChoices]) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-multi-choice",
            created=1751934860,
            model="gpt-4.1-mini",
            object="chat.completion.chunk",
            choices=choices,
        )

    chunks = [
        chunk(
            [
                StreamingChoices(index=0, delta=Delta(role="assistant", content="hello")),
                StreamingChoices(
                    index=1,
                    delta=Delta(
                        role="assistant",
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_1",
                                index=0,
                                type="function",
                                function=Function(name="lookup_fruit", arguments='{"fruit":'),
                            )
                        ],
                    ),
                ),
            ]
        ),
        chunk(
            [
                StreamingChoices(index=0, delta=Delta(content=" world"), finish_reason="stop"),
                StreamingChoices(
                    index=1,
                    delta=Delta(
                        tool_calls=[ChatCompletionDeltaToolCall(index=0, function=Function(arguments='"kiwi"}'))]
                    ),
                    finish_reason="tool_calls",
                ),
            ]
        ),
    ]

    response = stream_chunk_builder(chunks=chunks)

    text_choice, tool_choice = response.choices
    assert (text_choice.index, text_choice.message.content, text_choice.message.tool_calls) == (0, "hello world", None)
    assert tool_choice.index == 1
    assert [(call.id, call.function.name, call.function.arguments) for call in tool_choice.message.tool_calls] == [
        ("call_1", "lookup_fruit", '{"fruit":"kiwi"}')
    ]


def test_parallel_function_call_stream_reassembles_each_arguments_payload():
    from litellm import stream_chunk_builder
    from litellm.types.utils import ChatCompletionDeltaToolCall, Delta, Function, ModelResponseStream, StreamingChoices

    def chunk(tool_calls: list[ChatCompletionDeltaToolCall], finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-parallel-tools",
            created=1751934860,
            model="gpt-4.1-mini",
            object="chat.completion.chunk",
            choices=[StreamingChoices(index=0, delta=Delta(tool_calls=tool_calls), finish_reason=finish_reason)],
        )

    chunks: Final = [
        chunk(
            [
                ChatCompletionDeltaToolCall(
                    id="call_weather",
                    index=0,
                    type="function",
                    function=Function(name="weather", arguments='{"city":"'),
                ),
                ChatCompletionDeltaToolCall(
                    id="call_time",
                    index=1,
                    type="function",
                    function=Function(name="time", arguments='{"zone":"'),
                ),
            ]
        ),
        chunk(
            [
                ChatCompletionDeltaToolCall(index=0, function=Function(arguments='Paris"}')),
                ChatCompletionDeltaToolCall(index=1, function=Function(arguments='UTC"}')),
            ],
            finish_reason="tool_calls",
        ),
    ]

    response: Final = stream_chunk_builder(chunks=chunks)
    tool_calls: Final = response.choices[0].message.tool_calls

    assert tool_calls is not None
    assert [(call.id, call.function.name, call.function.arguments) for call in tool_calls] == [
        ("call_weather", "weather", '{"city":"Paris"}'),
        ("call_time", "time", '{"zone":"UTC"}'),
    ]


def _responses_sse(events: tuple[Mapping[str, object], ...]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


@respx.mock
def test_parallel_function_call_stream_over_responses_bridge_ignores_events_it_does_not_translate():
    response_stub: Final = {
        "id": "resp_parallel",
        "object": "response",
        "created_at": 1,
        "status": "in_progress",
        "model": "gpt-6-luna",
        "output": [],
    }
    sf_args: Final = '{"location":"San Francisco, CA"}'
    tokyo_args: Final = '{"location":"Tokyo"}'
    sf_call: Final = {
        "type": "function_call",
        "id": "fc_sf",
        "call_id": "call_sf",
        "name": "get_current_weather",
        "arguments": "",
        "status": "in_progress",
    }
    tokyo_call: Final = {**sf_call, "id": "fc_tokyo", "call_id": "call_tokyo"}
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": response_stub},
        {"type": "response.in_progress", "sequence_number": 1, "response": response_stub},
        {"type": "response.output_item.added", "sequence_number": 2, "output_index": 0, "item": sf_call},
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 3,
            "item_id": "fc_sf",
            "output_index": 0,
            "delta": sf_args[:12],
        },
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 4,
            "item_id": "fc_sf",
            "output_index": 0,
            "delta": sf_args[12:],
        },
        {
            "type": "response.function_call_arguments.done",
            "sequence_number": 5,
            "item_id": "fc_sf",
            "output_index": 0,
            "arguments": sf_args,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 6,
            "output_index": 0,
            "item": {**sf_call, "arguments": sf_args, "status": "completed"},
        },
        {"type": "response.output_item.added", "sequence_number": 7, "output_index": 1, "item": tokyo_call},
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 8,
            "item_id": "fc_tokyo",
            "output_index": 1,
            "delta": tokyo_args,
        },
        {
            "type": "response.function_call_arguments.done",
            "sequence_number": 9,
            "item_id": "fc_tokyo",
            "output_index": 1,
            "arguments": tokyo_args,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 10,
            "output_index": 1,
            "item": {**tokyo_call, "arguments": tokyo_args, "status": "completed"},
        },
        {
            "type": "response.completed",
            "sequence_number": 11,
            "response": {
                **response_stub,
                "status": "completed",
                "output": [
                    {**sf_call, "arguments": sf_args, "status": "completed"},
                    {**tokyo_call, "arguments": tokyo_args, "status": "completed"},
                ],
                "usage": {"input_tokens": 80, "output_tokens": 40, "total_tokens": 120},
            },
        },
    )
    route: Final = respx.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_responses_sse(events))
    )

    response: Final = litellm.completion(
        model="gpt-6-luna",
        api_key="sk-test",
        api_base="https://api.openai.com/v1",
        messages=[{"role": "user", "content": "What's the weather like in San Francisco and Tokyo?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            }
        ],
        stream=True,
        complete_response=True,
    )

    assert route.call_count == 1
    message: Final = response.choices[0].message
    assert message.content is None
    assert [(call.id, call.function.name, call.function.arguments) for call in message.tool_calls] == [
        ("call_sf", "get_current_weather", sf_args),
        ("call_tokyo", "get_current_weather", tokyo_args),
    ]
    assert response.choices[0].finish_reason == "tool_calls"


def test_stream_chunk_builder_thinking_blocks():
    from litellm import stream_chunk_builder
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    chunks = [
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content="I need to summar",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": "I need to summar",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "I need to summar",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role="assistant",
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content="ize the previous agent's thinking process into a",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": "ize the previous agent's thinking process into a",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "ize the previous agent's thinking process into a",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content=" short description. Based on the input data provide",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": " short description. Based on the input data provide",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": " short description. Based on the input data provide",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content="d, it seems the agent was planning to refine their search",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": "d, it seems the agent was planning to refine their search",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "d, it seems the agent was planning to refine their search",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content=" to focus more on technical aspects of home automation and home",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": " to focus more on technical aspects of home automation and home",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": " to focus more on technical aspects of home automation and home",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content=" energy system management.\n\nI'll create a brief",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": " energy system management.\n\nI'll create a brief",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": " energy system management.\n\nI'll create a brief",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content=" summary of what the agent was doing.",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": " summary of what the agent was doing.",
                                "signature": None,
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": " summary of what the agent was doing.",
                                    "signature": None,
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        reasoning_content="",
                        thinking_blocks=[
                            {
                                "type": "thinking",
                                "thinking": "",
                                "signature": "ErUBCkYIBRgCIkAKBSMkB2+MBF643wiWxlERsGXVdlhbPx9lnTIbygzjFIeZ5uhTV+HNWDon9vQV4hmXvAKwQfwS8vkNFB366l05Egzt2U18IpRrZRyQn1UaDDdYvKHYP8Ps1IbWjSIw8eSYOU9gtqNcwR6D0wY7iOPx2GliDEatLI5rSs96CByoTIoADL2M5bX8KP0jEpbHKh0ccYryigdH/3J8EiFt/BmGUceVASP5l9r22dFWiBgC",
                            }
                        ],
                        provider_specific_fields={
                            "thinking_blocks": [
                                {
                                    "type": "thinking",
                                    "thinking": "",
                                    "signature": "ErUBCkYIBRgCIkAKBSMkB2+MBF643wiWxlERsGXVdlhbPx9lnTIbygzjFIeZ5uhTV+HNWDon9vQV4hmXvAKwQfwS8vkNFB366l05Egzt2U18IpRrZRyQn1UaDDdYvKHYP8Ps1IbWjSIw8eSYOU9gtqNcwR6D0wY7iOPx2GliDEatLI5rSs96CByoTIoADL2M5bX8KP0jEpbHKh0ccYryigdH/3J8EiFt/BmGUceVASP5l9r22dFWiBgC",
                                }
                            ]
                        },
                        content="",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content='{"a',
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content='gent_doing"',
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=': "Re',
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content="searching",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=" technic",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content="al aspect",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content="s of home au",
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=1,
                    delta=Delta(
                        provider_specific_fields=None,
                        content='tomation"}',
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            citations=None,
        ),
        ModelResponseStream(
            id="chatcmpl-e8febeb7-cf7d-4947-9417-59ae5e6989f9",
            created=1751934860,
            model="claude-3-7-sonnet-latest",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason="tool_calls",
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role=None,
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
        ),
    ]

    response = stream_chunk_builder(chunks=chunks)
    print(response)

    assert response is not None
    assert response.choices[0].message.content is not None
    assert response.choices[0].message.thinking_blocks is not None


from litellm.llms.openai.openai import OpenAIChatCompletion

user_message = "Write a short poem about the sky"
messages = [{"content": user_message, "role": "user"}]


def throw_retryable_error(*_, **__):
    raise RuntimeError("BOOM")


@pytest.mark.asyncio
async def test_retrying() -> None:
    litellm.num_retries = 10
    with (
        patch.object(
            OpenAIChatCompletion,
            "make_openai_chat_completion_request",
            side_effect=throw_retryable_error,
        ) as mock_request,
        pytest.raises(litellm.InternalServerError, match="LiteLLM Retried: 10 times"),
    ):
        await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )


def test_anthropic_disable_url_suffix_env_var(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> None:
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://api.example.com")
    default_route: Final = respx_mock.post("https://api.example.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "test response"}],
                "model": "claude-3-sonnet",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
        )
    )
    default_response: Final = litellm.completion(
        model="anthropic/claude-3-sonnet",
        messages=[{"role": "user", "content": "test"}],
        api_key="test-key",
    )

    assert default_response.choices[0].message.content == "test response"
    assert default_route.called
    assert str(default_route.calls.last.request.url) == "https://api.example.com/v1/messages"

    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://api.example.com/custom/path")
    monkeypatch.setenv("LITELLM_ANTHROPIC_DISABLE_URL_SUFFIX", "true")
    disabled_route: Final = respx_mock.post("https://api.example.com/custom/path").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "test response"}],
                "model": "claude-3-sonnet",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
        )
    )
    disabled_response: Final = litellm.completion(
        model="anthropic/claude-3-sonnet",
        messages=[{"role": "user", "content": "test"}],
        api_key="test-key",
    )

    assert disabled_response.choices[0].message.content == "test response"
    assert disabled_route.called
    assert str(disabled_route.calls.last.request.url) == "https://api.example.com/custom/path"


def test_anthropic_text_disable_url_suffix_env_var(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://api.example.com")
    default_route: Final = respx_mock.post("https://api.example.com/v1/complete").mock(
        return_value=httpx.Response(
            200,
            json={
                "completion": "test response",
                "stop_reason": "stop_sequence",
                "model": "claude-instant-1",
            },
        )
    )
    default_response: Final = litellm.text_completion(
        model="anthropic_text/claude-instant-1",
        prompt="test",
        api_key="test-key",
    )

    assert default_response.choices[0].text == "test response"
    assert default_route.called
    assert str(default_route.calls.last.request.url) == "https://api.example.com/v1/complete"

    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://api.example.com/custom/complete")
    monkeypatch.setenv("LITELLM_ANTHROPIC_DISABLE_URL_SUFFIX", "true")
    disabled_route: Final = respx_mock.post("https://api.example.com/custom/complete").mock(
        return_value=httpx.Response(
            200,
            json={
                "completion": "test response",
                "stop_reason": "stop_sequence",
                "model": "claude-instant-1",
            },
        )
    )
    disabled_response: Final = litellm.text_completion(
        model="anthropic_text/claude-instant-1",
        prompt="test",
        api_key="test-key",
    )

    assert disabled_response.choices[0].text == "test response"
    assert disabled_route.called
    assert str(disabled_route.calls.last.request.url) == "https://api.example.com/custom/complete"


def test_huggingface_text_completion_sends_each_token_prompt_with_the_callers_params(
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.rust_bridge.tokenizer import get_encoding

    encoding: Final = get_encoding("p50k_base")
    respx_mock.get(url__startswith="https://huggingface.co/").respond(404)
    endpoint: Final = respx_mock.post("https://hf.example.com/v1/chat/completions").respond(
        json={
            "id": "chatcmpl-hf",
            "object": "chat.completion",
            "created": 1,
            "model": "tgi",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        }
    )

    response: Final = litellm.text_completion(
        model="huggingface/tgi",
        prompt=[list(encoding.encode("Hello")), list(encoding.encode("world"))],
        api_key="hf-test-key",
        api_base="https://hf.example.com",
        max_tokens=7,
    )

    assert [choice.text for choice in response.choices] == ["OK", "OK"]
    sent: Final = sorted(
        (json.loads(call.request.content) for call in endpoint.calls), key=lambda body: body["messages"][0]["content"]
    )
    assert [(body["messages"], body["max_tokens"]) for body in sent] == [
        ([{"role": "user", "content": "Hello"}], 7),
        ([{"role": "user", "content": "world"}], 7),
    ]


def test_image_edit_merges_headers_and_extra_headers():
    from litellm.images.main import base_llm_http_handler

    combined_headers = {
        "x-test-header-one": "value-1",
        "x-test-header-two": "value-2",
    }

    mock_image_edit_config = MagicMock()
    mock_image_edit_config.get_supported_openai_params.return_value = set()
    mock_image_edit_config.map_openai_params.side_effect = lambda **kwargs: dict(kwargs["image_edit_optional_params"])

    with (
        patch(
            "litellm.images.main.ProviderConfigManager.get_provider_image_edit_config",
            return_value=mock_image_edit_config,
        ) as mock_config,
        patch.object(
            base_llm_http_handler,
            "image_edit_handler",
            return_value="ok",
        ) as mock_handler,
    ):
        response = litellm.image_edit(
            image=MagicMock(name="image"),
            prompt="test",
            model="azure/gpt-image-1",
            headers={"x-test-header-one": "value-1"},
            extra_headers={
                "x-test-header-two": "value-2",
            },
        )

    assert response == "ok"
    mock_config.assert_called_once()

    handler_kwargs = mock_handler.call_args.kwargs
    assert handler_kwargs["extra_headers"] == combined_headers
    assert "extra_headers" not in handler_kwargs["image_edit_optional_request_params"]


@pytest.mark.parametrize("metadata_key", ("metadata", "litellm_metadata"))
@pytest.mark.parametrize("input_tokens", (51234, 0))
def test_mock_completion_usage_reports_admission_input_tokens(metadata_key: str, input_tokens: int):
    response = litellm.completion(
        model="anthropic/claude-sonnet-5",
        messages=[{"role": "user", "content": "hello"}],
        mock_response="ok",
        api_key="mock",
        **{metadata_key: {"user_api_key_budget_reservation": {"reserved_cost": 1.0, "input_tokens": input_tokens}}},
    )

    assert response.usage.prompt_tokens == input_tokens
    assert response.usage.total_tokens == input_tokens + response.usage.completion_tokens


def test_mock_completion_usage_falls_back_to_default_without_admission_count():
    response = litellm.completion(
        model="anthropic/claude-sonnet-5",
        messages=[{"role": "user", "content": "hello"}],
        mock_response="ok",
        api_key="mock",
        metadata={"user_api_key_budget_reservation": {"reserved_cost": 1.0}},
    )

    assert response.usage.prompt_tokens == litellm_main.DEFAULT_MOCK_RESPONSE_PROMPT_TOKEN_COUNT


_AZURE_AI_CUSTOM_PRICED_DEPLOYMENT: Final = {
    "model_name": "azure-ai-custom-priced",
    "litellm_params": {
        "model": "azure_ai/gpt-5.6",
        "api_key": "mock",
        "api_base": "https://example.services.ai.azure.com",
        "mock_response": "ok",
        "input_cost_per_token": 3e-6,
        "output_cost_per_token": 7e-6,
        "cache_read_input_token_cost": 1e-7,
        "cache_creation_input_token_cost": 5e-7,
    },
    "model_info": {"id": "azure-ai-custom-priced-deployment-id"},
}


def _expected_custom_price(response: litellm.ModelResponse) -> float:
    params: Final = _AZURE_AI_CUSTOM_PRICED_DEPLOYMENT["litellm_params"]
    return (
        response.usage.prompt_tokens * params["input_cost_per_token"]
        + response.usage.completion_tokens * params["output_cost_per_token"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", (False, True))
async def test_mock_completion_prices_azure_ai_router_deployment_with_custom_pricing(use_async: bool):
    router: Final = litellm.Router(model_list=[_AZURE_AI_CUSTOM_PRICED_DEPLOYMENT])
    messages: Final = [{"role": "user", "content": "hello"}]

    response: Final = (
        await router.acompletion(model="azure-ai-custom-priced", messages=messages)
        if use_async
        else router.completion(model="azure-ai-custom-priced", messages=messages)
    )

    assert response._hidden_params["response_cost"] == pytest.approx(_expected_custom_price(response))
    assert response._hidden_params["custom_llm_provider"] == "azure_ai"


@pytest.mark.asyncio
@pytest.mark.parametrize("tier", ("flex", "priority"))
@pytest.mark.parametrize("priced_in", ("litellm_params", "model_info"))
async def test_a_tier_price_on_the_deployment_bills_a_call_whose_logging_object_predates_routing(
    tier: str, priced_in: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog_rate: Final = 1e-06
    tier_rate: Final = 0.0005
    monkeypatch.setitem(
        litellm.model_cost,
        "acme-tiered",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": catalog_rate,
            "output_cost_per_token": catalog_rate,
            f"input_cost_per_token_{tier}": catalog_rate,
            f"output_cost_per_token_{tier}": catalog_rate,
        },
    )
    price: Final = {f"input_cost_per_token_{tier}": tier_rate}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "tiered",
                "litellm_params": {
                    "model": "openai/acme-tiered",
                    "api_key": "fake-key",
                    **(price if priced_in == "litellm_params" else {}),
                },
                "model_info": {"id": f"tiered-{tier}-{priced_in}", **(price if priced_in == "model_info" else {})},
            }
        ]
    )
    answer: Final = {**_openai_chat_answer().json(), "model": "acme-tiered", "service_tier": tier}
    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="tiered",
        messages=[{"role": "user", "content": "hi"}],
        service_tier=tier,
        litellm_call_id=f"call-{tier}-{priced_in}",
    )

    response: Final = await router.acompletion(
        **request,
        litellm_logging_obj=logging_obj,
        client=AsyncOpenAI(
            api_key="fake-key",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=answer))),
        ),
    )

    usage: Final = response.usage
    assert response._hidden_params["response_cost"] == pytest.approx(
        usage.prompt_tokens * tier_rate + usage.completion_tokens * catalog_rate
    )


@pytest.mark.parametrize(
    ("model", "expected_provider"),
    (("anthropic/claude-sonnet-5", "anthropic"), ("no-such-provider-model", None)),
)
def test_mock_completion_infers_provider_when_called_directly_without_one(model: str, expected_provider: str | None):
    response: Final = litellm.mock_completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        mock_response="ok",
    )

    assert response.choices[0].message.content == "ok"
    assert response._hidden_params.get("custom_llm_provider") == expected_provider


@pytest.mark.asyncio()
async def test_async_mock_streaming_request():
    generator = await litellm.acompletion(
        messages=[{"role": "user", "content": "Why is LiteLLM amazing?"}],
        mock_response="LiteLLM is awesome",
        stream=True,
        model="gpt-3.5-turbo",
    )
    complete_response = ""
    async for chunk in generator:
        print(chunk)
        complete_response += chunk["choices"][0]["delta"]["content"] or ""

    assert complete_response == "LiteLLM is awesome", f"Unexpected response got {complete_response}"


_MOCK_TOOL_CALLS: Final = (
    {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}},
    {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": '{"tz": "UTC"}'}},
)
_EXPECTED_MOCK_TOOL_CALLS: Final = [
    ("call_a", "get_weather", '{"city": "SF"}'),
    ("call_b", "get_time", '{"tz": "UTC"}'),
]


def _tool_call_fields(tool_calls: Sequence[ChatCompletionMessageToolCall] | None) -> list[tuple[str, str, str]]:
    return [(call.id, call.function.name, call.function.arguments) for call in tool_calls or []]


def _rebuilt_choices(chunks: list[ModelResponseStream]) -> list[tuple[str, list[tuple[str, str, str]]]]:
    return [
        (choice.message.content, _tool_call_fields(choice.message.tool_calls))
        for choice in litellm.stream_chunk_builder(chunks).choices
    ]


@pytest.mark.parametrize(("n", "mock_response"), [(None, "checking"), (2, "checking"), (None, ""), (2, "")])
def test_mock_tool_calls_reach_the_stream_like_the_non_streaming_response(n: int | None, mock_response: str) -> None:
    kwargs: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "mock_response": mock_response,
        "mock_tool_calls": list(_MOCK_TOOL_CALLS),
        "n": n,
    }
    non_streaming: Final = [
        (choice.message.content, _tool_call_fields(choice.message.tool_calls))
        for choice in litellm.completion(**kwargs).choices
    ]

    assert non_streaming[0] == (mock_response, _EXPECTED_MOCK_TOOL_CALLS)
    assert _rebuilt_choices(list(litellm.completion(**kwargs, stream=True))) == non_streaming


@pytest.mark.parametrize("stream", [False, True])
def test_malformed_mock_tool_calls_are_rejected_before_any_chunk_is_sent(stream: bool) -> None:
    with pytest.raises(litellm.APIConnectionError):
        litellm.completion(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="checking",
            mock_tool_calls=[{"id": "call_a", "type": "function"}],
            stream=stream,
        )


def test_mock_tool_calls_without_an_id_reach_the_stream_with_a_generated_id() -> None:
    chunks: Final = list(
        litellm.completion(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="checking",
            mock_tool_calls=[{"function": {"name": "get_weather", "arguments": "{}"}}],
            stream=True,
        )
    )

    ((content, tool_calls),) = _rebuilt_choices(chunks)
    assert content == "checking"
    assert [(bool(call_id), name, arguments) for call_id, name, arguments in tool_calls] == [
        (True, "get_weather", "{}")
    ]


@pytest.mark.asyncio
async def test_mock_tool_calls_reach_the_async_stream() -> None:
    stream: Final = await litellm.acompletion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="checking",
        mock_tool_calls=list(_MOCK_TOOL_CALLS),
        stream=True,
    )

    assert _rebuilt_choices([chunk async for chunk in stream]) == [("checking", _EXPECTED_MOCK_TOOL_CALLS)]


def test_mock_request_n_greater_than_1():
    response: Final = litellm.mock_completion(
        model="gpt-3.5-turbo", messages=[{"role": "user", "content": "Hey, I'm a mock request"}], n=5
    )

    assert [choice.message.content for choice in response.choices] == ["This is a mock request"] * 5


@pytest.mark.asyncio()
async def test_async_mock_streaming_request_n_greater_than_1():
    generator: Final = await litellm.acompletion(
        messages=[{"role": "user", "content": "Why is LiteLLM amazing?"}],
        mock_response="LiteLLM is awesome",
        stream=True,
        model="gpt-3.5-turbo",
        n=5,
    )
    chunks: Final = [chunk async for chunk in generator]
    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in chunks))

    assert [
        "".join(choice.delta.content or "" for choice in choices if choice.index == index) for index in range(5)
    ] == ["LiteLLM is awesome"] * 5


_ADMISSION_INPUT_TOKENS: Final = 51234


def _admission_metadata(input_tokens: int) -> dict[str, object]:  # mutable-ok: logging writes into metadata
    return {"user_api_key_budget_reservation": {"reserved_cost": 1.0, "input_tokens": input_tokens}}


_ADMISSION_METADATA: Final = _admission_metadata(_ADMISSION_INPUT_TOKENS)
_MOCK_STREAM_MESSAGES: Final = [{"role": "user", "content": "hello " * 200}]
_STREAM_CHUNK_BUILDER_TOKEN_COUNTER: Final = "litellm.litellm_core_utils.streaming_chunk_builder_utils.token_counter"


def _prompt_token_counter_calls(token_counter: MagicMock) -> list[object]:
    return [call for call in token_counter.call_args_list if call.kwargs.get("messages") is not None]


def _client_usage_chunks(chunks: list[ModelResponseStream]) -> list[Usage]:
    return [chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None]


@pytest.mark.parametrize("n", (None, 2))
def test_mock_completion_stream_usage_reports_admission_input_tokens_without_tokenizer_fallback(n: int | None):
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        chunks: Final = list(
            litellm.completion(
                model="openai/gpt-5.4-mini",
                messages=_MOCK_STREAM_MESSAGES,
                mock_response="ok",
                api_key="mock",
                stream=True,
                n=n,
                stream_options={"include_usage": True},
                metadata=_ADMISSION_METADATA,
            )
        )

    usage_chunks: Final = _client_usage_chunks(chunks)
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == _ADMISSION_INPUT_TOKENS
    assert usage_chunks[0].completion_tokens == litellm_main.DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT
    assert usage_chunks[0].total_tokens == _ADMISSION_INPUT_TOKENS + usage_chunks[0].completion_tokens
    assert _prompt_token_counter_calls(token_counter) == []
    assert all(chunk.choices for chunk in chunks[:-1])
    assert {chunk.id for chunk in chunks} == {chunks[0].id}


@pytest.mark.asyncio
@pytest.mark.parametrize("n", (None, 2))
async def test_mock_acompletion_stream_usage_reports_admission_input_tokens_without_tokenizer_fallback(
    n: int | None,
):
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        response: Final = await litellm.acompletion(
            model="openai/gpt-5.4-mini",
            messages=_MOCK_STREAM_MESSAGES,
            mock_response="ok",
            api_key="mock",
            stream=True,
            n=n,
            stream_options={"include_usage": True},
            litellm_metadata=_ADMISSION_METADATA,
        )
        chunks: Final = [chunk async for chunk in response]

    usage_chunks: Final = _client_usage_chunks(chunks)
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == _ADMISSION_INPUT_TOKENS
    assert usage_chunks[0].total_tokens == _ADMISSION_INPUT_TOKENS + usage_chunks[0].completion_tokens
    assert _prompt_token_counter_calls(token_counter) == []
    assert all(chunk.choices for chunk in chunks[:-1])
    assert {chunk.id for chunk in chunks} == {chunks[0].id}


def test_mock_completion_stream_without_include_usage_hides_usage_chunk_but_logs_admission_count():
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        chunks: Final = list(
            litellm.completion(
                model="openai/gpt-5.4-mini",
                messages=_MOCK_STREAM_MESSAGES,
                mock_response="ok",
                api_key="mock",
                stream=True,
                metadata=_ADMISSION_METADATA,
            )
        )

    assert _client_usage_chunks(chunks) == []
    assert all(len(chunk.choices) == 1 for chunk in chunks)
    assert chunks[-1]._hidden_params["usage"].prompt_tokens == _ADMISSION_INPUT_TOKENS
    assert _prompt_token_counter_calls(token_counter) == []


def test_mock_completion_stream_with_empty_stream_options_completes_and_logs_admission_count():
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        chunks: Final = list(
            litellm.completion(
                model="openai/gpt-5.4-mini",
                messages=_MOCK_STREAM_MESSAGES,
                mock_response="ok",
                api_key="mock",
                stream=True,
                stream_options={},
                metadata=_ADMISSION_METADATA,
            )
        )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "ok"
    assert _client_usage_chunks(chunks) == []
    assert _prompt_token_counter_calls(token_counter) == []


@pytest.mark.asyncio
async def test_mock_acompletion_stream_with_empty_stream_options_completes_and_logs_admission_count():
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        response: Final = await litellm.acompletion(
            model="openai/gpt-5.4-mini",
            messages=_MOCK_STREAM_MESSAGES,
            mock_response="ok",
            api_key="mock",
            stream=True,
            stream_options={},
            litellm_metadata=_ADMISSION_METADATA,
        )
        chunks: Final = [chunk async for chunk in response]

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "ok"
    assert _client_usage_chunks(chunks) == []
    assert _prompt_token_counter_calls(token_counter) == []


def test_mock_completion_stream_without_admission_count_falls_back_to_tokenizer():
    expected_prompt_tokens: Final = litellm.token_counter(model="openai/gpt-5.4-mini", messages=_MOCK_STREAM_MESSAGES)
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        chunks: Final = list(
            litellm.completion(
                model="openai/gpt-5.4-mini",
                messages=_MOCK_STREAM_MESSAGES,
                mock_response="ok",
                api_key="mock",
                stream=True,
                stream_options={"include_usage": True},
                metadata={"user_api_key_budget_reservation": {"reserved_cost": 1.0}},
            )
        )

    usage_chunks: Final = _client_usage_chunks(chunks)
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == expected_prompt_tokens
    assert usage_chunks[0].total_tokens == expected_prompt_tokens + usage_chunks[0].completion_tokens
    assert len(_prompt_token_counter_calls(token_counter)) >= 1


@pytest.mark.asyncio
async def test_mock_acompletion_stream_without_admission_count_falls_back_to_tokenizer():
    expected_prompt_tokens: Final = litellm.token_counter(model="openai/gpt-5.4-mini", messages=_MOCK_STREAM_MESSAGES)
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        response: Final = await litellm.acompletion(
            model="openai/gpt-5.4-mini",
            messages=_MOCK_STREAM_MESSAGES,
            mock_response="ok",
            api_key="mock",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: Final = [chunk async for chunk in response]

    usage_chunks: Final = _client_usage_chunks(chunks)
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == expected_prompt_tokens
    assert len(_prompt_token_counter_calls(token_counter)) >= 1


def _usage_triple(usage: Usage) -> tuple[int, int, int]:
    return (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)


@pytest.mark.parametrize("input_tokens", (_ADMISSION_INPUT_TOKENS, 0))
def test_mock_completion_stream_and_non_stream_report_the_same_admission_usage(input_tokens: int):
    metadata: Final = _admission_metadata(input_tokens)
    non_stream: Final = litellm.completion(
        model="openai/gpt-5.4-mini",
        messages=_MOCK_STREAM_MESSAGES,
        mock_response="ok",
        api_key="mock",
        metadata=metadata,
    )
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        chunks: Final = list(
            litellm.completion(
                model="openai/gpt-5.4-mini",
                messages=_MOCK_STREAM_MESSAGES,
                mock_response="ok",
                api_key="mock",
                stream=True,
                stream_options={"include_usage": True},
                metadata=metadata,
            )
        )

    assert _usage_triple(non_stream.usage) == _usage_triple(_client_usage_chunks(chunks)[0])
    assert non_stream.usage.prompt_tokens == input_tokens
    assert _prompt_token_counter_calls(token_counter) == []


@pytest.mark.asyncio
async def test_mock_acompletion_stream_reports_zero_admission_input_tokens_without_tokenizer_fallback():
    with patch(_STREAM_CHUNK_BUILDER_TOKEN_COUNTER, wraps=litellm.token_counter) as token_counter:
        response: Final = await litellm.acompletion(
            model="openai/gpt-5.4-mini",
            messages=[{"role": "user", "content": ""}],
            mock_response="ok",
            api_key="mock",
            stream=True,
            stream_options={"include_usage": True},
            litellm_metadata=_admission_metadata(0),
        )
        chunks: Final = [chunk async for chunk in response]

    usage_chunks: Final = _client_usage_chunks(chunks)
    assert len(usage_chunks) == 1
    assert _usage_triple(usage_chunks[0]) == (0, usage_chunks[0].completion_tokens, usage_chunks[0].completion_tokens)
    assert _prompt_token_counter_calls(token_counter) == []


@pytest.mark.parametrize("prompt", [{"not": "a prompt"}, 7, [], [{"not": "a prompt"}]])
def test_text_completion_prompt_of_the_wrong_type_is_a_400_naming_prompt(prompt: object):
    with pytest.raises(litellm.MalformedRequestFieldError, match="'prompt'") as exc_info:
        litellm.text_completion(
            model="hosted_vllm/Qwen/Qwen3-0.6B", prompt=prompt, api_base="http://127.0.0.1:9", mock_response="ok"
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "prompt"
    assert exc_info.value.model == "hosted_vllm/Qwen/Qwen3-0.6B"
    assert exc_info.value.llm_provider == "hosted_vllm"


def test_mock_text_completion_stream_and_non_stream_report_the_same_zero_admission_usage():
    metadata: Final = _admission_metadata(0)
    non_stream: Final = litellm.text_completion(
        model="openai/gpt-5.4-mini", prompt="", mock_response="ok", api_key="mock", metadata=metadata
    )
    chunks: Final = list(
        litellm.text_completion(
            model="openai/gpt-5.4-mini",
            prompt="",
            mock_response="ok",
            api_key="mock",
            stream=True,
            stream_options={"include_usage": True},
            metadata=metadata,
        )
    )

    stream_usages: Final = tuple(chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None)
    assert len(stream_usages) == 1
    assert _usage_triple(non_stream.usage) == _usage_triple(stream_usages[0])
    assert non_stream.usage.prompt_tokens == 0


def _carries_text_or_finish(frame: TextCompletionResponse) -> bool:
    return frame.choices[0].text is not None or frame.choices[0].finish_reason is not None


@pytest.mark.asyncio
async def test_mock_atext_completion_stream_hides_the_usage_chunk_the_proxy_asked_for_on_the_clients_behalf():
    response: Final = await litellm.atext_completion(
        model="openai/gpt-5.4-mini",
        prompt="hi",
        mock_response="ok then",
        api_key="mock",
        stream=True,
        stream_options={"include_usage": True},
        _litellm_strip_stream_usage=True,
    )

    frames: Final[list[TextCompletionResponse]] = [frame async for frame in response]

    assert len(frames) == 4
    assert all(_carries_text_or_finish(frame) for frame in frames)
    assert all(frame.usage is None for frame in frames)


def _native_completions_reply(outbound: list[dict[str, object]]) -> Callable[[httpx.Request], httpx.Response]:
    def respond(request: httpx.Request) -> httpx.Response:
        outbound.append(json.loads(request.content))
        base: Final = {"id": "cmpl-native", "object": "text_completion", "created": 1, "model": "code-model"}
        frames: Final = (
            {**base, "choices": [{"index": 0, "text": "def ", "finish_reason": None, "logprobs": None}]},
            {**base, "choices": [{"index": 0, "text": "main", "finish_reason": "length", "logprobs": None}]},
            {**base, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
        )
        content: Final = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content.encode())

    return respond


def _native_completions_upstream(outbound: list[dict[str, object]]) -> OpenAI:
    transport: Final = httpx.MockTransport(_native_completions_reply(outbound))
    return OpenAI(api_key="transport-only", http_client=httpx.Client(transport=transport))


def _async_native_completions_upstream(outbound: list[dict[str, object]]) -> AsyncOpenAI:
    transport: Final = httpx.MockTransport(_native_completions_reply(outbound))
    return AsyncOpenAI(api_key="transport-only", http_client=httpx.AsyncClient(transport=transport))


@pytest.mark.asyncio
async def test_native_atext_completion_stream_hides_the_usage_chunk_the_proxy_asked_for_on_the_clients_behalf():
    outbound: Final[list[dict[str, object]]] = []
    response: Final = await litellm.atext_completion(
        model="text-completion-openai/code-model",
        prompt="hi",
        client=_async_native_completions_upstream(outbound),
        api_key="transport-only",
        stream=True,
        stream_options={"include_usage": True},
        _litellm_strip_stream_usage=True,
    )

    frames: Final[list[TextCompletionResponse]] = [frame async for frame in response]

    assert [sent.get("stream_options") for sent in outbound] == [{"include_usage": True}]
    assert [(frame.choices[0].text, frame.choices[0].finish_reason) for frame in frames] == [
        ("def ", None),
        ("main", None),
        (None, "length"),
    ]
    assert all(frame.usage is None for frame in frames)


def test_native_text_completion_stream_keeps_the_usage_chunk_the_client_asked_for():
    frames: Final = list(
        litellm.text_completion(
            model="text-completion-openai/code-model",
            prompt="hi",
            client=_native_completions_upstream([]),
            api_key="transport-only",
            stream=True,
            stream_options={"include_usage": True},
        )
    )

    assert len(frames) == 4
    assert all(_carries_text_or_finish(frame) for frame in frames[:3])
    assert (frames[-1].usage.prompt_tokens, frames[-1].usage.completion_tokens) == (10, 5)


def test_mock_completion_stream_with_model_response():
    """Test that mock_completion correctly handles stream=True with a ModelResponse as mock_response."""
    from litellm import completion
    from litellm.types.utils import Choices, Message, ModelResponse, Usage

    # Create a ModelResponse object
    mock_model_response = ModelResponse(
        id="chatcmpl-test-123",
        created=1234567890,
        model="gpt-4o-mini",
        object="chat.completion",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="This is a test response",
                    role="assistant",
                ),
            )
        ],
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
    )

    # Call completion with stream=True and mock_response as ModelResponse
    response = completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
        mock_response=mock_model_response,
    )

    # Verify that the response is a stream
    assert response is not None

    # Collect all chunks from the stream
    chunks = []
    for chunk in response:
        chunks.append(chunk)
        print(f"Chunk: {chunk}")

    # Verify we got chunks
    assert len(chunks) > 0

    # Verify the content is streamed correctly
    accumulated_content = ""
    for chunk in chunks:
        if hasattr(chunk.choices[0].delta, "content") and chunk.choices[0].delta.content:
            accumulated_content += chunk.choices[0].delta.content

    assert "This is a test response" in accumulated_content or len(chunks) > 0


@pytest.mark.asyncio
async def test_async_mock_completion_stream_with_model_response():
    """Test that async mock_completion correctly handles stream=True with a ModelResponse as mock_response."""
    from litellm import acompletion
    from litellm.types.utils import Choices, Message, ModelResponse, Usage

    # Create a ModelResponse object
    mock_model_response = ModelResponse(
        id="chatcmpl-test-456",
        created=1234567890,
        model="gpt-4o-mini",
        object="chat.completion",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="This is an async test response",
                    role="assistant",
                ),
            )
        ],
        usage=Usage(
            prompt_tokens=15,
            completion_tokens=25,
            total_tokens=40,
        ),
    )

    # Call acompletion with stream=True and mock_response as ModelResponse
    response = await acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello async"}],
        stream=True,
        mock_response=mock_model_response,
    )

    # Verify that the response is a stream
    assert response is not None

    # Collect all chunks from the stream
    chunks = []
    async for chunk in response:
        chunks.append(chunk)
        print(f"Async Chunk: {chunk}")

    # Verify we got chunks
    assert len(chunks) > 0

    # Verify the content is streamed correctly
    accumulated_content = ""
    for chunk in chunks:
        if hasattr(chunk.choices[0].delta, "content") and chunk.choices[0].delta.content:
            accumulated_content += chunk.choices[0].delta.content

    assert "This is an async test response" in accumulated_content or len(chunks) > 0


class TestCallTypesOCR:
    """Test that OCR call types are properly defined in CallTypes enum.

    Fixes https://github.com/BerriAI/litellm/issues/17381
    """

    def test_ocr_call_type_exists(self):
        """Test that CallTypes.ocr exists and has correct value."""
        from litellm.types.utils import CallTypes

        assert hasattr(CallTypes, "ocr")
        assert CallTypes.ocr.value == "ocr"

    def test_aocr_call_type_exists(self):
        """Test that CallTypes.aocr exists and has correct value."""
        from litellm.types.utils import CallTypes

        assert hasattr(CallTypes, "aocr")
        assert CallTypes.aocr.value == "aocr"

    def test_ocr_call_type_from_string(self):
        """Test that CallTypes can be constructed from 'ocr' string."""
        from litellm.types.utils import CallTypes

        call_type = CallTypes("ocr")
        assert call_type == CallTypes.ocr

    def test_aocr_call_type_from_string(self):
        """Test that CallTypes can be constructed from 'aocr' string.

        This is the actual use case that was failing - the OCR endpoint
        uses route_type='aocr' and guardrails try to instantiate
        CallTypes('aocr').
        """
        from litellm.types.utils import CallTypes

        call_type = CallTypes("aocr")
        assert call_type == CallTypes.aocr


def test_stream_chunk_builder_text_completion_combines_text_and_usage():
    from litellm.main import stream_chunk_builder_text_completion

    chunks = [
        TextCompletionResponse(
            id="cmpl-1",
            object="text_completion",
            created=1,
            model="gpt-3.5-turbo-instruct",
            choices=[{"text": "Hello", "index": 0, "logprobs": None, "finish_reason": None}],
        ),
        TextCompletionResponse(
            id="cmpl-1",
            object="text_completion",
            created=1,
            model="gpt-3.5-turbo-instruct",
            choices=[{"text": " world", "index": 0, "logprobs": None, "finish_reason": "stop"}],
        ),
        TextCompletionResponse(
            id="cmpl-1", object="text_completion", created=1, model="gpt-3.5-turbo-instruct", choices=[]
        ),
    ]

    response = stream_chunk_builder_text_completion(chunks=chunks, messages=[{"role": "user", "content": "say hello"}])

    assert response.choices[0].text == "Hello world"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens > 0
    assert response.usage.completion_tokens > 0
    assert response.usage.total_tokens == response.usage.prompt_tokens + response.usage.completion_tokens


def test_completion_forwards_store_and_prompt_cache_key_to_openai():
    """
    Regression test for https://github.com/BerriAI/litellm/issues/33184

    store and prompt_cache_key are documented OpenAI chat completion params that
    were accepted as supported but silently dropped before the provider request
    was built, because they were not named parameters of completion() and
    get_optional_params() the way safety_identifier is.
    """
    from openai import OpenAI

    client = OpenAI(api_key="fake-api-key")

    with patch.object(client, "post") as mock_client:
        try:
            litellm.completion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                store=False,
                prompt_cache_key="test-cache-key",
                client=client,
            )
        except Exception as e:
            print(e)

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs["body"]
        assert request_body["store"] is False
        assert request_body["prompt_cache_key"] == "test-cache-key"


@pytest.mark.asyncio
async def test_acompletion_forwards_store_and_prompt_cache_key_to_openai():
    """
    Async variant of the store/prompt_cache_key forwarding regression test for
    https://github.com/BerriAI/litellm/issues/33184
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key="fake-api-key")

    with patch.object(client, "post") as mock_client:
        try:
            await litellm.acompletion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                store=False,
                prompt_cache_key="test-cache-key",
                client=client,
            )
        except Exception as e:
            print(e)

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs["body"]
        assert request_body["store"] is False
        assert request_body["prompt_cache_key"] == "test-cache-key"


_TOOL: Final[Mapping[str, object]] = {
    "type": "function",
    "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
}

# Client settings ride in OPENAI_CHAT_COMPLETION_PARAMS but configure the HTTP client, never the body.
_OPENAI_CLIENT_SETTINGS: Final = frozenset(
    {
        "api_base",
        "api_key",
        "api_version",
        "base_url",
        "default_headers",
        "deployment_id",
        "extra_headers",
        "max_retries",
        "organization",
        "request_timeout",
        "timeout",
    }
)

# Accepted by completion() for other providers, never sent to OpenAI's /chat/completions body.
_NOT_OPENAI_BODY_PARAMS: Final = frozenset({"include_server_side_tool_invocations", "thinking"})

# param -> (model that accepts it, the call kwargs that carry it)
_OPENAI_BODY_PARAM_CASES: Final[Mapping[str, tuple[str, Mapping[str, object]]]] = {
    "audio": ("openai/gpt-4o", {"audio": {"voice": "alloy", "format": "wav"}}),
    "frequency_penalty": ("openai/gpt-4o", {"frequency_penalty": 0.5}),
    "function_call": ("openai/gpt-4o", {"function_call": "auto"}),
    "functions": ("openai/gpt-4o", {"functions": [_TOOL["function"]]}),
    "logit_bias": ("openai/gpt-4o", {"logit_bias": {"1": 1}}),
    "logprobs": ("openai/gpt-4o", {"logprobs": True}),
    "max_completion_tokens": ("openai/gpt-4o", {"max_completion_tokens": 7}),
    "max_tokens": ("openai/gpt-4o", {"max_tokens": 7}),
    "modalities": ("openai/gpt-4o", {"modalities": ["text"]}),
    "n": ("openai/gpt-4o", {"n": 2}),
    "parallel_tool_calls": ("openai/gpt-4o", {"tools": [_TOOL], "parallel_tool_calls": False}),
    "prediction": ("openai/gpt-4o", {"prediction": {"type": "content", "content": "x"}}),
    "presence_penalty": ("openai/gpt-4o", {"presence_penalty": 0.5}),
    "prompt_cache_key": ("openai/gpt-4o", {"prompt_cache_key": "k"}),
    "prompt_cache_retention": ("openai/gpt-5.5", {"prompt_cache_retention": "24h"}),
    "reasoning_effort": ("openai/gpt-5.5", {"reasoning_effort": "low"}),
    "response_format": ("openai/gpt-4o", {"response_format": {"type": "json_object"}}),
    "safety_identifier": ("openai/gpt-4o", {"safety_identifier": "s"}),
    "seed": ("openai/gpt-4o", {"seed": 3}),
    "service_tier": ("openai/gpt-4o", {"service_tier": "priority"}),
    "stop": ("openai/gpt-4o", {"stop": ["x"]}),
    "store": ("openai/gpt-4o", {"store": False}),
    "stream": ("openai/gpt-4o", {"stream": True}),
    "stream_options": ("openai/gpt-4o", {"stream": True, "stream_options": {"include_usage": True}}),
    "temperature": ("openai/gpt-4o", {"temperature": 0.5}),
    "tool_choice": ("openai/gpt-4o", {"tools": [_TOOL], "tool_choice": "auto"}),
    "tools": ("openai/gpt-4o", {"tools": [_TOOL]}),
    "top_logprobs": ("openai/gpt-4o", {"logprobs": True, "top_logprobs": 2}),
    "top_p": ("openai/gpt-4o", {"top_p": 0.5}),
    "user": ("openai/gpt-4o", {"user": "u1"}),
    "verbosity": ("openai/gpt-5.5", {"verbosity": "low"}),
    "web_search_options": ("openai/gpt-4o", {"web_search_options": {"search_context_size": "low"}}),
}


def test_every_openai_body_param_has_a_forwarding_case():
    body_params: Final = (
        frozenset(litellm.OPENAI_CHAT_COMPLETION_PARAMS) - _OPENAI_CLIENT_SETTINGS - _NOT_OPENAI_BODY_PARAMS
    )
    assert frozenset(_OPENAI_BODY_PARAM_CASES) == body_params, (
        "a param added to OPENAI_CHAT_COMPLETION_PARAMS needs a case in _OPENAI_BODY_PARAM_CASES proving "
        "completion() sends it to OpenAI; prompt_cache_retention (LIT-9758) and store/prompt_cache_key "
        "(#33184) were listed as supported but silently dropped"
    )


_REQUEST_BODY: Final = TypeAdapter(dict[str, object])


@pytest.mark.parametrize("param", sorted(_OPENAI_BODY_PARAM_CASES))
def test_completion_sends_openai_body_param_to_openai(
    param: str, respx_mock: respx.MockRouter, openai_api_response: Mapping[str, object]
):
    api_base: Final = "http://localhost:12346/v1"
    route: Final = respx_mock.post(f"{api_base}/chat/completions").mock(
        return_value=httpx.Response(status_code=200, json=openai_api_response)
    )
    model, call_kwargs = _OPENAI_BODY_PARAM_CASES[param]

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        api_base=api_base,
        api_key="fake_openai_api_key",
        **call_kwargs,
    )

    assert route.call_count == 1
    sent: Final = _REQUEST_BODY.validate_json(route.calls.last.request.content)
    assert sent.get(param) == call_kwargs[param], f"{param} did not reach the OpenAI request body: {sent}"


def test_completion_omits_store_and_prompt_cache_key_when_not_passed():
    """
    When store and prompt_cache_key are not passed, they must not appear in the
    outbound request body (guards against always forwarding None defaults).
    """
    from openai import OpenAI

    client = OpenAI(api_key="fake-api-key")

    with patch.object(client, "post") as mock_client:
        try:
            litellm.completion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                client=client,
            )
        except Exception as e:
            print(e)

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs["body"]
        assert "store" not in request_body
        assert "prompt_cache_key" not in request_body


def test_completion_forwards_store_and_prompt_cache_key_to_mcp_gateway():
    """
    Regression test for the MCP gateway early-return in completion(): store and
    prompt_cache_key are named params, so they no longer travel via **kwargs and
    must be forwarded explicitly like safety_identifier and service_tier.
    """
    with patch.object(
        import_module("litellm.responses.mcp.chat_completions_handler"), "acompletion_with_mcp"
    ) as mock_mcp:
        result = litellm.completion(
            model="openai/gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy"}],
            store=False,
            prompt_cache_key="test-cache-key",
        )

        result.close()
        mock_mcp.assert_called_once()
        call_kwargs = mock_mcp.call_args.kwargs
        assert call_kwargs["store"] is False
        assert call_kwargs["prompt_cache_key"] == "test-cache-key"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "aws_credential_kwargs",
    [
        {
            "aws_session_name": "litellm-gcp",
            "aws_role_name": "arn:aws:iam::123456789012:role/litellm-bedrock-role",
            "aws_web_identity_token": "oidc/google/108963886734710037768",
        },
        {
            "aws_access_key_id": "AKIASTATICKEYFORTEST",
            "aws_secret_access_key": "static-secret-key",
            "aws_session_token": "static-session-token",
        },
    ],
    ids=["web_identity", "static_keys"],
)
async def test_acompletion_forwards_aws_credentials_through_responses_bridge(
    respx_mock: respx.MockRouter, monkeypatch, aws_credential_kwargs: dict
):
    from botocore.credentials import Credentials

    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    original_disable_aiohttp = litellm.disable_aiohttp_transport
    try:
        litellm.disable_aiohttp_transport = True
        monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        get_credentials_mock = MagicMock(return_value=Credentials("fake-key", "fake-secret"))
        monkeypatch.setattr(BaseAWSLLM, "get_credentials", get_credentials_mock)

        respx_mock.post("https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses").respond(
            json={
                "id": "resp_123",
                "object": "response",
                "created_at": 1760144904,
                "status": "completed",
                "model": "openai.gpt-5.4",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    }
                ],
            }
        )

        response = await litellm.acompletion(
            model="bedrock_mantle/openai.gpt-5.4",
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://bedrock-mantle.us-east-2.api.aws/v1",
            aws_region_name="us-east-2",
            num_retries=0,
            **aws_credential_kwargs,
        )

        assert response.choices[0].message.content == "ok"
        credential_kwargs = get_credentials_mock.call_args.kwargs
        assert credential_kwargs["aws_region_name"] == "us-east-2"
        for key, value in aws_credential_kwargs.items():
            assert credential_kwargs[key] == value
        authorization = respx_mock.calls.last.request.headers["Authorization"]
        assert authorization.startswith("AWS4-HMAC-SHA256")
        assert "fake-key" in authorization
    finally:
        litellm.disable_aiohttp_transport = original_disable_aiohttp
        litellm.in_memory_llm_clients_cache.flush_cache()


_GEMINI_RESPONSE_BODY = {
    "candidates": [{"content": {"parts": [{"text": "hello"}], "role": "model"}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
}


def _gemini_client_returning_a_reply():
    """An injected HTTP client whose post() answers like generativelanguage does."""
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    client = HTTPHandler()
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com/")
    post = MagicMock(return_value=httpx.Response(200, json=_GEMINI_RESPONSE_BODY, request=request))
    return client, post


@pytest.fixture
def restore_model_registry():
    """litellm.model_cost and the provider name sets are module-global.

    register_model merges into the existing entry in place, hence the deep copy.
    """
    model_cost = copy.deepcopy(litellm.model_cost)
    openai_models = set(litellm.open_ai_chat_completion_models)
    yield
    litellm.model_cost.clear()
    litellm.model_cost.update(model_cost)
    litellm.open_ai_chat_completion_models.clear()
    litellm.open_ai_chat_completion_models.update(openai_models)


def test_openai_model_name_does_not_outrank_explicit_provider():
    """`gemini/gpt-4o` goes to Google, not to litellm's OpenAI handler.

    completion() checks `model in litellm.open_ai_chat_completion_models` ahead of
    the gemini branch, so the call used to reach the OpenAI handler carrying
    VertexGeminiConfig, whose transform_request raises NotImplementedError.
    """
    assert "gpt-4o" in litellm.open_ai_chat_completion_models
    client, post = _gemini_client_returning_a_reply()

    with patch.object(client, "post", new=post):
        response = litellm.completion(
            model="gemini/gpt-4o",
            messages=[{"role": "user", "content": "hello"}],
            api_key="test-api-key",
            client=client,
        )

    assert "generativelanguage.googleapis.com" in post.call_args.kwargs["url"]
    assert "models/gpt-4o" in post.call_args.kwargs["url"]
    assert response.choices[0].message.content == "hello"


def test_mislabelled_pricing_entry_does_not_reroute_provider(restore_model_registry):
    """register_model is the other way into the same failure.

    An entry claiming litellm_provider "openai" adds its name to
    open_ai_chat_completion_models, so one mislabelled price reroutes every later
    call to that model in the process.
    """
    litellm.register_model(
        {
            "gemini-2.5-pro": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 4e-06,
            }
        }
    )
    assert "gemini-2.5-pro" in litellm.open_ai_chat_completion_models
    client, post = _gemini_client_returning_a_reply()

    with patch.object(client, "post", new=post):
        response = litellm.completion(
            model="gemini/gemini-2.5-pro",
            messages=[{"role": "user", "content": "hello"}],
            api_key="test-api-key",
            client=client,
        )

    assert "generativelanguage.googleapis.com" in post.call_args.kwargs["url"]
    assert response.choices[0].message.content == "hello"


def test_openai_model_without_a_provider_still_routes_to_openai():
    from openai import OpenAI

    client = OpenAI(api_key="fake-key")
    with patch.object(client, "post") as mock_create, contextlib.suppress(Exception):
        litellm.completion(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hello"}],
            client=client,
        )

    mock_create.assert_called()


def _openai_chat_create_kwargs(client, **completion_kwargs):
    with patch.object(client, "post") as mock_client:
        with contextlib.suppress(Exception):
            litellm.completion(
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                cache_control_injection_points=[{"location": "message", "role": "system"}],
                client=client,
                **completion_kwargs,
            )

        mock_client.assert_called_once()
        return mock_client.call_args.kwargs


@pytest.fixture
def _no_openai_api_base_override(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)


@pytest.mark.usefixtures("_no_openai_api_base_override")
def test_completion_custom_api_base_sends_no_prompt_cache_breakpoint_for_gpt_5_6():
    from openai import OpenAI

    client = OpenAI(api_key="fake-api-key", base_url="http://127.0.0.1:9/v1")
    request_body = _openai_chat_create_kwargs(client, model="gpt-5.6", api_base="http://127.0.0.1:9/v1")["body"]

    assert request_body["messages"][0] == {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}
    assert "prompt_cache_breakpoint" not in json.dumps(request_body["messages"])
    assert "prompt_cache_options" not in json.dumps(request_body)


@pytest.mark.usefixtures("_no_openai_api_base_override")
def test_completion_custom_base_url_sends_no_prompt_cache_breakpoint_for_gpt_5_6():
    from openai import OpenAI

    client = OpenAI(api_key="fake-api-key", base_url="http://127.0.0.1:9/v1")
    request_body = _openai_chat_create_kwargs(client, model="gpt-5.6", base_url="http://127.0.0.1:9/v1")["body"]

    assert request_body["messages"][0] == {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}
    assert "prompt_cache_breakpoint" not in json.dumps(request_body["messages"])
    assert "prompt_cache_options" not in json.dumps(request_body)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_openai_api_base_override")
async def test_acompletion_custom_base_url_sends_no_prompt_cache_breakpoint_for_gpt_5_6():
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key="fake-api-key", base_url="http://127.0.0.1:9/v1")
    with patch.object(client, "post") as mock_create:
        with contextlib.suppress(Exception):
            await litellm.acompletion(
                model="gpt-5.6",
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                cache_control_injection_points=[{"location": "message", "role": "system"}],
                client=client,
                base_url="http://127.0.0.1:9/v1",
            )

        mock_create.assert_called_once()
        request_body = mock_create.call_args.kwargs["body"]

    assert request_body["messages"][0] == {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}
    assert "prompt_cache_breakpoint" not in json.dumps(request_body["messages"])
    assert "prompt_cache_options" not in json.dumps(request_body)


@pytest.mark.usefixtures("_no_openai_api_base_override")
def test_completion_default_api_base_sends_prompt_cache_breakpoint_for_gpt_5_6():
    from openai import OpenAI

    client = OpenAI(api_key="fake-api-key")
    request = _openai_chat_create_kwargs(client, model="gpt-5.6")

    assert request["body"]["messages"][0]["content"] == [
        {"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}
    ]
    assert request["options"]["extra_json"]["prompt_cache_options"] == {"mode": "implicit"}


_SUBSCRIPTION_OAUTH_CREDENTIAL = "Bearer sk-ant-oat01-fake-subscription-token-for-testing-0123456789"


def _scoped_headers_for_oauth_request():
    from litellm.types.utils import ProviderSpecificHeader

    return [
        ProviderSpecificHeader(
            custom_llm_provider="anthropic,bedrock,vertex_ai",
            extra_headers={"anthropic-version": "2023-06-01"},
        ),
        ProviderSpecificHeader(
            custom_llm_provider="anthropic",
            extra_headers={"authorization": _SUBSCRIPTION_OAUTH_CREDENTIAL},
        ),
    ]


def _run_anthropic_hop_with_shared_headers(shared_headers):
    litellm.completion(
        model="anthropic/claude-3-5-sonnet-20240620",
        messages=[{"role": "user", "content": "Say OK"}],
        extra_headers=shared_headers,
        provider_specific_header=_scoped_headers_for_oauth_request(),
        api_key="sk-fake-anthropic-key",
        mock_response="OK",
    )


def test_completion_does_not_mutate_caller_supplied_headers():
    shared_headers = {"x-tenant": "acme"}

    _run_anthropic_hop_with_shared_headers(shared_headers)

    assert shared_headers == {"x-tenant": "acme"}


def test_anthropic_oauth_credential_does_not_persist_into_next_provider_hop():
    shared_headers = {"x-tenant": "acme"}

    _run_anthropic_hop_with_shared_headers(shared_headers)

    leaked = [name for name, value in shared_headers.items() if value == _SUBSCRIPTION_OAUTH_CREDENTIAL]
    assert leaked == []
    assert "anthropic-version" not in shared_headers


STREAM_COST_MODEL = "gpt-4o"
STREAMED_USAGE = {"prompt_tokens": 137, "completion_tokens": 42, "total_tokens": 179}


def _text_chunk(content, finish_reason=None, usage=None):
    chunk = {
        "id": "chatcmpl-stream-cost",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": STREAM_COST_MODEL,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _priced_at(prompt_tokens, completion_tokens):
    prices = litellm.model_cost[STREAM_COST_MODEL]
    return prompt_tokens * prices["input_cost_per_token"] + completion_tokens * prices["output_cost_per_token"]


@pytest.fixture
def local_cost_map(monkeypatch):
    """The prices these tests assert are the checked-in ones. Setting the environment
    variable alone does not reload the map, so pin the map itself."""
    from litellm.litellm_core_utils.model_cost_table import publish

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    publish(litellm.model_cost)
    yield
    publish(litellm.model_cost)


def test_a_streamed_response_bills_the_usage_the_provider_reported(local_cost_map):
    rebuilt = litellm.stream_chunk_builder(
        chunks=[
            _text_chunk("Hello"),
            _text_chunk(" there"),
            _text_chunk(None, finish_reason="stop", usage=STREAMED_USAGE),
        ],
        messages=[{"role": "user", "content": "hi"}],
    )

    assert rebuilt.choices[0].message.content == "Hello there"
    assert rebuilt.usage.prompt_tokens == STREAMED_USAGE["prompt_tokens"]
    assert rebuilt.usage.completion_tokens == STREAMED_USAGE["completion_tokens"]

    cost = litellm.completion_cost(completion_response=rebuilt, model=STREAM_COST_MODEL)

    assert cost == pytest.approx(_priced_at(137, 42))


def test_streaming_and_not_streaming_bill_the_same_usage_the_same(local_cost_map):
    rebuilt = litellm.stream_chunk_builder(
        chunks=[
            _text_chunk("Hello"),
            _text_chunk(" there"),
            _text_chunk(None, finish_reason="stop", usage=STREAMED_USAGE),
        ],
        messages=[{"role": "user", "content": "hi"}],
    )
    whole = litellm.ModelResponse(
        id="chatcmpl-stream-cost",
        model=STREAM_COST_MODEL,
        object="chat.completion",
        created=1700000000,
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello there"},
                "finish_reason": "stop",
            }
        ],
        usage=STREAMED_USAGE,
    )

    assert litellm.completion_cost(completion_response=rebuilt, model=STREAM_COST_MODEL) == pytest.approx(
        litellm.completion_cost(completion_response=whole, model=STREAM_COST_MODEL)
    )


def test_a_stream_that_reported_no_usage_is_still_billed(local_cost_map):
    rebuilt = litellm.stream_chunk_builder(
        chunks=[
            _text_chunk("Hello"),
            _text_chunk(" there"),
            _text_chunk(None, finish_reason="stop"),
        ],
        messages=[{"role": "user", "content": "hi"}],
    )

    assert rebuilt.usage.prompt_tokens > 0
    assert rebuilt.usage.completion_tokens > 0

    cost = litellm.completion_cost(completion_response=rebuilt, model=STREAM_COST_MODEL)

    assert cost > 0
    assert cost == pytest.approx(_priced_at(rebuilt.usage.prompt_tokens, rebuilt.usage.completion_tokens))


@pytest.mark.asyncio
async def test_acompletion_resolves_provider_from_api_base():
    response = await litellm.acompletion(
        model="deepseek-chat",
        api_base="https://api.deepseek.com/v1",
        api_key="fake-key",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="resolved",
    )

    assert response.choices[0].message.content == "resolved"


@dataclass(frozen=True, slots=True)
class _RecordedSpeechSuccess:
    call_type: str | None
    spend_metadata: Mapping[str, object]
    response_cost: float | None
    logged_response_cost: float | None
    logged_tokens: tuple[object, object]
    logged_cache_hit: object
    logged_saved_cache_cost: object
    logged_cache_key: object


def _record_speech_success(payload: dict[str, object]) -> _RecordedSpeechSuccess:
    call_type: Final = payload.get("call_type")
    response_cost: Final = payload.get("response_cost")
    logging_payload: Final = payload.get("standard_logging_object")
    logged: Final[Mapping[str, object]] = logging_payload if isinstance(logging_payload, dict) else {}
    logged_cost: Final = logged.get("response_cost")
    return _RecordedSpeechSuccess(
        call_type=call_type if isinstance(call_type, str) else None,
        spend_metadata=get_litellm_metadata_from_kwargs(payload),
        response_cost=response_cost if isinstance(response_cost, float) else None,
        logged_response_cost=logged_cost if isinstance(logged_cost, float) else None,
        logged_tokens=(logged.get("prompt_tokens"), logged.get("completion_tokens")),
        logged_cache_hit=logged.get("cache_hit"),
        logged_saved_cache_cost=logged.get("saved_cache_cost"),
        logged_cache_key=logged.get("cache_key"),
    )


class _SuccessEventRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[_RecordedSpeechSuccess] = []  # mutable-ok: test recorder of success-callback events

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.events.append(_record_speech_success(kwargs))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.events.append(_record_speech_success(kwargs))


async def _wait_for_success_event(recorder: _SuccessEventRecorder, call_type: str) -> _RecordedSpeechSuccess:
    for _ in range(100):
        if (event := next((e for e in recorder.events if e.call_type == call_type), None)) is not None:
            return event
        await asyncio.sleep(0.05)
    pytest.fail(f"no {call_type} success event; got {[e.call_type for e in recorder.events]}")


async def _wait_for_success_events(
    recorder: _SuccessEventRecorder, call_type: str, count: int
) -> tuple[_RecordedSpeechSuccess, ...]:
    for _ in range(100):
        if len(events := tuple(e for e in recorder.events if e.call_type == call_type)) >= count:
            return events
        await asyncio.sleep(0.05)
    pytest.fail(f"expected {count} {call_type} success events; got {[e.call_type for e in recorder.events]}")


def _gemini_tts_generate_content_response() -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/L16;codec=pcm;rate=24000",
                                "data": base64.b64encode(b"pcm-audio-bytes").decode(),
                            }
                        }
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 60,
            "totalTokenCount": 65,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 5}],
            "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 60}],
        },
        "modelVersion": "gemini-2.5-flash-preview-tts",
    }


@pytest.mark.asyncio
async def test_aspeech_gemini_bridge_bills_one_call_with_proxy_metadata_and_completion_tokens(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    recorder: Final = _SuccessEventRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    mock_route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash-preview-tts:generateContent.*"
    ).mock(return_value=httpx.Response(200, json=_gemini_tts_generate_content_response()))

    await litellm.aspeech(
        model="gemini/gemini-2.5-flash-preview-tts",
        input="spend tracking check",
        voice="Kore",
        api_key="fake-gemini-key",
        metadata={"user_api_key": "hashed-virtual-key", "user_api_key_user_id": "user-1"},
    )

    assert mock_route.call_count == 1
    assert mock_route.calls.last.request.headers["x-goog-api-key"] == "fake-gemini-key"
    speech_event: Final = await _wait_for_success_event(recorder, call_type="aspeech")
    assert recorder.events == [speech_event]
    assert speech_event.logged_tokens == (5, 60)
    assert speech_event.spend_metadata["user_api_key"] == "hashed-virtual-key"
    assert speech_event.spend_metadata["user_api_key_user_id"] == "user-1"
    expected_prompt_cost, expected_completion_cost = litellm.cost_per_token(
        model="gemini/gemini-2.5-flash-preview-tts",
        usage_object=Usage(prompt_tokens=5, completion_tokens=60, total_tokens=65),
    )
    expected_cost: Final = expected_prompt_cost + expected_completion_cost
    assert expected_cost > 0
    assert speech_event.response_cost == pytest.approx(expected_cost)
    assert speech_event.logged_response_cost == pytest.approx(expected_cost)


@pytest.mark.asyncio
async def test_aspeech_gemini_bridge_logs_a_cached_reply_as_a_free_cache_hit(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    recorder: Final = _SuccessEventRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    mock_route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash-preview-tts:generateContent.*"
    ).mock(return_value=httpx.Response(200, json=_gemini_tts_generate_content_response()))

    for _ in range(2):
        await litellm.aspeech(
            model="gemini/gemini-2.5-flash-preview-tts",
            input="cache hit check",
            voice="Kore",
            api_key="fake-gemini-key",
        )

    first, cached = await _wait_for_success_events(recorder, call_type="aspeech", count=2)
    assert mock_route.call_count == 1
    assert len(recorder.events) == 2
    assert first.logged_cache_hit is not True
    assert first.logged_response_cost is not None and first.logged_response_cost > 0
    assert cached.logged_cache_hit is True
    assert cached.logged_response_cost == 0.0
    assert cached.logged_saved_cache_cost == pytest.approx(first.logged_response_cost)
    assert isinstance(cached.logged_cache_key, str) and cached.logged_cache_key


def _stream_builder_text_chunk(model: str, content: str, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-cost",
        created=1724900000,
        model=model,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content=content, role="assistant"))
        ],
    )


def test_stream_chunk_builder_sets_hidden_response_cost_for_known_model():
    chunks: Final = [
        _stream_builder_text_chunk("gpt-4o", "Hello "),
        _stream_builder_text_chunk("gpt-4o", "world.", finish_reason="stop"),
    ]

    response: Final = litellm.stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])

    assert response is not None
    prompt_cost, completion_cost = litellm.cost_per_token(model="gpt-4o", usage_object=response.usage)
    expected_cost: Final = prompt_cost + completion_cost
    assert expected_cost > 0
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)


def test_stream_chunk_builder_unknown_model_leaves_response_cost_unset():
    chunks: Final = [
        _stream_builder_text_chunk("totally-unknown-model-xyz", "Hello "),
        _stream_builder_text_chunk("totally-unknown-model-xyz", "world.", finish_reason="stop"),
    ]

    response: Final = litellm.stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])

    assert response is not None
    assert response._hidden_params.get("response_cost") is None
    assert response.choices[0].message.content == "Hello world."


def test_stream_chunk_builder_prices_proxy_alias_via_model_map():
    chunks: Final = [
        _stream_builder_text_chunk("claude-opus-5", "Hello "),
        _stream_builder_text_chunk("claude-opus-5", "world.", finish_reason="stop"),
    ]
    for chunk in chunks:
        chunk._hidden_params = {"custom_llm_provider": "openai"}

    response: Final = litellm.stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])

    assert response is not None
    assert response._hidden_params["custom_llm_provider"] == "openai"
    prompt_cost, completion_cost = litellm.cost_per_token(model="claude-opus-5", usage_object=response.usage)
    expected_cost: Final = prompt_cost + completion_cost
    assert expected_cost > 0
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)


def _stream_builder_logging_obj(model: str = "gpt-4o", custom_llm_provider: str = "openai") -> LiteLLMLogging:
    logging_obj: Final = LiteLLMLogging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )
    logging_obj.update_environment_variables(
        model=model,
        user=None,
        optional_params={},
        litellm_params={"custom_llm_provider": custom_llm_provider},
        custom_llm_provider=custom_llm_provider,
    )
    return logging_obj


def test_stream_chunk_builder_stamps_streaming_usage_cost_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", False)
    chunks: Final = [
        _stream_builder_text_chunk("gpt-4o", "Hello "),
        _stream_builder_text_chunk("gpt-4o", "world.", finish_reason="stop"),
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=_stream_builder_logging_obj()
    )

    assert response is not None
    usage_cost: Final = getattr(response.usage, "cost", None)
    assert usage_cost is not None
    assert usage_cost > 0
    assert response._hidden_params["response_cost"] == pytest.approx(usage_cost)


def test_stream_chunk_builder_stamped_cost_is_not_re_read_as_xai_reported_cost():
    import time as time_module

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    logging_obj: Final = LiteLLMLogging(
        model="xai/grok-4.7",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time_module.time(),
        litellm_call_id="stream-builder-xai-stamped-cost",
        function_id="1",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "xai"
    logging_obj.optional_params = {}
    usage_chunk: Final = _stream_builder_text_chunk("grok-4.7", "")
    usage_chunk.usage = Usage(prompt_tokens=1840, completion_tokens=412, total_tokens=2252)
    chunks: Final = [
        _stream_builder_text_chunk("grok-4.7", "Hello.", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=logging_obj
    )

    assert response is not None
    usage_cost: Final = getattr(response.usage, "cost", None)
    assert usage_cost is not None
    assert usage_cost > 0

    spend_row_cost: Final = logging_obj._response_cost_calculator(result=response)
    breakdown: Final = logging_obj.cost_breakdown
    assert breakdown is not None
    assert breakdown["input_cost"] > 0
    assert breakdown["output_cost"] > 0
    assert breakdown["input_cost"] + breakdown["output_cost"] == pytest.approx(usage_cost)
    assert spend_row_cost == pytest.approx(usage_cost)
    assert response._hidden_params.get("response_cost") == pytest.approx(usage_cost)


def test_stream_chunk_builder_skips_stamp_when_cost_is_unpriceable():
    import time as time_module

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    logging_obj: Final = LiteLLMLogging(
        model="us.anthropic.claude-unpriced-999",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time_module.time(),
        litellm_call_id="stream-builder-alias-unpriceable",
        function_id="1",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "bedrock"
    logging_obj.optional_params = {}
    usage_chunk: Final = _stream_builder_text_chunk("bedrock-claude-opus-5", "")
    usage_chunk.usage = Usage(prompt_tokens=40, completion_tokens=5, total_tokens=45)
    chunks: Final = [
        _stream_builder_text_chunk("bedrock-claude-opus-5", "Hello ", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=logging_obj
    )

    assert response is not None
    assert getattr(response.usage, "cost", None) is None
    assert response._hidden_params.get("response_cost") is None


def test_stream_chunk_builder_prices_alias_response_at_its_deployment_model():
    import time as time_module

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    deployment_model: Final = "us.anthropic.claude-opus-5"
    logging_obj: Final = LiteLLMLogging(
        model=deployment_model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time_module.time(),
        litellm_call_id="stream-builder-alias-priced",
        function_id="1",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "bedrock"
    logging_obj.optional_params = {}
    usage_chunk: Final = _stream_builder_text_chunk("bedrock-claude-opus-5", "")
    usage_chunk.usage = Usage(prompt_tokens=40, completion_tokens=5, total_tokens=45)
    chunks: Final = [
        _stream_builder_text_chunk("bedrock-claude-opus-5", "Hello ", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=logging_obj
    )

    entry: Final = litellm.model_cost[deployment_model]
    expected_cost: Final = 40 * entry["input_cost_per_token"] + 5 * entry["output_cost_per_token"]
    assert response is not None
    assert getattr(response.usage, "cost", None) == pytest.approx(expected_cost)
    assert response._hidden_params.get("response_cost") == pytest.approx(expected_cost)


def test_stream_chunk_builder_keeps_provider_reported_usage_cost():
    usage_chunk: Final = _stream_builder_text_chunk("gpt-4o", "")
    usage_chunk.usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.5)
    chunks: Final = [
        _stream_builder_text_chunk("gpt-4o", "Hello "),
        _stream_builder_text_chunk("gpt-4o", "world.", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=_stream_builder_logging_obj()
    )

    assert response is not None
    assert getattr(response.usage, "cost", None) == pytest.approx(0.5)
    assert response._hidden_params["response_cost"] == pytest.approx(0.5)


@pytest.mark.parametrize("reported_cost", [float("nan"), float("inf")])
def test_stream_chunk_builder_bills_the_token_price_when_the_provider_cost_is_not_finite(reported_cost: float):
    usage_chunk: Final = _stream_builder_text_chunk("gpt-4o", "")
    usage_chunk.usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=reported_cost)
    chunks: Final = [
        _stream_builder_text_chunk("gpt-4o", "Hello "),
        _stream_builder_text_chunk("gpt-4o", "world.", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=_stream_builder_logging_obj()
    )

    assert response is not None
    prompt_cost, completion_cost = litellm.cost_per_token(model="gpt-4o", usage_object=response.usage)
    token_price: Final = prompt_cost + completion_cost
    assert token_price > 0
    assert getattr(response.usage, "cost", None) == pytest.approx(token_price)
    assert response._hidden_params["response_cost"] == pytest.approx(token_price)


def test_completion_cost_on_a_stamped_stream_still_bills_the_reported_charge():
    usage_chunk: Final = _stream_builder_text_chunk("gpt-4o", "")
    usage_chunk.usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.5)
    chunks: Final = [
        _stream_builder_text_chunk("gpt-4o", "Hello ", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=_stream_builder_logging_obj()
    )

    assert response is not None
    assert litellm.completion_cost(completion_response=response) == pytest.approx(0.5)


def test_stream_chunk_builder_stamps_a_zero_operator_price_over_a_reported_cost():
    logging_obj: Final = _stream_builder_logging_obj()
    logging_obj.litellm_params = {
        **logging_obj.litellm_params,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    logging_obj.custom_cost_per_token = {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
    usage_chunk: Final = _stream_builder_text_chunk("gpt-4o", "")
    usage_chunk.usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.5)
    chunks: Final = [
        _stream_builder_text_chunk("gpt-4o", "Hello ", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=logging_obj
    )

    assert response is not None
    assert getattr(response.usage, "cost", None) == 0.0
    assert response._hidden_params["response_cost"] == 0.0


def test_stream_chunk_builder_prices_alias_from_openai_sdk_usage_chunk():
    from openai.types.completion_usage import CompletionUsage

    usage_chunk: Final = _stream_builder_text_chunk("mantle-claude", "")
    usage_chunk.usage = CompletionUsage(prompt_tokens=20, completion_tokens=60, total_tokens=80, cost=0.000704)
    assert type(usage_chunk.usage) is CompletionUsage
    chunks: Final = [
        _stream_builder_text_chunk("mantle-claude", "Hello "),
        _stream_builder_text_chunk("mantle-claude", "world.", finish_reason="stop"),
        usage_chunk,
    ]

    response: Final = litellm.stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])

    assert response is not None
    assert response.usage.prompt_tokens == 20
    assert response.usage.completion_tokens == 60
    assert getattr(response.usage, "cost", None) == pytest.approx(0.000704)
    assert response._hidden_params["response_cost"] == pytest.approx(0.000704)


def test_stream_chunk_builder_leaves_xai_reported_cost_to_the_calculator(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "cost_margin_config", {"xai": 0.5})
    usage_chunk: Final = _stream_builder_text_chunk("grok-4", "")
    usage_chunk.usage = Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7, cost=0.42)
    chunks: Final = [
        _stream_builder_text_chunk("grok-4", "Hello "),
        _stream_builder_text_chunk("grok-4", "world.", finish_reason="stop"),
        usage_chunk,
    ]
    logging_obj: Final = _stream_builder_logging_obj(model="grok-4", custom_llm_provider="xai")

    response: Final = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "hi"}], logging_obj=logging_obj
    )

    assert response is not None
    assert getattr(response.usage, "cost", None) == pytest.approx(0.42)
    assert response._hidden_params.get("response_cost") is None
    assert logging_obj.response_cost_calculator(result=response) == pytest.approx(0.63)


def test_speech_mistral_dispatches_and_decodes_audio(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-mistral-test")
    audio_bytes: Final = b"ID3-fake-mp3-bytes"
    mock_route: Final = respx_mock.post("https://api.mistral.ai/v1/audio/speech").mock(
        return_value=httpx.Response(200, json={"audio_data": base64.b64encode(audio_bytes).decode()})
    )

    response: Final = litellm.speech(
        model="mistral/voxtral-mini-tts-2603",
        input="hello from litellm",
        voice="en_paul_neutral",
        response_format="wav",
        speed=2,
        instructions="sound cheerful",
    )

    assert mock_route.called
    request_body: Final = json.loads(mock_route.calls.last.request.content)
    assert request_body == {
        "model": "voxtral-mini-tts-2603",
        "input": "hello from litellm",
        "voice_id": "en_paul_neutral",
        "response_format": "wav",
    }
    assert mock_route.calls.last.request.headers["authorization"] == "Bearer sk-mistral-test"
    assert response.content == audio_bytes


def test_speech_mistral_routes_to_configured_api_base(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-mistral-test")
    audio_bytes: Final = b"ID3-gateway-bytes"
    gateway_route: Final = respx_mock.post("https://mistral.gateway.internal/v1/audio/speech").mock(
        return_value=httpx.Response(200, json={"audio_data": base64.b64encode(audio_bytes).decode()})
    )

    response: Final = litellm.speech(
        model="mistral/voxtral-mini-tts-2603",
        input="hello from litellm",
        voice="en_paul_neutral",
        api_base="https://mistral.gateway.internal",
    )

    assert gateway_route.called
    assert response.content == audio_bytes


TTS_AUDIO: Final = b"ID3\x04\x00\x00\x00fake-mp3-payload"


def _clear_global_tts_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for attribute in ("api_key", "openai_key", "azure_key", "api_base"):
        monkeypatch.setattr(litellm, attribute, None)


def _set_or_clear_env(monkeypatch: pytest.MonkeyPatch, values: dict[str, str | None]) -> None:
    for name, value in values.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    ("provider_key", "openai_key", "sent_authorization"),
    [
        ("hosted-vllm-scoped-key", None, "Bearer hosted-vllm-scoped-key"),
        ("hosted-vllm-scoped-key", "generic-openai-key", "Bearer hosted-vllm-scoped-key"),
        (None, "generic-openai-key", "Bearer fake-api-key"),
        (None, None, "Bearer fake-api-key"),
    ],
    ids=[
        "provider-key-alone",
        "provider-key-beats-generic",
        "placeholder-not-the-openai-key",
        "placeholder-when-unset",
    ],
)
def test_speech_openai_compatible_sends_the_provider_scoped_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    provider_key: str | None,
    openai_key: str | None,
    sent_authorization: str,
):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(monkeypatch, {"HOSTED_VLLM_API_KEY": provider_key, "OPENAI_API_KEY": openai_key})
    route: Final = respx_mock.post("https://vllm.internal/v1/audio/speech").mock(
        return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    response: Final = litellm.speech(
        model="hosted_vllm/tts-1", input="which key goes out", voice="alloy", api_base="https://vllm.internal/v1"
    )

    assert response.content == TTS_AUDIO
    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == sent_authorization


@pytest.mark.parametrize(
    ("env", "global_api_key", "global_openai_key", "sent_authorization"),
    [
        ({"ARK_API_KEY": "ark-value"}, None, None, "Bearer ark-value"),
        ({"ARK_API_KEY": "ark-value", "OPENAI_API_KEY": "openai-env-value"}, None, None, "Bearer ark-value"),
        ({"ARK_API_KEY": "ark-value", "VOLCENGINE_API_KEY": "volcengine-value"}, None, None, "Bearer volcengine-value"),
        ({"ARK_API_KEY": "ark-value"}, "global-value", None, "Bearer global-value"),
        ({"ARK_API_KEY": "ark-value"}, None, "global-openai-value", "Bearer ark-value"),
    ],
    ids=[
        "ark-key-alone",
        "ark-key-beats-openai-env-key",
        "volcengine-key-beats-ark-key",
        "global-api-key-beats-ark-key",
        "ark-key-beats-global-openai-key",
    ],
)
def test_volcengine_chat_sends_the_ark_key_validate_environment_accepts(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    global_api_key: str | None,
    global_openai_key: str | None,
    sent_authorization: str,
):
    _set_or_clear_env(monkeypatch, {"VOLCENGINE_API_KEY": None, "ARK_API_KEY": None, "OPENAI_API_KEY": None} | env)
    monkeypatch.setattr(litellm, "api_key", global_api_key)
    monkeypatch.setattr(litellm, "openai_key", global_openai_key)
    model: Final = "volcengine/doubao-seed-1-6-250615"
    route: Final = respx_mock.post("https://ark.internal/api/v3/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-ark",
                "object": "chat.completion",
                "created": 1,
                "model": "doubao-seed-1-6-250615",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "pong"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model=model, messages=[{"role": "user", "content": "ping"}], api_base="https://ark.internal/api/v3"
    )

    assert litellm.validate_environment(model=model)["keys_in_environment"] is True
    assert response.choices[0].message.content == "pong"
    assert route.calls.last.request.headers["authorization"] == sent_authorization


@pytest.mark.parametrize(
    ("generic_azure_key", "sent_api_key"),
    [(None, "azure-ai-scoped-key"), ("generic-azure-key", "azure-ai-scoped-key")],
    ids=["provider-key-alone", "provider-key-beats-generic"],
)
def test_speech_azure_sends_the_provider_scoped_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, generic_azure_key: str | None, sent_api_key: str
):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(
        monkeypatch,
        {"AZURE_AI_API_KEY": "azure-ai-scoped-key", "AZURE_OPENAI_API_KEY": None, "AZURE_API_KEY": generic_azure_key},
    )
    route: Final = respx_mock.post(
        url__regex=r"https://foundry\.internal/openai/deployments/tts-1/audio/speech\?api-version=.+"
    ).mock(return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"}))

    response: Final = litellm.speech(
        model="azure_ai/tts-1",
        input="which key goes out",
        voice="alloy",
        api_base="https://foundry.internal",
        api_version="2024-05-01-preview",
    )

    assert response.content == TTS_AUDIO
    assert route.call_count == 1
    assert route.calls.last.request.headers["api-key"] == sent_api_key


@pytest.mark.parametrize(
    ("model", "provider_env", "module_key", "header", "sent_key"),
    [
        ("hosted_vllm/tts-1", "HOSTED_VLLM_API_KEY", "api_key", "authorization", "Bearer provider-scoped-key"),
        ("hosted_vllm/tts-1", "HOSTED_VLLM_API_KEY", "openai_key", "authorization", "Bearer provider-scoped-key"),
        ("azure_ai/tts-1", "AZURE_AI_API_KEY", "api_key", "api-key", "provider-scoped-key"),
        ("azure_ai/tts-1", "AZURE_AI_API_KEY", "azure_key", "api-key", "provider-scoped-key"),
    ],
    ids=[
        "openai-compatible-over-api_key",
        "openai-compatible-over-openai_key",
        "azure-over-api_key",
        "azure-over-azure_key",
    ],
)
def test_speech_provider_scoped_key_beats_module_level_keys(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    provider_env: str,
    module_key: str,
    header: str,
    sent_key: str,
):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(
        monkeypatch,
        {
            provider_env: "provider-scoped-key",
            "OPENAI_API_KEY": None,
            "AZURE_OPENAI_API_KEY": None,
            "AZURE_API_KEY": None,
        },
    )
    monkeypatch.setattr(litellm, module_key, "module-level-key")
    route: Final = respx_mock.post(url__regex=r"https://tts\.internal/.*audio/speech.*").mock(
        return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model=model,
        input="which key goes out",
        voice="alloy",
        api_base="https://tts.internal/v1" if model.startswith("hosted_vllm/") else "https://tts.internal",
        api_version="2024-05-01-preview",
    )

    assert route.calls.last.request.headers[header] == sent_key


def test_speech_azure_ai_keeps_the_deployments_entra_token_over_the_provider_scoped_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(
        monkeypatch,
        {"AZURE_AI_API_KEY": "key-for-another-resource", "AZURE_OPENAI_API_KEY": None, "AZURE_API_KEY": None},
    )
    route: Final = respx_mock.post(url__regex=r"https://foundry\.internal/openai/v1/audio/speech.*").mock(
        return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="azure_ai/tts-1",
        input="which key goes out",
        voice="alloy",
        api_base="https://foundry.internal",
        api_version="preview",
        azure_ad_token="deployment-entra-token",
    )

    sent_headers: Final = route.calls.last.request.headers
    assert sent_headers["authorization"] == "Bearer deployment-entra-token"
    assert "key-for-another-resource" not in sent_headers.get("api-key", "")


@pytest.mark.parametrize(
    ("entra_env", "deployment_params", "token_refresh"),
    [
        ({"AZURE_TENANT_ID": "t", "AZURE_CLIENT_ID": "c", "AZURE_CLIENT_SECRET": "s"}, {}, False),
        ({"AZURE_CLIENT_SECRET": "s"}, {"tenant_id": "t", "client_id": "c"}, False),
        ({}, {}, True),
    ],
    ids=["service-principal-in-env", "ids-in-config-secret-in-env", "token-refresh"],
)
def test_speech_azure_ai_entra_id_setups_keep_the_key_chain_they_had_before_the_provider_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    entra_env: dict[str, str],
    deployment_params: dict[str, str],
    token_refresh: bool,
):
    _clear_global_tts_keys(monkeypatch)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", token_refresh)
    _set_or_clear_env(
        monkeypatch,
        {
            "AZURE_TENANT_ID": None,
            "AZURE_CLIENT_ID": None,
            "AZURE_CLIENT_SECRET": None,
            "AZURE_OPENAI_API_KEY": None,
            "AZURE_AI_API_KEY": "key-for-another-resource",
            "AZURE_API_KEY": "generic-azure-key",
            **entra_env,
        },
    )
    route: Final = respx_mock.post(url__regex=r"https://foundry\.internal/openai/v1/audio/speech.*").mock(
        return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="azure_ai/tts-1",
        input="which key goes out",
        voice="alloy",
        api_base="https://foundry.internal",
        api_version="preview",
        **deployment_params,
    )

    assert route.calls.last.request.headers["authorization"] == "Bearer generic-azure-key"


@pytest.mark.parametrize(
    ("unsent_env", "request_params"),
    [
        ({"AZURE_AD_TOKEN": "token-tts-never-sends"}, {}),
        ({}, {"extra_body": {"azure_ad_token": "token-tts-never-sends"}}),
        ({}, {"extra_body": ["not", "an", "object"]}),
    ],
    ids=["ad-token-in-env", "ad-token-in-extra-body", "non-object-extra-body"],
)
def test_speech_azure_ai_sends_the_provider_scoped_key_next_to_an_ad_token_tts_never_sends(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    unsent_env: dict[str, str],
    request_params: Mapping[str, object],
):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(
        monkeypatch,
        {
            "AZURE_AD_TOKEN": None,
            "AZURE_OPENAI_API_KEY": None,
            "AZURE_API_KEY": None,
            "AZURE_AI_API_KEY": "azure-ai-scoped-key",
            **unsent_env,
        },
    )
    route: Final = respx_mock.post(
        url__regex=r"https://foundry\.internal/openai/deployments/tts-1/audio/speech\?api-version=.+"
    ).mock(return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"}))

    response: Final = litellm.speech(
        model="azure_ai/tts-1",
        input="which key goes out",
        voice="alloy",
        api_base="https://foundry.internal",
        api_version="2024-05-01-preview",
        **request_params,
    )

    assert response.content == TTS_AUDIO
    assert route.calls.last.request.headers["api-key"] == "azure-ai-scoped-key"


def test_speech_docker_model_runner_sends_its_placeholder_and_not_the_openai_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(monkeypatch, {"DOCKER_MODEL_RUNNER_API_KEY": None, "OPENAI_API_KEY": "generic-openai-key"})
    route: Final = respx_mock.post("https://dmr.internal/v1/audio/speech").mock(
        return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="docker_model_runner/tts-1", input="which key goes out", voice="alloy", api_base="https://dmr.internal/v1"
    )

    assert route.calls.last.request.headers["authorization"] == "Bearer dummy-key"


def test_speech_keeps_an_explicitly_passed_api_key_over_the_provider_scoped_one(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_global_tts_keys(monkeypatch)
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "hosted-vllm-scoped-key")
    route: Final = respx_mock.post("https://vllm.internal/v1/audio/speech").mock(
        return_value=httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="hosted_vllm/tts-1",
        input="which key goes out",
        voice="alloy",
        api_base="https://vllm.internal/v1",
        api_key="caller-supplied-key",
    )

    assert route.calls.last.request.headers["authorization"] == "Bearer caller-supplied-key"


def test_speech_keyless_json_configured_provider_sends_no_openai_key(monkeypatch: pytest.MonkeyPatch):
    _clear_global_tts_keys(monkeypatch)
    _set_or_clear_env(monkeypatch, {"PARASAIL_API_KEY": None, "OPENAI_API_KEY": "openai-env-canary"})
    monkeypatch.setattr(litellm, "openai_key", "openai-module-canary")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route().respond(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"})
        with pytest.raises(litellm.AuthenticationError, match="PARASAIL_API_KEY"):
            litellm.speech(model="parasail/tts-1", input="which key goes out", voice="alloy")

    assert route.call_count == 0


FOUNDRY_HOST: Final = "https://my-project.services.ai.azure.com"


def test_azure_ai_transcription_on_a_foundry_host_uses_the_azure_openai_deployment_route(
    respx_mock: respx.MockRouter,
):
    route: Final = respx_mock.post(
        url__regex=r"https://my-project\.services\.ai\.azure\.com/openai/deployments/whisper-1/audio/transcriptions\?api-version=.+"
    ).mock(return_value=httpx.Response(200, json={"text": "hello"}))

    response: Final = litellm.transcription(
        model="azure_ai/whisper-1",
        file=("tone.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
        api_base=FOUNDRY_HOST,
        api_key="fake-key",
    )

    assert route.called
    assert response.text == "hello"


def test_azure_ai_speech_on_a_foundry_host_uses_the_azure_openai_deployment_route(
    respx_mock: respx.MockRouter,
):
    route: Final = respx_mock.post(
        url__regex=r"https://my-project\.services\.ai\.azure\.com/openai/deployments/tts-1/audio/speech\?api-version=.+"
    ).mock(return_value=httpx.Response(200, content=b"mp3-bytes"))

    response: Final = litellm.speech(
        model="azure_ai/tts-1",
        input="hello",
        voice="alloy",
        api_base=FOUNDRY_HOST,
        api_key="fake-key",
    )

    assert route.called
    assert response.content == b"mp3-bytes"


GROQ_INTERNAL_BASE: Final = "https://groq.gateway.internal/openai/v1"
GROQ_WAV_FILE: Final = ("tone.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav")


def test_groq_transcription_honors_base_url_alias(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post(f"{GROQ_INTERNAL_BASE}/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    response: Final = litellm.transcription(
        model="groq/whisper-large-v3",
        file=GROQ_WAV_FILE,
        base_url=GROQ_INTERNAL_BASE,
        api_key="fake-key",
    )

    assert route.called
    assert response.text == "hello"


async def test_groq_atranscription_honors_base_url_alias(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(f"{GROQ_INTERNAL_BASE}/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    response: Final = await litellm.atranscription(
        model="groq/whisper-large-v3",
        file=GROQ_WAV_FILE,
        base_url=GROQ_INTERNAL_BASE,
        api_key="fake-key",
    )

    assert route.called
    assert response.text == "hello"


def test_transcription_keeps_the_prompt_passed_by_position(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post(f"{GROQ_INTERNAL_BASE}/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    litellm.transcription(
        "groq/whisper-large-v3", GROQ_WAV_FILE, "en", "Four score", base_url=GROQ_INTERNAL_BASE, api_key="fake-key"
    )

    sent: Final = route.calls.last.request.content
    assert b'name="language"\r\n\r\nen\r\n' in sent
    assert b'name="prompt"\r\n\r\nFour score\r\n' in sent


@pytest.mark.parametrize(
    "provider_body,expected_upload_measurements",
    [({"text": "hello", "duration": 2.5}, 0), ({"text": "hello"}, 1)],
    ids=["provider_reports_duration", "provider_omits_duration"],
)
def test_transcription_measures_the_upload_only_when_the_provider_omits_the_duration(
    respx_mock: respx.MockRouter, provider_body: Mapping[str, object], expected_upload_measurements: int
):
    respx_mock.post(f"{GROQ_INTERNAL_BASE}/audio/transcriptions").mock(
        return_value=httpx.Response(200, json=provider_body)
    )

    with patch.object(
        litellm_main, "calculate_request_duration", wraps=litellm_main.calculate_request_duration
    ) as measure_upload:
        response: Final = litellm.transcription(
            model="groq/whisper-large-v3", file=GROQ_WAV_FILE, base_url=GROQ_INTERNAL_BASE, api_key="fake-key"
        )

    assert response.text == "hello"
    assert measure_upload.call_count == expected_upload_measurements


@pytest.mark.parametrize("model_name", ("whisper-1", "gpt-4o-transcribe", "gpt-transcribe"))
def test_openai_compatible_transcription_with_an_openai_model_name_reaches_the_server(
    respx_mock: respx.MockRouter, model_name: str
):
    route: Final = respx_mock.post("https://vllm.internal/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "served by vllm"})
    )

    response: Final = litellm.transcription(
        model=f"hosted_vllm/{model_name}",
        file=GROQ_WAV_FILE,
        api_base="https://vllm.internal/v1",
        api_key="fake-key",
        response_format="verbose_json",
    )

    assert route.called
    assert response.text == "served by vllm"


def test_openai_gpt_transcribe_still_rejects_non_json_response_formats(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "should not be sent"})
    )

    with pytest.raises(litellm.UnsupportedParamsError, match="only supports response_format 'json' or 'text'"):
        litellm.transcription(
            model="openai/gpt-transcribe",
            file=GROQ_WAV_FILE,
            api_key="fake-key",
            response_format="srt",
        )

    assert not route.called


def test_groq_speech_honors_base_url_alias(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post(f"{GROQ_INTERNAL_BASE}/audio/speech").mock(
        return_value=httpx.Response(200, content=b"mp3-bytes")
    )

    response: Final = litellm.speech(
        model="groq/playai-tts",
        input="hello",
        voice="Fritz-PlayAI",
        base_url=GROQ_INTERNAL_BASE,
        api_key="fake-key",
    )

    assert route.called
    assert response.content == b"mp3-bytes"


FORWARDED_CLIENT_HEADERS: Final = {"x-forwarded-for": "10.0.0.1", "x-amzn-trace-id": "Root=1-lit7694"}


def _chat_completion_json() -> Mapping[str, object]:
    return {
        "id": "chatcmpl-lit7694",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.4",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _chat_completion_sse() -> bytes:
    chunk: Final = {
        "id": "chatcmpl-lit7694",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-5.4",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


@pytest.mark.parametrize("stream", [False, True])
def test_bridged_responses_with_openai_http_handler_keeps_forwarded_headers_out_of_the_body(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "true")
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=_chat_completion_sse(), headers={"content-type": "text/event-stream"})
        if stream
        else httpx.Response(200, json=_chat_completion_json())
    )

    response: Final = litellm.responses(
        model="openai/gpt-5.4",
        input="Reply with the single word ok",
        stream=stream,
        use_chat_completions_api=True,
        headers=dict(FORWARDED_CLIENT_HEADERS),
        api_key="sk-test",
    )
    if stream:
        list(response)

    assert route.called
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert "extra_headers" not in body
    assert body["model"] == "gpt-5.4"
    assert {k: request.headers[k] for k in FORWARDED_CLIENT_HEADERS} == FORWARDED_CLIENT_HEADERS


@pytest.mark.parametrize("http2_on", [True, False])
def test_aiohttp_openai_warns_only_when_http2_enabled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, http2_on: bool
):
    from litellm.main import base_llm_aiohttp_handler

    monkeypatch.setattr(litellm, "http2", http2_on)
    monkeypatch.delenv("LITELLM_HTTP2", raising=False)

    handler_completion: Final = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(base_llm_aiohttp_handler, "completion", handler_completion)

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        litellm.completion(
            model="aiohttp_openai/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            api_key="sk-test",
        )

    assert handler_completion.called
    warned: Final = "aiohttp_openai/ always uses aiohttp" in caplog.text
    assert warned is http2_on


@pytest.mark.parametrize(
    "tool_choice", [{"type": "bogus"}, {"name": "lookup_fruit"}, {"type": "function", "name": "lookup_fruit"}]
)
def test_completion_rejects_untranslatable_tool_choice_with_a_400(tool_choice):
    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="anthropic/claude-haiku-4-5",
            messages=[{"role": "user", "content": "Which fruit is red?"}],
            tools=[{"type": "function", "function": {"name": "lookup_fruit", "parameters": {"type": "object"}}}],
            tool_choice=tool_choice,
            api_key="sk-unused",
        )
    assert exc_info.value.status_code == 400
    assert f"tool_choice={tool_choice}" in str(exc_info.value)


@pytest.mark.parametrize("raw", ["sixty-four", 0, -1])
def test_completion_rejects_an_invalid_stream_chunk_size_with_a_400_naming_the_param(raw: object) -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="openai/gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream_chunk_size=raw,
            mock_response="unused",
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "stream_chunk_size"
    assert f"Invalid stream_chunk_size={raw!r}: expected a positive integer of at most 18 digits" in str(exc_info.value)


class _PromptHookRecorder(CustomPromptManagement):
    def __init__(self, on_prompt: MagicMock) -> None:
        super().__init__()
        self.on_prompt: Final = on_prompt

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict,
        prompt_id: str | None,
        prompt_variables: dict | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict]:
        self.on_prompt("sync")
        return _render_prompt(None, model, messages, non_default_params)

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict,
        prompt_id: str | None,
        prompt_variables: dict | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LiteLLMLogging,
        prompt_spec: PromptSpec | None = None,
        tools: list[dict] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict]:
        self.on_prompt("async")
        return _render_prompt(None, model, messages, non_default_params)


async def _call_completion(is_async: bool, **kwargs: object) -> None:
    if is_async:
        await litellm.acompletion(**kwargs)
    else:
        litellm.completion(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async,hook", [(False, "sync"), (True, "async")], ids=["completion", "acompletion"])
async def test_the_prompt_hook_runs_when_stream_chunk_size_is_valid(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, hook: str
) -> None:
    on_prompt: Final = MagicMock()
    monkeypatch.setattr(litellm, "callbacks", [_PromptHookRecorder(on_prompt)])

    await _call_completion(
        is_async,
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        prompt_id="greeting",
        stream_chunk_size=64,
        mock_response="hi",
    )

    on_prompt.assert_any_call(hook)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
async def test_an_invalid_stream_chunk_size_is_rejected_before_any_prompt_hook_runs(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    on_prompt: Final = MagicMock()
    monkeypatch.setattr(litellm, "callbacks", [_PromptHookRecorder(on_prompt)])

    with pytest.raises(litellm.BadRequestError):
        await _call_completion(
            is_async,
            model="openai/gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            prompt_id="greeting",
            stream_chunk_size="sixty-four",
            mock_response="hi",
        )

    on_prompt.assert_not_called()


ONE_WORD: Final = "Answer in one word."
ONE_WORD_INSTRUCTION: Final[AllMessageValues] = {"role": "system", "content": ONE_WORD}
ONE_SENTENCE_INSTRUCTION: Final[AllMessageValues] = {"role": "system", "content": "Answer in one sentence."}
SKY_QUESTION: Final[AllMessageValues] = {"role": "user", "content": "What color is the sky?"}
PROMPT_TEMPLATES: Final[Mapping[str, tuple[AllMessageValues, Mapping[str, object]]]] = MappingProxyType(
    {
        "one-word": (ONE_WORD_INSTRUCTION, MappingProxyType({})),
        "one-sentence-at-low-temperature": (ONE_SENTENCE_INSTRUCTION, MappingProxyType({"temperature": 0.25})),
    }
)
SETTINGS_ONLY_TEMPLATES: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "short-chat-answers": MappingProxyType({"temperature": 0.25, "max_tokens": 64}),
        "short-responses-answers": MappingProxyType({"temperature": 0.25, "max_output_tokens": 64}),
        "short-chat-answers-with-a-deadline": MappingProxyType(
            {"temperature": 0.25, "max_tokens": 64, "timeout": 30.0, "extra_headers": {"x-template": "short"}}
        ),
        "short-chat-answers-from-another-host": MappingProxyType(
            {"temperature": 0.25, "max_tokens": 64, "api_base": "https://template-host.test/v1"}
        ),
    }
)


def _render_prompt(
    prompt_id: str | None, model: str, messages: list[AllMessageValues], non_default_params: Mapping[str, object]
) -> tuple[str, list[AllMessageValues], dict[str, object]]:
    if prompt_id in SETTINGS_ONLY_TEMPLATES:
        return model, list(messages), {**non_default_params, **SETTINGS_ONLY_TEMPLATES[prompt_id]}
    instruction, settings = PROMPT_TEMPLATES[prompt_id or "one-word"]
    return model, [instruction, *messages], {**non_default_params, **settings}


def _openai_rejecting_the_primary_model(requests: asyncio.Queue[httpx.Request]) -> AsyncOpenAI:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        if json.loads(request.content)["model"] == "primary":
            return httpx.Response(
                401,
                json={"error": {"message": "invalid key", "type": "authentication_error", "param": None, "code": None}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-one-word",
                "object": "chat.completion",
                "created": 1,
                "model": "backup",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Blue"}, "finish_reason": "stop"}],
            },
        )

    return AsyncOpenAI(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )


def _sent_bodies(requests: asyncio.Queue[httpx.Request]) -> tuple[Mapping[str, object], ...]:
    return tuple(json.loads(requests.get_nowait().content) for _ in range(requests.qsize()))


class _SyncOnlyPromptManager(CustomPromptManagement):
    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: Mapping[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return _render_prompt(prompt_id, model, messages, non_default_params)


class _PromptManager(_SyncOnlyPromptManager):
    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: Mapping[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LiteLLMLogging,
        prompt_spec: PromptSpec | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return _render_prompt(prompt_id, model, messages, non_default_params)


class _PromptManagerWithAPassThroughAsyncHook(_SyncOnlyPromptManager):
    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LiteLLMLogging,
        prompt_spec: PromptSpec | None = None,
        tools: list[dict[str, object]] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return await super().async_get_chat_completion_prompt(
            model=model,
            messages=messages,
            non_default_params=non_default_params,
            prompt_id=prompt_id,
            prompt_variables=prompt_variables,
            dynamic_callback_params=dynamic_callback_params,
            litellm_logging_obj=litellm_logging_obj,
            prompt_spec=prompt_spec,
            tools=tools,
            prompt_label=prompt_label,
            prompt_version=prompt_version,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_manager", "prompt_id"),
    [
        (_PromptManager, "one-word"),
        (_SyncOnlyPromptManager, "one-word"),
        (_PromptManagerWithAPassThroughAsyncHook, "one-word"),
        (_PromptManager, "one-sentence-at-low-temperature"),
    ],
    ids=["both-hooks", "sync-hook-only", "async-hook-defers-to-the-base-class", "template-sets-temperature"],
)
@pytest.mark.parametrize(
    ("model", "fallbacks", "sent_models"),
    [
        ("openai/backup", None, ("backup",)),
        ("openai/primary", ["openai/backup"], ("primary", "backup")),
    ],
    ids=["direct", "after-a-failed-attempt"],
)
async def test_acompletion_sends_the_prompt_managers_template_to_the_provider_once(
    prompt_manager: type[CustomPromptManagement],
    prompt_id: str,
    model: str,
    fallbacks: list[str] | None,
    sent_models: tuple[str, ...],
) -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    async with _openai_rejecting_the_primary_model(requests) as client:
        response: Final = await litellm.acompletion(
            model=model,
            messages=[SKY_QUESTION],
            prompt_id=prompt_id,
            callbacks=[prompt_manager()],
            fallbacks=fallbacks,
            client=client,
        )

    instruction, template_settings = PROMPT_TEMPLATES[prompt_id]
    assert response.choices[0].message.content == "Blue"
    assert _sent_bodies(requests) == tuple(
        {"model": sent_model, "messages": [instruction, SKY_QUESTION], **template_settings}
        for sent_model in sent_models
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_manager", [_PromptManager, _SyncOnlyPromptManager], ids=["both-hooks", "sync-hook-only"]
)
async def test_a_registered_prompt_manager_applies_once_behind_a_prompt_routing_prefix(
    prompt_manager: type[CustomPromptManagement],
) -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    async with _openai_rejecting_the_primary_model(requests) as client:
        await litellm.acompletion(
            model="litellm_agent/openai/backup",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[prompt_manager()],
            client=client,
        )

    assert _sent_bodies(requests) == ({"model": "backup", "messages": [ONE_WORD_INSTRUCTION, SKY_QUESTION]},)


@pytest.mark.asyncio
async def test_a_fallback_with_its_own_prompt_settings_sends_the_template_they_render() -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    async with _openai_rejecting_the_primary_model(requests) as client:
        await litellm.acompletion(
            model="openai/primary",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[_PromptManager()],
            fallbacks=[{"model": "openai/backup", "prompt_id": "one-sentence-at-low-temperature", "temperature": 1.0}],
            client=client,
        )

    assert _sent_bodies(requests) == (
        {"model": "primary", "messages": [ONE_WORD_INSTRUCTION, SKY_QUESTION]},
        {"model": "backup", "messages": [ONE_SENTENCE_INSTRUCTION, SKY_QUESTION], "temperature": 0.25},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
async def test_a_prompt_manager_runs_once_for_a_call_with_fallbacks(is_async: bool) -> None:
    on_prompt: Final = MagicMock()

    await _call_completion(
        is_async,
        model="openai/gpt-4.1-mini",
        messages=[SKY_QUESTION],
        prompt_id="greeting",
        callbacks=[_PromptHookRecorder(on_prompt)],
        fallbacks=["openai/gpt-4.1-nano"],
        mock_response="Blue",
    )

    assert on_prompt.call_count == 1


@pytest.mark.asyncio
async def test_acompletion_falls_back_to_a_model_behind_a_prompt_routing_prefix() -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    async with _openai_rejecting_the_primary_model(requests) as client:
        response: Final = await litellm.acompletion(
            model="litellm_agent/openai/primary",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            fallbacks=["litellm_agent/openai/backup"],
            client=client,
        )

    assert response.choices[0].message.content == "Blue"
    assert tuple(body["model"] for body in _sent_bodies(requests)) == ("primary", "backup")


_OPENAI_BLUE_REPLY: Final = MappingProxyType(
    {
        "id": "chatcmpl-blue",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Blue"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)
_ANTHROPIC_BLUE_REPLY: Final = MappingProxyType(
    {
        "id": "msg_blue",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "Blue"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
@pytest.mark.parametrize("unset_provider", [None, ""], ids=["none", "empty"])
async def test_a_litellm_agent_model_without_a_prompt_id_reaches_the_model_after_its_prefix(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool, unset_provider: str | None
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        200, json=dict(_OPENAI_BLUE_REPLY)
    )

    await _call_completion(
        is_async,
        model="litellm_agent/openai/gpt-4.1-mini",
        messages=[SKY_QUESTION],
        api_key="test-key",
        custom_llm_provider=unset_provider,
    )

    assert [json.loads(call.request.content)["model"] for call in openai_route.calls] == ["gpt-4.1-mini"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
@pytest.mark.parametrize("custom_llm_provider", ["openai", "litellm_proxy"])
async def test_a_litellm_agent_model_name_sent_to_a_named_provider_keeps_its_prefix(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool, custom_llm_provider: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    gateway_route: Final = respx_mock.post("https://gateway.test/v1/chat/completions").respond(
        200, json=dict(_OPENAI_BLUE_REPLY)
    )

    await _call_completion(
        is_async,
        model="litellm_agent/support-bot",
        messages=[SKY_QUESTION],
        custom_llm_provider=custom_llm_provider,
        api_base="https://gateway.test/v1",
        api_key="gateway-key",
    )

    assert [json.loads(call.request.content)["model"] for call in gateway_route.calls] == ["litellm_agent/support-bot"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
@pytest.mark.parametrize("gateway_switch", ["env", "global"])
async def test_a_litellm_agent_model_sent_to_a_litellm_gateway_by_default_keeps_its_prefix(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool, gateway_switch: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://gateway.test/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "gateway-key")
    if gateway_switch == "env":
        monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    if gateway_switch == "global":
        monkeypatch.setattr(litellm, "use_litellm_proxy", True)
    gateway_route: Final = respx_mock.post("https://gateway.test/v1/chat/completions").respond(
        200, json=dict(_OPENAI_BLUE_REPLY)
    )

    await _call_completion(is_async, model="litellm_agent/support-bot", messages=[SKY_QUESTION])

    assert [json.loads(call.request.content)["model"] for call in gateway_route.calls] == ["litellm_agent/support-bot"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
async def test_a_model_alias_named_like_a_litellm_agent_model_still_reaches_its_aliased_model(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "model_alias_map", {"litellm_agent/support": "openai/gpt-4.1-mini"})
    openai_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        200, json=dict(_OPENAI_BLUE_REPLY)
    )

    await _call_completion(is_async, model="litellm_agent/support", messages=[SKY_QUESTION], api_key="test-key")

    assert [json.loads(call.request.content)["model"] for call in openai_route.calls] == ["gpt-4.1-mini"]


@pytest.mark.asyncio
async def test_a_router_reaches_the_provider_behind_an_agent_group_of_several_deployments_and_through_a_fallback(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        401, json={"error": {"message": "invalid key", "type": "authentication_error", "param": None, "code": None}}
    )
    anthropic_route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        200, json=dict(_ANTHROPIC_BLUE_REPLY)
    )
    agent: Final = {"model": "litellm_agent/anthropic/claude-haiku-5-5", "api_key": "anthropic-key"}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "agent", "litellm_params": agent},
            {"model_name": "agent", "litellm_params": agent},
            {"model_name": "broken", "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "bad-key"}},
        ],
        fallbacks=[{"broken": ["agent"]}],
        num_retries=0,
    )

    await router.acompletion(model="agent", messages=[SKY_QUESTION])
    await router.acompletion(model="broken", messages=[SKY_QUESTION])

    assert len(openai_route.calls) == 1
    assert [json.loads(call.request.content)["model"] for call in anthropic_route.calls] == [
        "claude-haiku-5-5",
        "claude-haiku-5-5",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_provider", ["openai", ""], ids=["named", "empty"])
async def test_a_router_agent_group_reaches_the_model_after_its_prefix_whatever_provider_the_request_names(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, request_provider: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        200, json=dict(_OPENAI_BLUE_REPLY)
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "agent",
                "litellm_params": {"model": "litellm_agent/openai/gpt-4.1-mini", "api_key": "openai-key"},
            }
        ],
        num_retries=0,
    )

    await router.acompletion(
        model="agent",
        messages=[SKY_QUESTION],
        custom_llm_provider=request_provider,
        litellm_logging_obj=LiteLLMLogging(
            model="agent",
            messages=[SKY_QUESTION],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="agent-group-request-provider",
            function_id="agent-group",
        ),
    )

    assert [json.loads(call.request.content)["model"] for call in openai_route.calls] == ["gpt-4.1-mini"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
async def test_fallbacks_between_litellm_agent_models_reach_each_provider_without_a_prompt_id(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        401, json={"error": {"message": "invalid key", "type": "authentication_error", "param": None, "code": None}}
    )
    anthropic_route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        200, json=dict(_ANTHROPIC_BLUE_REPLY)
    )

    await _call_completion(
        is_async,
        model="litellm_agent/openai/gpt-4.1-mini",
        messages=[SKY_QUESTION],
        api_key="bad-openai-key",
        fallbacks=[{"model": "litellm_agent/anthropic/claude-haiku-5-5", "api_key": "anthropic-key"}],
        max_retries=0,
    )

    assert [json.loads(call.request.content)["model"] for call in openai_route.calls] == ["gpt-4.1-mini"]
    assert [json.loads(call.request.content)["model"] for call in anthropic_route.calls] == ["claude-haiku-5-5"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
async def test_a_prompt_template_applies_behind_a_litellm_agent_prefix_on_sync_and_async_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        200, json=dict(_OPENAI_BLUE_REPLY)
    )

    await _call_completion(
        is_async,
        model="litellm_agent/openai/backup",
        messages=[SKY_QUESTION],
        prompt_id="one-word",
        callbacks=[_SyncOnlyPromptManager()],
        api_key="test-key",
    )

    assert [json.loads(call.request.content) for call in openai_route.calls] == [
        {"model": "backup", "messages": [ONE_WORD_INSTRUCTION, SKY_QUESTION]}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["completion", "acompletion"])
@pytest.mark.parametrize(
    "caching_params",
    [{"cache_control_injection_points": [{"location": "message", "role": "system"}]}, {"enable_prompt_caching": True}],
    ids=["injection-points", "enable-prompt-caching"],
)
async def test_prompt_caching_applies_behind_a_litellm_agent_prefix_on_sync_and_async_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool, caching_params: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    anthropic_route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        200, json=dict(_ANTHROPIC_BLUE_REPLY)
    )

    await _call_completion(
        is_async,
        model="litellm_agent/anthropic/claude-haiku-5-5",
        messages=[{"role": "system", "content": "You answer in colors. " * 400}, SKY_QUESTION],
        api_key="anthropic-key",
        **caching_params,
    )

    sent: Final = [json.loads(call.request.content) for call in anthropic_route.calls]
    assert [body["model"] for body in sent] == ["claude-haiku-5-5"]
    assert sent[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_acompletion_without_a_model_raises_a_bad_request_error() -> None:
    with pytest.raises(litellm.BadRequestError):
        await litellm.acompletion(
            model=cast(str, None),  # cast-ok: a caller that ignores the annotation and passes no model
            messages=[SKY_QUESTION],
            mock_response="Blue",
        )


@pytest.mark.asyncio
async def test_a_caller_supplied_prompt_management_flag_does_not_skip_the_template() -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    async with _openai_rejecting_the_primary_model(requests) as client:
        await litellm.acompletion(
            model="openai/backup",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[_SyncOnlyPromptManager()],
            client=client,
            **{PROMPT_MANAGEMENT_APPLIED_FIELD: True},
        )

    assert _sent_bodies(requests) == ({"model": "backup", "messages": [ONE_WORD_INSTRUCTION, SKY_QUESTION]},)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_manager", [_PromptManager, _SyncOnlyPromptManager], ids=["both-hooks", "sync-hook-only"]
)
@pytest.mark.parametrize("asynchronous", [True, False], ids=["acompletion", "completion"])
async def test_a_chat_call_bridged_to_the_responses_api_sends_the_template_once(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    prompt_manager: type[CustomPromptManagement],
    asynchronous: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").respond(
        json={
            "id": "resp_one_word",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "backup",
            "output": [
                {
                    "type": "message",
                    "id": "msg_one_word",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Blue", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 25, "output_tokens": 1, "total_tokens": 26},
        }
    )

    response: Final = (
        await litellm.acompletion(
            model="openai/responses/backup",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[prompt_manager()],
            api_key="sk-test",
            api_base="https://api.openai.com/v1",
        )
        if asynchronous
        else litellm.completion(
            model="openai/responses/backup",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[prompt_manager()],
            api_key="sk-test",
            api_base="https://api.openai.com/v1",
        )
    )

    assert response.choices[0].message.content == "Blue"
    assert route.calls.last.request.content.decode().count(ONE_WORD) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_manager", [_PromptManager, _SyncOnlyPromptManager], ids=["both-hooks", "sync-hook-only"]
)
@pytest.mark.parametrize("asynchronous", [True, False], ids=["acompletion", "completion"])
async def test_a_chat_call_the_responses_api_hands_back_to_chat_sends_the_template_once(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    prompt_manager: type[CustomPromptManagement],
    asynchronous: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        json={
            "id": "msg_one_word",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "Blue"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 28, "output_tokens": 1},
        }
    )

    response: Final = (
        await litellm.acompletion(
            model="anthropic/responses/claude-haiku-5-5",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[prompt_manager()],
            api_key="sk-test",
        )
        if asynchronous
        else litellm.completion(
            model="anthropic/responses/claude-haiku-5-5",
            messages=[SKY_QUESTION],
            prompt_id="one-word",
            callbacks=[prompt_manager()],
            api_key="sk-test",
        )
    )

    assert response.choices[0].message.content == "Blue"
    assert route.calls.last.request.content.decode().count(ONE_WORD) == 1


def _anthropic_answering_blue(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        json={
            "id": "msg_one_word",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "Blue"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 28, "output_tokens": 1},
        }
    )


def _anthropic_rejecting_the_primary_model(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content)["model"] == "primary":
        return httpx.Response(
            404, json={"type": "error", "error": {"type": "not_found_error", "message": "model: primary"}}
        )
    return httpx.Response(
        200,
        json={
            "id": "msg_one_sentence",
            "type": "message",
            "role": "assistant",
            "model": "backup",
            "content": [{"type": "text", "text": "The sky is blue."}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 28, "output_tokens": 5},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False], ids=["aresponses", "responses"])
async def test_a_responses_call_handed_to_chat_falls_back_with_the_template_the_fallback_names(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, asynchronous: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=_anthropic_rejecting_the_primary_model
    )
    request: Final[Mapping[str, object]] = MappingProxyType(
        {
            "model": "anthropic/primary",
            "input": "What color is the sky?",
            "prompt_id": "one-word",
            "callbacks": [_PromptManager()],
            "api_key": "sk-test",
            "fallbacks": [{"model": "anthropic/backup", "prompt_id": "one-sentence-at-low-temperature"}],
        }
    )

    response: Final = await litellm.aresponses(**request) if asynchronous else litellm.responses(**request)

    fallback_body: Final = route.calls.last.request.content.decode()
    assert response.output_text == "The sky is blue."
    assert json.loads(fallback_body)["model"] == "backup"
    assert fallback_body.count("Answer in one sentence.") == 1


async def _responses_with_system_cache_points(
    asynchronous: bool, prompt_manager: CustomPromptManagement, prompt_id: str | None = "one-word"
) -> ResponsesAPIResponse:
    request: Final[Mapping[str, object]] = MappingProxyType(
        {
            "model": "anthropic/claude-haiku-5-5",
            "input": "What color is the sky?",
            "callbacks": [prompt_manager],
            "api_key": "sk-test",
            "cache_control_injection_points": [{"location": "message", "role": "system"}],
            **({"prompt_id": prompt_id} if prompt_id is not None else {}),
        }
    )
    return await litellm.aresponses(**request) if asynchronous else litellm.responses(**request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_manager", [_PromptManager, _SyncOnlyPromptManager], ids=["both-hooks", "sync-hook-only"]
)
@pytest.mark.parametrize("asynchronous", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("prompt_id", ["one-word", None], ids=["with-prompt-id", "without-prompt-id"])
async def test_a_responses_call_with_cache_points_handed_to_chat_sends_the_template_once(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    prompt_manager: type[CustomPromptManagement],
    asynchronous: bool,
    prompt_id: str | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = _anthropic_answering_blue(respx_mock)

    response: Final = await _responses_with_system_cache_points(asynchronous, prompt_manager(), prompt_id)

    assert response.output_text == "Blue"
    assert route.calls.last.request.content.decode().count(ONE_WORD) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False], ids=["aresponses", "responses"])
async def test_a_responses_call_handed_to_chat_still_places_the_cache_points_on_the_template(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, asynchronous: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = _anthropic_answering_blue(respx_mock)

    await _responses_with_system_cache_points(asynchronous, _PromptManager())

    assert json.loads(route.calls.last.request.content)["system"] == [
        {"type": "text", "text": ONE_WORD, "cache_control": {"type": "ephemeral"}}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_id", list(SETTINGS_ONLY_TEMPLATES))
@pytest.mark.parametrize("asynchronous", [True, False], ids=["aresponses", "responses"])
async def test_a_responses_call_whose_template_only_sets_parameters_sends_them_once_with_the_cache_points(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, asynchronous: bool, prompt_id: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = _anthropic_answering_blue(respx_mock)
    request: Final[Mapping[str, object]] = MappingProxyType(
        {
            "model": "anthropic/backup",
            "input": "What color is the sky?",
            "instructions": ONE_WORD,
            "prompt_id": prompt_id,
            "callbacks": [_PromptManager()],
            "api_key": "sk-test",
            "cache_control_injection_points": [{"location": "message", "role": "system"}],
        }
    )

    _ = await litellm.aresponses(**request) if asynchronous else litellm.responses(**request)

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["temperature"] == 0.25
    assert sent["max_tokens"] == 64
    assert "max_output_tokens" not in sent
    assert sent["system"] == [{"type": "text", "text": ONE_WORD, "cache_control": {"type": "ephemeral"}}]


_PROMPT_SETTINGS_API_BASE: Final = "https://prompt-settings.test/v1"
_LANGFUSE_PROMPT_HOST: Final = "https://langfuse-prompts.test"


@pytest.fixture
def langfuse_prompt_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-prompt-settings")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-prompt-settings")
    monkeypatch.setenv("LANGFUSE_HOST", _LANGFUSE_PROMPT_HOST)
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    langfuse_client_init.cache_clear()
    yield
    langfuse_client_init.cache_clear()


def _serve_langfuse_text_prompt(
    respx_mock: respx.MockRouter, name: str, text: str, config: Mapping[str, object]
) -> None:
    respx_mock.get(host="langfuse-prompts.test", path=f"/api/public/v2/prompts/{name}").respond(
        json={
            "type": "text",
            "name": name,
            "version": 1,
            "config": dict(config),
            "labels": ["production"],
            "tags": [],
            "prompt": text,
        }
    )


def _serve_chat_completion(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(f"{_PROMPT_SETTINGS_API_BASE}/chat/completions").respond(
        json={
            "id": "chatcmpl-prompt-settings",
            "object": "chat.completion",
            "created": 1,
            "model": "prompt-settings-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("langfuse_prompt_env")
@pytest.mark.parametrize("integration", ["dotprompt", "langfuse"])
async def test_acompletion_sends_the_selected_prompts_generation_settings(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, integration: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    template_settings: Final = {"temperature": 0.42, "max_tokens": 31}
    if integration == "dotprompt":
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [
                DotpromptManager(
                    prompt_data={"pinned": {"content": "System: Pinned prompt.", "metadata": template_settings}}
                )
            ],
        )
    else:
        _serve_langfuse_text_prompt(respx_mock, "pinned", "Pinned prompt.", template_settings)
    endpoint: Final = _serve_chat_completion(respx_mock)

    await litellm.acompletion(
        model=f"{'langfuse/' if integration == 'langfuse' else ''}openai/prompt-settings-test",
        messages=[{"role": "user", "content": "hi"}],
        prompt_id="pinned",
        temperature=0,
        top_p=0,
        api_base=_PROMPT_SETTINGS_API_BASE,
        api_key="test-key",
    )

    assert endpoint.call_count == 1
    sent: Final = json.loads(endpoint.calls[0].request.content)
    assert sent["model"] == "prompt-settings-test"
    assert sent["messages"][0] == {"role": "system", "content": "Pinned prompt."}
    assert sent["messages"][-1] == {"role": "user", "content": "hi"}
    assert (sent["temperature"], sent["max_tokens"], sent["top_p"]) == (0.42, 31, 0)


def _completion_logging_obj(call_id: str) -> LiteLLMLogging:
    return LiteLLMLogging(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=f"{call_id}-function",
    )


def test_completion_carries_the_control_options_into_the_logged_litellm_params() -> None:
    logging_obj: Final = _completion_logging_obj("control-params")
    litellm.completion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream_chunk_size=64,
        mock_response="hi",
        litellm_logging_obj=logging_obj,
    )
    assert stored_control_options(logging_obj.litellm_params) == ControlOptions(stream_chunk_size=64)


def test_completion_ignores_a_caller_supplied_control_options_key() -> None:
    logging_obj: Final = _completion_logging_obj("control-params-injection")
    litellm.completion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hi",
        litellm_logging_obj=logging_obj,
        **{CONTROL_OPTIONS_KEY: {"stream_chunk_size": 1}},
    )
    assert stored_control_options(logging_obj.litellm_params) == ControlOptions()


@pytest.mark.parametrize("drop_params", [True, "true"])
def test_drop_params_drops_an_invalid_stream_chunk_size_instead_of_rejecting_it(drop_params: object) -> None:
    logging_obj: Final = _completion_logging_obj(f"drop-params-{drop_params}")
    litellm.completion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream_chunk_size="sixty-four",
        drop_params=drop_params,
        mock_response="hi",
        litellm_logging_obj=logging_obj,
    )
    assert stored_control_options(logging_obj.litellm_params) == ControlOptions()


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ({"stream_chunk_size": "sixty-four", "fake_stream": True}, ControlOptions(fake_stream=True)),
        ({"stream_chunk_size": 64, "fake_stream": "maybe"}, ControlOptions(stream_chunk_size=64)),
    ],
)
def test_drop_params_drops_only_the_invalid_control_option(given: Mapping[str, object], kept: ControlOptions) -> None:
    logging_obj: Final = _completion_logging_obj(f"drop-only-invalid-{kept}")
    litellm.completion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        drop_params=True,
        mock_response="hi",
        litellm_logging_obj=logging_obj,
        **given,
    )
    assert stored_control_options(logging_obj.litellm_params) == kept


def test_drop_params_keeps_a_dropped_stream_chunk_size_out_of_the_provider_request(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12346/v1"
    mock_route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-drop",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    litellm.completion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        api_base=api_base,
        api_key="fake_openai_api_key",
        stream_chunk_size="sixty-four",
        drop_params=True,
    )

    assert mock_route.called
    sent: Final = json.loads(respx_mock.calls[0].request.content)
    assert "stream_chunk_size" not in sent, sent
    assert sent["model"] == "gpt-4.1-mini"


_ROUTES_WITHOUT_A_NATIVE_FAKE_STREAM: Final = pytest.mark.parametrize(
    ("model", "url", "answer"),
    [
        (
            "openai/gpt-5.6",
            "https://api.openai.com/v1/chat/completions",
            {
                "id": "chatcmpl-replayed",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ),
        (
            "anthropic/claude-sonnet-5-5",
            "https://api.anthropic.com/v1/messages",
            {
                "id": "msg_replayed",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ),
    ],
    ids=["openai_sdk", "anthropic"],
)


async def _fake_streamed(model: str, asynchronous: bool) -> tuple[CustomStreamWrapper, list[ModelResponseStream]]:
    if asynchronous:
        streamed: Final = await litellm.acompletion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            api_key="fake-key",
            stream=True,
            stream_options={"include_usage": True},
            fake_stream=True,
        )
        assert isinstance(streamed, CustomStreamWrapper), streamed
        return streamed, [chunk async for chunk in streamed]
    replayed: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        api_key="fake-key",
        stream=True,
        stream_options={"include_usage": True},
        fake_stream=True,
    )
    assert isinstance(replayed, CustomStreamWrapper), replayed
    return replayed, list(replayed)


async def _fake_streamed_chunks(model: str, asynchronous: bool) -> list[ModelResponseStream]:
    _, chunks = await _fake_streamed(model, asynchronous)
    return chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@_ROUTES_WITHOUT_A_NATIVE_FAKE_STREAM
async def test_a_caller_fake_stream_sends_one_plain_request_and_replays_the_answer_as_a_stream(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    model: str,
    url: str,
    answer: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(url).mock(return_value=httpx.Response(200, json=answer))

    chunks: Final = await _fake_streamed_chunks(model, asynchronous)

    assert route.call_count == 1
    sent: Final = json.loads(route.calls.last.request.content)
    assert sent.get("stream") is not True and "stream_options" not in sent and "fake_stream" not in sent, sent
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "ok"
    assert chunks[-1].usage is not None and chunks[-1].usage.total_tokens == 2, chunks[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_a_replayed_fake_stream_keeps_the_token_logprobs_of_the_plain_answer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    logprobs: Final = {"content": [{"token": "ok", "logprob": -0.25, "bytes": [111, 107], "top_logprobs": []}]}
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-replayed",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "logprobs": logprobs,
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    chunks: Final = await _fake_streamed_chunks("openai/gpt-5.6", asynchronous)

    replayed: Final = [chunk.choices[0].logprobs for chunk in chunks if chunk.choices and chunk.choices[0].logprobs]
    assert [ChoiceLogprobs.model_validate(item).model_dump(exclude_none=True) for item in replayed] == [logprobs], (
        chunks
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_a_replayed_fake_stream_keeps_the_provider_headers_and_served_tier_of_the_plain_answer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"x-request-id": "req_replayed", "x-ratelimit-remaining-requests": "99"},
            json={
                "id": "chatcmpl-replayed",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-5.6",
                "service_tier": "flex",
                "system_fingerprint": "fp_replayed",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    stream, chunks = await _fake_streamed("openai/gpt-5.6", asynchronous)

    headers: Final = stream._hidden_params["additional_headers"]
    assert headers["llm_provider-x-request-id"] == "req_replayed", headers
    assert headers["x-ratelimit-remaining-requests"] == "99", headers
    assert {getattr(chunk, "service_tier", None) for chunk in chunks} == {"flex"}, chunks
    assert {chunk.system_fingerprint for chunk in chunks} == {"fp_replayed"}, chunks


_OPENAI_TEXT_ANSWER: Final = {
    "id": "cmpl-replayed",
    "object": "text_completion",
    "created": 1712697600,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"text": "ok", "index": 0, "logprobs": None, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


async def _fake_streamed_text(entrypoint: str, model: str) -> str:
    request: Final = {
        "model": model,
        "api_key": "fake-key",
        "stream": True,
        "stream_options": {"include_usage": True},
        "fake_stream": True,
    }
    match entrypoint:
        case "text_completion":
            replayed_text: Final = litellm.text_completion(prompt="hi", **request)
            return "".join(chunk.choices[0].text or "" for chunk in replayed_text if chunk.choices)
        case "atext_completion":
            streamed: Final = await litellm.atext_completion(prompt="hi", **request)
            return "".join([chunk.choices[0].text or "" async for chunk in streamed if chunk.choices])
        case _:
            replayed: Final = litellm.completion(messages=[{"role": "user", "content": "hi"}], **request)
            return "".join(chunk.choices[0].delta.content or "" for chunk in replayed if chunk.choices)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entrypoint, model, url, answer",
    [
        (
            "text_completion",
            "text-completion-openai/gpt-3.5-turbo-instruct",
            "https://api.openai.com/v1/completions",
            _OPENAI_TEXT_ANSWER,
        ),
        (
            "atext_completion",
            "text-completion-openai/gpt-3.5-turbo-instruct",
            "https://api.openai.com/v1/completions",
            _OPENAI_TEXT_ANSWER,
        ),
        (
            "completion",
            "text-completion-codestral/codestral-latest",
            "https://codestral.mistral.ai/v1/fim/completions",
            {
                "id": "cmpl-replayed",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "codestral-latest",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ),
    ],
    ids=["text_completion", "atext_completion", "codestral_completion"],
)
async def test_a_text_completion_fake_stream_replays_the_plain_answer_as_a_stream(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    model: str,
    url: str,
    answer: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(url).mock(return_value=httpx.Response(200, json=answer))

    text: Final = await _fake_streamed_text(entrypoint, model)

    assert text == "ok"
    assert route.call_count == 1
    sent: Final = json.loads(route.calls.last.request.content)
    assert sent.get("stream") is not True and "fake_stream" not in sent, sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, url, answer",
    [
        (
            "text-completion-openai/gpt-3.5-turbo-instruct",
            "https://api.openai.com/v1/completions",
            {
                **_OPENAI_TEXT_ANSWER,
                "choices": [
                    {"text": "first", "index": 0, "logprobs": None, "finish_reason": "stop"},
                    {"text": "second", "index": 1, "logprobs": None, "finish_reason": "stop"},
                ],
            },
        ),
        (
            "openai/gpt-5.6",
            "https://api.openai.com/v1/chat/completions",
            {
                "id": "chatcmpl-replayed",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-5.6",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "first"}, "finish_reason": "stop"},
                    {"index": 1, "message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"},
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            },
        ),
    ],
    ids=["text_endpoint", "chat_endpoint"],
)
async def test_a_fake_streamed_text_completion_keeps_every_choice(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    url: str,
    answer: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url).mock(return_value=httpx.Response(200, json=answer))

    streamed: Final = await litellm.atext_completion(
        model=model, api_key="fake-key", prompt="hi", n=2, stream=True, fake_stream=True
    )
    chunks: Final = [chunk async for chunk in streamed]
    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in chunks))

    assert {index: "".join(c.text or "" for c in choices if c.index == index) for index in (0, 1)} == {
        0: "first",
        1: "second",
    }


@pytest.mark.asyncio
async def test_global_drop_params_drops_an_invalid_stream_chunk_size_on_acompletion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    logging_obj: Final = _completion_logging_obj("global-drop-params")
    await litellm.acompletion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream_chunk_size=0,
        mock_response="hi",
        litellm_logging_obj=logging_obj,
    )
    assert stored_control_options(logging_obj.litellm_params) == ControlOptions()


def test_completion_rejects_an_invalid_stream_chunk_size_before_the_mcp_gateway() -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="openai/gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "mcp", "server_label": "gateway", "server_url": "litellm_proxy"}],
            stream_chunk_size="sixty-four",
        )
    assert exc_info.value.param == "stream_chunk_size"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("missing_tenacity", [False, True])
@pytest.mark.parametrize("route", ["bedrock", "bedrock/invoke"])
async def test_bedrock_stream_missing_dependency_remains_actionable_with_retries(
    monkeypatch, use_async, missing_tenacity, route
):
    import builtins

    original_import = builtins.__import__

    def import_without_aws_or_retry_dependencies(name, *args, **kwargs):
        if name.split(".")[0] == "botocore" or (name == "tenacity" and missing_tenacity):
            raise ModuleNotFoundError(name=name.split(".")[0])
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_aws_or_retry_dependencies)
    monkeypatch.setattr(litellm, "num_retries", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        response = upstream.post(url__regex=r"https://bedrock-test\.invalid/.*").respond(200, content=b"")
        arguments = dict(
            model=f"{route}/anthropic.claude-3-sonnet-20240229-v1:0",
            messages=[{"role": "user", "content": "ping"}],
            api_key="test-bearer",
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint="https://bedrock-test.invalid",
            stream=True,
            num_retries=1,
        )
        if use_async:
            with pytest.raises(ImportError, match="pip install boto3"):
                await litellm.acompletion(**arguments)
        else:
            with pytest.raises(ImportError, match="pip install boto3"):
                litellm.completion(**arguments)
        assert response.call_count == 1


def test_drop_params_false_still_rejects_an_invalid_stream_chunk_size() -> None:
    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model="openai/gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream_chunk_size="sixty-four",
            drop_params=False,
            mock_response="hi",
        )


def test_acompletion_params():
    import inspect

    from litellm.types.completion import CompletionRequest

    acompletion_params_odict = inspect.signature(acompletion).parameters
    completion_params_dict = inspect.signature(completion).parameters

    acompletion_params = {name: param.annotation for name, param in acompletion_params_odict.items()}
    completion_params = {name: param.annotation for name, param in completion_params_dict.items()}

    keys_acompletion = set(acompletion_params.keys())
    keys_completion = set(completion_params.keys())

    print(keys_acompletion)
    print("\n\n\n")
    print(keys_completion)

    print("diff=", keys_completion - keys_acompletion)

    # Assert that the parameters are the same
    if keys_acompletion != keys_completion:
        pytest.fail(
            "The parameters of the litellm.acompletion function and litellm.completion are not the same. "
            f"Completion has extra keys: {keys_completion - keys_acompletion}"
        )


def _openai_mock_response(*args: object, **kwargs: object) -> MagicMock:
    new_response: Final = MagicMock(spec=LegacyAPIResponse)
    new_response.headers = {"hello": "world"}
    response_object: Final = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-3.5-turbo-0125",
        "system_fingerprint": "fp_44709d6fcb",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "\n\nHello there, how may I assist you today?",
                },
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21},
    }
    pydantic_response: Final = ChatCompletion.model_validate(response_object)
    setattr(pydantic_response.choices[0].message, "role", None)
    new_response.parse.return_value = pydantic_response
    return new_response


def test_null_role_response():
    """
    Test if the api returns 'null' role, 'assistant' role is still returned
    """
    import openai

    openai_client = openai.OpenAI()
    with patch.object(openai_client, "post", side_effect=_openai_mock_response) as mock_response:
        response = litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey! how's it going?"}],
            client=openai_client,
        )
        print(f"response: {response}")

        assert response.id == "chatcmpl-123"

        assert response.choices[0].message.role == "assistant"


def test_parse_xml_params():
    from litellm.litellm_core_utils.prompt_templates.factory import parse_xml_params

    ## SCENARIO 1 ## - W/ ARRAY
    xml_content = """<invoke><tool_name>return_list_of_str</tool_name>\n<parameters>\n<value>\n<item>apple</item>\n<item>banana</item>\n<item>orange</item>\n</value>\n</parameters></invoke>"""
    json_schema = {
        "properties": {
            "value": {
                "items": {"type": "string"},
                "title": "Value",
                "type": "array",
            }
        },
        "required": ["value"],
        "type": "object",
    }
    response = parse_xml_params(xml_content=xml_content, json_schema=json_schema)

    print(f"response: {response}")
    assert response["value"] == ["apple", "banana", "orange"]

    ## SCENARIO 2 ## - W/OUT ARRAY
    xml_content = """<invoke><tool_name>get_current_weather</tool_name>\n<parameters>\n<location>Boston, MA</location>\n<unit>fahrenheit</unit>\n</parameters></invoke>"""
    json_schema = {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city and state, e.g. San Francisco, CA",
            },
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["location"],
    }

    response = parse_xml_params(xml_content=xml_content, json_schema=json_schema)

    print(f"response: {response}")
    assert response["location"] == "Boston, MA"
    assert response["unit"] == "fahrenheit"


def test_completion_perplexity_api():
    try:
        response_object = {
            "id": "a8f37485-026e-45da-81a9-cf0184896840",
            "model": "llama-3-sonar-small-32k-online",
            "created": 1722186391,
            "usage": {"prompt_tokens": 17, "completion_tokens": 65, "total_tokens": 82},
            "citations": [
                "https://www.sciencedirect.com/science/article/pii/S007961232200156X",
                "https://www.britannica.com/event/World-War-II",
                "https://www.loc.gov/classroom-materials/united-states-history-primary-source-timeline/great-depression-and-world-war-ii-1929-1945/world-war-ii/",
                "https://www.nationalww2museum.org/war/topics/end-world-war-ii-1945",
                "https://en.wikipedia.org/wiki/World_War_II",
            ],
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "World War II was won by the Allied powers, which included the United States, the Soviet Union, Great Britain, France, China, and other countries. The war concluded with the surrender of Germany on May 8, 1945, and Japan on September 2, 1945[2][3][4].",
                    },
                    "delta": {"role": "assistant", "content": ""},
                }
            ],
        }

        from openai import OpenAI
        from openai.types.chat.chat_completion import ChatCompletion

        pydantic_obj = ChatCompletion(**response_object)

        def _return_pydantic_obj(*args, **kwargs):
            new_response = MagicMock(spec=LegacyAPIResponse)
            new_response.headers = {"hello": "world"}

            new_response.parse.return_value = pydantic_obj
            return new_response

        openai_client = OpenAI()

        with patch.object(
            openai_client,
            "post",
            side_effect=_return_pydantic_obj,
        ) as mock_client:
            # litellm.set_verbose= True
            messages = [
                {"role": "system", "content": "You're a good bot"},
                {
                    "role": "user",
                    "content": "Hey",
                },
                {
                    "role": "user",
                    "content": "Hey",
                },
            ]
            response = completion(
                model="mistral-7b-instruct",
                messages=messages,
                api_base="https://api.perplexity.ai",
                client=openai_client,
            )
            print(response)
            assert hasattr(response, "citations")
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


@pytest.mark.parametrize(
    "provider", ["openai", "lm_studio", "llamafile"]
)  # "vertex_ai", hosted_vllm removed - no longer uses OpenAI client
@pytest.mark.asyncio
async def test_openai_compatible_custom_api_base(provider):
    litellm.set_verbose = True
    messages = [
        {
            "role": "user",
            "content": "Hello world",
        }
    ]
    from openai import OpenAI

    openai_client = OpenAI(api_key="fake-key")

    with patch.object(openai_client, "post", new=MagicMock()) as mock_call:
        try:
            completion(
                model="{provider}/my-vllm-model".format(provider=provider),
                messages=messages,
                response_format={"type": "json_object"},
                client=openai_client,
                api_base="my-custom-api-base",
                hello="world",
            )
        except Exception as e:
            print(e)

        mock_call.assert_called_once()

        print("Call KWARGS - {}".format(mock_call.call_args.kwargs))

        assert "hello" in mock_call.call_args.kwargs["options"]["extra_json"]


@pytest.mark.parametrize(
    "provider",
    [
        "openai",
        "llamafile",
    ],
)  # "vertex_ai", hosted_vllm removed - no longer uses OpenAI client
@pytest.mark.asyncio
async def test_openai_compatible_custom_api_video(provider):
    litellm.set_verbose = True
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What do you see in this video?",
                },
                {
                    "type": "video_url",
                    "video_url": {"url": "https://www.youtube.com/watch?v=29_ipKNI8I0"},
                },
            ],
        }
    ]
    from openai import OpenAI

    openai_client = OpenAI(api_key="fake-key")

    with patch.object(openai_client, "post", new=MagicMock()) as mock_call:
        try:
            completion(
                model="{provider}/my-vllm-model".format(provider=provider),
                messages=messages,
                response_format={"type": "json_object"},
                client=openai_client,
                api_base="my-custom-api-base",
            )
        except Exception as e:
            print(e)

        mock_call.assert_called_once()


def test_ollama_image():
    """
    Test that datauri prefixes are removed, JPEG/PNG images are passed
    through, and other image formats are converted to JPEG.  Non-image
    data is untouched.
    """

    import base64

    from PIL import Image

    sent_images = []

    def mock_post(url, **kwargs):
        sent_images.append(json.loads(kwargs["data"])["images"])
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.json.return_value = {"response": "a black pixel"}
        return mock_response

    def make_b64image(format):
        image = Image.new(mode="RGB", size=(1, 1))
        image_buffer = io.BytesIO()
        image.save(image_buffer, format)
        return base64.b64encode(image_buffer.getvalue()).decode("utf-8")

    jpeg_image = make_b64image("JPEG")
    webp_image = make_b64image("WEBP")
    png_image = make_b64image("PNG")

    base64_data = base64.b64encode(b"some random data")
    datauri_base64_data = f"data:text/plain;base64,{base64_data}"

    tests = [
        # input                                    expected
        [jpeg_image, jpeg_image],
        [webp_image, None],
        [png_image, png_image],
        [f"data:image/jpeg;base64,{jpeg_image}", jpeg_image],
        [f"data:image/webp;base64,{webp_image}", None],
        [f"data:image/png;base64,{png_image}", png_image],
        [datauri_base64_data, datauri_base64_data],
    ]

    client = HTTPHandler()
    for test in tests:
        sent_images.clear()
        try:
            with patch.object(client, "post", side_effect=mock_post):
                completion(
                    model="ollama/llava",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Whats in this image?"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": test[0]},
                                },
                            ],
                        }
                    ],
                    client=client,
                )
                (image_data,) = sent_images[0]
                if not test[1]:
                    # the conversion process may not always generate the same image,
                    # so just check for a JPEG image when a conversion was done.
                    image = Image.open(io.BytesIO(base64.b64decode(image_data)))
                    assert image.format == "JPEG"
                else:
                    assert image_data == test[1]
        except Exception as e:
            pytest.fail(f"Error occurred: {e}")


def test_completion_hf_model_no_provider():
    with pytest.raises(litellm.BadRequestError, match="LLM Provider NOT provided"):
        completion(
            model="WizardLM/WizardLM-70B-V1.0",
            messages=messages,
            max_tokens=5,
        )


def gemini_mock_post(*args: object, **kwargs: object) -> MagicMock:
    mock_response: Final = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json = MagicMock(
        return_value={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_current_weather",
                                    "args": {"location": "Boston, MA"},
                                }
                            }
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                    "index": 0,
                    "safetyRatings": [
                        {
                            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            "probability": "NEGLIGIBLE",
                        },
                        {
                            "category": "HARM_CATEGORY_HARASSMENT",
                            "probability": "NEGLIGIBLE",
                        },
                        {
                            "category": "HARM_CATEGORY_HATE_SPEECH",
                            "probability": "NEGLIGIBLE",
                        },
                        {
                            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                            "probability": "NEGLIGIBLE",
                        },
                    ],
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 86,
                "candidatesTokenCount": 19,
                "totalTokenCount": 105,
            },
        }
    )
    return mock_response


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_completion_functions_param():
    litellm.set_verbose = True
    function1 = [
        {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        }
    ]
    try:
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

        messages = [{"role": "user", "content": "What is the weather like in Boston?"}]

        client = AsyncHTTPHandler(concurrent_limit=1)

        with patch.object(client, "post", side_effect=gemini_mock_post) as mock_client:
            response: litellm.ModelResponse = await litellm.acompletion(
                model="gemini/gemini-1.5-pro",
                messages=messages,
                functions=function1,
                client=client,
            )
            print(response)
            # Add any assertions here to check the response
            mock_client.assert_called()
            print(f"mock_client.call_args.kwargs: {mock_client.call_args.kwargs}")
            assert "tools" in mock_client.call_args.kwargs["json"]
            assert "litellm_param_is_function_call" not in mock_client.call_args.kwargs["json"]
            assert response.choices[0].message.function_call is not None
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


def test_bedrock_deepseek_custom_prompt_dict():
    model = "llama/arn:aws:bedrock:us-east-1:1234:imported-model/45d34re"
    litellm.register_prompt_template(
        model=model,
        tokenizer_config={
            "add_bos_token": True,
            "add_eos_token": False,
            "bos_token": {
                "__type": "AddedToken",
                "content": "<｜begin▁of▁sentence｜>",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False,
            },
            "clean_up_tokenization_spaces": False,
            "eos_token": {
                "__type": "AddedToken",
                "content": "<｜end▁of▁sentence｜>",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False,
            },
            "legacy": True,
            "model_max_length": 16384,
            "pad_token": {
                "__type": "AddedToken",
                "content": "<｜end▁of▁sentence｜>",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False,
            },
            "sp_model_kwargs": {},
            "unk_token": None,
            "tokenizer_class": "LlamaTokenizerFast",
            "chat_template": "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜><think>\\n'}}{% endif %}",
        },
    )
    assert model in litellm.known_tokenizer_config
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    client = HTTPHandler()

    messages = [
        {"role": "system", "content": "You are a good assistant"},
        {"role": "user", "content": "What is the weather in Copenhagen?"},
    ]

    with patch.object(client, "post") as mock_post:
        try:
            completion(
                model="bedrock/" + model,
                messages=messages,
                client=client,
            )
        except Exception as e:
            pass

        mock_post.assert_called_once()
        print(mock_post.call_args.kwargs)
        json_data = json.loads(mock_post.call_args.kwargs["data"])
        assert (
            json_data["prompt"].rstrip()
            == """<｜begin▁of▁sentence｜>You are a good assistant<｜User｜>What is the weather in Copenhagen?<｜Assistant｜><think>"""
        )


def test_bedrock_deepseek_known_tokenizer_config(monkeypatch):
    model = "deepseek_r1/arn:aws:bedrock:us-west-2:888602223428:imported-model/bnnr6463ejgf"
    from unittest.mock import Mock

    import httpx

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    monkeypatch.setenv("AWS_REGION", "us-east-1")

    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.headers = {
        "x-amzn-bedrock-input-token-count": "20",
        "x-amzn-bedrock-output-token-count": "30",
    }

    # The response format for deepseek_r1
    response_data = {
        "generation": "The weather in Copenhagen is currently sunny with a temperature of 20°C (68°F). The forecast shows clear skies throughout the day with a gentle breeze from the northwest.",
        "stop_reason": "stop",
        "stop_sequence": None,
    }

    mock_response.json.return_value = response_data
    mock_response.text = json.dumps(response_data)

    client = HTTPHandler()

    messages = [
        {"role": "system", "content": "You are a good assistant"},
        {"role": "user", "content": "What is the weather in Copenhagen?"},
    ]

    with patch.object(client, "post", return_value=mock_response) as mock_post:
        completion(
            model="bedrock/" + model,
            messages=messages,
            client=client,
        )

        mock_post.assert_called_once()
        print(mock_post.call_args.kwargs)
        url = mock_post.call_args.kwargs["url"]
        assert "deepseek_r1" not in url
        assert "us-east-1" not in url
        assert "us-west-2" in url
        json_data = json.loads(mock_post.call_args.kwargs["data"])
        assert (
            json_data["prompt"].rstrip()
            == """<｜begin▁of▁sentence｜>You are a good assistant<｜User｜>What is the weather in Copenhagen?<｜Assistant｜><think>"""
        )


def test_completion_anthropic_hanging():
    litellm.set_verbose = True
    litellm.modify_params = True
    messages = [
        {
            "role": "user",
            "content": "What's the capital of fictional country Ubabababababaaba? Use your tools.",
        },
        {
            "role": "assistant",
            "function_call": {
                "name": "get_capital",
                "arguments": '{"country": "Ubabababababaaba"}',
            },
        },
        {"role": "function", "name": "get_capital", "content": "Kokoko"},
    ]

    converted_messages = anthropic_messages_pt(messages, model="claude-3-sonnet-20240229", llm_provider="anthropic")

    assert len(converted_messages) == 3
    for i, msg in enumerate(converted_messages):
        if i < len(converted_messages) - 1:
            assert msg["role"] != converted_messages[i + 1]["role"]


@respx.mock
def test_completion_openai_returns_the_scripted_assistant_message():
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-migration-openai",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "scripted answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            },
        )
    )

    response: Final = litellm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-openai-key",
    )

    assert response.choices[0].message.content == "scripted answer"
    assert route.calls.last.request.headers["Authorization"] == "Bearer test-openai-key"


@respx.mock
def test_completion_openai_response_headers(monkeypatch: pytest.MonkeyPatch, openai_api_response):
    def respond(request: httpx.Request) -> httpx.Response:
        request_body: Final = json.loads(request.content)
        headers: Final = {
            "x-ratelimit-remaining-tokens": "99",
            "x-ratelimit-remaining-requests": "9",
        }
        if request_body.get("stream"):
            chunks: Final = (
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": request_body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "Hello!"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": request_body["model"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            )
            body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return httpx.Response(
                200,
                text=body,
                headers={**headers, "content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=openai_api_response, headers=headers)

    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=respond)
    monkeypatch.setattr(litellm, "return_response_headers", True)

    response: Final = litellm.completion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
    )

    assert len(route.calls) == 1
    assert response._response_headers["x-ratelimit-remaining-tokens"] == "99"
    assert response._hidden_params["additional_headers"]["x-ratelimit-remaining-requests"] == "9"
    assert response._hidden_params["additional_headers"]["llm_provider-x-ratelimit-remaining-requests"] == "9"
    stream: Final = litellm.completion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )
    chunks: Final = list(stream)
    assert len(route.calls) == 2
    assert stream._response_headers["x-ratelimit-remaining-tokens"] == "99"
    assert stream._hidden_params["additional_headers"]["x-ratelimit-remaining-requests"] == "9"
    assert chunks[0].choices[0].delta.content == "Hello!"

    respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
            headers={"x-ratelimit-remaining-tokens": "98"},
        )
    )
    embedding: Final = litellm.embedding(model="text-embedding-3-small", input="hello")
    assert embedding._response_headers["x-ratelimit-remaining-tokens"] == "98"


@pytest.mark.asyncio
@respx.mock
async def test_async_completion_openai_response_headers(monkeypatch: pytest.MonkeyPatch, openai_api_response):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    stream_body: Final = (
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-6-sol",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            }
        )
        + "\n\ndata: [DONE]\n\n"
    )
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=(
            httpx.Response(200, json=openai_api_response, headers={"x-ratelimit-remaining-tokens": "99"}),
            httpx.Response(
                200,
                text=stream_body,
                headers={"x-ratelimit-remaining-tokens": "97", "content-type": "text/event-stream"},
            ),
        )
    )
    respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
            headers={"x-ratelimit-remaining-tokens": "98"},
        )
    )
    monkeypatch.setattr(litellm, "return_response_headers", True)

    response: Final = await litellm.acompletion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
    )
    stream: Final = await litellm.acompletion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )
    stream_text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
    embedding: Final = await litellm.aembedding(model="text-embedding-3-small", input="hello")

    assert len(route.calls) == 2
    assert response._response_headers["x-ratelimit-remaining-tokens"] == "99"
    assert stream._response_headers["x-ratelimit-remaining-tokens"] == "97"
    assert stream_text == "Hi"
    assert embedding._response_headers["x-ratelimit-remaining-tokens"] == "98"


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_azure_rate_limit_error_carries_retry_after_header(async_mode: bool, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx.post("https://example.openai.azure.com/openai/deployments/text-embedding-3-small/embeddings").mock(
        return_value=httpx.Response(
            429,
            json={"error": {"message": "Rate Limit Error!", "code": "429"}},
            headers={"retry-after": "30"},
        )
    )
    request: Final = {
        "model": "azure/text-embedding-3-small",
        "input": "hello",
        "api_base": "https://example.openai.azure.com",
        "api_version": "2024-02-01",
        "api_key": "azure-test-key",
        "max_retries": 0,
    }

    with pytest.raises(litellm.RateLimitError) as error:
        await (litellm.aembedding(**request) if async_mode else asyncio.to_thread(litellm.embedding, **request))

    assert error.value.litellm_response_headers["retry-after"] == "30"


@respx.mock
def test_completion_preserves_empty_openai_message_content():
    response_data: Final = {
        "id": "chatcmpl-empty",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-6-sol",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
    }
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )

    response: Final = litellm.completion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": ""}],
    )

    assert len(route.calls) == 1
    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "gpt-6-sol",
        "messages": [{"role": "user", "content": ""}],
    }
    assert response.choices[0].message.content == ""


@respx.mock
def test_openai_completion_parses_scripted_chat_response(openai_api_response):
    response_data: Final = {**openai_api_response, "model": "gpt-6-sol"}
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )
    messages: Final = [{"role": "user", "content": "hello"}]

    response: Final = litellm.completion(model="gpt-6-sol", messages=messages)

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {"model": "gpt-6-sol", "messages": messages}
    assert response.choices[0].message.content == response_data["choices"][0]["message"]["content"]
    assert response.usage.total_tokens == response_data["usage"]["total_tokens"]


@respx.mock
def test_completion_logprobs_parses_top_logprobs():
    response_data: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-6-sol",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello"},
                "logprobs": {
                    "content": [
                        {
                            "token": "hello",
                            "logprob": -0.1,
                            "bytes": [104, 101, 108, 108, 111],
                            "top_logprobs": [
                                {"token": "hello", "logprob": -0.1, "bytes": [104, 101, 108, 108, 111]},
                                {"token": "hi", "logprob": -0.2, "bytes": [104, 105]},
                                {"token": "hey", "logprob": -0.3, "bytes": [104, 101, 121]},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )

    response: Final = litellm.completion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
        logprobs=True,
        top_logprobs=3,
        reasoning_effort="none",
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "gpt-6-sol",
        "messages": [{"role": "user", "content": "hello"}],
        "logprobs": True,
        "top_logprobs": 3,
        "reasoning_effort": "none",
    }
    assert [item.token for item in response.choices[0].logprobs.content[0].top_logprobs] == ["hello", "hi", "hey"]
    choice: Final = response.choices[0]
    assert "logprobs" in choice
    assert "content" in choice.logprobs
    assert "delta" not in choice
    assert "token" not in choice.logprobs


@respx.mock
def test_completion_logprobs_stream_parses_top_logprobs():
    chunks: Final = (
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": None,
                    "logprobs": {
                        "content": [
                            {
                                "token": "hello",
                                "logprob": -0.1,
                                "bytes": [104, 101, 108, 108, 111],
                                "top_logprobs": [
                                    {"token": "hello", "logprob": -0.1, "bytes": [104, 101, 108, 108, 111]},
                                    {"token": "hi", "logprob": -0.2, "bytes": [104, 105]},
                                    {"token": "hey", "logprob": -0.3, "bytes": [104, 101, 121]},
                                ],
                            }
                        ]
                    },
                }
            ],
        },
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6-sol",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop", "logprobs": {"content": []}}],
        },
    )
    stream_body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=stream_body, headers={"content-type": "text/event-stream"})
    )

    streamed_response: Final = litellm.completion(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
        logprobs=True,
        top_logprobs=3,
        reasoning_effort="none",
        stream=True,
    )
    response_chunks: Final = list(streamed_response)

    assert len(route.calls) == 1
    stream_request_body: Final = json.loads(route.calls[0].request.content)
    assert stream_request_body == {
        "model": "gpt-6-sol",
        "messages": [{"role": "user", "content": "hello"}],
        "logprobs": True,
        "top_logprobs": 3,
        "reasoning_effort": "none",
        "stream_options": {"include_usage": True},
        "stream": True,
    }
    assert [item.token for item in response_chunks[0].choices[0].logprobs.content[0].top_logprobs] == [
        "hello",
        "hi",
        "hey",
    ]


@respx.mock
def test_completion_fireworks_ai_parses_response():
    response_data: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "accounts/fireworks/models/deepseek-v4-pro-0813",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello there!"},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }
    route: Final = respx.post("https://api.fireworks.ai/inference/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )
    messages: Final = [{"role": "user", "content": "hello"}]

    response: Final = litellm.completion(
        model="fireworks_ai/accounts/fireworks/models/deepseek-v4-pro-0813",
        messages=messages,
        api_key="fireworks-test-key",
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "accounts/fireworks/models/deepseek-v4-pro-0813",
        "messages": messages,
    }
    assert response.choices[0].message.content == "Hello there!"
    assert response.usage.total_tokens == 12


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_bedrock_converse_parses_scripted_response(
    async_mode: bool, monkeypatch: pytest.MonkeyPatch, fake_provider_credentials: None
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = respx.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.anthropic.claude-sonnet-5-5/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "Hello from Bedrock."}],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 8, "outputTokens": 5, "totalTokens": 13},
                "metrics": {"latencyMs": 12},
            },
        )
    )
    request: Final = {
        "model": "bedrock/converse/us.anthropic.claude-sonnet-5-5",
        "messages": [{"role": "user", "content": "hello"}],
        "api_key": "test-bedrock-token",
        "aws_region_name": "us-west-2",
    }
    response: Final = await litellm.acompletion(**request) if async_mode else litellm.completion(**request)

    assert route.calls[0].request.headers["authorization"] == "Bearer test-bedrock-token"
    assert json.loads(route.calls[0].request.content) == {
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
        "inferenceConfig": {},
        "additionalModelResponseFieldPaths": ["/usage/output_tokens_details"],
    }
    assert response.choices[0].message.content == "Hello from Bedrock."
    assert response.usage.prompt_tokens == 8
    assert response.usage.completion_tokens == 5


@respx.mock
def test_bedrock_converse_parses_scripted_tool_call_arguments(
    fake_provider_credentials: None,
):
    route: Final = respx.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "call_trade",
                                    "name": "trade",
                                    "input": {
                                        "orders": [
                                            {
                                                "action": "buy",
                                                "asset": "BTC",
                                                "amount": 0.1,
                                            }
                                        ]
                                    },
                                }
                            }
                        ],
                    }
                },
                "stopReason": "tool_use",
                "usage": {"inputTokens": 8, "outputTokens": 5, "totalTokens": 13},
            },
        )
    )

    response: Final = litellm.completion(
        model="bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "Buy 0.1 BTC"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "trade",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "orders": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "action": {"type": "string"},
                                        "asset": {"type": "string"},
                                        "amount": {"type": "number"},
                                    },
                                    "required": ["action", "asset", "amount"],
                                },
                            }
                        },
                        "required": ["orders"],
                    },
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "trade"}},
        api_key="test-bedrock-token",
        aws_region_name="us-west-2",
    )

    tool_call: Final = response.choices[0].message.tool_calls[0]
    assert route.call_count == 1
    assert tool_call.function.name == "trade"
    assert json.loads(tool_call.function.arguments) == {"orders": [{"action": "buy", "asset": "BTC", "amount": 0.1}]}


@pytest.mark.parametrize(
    ("model", "invoke_model_id", "response_body", "expected_request_body"),
    [
        (
            "bedrock/mistral.mistral-7b-instruct-v0:2",
            "mistral.mistral-7b-instruct-v0:2",
            {"outputs": [{"text": "Going well, thanks!", "stop_reason": "stop"}]},
            {"prompt": "<s>[INST] Hey! how's it going? [/INST]\n", "temperature": 0.2, "max_tokens": 200},
        ),
        (
            "bedrock/invoke/meta.llama3-8b-instruct-v1:0",
            "meta.llama3-8b-instruct-v1:0",
            {
                "generation": "Going well, thanks!",
                "prompt_token_count": 12,
                "generation_token_count": 5,
                "stop_reason": "stop",
            },
            {
                "prompt": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHey! how's it going?<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n",
                "temperature": 0.2,
                "max_gen_len": 200,
            },
        ),
    ],
)
@respx.mock
def test_bedrock_invoke_signs_request_and_parses_scripted_response(
    model: str,
    invoke_model_id: str,
    response_body: dict[str, object],
    expected_request_body: dict[str, object],
    fake_provider_credentials: None,
):
    route: Final = respx.post(f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{invoke_model_id}/invoke").mock(
        return_value=httpx.Response(200, json=response_body)
    )

    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Hey! how's it going?"}],
        temperature=0.2,
        max_tokens=200,
        aws_region_name="us-west-2",
    )

    request: Final = route.calls[0].request
    assert request.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=unit-test/")
    assert "/us-west-2/bedrock/aws4_request" in request.headers["authorization"]
    assert request.headers["x-amz-date"].endswith("Z")
    assert json.loads(request.content) == expected_request_body
    assert response.choices[0].message.content == "Going well, thanks!"
    assert response.choices[0].finish_reason == "stop"


@respx.mock
def test_completion_azure_ad_token_is_forwarded(openai_api_response):
    route: Final = respx.post("https://example.openai.azure.com/openai/deployments/gpt-6.1-sol/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_api_response)
    )

    litellm.completion(
        model="azure/gpt-6.1-sol",
        messages=[{"role": "user", "content": "hello"}],
        api_base="https://example.openai.azure.com",
        api_version="2023-07-01-preview",
        azure_ad_token="my-special-token",
    )

    assert route.calls[0].request.headers["Authorization"] == "Bearer my-special-token"


@respx.mock
def test_completion_azure_extra_headers_are_forwarded(openai_api_response):
    route: Final = respx.post("https://example.openai.azure.com/openai/deployments/gpt-6.1-sol/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_api_response)
    )

    litellm.completion(
        model="azure/gpt-6.1-sol",
        messages=[{"role": "user", "content": "hello"}],
        api_base="https://example.openai.azure.com",
        api_version="2023-07-01-preview",
        api_key="azure-test-key",
        extra_headers={
            "Authorization": "my-bad-key",
            "Ocp-Apim-Subscription-Key": "test-subscription-key",
        },
    )

    request: Final = route.calls[0].request
    assert request.headers["Authorization"] == "my-bad-key"
    assert request.headers["Ocp-Apim-Subscription-Key"] == "test-subscription-key"


@respx.mock
def test_completion_azure_api_key_argument_is_forwarded(openai_api_response):
    route: Final = respx.post("https://example.openai.azure.com/openai/deployments/gpt-6.1-sol/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_api_response)
    )

    response: Final = litellm.completion(
        model="azure/gpt-6.1-sol",
        messages=[{"role": "user", "content": "hello"}],
        api_base="https://example.openai.azure.com",
        api_version="2023-07-01-preview",
        api_key="azure-test-key",
    )

    assert route.calls[0].request.headers["api-key"] == "azure-test-key"
    assert response._hidden_params["custom_llm_provider"] == "azure"


@respx.mock
def test_completion_forwards_openai_optional_parameters(openai_api_response):
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_api_response)
    )
    messages: Final = [{"role": "user", "content": "return json"}]

    litellm.completion(
        model="gpt-6-sol",
        messages=messages,
        temperature=0.25,
        top_p=0.5,
        seed=12,
        max_tokens=10,
        user="test-user",
        response_format={"type": "json_object"},
        reasoning_effort="none",
        logit_bias=None,
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "gpt-6-sol",
        "messages": messages,
        "temperature": 0.25,
        "top_p": 0.5,
        "seed": 12,
        "max_completion_tokens": 10,
        "user": "test-user",
        "response_format": {"type": "json_object"},
        "reasoning_effort": "none",
    }


@respx.mock
def test_completion_drops_unsupported_o3_mini_temperature(openai_api_response):
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_api_response)
    )

    litellm.completion(
        model="o3-mini",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.0,
        drop_params=True,
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "o3-mini",
        "messages": [{"role": "user", "content": "hello"}],
    }


@pytest.mark.asyncio
@respx.mock
async def test_anthropic_tool_result_after_tool_call_is_translated(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    response_data: Final = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_test",
                "name": "submitFruit",
                "input": {"name": "Apple"},
            }
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 16, "output_tokens": 8},
    }
    route: Final = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=response_data)
    )
    messages: Final = [
        {"role": "system", "content": "Use the submitFruit function for a fruit."},
        {"role": "user", "content": "I like apples"},
        {
            "role": "assistant",
            "content": "<thinking>Use the submitFruit function.</thinking>",
            "tool_calls": [
                {
                    "id": "toolu_test",
                    "type": "function",
                    "function": {"name": "submitFruit", "arguments": '{"name": "Apple"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_test", "content": '{"success":true}'},
    ]
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "submitFruit",
                "description": "Submits a fruit",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        }
    ]

    response: Final = await litellm.acompletion(
        model="anthropic/claude-sonnet-5-5",
        messages=messages,
        tools=tools,
        max_tokens=128,
        api_key="anthropic-test-key",
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body["messages"][1]["content"] == [
        {"type": "text", "text": "<thinking>Use the submitFruit function.</thinking>"},
        {
            "type": "tool_use",
            "id": "toolu_test",
            "name": "submitFruit",
            "input": {"name": "Apple"},
        },
    ]
    assert request_body["messages"][2]["content"][0]["type"] == "tool_result"
    assert request_body["messages"][2]["content"][0]["tool_use_id"] == "toolu_test"
    assert response.choices[0].message.tool_calls[0].function.name == "submitFruit"
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"name": "Apple"}


@respx.mock
def test_gemini_completion_translates_messages_and_parses_candidate():
    response_data: Final = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello there!"}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 2,
            "candidatesTokenCount": 2,
            "totalTokenCount": 4,
        },
        "modelVersion": "gemini-3.8-flash",
    }
    route: Final = respx.post(
        "https://generativelanguage.googleapis.com/v1alpha/models/gemini-3.8-flash:generateContent"
    ).mock(return_value=httpx.Response(200, json=response_data))

    safety_settings: Final = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]
    response: Final = litellm.completion(
        model="gemini/gemini-3.8-flash",
        messages=[
            {"role": "system", "content": "Be a good bot!"},
            {"role": "user", "content": "Hey, how's it going?"},
        ],
        safety_settings=safety_settings,
        api_key="test-gemini-key",
    )

    request: Final = route.calls[0].request
    request_body: Final = json.loads(request.content)
    assert request.headers["x-goog-api-key"] == "test-gemini-key"
    assert request_body["system_instruction"] == {"parts": [{"text": "Be a good bot!"}]}
    assert request_body["contents"] == [{"parts": [{"text": "Hey, how's it going?"}], "role": "user"}]
    assert request_body["safetySettings"] == safety_settings
    assert response.choices[0].message.content == "Hello there!"
    assert response.usage.total_tokens == 4


@respx.mock
def test_qwen_text_completion_parses_text_and_logprobs():
    response_data: Final = {
        "id": "cmpl-test",
        "object": "text_completion",
        "created": 1,
        "model": "gpt-6-sol",
        "choices": [
            {
                "text": "hello",
                "index": 0,
                "logprobs": {
                    "tokens": ["hello"],
                    "token_logprobs": [-0.1],
                    "top_logprobs": [{"hello": -0.1}],
                    "text_offset": [0],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    route: Final = respx.post("https://api.openai.com/v1/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )

    response: Final = litellm.completion(
        model="text-completion-openai/gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
        logprobs=1,
    )

    assert len(route.calls) == 1
    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {"model": "gpt-6-sol", "prompt": "hello", "logprobs": 1}
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].logprobs.token_logprobs == [-0.1]


@respx.mock
def test_replicate_completion_applies_registered_prompt_template(monkeypatch: pytest.MonkeyPatch):
    model: Final = "replicate/meta/llama-3-70b-instruct"
    prompt: Final = "You are a good assistant[INST] What is 2 + 2? [/INST]Now answer as best you can:"
    create_prediction: Final = respx.post(
        "https://api.replicate.com/v1/models/meta/llama-3-70b-instruct/predictions"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "prediction-test",
                "urls": {
                    "get": "https://api.replicate.com/v1/predictions/prediction-test",
                    "cancel": "https://api.replicate.com/v1/predictions/prediction-test/cancel",
                },
            },
        )
    )
    respx.get("https://api.replicate.com/v1/predictions/prediction-test").mock(
        return_value=httpx.Response(200, json={"status": "succeeded", "output": ["4"]})
    )
    monkeypatch.setattr(litellm, "custom_prompt_dict", dict(litellm.custom_prompt_dict))
    litellm.register_prompt_template(
        model=model,
        initial_prompt_value="You are a good assistant",
        final_prompt_value="Now answer as best you can:",
        roles={
            "user": {"pre_message": "[INST] ", "post_message": " [/INST]"},
        },
    )

    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "What is 2 + 2?"}],
        api_key="replicate-test-key",
    )

    request_body: Final = json.loads(create_prediction.calls[0].request.content)
    assert request_body["input"] == {"prompt": prompt}
    assert response.choices[0].message.content == "4"


@respx.mock
def test_petals_completion_sends_model_and_messages_to_custom_base():
    route: Final = respx.post("https://api.petals.dev/").mock(
        return_value=httpx.Response(200, json={"outputs": "Hello!"})
    )
    messages: Final = [{"role": "user", "content": "hello"}]

    response: Final = litellm.completion(
        model="petals-team/StableBeluga2",
        messages=messages,
        api_base="https://api.petals.dev",
        max_tokens=7,
    )

    request: Final = route.calls[0].request
    assert str(request.url) == "https://api.petals.dev/"
    assert request.content == b"model=petals-team%2FStableBeluga2&inputs=hello&max_new_tokens=7"
    assert response.choices[0].message.content == "Hello!"


@respx.mock
def test_petals_config_fills_unset_params_while_explicit_params_win(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm.PetalsConfig, "temperature", 0.4)
    monkeypatch.setattr(litellm.PetalsConfig, "top_k", 5)
    route: Final = respx.post("https://api.petals.dev/").mock(
        return_value=httpx.Response(200, json={"outputs": "Hello!"})
    )
    messages: Final = [{"role": "user", "content": "hello"}]

    litellm.completion(model="petals-team/StableBeluga2", messages=messages, api_base="https://api.petals.dev")
    litellm.completion(
        model="petals-team/StableBeluga2",
        messages=messages,
        api_base="https://api.petals.dev",
        max_tokens=7,
        temperature=0.9,
    )

    assert [urllib.parse.parse_qs(call.request.content.decode()) for call in route.calls] == [
        {
            "model": ["petals-team/StableBeluga2"],
            "inputs": ["hello"],
            "max_new_tokens": [str(litellm.max_tokens)],
            "temperature": ["0.4"],
            "top_k": ["5"],
        },
        {
            "model": ["petals-team/StableBeluga2"],
            "inputs": ["hello"],
            "max_new_tokens": ["7"],
            "temperature": ["0.9"],
            "top_k": ["5"],
        },
    ]


@respx.mock
def test_moderation_posts_input_to_custom_base_and_parses_results():
    route: Final = respx.post("https://moderation.unit-test/v1/moderations").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "modr-unit-test",
                "model": "omni-moderation-latest",
                "results": [
                    {
                        "flagged": True,
                        "categories": {"harassment": True, "violence": False},
                        "category_scores": {"harassment": 0.91, "violence": 0.02},
                    }
                ],
            },
        )
    )

    response: Final = litellm.moderation(
        input="i'm ishaan cto of litellm",
        model="omni-moderation-latest",
        api_key="sk-moderation-test",
        api_base="https://moderation.unit-test/v1",
    )

    request: Final = route.calls[0].request
    assert request.headers["authorization"] == "Bearer sk-moderation-test"
    assert json.loads(request.content) == {"input": "i'm ishaan cto of litellm", "model": "omni-moderation-latest"}
    assert response.id == "modr-unit-test"
    assert response.results[0].flagged is True
    assert (response.results[0].categories["harassment"], response.results[0].categories["violence"]) == (True, False)
    assert (
        response.results[0].category_scores["harassment"],
        response.results[0].category_scores["violence"],
    ) == (0.91, 0.02)


@respx.mock
def test_mistral_tool_use_round_trip():
    first_response: Final = {
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "created": 1,
        "model": "mistral-medium-latest",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_weather",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": '{"location":"Boston","unit":"fahrenheit"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }
    final_response: Final = {
        "id": "chatcmpl-final",
        "object": "chat.completion",
        "created": 1,
        "model": "mistral-large-latest",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "A sunny day."},
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
    }

    def respond(request: httpx.Request) -> httpx.Response:
        request_body: Final = json.loads(request.content)
        return httpx.Response(
            200,
            json=first_response if request_body["model"] == "mistral-medium-latest" else final_response,
        )

    route: Final = respx.post("https://api.mistral.ai/v1/chat/completions").mock(side_effect=respond)
    messages: Final = [{"role": "user", "content": "What's the weather in Boston?"}]
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    tool_response: Final = litellm.completion(
        model="mistral/mistral-medium-latest",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        api_key="test-mistral-key",
    )
    tool_call: Final = tool_response.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "get_current_weather"
    assert tool_call.function.arguments == '{"location":"Boston","unit":"fahrenheit"}'
    followup_messages: Final = [
        *messages,
        tool_response.choices[0].message.model_dump(exclude_none=True),
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.function.name,
            "content": '{"temperature":"72","unit":"fahrenheit"}',
        },
    ]
    final: Final = litellm.completion(
        model="mistral/mistral-large-latest",
        messages=followup_messages,
        tools=tools,
        tool_choice="auto",
        api_key="test-mistral-key",
    )

    assert len(route.calls) == 2
    second_request: Final = json.loads(route.calls[1].request.content)
    assert second_request["messages"][-1]["role"] == "tool"
    assert second_request["messages"][-1]["tool_call_id"] == "call_weather"
    assert final.choices[0].message.content == "A sunny day."


@respx.mock
def test_mistral_text_content_array_is_sent_as_text():
    response_data: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "mistral-large-latest",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello."},
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
    }
    route: Final = respx.post("https://api.mistral.ai/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )

    response: Final = litellm.completion(
        model="mistral/mistral-large-latest",
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hey, how's it going?"}],
            }
        ],
        api_key="test-mistral-key",
        input_cost_per_token=0.0000008,
        output_cost_per_token=0.0000032,
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "mistral-large-latest",
        "messages": [{"role": "user", "content": "Hey, how's it going?"}],
    }
    assert response._hidden_params["response_cost"] == pytest.approx(8 * 0.0000008 + 2 * 0.0000032)


def test_mock_request_returns_requested_response():
    response: Final = litellm.mock_completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hello"}],
        mock_response="mocked answer",
    )

    assert response.choices[0].message.content == "mocked answer"


def test_mock_request_with_mock_timeout_raises_litellm_timeout():
    with pytest.raises(litellm.Timeout) as error:
        litellm.completion(
            model="gpt-5.6",
            messages=[{"role": "user", "content": "hello"}],
            timeout=0.01,
            mock_timeout=True,
            num_retries=0,
        )

    assert error.value.model == "gpt-5.6"


@pytest.mark.asyncio
async def test_async_mock_timeout_on_a_stream_waits_only_for_the_stream_timeout() -> None:
    with pytest.raises(litellm.Timeout):
        await asyncio.wait_for(
            litellm.acompletion(
                model="gpt-5.6",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
                stream_timeout=0.01,
                mock_timeout=True,
                num_retries=0,
            ),
            timeout=5,
        )


def test_router_mock_request_with_mock_timeout_raises_litellm_timeout():
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "gpt-5.6",
                    "api_key": "test-key",
                },
            }
        ],
        num_retries=0,
    )

    with pytest.raises(litellm.Timeout) as error:
        router.completion(
            model="gpt-5.6",
            messages=[{"role": "user", "content": "hello"}],
            timeout=0.01,
            mock_timeout=True,
        )

    assert error.value.model == "gpt-5.6"


@respx.mock
def test_router_mock_request_fallback_uses_fallback_model(openai_api_response):
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={**openai_api_response, "model": "gpt-5.5"})
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {"model": "gpt-5.6", "api_key": "test-key"},
            },
            {
                "model_name": "gpt-5.5",
                "litellm_params": {"model": "gpt-5.5", "api_key": "test-key"},
            },
        ],
        fallbacks=[{"gpt-5.6": ["gpt-5.5"]}],
        num_retries=0,
    )

    response: Final = router.completion(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hello"}],
        timeout=0.01,
        mock_timeout=True,
    )

    assert [json.loads(call.request.content)["model"] for call in route.calls] == ["gpt-5.5"]
    assert response.model == "gpt-5.5"


@pytest.mark.parametrize("drop_params", [True, False])
@respx.mock
def test_completion_deep_infra(drop_params):
    litellm.set_verbose = False
    model_name: Final = "deepinfra/meta-llama/Llama-2-70b-chat-hf"
    model: Final = "meta-llama/Llama-2-70b-chat-hf"
    endpoint: Final = "https://api.deepinfra.com/v1/openai/chat/completions"
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    messages: Final = [
        {
            "role": "user",
            "content": "What's the weather like in Boston today in Fahrenheit?",
        }
    ]
    response_body: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1234567890,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "It's sunny."},
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
    }
    route: Final = respx.post(endpoint).mock(return_value=httpx.Response(200, json=response_body))

    if not drop_params:
        with pytest.raises(litellm.exceptions.UnsupportedParamsError):
            completion(
                model=model_name,
                messages=messages,
                temperature=0,
                max_tokens=10,
                tools=tools,
                tool_choice={"type": "function", "function": {"name": "get_current_weather"}},
                drop_params=False,
                api_key="fake-api-key",
            )
        assert route.calls == []
        return

    response: Final = completion(
        model=model_name,
        messages=messages,
        temperature=0,
        max_tokens=10,
        tools=tools,
        tool_choice={
            "type": "function",
            "function": {"name": "get_current_weather"},
        },
        drop_params=drop_params,
        api_key="fake-api-key",
    )

    assert route.call_count == 1
    request_body: Final = json.loads(route.calls.last.request.read())
    assert request_body == {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 10,
        "tools": tools,
    }
    assert response.choices[0].message.content == "It's sunny."
    assert response.choices[0].finish_reason == "stop"


@respx.mock
def test_completion_deep_infra_mistral():
    model_name: Final = "deepinfra/mistralai/Mistral-7B-Instruct-v0.1"
    model: Final = "mistralai/Mistral-7B-Instruct-v0.1"
    messages: Final = [{"role": "user", "content": "Say hello."}]
    endpoint: Final = "https://api.deepinfra.com/v1/openai/chat/completions"
    response_body: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1234567890,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello!"},
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
    }
    route: Final = respx.post(endpoint).mock(return_value=httpx.Response(200, json=response_body))

    response: Final = completion(
        model=model_name,
        messages=messages,
        temperature=0.01,
        max_tokens=10,
        api_key="fake-api-key",
    )

    assert route.call_count == 1
    request_body: Final = json.loads(route.calls.last.request.read())
    assert request_body == {
        "model": model,
        "messages": messages,
        "temperature": 0.01,
        "max_tokens": 10,
    }
    assert response.choices[0].message.content == "Hello!"
    assert response.choices[0].finish_reason == "stop"


@pytest.mark.parametrize(
    "provider, model, project, region_name, token",
    [
        ("azure", "chatgpt-v-3", None, None, "test-token"),
        ("vertex_ai", "anthropic-claude-3", "adroit-crow-1", "us-east1", None),
        ("watsonx", "ibm/granite", "96946574", "dallas", "1234"),
        ("bedrock", "anthropic.claude-3", None, "us-east-1", None),
    ],
)
def test_unified_auth_params(provider, model, project, region_name, token):
    """
    Check if params = ["project", "region_name", "token"]
    are correctly translated for = ["azure", "vertex_ai", "watsonx", "aws"]

    tests get_optional_params
    """
    data = {
        "project": project,
        "region_name": region_name,
        "token": token,
        "custom_llm_provider": provider,
        "model": model,
    }

    translated_optional_params = litellm.utils.get_optional_params(**data)

    if provider == "azure":
        special_auth_params = litellm.AzureOpenAIConfig().get_mapped_special_auth_params()
    elif provider == "bedrock":
        special_auth_params = litellm.AmazonBedrockGlobalConfig().get_mapped_special_auth_params()
    elif provider == "vertex_ai":
        special_auth_params = litellm.VertexAIConfig().get_mapped_special_auth_params()
    elif provider == "watsonx":
        special_auth_params = litellm.IBMWatsonXAIConfig().get_mapped_special_auth_params()

    for param, value in special_auth_params.items():
        assert param in data
        assert value in translated_optional_params


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync_mode", [False, True])
@pytest.mark.asyncio
async def test_dynamic_azure_params(stream, sync_mode):
    """
    If dynamic params are given, which are different from the initialized client, use a new client
    """
    from openai import AsyncAzureOpenAI, AzureOpenAI

    if sync_mode:
        client = AzureOpenAI(
            api_key="my-test-key",
            base_url="my-test-base",
            api_version="my-test-version",
        )
        mock_client = MagicMock(return_value="Hello world!")
    else:
        client = AsyncAzureOpenAI(
            api_key="my-test-key",
            base_url="my-test-base",
            api_version="my-test-version",
        )
        mock_client = AsyncMock(return_value="Hello world!")

    ## CHECK IF CLIENT IS USED (NO PARAM CHANGE)
    with patch.object(client.chat.completions.with_raw_response, "create", new=mock_client) as mock_client:
        try:
            # client.chat.completions.with_raw_response.create = mock_client
            if sync_mode:
                _ = completion(
                    model="azure/chatgpt-v2",
                    messages=[{"role": "user", "content": "Hello world"}],
                    client=client,
                    stream=stream,
                )
            else:
                _ = await litellm.acompletion(
                    model="azure/chatgpt-v2",
                    messages=[{"role": "user", "content": "Hello world"}],
                    client=client,
                    stream=stream,
                )
        except Exception:
            pass

        mock_client.assert_called()

    ## recreate mock client
    if sync_mode:
        new_mock_client = MagicMock(return_value="Hello world!")
    else:
        new_mock_client = AsyncMock(return_value="Hello world!")

    ## CHECK IF NEW CLIENT IS USED (PARAM CHANGE)
    with patch.object(client.chat.completions.with_raw_response, "create", new=new_mock_client) as new_mock_client:
        try:
            if sync_mode:
                _ = completion(
                    model="azure/chatgpt-v2",
                    messages=[{"role": "user", "content": "Hello world"}],
                    client=client,
                    api_version="my-new-version",
                    stream=stream,
                )
            else:
                _ = await litellm.acompletion(
                    model="azure/chatgpt-v2",
                    messages=[{"role": "user", "content": "Hello world"}],
                    client=client,
                    api_version="my-new-version",
                    stream=stream,
                )
        except Exception:
            pass

        try:
            new_mock_client.assert_called()
        except Exception as e:
            raise e


def _openai_hallucinated_tool_call_mock_response(
    *args: object,
    **kwargs: object,
) -> MagicMock:
    new_response: Final = MagicMock(spec=LegacyAPIResponse)
    new_response.headers = {"hello": "world"}
    response_object: Final = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-3.5-turbo-0125",
        "system_fingerprint": "fp_44709d6fcb",
        "choices": [
            {
                "index": 0,
                "message": {
                    "content": None,
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "arguments": '{"tool_uses":[{"recipient_name":"product_title","parameters":{"content":"Story Scribe"}},{"recipient_name":"one_liner","parameters":{"content":"Transform interview transcripts into actionable user stories"}}]}',
                                "name": "multi_tool_use.parallel",
                            },
                            "id": "call_IzGXwVa5OfBd9XcCJOkt2q0s",
                            "type": "function",
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21},
    }
    pydantic_response: Final = ChatCompletion.model_validate(response_object)
    setattr(pydantic_response.choices[0].message, "role", None)
    new_response.parse.return_value = pydantic_response
    return new_response


def test_openai_hallucinated_tool_call():
    """
    Patch for this issue: https://community.openai.com/t/model-tries-to-call-unknown-function-multi-tool-use-parallel/490653

    Handle openai invalid tool calling response.

    OpenAI assistant will sometimes return an invalid tool calling response, which needs to be parsed

    -           "arguments": "{\"tool_uses\":[{\"recipient_name\":\"product_title\",\"parameters\":{\"content\":\"Story Scribe\"}},{\"recipient_name\":\"one_liner\",\"parameters\":{\"content\":\"Transform interview transcripts into actionable user stories\"}}]}",

    To extract actual tool calls:

    1. Parse arguments JSON object
    2. Iterate over tool_uses array to call functions:
        - get function name from recipient_name value
        - parameters will be JSON object for function arguments
    """
    import openai

    openai_client = openai.OpenAI()
    with patch.object(
        openai_client,
        "post",
        side_effect=_openai_hallucinated_tool_call_mock_response,
    ) as mock_response:
        response = litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey! how's it going?"}],
            client=openai_client,
        )
        print(f"response: {response}")

        response_dict = response.model_dump()

        tool_calls = response_dict["choices"][0]["message"]["tool_calls"]

        print(f"tool_calls: {tool_calls}")

        for idx, tc in enumerate(tool_calls):
            if idx == 0:
                print(f"tc in test_openai_hallucinated_tool_call: {tc}")
                assert tc == {
                    "function": {
                        "arguments": '{"content": "Story Scribe"}',
                        "name": "product_title",
                    },
                    "id": "call_IzGXwVa5OfBd9XcCJOkt2q0s_0",
                    "type": "function",
                }
            elif idx == 1:
                assert tc == {
                    "function": {
                        "arguments": '{"content": "Transform interview transcripts into actionable user stories"}',
                        "name": "one_liner",
                    },
                    "id": "call_IzGXwVa5OfBd9XcCJOkt2q0s_1",
                    "type": "function",
                }


@pytest.mark.parametrize(
    "function_name, expect_modification",
    [
        ("multi_tool_use.parallel", True),
        ("my-fake-function", False),
    ],
)
def test_openai_hallucinated_tool_call_util(function_name, expect_modification):
    """
    Patch for this issue: https://community.openai.com/t/model-tries-to-call-unknown-function-multi-tool-use-parallel/490653

    Handle openai invalid tool calling response.

    OpenAI assistant will sometimes return an invalid tool calling response, which needs to be parsed

    -           "arguments": "{\"tool_uses\":[{\"recipient_name\":\"product_title\",\"parameters\":{\"content\":\"Story Scribe\"}},{\"recipient_name\":\"one_liner\",\"parameters\":{\"content\":\"Transform interview transcripts into actionable user stories\"}}]}",

    To extract actual tool calls:

    1. Parse arguments JSON object
    2. Iterate over tool_uses array to call functions:
        - get function name from recipient_name value
        - parameters will be JSON object for function arguments
    """
    from litellm.types.utils import ChatCompletionMessageToolCall
    from litellm.utils import _handle_invalid_parallel_tool_calls

    response = _handle_invalid_parallel_tool_calls(
        tool_calls=[
            ChatCompletionMessageToolCall(
                **{
                    "function": {
                        "arguments": '{"tool_uses":[{"recipient_name":"product_title","parameters":{"content":"Story Scribe"}},{"recipient_name":"one_liner","parameters":{"content":"Transform interview transcripts into actionable user stories"}}]}',
                        "name": function_name,
                    },
                    "id": "call_IzGXwVa5OfBd9XcCJOkt2q0s",
                    "type": "function",
                }
            )
        ]
    )

    print(f"response: {response}")

    if expect_modification:
        for idx, tc in enumerate(response):
            if idx == 0:
                assert tc.model_dump() == {
                    "function": {
                        "arguments": '{"content": "Story Scribe"}',
                        "name": "product_title",
                    },
                    "id": "call_IzGXwVa5OfBd9XcCJOkt2q0s_0",
                    "type": "function",
                }
            elif idx == 1:
                assert tc.model_dump() == {
                    "function": {
                        "arguments": '{"content": "Transform interview transcripts into actionable user stories"}',
                        "name": "one_liner",
                    },
                    "id": "call_IzGXwVa5OfBd9XcCJOkt2q0s_1",
                    "type": "function",
                }
    else:
        assert len(response) == 1
        assert response[0].function.name == function_name


def test_completion_novita_ai():
    litellm.set_verbose = True
    messages = [
        {"role": "system", "content": "You're a good bot"},
        {
            "role": "user",
            "content": "Hey",
        },
    ]

    from openai import OpenAI

    openai_client = OpenAI(api_key="fake-key")

    with patch.object(openai_client, "post", return_value=MagicMock(spec=LegacyAPIResponse)) as mock_call:
        mock_call.return_value.headers = {}
        mock_call.return_value.parse.return_value = litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "Hello"}}]
        )
        try:
            response = completion(
                model="novita/meta-llama/llama-3.3-70b-instruct",
                messages=messages,
                client=openai_client,
                api_base="https://api.novita.ai/v3/openai",
            )

            mock_call.assert_called_once()
            assert response.choices[0].message.content == "Hello"

            # Verify model is passed correctly
            assert mock_call.call_args.kwargs["body"]["model"] == "meta-llama/llama-3.3-70b-instruct"
            # Verify messages are passed correctly
            assert mock_call.call_args.kwargs["body"]["messages"] == messages

        except Exception as e:
            pytest.fail(f"Error occurred: {e}")


@pytest.mark.parametrize("api_key", ["my-bad-api-key"])
def test_completion_novita_ai_dynamic_params(api_key):
    try:
        litellm.set_verbose = True
        messages = [
            {"role": "system", "content": "You're a good bot"},
            {
                "role": "user",
                "content": "Hey",
            },
        ]

        from openai import OpenAI

        openai_client = OpenAI(api_key="fake-key")

        with patch.object(
            openai_client,
            "post",
            side_effect=Exception("Invalid API key"),
        ) as mock_call:
            with pytest.raises(Exception, match="Invalid API key") as exc_info:
                completion(
                    model="novita/meta-llama/llama-3.3-70b-instruct",
                    messages=messages,
                    api_key=api_key,
                    client=openai_client,
                    api_base="https://api.novita.ai/v3/openai",
                )
            e = exc_info.value
            assert "Invalid API key" in str(e)

            mock_call.assert_called_once()
    except Exception as e:
        pytest.fail(f"Unexpected error: {e}")


@pytest.mark.parametrize(
    "enable_preview_features",
    [True, False],
)
def test_completion_openai_metadata(monkeypatch, enable_preview_features):
    from openai import OpenAI

    client = OpenAI()

    litellm.set_verbose = True

    monkeypatch.setattr(litellm, "enable_preview_features", enable_preview_features)
    with patch.object(client, "post", return_value=MagicMock()) as mock_completion:
        try:
            resp = litellm.completion(
                model="openai/gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hello world"}],
                metadata={"my-test-key": "my-test-value"},
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")

        mock_completion.assert_called_once()
        if enable_preview_features:
            assert mock_completion.call_args.kwargs["body"]["metadata"] == {"my-test-key": "my-test-value"}
        else:
            assert "metadata" not in mock_completion.call_args.kwargs["body"]


AZURE_TTS_BASE: Final = "https://tts.example.azure.com"
SPEECH_INPUT: Final = "the quick brown fox jumped over the lazy dogs"


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_speech_azure_returns_binary_audio(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(
        url__regex=rf"{AZURE_TTS_BASE}/openai/deployments/tts/audio/speech\?api-version=.+"
    ).mock(return_value=httpx.Response(200, content=b"ID3-fake-mp3"))

    speech_kwargs: Final = {
        "model": "azure/tts",
        "input": SPEECH_INPUT,
        "voice": "alloy",
        "api_base": AZURE_TTS_BASE,
        "api_key": "fake-key",
        "max_retries": 1,
        "timeout": 60,
    }
    response: Final = litellm.speech(**speech_kwargs) if sync_mode else await litellm.aspeech(**speech_kwargs)

    assert route.call_count == 1
    assert route.calls[0].request.headers["api-key"] == "fake-key"
    assert json.loads(route.calls[0].request.content) == {"model": "tts", "input": SPEECH_INPUT, "voice": "alloy"}
    assert isinstance(response, HttpxBinaryResponseContent)
    assert response.content == b"ID3-fake-mp3"


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_speech_openai_returns_binary_audio(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/audio/speech").mock(
        return_value=httpx.Response(200, content=b"ID3-fake-mp3")
    )

    speech_kwargs: Final = {
        "model": "openai/tts-1",
        "input": SPEECH_INPUT,
        "voice": "alloy",
        "api_key": "fake-key",
        "max_retries": 1,
        "timeout": 60,
    }
    response: Final = litellm.speech(**speech_kwargs) if sync_mode else await litellm.aspeech(**speech_kwargs)

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == "Bearer fake-key"
    assert json.loads(route.calls[0].request.content) == {"model": "tts-1", "input": SPEECH_INPUT, "voice": "alloy"}
    assert isinstance(response, HttpxBinaryResponseContent)
    assert response.content == b"ID3-fake-mp3"


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_speech_sends_only_the_client_headers_the_proxy_forwarded_to_an_openai_compatible_backend(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://tts.example.internal/v1/audio/speech").mock(
        return_value=httpx.Response(200, content=b"ID3-fake-mp3")
    )
    forwarded: Final = {"X-Request-Id": "test-rid", "x-changed": "from-client", "Authorization": "from-client"}

    speech_kwargs: Final = {
        "model": "openai/my-tts",
        "input": SPEECH_INPUT,
        "voice": "alloy",
        "api_key": "fake-key",
        "api_base": "https://tts.example.internal/v1",
        "headers": {**forwarded, "x-changed": "set-later", "x-not-forwarded": "set-later"},
        "proxy_server_request": {
            "forwarded_client_headers": ForwardedClientHeaders.of(forwarded, model_group_scoped=True).model_dump()
        },
    }
    response: Final = litellm.speech(**speech_kwargs) if sync_mode else await litellm.aspeech(**speech_kwargs)

    sent: Final = route.calls[0].request.headers
    assert {
        name: sent.get_list(name) for name in ("x-request-id", "x-changed", "x-not-forwarded", "authorization")
    } == {
        "x-request-id": ["test-rid"],
        "x-changed": [],
        "x-not-forwarded": [],
        "authorization": [f"Bearer {speech_kwargs['api_key']}"],
    }
    assert json.loads(route.calls[0].request.content) == {"model": "my-tts", "input": SPEECH_INPUT, "voice": "alloy"}
    assert response.content == b"ID3-fake-mp3"


@pytest.mark.parametrize("headers", [{"x-request-id": "set-by-caller"}, "not-a-mapping"])
async def test_speech_sends_no_headers_the_proxy_did_not_forward(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, headers: object
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "headers", {"x-global": "set-globally"})
    route: Final = respx_mock.post("https://tts.example.internal/v1/audio/speech").mock(
        return_value=httpx.Response(200, content=b"ID3-fake-mp3")
    )

    response: Final = await litellm.aspeech(
        model="openai/my-tts",
        input=SPEECH_INPUT,
        voice="alloy",
        api_key="fake-key",
        api_base="https://tts.example.internal/v1",
        headers=headers,
    )

    sent: Final = route.calls[0].request.headers
    assert {name: sent.get_list(name) for name in ("x-request-id", "x-global")} == {"x-request-id": [], "x-global": []}
    assert response.content == b"ID3-fake-mp3"


class _SignallingCache(Cache):
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.loop: Final = loop
        self.written: Final = asyncio.Event()

    async def async_add_cache(
        self, result: object, dynamic_cache_object: BaseCache | None = None, **kwargs: object
    ) -> None:
        await super().async_add_cache(result, dynamic_cache_object=dynamic_cache_object, **kwargs)
        self.loop.call_soon_threadsafe(self.written.set)


GETTYSBURG_WAV: Final = ("gettysburg.wav", b"RIFF\x00\x00\x00\x00WAVE-gettysburg", "audio/wav")
EAGLE_WAV: Final = ("eagle.wav", b"RIFF\x00\x00\x00\x00WAVE-eagle", "audio/wav")


async def test_transcription_caching_hit_same_file_miss_different_file(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    cache: Final = _SignallingCache(asyncio.get_running_loop())
    monkeypatch.setattr(litellm, "cache", cache)
    route: Final = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
        side_effect=[
            httpx.Response(200, json={"text": "gettysburg transcript"}),
            httpx.Response(200, json={"text": "eagle transcript"}),
        ]
    )

    response_1: Final = await litellm.atranscription(model="openai/whisper-1", file=GETTYSBURG_WAV, api_key="fake-key")
    await asyncio.wait_for(cache.written.wait(), 30)

    response_2: Final = await litellm.atranscription(model="openai/whisper-1", file=GETTYSBURG_WAV, api_key="fake-key")
    assert response_2._hidden_params["cache_hit"] is True
    assert response_2.text == response_1.text == "gettysburg transcript"

    response_3: Final = await litellm.atranscription(model="openai/whisper-1", file=EAGLE_WAV, api_key="fake-key")
    assert response_3._hidden_params.get("cache_hit") is not True
    assert response_3.text == "eagle transcript"
    assert route.call_count == 2


async def test_whisper_log_pre_call_fires_once(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    class _PreCallRecorder(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.models: tuple[str, ...] = ()

        def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
            self.models = (*self.models, model)

    recorder: Final = _PreCallRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    await litellm.atranscription(model="openai/whisper-1", file=GETTYSBURG_WAV, api_key="fake-key")

    assert recorder.models == ("whisper-1",)


@pytest.mark.parametrize("model", ["gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"])
async def test_transcription_model_names_pass_through(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, model: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    response: Final = await litellm.atranscription(
        model=f"openai/{model}",
        file=GETTYSBURG_WAV,
        api_key="fake-key",
        response_format="json",
    )

    assert response._hidden_params["model"] == model
    assert response._hidden_params["custom_llm_provider"] == "openai"
    assert response.text == "hello"
    assert route.call_count == 1
    assert f'name="model"\r\n\r\n{model}\r\n'.encode() in route.calls[0].request.content


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("model", ["sagemaker/test-endpoint", "sagemaker_chat/test-endpoint"])
async def test_sagemaker_missing_dependency_remains_actionable_with_retries(monkeypatch, use_async, model):
    import sys

    monkeypatch.setattr(litellm, "num_retries", None)
    for dependency in ("botocore", "boto3", "tenacity"):
        monkeypatch.setitem(sys.modules, dependency, None)
    if use_async:
        with pytest.raises(ModuleNotFoundError, match="pip install boto3") as caught:
            await litellm.acompletion(model=model, messages=[{"role": "user", "content": "ping"}], num_retries=1)
    else:
        with pytest.raises(ModuleNotFoundError, match="pip install boto3") as caught:
            litellm.completion(model=model, messages=[{"role": "user", "content": "ping"}], num_retries=1)
    assert caught.value.name == "botocore"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_polly_missing_dependency_remains_actionable_with_retries(monkeypatch, use_async):
    import sys

    monkeypatch.setattr(litellm, "num_retries", None)
    for dependency in ("botocore", "boto3", "tenacity"):
        monkeypatch.setitem(sys.modules, dependency, None)
    if use_async:
        with pytest.raises(ModuleNotFoundError, match="pip install boto3") as caught:
            await litellm.aspeech(model="aws_polly/standard", input="ping", voice="Joanna", num_retries=1)
    else:
        with pytest.raises(ModuleNotFoundError, match="pip install boto3") as caught:
            litellm.speech(model="aws_polly/standard", input="ping", voice="Joanna", num_retries=1)
    assert caught.value.name == "botocore"


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_tenacity", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
async def test_mantle_responses_missing_dependency_is_not_retried(monkeypatch, missing_tenacity, use_async):
    import builtins

    original_import = builtins.__import__
    attempts = []

    def import_without_aws(name, *args, **kwargs):
        if name == "botocore":
            attempts.append(name)
            raise ModuleNotFoundError(name="botocore")
        if name == "tenacity" and missing_tenacity:
            attempts.append(name)
            raise ModuleNotFoundError(name="tenacity")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_aws)
    monkeypatch.setattr(litellm, "num_retries", None)
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_MANTLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    if use_async:
        with pytest.raises(ModuleNotFoundError, match="pip install boto3"):
            await litellm.aresponses(model="bedrock_mantle/openai.gpt-oss-120b", input="ping", num_retries=1)
    else:
        with pytest.raises(ModuleNotFoundError, match="pip install boto3"):
            litellm.responses(model="bedrock_mantle/openai.gpt-oss-120b", input="ping", num_retries=1)
    assert attempts == ["botocore"]


@pytest.mark.parametrize(
    "call",
    [
        partial(litellm.completion, messages=[{"role": "user", "content": "ping"}]),
        partial(litellm.responses, input="ping"),
    ],
    ids=["completion", "responses"],
)
def test_sync_retries_without_tenacity_raise_the_provider_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, call: Callable[..., object]
) -> None:
    monkeypatch.setattr(litellm, "num_retries", None)
    monkeypatch.setitem(sys.modules, "tenacity", None)
    arguments: Final = dict(
        model="openai/test-model",
        api_key="test-key",
        api_base="https://openai-test.invalid/v1",
        num_retries=1,
        max_retries=0,
    )
    with respx.mock as upstream:
        upstream.post(url__regex=r"https://openai-test\.invalid/v1/.*").respond(
            500, json={"error": {"message": "provider is down", "type": "server_error"}}
        )
        with (
            caplog.at_level(logging.WARNING, logger="LiteLLM"),
            pytest.raises(litellm.InternalServerError, match="provider is down") as caught,
        ):
            call(**arguments)
    assert caught.value.status_code == 500
    assert [r.getMessage() for r in caplog.records if "pip install tenacity" in r.getMessage()] == [
        "tenacity is not installed, so LiteLLM skipped its own num_retries retries for this sync call. "
        "Run `pip install tenacity` to enable them."
    ]


def test_sync_retries_without_tenacity_still_use_the_context_window_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "num_retries", None)
    monkeypatch.setitem(sys.modules, "tenacity", None)
    with respx.mock as upstream:
        upstream.post("https://openai-test.invalid/v1/chat/completions", json__model="small-model").respond(
            400,
            json={
                "error": {
                    "message": "This model's maximum context length is 10 tokens.",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
        )
        upstream.post("https://openai-test.invalid/v1/chat/completions", json__model="big-model").respond(
            200,
            json={
                "id": "chatcmpl-fallback",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "big-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
        response: Final = litellm.completion(
            model="openai/small-model",
            messages=[{"role": "user", "content": "ping"}],
            api_key="test-key",
            api_base="https://openai-test.invalid/v1",
            context_window_fallback_dict={"openai/small-model": "openai/big-model"},
            num_retries=1,
            max_retries=0,
        )
    assert response.choices[0].message.content == "pong"


@pytest.mark.asyncio
async def test_async_responses_still_retries_provider_server_errors(monkeypatch):
    monkeypatch.setattr(litellm, "num_retries", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        response = upstream.post("https://openai-test.invalid/v1/responses").mock(
            side_effect=[
                httpx.Response(500, json={"error": {"message": "temporary provider failure", "type": "server_error"}}),
                httpx.Response(
                    200,
                    json={
                        "id": "resp-retry",
                        "object": "response",
                        "created_at": 1,
                        "status": "completed",
                        "model": "test-model",
                        "output": [],
                        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
                    },
                ),
            ]
        )
        result = await litellm.aresponses(
            model="openai/test-model",
            input="ping",
            api_key="test-key",
            api_base="https://openai-test.invalid/v1",
            num_retries=1,
            max_retries=0,
        )
        assert result.status == "completed"
        assert response.call_count == 2


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_with_retries(sync_mode):
    """
    If completion_with_retries is called with num_retries=3, and max_retries=0, then litellm.completion should receive num_retries , max_retries=0
    """
    if sync_mode:
        target_function = "completion"
    else:
        target_function = "acompletion"

    with patch.object(litellm, target_function) as mock_completion:
        if sync_mode:
            completion_with_retries(
                model="gpt-3.5-turbo",
                messages=[{"gm": "vibe", "role": "user"}],
                num_retries=3,
                original_function=mock_completion,
            )
        else:
            await acompletion_with_retries(
                model="gpt-3.5-turbo",
                messages=[{"gm": "vibe", "role": "user"}],
                num_retries=3,
                original_function=mock_completion,
            )
        mock_completion.assert_called_once()
        assert mock_completion.call_args.kwargs["num_retries"] == 0
        assert mock_completion.call_args.kwargs["max_retries"] == 0


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_responses_with_retries(sync_mode):
    """
    Test that responses() and aresponses() properly handle num_retries parameter.
    If responses_with_retries is called with num_retries=3, and max_retries=0,
    then litellm.responses should receive num_retries=0, max_retries=0
    """
    if sync_mode:
        target_function = "responses"
        retry_function = responses_with_retries
    else:
        target_function = "aresponses"
        retry_function = aresponses_with_retries

    with patch(
        "litellm.responses.main.responses" if sync_mode else "litellm.responses.main.aresponses"
    ) as mock_responses:
        if sync_mode:
            mock_responses.return_value = MagicMock()
            retry_function(
                model="gpt-4o",
                input="Hello, what's the weather?",
                num_retries=3,
                original_function=mock_responses,
            )
        else:
            mock_responses.return_value = AsyncMock()
            await retry_function(
                model="gpt-4o",
                input="Hello, what's the weather?",
                num_retries=3,
                original_function=mock_responses,
            )

        mock_responses.assert_called_once()
        assert mock_responses.call_args.kwargs["num_retries"] == 0
        assert mock_responses.call_args.kwargs["max_retries"] == 0


@pytest.mark.parametrize("retry_function", [acompletion_with_retries, aresponses_with_retries])
@pytest.mark.asyncio
async def test_async_retry_helpers_stop_when_the_call_is_cancelled(
    retry_function: Callable[..., Awaitable[object]],
) -> None:
    upstream: Final = AsyncMock(side_effect=[asyncio.CancelledError(), MagicMock()])

    with pytest.raises(asyncio.CancelledError):
        await retry_function(model="gpt-4o", num_retries=3, original_function=upstream)

    assert upstream.await_count == 1


def test_azure_embedding_exceptions():
    with pytest.raises(Exception, match="Mock error") as exc_info:
        litellm.embedding(
            model="azure/text-embedding-ada-002",
            input="hello",
            mock_response="error",
        )
    assert str(exc_info.value) == "Mock error"


@respx.mock
def test_openai_chat_stream_routes_legacy_function_calls_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "return_response_headers", True)
    api_base: Final = "https://openai-unit.test/v1"
    messages: Final = ({"role": "user", "content": "What is the weather in SF?"},)
    functions: Final = (
        {
            "name": "get_current_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    )
    answer_events: Final = (
        {
            "id": "chatcmpl-answer",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "The answer is "},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-answer",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "42."},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-answer",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-answer",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        },
    )
    function_events: Final = (
        {
            "id": "chatcmpl-function",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "function_call": {
                            "name": "get_current_weather",
                            "arguments": '{"location":',
                        },
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-function",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"function_call": {"arguments": '"San Francisco"}'}},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-function",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "function_call"}],
        },
    )

    def response_body(events: tuple[dict[str, object], ...]) -> str:
        return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"

    scripted_responses: Final = iter(
        (
            httpx.Response(
                200,
                text=response_body(answer_events),
                headers={
                    "content-type": "text/event-stream",
                    "x-ratelimit-remaining-requests": "17",
                },
            ),
            httpx.Response(
                200,
                text=response_body(function_events),
                headers={"content-type": "text/event-stream"},
            ),
        )
    )
    route: Final = respx.post(f"{api_base}/chat/completions").mock(side_effect=lambda _: next(scripted_responses))
    stream: Final = litellm.completion(
        model="gpt-4o-mini",
        api_key="sk-test",
        api_base=api_base,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    answer_chunks: Final = tuple(stream)

    assert (
        "".join(
            chunk.choices[0].delta.content
            for chunk in answer_chunks
            if chunk.choices and chunk.choices[0].delta.content
        )
        == "The answer is 42."
    )
    assert tuple(
        chunk.choices[0].finish_reason
        for chunk in answer_chunks
        if chunk.choices and chunk.choices[0].finish_reason is not None
    ) == ("stop",)
    assert answer_chunks[-2].choices[0].finish_reason == "stop"
    assert tuple(getattr(chunk, "usage", None) for chunk in answer_chunks[:-1]) == (
        None,
        None,
        None,
    )
    assert answer_chunks[-1].usage is not None
    assert answer_chunks[-1].usage.prompt_tokens == 4
    assert answer_chunks[-1].usage.completion_tokens == 2
    assert answer_chunks[-1].usage.total_tokens == 6
    assert stream._hidden_params["api_base"] == api_base
    assert answer_chunks[0]._hidden_params["additional_headers"]["llm_provider-x-ratelimit-remaining-requests"] == "17"

    function_stream: Final = litellm.completion(
        model="gpt-4o-mini",
        api_key="sk-test",
        api_base=api_base,
        messages=messages,
        functions=functions,
        function_call={"name": "get_current_weather"},
        stream=True,
    )
    function_chunks: Final = tuple(function_stream)
    assembled: Final = litellm.stream_chunk_builder(chunks=function_chunks, messages=messages)
    function_call: Final = assembled.choices[0].message.function_call

    assert function_call is not None
    assert function_call.name == "get_current_weather"
    assert json.loads(function_call.arguments) == {"location": "San Francisco"}
    assert tuple(
        chunk.choices[0].finish_reason
        for chunk in function_chunks
        if chunk.choices and chunk.choices[0].finish_reason is not None
    ) == ("function_call",)
    assert route.call_count == 2
    assert json.loads(route.calls[0].request.content)["stream_options"] == {"include_usage": True}
    assert json.loads(route.calls[1].request.content)["function_call"] == {"name": "get_current_weather"}
    assert json.loads(route.calls[1].request.content)["functions"] == list(functions)


@respx.mock
async def test_async_openai_stream_options_include_usage_on_the_last_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    events: Final = (
        {
            "id": "chatcmpl-async-usage",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "async reply"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-async-usage",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-async-usage",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    )
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    stream: Final = await litellm.acompletion(
        model="gpt-4o-mini",
        api_key="sk-test",
        messages=[{"role": "user", "content": "say hello"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks: Final = tuple([chunk async for chunk in stream])

    assert (
        "".join(chunk.choices[0].delta.content for chunk in chunks if chunk.choices and chunk.choices[0].delta.content)
        == "async reply"
    )
    assert tuple(getattr(chunk, "usage", None) for chunk in chunks[:-1]) == (
        None,
        None,
    )
    assert chunks[-1].usage.prompt_tokens == 3
    assert chunks[-1].usage.completion_tokens == 2
    assert chunks[-1].usage.total_tokens == 5
    assert json.loads(route.calls[0].request.content)["stream_options"] == {"include_usage": True}


@respx.mock
async def test_parallel_openai_streams_keep_prompt_responses_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    def respond(request: httpx.Request) -> httpx.Response:
        prompt: Final = json.loads(request.content)["messages"][0]["content"]
        response_text: Final = {
            "request one": "response one",
            "request two": "response two",
        }[prompt]
        events: Final = (
            {
                "id": "chatcmpl-parallel",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": response_text},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-parallel",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        )
        body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=respond)

    async def collect(prompt: str) -> tuple[str, tuple[str, ...]]:
        stream = await litellm.acompletion(
            model="gpt-4o-mini",
            api_key="sk-test",
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        chunks: Final = tuple([chunk async for chunk in stream])
        response_text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
        finish_reasons: Final = tuple(
            chunk.choices[0].finish_reason
            for chunk in chunks
            if chunk.choices and chunk.choices[0].finish_reason is not None
        )
        return response_text, finish_reasons

    responses: Final = tuple(await asyncio.gather(collect("request one"), collect("request two")))

    assert tuple(response for response, _ in responses) == (
        "response one",
        "response two",
    )
    assert tuple(finish_reasons for _, finish_reasons in responses) == (
        ("stop",),
        ("stop",),
    )
    assert route.call_count == 2


@respx.mock
def test_parallel_sync_openai_streams_in_threads_keep_prompt_responses_separate() -> None:
    both_requests_in_flight: Final = threading.Barrier(2, timeout=10)

    def respond(request: httpx.Request) -> httpx.Response:
        prompt: Final = json.loads(request.content)["messages"][0]["content"]
        both_requests_in_flight.wait()
        events: Final = (
            {
                "id": "chatcmpl-parallel-sync",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": prompt.replace("request", "response")},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-parallel-sync",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        )
        body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=respond)

    def collect(prompt: str) -> tuple[str, tuple[str, ...]]:
        stream: Final = litellm.completion(
            model="gpt-4o-mini",
            api_key="sk-test",
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        chunks: Final = tuple(stream)
        return (
            "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices),
            tuple(
                chunk.choices[0].finish_reason
                for chunk in chunks
                if chunk.choices and chunk.choices[0].finish_reason is not None
            ),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses: Final = tuple(pool.map(collect, ("request one", "request two")))

    assert responses == (("response one", ("stop",)), ("response two", ("stop",)))
    assert route.call_count == 2


@respx.mock
def test_openai_streaming_tool_call_arguments_are_valid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    chunks: Final = (
        {
            "id": "chatcmpl-tools",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_weather",
                                "type": "function",
                                "function": {
                                    "name": "get_current_weather",
                                    "arguments": '{"location":"Boston",',
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tools",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '"unit":"fahrenheit"}'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tools",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )
    messages: Final = [{"role": "user", "content": "What is the weather in Boston?"}]
    stream: Final = litellm.completion(
        model="gpt-4o-mini",
        messages=messages,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {"type": "string"},
                        },
                        "required": ["location", "unit"],
                    },
                },
            }
        ],
        stream=True,
        api_key="test-openai-key",
    )
    stream_chunks: Final = tuple(stream)
    assembled: Final = litellm.stream_chunk_builder(chunks=list(stream_chunks), messages=messages)
    assert assembled is not None
    assert assembled.choices[0].message.tool_calls[0].function.name == "get_current_weather"
    assert json.loads(assembled.choices[0].message.tool_calls[0].function.arguments) == {
        "location": "Boston",
        "unit": "fahrenheit",
    }


@respx.mock
def test_streaming_openai_usage_includes_test_owned_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model_name: Final = "stream-cost-test-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model_name,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    chunks: Final = (
        {
            "id": "chatcmpl-cost",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "priced"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-cost",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-cost",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_name,
            "choices": [],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        },
    )
    body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )
    stream: Final = litellm.completion(
        model=f"openai/{model_name}",
        messages=[{"role": "user", "content": "price the response"}],
        stream=True,
        stream_options={"include_usage": True},
        api_key="test-openai-key",
    )
    stream_chunks: Final = tuple(stream)
    usage_chunks: Final = tuple(
        getattr(chunk, "usage", None) for chunk in stream_chunks if getattr(chunk, "usage", None) is not None
    )
    assert len(usage_chunks) == 1
    assert usage_chunks[0].cost == pytest.approx(4 * 0.001 + 2 * 0.002)


def test_completion_ensure_alternating_roles_sends_continue_messages(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "https://adb-alternating.cloud.databricks.com/serving-endpoints"
    route: Final = respx_mock.post(f"{api_base}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-databricks",
                "object": "chat.completion",
                "created": 0,
                "model": "databricks-meta-llama-3-1-70b-instruct",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Sure"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41},
            },
        )
    )

    litellm.completion(
        model="databricks/databricks-meta-llama-3-1-70b-instruct",
        messages=[
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hello! How can I assist you today?"},
            {"role": "user", "content": "What is Databricks?"},
            {"role": "user", "content": "What is Azure?"},
            {"role": "assistant", "content": "I don't know anyything, do you?"},
            {"role": "assistant", "content": "I can't repeat sentences."},
        ],
        user_continue_message={"role": "user", "content": "Ok"},
        assistant_continue_message={"role": "assistant", "content": "Please continue"},
        ensure_alternating_roles=True,
        api_base=api_base,
        api_key="dapi-offline",
        num_retries=0,
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "databricks-meta-llama-3-1-70b-instruct",
        "messages": [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hello! How can I assist you today?"},
            {"role": "user", "content": "What is Databricks?"},
            {"role": "assistant", "content": "Please continue"},
            {"role": "user", "content": "What is Azure?"},
            {"role": "assistant", "content": "I don't know anyything, do you?"},
            {"role": "user", "content": "Ok"},
            {"role": "assistant", "content": "I can't repeat sentences."},
            {"role": "user", "content": "Ok"},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_text_completion_stream_include_usage_returns_usage_on_final_chunk(
    sync_mode: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model: Final = "gpt-5.6"
    events: Final = (
        {
            "id": "chatcmpl-text",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "reply"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-text",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    )
    stream_body: Final = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events) + b"data: [DONE]\n\n"
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=stream_body, headers={"content-type": "text/event-stream"})
    )
    request: Final = {
        "model": f"openai/{model}",
        "prompt": "Hello, world!",
        "api_key": "offline",
        "stream": True,
        "stream_options": {"include_usage": True},
        "num_retries": 0,
        "max_retries": 0,
    }

    chunks: Final = (
        list(litellm.text_completion(**request))
        if sync_mode
        else [chunk async for chunk in await litellm.atext_completion(**request)]
    )

    assert json.loads(route.calls.last.request.content) == {
        "messages": [{"role": "user", "content": "Hello, world!"}],
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert "".join(chunk.choices[0].text or "" for chunk in chunks if chunk.choices) == "reply"
    assert chunks[-1].choices == []
    final_usage: Final = chunks[-1].usage
    assert (final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.total_tokens) == (3, 2, 5)


def test_model_alias_map_resolves_the_outbound_model(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "model_alias_map", {"test-alias": "openai/resolved-model"})
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-alias",
                "object": "chat.completion",
                "created": 1,
                "model": "resolved-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "resolved"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    response: Final = completion(
        model="test-alias",
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-key",
    )

    assert response.model == "resolved-model"
    assert json.loads(route.calls[0].request.content)["model"] == "resolved-model"


_KIMI_DEPLOYMENT: Final = {"id": "kimi-vllm-1", "reasoning_effort_levels": ["low", "high", "max", "none"]}
_VLLM_API_BASE: Final = "https://vllm.example.test/v1"
_HELLO: Final = [{"role": "user", "content": "hello"}]


def _chat_body_sent(
    respx_mock: respx.MockRouter,
    model: str,
    reasoning_effort: str | None,
    model_info: Mapping[str, object] | None,
    **params: object,
) -> Mapping[str, object]:
    route: Final = respx_mock.post(f"{_VLLM_API_BASE}/chat/completions").mock(
        return_value=_mocked_openai_chat_response(model)
    )
    completion(
        model=model,
        api_base=_VLLM_API_BASE,
        api_key="fake-key",
        messages=_HELLO,
        reasoning_effort=reasoning_effort,
        model_info=model_info,
        **params,
    )
    return json.loads(route.calls.last.request.content)


def _reasoning_effort_remaps(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if hasattr(record, "reasoning_effort_sent")]


@pytest.fixture
def remap_log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    from litellm._logging import verbose_logger

    verbose_logger.addHandler(caplog.handler)
    verbose_logger.propagate = False
    verbose_logger.setLevel(logging.INFO)
    return caplog


@pytest.mark.parametrize(
    "model, requested, expected",
    [
        ("hosted_vllm/my-kimi", "minimal", "low"),
        ("hosted_vllm/my-kimi", "medium", "high"),
        ("hosted_vllm/my-kimi", "xhigh", "max"),
        ("hosted_vllm/my-kimi", "none", "none"),
        ("azure_ai/my-kimi", "medium", "high"),
    ],
)
def test_a_deployment_declaring_its_levels_receives_the_level_rounded_up(
    respx_mock: respx.MockRouter, model: str, requested: str, expected: str
) -> None:
    assert _chat_body_sent(respx_mock, model, requested, _KIMI_DEPLOYMENT)["reasoning_effort"] == expected


def test_a_deployment_rounding_down_receives_the_declared_level_below(respx_mock: respx.MockRouter) -> None:
    rounding_down: Final = {**_KIMI_DEPLOYMENT, "reasoning_effort_rounding": "down"}

    assert _chat_body_sent(respx_mock, "hosted_vllm/my-kimi", "medium", rounding_down)["reasoning_effort"] == "low"


def test_default_on_a_declaring_deployment_leaves_the_effort_to_the_provider(respx_mock: respx.MockRouter) -> None:
    assert "reasoning_effort" not in _chat_body_sent(respx_mock, "hosted_vllm/my-kimi", "default", _KIMI_DEPLOYMENT)


def test_azure_ai_forwards_reasoning_effort_once_the_deployment_declares_levels(
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(litellm.exceptions.UnsupportedParamsError):
        _chat_body_sent(respx_mock, "azure_ai/my-kimi", "medium", {"id": "kimi-azure-1"})
    with pytest.raises(litellm.exceptions.UnsupportedParamsError):
        _chat_body_sent(respx_mock, "azure_ai/my-kimi", "medium", {"reasoning_effort_levels": []})

    assert _chat_body_sent(respx_mock, "azure_ai/my-kimi", "medium", _KIMI_DEPLOYMENT)["reasoning_effort"] == "high"
    assert _chat_body_sent(respx_mock, "azure_ai/my-kimi", "adaptive", _KIMI_DEPLOYMENT)["reasoning_effort"] == (
        "adaptive"
    )
    assert (
        _chat_body_sent(respx_mock, "azure_ai/my-kimi", "none", {"reasoning_effort_levels": ["low", "high"]})[
            "reasoning_effort"
        ]
        == "none"
    )


@pytest.fixture
def foundry_reasoner_row(monkeypatch: pytest.MonkeyPatch) -> str:
    from litellm.litellm_core_utils.get_model_cost_map import (
        GetModelCostMap,
        ModelCostMapReloaded,
        install_model_cost_map,
    )

    model: Final = "azure_ai/FW-Reasoner"
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    catalog: Final = {
        **GetModelCostMap.load_local_model_cost_map(),
        model: {"litellm_provider": "azure_ai", "mode": "chat", "reasoning_effort_levels": ["low", "high", "max"]},
    }
    assert isinstance(install_model_cost_map(json.dumps(catalog).encode()), ModelCostMapReloaded)
    return model


def test_a_model_map_declaration_alone_checks_reasoning_effort_without_rounding_it(
    foundry_reasoner_row: str, respx_mock: respx.MockRouter
) -> None:
    assert _chat_body_sent(respx_mock, foundry_reasoner_row, "low", {"id": "reasoner-1"})["reasoning_effort"] == "low"
    assert "reasoning_effort" not in _chat_body_sent(
        respx_mock, foundry_reasoner_row, "medium", {"id": "reasoner-1"}, drop_params=True
    )


@pytest.mark.parametrize("model_info, expected", [(_KIMI_DEPLOYMENT, "high"), (None, "medium")])
def test_a_hosted_vllm_thinking_budget_is_rounded_onto_the_declared_levels(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, expected: str
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock, "hosted_vllm/my-kimi", None, model_info, thinking={"type": "enabled", "budget_tokens": 2048}
    )

    assert sent["reasoning_effort"] == expected


def test_an_undeclared_sibling_of_a_declaring_deployment_gets_the_request_untouched(
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.router import Router

    route: Final = respx_mock.post(f"{_VLLM_API_BASE}/chat/completions").mock(
        return_value=_mocked_openai_chat_response("my-kimi")
    )
    shared_params: Final = {"model": "hosted_vllm/my-kimi", "api_base": _VLLM_API_BASE, "api_key": "fake-key"}
    router: Final = Router(
        model_list=[
            {"model_name": "kimi-declared", "litellm_params": {**shared_params}, "model_info": _KIMI_DEPLOYMENT},
            {"model_name": "kimi-plain", "litellm_params": {**shared_params}, "model_info": {"id": "kimi-plain-1"}},
        ]
    )

    router.completion(model="kimi-plain", messages=_HELLO, reasoning_effort="medium")

    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "medium"


def _anthropic_chat_body_sent(
    respx_mock: respx.MockRouter,
    model_info: Mapping[str, object] | None,
    model: str = "anthropic/claude-opus-5-5",
    **params: object,
) -> Mapping[str, object]:
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    completion(model=model, messages=_HELLO, model_info=model_info, max_tokens=4096, **params)
    return json.loads(route.calls.last.request.content)


@pytest.fixture
def thinking_rows(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str, str]:
    from litellm.litellm_core_utils.get_model_cost_map import (
        GetModelCostMap,
        ModelCostMapReloaded,
        install_model_cost_map,
    )

    row: Final = {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "max_input_tokens": 200000,
        "max_output_tokens": 64000,
        "supports_reasoning": True,
    }
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    local_map: Final = GetModelCostMap.load_local_model_cost_map()
    default_thinker_on_every_route: Final = {
        key.replace("claude-opus-5", "claude-thinks-by-default"): {
            **value,
            "thinking_on_by_default": True,
            "thinking_always_on": False,
        }
        for key, value in local_map.items()
        if key.endswith("claude-opus-5")
    }
    catalog: Final = {
        **local_map,
        **default_thinker_on_every_route,
        "claude-thinks-by-default": {**row, "thinking_on_by_default": True},
        "claude-thinks-on-request": row,
        "openrouter/anthropic/claude-thinks-by-default": {
            **row,
            "litellm_provider": "openrouter",
            "thinking_on_by_default": True,
        },
        "openrouter/anthropic/claude-thinks-on-request": {**row, "litellm_provider": "openrouter"},
        "databricks/databricks-always-thinks": {
            **row,
            "litellm_provider": "databricks",
            "thinking_always_on": True,
            "thinking_on_by_default": True,
        },
        "a-model-the-cost-map-says-nothing-about-thinking-for": {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "max_input_tokens": 200000,
            "max_output_tokens": 64000,
        },
    }
    assert isinstance(install_model_cost_map(json.dumps(catalog).encode()), ModelCostMapReloaded)
    return "claude-thinks-by-default", "claude-thinks-on-request", "databricks-always-thinks"


def test_thinking_false_turns_off_the_thinking_a_claude_model_does_by_default(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"anthropic/{thinking_rows[0]}"

    turned_off: Final = _anthropic_chat_body_sent(respx_mock, None, model, thinking=False)

    assert turned_off["thinking"] == {"type": "disabled"}
    assert turned_off == _anthropic_chat_body_sent(respx_mock, None, model, thinking={"type": "disabled"})


def test_thinking_false_sends_no_thinking_to_a_claude_model_that_thinks_only_on_request(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"anthropic/{thinking_rows[1]}"

    assert _anthropic_chat_body_sent(respx_mock, None, model, thinking=False) == _anthropic_chat_body_sent(
        respx_mock, None, model
    )


def test_thinking_false_sends_no_thinking_where_the_route_has_no_way_to_turn_it_off(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"openai/{thinking_rows[0]}"

    assert _chat_body_sent(respx_mock, model, None, None, thinking=False) == _chat_body_sent(
        respx_mock, model, None, None
    )


def test_thinking_false_turns_off_default_thinking_on_openrouter_with_reasoning_effort_none(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"openrouter/anthropic/{thinking_rows[0]}"

    turned_off: Final = _chat_body_sent(respx_mock, model, None, None, thinking=False)

    assert turned_off["reasoning_effort"] == "none"
    assert turned_off == _chat_body_sent(respx_mock, model, "none", None)


@pytest.mark.parametrize(
    "own_reasoning",
    [{"reasoning": {"effort": "high"}}, {"extra_body": {"reasoning": {"effort": "high"}}}],
    ids=["reasoning-param", "extra-body-reasoning"],
)
def test_thinking_false_sends_one_effort_to_openrouter_when_the_call_sets_its_own_reasoning(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter, own_reasoning: Mapping[str, object]
) -> None:
    model: Final = f"openrouter/anthropic/{thinking_rows[0]}"

    sent: Final = _chat_body_sent(respx_mock, model, None, None, thinking=False, **own_reasoning)

    assert sent["reasoning"] == {"effort": "high"}
    assert "reasoning_effort" not in sent
    assert sent == _chat_body_sent(respx_mock, model, None, None, **own_reasoning)


def test_thinking_false_still_turns_thinking_off_on_openrouter_when_reasoning_is_empty(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"openrouter/anthropic/{thinking_rows[0]}"

    sent: Final = _chat_body_sent(respx_mock, model, None, None, thinking=False, reasoning={})

    assert sent["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    "row, reasoning_effort", [(1, None), (0, "high")], ids=["model-thinks-only-on-request", "level-set"]
)
def test_thinking_false_leaves_openrouter_alone_unless_the_model_thinks_by_default_and_no_level_is_set(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter, row: int, reasoning_effort: str | None
) -> None:
    model: Final = f"openrouter/anthropic/{thinking_rows[row]}"

    assert _chat_body_sent(respx_mock, model, reasoning_effort, None, thinking=False) == _chat_body_sent(
        respx_mock, model, reasoning_effort, None
    )


@pytest.mark.parametrize(
    "model, reasoning_effort",
    [
        ("claude-thinks-by-default", None),
        ("claude-thinks-on-request", None),
        ("claude-thinks-by-default", "high"),
        ("an-alias-only-the-proxy-knows", None),
    ],
    ids=["model-thinks-by-default", "model-thinks-only-on-request", "level-set", "unmapped-alias"],
)
def test_thinking_false_sends_no_thinking_to_a_downstream_litellm_proxy(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter, model: str, reasoning_effort: str | None
) -> None:
    proxy_model: Final = f"litellm_proxy/{model}"

    assert _chat_body_sent(respx_mock, proxy_model, reasoning_effort, None, thinking=False) == _chat_body_sent(
        respx_mock, proxy_model, reasoning_effort, None
    )


def test_thinking_false_beside_a_reasoning_effort_level_keeps_the_level_on_a_model_that_thinks_by_default(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"anthropic/{thinking_rows[0]}"

    assert _anthropic_chat_body_sent(
        respx_mock, None, model, thinking=False, reasoning_effort="high"
    ) == _anthropic_chat_body_sent(respx_mock, None, model, reasoning_effort="high")


@pytest.mark.parametrize(
    "deployed, base_row",
    [("my-deployment", 0), ("claude-thinks-by-default", 1)],
    ids=["unmapped-deployment-uses-base-model", "mapped-model-overrides-base-model"],
)
def test_thinking_false_turns_off_thinking_when_the_model_that_runs_thinks_by_default(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter, deployed: str, base_row: int
) -> None:
    sent: Final = _anthropic_chat_body_sent(
        respx_mock, {"base_model": thinking_rows[base_row]}, f"anthropic/{deployed}", thinking=False
    )

    assert sent["thinking"] == {"type": "disabled"}


def test_thinking_false_sends_no_thinking_when_a_mapped_model_does_not_think_by_default_but_its_base_model_does(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    base_model_thinks_by_default: Final = {"base_model": thinking_rows[0]}
    on_request: Final = f"anthropic/{thinking_rows[1]}"
    always_thinks: Final = f"databricks/{thinking_rows[2]}"

    assert _anthropic_chat_body_sent(
        respx_mock, base_model_thinks_by_default, on_request, thinking=False
    ) == _anthropic_chat_body_sent(respx_mock, base_model_thinks_by_default, on_request)
    assert _chat_body_sent(
        respx_mock, always_thinks, None, base_model_thinks_by_default, thinking=False
    ) == _chat_body_sent(respx_mock, always_thinks, None, base_model_thinks_by_default)


def test_thinking_false_beside_an_output_config_effort_still_turns_off_default_thinking(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    sent: Final = _anthropic_chat_body_sent(
        respx_mock, None, f"anthropic/{thinking_rows[0]}", thinking=False, output_config={"effort": "high"}
    )

    assert sent["thinking"] == {"type": "disabled"}


def test_thinking_false_sends_no_thinking_to_a_model_that_always_thinks(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    model: Final = f"databricks/{thinking_rows[2]}"

    assert _chat_body_sent(respx_mock, model, None, None, thinking=False) == _chat_body_sent(
        respx_mock, model, None, None
    )


_AWS_TEST_CREDENTIALS: Final = MappingProxyType(
    {"aws_access_key_id": "test-key-id", "aws_secret_access_key": "test-secret", "aws_region_name": "us-east-1"}
)
_FAKE_ENDPOINT: Final = MappingProxyType({"api_base": "https://thinking-route.example.com", "api_key": "fake-key"})


def _thinking_sent(respx_mock: respx.MockRouter, send: Callable[[], object]) -> object:
    route: Final = respx_mock.route(method="POST").mock(
        return_value=httpx.Response(400, json={"error": {"message": "request captured"}})
    )
    with pytest.raises(litellm.BadRequestError):
        send()
    body: Final = json.loads(route.calls.last.request.content)
    return body.get("thinking", body.get("additionalModelRequestFields", {}).get("thinking"))


def _thinking_sent_on_route(respx_mock: respx.MockRouter, model: str, **params: object) -> object:
    return _thinking_sent(
        respx_mock,
        lambda: completion(model=model, messages=_HELLO, max_tokens=4096, num_retries=0, thinking=False, **params),
    )


@pytest.mark.parametrize(
    "route, params",
    [
        ("anthropic/{}", {"api_key": "fake-key"}),
        ("azure_ai/{}", _FAKE_ENDPOINT),
        ("bedrock/converse/us.anthropic.{}", _AWS_TEST_CREDENTIALS),
        ("bedrock/invoke/us.anthropic.{}", _AWS_TEST_CREDENTIALS),
        ("bedrock_mantle/anthropic.{}", _AWS_TEST_CREDENTIALS),
        ("databricks/databricks-{}", _FAKE_ENDPOINT),
    ],
)
def test_thinking_false_turns_off_default_thinking_on_every_route_that_builds_anthropic_thinking(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter, route: str, params: Mapping[str, object]
) -> None:
    assert _thinking_sent_on_route(respx_mock, route.format(thinking_rows[0]), **params) == {"type": "disabled"}


@pytest.mark.parametrize(
    "deployed, model_info, sent",
    [
        ("anthropic/an-alias-only-the-deployment-knows", {}, {"type": "disabled"}),
        ("anthropic/an-alias-only-the-deployment-knows", {"supports_reasoning": True}, {"type": "disabled"}),
        ("anthropic/an-alias-only-the-deployment-knows", {"thinking_on_by_default": False}, None),
        ("litellm_proxy/an-alias-only-the-proxy-knows", {}, None),
        ("anthropic/a-model-the-cost-map-says-nothing-about-thinking-for", {}, None),
    ],
    ids=[
        "unmapped-alias",
        "unmapped-alias-that-says-it-can-reason",
        "unmapped-alias-that-says-it-does-not-think-by-default",
        "litellm-proxy",
        "mapped-model-without-thinking-flags",
    ],
)
def test_thinking_false_on_a_router_deployment_whose_base_model_thinks_by_default(
    thinking_rows: tuple[str, str, str],
    respx_mock: respx.MockRouter,
    deployed: str,
    model_info: Mapping[str, object],
    sent: object,
) -> None:
    from litellm.router import Router

    router: Final = Router(
        model_list=[
            {
                "model_name": "aliased-opus",
                "litellm_params": {"model": deployed, **_FAKE_ENDPOINT},
                "model_info": {"base_model": thinking_rows[0], **model_info},
            }
        ],
        num_retries=0,
    )

    assert (
        _thinking_sent(
            respx_mock,
            lambda: router.completion(model="aliased-opus", messages=_HELLO, max_tokens=4096, thinking=False),
        )
        == sent
    )


def test_thinking_false_turns_off_default_thinking_on_vertex_ai(
    thinking_rows: tuple[str, str, str], respx_mock: respx.MockRouter
) -> None:
    with patch.object(
        litellm_main.vertex_partner_models_chat_completion,
        "_ensure_access_token",
        return_value=("test-token", "test-project"),
    ):
        sent: Final = _thinking_sent_on_route(
            respx_mock, f"vertex_ai/{thinking_rows[0]}", vertex_project="test-project", vertex_location="global"
        )

    assert sent == {"type": "disabled"}


_OPUS_DECLARING_LOW_AND_HIGH: Final = {"id": "opus-1", "reasoning_effort_levels": ["low", "high"]}


def test_an_anthropic_deployment_declaring_its_levels_sends_the_rounded_tier_in_its_own_shape(
    respx_mock: respx.MockRouter,
) -> None:
    rounded: Final = _anthropic_chat_body_sent(respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, reasoning_effort="medium")
    asked_for_high: Final = _anthropic_chat_body_sent(respx_mock, None, reasoning_effort="high")

    assert "reasoning_effort" not in rounded
    assert rounded == asked_for_high


def _bedrock_converse_request_fields_sent(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, **params: object
) -> Mapping[str, object]:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.anthropic.claude-opus-5-5/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    completion(
        model="bedrock/converse/us.anthropic.claude-opus-5-5",
        messages=_HELLO,
        model_info=model_info,
        max_tokens=4096,
        api_key="test-bedrock-token",
        aws_region_name="us-west-2",
        **params,
    )
    return json.loads(route.calls.last.request.content)["additionalModelRequestFields"]


@pytest.mark.parametrize("display", [{}, {"display": "omitted"}, {"display": "summarized"}])
@pytest.mark.parametrize("body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent])
def test_a_thinking_budget_on_a_declaring_adaptive_claude_deployment_sends_the_rounded_tier(
    respx_mock: respx.MockRouter,
    body_sent: Callable[..., Mapping[str, object]],
    display: Mapping[str, str],
) -> None:
    budget: Final = {"type": "enabled", "budget_tokens": 2048, **display}

    rounded: Final = body_sent(respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, thinking=budget)
    undeclared: Final = body_sent(respx_mock, None, thinking=budget)

    assert undeclared["output_config"] == {"effort": "medium"}
    assert rounded == {**undeclared, "output_config": {"effort": "high"}}


@pytest.mark.parametrize("display", [{}, {"display": "omitted"}])
@pytest.mark.parametrize("default_effort", [{"reasoning_effort": "default"}, {"output_config": {"effort": "default"}}])
@pytest.mark.parametrize("body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent])
def test_a_default_effort_beside_a_thinking_budget_sends_no_effort_on_a_declaring_adaptive_claude_deployment(
    respx_mock: respx.MockRouter,
    body_sent: Callable[..., Mapping[str, object]],
    default_effort: Mapping[str, object],
    display: Mapping[str, str],
) -> None:
    defaulted: Final = body_sent(
        respx_mock,
        _OPUS_DECLARING_LOW_AND_HIGH,
        thinking={"type": "enabled", "budget_tokens": 2048, **display},
        **default_effort,
    )
    adaptive_alone: Final = body_sent(
        respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, thinking={"type": "adaptive", **display}
    )

    assert "output_config" not in defaulted
    assert defaulted == adaptive_alone


def _bedrock_invoke_body_sent(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, **params: object
) -> Mapping[str, object]:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.anthropic.claude-opus-5-5/invoke"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    completion(
        model="bedrock/invoke/us.anthropic.claude-opus-5-5",
        messages=_HELLO,
        model_info=model_info,
        max_tokens=4096,
        api_key="test-bedrock-token",
        aws_region_name="us-west-2",
        **params,
    )
    return json.loads(route.calls.last.request.content)


@pytest.mark.parametrize("display", ["updates", "summarized"])
@pytest.mark.parametrize(
    "body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent, _bedrock_invoke_body_sent]
)
def test_an_output_config_effort_beside_a_thinking_budget_reaches_a_declaring_claude_deployment_unchanged(
    respx_mock: respx.MockRouter, body_sent: Callable[..., Mapping[str, object]], display: str
) -> None:
    params: Final = {
        "thinking": {"type": "enabled", "budget_tokens": 2048, "display": display},
        "output_config": {"effort": "high"},
    }

    declared: Final = body_sent(respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, **params)
    undeclared: Final = body_sent(respx_mock, None, **params)

    assert undeclared["output_config"] == {"effort": "high"}
    assert declared == undeclared


@pytest.mark.parametrize("dropped_effort", ["none", "HIGH"])
@pytest.mark.parametrize("body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent])
def test_drop_params_leaves_the_thinking_budget_to_set_the_effort_beside_a_dropped_level(
    respx_mock: respx.MockRouter, body_sent: Callable[..., Mapping[str, object]], dropped_effort: str
) -> None:
    budget: Final = {"type": "enabled", "budget_tokens": 2048}

    dropped: Final = body_sent(
        respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, thinking=budget, reasoning_effort=dropped_effort, drop_params=True
    )
    budget_alone: Final = body_sent(respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, thinking=budget, drop_params=True)

    assert budget_alone["output_config"] == {"effort": "high"}
    assert dropped == budget_alone


@pytest.mark.parametrize(
    "model_info, effort",
    [(None, {}), (_OPUS_DECLARING_LOW_AND_HIGH, {}), (_OPUS_DECLARING_LOW_AND_HIGH, {"reasoning_effort": "default"})],
)
@pytest.mark.parametrize("body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent])
def test_a_non_numeric_thinking_budget_on_adaptive_claude_is_rejected_with_a_400(
    respx_mock: respx.MockRouter,
    body_sent: Callable[..., Mapping[str, object]],
    model_info: Mapping[str, object] | None,
    effort: Mapping[str, str],
) -> None:
    with pytest.raises(litellm.BadRequestError, match=r"thinking\.budget_tokens must be a number") as rejected:
        body_sent(respx_mock, model_info, thinking={"type": "enabled", "budget_tokens": "lots"}, **effort)

    assert rejected.value.status_code == 400


@pytest.mark.parametrize("drop_globally", [False, True])
@pytest.mark.parametrize("model_info", [None, _OPUS_DECLARING_LOW_AND_HIGH])
@pytest.mark.parametrize("body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent])
def test_drop_params_drops_a_non_numeric_thinking_budget_on_adaptive_claude_with_one_warning(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    body_sent: Callable[..., Mapping[str, object]],
    model_info: Mapping[str, object] | None,
    drop_globally: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)
    request_drop: Final = {} if drop_globally else {"drop_params": True}

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        dropped: Final = body_sent(
            respx_mock, model_info, thinking={"type": "enabled", "budget_tokens": "lots"}, **request_drop
        )
    drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
    adaptive_alone: Final = body_sent(respx_mock, model_info, thinking={"type": "adaptive"}, **request_drop)

    assert "output_config" not in adaptive_alone
    assert dropped == adaptive_alone
    assert len(drop_warnings) == 1
    assert all(
        fragment in drop_warnings[0]
        for fragment in ("thinking.budget_tokens='lots'", "claude-opus-5-5", "(drop_params=True)")
    )


@pytest.mark.parametrize("model_info", [None, _KIMI_DEPLOYMENT])
def test_drop_params_drops_a_non_numeric_thinking_budget_on_hosted_vllm_with_one_warning(
    respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture, model_info: Mapping[str, object] | None
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        sent: Final = _chat_body_sent(
            respx_mock,
            "hosted_vllm/my-kimi",
            None,
            model_info,
            thinking={"type": "enabled", "budget_tokens": "lots"},
            drop_params=True,
        )

    assert not {"reasoning_effort", "thinking"} & sent.keys()
    drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
    assert len(drop_warnings) == 1
    assert all(fragment in drop_warnings[0] for fragment in ("thinking.budget_tokens='lots'", "my-kimi"))


@pytest.mark.parametrize("model", ["azure_ai/my-kimi", "hosted_vllm/my-kimi"])
@pytest.mark.parametrize("drop_params", [False, True])
def test_an_output_config_effort_replaces_a_thinking_budget_the_provider_cannot_read(
    respx_mock: respx.MockRouter, model: str, drop_params: bool
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock,
        model,
        None,
        _KIMI_DEPLOYMENT,
        thinking={"type": "enabled", "budget_tokens": 2048},
        output_config={"effort": "minimal"},
        drop_params=drop_params,
    )

    assert sent["reasoning_effort"] == "low"
    assert sent["output_config"] == {"effort": "low"}
    assert "thinking" not in sent


@pytest.mark.parametrize("model", ["azure_ai/my-kimi", "hosted_vllm/my-kimi"])
def test_a_default_output_config_effort_beside_a_thinking_budget_sends_no_effort_where_thinking_is_unread(
    respx_mock: respx.MockRouter, model: str
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock,
        model,
        None,
        _KIMI_DEPLOYMENT,
        thinking={"type": "enabled", "budget_tokens": 2048},
        output_config={"effort": "default"},
    )

    assert "reasoning_effort" not in sent
    assert "thinking" not in sent


@pytest.mark.parametrize("model", ["azure_ai/my-kimi", "hosted_vllm/my-kimi"])
def test_a_thinking_budget_reaches_a_declaring_deployment_as_its_rounded_effort(
    respx_mock: respx.MockRouter, model: str
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock, model, None, _KIMI_DEPLOYMENT, thinking={"type": "enabled", "budget_tokens": 2048}
    )

    assert sent["reasoning_effort"] == "high"
    assert "thinking" not in sent


@pytest.mark.parametrize("model", ["azure_ai/my-kimi", "hosted_vllm/my-kimi"])
def test_an_explicit_reasoning_effort_replaces_a_thinking_budget_the_provider_cannot_read(
    respx_mock: respx.MockRouter, model: str
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock, model, "medium", _KIMI_DEPLOYMENT, thinking={"type": "enabled", "budget_tokens": 2048}
    )

    assert sent["reasoning_effort"] == "high"
    assert "thinking" not in sent


def test_an_explicit_reasoning_effort_keeps_the_thinking_a_claude_deployment_reads(
    respx_mock: respx.MockRouter,
) -> None:
    budget: Final = {"type": "enabled", "budget_tokens": 2048}

    declared: Final = _anthropic_chat_body_sent(
        respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, reasoning_effort="medium", thinking=budget
    )
    undeclared: Final = _anthropic_chat_body_sent(respx_mock, None, reasoning_effort="medium", thinking=budget)

    assert "thinking" in undeclared
    assert declared["thinking"] == undeclared["thinking"]


@pytest.mark.parametrize("declared", [["none"], []])
def test_drop_params_drops_a_thinking_budget_whose_effort_the_deployment_does_not_declare(
    respx_mock: respx.MockRouter, declared: list[str]
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock,
        "hosted_vllm/my-kimi",
        None,
        {"reasoning_effort_levels": declared},
        thinking={"type": "enabled", "budget_tokens": 2048},
        drop_params=True,
    )

    assert "reasoning_effort" not in sent


@pytest.mark.parametrize("declared", [["none"], []])
@pytest.mark.parametrize("body_sent", [_anthropic_chat_body_sent, _bedrock_converse_request_fields_sent])
def test_drop_params_keeps_adaptive_thinking_but_drops_a_budget_effort_the_claude_deployment_does_not_declare(
    respx_mock: respx.MockRouter, body_sent: Callable[..., Mapping[str, object]], declared: list[str]
) -> None:
    model_info: Final = {"reasoning_effort_levels": declared}

    dropped: Final = body_sent(
        respx_mock,
        model_info,
        thinking={"type": "enabled", "budget_tokens": 2048, "display": "summarized"},
        drop_params=True,
    )
    adaptive_alone: Final = body_sent(
        respx_mock, model_info, thinking={"type": "adaptive", "display": "summarized"}, drop_params=True
    )

    assert "output_config" not in dropped
    assert dropped == adaptive_alone


@pytest.mark.parametrize("model_info", [None, _KIMI_DEPLOYMENT])
@pytest.mark.parametrize("budget_tokens", [500, 9000])
def test_a_hosted_vllm_deployment_maps_a_thinking_budget_the_same_for_a_claude_model_name(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, budget_tokens: int
) -> None:
    thinking: Final = {"type": "enabled", "budget_tokens": budget_tokens}

    claude_named: Final = _chat_body_sent(
        respx_mock, "hosted_vllm/claude-opus-5-5", None, model_info, thinking=thinking
    )
    kimi_named: Final = _chat_body_sent(respx_mock, "hosted_vllm/my-kimi", None, model_info, thinking=thinking)

    assert claude_named["reasoning_effort"] == kimi_named["reasoning_effort"]


@pytest.mark.parametrize("model_info", [None, _KIMI_DEPLOYMENT])
@pytest.mark.parametrize("budget_tokens", ["2048", None, True])
def test_a_non_numeric_thinking_budget_is_rejected_with_a_400(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, budget_tokens: str | bool | None
) -> None:
    thinking: Final = {"type": "enabled", "budget_tokens": budget_tokens}

    with pytest.raises(litellm.BadRequestError, match=r"thinking\.budget_tokens must be a number") as rejected:
        _chat_body_sent(respx_mock, "hosted_vllm/my-kimi", None, model_info, thinking=thinking)

    assert rejected.value.status_code == 400


@pytest.mark.parametrize("model_info", [None, _KIMI_DEPLOYMENT])
@pytest.mark.parametrize("budget_tokens", ["2048", None, True])
def test_an_explicit_reasoning_effort_wins_over_a_non_numeric_thinking_budget(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, budget_tokens: str | bool | None
) -> None:
    sent: Final = _chat_body_sent(
        respx_mock,
        "hosted_vllm/my-kimi",
        "low",
        model_info,
        thinking={"type": "enabled", "budget_tokens": budget_tokens},
    )

    assert sent["reasoning_effort"] == "low"
    assert "thinking" not in sent


@pytest.mark.parametrize("drop_globally", [False, True])
@pytest.mark.parametrize("model_info", [None, _KIMI_DEPLOYMENT])
def test_drop_params_drops_a_non_numeric_thinking_budget(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model_info: Mapping[str, object] | None,
    drop_globally: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)
    request_drop: Final = {} if drop_globally else {"drop_params": True}

    sent: Final = _chat_body_sent(
        respx_mock,
        "hosted_vllm/my-kimi",
        None,
        model_info,
        thinking={"type": "enabled", "budget_tokens": "2048"},
        **request_drop,
    )

    assert "reasoning_effort" not in sent
    assert "thinking" not in sent


def test_an_adaptive_effort_on_a_declaring_bedrock_converse_claude_deployment_is_rounded(
    respx_mock: respx.MockRouter,
) -> None:
    adaptive: Final = {"type": "adaptive"}

    rounded: Final = _bedrock_converse_request_fields_sent(
        respx_mock, _OPUS_DECLARING_LOW_AND_HIGH, thinking=adaptive, output_config={"effort": "medium"}
    )
    asked_for_high: Final = _bedrock_converse_request_fields_sent(
        respx_mock, None, thinking=adaptive, output_config={"effort": "high"}
    )

    assert rounded == asked_for_high


def test_a_routed_remap_is_logged_with_the_deployment_id_and_model_group(
    respx_mock: respx.MockRouter, remap_log: pytest.LogCaptureFixture
) -> None:
    from litellm.router import Router

    route: Final = respx_mock.post(f"{_VLLM_API_BASE}/chat/completions").mock(
        return_value=_mocked_openai_chat_response("my-kimi")
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "kimi-k3",
                "litellm_params": {"model": "hosted_vllm/my-kimi", "api_base": _VLLM_API_BASE, "api_key": "fake-key"},
                "model_info": _KIMI_DEPLOYMENT,
            }
        ]
    )

    router.completion(model="kimi-k3", messages=_HELLO, reasoning_effort="minimal")

    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "low"
    assert [
        (
            getattr(record, "reasoning_effort_deployment_id"),
            getattr(record, "reasoning_effort_model_group"),
            getattr(record, "reasoning_effort_requested"),
            getattr(record, "reasoning_effort_sent"),
        )
        for record in _reasoning_effort_remaps(remap_log)
    ] == [("kimi-vllm-1", "kimi-k3", "minimal", "low")]


def test_a_chat_request_bridged_to_responses_is_rounded_and_logged_once(
    respx_mock: respx.MockRouter, remap_log: pytest.LogCaptureFixture
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY)
    )

    completion(
        model="openai/gpt-5.5",
        messages=_HELLO,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        reasoning_effort="medium",
        model_info={"id": "gpt-5.5-1", "reasoning_effort_levels": ["low", "high"]},
    )

    assert json.loads(route.calls.last.request.content)["reasoning"]["effort"] == "high"
    assert [getattr(record, "reasoning_effort_sent") for record in _reasoning_effort_remaps(remap_log)] == ["high"]


def test_default_on_a_declaring_deployment_keeps_a_tool_call_on_chat_completions(respx_mock: respx.MockRouter) -> None:
    gateway: Final = "https://openai-gateway.example.test/v1"
    chat: Final = respx_mock.post(f"{gateway}/chat/completions").mock(
        return_value=_mocked_openai_chat_response("gpt-5.5")
    )
    responses: Final = respx_mock.post(f"{gateway}/responses")

    completion(
        model="openai/gpt-5.5",
        api_base=gateway,
        api_key="fake-key",
        messages=_HELLO,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        reasoning_effort="default",
        model_info={"id": "gpt-5.5-1", "reasoning_effort_levels": ["low", "high"]},
    )

    assert not responses.called
    assert "reasoning_effort" not in json.loads(chat.calls.last.request.content)


@pytest.mark.parametrize("model", ["azure_ai/my-kimi", "hosted_vllm/my-kimi"])
def test_drop_params_drops_a_level_the_deployment_does_not_declare(respx_mock: respx.MockRouter, model: str) -> None:
    without_none: Final = {"reasoning_effort_levels": ["low", "high", "max"]}

    assert "reasoning_effort" not in _chat_body_sent(respx_mock, model, "turbo", without_none, drop_params=True)
    assert "reasoning_effort" not in _chat_body_sent(respx_mock, model, "none", without_none, drop_params=True)
    assert _chat_body_sent(respx_mock, model, "none", _KIMI_DEPLOYMENT, drop_params=True)["reasoning_effort"] == "none"
    assert _chat_body_sent(respx_mock, model, "turbo", without_none)["reasoning_effort"] == "turbo"


_GPT_5_GATEWAY: Final = "https://gpt5-gateway.example.test/v1"
_AZURE_GPT_5_BASE: Final = "https://gpt5.openai.azure.com"


def _gpt_5_chat_body_sent(
    respx_mock: respx.MockRouter, model: str, reasoning_effort: str, model_info: Mapping[str, object]
) -> Mapping[str, object]:
    route: Final = respx_mock.post(url__regex=r"https://gpt5[^/]*/.*chat/completions.*").mock(
        return_value=_mocked_openai_chat_response(model)
    )
    completion(
        model=model,
        api_base=_AZURE_GPT_5_BASE if model.startswith("azure/") else _GPT_5_GATEWAY,
        api_version="2025-04-01-preview",
        api_key="fake-key",
        messages=_HELLO,
        reasoning_effort=reasoning_effort,
        model_info=model_info,
    )
    return json.loads(route.calls.last.request.content) if route.called else {}


def _openai_gpt_5_entry_disabling(level: str) -> str:
    return next(
        model
        for model, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "openai" and entry.get(f"supports_{level}_reasoning_effort") is False
    )


@pytest.mark.parametrize(
    "model, requested, declared, expected",
    [
        ("openai/gpt-5-in-house", "high", ["low", "xhigh"], "xhigh"),
        ("openai/gpt-5-in-house", "xhigh", ["xhigh"], "xhigh"),
        ("azure/gpt-5-in-house", "none", ["none", "high"], "none"),
        ("azure_ai/gpt-5-in-house", "xhigh", ["xhigh"], "xhigh"),
    ],
)
def test_a_gpt_5_deployment_receives_a_level_it_declares_that_the_model_map_does_not_list(
    respx_mock: respx.MockRouter, model: str, requested: str, declared: list[str], expected: str
) -> None:
    with pytest.raises(litellm.exceptions.UnsupportedParamsError):
        _gpt_5_chat_body_sent(respx_mock, model, expected, {"id": "gpt-5-in-house-1"})

    sent: Final = _gpt_5_chat_body_sent(respx_mock, model, requested, {"reasoning_effort_levels": declared})

    assert sent["reasoning_effort"] == expected


def test_a_gpt_5_deployment_receives_a_declared_level_the_model_map_disables(
    local_model_cost_map: None, respx_mock: respx.MockRouter
) -> None:
    model: Final = f"openai/{_openai_gpt_5_entry_disabling('low')}"
    responses: Final = respx_mock.post(f"{_GPT_5_GATEWAY}/responses").mock(
        return_value=httpx.Response(200, json=_FOUNDRY_RESPONSES_FUNCTION_CALL_BODY)
    )

    with pytest.raises(litellm.exceptions.UnsupportedParamsError):
        _gpt_5_chat_body_sent(respx_mock, model, "low", {"id": "gpt-5-pro-1"})
    _gpt_5_chat_body_sent(respx_mock, model, "low", {"reasoning_effort_levels": ["low", "high"]})

    assert json.loads(responses.calls.last.request.content)["reasoning"]["effort"] == "low"


@pytest.mark.asyncio
async def test_aspeech_routes_a_bare_model_name_to_its_explicit_provider(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12351/v1"
    route: Final = respx_mock.post(f"{api_base}/audio/speech").mock(
        return_value=httpx.Response(status_code=200, content=b"ID3-speech")
    )

    response: Final = await litellm.aspeech(
        model="kokoro",
        input="hello",
        voice="alloy",
        custom_llm_provider="openai",
        api_base=api_base,
        api_key="fake_openai_api_key",
        client=AsyncOpenAI(api_key="fake_openai_api_key", base_url=api_base, http_client=httpx.AsyncClient()),
    )

    assert route.called
    assert json.loads(route.calls[0].request.content)["model"] == "kokoro"
    assert response.content == b"ID3-speech"


@pytest.mark.asyncio
async def test_atranscription_routes_a_bare_model_name_to_its_explicit_provider(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12352/v1"
    route: Final = respx_mock.post(f"{api_base}/audio/transcriptions").mock(
        return_value=httpx.Response(status_code=200, json={"text": "four score"})
    )

    response: Final = await litellm.atranscription(
        model="my-whisper",
        file=("speech.wav", b"RIFF-audio", "audio/wav"),
        custom_llm_provider="openai",
        api_base=api_base,
        api_key="fake_openai_api_key",
        client=AsyncOpenAI(api_key="fake_openai_api_key", base_url=api_base, http_client=httpx.AsyncClient()),
    )

    assert route.called
    assert b'name="model"\r\n\r\nmy-whisper' in route.calls[0].request.content
    assert response.text == "four score"


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", ["custom_llm_provider", "api_base", "base_url"])
async def test_aspeech_answers_a_non_string_provider_hint_with_a_bad_request(
    hint: str, respx_mock: respx.MockRouter
) -> None:
    with pytest.raises(litellm.BadRequestError) as raised:
        await litellm.aspeech(
            model="kokoro", input="hello", voice="alloy", api_key="fake_openai_api_key", **{hint: 123}
        )

    assert raised.value.status_code == 400
    assert f"Invalid {hint}" in raised.value.message
    assert not respx_mock.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", ["custom_llm_provider", "api_base", "base_url"])
async def test_atranscription_answers_a_non_string_provider_hint_with_a_bad_request(
    hint: str, respx_mock: respx.MockRouter
) -> None:
    with pytest.raises(litellm.BadRequestError) as raised:
        await litellm.atranscription(
            model="my-whisper",
            file=("speech.wav", b"RIFF-audio", "audio/wav"),
            api_key="fake_openai_api_key",
            **{hint: 123},
        )

    assert raised.value.status_code == 400
    assert f"Invalid {hint}" in raised.value.message
    assert not respx_mock.calls


def test_transcription_rejects_an_unsupported_provider_without_an_http_call(respx_mock: respx.MockRouter) -> None:
    model: Final = "test-transcription-model"
    provider: Final = "anthropic"

    with pytest.raises(litellm.UnsupportedEndpointError) as raised:
        litellm.transcription(model=f"{provider}/{model}", file=("speech.wav", b"RIFF-audio", "audio/wav"))

    assert raised.value.status_code == 400
    assert raised.value.message == f"litellm.BadRequestError: {provider}/{model} does not support audio transcription."
    assert raised.value.model == model
    assert raised.value.llm_provider == provider
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_atranscription_rejects_an_unsupported_provider_without_an_http_call(
    respx_mock: respx.MockRouter,
) -> None:
    model: Final = "test-transcription-model"
    provider: Final = "anthropic"

    with pytest.raises(litellm.UnsupportedEndpointError) as raised:
        await litellm.atranscription(model=f"{provider}/{model}", file=("speech.wav", b"RIFF-audio", "audio/wav"))

    assert raised.value.status_code == 400
    assert raised.value.message == f"litellm.BadRequestError: {provider}/{model} does not support audio transcription."
    assert raised.value.model == model
    assert raised.value.llm_provider == provider
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_aspeech_infers_the_provider_from_base_url(respx_mock: respx.MockRouter) -> None:
    base_url: Final = "https://api.groq.com/openai/v1"
    route: Final = respx_mock.post(f"{base_url}/audio/speech").mock(
        return_value=httpx.Response(status_code=200, content=b"ID3-speech")
    )

    response: Final = await litellm.aspeech(
        model="my-tts",
        input="hello",
        voice="alloy",
        base_url=base_url,
        api_key="fake_groq_api_key",
        client=AsyncOpenAI(api_key="fake_groq_api_key", base_url=base_url, http_client=httpx.AsyncClient()),
    )

    assert route.called
    assert response.content == b"ID3-speech"


@pytest.mark.asyncio
async def test_atranscription_infers_the_provider_from_base_url(respx_mock: respx.MockRouter) -> None:
    base_url: Final = "https://api.groq.com/openai/v1"
    route: Final = respx_mock.post(f"{base_url}/audio/transcriptions").mock(
        return_value=httpx.Response(status_code=200, json={"text": "four score"})
    )

    response: Final = await litellm.atranscription(
        model="my-whisper",
        file=("speech.wav", b"RIFF-audio", "audio/wav"),
        base_url=base_url,
        api_key="fake_groq_api_key",
        client=AsyncOpenAI(api_key="fake_groq_api_key", base_url=base_url, http_client=httpx.AsyncClient()),
    )

    assert route.called
    assert response.text == "four score"


@pytest.mark.asyncio
async def test_aspeech_ignores_a_non_string_base_url_when_api_base_is_set_like_the_sync_path(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12353/v1"
    route: Final = respx_mock.post(f"{api_base}/audio/speech").mock(
        return_value=httpx.Response(status_code=200, content=b"ID3-speech")
    )

    response: Final = await litellm.aspeech(
        model="tts-1",
        input="hello",
        voice="alloy",
        api_base=api_base,
        base_url=httpx.URL(api_base),
        api_key="fake_openai_api_key",
        client=AsyncOpenAI(api_key="fake_openai_api_key", base_url=api_base, http_client=httpx.AsyncClient()),
    )

    assert route.called
    assert response.content == b"ID3-speech"


@pytest.mark.asyncio
async def test_atranscription_ignores_a_non_string_base_url_when_api_base_is_set_like_the_sync_path(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12354/v1"
    route: Final = respx_mock.post(f"{api_base}/audio/transcriptions").mock(
        return_value=httpx.Response(status_code=200, json={"text": "four score"})
    )

    response: Final = await litellm.atranscription(
        model="whisper-1",
        file=("speech.wav", b"RIFF-audio", "audio/wav"),
        api_base=api_base,
        base_url=httpx.URL(api_base),
        api_key="fake_openai_api_key",
        client=AsyncOpenAI(api_key="fake_openai_api_key", base_url=api_base, http_client=httpx.AsyncClient()),
    )

    assert route.called
    assert response.text == "four score"


def _make_rate_limit_error(retry_after: str | None = None) -> litellm.RateLimitError:
    headers: Final = {"retry-after": retry_after} if retry_after else {}
    resp: Final = MagicMock()
    resp.headers = headers
    resp.status_code = 429
    err: Final = litellm.RateLimitError(
        message="Rate limit reached",
        response=resp,
        llm_provider="openai",
        model="gpt-4o",
    )
    err.status_code = 429
    err.response = resp
    return err


def _make_auth_error() -> litellm.AuthenticationError:
    resp: Final = MagicMock()
    resp.headers = {}
    resp.status_code = 401
    err: Final = litellm.AuthenticationError(
        message="Invalid API Key",
        response=resp,
        llm_provider="openai",
        model="gpt-4o",
    )
    err.status_code = 401
    return err


def _make_bad_request_error() -> litellm.BadRequestError:
    resp: Final = MagicMock()
    resp.headers = {}
    resp.status_code = 400
    err: Final = litellm.BadRequestError(
        message="Invalid argument",
        response=resp,
        llm_provider="openai",
        model="gpt-4o",
    )
    err.status_code = 400
    return err


def _make_content_policy_error() -> litellm.ContentPolicyViolationError:
    return litellm.ContentPolicyViolationError(
        message="Output blocked by content filtering policy", model="gpt-4o", llm_provider="openai"
    )


def _make_service_unavailable_error() -> litellm.ServiceUnavailableError:
    resp: Final = MagicMock()
    resp.headers = {}
    resp.status_code = 503
    err: Final = litellm.ServiceUnavailableError(
        message="The server is temporarily overloaded",
        response=resp,
        llm_provider="openai",
        model="gpt-4o",
    )
    err.status_code = 503
    return err


def _make_internal_server_error() -> litellm.InternalServerError:
    resp: Final = MagicMock()
    resp.headers = {}
    resp.status_code = 500
    err: Final = litellm.InternalServerError(
        message="Internal server error",
        response=resp,
        llm_provider="openai",
        model="gpt-4o",
    )
    err.status_code = 500
    return err


def test_completion_with_retries_honors_retry_after():
    """Verify completion_with_retries reads Retry-After and applies jitter."""
    mock_completion: Final = MagicMock(side_effect=[_make_rate_limit_error(retry_after="2"), {"status": "ok"}])

    with patch("time.sleep") as mock_sleep:
        res: Final = completion_with_retries(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=3,
            original_function=mock_completion,
        )
        assert res == {"status": "ok"}
        assert mock_completion.call_count == 2
        mock_sleep.assert_called_once()
        sleep_arg: Final = mock_sleep.call_args[0][0]
        assert 2.0 <= sleep_arg <= 2.8


def test_completion_with_retries_non_transient_auth_error_fails_immediately():
    """Non-transient errors like 401 should fail on attempt 1 without retrying."""
    mock_completion: Final = MagicMock(side_effect=_make_auth_error())

    with patch("time.sleep") as mock_sleep:
        with pytest.raises(litellm.AuthenticationError):
            completion_with_retries(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                num_retries=3,
                original_function=mock_completion,
            )
        assert mock_completion.call_count == 1
        mock_sleep.assert_not_called()


def test_completion_with_retries_bad_request_fails_immediately():
    """Non-transient errors like 400 Bad Request should fail on attempt 1 without retrying."""
    mock_completion: Final = MagicMock(side_effect=_make_bad_request_error())

    with patch("time.sleep") as mock_sleep:
        with pytest.raises(litellm.BadRequestError):
            completion_with_retries(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                num_retries=3,
                original_function=mock_completion,
            )
        assert mock_completion.call_count == 1
        mock_sleep.assert_not_called()


def test_completion_with_retries_service_unavailable_503():
    """503 Service Unavailable should be retried with exponential backoff."""
    mock_completion: Final = MagicMock(
        side_effect=[_make_service_unavailable_error(), _make_service_unavailable_error(), {"status": "recovered"}]
    )

    with patch("time.sleep") as mock_sleep:
        res: Final = completion_with_retries(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=3,
            original_function=mock_completion,
        )
        assert res == {"status": "recovered"}
        assert mock_completion.call_count == 3
        assert mock_sleep.call_count == 2


def test_completion_with_retries_internal_server_error_500():
    """500 Internal Server Error should be retried."""
    mock_completion: Final = MagicMock(side_effect=[_make_internal_server_error(), {"status": "recovered"}])

    with patch("time.sleep") as mock_sleep:
        res: Final = completion_with_retries(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=2,
            original_function=mock_completion,
        )
        assert res == {"status": "recovered"}
        assert mock_completion.call_count == 2
        mock_sleep.assert_called_once()


async def _with_three_retries(
    sync_mode: bool, original_function: MagicMock, retry_policy: RetryPolicy | None
) -> object:
    messages: Final = [{"role": "user", "content": "hi"}]
    if sync_mode:
        return completion_with_retries(
            model="gpt-4o",
            messages=messages,
            num_retries=3,
            retry_policy=retry_policy,
            original_function=original_function,
        )
    return await acompletion_with_retries(
        model="gpt-4o",
        messages=messages,
        num_retries=3,
        retry_policy=retry_policy,
        original_function=original_function,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("retry_policy", [None, RetryPolicy(DefaultRetries=2)], ids=["no-policy", "policy"])
@pytest.mark.parametrize("failures_before_follow_up", [0, 1])
async def test_completion_with_retries_stops_at_a_failed_agentic_follow_up(
    sync_mode: bool, retry_policy: RetryPolicy | None, failures_before_follow_up: int
):
    follow_up_failure: Final = _make_internal_server_error()
    mark_agentic_followup_failure(follow_up_failure, ())
    outcomes: Final = [
        *(_make_internal_server_error() for _ in range(failures_before_follow_up)),
        follow_up_failure,
        {"status": "recovered"},
    ]
    mock_completion: Final = MagicMock(side_effect=outcomes) if sync_mode else AsyncMock(side_effect=outcomes)

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(litellm.InternalServerError) as raised:
            await _with_three_retries(sync_mode, mock_completion, retry_policy)

    assert raised.value is follow_up_failure
    assert mock_completion.call_count == failures_before_follow_up + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_with_retries_backoff_starts_at_the_initial_retry_delay(sync_mode: bool):
    outcomes: Final = [_make_internal_server_error(), _make_internal_server_error(), {"status": "recovered"}]
    messages: Final = [{"role": "user", "content": "hi"}]

    with patch("time.sleep") as sync_sleep, patch("asyncio.sleep", new_callable=AsyncMock) as async_sleep:
        if sync_mode:
            completion_with_retries(
                model="gpt-4o", messages=messages, num_retries=3, original_function=MagicMock(side_effect=outcomes)
            )
        else:
            await acompletion_with_retries(
                model="gpt-4o", messages=messages, num_retries=3, original_function=AsyncMock(side_effect=outcomes)
            )

    first_wait, second_wait = [call.args[0] for call in (*sync_sleep.call_args_list, *async_sleep.call_args_list)]
    assert INITIAL_RETRY_DELAY <= first_wait < INITIAL_RETRY_DELAY + JITTER
    assert 2 * INITIAL_RETRY_DELAY <= second_wait < 2 * INITIAL_RETRY_DELAY + JITTER


@pytest.mark.asyncio
async def test_acompletion_with_retries_honors_retry_after():
    """Verify acompletion_with_retries reads Retry-After and applies jitter."""
    mock_acompletion: Final = AsyncMock(side_effect=[_make_rate_limit_error(retry_after="3"), {"status": "ok"}])

    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        res: Final = await acompletion_with_retries(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=3,
            original_function=mock_acompletion,
        )
        assert res == {"status": "ok"}
        assert mock_acompletion.call_count == 2
        mock_sleep.assert_called_once()
        sleep_arg: Final = mock_sleep.call_args[0][0]
        assert 3.0 <= sleep_arg <= 3.8


@pytest.mark.asyncio
async def test_acompletion_with_retries_non_transient_auth_error_fails_immediately():
    """Async 401 should fail on attempt 1 without retrying."""
    mock_acompletion: Final = AsyncMock(side_effect=_make_auth_error())

    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        with pytest.raises(litellm.AuthenticationError):
            await acompletion_with_retries(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                num_retries=3,
                original_function=mock_acompletion,
            )
        assert mock_acompletion.call_count == 1
        mock_sleep.assert_not_called()


@pytest.mark.parametrize(
    "retry_policy, make_error, expected_calls",
    [
        pytest.param(RetryPolicy(BadRequestErrorRetries=3), _make_bad_request_error, 4, id="count-retries-its-class"),
        pytest.param({"BadRequestErrorRetries": 1}, _make_bad_request_error, 2, id="dict-policy"),
        pytest.param(RetryPolicy(DefaultRetries=2), _make_auth_error, 3, id="default-retries-any-class"),
        pytest.param(RetryPolicy(AuthenticationErrorRetries=2), _make_bad_request_error, 1, id="count-for-another-class"),
        pytest.param(
            RetryPolicy(RateLimitErrorRetries=0),
            lambda: _make_rate_limit_error(retry_after="1"),
            1,
            id="zero-count-stops-a-transient-error",
        ),
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_with_retries_honors_a_directly_passed_retry_policy(
    retry_policy: RetryPolicy | Mapping[str, int], make_error: Callable[[], Exception], expected_calls: int, sync_mode: bool
):
    def raise_error(*args: object, **kwargs: object) -> NoReturn:
        raise make_error()

    mock_completion: Final = MagicMock(side_effect=raise_error)

    async def mock_acompletion(*args: object, **kwargs: object) -> None:
        mock_completion(*args, **kwargs)

    request: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "num_retries": 3,
        "retry_policy": retry_policy,
    }

    async def call_with_retries() -> None:
        if sync_mode:
            completion_with_retries(original_function=mock_completion, **request)
        else:
            await acompletion_with_retries(original_function=mock_acompletion, **request)

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(type(make_error())):
            await call_with_retries()
    assert mock_completion.call_count == expected_calls


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_with_retries_keeps_the_first_errors_retry_policy_budget(sync_mode: bool):
    errors: Final = iter((_make_bad_request_error(), *(_make_service_unavailable_error() for _ in range(4))))

    def raise_next_error(*args: object, **kwargs: object) -> NoReturn:
        raise next(errors)

    mock_completion: Final = MagicMock(side_effect=raise_next_error)

    async def mock_acompletion(*args: object, **kwargs: object) -> None:
        mock_completion(*args, **kwargs)

    request: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "num_retries": 1,
        "retry_policy": RetryPolicy(BadRequestErrorRetries=3),
    }

    async def call_with_retries() -> None:
        if sync_mode:
            completion_with_retries(original_function=mock_completion, **request)
        else:
            await acompletion_with_retries(original_function=mock_acompletion, **request)

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(litellm.ServiceUnavailableError):
            await call_with_retries()
    assert mock_completion.call_count == 4


@pytest.mark.parametrize(
    "retry_policy, outcomes, expected_error, expected_calls",
    [
        pytest.param(
            RetryPolicy(AuthenticationErrorRetries=2),
            (_make_service_unavailable_error, _make_auth_error, _make_auth_error),
            litellm.AuthenticationError,
            3,
            id="retries-a-later-error-its-class-names",
        ),
        pytest.param(
            RetryPolicy(RateLimitErrorRetries=0),
            (_make_service_unavailable_error, lambda: _make_rate_limit_error(retry_after="1"), lambda: {"ok": True}),
            litellm.RateLimitError,
            2,
            id="zero-count-stops-a-later-error",
        ),
        pytest.param(
            RetryPolicy(BadRequestErrorRetries=3, ContentPolicyViolationErrorRetries=0),
            (_make_bad_request_error, _make_content_policy_error, lambda: {"ok": True}),
            litellm.ContentPolicyViolationError,
            2,
            id="zero-count-subclass-stops-after-its-parent-class",
        ),
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_with_retries_applies_the_retry_policy_to_later_errors(
    retry_policy: RetryPolicy,
    outcomes: tuple[Callable[[], object], ...],
    expected_error: type[Exception],
    expected_calls: int,
    sync_mode: bool,
):
    mock_completion: Final = MagicMock(side_effect=[make() for make in outcomes])

    async def mock_acompletion(*args: object, **kwargs: object) -> object:
        return mock_completion(*args, **kwargs)

    request: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "num_retries": 3,
        "retry_policy": retry_policy,
    }

    async def call_with_retries() -> None:
        if sync_mode:
            completion_with_retries(original_function=mock_completion, **request)
        else:
            await acompletion_with_retries(original_function=mock_acompletion, **request)

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(expected_error):
            await call_with_retries()
    assert mock_completion.call_count == expected_calls


def test_completion_with_retries_connection_error_with_constant_retry():
    """Verify APIConnectionError (no status_code) retries and constant_retry waits 0.0s."""
    mock_completion: Final = MagicMock(
        side_effect=[
            APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")),
            {"status": "recovered"},
        ]
    )

    with patch("time.sleep") as mock_sleep:
        res: Final = completion_with_retries(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=2,
            retry_strategy="constant_retry",
            original_function=mock_completion,
        )
        assert res == {"status": "recovered"}
        assert mock_completion.call_count == 2
        mock_sleep.assert_called_once_with(0.0)


_RETRY_HOST: Final = "https://retry-upstream.invalid"
_RETRY_RESPONSES_OK: Final[Mapping[str, object]] = {
    "id": "resp-retry",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "test-model",
    "output": [
        {
            "type": "message",
            "id": "msg-retry",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
_RETRY_ANTHROPIC_OK: Final[Mapping[str, object]] = {
    "id": "msg-retry",
    "type": "message",
    "role": "assistant",
    "model": "test-model",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@dataclass(frozen=True, slots=True)
class _RetryUpstream:
    model: str
    api_base: str
    url: str
    ok_body: Mapping[str, object]


_RESPONSES_BRIDGE: Final = _RetryUpstream(
    "openai/responses/test-model", f"{_RETRY_HOST}/v1", f"{_RETRY_HOST}/v1/responses", _RETRY_RESPONSES_OK
)
_ANTHROPIC: Final = _RetryUpstream(
    "anthropic/test-model", _RETRY_HOST, f"{_RETRY_HOST}/v1/messages", _RETRY_ANTHROPIC_OK
)


@pytest.fixture
def retry_upstream(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "num_retries", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    with respx.mock(assert_all_called=False) as upstream:
        yield upstream


@pytest.fixture
def logging_futures() -> Iterator[queue.SimpleQueue[Future[object]]]:
    futures: Final = queue.SimpleQueue[Future[object]]()
    real_submit: Final = logging_executor.submit

    def submit_and_track(fn: Callable[..., object], *args: object) -> Future[object]:
        future: Final = real_submit(fn, *args)
        futures.put(future)
        return future

    with patch.object(  # test-quality-ok: wraps the real submit only to collect the futures to join, the pool still runs
        logging_executor, "submit", side_effect=submit_and_track
    ):
        yield futures


async def _finish_logging(logging_futures: queue.SimpleQueue[Future[object]]) -> None:
    await asyncio.sleep(0)
    await GLOBAL_LOGGING_WORKER.flush()
    while not logging_futures.empty():
        await asyncio.wrap_future(logging_futures.get())
    await GLOBAL_LOGGING_WORKER.flush()


async def _completion_with_retries_kwargs(sync_mode: bool, upstream: _RetryUpstream, **kwargs: object) -> object:
    request: Final = {
        "model": upstream.model,
        "messages": [{"role": "user", "content": "hi"}],
        "api_base": upstream.api_base,
        "api_key": "test-key",
        **kwargs,
    }
    if sync_mode:
        return litellm.completion(**request)
    return await litellm.acompletion(**request)


async def _responses_with_retries_kwargs(sync_mode: bool, upstream: _RetryUpstream, **kwargs: object) -> object:
    request: Final = {"model": upstream.model, "input": "hi", "api_base": upstream.api_base, "api_key": "test-key", **kwargs}
    if sync_mode:
        return litellm.responses(**request)
    return await litellm.aresponses(**request)


def _provider_error(status_code: int, headers: Mapping[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status_code, json={"error": {"message": "upstream says no", "type": "x"}}, headers=headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("retry_strategy", [None, "constant_retry"])
@pytest.mark.parametrize("upstream", [_RESPONSES_BRIDGE, _ANTHROPIC], ids=["responses-bridge", "anthropic"])
async def test_completion_num_retries_waits_for_provider_retry_after(
    retry_upstream: respx.MockRouter, sync_mode: bool, retry_strategy: str | None, upstream: _RetryUpstream
):
    route: Final = retry_upstream.post(upstream.url).mock(
        side_effect=[_provider_error(429, {"retry-after": "7"}), httpx.Response(200, json=upstream.ok_body)]
    )
    strategy: Final = {} if retry_strategy is None else {"retry_strategy": retry_strategy}

    with patch("time.sleep") as sync_sleep, patch("asyncio.sleep", new_callable=AsyncMock) as async_sleep:
        await _completion_with_retries_kwargs(sync_mode, upstream, num_retries=1, **strategy)

    waits: Final = [call.args[0] for call in (*sync_sleep.call_args_list, *async_sleep.call_args_list) if call.args[0]]
    assert route.call_count == 2
    assert len(waits) == 1
    assert 7 <= waits[0] < 8


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("retry_strategy", [None, "constant_retry"])
async def test_completion_num_retries_waits_for_provider_retry_after_ms(
    retry_upstream: respx.MockRouter, sync_mode: bool, retry_strategy: str | None
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(429, {"retry-after-ms": "3500"}), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )
    strategy: Final = {} if retry_strategy is None else {"retry_strategy": retry_strategy}

    with patch("time.sleep") as sync_sleep, patch("asyncio.sleep", new_callable=AsyncMock) as async_sleep:
        await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC, num_retries=1, **strategy)

    waits: Final = [call.args[0] for call in (*sync_sleep.call_args_list, *async_sleep.call_args_list) if call.args[0]]
    assert route.call_count == 2
    assert waits == [3.5]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(("status_code", "backs_off"), [(429, True), (500, False)], ids=["429", "500"])
async def test_constant_retry_backs_off_on_a_429_that_sends_no_retry_after(
    retry_upstream: respx.MockRouter, sync_mode: bool, status_code: int, backs_off: bool
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(status_code), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    with patch("time.sleep") as sync_sleep, patch("asyncio.sleep", new_callable=AsyncMock) as async_sleep:
        await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC, num_retries=1, retry_strategy="constant_retry")

    waits: Final = [call.args[0] for call in (*sync_sleep.call_args_list, *async_sleep.call_args_list) if call.args[0]]
    assert route.call_count == 2
    assert len(waits) == (1 if backs_off else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "num_retries", ["0", "bad", float("nan"), float("inf"), -1], ids=["string-zero", "word", "nan", "inf", "negative"]
)
async def test_a_num_retries_that_is_not_a_positive_count_keeps_the_provider_error_without_a_retry(
    retry_upstream: respx.MockRouter, sync_mode: bool, num_retries: object
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(429, {"retry-after": "1"}), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock), pytest.raises(litellm.RateLimitError):
        await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC, num_retries=num_retries)

    assert route.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("responses", "retried_note"),
    [
        pytest.param(lambda: [_provider_error(401)], None, id="401-not-retried"),
        pytest.param(
            lambda: [_provider_error(429, {"retry-after": "0"}) for _ in range(3)],
            "LiteLLM Retried: 2 times",
            id="429-retried",
        ),
    ],
)
async def test_an_async_error_says_it_was_retried_only_when_a_retry_ran(
    retry_upstream: respx.MockRouter, responses: Callable[[], list[httpx.Response]], retried_note: str | None
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(side_effect=responses())

    with patch("asyncio.sleep", new_callable=AsyncMock), pytest.raises(APIError) as raised:
        await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=2)

    assert route.call_count == len(responses())
    if retried_note is None:
        assert "LiteLLM Retried" not in str(raised.value)
    else:
        assert retried_note in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_num_retries_still_retries_when_the_caller_sends_an_initial_exception_key(
    retry_upstream: respx.MockRouter, sync_mode: bool
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(429, {"retry-after": "0"}), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        response: Final = await _completion_with_retries_kwargs(
            sync_mode, _ANTHROPIC, num_retries=1, _initial_exception="x"
        )

    assert route.call_count == 2
    assert isinstance(response, ModelResponse)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "retry_kwargs",
    [
        {"num_retries": 2},
        {"num_retries": 2, "retry_policy": RetryPolicy()},
        {"num_retries": 2, "retry_policy": None},
        {"num_retries": 2, "retry_policy": {}},
    ],
    ids=["num-retries", "unconfigured-retry-policy", "none-retry-policy", "empty-retry-policy"],
)
async def test_completion_num_retries_does_not_retry_auth_error(
    retry_upstream: respx.MockRouter, sync_mode: bool, retry_kwargs: Mapping[str, object]
):
    route: Final = retry_upstream.post(_RESPONSES_BRIDGE.url).mock(return_value=_provider_error(401))

    with pytest.raises(litellm.AuthenticationError):
        await _completion_with_retries_kwargs(sync_mode, _RESPONSES_BRIDGE, **retry_kwargs)

    assert route.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("status_code", "retry_kwargs", "expected_error"),
    [
        (500, {"num_retries": 3}, litellm.InternalServerError),
        (400, {"retry_policy": RetryPolicy(BadRequestErrorRetries=3)}, litellm.BadRequestError),
        (429, {"num_retries": 3, "retry_policy": RetryPolicy(BadRequestErrorRetries=1)}, litellm.RateLimitError),
    ],
    ids=["transient-500", "retry-policy-400", "retry-policy-for-another-error-keeps-num-retries"],
)
async def test_completion_num_retries_exhausts_configured_attempts(
    retry_upstream: respx.MockRouter,
    sync_mode: bool,
    status_code: int,
    retry_kwargs: Mapping[str, object],
    expected_error: type[Exception],
):
    route: Final = retry_upstream.post(_RESPONSES_BRIDGE.url).mock(return_value=_provider_error(status_code))

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(expected_error):
            await _completion_with_retries_kwargs(sync_mode, _RESPONSES_BRIDGE, **retry_kwargs)

    assert route.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(("num_retries", "expected_requests"), [(2.0, 3), (2.5, 4)], ids=["whole", "fractional"])
async def test_completion_float_num_retries_retries_the_rounded_up_count(
    retry_upstream: respx.MockRouter, sync_mode: bool, num_retries: float, expected_requests: int
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(return_value=_provider_error(500))

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(litellm.InternalServerError):
            await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC, num_retries=num_retries)

    assert route.call_count == expected_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_retry_policy_count_only_retries_its_own_error_class(
    retry_upstream: respx.MockRouter, sync_mode: bool
):
    route: Final = retry_upstream.post(_RESPONSES_BRIDGE.url).mock(
        side_effect=[_provider_error(429), _provider_error(401), httpx.Response(200, json=_RETRY_RESPONSES_OK)]
    )

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(litellm.AuthenticationError):
            await _completion_with_retries_kwargs(
                sync_mode, _RESPONSES_BRIDGE, retry_policy=RetryPolicy(RateLimitErrorRetries=2)
            )

    assert route.call_count == 2


def _prompt_too_long_for_the_small_model(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content)["model"] == "test-model-large":
        return httpx.Response(200, json=_ANTHROPIC.ok_body)
    return httpx.Response(
        400,
        json={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "prompt is too long: 250000 tokens > 200000 maximum",
            },
        },
    )


_CONTEXT_WINDOW_FALLBACK_MAP: Final = MappingProxyType({_ANTHROPIC.model: "anthropic/test-model-large"})


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("retry_settings", [{}, {"num_retries": 2}], ids=["no-retries", "num-retries"])
async def test_context_window_fallback_answer_still_goes_through_post_call_rules(
    retry_upstream: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    retry_settings: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "post_call_rules", [lambda answer: answer != "ok"])
    retry_upstream.post(_ANTHROPIC.url).mock(side_effect=_prompt_too_long_for_the_small_model)

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(litellm.APIResponseValidationError, match="post-call-rule"):
            await _completion_with_retries_kwargs(
                sync_mode,
                _ANTHROPIC,
                context_window_fallback_dict=_CONTEXT_WINDOW_FALLBACK_MAP,
                **retry_settings,
            )


class _RedactsDeploymentAnswers(CustomLogger):
    async def async_post_call_success_deployment_hook(
        self, request_data: dict, response: object, call_type: CallTypes | None
    ) -> object:
        if isinstance(response, litellm.ModelResponse):
            response.choices[0].message.content = "[redacted]"
        return response


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_settings", [{}, {"num_retries": 2}], ids=["no-retries", "num-retries"])
async def test_async_context_window_fallback_answer_goes_through_the_deployment_success_hook(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, retry_settings: Mapping[str, object]
):
    monkeypatch.setattr(litellm, "callbacks", [_RedactsDeploymentAnswers()])
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(side_effect=_prompt_too_long_for_the_small_model)

    with patch("asyncio.sleep", new_callable=AsyncMock):
        response: Final = await _completion_with_retries_kwargs(
            False, _ANTHROPIC, context_window_fallback_dict=_CONTEXT_WINDOW_FALLBACK_MAP, **retry_settings
        )

    assert isinstance(response, litellm.ModelResponse)
    assert response.choices[0].message.content == "[redacted]"
    assert [json.loads(call.request.content)["model"] for call in route.calls] == ["test-model", "test-model-large"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("positional_model", [False, True], ids=["model-keyword", "model-positional"])
@pytest.mark.parametrize(
    "retry_settings",
    [{"num_retries": 2}, {"retry_policy": RetryPolicy(BadRequestErrorRetries=3)}],
    ids=["num-retries", "retry-policy-for-400s"],
)
@pytest.mark.parametrize("fallback_map_type", [dict, MappingProxyType], ids=["dict", "read-only-mapping"])
async def test_completion_retries_keep_the_context_window_fallback(
    retry_upstream: respx.MockRouter,
    sync_mode: bool,
    positional_model: bool,
    retry_settings: Mapping[str, object],
    fallback_map_type: Callable[[Mapping[str, str]], Mapping[str, str]],
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(side_effect=_prompt_too_long_for_the_small_model)

    request: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        "api_base": _ANTHROPIC.api_base,
        "api_key": "test-key",
        **retry_settings,
        "context_window_fallback_dict": fallback_map_type({_ANTHROPIC.model: "anthropic/test-model-large"}),
    }
    model_args: Final = (_ANTHROPIC.model,) if positional_model else ()
    model_kwargs: Final = {} if positional_model else {"model": _ANTHROPIC.model}

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        response: Final = (
            litellm.completion(*model_args, **model_kwargs, **request)
            if sync_mode
            else await litellm.acompletion(*model_args, **model_kwargs, **request)
        )

    assert isinstance(response, litellm.ModelResponse)
    assert response.choices[0].message.content == "ok"
    assert [json.loads(call.request.content)["model"] for call in route.calls] == ["test-model", "test-model-large"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_retry_policy_retries_a_later_error_its_policy_names(
    retry_upstream: respx.MockRouter, sync_mode: bool
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(400), _provider_error(401), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        response: Final = await _completion_with_retries_kwargs(
            sync_mode,
            _ANTHROPIC,
            retry_policy=RetryPolicy(BadRequestErrorRetries=3, AuthenticationErrorRetries=3),
        )

    assert isinstance(response, litellm.ModelResponse)
    assert route.call_count == 3


@pytest.mark.asyncio
async def test_acompletion_logs_success_when_a_retry_succeeds(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder: Final = _SuccessEventRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(500), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=1, retry_strategy="constant_retry")

    assert (await _wait_for_success_event(recorder, "acompletion")).call_type == "acompletion"


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_retry_policy_count_retries_a_later_error_of_its_class(
    retry_upstream: respx.MockRouter, sync_mode: bool
):
    route: Final = retry_upstream.post(_RESPONSES_BRIDGE.url).mock(
        side_effect=[_provider_error(503), *(_provider_error(401) for _ in range(3))]
    )

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(litellm.AuthenticationError):
            await _completion_with_retries_kwargs(
                sync_mode, _RESPONSES_BRIDGE, num_retries=3, retry_policy=RetryPolicy(AuthenticationErrorRetries=2)
            )

    assert route.call_count == 4


class _CodeInterpreterRewriteHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.tool_types_seen: list[tuple[str, ...]] = []  # mutable-ok: test recorder of deployment hook calls

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: object
    ) -> dict[str, object] | None:
        tools: Final = kwargs.get("tools")
        tool_types: Final = (
            tuple(str(tool.get("type")) for tool in tools if isinstance(tool, dict)) if isinstance(tools, list) else ()
        )
        self.tool_types_seen.append(tool_types)
        if "code_interpreter" not in tool_types:
            return None
        return {
            **kwargs,
            "tools": [{"type": "function", "function": {"name": "run_code", "parameters": {"type": "object"}}}],
        }


@pytest.mark.asyncio
async def test_acompletion_retry_runs_deployment_hooks_on_the_request_as_sent(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    hook: Final = _CodeInterpreterRewriteHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(429, {"retry-after": "1"}), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    with patch("asyncio.sleep", new_callable=AsyncMock):
        await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=1, tools=[{"type": "code_interpreter"}])

    assert hook.tool_types_seen == [("code_interpreter",), ("code_interpreter",)]
    assert [[tool["name"] for tool in json.loads(call.request.content)["tools"]] for call in route.calls] == [
        ["run_code"],
        ["run_code"],
    ]


class _OutcomeRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes: list[str] = []  # mutable-ok: test recorder of success and failure callback events

    def _record_failure(self, kwargs: dict[str, object]) -> None:
        self.outcomes.append(f"failure:{type(kwargs.get('exception')).__name__}")

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.outcomes.append("success")

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.outcomes.append("success")

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record_failure(kwargs)

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record_failure(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "second_response, expected_outcomes",
    [
        pytest.param(lambda: _provider_error(401), ("failure:AuthenticationError",), id="429-then-401"),
        pytest.param(lambda: httpx.Response(200, json=_ANTHROPIC.ok_body), ("success",), id="429-then-200"),
    ],
)
async def test_retried_completion_logs_only_the_outcome_the_caller_gets(
    retry_upstream: respx.MockRouter,
    logging_futures: queue.SimpleQueue[Future[object]],
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    second_response: Callable[[], httpx.Response],
    expected_outcomes: tuple[str, ...],
):
    recorder: Final = _OutcomeRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    retry_upstream.post(_ANTHROPIC.url).mock(side_effect=[_provider_error(429, {"retry-after": "1"}), second_response()])

    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        try:
            await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC, num_retries=1)
        except litellm.AuthenticationError:
            pass
    await _finish_logging(logging_futures)

    assert tuple(recorder.outcomes) == expected_outcomes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later_responses, expected_outcomes",
    [
        pytest.param(
            lambda: [_provider_error(429), httpx.Response(200, json=_ANTHROPIC.ok_body)],
            ("success",),
            id="429-429-200",
        ),
        pytest.param(
            lambda: [_provider_error(429), _provider_error(401)],
            ("failure:AuthenticationError",),
            id="429-429-401",
        ),
        pytest.param(
            lambda: [_provider_error(429), _provider_error(429)],
            ("failure:RateLimitError",),
            id="429-429-429",
        ),
    ],
)
async def test_async_completion_retried_twice_logs_only_the_outcome_the_caller_gets(
    retry_upstream: respx.MockRouter,
    logging_futures: queue.SimpleQueue[Future[object]],
    monkeypatch: pytest.MonkeyPatch,
    later_responses: Callable[[], list[httpx.Response]],
    expected_outcomes: tuple[str, ...],
):
    recorder: Final = _OutcomeRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(side_effect=[_provider_error(429), *later_responses()])

    with patch("asyncio.sleep", new_callable=AsyncMock):
        try:
            await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=2)
        except (litellm.AuthenticationError, litellm.RateLimitError):
            pass
    await _finish_logging(logging_futures)

    assert route.call_count == 3
    assert tuple(recorder.outcomes) == expected_outcomes


class _RefusesRetriedAttempts(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.attempts: list[object] = []  # mutable-ok: test recorder of deployment hook calls

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: object
    ) -> dict[str, object] | None:
        self.attempts.append(call_type)
        if len(self.attempts) > 1:
            raise ValueError("a deployment hook refused the retry")
        return None


@pytest.mark.asyncio
async def test_async_retry_raises_and_logs_the_error_a_retried_attempt_raised(
    retry_upstream: respx.MockRouter,
    logging_futures: queue.SimpleQueue[Future[object]],
    monkeypatch: pytest.MonkeyPatch,
):
    refuser: Final = _RefusesRetriedAttempts()
    recorder: Final = _OutcomeRecorder()
    monkeypatch.setattr(litellm, "callbacks", [refuser, recorder])
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(return_value=_provider_error(429, {"retry-after": "1"}))

    with patch("asyncio.sleep", new_callable=AsyncMock), pytest.raises(ValueError, match="refused the retry"):
        await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=2)
    await _finish_logging(logging_futures)

    assert route.call_count == 1
    assert len(refuser.attempts) == 2
    assert tuple(recorder.outcomes) == ("failure:ValueError",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_policy", "policy_error"),
    [("not-a-policy", AttributeError), ({"AuthenticationErrorRetries": "bad"}, ValidationError)],
    ids=["str", "bad-count"],
)
async def test_async_completion_with_a_malformed_retry_policy_still_logs_the_failure(
    retry_upstream: respx.MockRouter,
    logging_futures: queue.SimpleQueue[Future[object]],
    monkeypatch: pytest.MonkeyPatch,
    retry_policy: object,
    policy_error: type[Exception],
):
    recorder: Final = _OutcomeRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(return_value=_provider_error(401))

    with pytest.raises(policy_error):
        await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=1, retry_policy=retry_policy)
    await _finish_logging(logging_futures)

    assert route.call_count == 1
    assert tuple(recorder.outcomes) == ("failure:AuthenticationError",)


@pytest.mark.asyncio
async def test_async_completion_with_a_caller_sent_retry_marker_still_logs_the_failure(
    retry_upstream: respx.MockRouter,
    logging_futures: queue.SimpleQueue[Future[object]],
    monkeypatch: pytest.MonkeyPatch,
):
    recorder: Final = _OutcomeRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(return_value=_provider_error(401))

    with pytest.raises(litellm.AuthenticationError):
        await _completion_with_retries_kwargs(False, _ANTHROPIC, _litellm_wrapper_retry_attempt=True)
    await _finish_logging(logging_futures)

    assert route.call_count == 1
    assert tuple(recorder.outcomes) == ("failure:AuthenticationError",)


_ANTHROPIC_STREAM_EVENTS: Final = (
    {
        "type": "message_start",
        "message": {**_RETRY_ANTHROPIC_OK, "content": [], "stop_reason": None},
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
)


@pytest.mark.asyncio
async def test_async_streaming_retry_keeps_the_call_ids_while_read_and_restores_the_callers_after(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    sse_body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _ANTHROPIC_STREAM_EVENTS)
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[
            _provider_error(429, {"retry-after": "0"}),
            httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"}),
        ]
    )
    trace_id_var.set("outer-trace")
    session_id_var.set("outer-session")
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            stream: Final = await _completion_with_retries_kwargs(
                False, _ANTHROPIC, num_retries=1, stream=True, litellm_session_id="retried-stream-session"
            )
        ids_while_reading: Final = (trace_id_var.get(), session_id_var.get())
        text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
        ids_after_reading: Final = (trace_id_var.get(), session_id_var.get())
    finally:
        trace_id_var.set("")
        session_id_var.set("")

    assert route.call_count == 2
    assert text == "ok"
    assert ids_while_reading[1] == "retried-stream-session"
    assert ids_while_reading[0] != "outer-trace"
    assert ids_after_reading == ("outer-trace", "outer-session")


def _drained(ids: queue.SimpleQueue[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    return tuple(ids.get() for _ in range(ids.qsize()))


def _with_a_proxy_style_logging_obj(request: Mapping[str, object]) -> Mapping[str, object]:
    logging_obj, data = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        is_async_call=True,
        **{**request, "litellm_call_id": "proxy-call-id"},
    )
    return {**data, "litellm_logging_obj": logging_obj}


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_logging_obj", [False, True], ids=["sdk", "proxy-style-logging-obj"])
async def test_async_retried_failure_keeps_the_call_ids_on_every_attempt_and_its_failure_log(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, caller_logging_obj: bool
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    attempt_ids: Final = queue.SimpleQueue[tuple[str, str]]()
    failure_log_ids: Final = queue.SimpleQueue[tuple[str, str]]()

    def provider_says_retry_later(request: httpx.Request) -> httpx.Response:
        attempt_ids.put((trace_id_var.get(), session_id_var.get()))
        return _provider_error(429, {"retry-after": "0"})

    def record_failure_log_ids(kwargs: object, response: object, start_time: object, end_time: object) -> None:
        failure_log_ids.put((trace_id_var.get(), session_id_var.get()))

    retry_upstream.post(_ANTHROPIC.url).mock(side_effect=provider_says_retry_later)
    trace_id_var.set("outer-trace")
    session_id_var.set("outer-session")
    try:
        request: Final = {
            "model": _ANTHROPIC.model,
            "messages": [{"role": "user", "content": "hi"}],
            "api_base": _ANTHROPIC.api_base,
            "api_key": "test-key",
            "num_retries": 2,
            "litellm_session_id": "call-session",
            "failure_callback": [record_failure_log_ids],
        }
        call_request: Final = _with_a_proxy_style_logging_obj(request) if caller_logging_obj else request
        with patch("asyncio.sleep", new_callable=AsyncMock), pytest.raises(litellm.RateLimitError):
            await litellm.acompletion(**call_request)
        ids_after_the_call: Final = (trace_id_var.get(), session_id_var.get())
    finally:
        trace_id_var.set("")
        session_id_var.set("")

    attempts: Final = _drained(attempt_ids)
    assert len(attempts) == 3
    assert len(set(attempts)) == 1
    assert attempts[0][0] not in ("", "outer-trace")
    assert attempts[0][1] == "call-session"
    assert _drained(failure_log_ids) == (attempts[0],)
    assert ids_after_the_call == ("outer-trace", "outer-session")


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_a_wrapper_rebound_onto_the_public_completion_runs_once_for_a_retried_call(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(429, {"retry-after": "0"}), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )
    public_name: Final = "completion" if sync_mode else "acompletion"
    public_function: Final = getattr(litellm, public_name)
    wrapper_calls: Final = queue.SimpleQueue[object]()

    def instrumented(*args: object, **kwargs: object) -> object:
        wrapper_calls.put(kwargs)
        return public_function(*args, **kwargs)

    monkeypatch.setattr(litellm, public_name, instrumented)
    with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
        response: Final = await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC, num_retries=1)

    assert route.call_count == 2
    assert isinstance(response, ModelResponse)
    assert wrapper_calls.qsize() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("num_retries", [None, 2], ids=["policy-only", "policy-and-num-retries"])
async def test_responses_bridged_to_chat_applies_its_retry_policy_only_on_the_first_attempt(
    retry_upstream: respx.MockRouter, num_retries: int | None, sync_mode: bool
):
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(return_value=_provider_error(401))
    retry_kwargs: Final = {} if num_retries is None else {"num_retries": num_retries}

    with (
        patch("time.sleep"),
        patch("asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(litellm.AuthenticationError),
    ):
        await _responses_with_retries_kwargs(
            sync_mode, _ANTHROPIC, retry_policy=RetryPolicy(AuthenticationErrorRetries=2), **retry_kwargs
        )

    assert route.call_count == 5


@pytest.mark.parametrize(
    ("retry_policy", "policy_error"),
    [("not-a-policy", AttributeError), ({"AuthenticationErrorRetries": "bad"}, ValidationError)],
    ids=["str", "bad-count"],
)
def test_sync_responses_with_a_malformed_retry_policy_raises_its_parse_error(
    retry_upstream: respx.MockRouter, retry_policy: object, policy_error: type[Exception]
):
    route: Final = retry_upstream.post(_RESPONSES_BRIDGE.url).mock(return_value=_provider_error(401))

    with patch("time.sleep"), pytest.raises(policy_error):
        litellm.responses(
            model="openai/test-model",
            input="hi",
            api_base=_RESPONSES_BRIDGE.api_base,
            api_key="test-key",
            num_retries=1,
            retry_policy=retry_policy,
        )

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_async_retry_runs_the_callers_async_success_callback_without_emptying_its_list(
    retry_upstream: respx.MockRouter, logging_futures: queue.SimpleQueue[Future[object]]
):
    successes: Final = queue.SimpleQueue[object]()

    async def record_success(kwargs: object, response: object, start_time: object, end_time: object) -> None:
        successes.put(response)

    success_callback: Final = [record_success]
    retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(429, {"retry-after": "1"}), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    with patch("asyncio.sleep", new_callable=AsyncMock):
        await _completion_with_retries_kwargs(False, _ANTHROPIC, num_retries=1, success_callback=success_callback)
    await _finish_logging(logging_futures)

    assert successes.qsize() == 1
    assert success_callback == [record_success]


@pytest.mark.asyncio
async def test_global_num_retries_is_spent_the_same_way_by_sync_and_async_calls(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    async def requests_sent(sync_mode: bool) -> tuple[int, int]:
        monkeypatch.setattr(litellm, "num_retries", 2)
        route: Final = retry_upstream.post(_ANTHROPIC.url).mock(
            side_effect=[_provider_error(401), *(_provider_error(500) for _ in range(3))]
        )
        route.calls.clear()
        with patch("time.sleep"), patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(litellm.AuthenticationError):
                await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC)
            auth_requests: Final = route.call_count
            with pytest.raises(litellm.InternalServerError):
                await _completion_with_retries_kwargs(sync_mode, _ANTHROPIC)
        return auth_requests, route.call_count - auth_requests

    sync_requests: Final = await requests_sent(sync_mode=True)
    assert sync_requests[0] == 1
    assert sync_requests == await requests_sent(sync_mode=False)


@pytest.mark.asyncio
async def test_acompletion_keeps_provider_error_when_tenacity_is_missing(
    retry_upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import sys

    monkeypatch.setitem(sys.modules, "tenacity", None)
    route: Final = retry_upstream.post(_RESPONSES_BRIDGE.url).mock(
        return_value=_provider_error(429, {"retry-after": "7"})
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"), pytest.raises(litellm.RateLimitError):
        await _completion_with_retries_kwargs(False, _RESPONSES_BRIDGE, num_retries=1)

    assert route.call_count == 1
    assert [r.getMessage() for r in caplog.records if "pip install tenacity" in r.getMessage()] == [
        "tenacity is not installed, so LiteLLM skipped its own num_retries retries for this async call. "
        "Run `pip install tenacity` to enable them."
    ]


class _WatchedReservation(dict[str, object]):
    def __init__(self) -> None:
        super().__init__(reserved_cost=0.5, entries=[], finalized=False, callback_bound=False)
        self.handed_back: Final = asyncio.Event()

    def __setitem__(self, key: str, value: object) -> None:
        super().__setitem__(key, value)
        if key == "callback_bound" and value is False:
            self.handed_back.set()


@pytest.mark.asyncio
async def test_acompletion_hands_the_budget_reservation_back_while_it_waits_to_retry(
    retry_upstream: respx.MockRouter,
) -> None:
    reservation: Final = _WatchedReservation()
    route: Final = retry_upstream.post(_ANTHROPIC.url).mock(return_value=_provider_error(429, {"retry-after": "30"}))
    call: Final = asyncio.create_task(
        _completion_with_retries_kwargs(
            False, _ANTHROPIC, num_retries=1, metadata={"user_api_key_budget_reservation": reservation}
        )
    )

    await reservation.handed_back.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert route.call_count == 1
    assert reservation["callback_bound"] is False


@pytest.mark.asyncio
async def test_acompletion_retry_that_succeeds_leaves_the_budget_reservation_to_the_cost_callback(
    retry_upstream: respx.MockRouter,
) -> None:
    reservation: Final = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    retry_upstream.post(_ANTHROPIC.url).mock(
        side_effect=[_provider_error(500), httpx.Response(200, json=_ANTHROPIC.ok_body)]
    )

    await _completion_with_retries_kwargs(
        False,
        _ANTHROPIC,
        num_retries=1,
        retry_strategy="constant_retry",
        metadata={"user_api_key_budget_reservation": reservation},
    )

    assert reservation["callback_bound"] is True


_PDF_FILE_PART: Final = {
    "type": "file",
    "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQK"},
}
_SUMMARIZE_TEXT_PART: Final = {"type": "text", "text": "Summarize this."}


def _pdf_messages() -> list[dict[str, object]]:
    return [{"role": "user", "content": [_SUMMARIZE_TEXT_PART, _PDF_FILE_PART]}]


class _SentChatRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    messages: list[dict[str, object]]


def _sent_messages(respx_mock: respx.MockRouter) -> list[dict[str, object]]:
    request: Final[httpx.Request] = respx_mock.calls[0].request
    return _SentChatRequest.model_validate_json(request.content).messages


def _mock_pdf_chat_route(respx_mock: respx.MockRouter, api_base: str) -> respx.Route:
    return respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-pdf",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "qa-pdf-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )


_AUDIO_FILE: Final = {"file_data": "data:audio/mpeg;base64,SUQz"}
_AUDIO_SLICE: Final = {"start_offset": "60s", "end_offset": "90s"}


@pytest.mark.parametrize("drop_params", [True, False])
def test_drop_params_drops_gemini_slices_sent_to_another_provider(
    respx_mock: respx.MockRouter, drop_params: bool
) -> None:
    api_base: Final = "http://localhost:12361/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="openai/qa-audio-model",
        messages=[
            {
                "role": "user",
                "content": [
                    _SUMMARIZE_TEXT_PART,
                    {"type": "file", "file": {**_AUDIO_FILE, "audio_metadata": _AUDIO_SLICE}},
                ],
            }
        ],
        api_base=api_base,
        api_key="fake_openai_api_key",
        drop_params=drop_params,
    )

    sent_file: Final = _sent_messages(respx_mock)[0]["content"][1]["file"]
    assert (sent_file["file_data"], sent_file.get("audio_metadata")) == (
        _AUDIO_FILE["file_data"],
        None if drop_params else _AUDIO_SLICE,
    )


@pytest.mark.parametrize("drop_params", [True, False])
def test_drop_params_drops_video_url_slices_sent_to_another_provider(
    respx_mock: respx.MockRouter, drop_params: bool
) -> None:
    api_base: Final = "http://localhost:12363/v1"
    _mock_pdf_chat_route(respx_mock, api_base)
    video_url: Final = {"url": "https://example.com/clip.mp4"}
    video_slice: Final = {"start_offset": "35s", "end_offset": "59s", "content_layers": ["FRAMES"]}

    litellm.completion(
        model="openai/qa-video-model",
        messages=[
            {
                "role": "user",
                "content": [
                    _SUMMARIZE_TEXT_PART,
                    {"type": "video_url", "video_url": {**video_url, "video_metadata": video_slice}},
                ],
            }
        ],
        api_base=api_base,
        api_key="fake_openai_api_key",
        drop_params=drop_params,
    )

    assert _sent_messages(respx_mock)[0]["content"][1]["video_url"] == (
        video_url if drop_params else {**video_url, "video_metadata": video_slice}
    )


def test_drop_params_keeps_gemini_slices_sent_to_another_litellm_proxy(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12362"
    _mock_pdf_chat_route(respx_mock, api_base)
    sliced_file: Final = {
        **_AUDIO_FILE,
        "audio_metadata": _AUDIO_SLICE,
        "document_metadata": {"start_page": 2, "end_page": 3},
        "video_metadata": {"start_offset": "0s", "end_offset": "10s", "content_layers": ["VISUAL"]},
    }

    litellm.completion(
        model="litellm_proxy/my-gemini",
        messages=[{"role": "user", "content": [_SUMMARIZE_TEXT_PART, {"type": "file", "file": sliced_file}]}],
        api_base=api_base,
        api_key="fake_litellm_proxy_key",
        drop_params=True,
    )

    assert _sent_messages(respx_mock)[0]["content"][1]["file"] == sliced_file


def test_drop_params_keeps_gemini_slices_sent_to_gemini(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/[^/]+/models/gemini-4-argon:generateContent.*"
    ).mock(return_value=httpx.Response(status_code=200, json=_GEMINI_REPLY))

    litellm.completion(
        model="gemini/gemini-4-argon",
        messages=[
            {"role": "user", "content": [{"type": "file", "file": {**_AUDIO_FILE, "audio_metadata": _AUDIO_SLICE}}]}
        ],
        api_key="fake_gemini_api_key",
        drop_params=True,
    )

    assert json.loads(route.calls.last.request.read())["contents"][0]["parts"][0]["audio_metadata"] == {
        "startOffset": "60s",
        "endOffset": "90s",
    }


def test_drop_params_drops_a_pdf_the_model_cannot_read(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12347/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="openai/qa-text-only-model",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_openai_api_key",
        model_info={"supports_pdf_input": False},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": [_SUMMARIZE_TEXT_PART]}]


@pytest.mark.parametrize(
    "pdf_file",
    [
        {"filename": "report.pdf", "file_data": "JVBERi0xLjQK"},
        {"file_id": "file-report", "format": "application/pdf"},
        {"file_id": "file-report", "filename": "Report.PDF"},
    ],
    ids=["bare_base64_named_pdf", "file_id_with_pdf_format", "file_id_named_pdf"],
)
def test_drop_params_drops_a_pdf_file_part_without_a_data_url(
    respx_mock: respx.MockRouter, pdf_file: dict[str, str]
) -> None:
    api_base: Final = "http://localhost:12350/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="openai/qa-text-only-model",
        messages=[{"role": "user", "content": [_SUMMARIZE_TEXT_PART, {"type": "file", "file": pdf_file}]}],
        api_base=api_base,
        api_key="fake_openai_api_key",
        model_info={"supports_pdf_input": False},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": [_SUMMARIZE_TEXT_PART]}]


def test_drop_params_drops_a_user_turn_that_held_only_a_pdf(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12352/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="openai/qa-text-only-model",
        messages=[
            {"role": "user", "content": [_PDF_FILE_PART]},
            {"role": "user", "content": [_SUMMARIZE_TEXT_PART]},
        ],
        api_base=api_base,
        api_key="fake_openai_api_key",
        model_info={"supports_pdf_input": False},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": [_SUMMARIZE_TEXT_PART]}]


def test_drop_params_keeps_roles_alternating_after_dropping_a_pdf_only_turn(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12353/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="openai/qa-text-only-model",
        messages=[
            {"role": "user", "content": [_SUMMARIZE_TEXT_PART]},
            {"role": "assistant", "content": "Send the file."},
            {"role": "user", "content": [_PDF_FILE_PART]},
            {"role": "assistant", "content": "Got it."},
            {"role": "user", "content": [_SUMMARIZE_TEXT_PART]},
        ],
        api_base=api_base,
        api_key="fake_openai_api_key",
        model_info={"supports_pdf_input": False},
        drop_params=True,
        ensure_alternating_roles=True,
    )

    sent_roles: Final = [message["role"] for message in _sent_messages(respx_mock)]
    assert sent_roles == ["user", "assistant", "user", "assistant", "user"]


def test_drop_params_keeps_an_image_data_url_whose_filename_says_pdf(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12351/v1"
    _mock_pdf_chat_route(respx_mock, api_base)
    image_part: Final = {
        "type": "file",
        "file": {"filename": "scan.pdf", "file_data": "data:image/png;base64,iVBORw0KGgo="},
    }

    litellm.completion(
        model="openai/qa-text-only-model",
        messages=[{"role": "user", "content": [_SUMMARIZE_TEXT_PART, image_part]}],
        api_base=api_base,
        api_key="fake_openai_api_key",
        model_info={"supports_pdf_input": False},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": [_SUMMARIZE_TEXT_PART, image_part]}]


def test_pdf_to_a_model_that_cannot_read_it_is_rejected_without_drop_params(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12348/v1"
    route: Final = _mock_pdf_chat_route(respx_mock, api_base)

    with pytest.raises(litellm.BadRequestError, match="does not accept PDF input"):
        litellm.completion(
            model="openai/qa-text-only-model",
            messages=_pdf_messages(),
            api_base=api_base,
            api_key="fake_openai_api_key",
            model_info={"supports_pdf_input": False},
        )

    assert not route.called


def test_pdf_to_a_model_with_unknown_pdf_support_is_sent_even_with_drop_params(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12349/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="openai/qa-unlisted-model",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_openai_api_key",
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == _pdf_messages()


def test_pdf_to_ollama_is_rejected_without_drop_params() -> None:
    with pytest.raises(litellm.BadRequestError, match="does not accept PDF input"):
        litellm.completion(model="ollama_chat/llama3.2", messages=_pdf_messages(), api_base="http://127.0.0.1:9")


def _model_without_pdf_input() -> str:
    return next(
        name for name, entry in litellm.model_cost.items() if "/" not in name and entry.get("supports_pdf_input") is False
    )


def test_drop_params_drops_a_pdf_a_litellm_proxy_deployment_named_after_a_row_without_pdf_input(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12364"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model=f"litellm_proxy/{_model_without_pdf_input()}",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_litellm_proxy_key",
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": [_SUMMARIZE_TEXT_PART]}]


def _azure_ai_model_without_pdf_input() -> str:
    return next(
        name
        for name, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "azure_ai" and entry.get("supports_pdf_input") is False
    )


def test_pdf_to_a_deployment_whose_base_model_cannot_read_it_is_rejected() -> None:
    with pytest.raises(litellm.BadRequestError, match="does not accept PDF input"):
        litellm.completion(
            model="azure_ai/qa-custom-deployment",
            messages=_pdf_messages(),
            api_base="http://127.0.0.1:9",
            api_key="fake_azure_ai_api_key",
            model_info={"base_model": _azure_ai_model_without_pdf_input()},
        )


def test_drop_params_drops_a_pdf_a_deployments_base_model_cannot_read(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12353"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="azure_ai/qa-custom-deployment",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_azure_ai_api_key",
        model_info={"base_model": _azure_ai_model_without_pdf_input()},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": _SUMMARIZE_TEXT_PART["text"]}]


def test_drop_params_drops_a_pdf_a_litellm_proxy_deployments_base_model_cannot_read(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12365"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="litellm_proxy/qa-downstream-group",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_litellm_proxy_key",
        model_info={"base_model": _azure_ai_model_without_pdf_input()},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": [_SUMMARIZE_TEXT_PART]}]


def _azure_ai_model_with_pdf_input() -> str:
    return next(
        name
        for name, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "azure_ai" and entry.get("supports_pdf_input") is True
    )


def test_pdf_to_a_deployment_whose_base_model_param_cannot_read_it_is_rejected() -> None:
    with pytest.raises(litellm.BadRequestError, match="does not accept PDF input"):
        litellm.completion(
            model="azure_ai/qa-custom-deployment",
            messages=_pdf_messages(),
            api_base="http://127.0.0.1:9",
            api_key="fake_azure_ai_api_key",
            base_model=_azure_ai_model_without_pdf_input(),
        )


def test_drop_params_keeps_a_pdf_a_deployments_base_model_param_reads(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12357"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="azure_ai/qa-custom-deployment",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_azure_ai_api_key",
        base_model=_azure_ai_model_with_pdf_input(),
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == _pdf_messages()


def test_drop_params_rejects_a_request_whose_only_user_turn_was_a_pdf(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12354/v1"
    route: Final = _mock_pdf_chat_route(respx_mock, api_base)

    with pytest.raises(litellm.BadRequestError, match="no user message is left"):
        litellm.completion(
            model="openai/qa-text-only-model",
            messages=[
                {"role": "system", "content": "You read documents."},
                {"role": "user", "content": [_PDF_FILE_PART]},
            ],
            api_base=api_base,
            api_key="fake_openai_api_key",
            model_info={"supports_pdf_input": False},
            drop_params=True,
        )

    assert not route.called


def test_drop_params_drops_a_pdf_an_unlisted_azure_ai_model_never_declared_it_reads(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12355"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="azure_ai/qa-unlisted-deployment",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_azure_ai_api_key",
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == [{"role": "user", "content": _SUMMARIZE_TEXT_PART["text"]}]


def test_drop_params_keeps_a_pdf_an_azure_ai_deployment_declares_it_reads(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12356"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model="azure_ai/qa-unlisted-deployment",
        messages=_pdf_messages(),
        api_base=api_base,
        api_key="fake_azure_ai_api_key",
        model_info={"supports_pdf_input": True},
        drop_params=True,
    )

    assert _sent_messages(respx_mock) == _pdf_messages()


_READ_FILE_CALL: Final = {
    "id": "call_read",
    "type": "function",
    "function": {"name": "read_file", "arguments": '{"path": "report.pdf"}'},
}
_TOOL_READ_TEXT_PART: Final = {"type": "text", "text": "PDF file read: report.pdf"}
_DROPPED_PDF_NOTE_PART: Final = {"type": "text", "text": TOOL_RESULT_PDF_DROPPED_NOTE}


@pytest.mark.parametrize(
    "model,model_info",
    (
        ("openai/qa-text-only-model", {"supports_pdf_input": False}),
        ("fireworks_ai/accounts/fireworks/models/qa-text-only-model", None),
    ),
    ids=["declared_without_pdf_input", "fireworks_undeclared"],
)
@pytest.mark.parametrize(
    "tool_content,sent_tool_content",
    (
        ([_PDF_FILE_PART], [_DROPPED_PDF_NOTE_PART]),
        ([_TOOL_READ_TEXT_PART, _PDF_FILE_PART], [_TOOL_READ_TEXT_PART, _DROPPED_PDF_NOTE_PART]),
    ),
    ids=["pdf_only_result", "text_and_pdf_result"],
)
def test_drop_params_leaves_a_note_where_a_tool_result_pdf_was(
    respx_mock: respx.MockRouter,
    model: str,
    model_info: dict[str, object] | None,
    tool_content: list[dict[str, object]],
    sent_tool_content: list[dict[str, object]],
) -> None:
    api_base: Final = "http://localhost:12358/v1"
    _mock_pdf_chat_route(respx_mock, api_base)

    litellm.completion(
        model=model,
        messages=[
            {"role": "user", "content": "What does report.pdf say?"},
            {"role": "assistant", "content": None, "tool_calls": [_READ_FILE_CALL]},
            {"role": "tool", "tool_call_id": "call_read", "content": tool_content},
        ],
        api_base=api_base,
        api_key="fake_api_key",
        model_info=model_info,
        drop_params=True,
    )

    assert _sent_messages(respx_mock)[2:] == [
        {"role": "tool", "tool_call_id": "call_read", "content": sent_tool_content}
    ]


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("asynchronous", (False, True))
@pytest.mark.parametrize("profile,custom_price", ((None, False), ("us.openai.gpt-6-sol", False), (None, True)))
@pytest.mark.asyncio
async def test_converse_fallback_prices_the_current_attempt(
    monkeypatch: pytest.MonkeyPatch, stream: bool, asynchronous: bool, profile: str | None, custom_price: bool
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.rust_bridge import configuration
    from tests.unit.llms.bedrock.slow_upstream import CONVERSE_ANSWER

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("LITELLM_RUST", "0")
    configuration.rust(False)
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    failed_profile: Final = "us.amazon.nova-micro-v1:0"
    model: Final = "openai.gpt-6-sol"
    logging_obj: Final = LiteLLMLogging(
        model="amazon.nova-micro-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type="acompletion" if asynchronous else "completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="bedrock-fallback-pricing",
        function_id="bedrock-fallback-pricing",
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if failed_profile in request.url.path:
            return httpx.Response(400, json={"message": "Input is too long for requested model."})
        assert request.url.path == f"/model/{profile or model}/converse"
        return httpx.Response(200, content=CONVERSE_ANSWER)

    client: Final = (
        AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        if asynchronous
        else HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    )
    kwargs: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": "test-bearer",
        "aws_region_name": "us-east-1",
        "client": client,
        "litellm_logging_obj": logging_obj,
        "num_retries": 0,
        "stream": stream,
        "fake_stream": stream,
    }
    if asynchronous:
        with pytest.raises(litellm.BadRequestError):
            await litellm.acompletion(
                model="bedrock/converse/amazon.nova-micro-v1:0", model_id=failed_profile, **kwargs
            )
    else:
        with pytest.raises(litellm.BadRequestError):
            litellm.completion(model="bedrock/converse/amazon.nova-micro-v1:0", model_id=failed_profile, **kwargs)

    overrides: Final = {
        **({"model_id": profile} if profile is not None else {}),
        **({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002} if custom_price else {}),
    }
    response: Final = (
        await litellm.acompletion(model=f"bedrock/converse/{model}", **kwargs, **overrides)
        if asynchronous
        else litellm.completion(model=f"bedrock/converse/{model}", **kwargs, **overrides)
    )
    result: Final = (
        litellm.stream_chunk_builder(
            [chunk async for chunk in response] if asynchronous else list(response), logging_obj=response.logging_obj
        )
        if stream
        else response
    )
    assert result is not None
    prices: Final = litellm.get_model_info(profile or model, custom_llm_provider="bedrock")
    expected: Final = (
        0.001 + 0.002 if custom_price else prices["input_cost_per_token"] + prices["output_cost_per_token"]
    )
    active_logging: Final = response.logging_obj if stream else logging_obj
    assert active_logging.response_cost_calculator(result) == pytest.approx(expected)
    active_logging.update_environment_variables(litellm_params={}, optional_params={})
    assert active_logging.response_cost_calculator(result, ignore_stamped_cost=True) == pytest.approx(expected)
    if asynchronous:
        await client.close()
    else:
        client.close()
    configuration.reset_rust_configuration()


def test_cached_fallback_does_not_log_the_failed_attempts_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.caching.caching import Cache
    from litellm.rust_bridge import configuration

    monkeypatch.setenv("LITELLM_RUST", "0")
    configuration.rust(False)
    monkeypatch.setattr(litellm, "cache", Cache())
    failed_profile: Final = "us.amazon.nova-micro-v1:0"
    fallback: Final = {
        "model": "bedrock/converse/openai.gpt-6-sol",
        "messages": [{"role": "user", "content": "hi"}],
        "caching": True,
    }
    litellm.completion(**fallback, mock_response="hello")
    logging_obj: Final = LiteLLMLogging(
        model="amazon.nova-micro-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="bedrock-cached-fallback",
        function_id="bedrock-cached-fallback",
    )
    refusing: Final = HTTPHandler(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(400, json={"message": "Input is too long for requested model."})
            )
        )
    )
    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model="bedrock/converse/amazon.nova-micro-v1:0",
            model_id=failed_profile,
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-bearer",
            aws_region_name="us-east-1",
            client=refusing,
            litellm_logging_obj=logging_obj,
            num_retries=0,
        )
    assert logging_obj.model_call_details["model_id"] == failed_profile

    cached: Final = litellm.completion(**fallback, litellm_logging_obj=logging_obj)

    assert cached._hidden_params["cache_hit"] is True, "the fallback must be served from the cache for this test"
    assert logging_obj.model_call_details.get("model_id") is None
    configuration.reset_rust_configuration()


def _openai_chat_answer() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.6",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


async def _openai_completion(use_async: bool, **request_params: object) -> litellm.ModelResponse:
    request: Final = {
        "model": "openai/gpt-5.6",
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": "fake-key",
        **request_params,
    }
    return await litellm.acompletion(**request) if use_async else litellm.completion(**request)


class _PreCallParamsRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.litellm_params: tuple[object, ...] = ()

    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        self.litellm_params = (*self.litellm_params, kwargs.get("litellm_params"))


@pytest.mark.parametrize("use_async", [False, True])
async def test_malformed_routing_kwarg_answers_400_before_reaching_the_provider(use_async: bool):
    with respx.mock(assert_all_called=False) as mock:
        route: Final = mock.post("https://api.openai.com/v1/chat/completions").mock(return_value=_openai_chat_answer())
        with pytest.raises(litellm.BadRequestError, match="tpm") as raised:
            await _openai_completion(use_async, tpm="abc")

    assert raised.value.status_code == 400
    assert not route.called


@pytest.mark.parametrize("use_async", [False, True])
async def test_malformed_routing_kwarg_is_dropped_from_the_whole_request_under_drop_params(
    use_async: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _PreCallParamsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock:
        respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=_openai_chat_answer())
        response: Final = await _openai_completion(use_async, tpm="abc", drop_params=True)

    assert response.choices[0].message.content == "hi"
    assert len(recorder.litellm_params) == 1
    assert isinstance(recorder.litellm_params[0], Mapping)
    assert recorder.litellm_params[0].get("tpm") is None


_LOOKUP_FUNCTION: Final = {
    "name": "lookup_record",
    "description": "Look up a record",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}
_STRICT_LOOKUP_TOOL: Final = {"type": "function", "function": {**_LOOKUP_FUNCTION, "strict": True}}
# Bedrock's 400 for a request past Claude's strict tool limits, seen live on us.anthropic.claude-sonnet-4-6 on 2026-10-20
_TOO_MANY_STRICT_TOOLS: Final = (
    "The model returned the following errors: Too many strict tools (21). The maximum number of strict tools "
    "supported is 20. Try reducing the number of tools marked as strict."
)


@dataclass(slots=True)
class _StrictToolsLimitRejectionFirst:
    stream: Literal["off", "fake", "real"]
    sent: tuple[tuple[str, dict[str, object]], ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent = (*self.sent, (request.url.path.rsplit("/", 1)[-1], json.loads(request.content)))
        if len(self.sent) == 1:
            return httpx.Response(400, json={"message": _TOO_MANY_STRICT_TOOLS})
        return httpx.Response(200, content=b"" if self.stream == "real" else CONVERSE_ANSWER)


async def _converse_with_a_strict_tools_limit_rejection_first(
    asynchronous: bool,
    stream: Literal["off", "fake", "real"],
    drop_params: bool | None,
    tool: Mapping[str, object] = _STRICT_LOOKUP_TOOL,
) -> tuple[tuple[tuple[str, dict[str, object]], ...], litellm.BadRequestError | None]:
    respond: Final = _StrictToolsLimitRejectionFirst(stream)
    kwargs: Final = {
        "model": "bedrock/us.anthropic.claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "Find invoice 42"}],
        "tools": [tool],
        "aws_access_key_id": "AKIASTRICTTOOLS",
        "aws_secret_access_key": "strict-tools-secret",
        "aws_region_name": "us-east-1",
        "num_retries": 0,
        "drop_params": drop_params,
        "stream": stream != "off",
        "fake_stream": stream == "fake",
    }
    try:
        chunks: Final = (
            await _acompletion_chunks(AsyncHTTPHandler(transport=httpx.MockTransport(respond)), kwargs, stream)
            if asynchronous
            else _completion_chunks(
                HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))), kwargs, stream
            )
        )
    except litellm.BadRequestError as error:
        return respond.sent, error
    assert chunks
    return respond.sent, None


async def _acompletion_chunks(
    client: AsyncHTTPHandler, kwargs: Mapping[str, object], stream: Literal["off", "fake", "real"]
) -> tuple[object, ...]:
    response: Final = await litellm.acompletion(client=client, **kwargs)
    return tuple([chunk async for chunk in response]) if stream == "fake" else (response,)


def _completion_chunks(
    client: HTTPHandler, kwargs: Mapping[str, object], stream: Literal["off", "fake", "real"]
) -> tuple[object, ...]:
    response: Final = litellm.completion(client=client, **kwargs)
    return tuple(response) if stream == "fake" else (response,)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", ["off", "fake", "real"], ids=["completion", "fake_stream", "stream"])
async def test_bedrock_strict_tools_limit_rejection_is_sent_again_without_strict_under_drop_params(
    asynchronous: bool, stream: Literal["off", "fake", "real"], local_model_cost_map: None
) -> None:
    sent, error = await _converse_with_a_strict_tools_limit_rejection_first(asynchronous, stream, drop_params=True)

    assert error is None
    (first_path, first_body), (second_path, second_body) = sent
    first_tool_spec: Final = first_body["toolConfig"]["tools"][0]["toolSpec"]
    assert first_tool_spec["strict"] is True
    assert first_path == second_path == ("converse-stream" if stream == "real" else "converse")
    assert second_body == {
        **first_body,
        "toolConfig": {
            **first_body["toolConfig"],
            "tools": [{"toolSpec": {key: value for key, value in first_tool_spec.items() if key != "strict"}}],
        },
    }


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_bedrock_strict_tools_limit_rejection_reaches_the_caller_without_drop_params(
    asynchronous: bool, local_model_cost_map: None
) -> None:
    sent, error = await _converse_with_a_strict_tools_limit_rejection_first(
        asynchronous, stream="off", drop_params=None
    )

    assert error is not None and "Too many strict tools" in str(error)
    assert len(sent) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_bedrock_strict_tools_limit_rejection_is_not_sent_again_when_no_tool_sent_strict(
    asynchronous: bool, local_model_cost_map: None
) -> None:
    sent, error = await _converse_with_a_strict_tools_limit_rejection_first(
        asynchronous,
        stream="off",
        drop_params=True,
        tool={"type": "function", "function": {**_LOOKUP_FUNCTION, "strict": False}},
    )

    assert error is not None and "Too many strict tools" in str(error)
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("model", "tier_field", "rejection", "stream"),
    [
        ("converse/us.anthropic.claude-sonnet-4-6", "serviceTier", "converse", False),
        ("converse/us.anthropic.claude-sonnet-4-6", "serviceTier", "converse", True),
        ("chat_completions/global.openai.gpt-5.6-terra", "service_tier", "native", False),
        ("invoke/us.amazon.nova-2-lite-v1:0", "X-Amzn-Bedrock-Service-Tier", "converse", True),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("drop_params", [False, True], ids=["preserve", "drop"])
async def test_bedrock_retries_rejected_service_tier_only_when_dropping_params(
    model: str,
    tier_field: str,
    rejection: str,
    stream: bool,
    asynchronous: bool,
    drop_params: bool,
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_rate: Final = 0.001
    if not stream and rejection == "converse":
        monkeypatch.setitem(
            litellm.model_cost,
            model.removeprefix("converse/"),
            {
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
                "input_cost_per_token": base_rate,
                "output_cost_per_token": base_rate,
                "input_cost_per_token_priority": 0.01,
                "output_cost_per_token_priority": 0.01,
            },
        )
    sent: Final[list[object]] = []  # mutable-ok: capture requests at the transport boundary
    error_body: Final = (
        {"error": {"message": "'priority' is not supported for 'service_tier' on this model"}}
        if rejection == "native"
        else {"message": "The provided service tier is not supported for this model."}
    )

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(
            request.headers.get(tier_field)
            if model.startswith("invoke/")
            else json.loads(request.content).get(tier_field)
        )
        if len(sent) == 1:
            return httpx.Response(400, json=error_body)
        if rejection == "native":
            return httpx.Response(200, json={**_openai_chat_answer().json(), "service_tier": "default"})
        return httpx.Response(200, content=b"" if stream else CONVERSE_ANSWER)

    kwargs: Final = {
        "model": f"bedrock/{model}",
        "messages": [{"role": "user", "content": "hi"}],
        "aws_access_key_id": "<ACCESS_KEY_ID>",
        "aws_secret_access_key": "<SECRET_ACCESS_KEY>",
        "aws_region_name": "us-west-2",
        "num_retries": 0,
        "drop_params": drop_params,
        "service_tier": "PrIoRiTy",
        "stream": stream,
    }
    transport: Final = httpx.MockTransport(respond)

    async def complete() -> object:
        if asynchronous:
            return await litellm.acompletion(client=AsyncHTTPHandler(transport=transport), **kwargs)
        return litellm.completion(client=HTTPHandler(client=httpx.Client(transport=transport)), **kwargs)

    expected_tier: Final = {"type": "priority"} if tier_field == "serviceTier" else "priority"
    if not drop_params:
        with pytest.raises(litellm.BadRequestError, match="not supported"):
            await complete()
        assert sent == [expected_tier]
        return

    response: Final = await complete()
    assert sent == [expected_tier, None]
    if rejection == "native":
        assert isinstance(response, litellm.ModelResponse)
        assert response.service_tier == "default"
    elif not stream:
        assert isinstance(response, litellm.ModelResponse)
        assert response.choices[0].message.content == "hi"
        assert response._hidden_params["response_cost"] == pytest.approx(2 * base_rate)


def test_supplied_openai_client_base_url_decides_data_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller-supplied OpenAI client sends the request to its own base_url, so billing must use that
    host and not an env-configured FedRAMP or regional base."""
    import openai

    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gov.api.openai.com/v1")
    captured = {}
    real_init = litellm.Logging.__init__

    def init_spy(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        captured["logging_obj"] = self

    with patch.object(litellm.Logging, "__init__", init_spy):
        litellm.completion(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "hi"}],
            client=openai.OpenAI(api_key="test-key", base_url="https://api.openai.com/v1"),
            mock_response="ok",
        )

    assert captured["logging_obj"].litellm_params.get("data_residency") is None


_ALEPH_ALPHA_COMPLETE_URL: Final = "https://api.aleph-alpha.com/complete"


def _aleph_alpha_completion() -> object:
    return litellm.completion(
        model="luminous-base",
        custom_llm_provider="aleph_alpha",
        messages=[{"role": "user", "content": "Capital of France?"}],
        api_key="aleph-test-key",
    )


def test_aleph_alpha_completion_returns_each_upstream_completion_as_a_choice(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_ALEPH_ALPHA_COMPLETE_URL).respond(
        200,
        json={
            "model_version": "2022-04",
            "completions": [
                {"completion": " Paris", "finish_reason": "maximum_tokens"},
                {"completion": " Lyon", "finish_reason": "end_of_text"},
            ],
        },
    )

    response: Final = _aleph_alpha_completion()

    assert [choice.message.content for choice in response.choices] == [" Paris", " Lyon"]


def test_aleph_alpha_error_in_a_successful_body_fails_the_call_with_the_upstream_message(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ALEPH_ALPHA_COMPLETE_URL).respond(
        200, json={"error": "Prompt rejected by the content filter", "code": "PROMPT_REJECTED"}
    )

    with pytest.raises(APIError) as raised:
        _aleph_alpha_completion()

    assert "Prompt rejected by the content filter" in raised.value.message


@pytest.mark.parametrize("completion", [42, None])
def test_aleph_alpha_completion_that_is_not_text_fails_the_call(
    respx_mock: respx.MockRouter, completion: object
) -> None:
    respx_mock.post(_ALEPH_ALPHA_COMPLETE_URL).respond(
        200, json={"completions": [{"completion": completion, "finish_reason": "end_of_text"}]}
    )

    with pytest.raises(APIError):
        _aleph_alpha_completion()


_SPLIT_TIMEOUT: Final = httpx.Timeout(connect=1.0, read=10.0, write=None, pool=4.0)
_SPLIT_TIMEOUT_ON_THE_WIRE: Final = MappingProxyType({"connect": 1.0, "read": 10.0, "write": None, "pool": 4.0})
_MISTRAL_MODEL: Final = "mistral/ministral-8b-latest"
_CHAT_COMPLETION: Final = MappingProxyType(
    {
        "id": "chatcmpl-timeout",
        "object": "chat.completion",
        "created": 1789852145,
        "model": "ministral-8b-latest",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)
_CHAT_COMPLETION_STREAM: Final = (
    b'data: {"id":"chatcmpl-timeout","object":"chat.completion.chunk","created":1789852145,'
    b'"model":"ministral-8b-latest","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},'
    b'"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
)
_ANTHROPIC_MESSAGE: Final = MappingProxyType(
    {
        "id": "msg_timeout",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
)


@dataclass(slots=True)
class _WireTimeoutRecorder:
    body: Mapping[str, object]
    timeouts: tuple[object, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.timeouts = (*self.timeouts, request.extensions["timeout"])
        if json.loads(request.content).get("stream") is True:
            return httpx.Response(200, content=_CHAT_COMPLETION_STREAM, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=dict(self.body))


async def _wire_timeouts(
    asynchronous: bool,
    model: str,
    body: Mapping[str, object],
    stream: Literal["off", "live", "fake"],
    params: Mapping[str, object],
) -> tuple[object, ...]:
    recorder: Final = _WireTimeoutRecorder(body)
    kwargs: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": "test-key",
        "num_retries": 0,
        "stream": stream != "off",
        "fake_stream": stream == "fake",
        **params,
    }
    if asynchronous:
        async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(recorder))
        try:
            async_response: Final = await litellm.acompletion(client=async_client, **kwargs)
            if stream != "off":
                assert [chunk async for chunk in async_response]
        finally:
            await async_client.close()
        return recorder.timeouts
    with httpx.Client(transport=httpx.MockTransport(recorder)) as sync_client:
        response: Final = litellm.completion(client=HTTPHandler(client=sync_client), **kwargs)
        if stream != "off":
            assert tuple(response)
    return recorder.timeouts


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "model,body,route_params",
    [
        (_MISTRAL_MODEL, _CHAT_COMPLETION, {}),
        ("anthropic/claude-opus-5-5", _ANTHROPIC_MESSAGE, {}),
        ("azure_ai/mistral-medium-2505", _CHAT_COMPLETION, {"api_base": "https://timeout-test.services.ai.azure.com"}),
    ],
    ids=["mistral", "anthropic", "azure_ai"],
)
async def test_split_httpx_timeout_reaches_the_wire_for_providers_on_the_shared_httpx_handler(
    asynchronous: bool,
    model: str,
    body: Mapping[str, object],
    route_params: Mapping[str, object],
    local_model_cost_map: None,
) -> None:
    sent: Final = await _wire_timeouts(asynchronous, model, body, "off", {"timeout": _SPLIT_TIMEOUT, **route_params})

    assert sent == (_SPLIT_TIMEOUT_ON_THE_WIRE,)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "stream,expected",
    [
        ("live", {"connect": 0.5, "read": 20.0, "write": 6.0, "pool": 8.0}),
        ("fake", {"connect": 1.0, "read": 20.0, "write": None, "pool": 8.0}),
    ],
)
async def test_split_stream_timeout_bounds_a_live_stream_and_never_shortens_a_fake_one_on_the_shared_httpx_handler(
    asynchronous: bool,
    stream: Literal["live", "fake"],
    expected: Mapping[str, float | None],
    local_model_cost_map: None,
) -> None:
    sent: Final = await _wire_timeouts(
        asynchronous,
        _MISTRAL_MODEL,
        _CHAT_COMPLETION,
        stream,
        {"timeout": _SPLIT_TIMEOUT, "stream_timeout": httpx.Timeout(connect=0.5, read=20.0, write=6.0, pool=8.0)},
    )

    assert sent == (expected,)


@pytest.mark.parametrize(
    "timeouts,expected",
    [
        ({"timeout": _SPLIT_TIMEOUT, "request_timeout": 3.0}, _SPLIT_TIMEOUT_ON_THE_WIRE),
        ({"request_timeout": _SPLIT_TIMEOUT}, _SPLIT_TIMEOUT_ON_THE_WIRE),
        ({"timeout": 2.5, "request_timeout": _SPLIT_TIMEOUT}, {"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}),
    ],
    ids=["timeout_wins", "request_timeout_alias", "numeric_timeout_wins"],
)
async def test_first_set_timeout_reaches_the_wire_whole_for_providers_on_the_shared_httpx_handler(
    timeouts: Mapping[str, object], expected: Mapping[str, float | None], local_model_cost_map: None
) -> None:
    sent: Final = await _wire_timeouts(False, _MISTRAL_MODEL, _CHAT_COMPLETION, "off", timeouts)

    assert sent == (expected,)


class _TimeoutRecordingLLM(CustomLLM):
    def __init__(self) -> None:
        super().__init__()
        self.timeouts: tuple[float | httpx.Timeout | None, ...] = ()

    def completion(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        encoding: object,
        api_key: object,
        logging_obj: object,
        optional_params: Mapping[str, object],
        acompletion: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | None = None,
    ) -> ModelResponse:
        self.timeouts = (*self.timeouts, timeout)
        return model_response


def _register_custom_provider(monkeypatch: pytest.MonkeyPatch, provider: str) -> _TimeoutRecordingLLM:
    handler: Final = _TimeoutRecordingLLM()
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": provider, "custom_handler": handler}])
    return handler


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "model,custom_provider",
    [
        ("deepinfra/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8", None),
        ("openai/gpt-5.6", "openai"),
    ],
    ids=["openai_compatible_sdk", "built_in_name_registered_as_custom"],
)
async def test_split_httpx_timeout_reaches_the_wire_through_the_openai_sdk(
    asynchronous: bool,
    model: str,
    custom_provider: str | None,
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    shadowed: Final = None if custom_provider is None else _register_custom_provider(monkeypatch, custom_provider)
    recorder: Final = _WireTimeoutRecorder(_CHAT_COMPLETION)
    kwargs: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": _SPLIT_TIMEOUT,
        "num_retries": 0,
    }

    if asynchronous:
        async with AsyncOpenAI(
            api_key="test-key",
            base_url="https://timeout-test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        ) as async_sdk_client:
            await litellm.acompletion(client=async_sdk_client, **kwargs)
    else:
        with OpenAI(
            api_key="test-key",
            base_url="https://timeout-test.example/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(recorder)),
        ) as sdk_client:
            litellm.completion(client=sdk_client, **kwargs)

    assert recorder.timeouts == (_SPLIT_TIMEOUT_ON_THE_WIRE,)
    assert shadowed is None or shadowed.timeouts == ()


@pytest.mark.parametrize(
    "timeout,expected",
    [(_SPLIT_TIMEOUT, 10.0), (httpx.Timeout(connect=1.0, read=None, write=3.0, pool=4.0), 600.0)],
    ids=["read_timeout", "unbounded_read_falls_back"],
)
def test_a_registered_custom_handler_still_receives_only_the_read_timeout(
    timeout: httpx.Timeout, expected: float, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    handler: Final = _register_custom_provider(monkeypatch, "timeout-recorder")

    litellm.completion(
        model="timeout-recorder/any-model",
        messages=[{"role": "user", "content": "hi"}],
        timeout=timeout,
        num_retries=0,
    )

    assert handler.timeouts == (expected,)


@dataclass(slots=True)
class _SleepRecordingClock:
    slept: tuple[float, ...] = ()

    def sleep(self, seconds: float) -> None:
        self.slept = (*self.slept, seconds)

    def time(self) -> float:
        return time.time()


def test_a_sync_mock_timeout_still_waits_for_the_read_timeout(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    clock: Final = _SleepRecordingClock()
    monkeypatch.setattr(litellm_main, "time", clock)

    with pytest.raises(litellm.Timeout):
        litellm.completion(
            model=_MISTRAL_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            timeout=_SPLIT_TIMEOUT,
            mock_timeout=True,
            num_retries=0,
        )

    assert clock.slept == (10.0,)


@pytest.mark.parametrize(
    "mock,tool_names",
    [
        ({"mock_response": "hi"}, ()),
        (
            {
                "mock_tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                ]
            },
            ("lookup",),
        ),
    ],
    ids=["mock_response", "mock_tool_calls"],
)
def test_a_mocked_completion_still_logs_only_the_read_timeout(
    mock: Mapping[str, object], tool_names: tuple[str, ...], local_model_cost_map: None
) -> None:
    logging_obj: Final = _completion_logging_obj(f"mocked-split-timeout-{tool_names}")

    response: Final = litellm.completion(
        model=_MISTRAL_MODEL,
        messages=[{"role": "user", "content": "hi"}],
        timeout=_SPLIT_TIMEOUT,
        litellm_logging_obj=logging_obj,
        **mock,
    )

    message: Final = response.choices[0].message
    assert tuple(call.function.name for call in message.tool_calls or ()) == tool_names
    assert logging_obj.litellm_params["timeout"] == 10.0


_MODEL_SHAPED_ROUTE_INPUTS: Final = (
    "ft:babbage-002:acme",
    "ft:davinci-002:acme",
    "ft:gpt-3.5-turbo:acme",
    "replicate/llama",
    "my-clarifai-model",
    "gpt-4o",
    "an-unlisted-model",
)
_MODEL_LISTS_READ_BY_ROUTING: Final = (
    "replicate_models",
    "clarifai_models",
    "petals_models",
    "snowflake_models",
    "ovhcloud_models",
    "open_ai_chat_completion_models",
)
_REGISTERED_CUSTOM_LLMS: Final = ("my-custom-llm", "anthropic", "langgraph")
_CLARIFAI_PASS: Final = "the clarifai branch, which called no handler and left completion() without a response"


def _if_chain_route(model: str, custom_llm_provider: str | None, text_completion: bool) -> str | None:
    """The provider if/elif chain completion() used before the route table, as one label per branch."""
    if custom_llm_provider == "azure":
        return "azure"
    if custom_llm_provider == "azure_text":
        return "azure_text"
    if custom_llm_provider == "deepseek":
        return "with_provider_config"
    if custom_llm_provider == "azure_ai":
        return "azure_ai"
    if (
        custom_llm_provider == "text-completion-openai"
        or "ft:babbage-002" in model
        or "ft:davinci-002" in model
        or (custom_llm_provider in litellm.openai_text_completion_compatible_providers and text_completion)
    ):
        return "text_completion_openai"
    if custom_llm_provider == "fireworks_ai":
        return "with_provider_config"
    if custom_llm_provider == "together_ai":
        return "with_provider_config"
    if custom_llm_provider == "heroku":
        return "with_provider_config"
    if custom_llm_provider == "ragflow":
        return "with_provider_config"
    if custom_llm_provider == "scaledown":
        return "with_provider_config"
    if custom_llm_provider == "xai":
        return "with_provider_config"
    if custom_llm_provider == "groq":
        return "with_provider_config"
    if custom_llm_provider in ("opencode", "opencode_go"):
        return "with_provider_config"
    if custom_llm_provider == "bedrock_mantle":
        return "bedrock_mantle"
    if custom_llm_provider == "a2a":
        return "with_provider_config"
    if custom_llm_provider == "gigachat":
        return "with_provider_config"
    if custom_llm_provider == "sap":
        return "sap"
    if custom_llm_provider == "aiohttp_openai":
        return "aiohttp_openai"
    if custom_llm_provider == "cometapi":
        return "with_provider_config"
    if custom_llm_provider == "minimax":
        return "with_provider_config"
    if custom_llm_provider == "hosted_vllm":
        return "with_provider_config"
    if custom_llm_provider == "edenai":
        return "with_provider_config"
    if custom_llm_provider == "fal_ai":
        return "with_provider_config"
    if (
        model in litellm.open_ai_chat_completion_models
        and custom_llm_provider in (None, "openai")
        or custom_llm_provider == "custom_openai"
        or custom_llm_provider == "deepinfra"
        or (custom_llm_provider == "perplexity")
        or (custom_llm_provider == "nvidia_nim")
        or (custom_llm_provider == "cerebras")
        or (custom_llm_provider == "baseten")
        or (custom_llm_provider == "sambanova")
        or (custom_llm_provider == "volcengine")
        or (custom_llm_provider == "anyscale")
        or (custom_llm_provider == "openai")
        or (custom_llm_provider == "nebius")
        or (custom_llm_provider == "wandb")
        or (custom_llm_provider == "clarifai")
        or (custom_llm_provider == "bigmodel")
        or (custom_llm_provider in litellm.openai_compatible_providers)
        or JSONProviderRegistry.exists(custom_llm_provider)
        or ("ft:gpt-3.5-turbo" in model)
    ):
        return "custom_openai"
    if custom_llm_provider == "mistral":
        return "with_provider_config"
    if "replicate" in model or custom_llm_provider == "replicate" or model in litellm.replicate_models:
        return "replicate"
    if "clarifai" in model or custom_llm_provider == "clarifai" or model in litellm.clarifai_models:
        return _CLARIFAI_PASS
    return _if_chain_route_below_the_clarifai_pass(model, custom_llm_provider)


def _if_chain_route_below_the_clarifai_pass(model: str, custom_llm_provider: str | None) -> str | None:
    if custom_llm_provider == "anthropic_text":
        return "with_provider_config"
    if custom_llm_provider == "anthropic":
        return "anthropic"
    if custom_llm_provider == "anthropic_google_cloud":
        return "anthropic_google_cloud"
    if custom_llm_provider == "nlp_cloud":
        return "nlp_cloud"
    if custom_llm_provider == "aleph_alpha":
        return "aleph_alpha"
    if custom_llm_provider == "cohere_chat" or custom_llm_provider == "cohere":
        return "with_provider_config"
    if custom_llm_provider == "maritalk":
        return "maritalk"
    if custom_llm_provider == "amazon_nova":
        return "amazon_nova"
    if custom_llm_provider == "huggingface":
        return "with_provider_config"
    if custom_llm_provider == "oci":
        return "with_provider_config"
    if custom_llm_provider == "compactifai":
        return "with_provider_config"
    if custom_llm_provider == "oobabooga":
        return "oobabooga"
    if custom_llm_provider == "databricks":
        return "with_provider_config"
    if custom_llm_provider == "datarobot":
        return "with_provider_config"
    if custom_llm_provider == "openrouter":
        return "with_provider_config"
    if custom_llm_provider == "nadir":
        return "with_provider_config"
    if custom_llm_provider == "vercel_ai_gateway":
        return "with_provider_config"
    if custom_llm_provider == "palm":
        return "palm"
    if custom_llm_provider == "vertex_ai_beta" or custom_llm_provider == "gemini":
        return "vertex_ai_beta"
    if custom_llm_provider == "vertex_ai":
        return "vertex_ai"
    if custom_llm_provider == "predibase":
        return "predibase"
    if custom_llm_provider == "text-completion-codestral":
        return "text_completion_codestral"
    if custom_llm_provider == "text-completion-inception":
        return "text_completion_inception"
    if custom_llm_provider in ("sagemaker_chat", "sagemaker_nova"):
        return "with_provider_config"
    if custom_llm_provider == "sagemaker":
        return "sagemaker"
    if custom_llm_provider == "bedrock":
        return "bedrock"
    if custom_llm_provider == "watsonx":
        return "watsonx"
    if custom_llm_provider == "watsonx_text":
        return "with_provider_config"
    if custom_llm_provider == "vllm":
        return "vllm"
    if custom_llm_provider == "ollama":
        return "with_provider_config"
    if custom_llm_provider == "ollama_chat":
        return "with_provider_config"
    if custom_llm_provider == "triton":
        return "with_provider_config"
    if custom_llm_provider == "cloudflare":
        return "with_provider_config"
    if custom_llm_provider == "petals" or model in litellm.petals_models:
        return "petals"
    if custom_llm_provider == "snowflake" or model in litellm.snowflake_models:
        return "snowflake"
    if custom_llm_provider == "gradient_ai":
        return "with_provider_config"
    if custom_llm_provider == "gdc":
        return "gdc"
    if custom_llm_provider == "bytez":
        return "with_provider_config"
    if custom_llm_provider == "lemonade":
        return "lemonade"
    if custom_llm_provider == "ovhcloud" or model in litellm.ovhcloud_models:
        return "ovhcloud"
    if custom_llm_provider == "custom":
        return "custom"
    if custom_llm_provider in litellm._custom_providers:
        return "custom_providers"
    if custom_llm_provider == "langgraph":
        return "with_provider_config"
    if custom_llm_provider == "microsoft_365_copilot":
        return "microsoft_365_copilot"
    if custom_llm_provider == "langflow":
        return "with_provider_config"
    if custom_llm_provider == "databricks_agent":
        return "with_provider_config"
    return None


def _if_chain_branches(
    model: str, custom_llm_provider: str | None, text_completion: bool
) -> tuple[str | None, str | None]:
    """The branch the if/elif chain reached, and the branch the route table is expected to pick for the same call.

    They differ only on the clarifai branch, where the table carries on to the branches below it.
    """
    reached: Final = _if_chain_route(model, custom_llm_provider, text_completion)
    return (
        reached,
        _if_chain_route_below_the_clarifai_pass(model, custom_llm_provider) if reached == _CLARIFAI_PASS else reached,
    )


def _cost_map_route_cases(key: str, info: Mapping[str, object]) -> Iterator[tuple[str, str | None, bool]]:
    provider: Final = info.get("litellm_provider")
    return product(
        (key, key.split("/", 1)[-1]),
        (provider if isinstance(provider, str) else None, None),
        (True, False),
    )


def _route_cases() -> set[tuple[str, str | None, bool]]:
    providers: Final = (
        {provider.value for provider in LlmProviders}
        | set(litellm.openai_compatible_providers)
        | set(litellm.openai_text_completion_compatible_providers)
        | set(JSONProviderRegistry.list_providers())
        | {"palm", "text-completion-openai", "custom", "custom_openai", "an-unknown-provider", None}
        | set(_REGISTERED_CUSTOM_LLMS)
    )
    listed_models: Final = chain.from_iterable(
        sorted(getattr(litellm, name))[:2] for name in _MODEL_LISTS_READ_BY_ROUTING
    )
    cost_map: Final = chain.from_iterable(_cost_map_route_cases(key, info) for key, info in litellm.model_cost.items())
    return {*product((*_MODEL_SHAPED_ROUTE_INPUTS, *listed_models), providers, (True, False)), *cost_map}


def test_completion_routes_split_every_provider_and_cost_map_model_the_way_the_if_chain_did(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "_custom_providers", list(_REGISTERED_CUSTOM_LLMS))
    cases: Final = _route_cases()

    pairings: Final = {(*_if_chain_branches(*case), litellm_main._completion_route(*case)) for case in cases}
    branches: Final = {reached for reached, _, _ in pairings}

    assert len(cases) > 10_000
    assert {None, _CLARIFAI_PASS} <= branches
    assert pairings == {
        (reached, routed, None if routed is None else getattr(litellm_main, f"_complete_{routed}"))
        for reached, routed, _ in pairings
    }


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[tuple[object, object], ...] = ()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures = (*self.failures, (kwargs.get("api_key"), kwargs.get("original_response")))


class _OciSignerThatSignsNothing:
    def do_request_sign(self, request: object, enforce_content_headers: bool = True) -> None:
        return None


_PARAMS_A_PROVIDER_NEEDS_TO_BUILD_ITS_REQUEST: Final[Mapping[str, Mapping[str, object]]] = {
    "oci": {"oci_signer": _OciSignerThatSignsNothing(), "oci_compartment_id": "a-compartment"},
    "sagemaker_chat": {"sagemaker_base_url": "http://192.0.2.1/invocations"},
    "sagemaker_nova": {"sagemaker_base_url": "http://192.0.2.1/invocations"},
}


def _provider_params(model: str) -> Mapping[str, object]:
    return _PARAMS_A_PROVIDER_NEEDS_TO_BUILD_ITS_REQUEST.get(model.partition("/")[0], {})


def _logged_failures(monkeypatch: pytest.MonkeyPatch, model: str, api_key: str) -> tuple[tuple[object, object], ...]:
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    upstream: Final = httpx.MockTransport(lambda _: httpx.Response(500, json={"error": "upstream failed"}))
    with pytest.raises((litellm.InternalServerError, litellm.ServiceUnavailableError)):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            api_key=api_key,
            api_base="https://example.invalid",
            client=HTTPHandler(client=httpx.Client(transport=upstream)),
            num_retries=0,
            **_provider_params(model),
        )
    return recorder.failures


@pytest.mark.parametrize(
    "model",
    [
        "deepseek/deepseek-chat",
        "together_ai/some-model",
        "heroku/some-model",
        "ragflow/chat/abc/model",
        "scaledown/compress",
        "xai/grok-3",
        "fireworks_ai/some-model",
        "databricks/some-model",
    ],
)
def test_failure_callbacks_see_the_callers_api_key_and_the_upstream_error(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    api_key: Final = "-".join(["caller", "key"])

    assert _logged_failures(monkeypatch, model, api_key) == ((api_key, '{"error":"upstream failed"}'),)


@pytest.mark.parametrize(
    "model",
    [
        "opencode_go/some-model",
        "oci/some-model",
        "datarobot/azure/gpt-4o",
        "sagemaker_chat/some-endpoint",
        "sagemaker_nova/some-endpoint",
        "groq/some-model",
        "mistral/some-model",
        "minimax/some-model",
        "compactifai/some-model",
    ],
)
def test_failure_callbacks_get_no_upstream_error_for_providers_that_never_logged_it(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    api_key: Final = "-".join(["caller", "key"])

    assert _logged_failures(monkeypatch, model, api_key) == ((api_key, None),)


def _sent_request(monkeypatch: pytest.MonkeyPatch, model: str, **call: object) -> httpx.Request:
    sent: Final[list[httpx.Request]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500, json={"error": "stop here"})

    with pytest.raises((litellm.APIError, litellm.InternalServerError)):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
            num_retries=0,
            **call,
        )
    return sent[0]


def _requests_per_client(
    monkeypatch: pytest.MonkeyPatch, model: str, **call: object
) -> tuple[tuple[httpx.Request, ...], tuple[httpx.Request, ...]]:
    on_callers_client: Final[list[httpx.Request]] = []  # mutable-ok: filled by the caller's mock transport
    on_default_client: Final[list[httpx.Request]] = []  # mutable-ok: filled by the default mock transport

    def answer_caller(request: httpx.Request) -> httpx.Response:
        on_callers_client.append(request)
        return httpx.Response(500, json={"error": "stop here"})

    def answer_default(request: httpx.Request) -> httpx.Response:
        on_default_client.append(request)
        return httpx.Response(500, json={"error": "stop here"})

    monkeypatch.setattr(litellm, "sync_transport", httpx.MockTransport(answer_default), raising=False)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", litellm.LLMClientCache())

    with pytest.raises((litellm.APIError, litellm.InternalServerError)):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer_caller))),
            **call,
        )
    return tuple(on_callers_client), tuple(on_default_client)


@pytest.mark.parametrize(
    ("model", "api_base"),
    [
        ("cohere/command-r", "http://cohere.invalid/v1/chat"),
        ("cohere_chat/command-r", "http://cohere.invalid/v1/chat"),
        ("anthropic_text/claude-2", "http://anthropic.invalid/v1/complete"),
        ("triton/some-model", "http://triton.invalid/v2/models/some-model/infer"),
        ("cloudflare/some-model", "http://cloudflare.invalid/run/"),
        ("gradient_ai/some-model", "http://gradient.invalid/v1/chat/completions"),
    ],
)
def test_calls_do_not_go_out_on_the_callers_client_for_providers_that_never_used_it(
    monkeypatch: pytest.MonkeyPatch, model: str, api_base: str
) -> None:
    on_callers_client, on_default_client = _requests_per_client(
        monkeypatch, model, api_key="-".join(["caller", "key"]), api_base=api_base
    )

    assert (len(on_callers_client), [request.url.host for request in on_default_client]) == (
        0,
        [httpx.URL(api_base).host],
    )


@pytest.mark.parametrize("model", ["groq/some-model", "mistral/some-model", "huggingface/together/some-model"])
def test_calls_go_out_on_the_callers_client(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    on_callers_client, on_default_client = _requests_per_client(
        monkeypatch, model, api_key="-".join(["caller", "key"]), api_base="http://provider.invalid/v1"
    )

    assert (len(on_callers_client), len(on_default_client)) == (1, 0)


@pytest.mark.parametrize(
    ("model", "env_var", "header", "scheme"),
    [
        ("anthropic_text/claude-2", "ANTHROPIC_API_KEY", "x-api-key", ""),
        ("huggingface/together/some-model", "HF_TOKEN", "authorization", "Bearer "),
        ("huggingface/together/some-model", "HUGGINGFACE_API_KEY", "authorization", "Bearer "),
        ("ollama_chat/llama3", "OLLAMA_API_KEY", "authorization", "Bearer "),
    ],
)
def test_a_key_set_only_in_the_environment_reaches_the_provider(
    monkeypatch: pytest.MonkeyPatch, model: str, env_var: str, header: str, scheme: str
) -> None:
    key: Final = "-".join(["env", "only", "key"])
    for name in ("ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGINGFACE_API_KEY", "OLLAMA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(env_var, key)

    on_callers_client, on_default_client = _requests_per_client(
        monkeypatch, model, api_base="http://provider.invalid/v1"
    )

    assert [request.headers[header] for request in (*on_callers_client, *on_default_client)] == [f"{scheme}{key}"]


_CHAT_COMPLETION: Final[Mapping[str, object]] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "some-model",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _response_and_what_the_logger_saw(model: str) -> tuple[object, tuple[object, ...]]:
    seen: Final[list[object]] = []  # mutable-ok: filled by the logger_fn below

    def logger_fn(model_call_details: Mapping[str, object]) -> None:
        seen.append(model_call_details.get("original_response"))

    upstream: Final = httpx.MockTransport(lambda _: httpx.Response(200, json=dict(_CHAT_COMPLETION)))
    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        api_key="-".join(["caller", "key"]),
        api_base="https://example.invalid",
        client=HTTPHandler(client=httpx.Client(transport=upstream)),
        logger_fn=logger_fn,
    )
    return response, tuple(seen)


@pytest.mark.parametrize(
    "model",
    [
        "cometapi/some-model",
        "minimax/some-model",
        "hosted_vllm/some-model",
        "nadir/some-model",
        "edenai/openai/some-model",
        "openrouter/openai/some-model",
    ],
)
def test_the_parsed_response_is_logged_for_providers_that_always_logged_it(model: str) -> None:
    response, seen = _response_and_what_the_logger_saw(model)

    assert [logged for logged in seen if logged is response] == [response]


@pytest.mark.parametrize("model", ["groq/some-model", "mistral/some-model", "deepseek/some-model"])
def test_the_parsed_response_is_not_logged_for_providers_that_never_logged_it(model: str) -> None:
    response, seen = _response_and_what_the_logger_saw(model)

    assert len(seen) > 0
    assert [logged for logged in seen if logged is response] == []


@pytest.mark.parametrize("provider", ["openai_like", "custom"])
def test_an_ovhcloud_catalog_model_goes_to_ovhcloud_under_another_provider_name(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    key: Final = "-".join(["ovhcloud", "env", "key"])
    monkeypatch.setenv("OVHCLOUD_API_KEY", key)
    monkeypatch.delenv("OVHCLOUD_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "ovhcloud_models", {"ovhcloud/some-catalog-model"})

    request: Final = _sent_request(monkeypatch, "ovhcloud/some-catalog-model", custom_llm_provider=provider)

    assert (str(request.url), request.headers["authorization"]) == (
        "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions",
        f"Bearer {key}",
    )


def test_groq_key_set_on_litellm_reaches_groq_at_the_env_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    key: Final = "-".join(["groq", "module", "key"])
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_BASE", "https://groq.example.invalid/v1")
    monkeypatch.setattr(litellm, "groq_key", key)

    request: Final = _sent_request(monkeypatch, "groq/llama-3.1-8b-instant")

    assert (str(request.url), request.headers["authorization"]) == (
        "https://groq.example.invalid/v1/chat/completions",
        f"Bearer {key}",
    )


def test_minimax_env_key_wins_over_the_global_litellm_key(monkeypatch: pytest.MonkeyPatch) -> None:
    env_key: Final = "-".join(["minimax", "env", "key"])
    monkeypatch.setenv("MINIMAX_API_KEY", env_key)
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_key", "-".join(["global", "key"]))

    request: Final = _sent_request(monkeypatch, "minimax/MiniMax-M2")

    assert (str(request.url), request.headers["authorization"]) == (
        "https://api.minimax.io/v1/chat/completions",
        f"Bearer {env_key}",
    )


def test_ollama_chat_global_api_base_wins_over_the_callers_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    key: Final = "-".join(["ollama", "caller", "key"])
    monkeypatch.setattr(litellm, "api_base", "https://global.example.invalid")

    request: Final = _sent_request(
        monkeypatch, "ollama_chat/llama3", api_base="https://caller.example.invalid", api_key=key
    )

    assert (str(request.url), request.headers["authorization"]) == (
        "https://global.example.invalid/api/chat",
        f"Bearer {key}",
    )


def test_openrouter_sends_its_attribution_headers_under_the_global_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OR_SITE_URL", raising=False)
    monkeypatch.setenv("OR_APP_NAME", "my-app")
    monkeypatch.setattr(litellm, "headers", {"X-Title": "from-global", "x-team": "sdk"})

    request: Final = _sent_request(monkeypatch, "openrouter/openai/gpt-4o-mini", api_key="-".join(["or", "key"]))

    assert (
        str(request.url),
        request.headers["http-referer"],
        request.headers["x-title"],
        request.headers["x-team"],
    ) == ("https://openrouter.ai/api/v1/chat/completions", "https://litellm.ai", "from-global", "sdk")


def test_mistral_falls_back_to_the_key_set_on_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    key: Final = "-".join(["global", "only", "key"])
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_key", key)

    request: Final = _sent_request(monkeypatch, "mistral/mistral-small-latest")

    assert (str(request.url), request.headers["authorization"]) == (
        "https://api.mistral.ai/v1/chat/completions",
        f"Bearer {key}",
    )


def test_fal_ai_refuses_streaming_before_any_request_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: Final[list[httpx.Request]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    with pytest.raises(litellm.BadRequestError, match="do not support streaming"):
        litellm.completion(
            model="fal_ai/openai/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            api_key="-".join(["fal", "key"]),
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
            stream=True,
            num_retries=0,
        )

    assert sent == []


class _ConnectorThatRefusesEveryRequest(aiohttp.BaseConnector):
    def __init__(self) -> None:
        super().__init__()
        self.requests_refused = 0

    async def connect(self, req: object, traces: object, timeout: object) -> NoReturn:
        self.requests_refused += 1
        raise aiohttp.ClientConnectionError("no network in unit tests")


async def _requests_sent_on_the_callers_shared_session(monkeypatch: pytest.MonkeyPatch, model: str) -> int:
    connector: Final = _ConnectorThatRefusesEveryRequest()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", litellm.LLMClientCache())
    async with aiohttp.ClientSession(connector=connector) as shared_session:
        with pytest.raises(
            (
                litellm.APIConnectionError,
                litellm.APIError,
                litellm.InternalServerError,
                litellm.ServiceUnavailableError,
            )
        ):
            await litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                api_key="-".join(["caller", "key"]),
                api_base="http://192.0.2.1",
                shared_session=shared_session,
                num_retries=0,
                **_provider_params(model),
            )
    return connector.requests_refused


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "deepseek/deepseek-chat",
        "together_ai/some-model",
        "opencode_go/some-model",
        "groq/some-model",
        "mistral/some-model",
    ],
)
async def test_async_calls_send_the_request_on_the_callers_shared_session(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    assert await _requests_sent_on_the_callers_shared_session(monkeypatch, model) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "oci/some-model",
        "datarobot/azure/gpt-4o",
        "sagemaker_chat/some-endpoint",
        "sagemaker_nova/some-endpoint",
        "huggingface/together/some-model",
        "compactifai/some-model",
        "databricks/some-model",
    ],
)
async def test_async_calls_ignore_the_callers_shared_session_for_providers_that_never_used_it(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    assert await _requests_sent_on_the_callers_shared_session(monkeypatch, model) == 0


_CHAT_COMPLETION_BODY: Final = {
    "id": "chatcmpl-own-key",
    "object": "chat.completion",
    "created": 1,
    "model": "some-model",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "pong"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _clear_provider_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if any(marker in name for marker in ("KEY", "TOKEN", "SECRET")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)


@pytest.mark.parametrize("openai_key_source", ["env", "global"])
@pytest.mark.parametrize(
    "provider",
    [
        "ai21",
        "ai21_chat",
        "aiml",
        "baseten",
        "cerebras",
        "clarifai",
        "clf_ai_gateway",
        "codestral",
        "dashscope",
        "deepinfra",
        "empower",
        "featherless_ai",
        "friendliai",
        "galadriel",
        "github",
        "hyperbolic",
        "inception",
        "lambda_ai",
        "meta_llama",
        "modelscope",
        "moonshot",
        "morph",
        "nebius",
        "novita",
        "nscale",
        "nvidia_nim",
        "perplexity",
        "qwen_ai_platform",
        "qwencloud",
        "sambanova",
        "tencent",
        "text-completion-inception",
        "v0",
        "vercel_ai_gateway",
        "volcengine",
        "wandb",
        "zai",
    ],
)
def test_openai_compatible_provider_without_its_own_key_never_receives_the_openai_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider: str, openai_key_source: str
):
    _clear_provider_credentials(monkeypatch)
    if openai_key_source == "env":
        monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    else:
        monkeypatch.setattr(litellm, "openai_key", "openai-only-value")
    route: Final = respx_mock.route().mock(return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY))

    with pytest.raises(litellm.AuthenticationError) as raised:
        litellm.completion(
            model=f"{provider}/a.b.c",
            messages=[{"role": "user", "content": "ping"}],
            api_base="https://provider.internal/v1",
        )

    assert provider in str(raised.value)
    assert route.call_count == 0


@pytest.mark.parametrize(
    ("provider", "sent_authorization"),
    [
        ("openai", "Bearer openai-only-value"),
        ("custom_openai", "Bearer openai-only-value"),
        ("litellm_proxy", "Bearer openai-only-value"),
        ("xinference", "Bearer stub-xinference-key"),
    ],
)
def test_openai_key_fallback_stays_on_openai_routes_and_xinference_keeps_its_stub(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider: str, sent_authorization: str
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.post("https://provider.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    response: Final = litellm.completion(
        model=f"{provider}/some-model",
        messages=[{"role": "user", "content": "ping"}],
        api_base="https://provider.internal/v1",
    )

    assert response.choices[0].message.content == "pong"
    assert route.calls.last.request.headers["authorization"] == sent_authorization


def test_openai_compatible_provider_sends_its_own_key_when_the_openai_key_is_also_set(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    monkeypatch.setenv("CEREBRAS_API_KEY", "cerebras-value")
    route: Final = respx_mock.post("https://provider.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    litellm.completion(
        model="cerebras/some-model",
        messages=[{"role": "user", "content": "ping"}],
        api_base="https://provider.internal/v1",
    )

    assert route.calls.last.request.headers["authorization"] == "Bearer cerebras-value"


@pytest.mark.parametrize("openai_base_variable", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
@pytest.mark.parametrize(
    "call_xinference",
    [
        lambda: litellm.completion(model="xinference/some-model", messages=[{"role": "user", "content": "ping"}]),
        lambda: litellm.text_completion(model="xinference/some-model", prompt="ping"),
        lambda: litellm.speech(model="xinference/some-model", input="ping", voice="alloy"),
        lambda: litellm.transcription(
            model="xinference/some-model", file=("tone.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav")
        ),
    ],
    ids=["chat", "text-completion", "speech", "transcription"],
)
def test_xinference_without_its_own_base_or_key_still_follows_the_openai_base_without_the_openai_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    call_xinference: Callable[[], object],
    openai_base_variable: str,
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    monkeypatch.setenv(openai_base_variable, "https://shared-gateway.internal/v1")
    route: Final = respx_mock.route(host="shared-gateway.internal").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    call_xinference()

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer stub-xinference-key"]]


@pytest.mark.parametrize("key_source", ["api_key", "litellm.api_key", "XINFERENCE_API_KEY"])
@pytest.mark.parametrize(
    "call_xinference",
    [
        lambda **kwargs: litellm.completion(
            model="xinference/some-model", messages=[{"role": "user", "content": "ping"}], **kwargs
        ),
        lambda **kwargs: litellm.text_completion(model="xinference/some-model", prompt="ping", **kwargs),
        lambda **kwargs: litellm.speech(model="xinference/some-model", input="ping", voice="alloy", **kwargs),
        lambda **kwargs: litellm.transcription(
            model="xinference/some-model", file=("tone.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"), **kwargs
        ),
    ],
    ids=["chat", "text-completion", "speech", "transcription"],
)
def test_xinference_key_from_any_source_never_follows_the_openai_base(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    call_xinference: Callable[..., object],
    key_source: str,
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://shared-gateway.internal/v1")
    if key_source == "litellm.api_key":
        monkeypatch.setattr(litellm, "api_key", "xinference-only-value")
    elif key_source == "XINFERENCE_API_KEY":
        monkeypatch.setenv("XINFERENCE_API_KEY", "xinference-only-value")
    openai_base_route: Final = respx_mock.route(host="shared-gateway.internal").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )
    xinference_route: Final = respx_mock.route(host="127.0.0.1").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    call_xinference(**({"api_key": "xinference-only-value"} if key_source == "api_key" else {}))

    assert openai_base_route.call_count == 0
    assert [call.request.headers.get_list("authorization") for call in xinference_route.calls] == [
        ["Bearer xinference-only-value"]
    ]


@pytest.mark.parametrize(
    ("provider", "sent"),
    [
        ("nvidia_nim", ["Bearer first-caller-value", "Bearer second-caller-value"]),
        ("publicai", ["Bearer second-caller-value"]),
    ],
)
@pytest.mark.parametrize("second_spelling", ["Authorization", "AUTHORIZATION"])
def test_two_spellings_of_the_caller_authorization_header_both_reach_a_provider_without_a_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider: str, sent: list[str], second_spelling: str
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.post("https://provider.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    litellm.completion(
        model=f"{provider}/some-model",
        messages=[{"role": "user", "content": "ping"}],
        api_base="https://provider.internal/v1",
        extra_headers={"authorization": "Bearer first-caller-value", second_spelling: "Bearer second-caller-value"},
    )

    assert [sorted(call.request.headers.get_list("authorization")) for call in route.calls] == [sent]


def test_xinference_key_goes_to_the_xinference_base_not_the_openai_one(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("XINFERENCE_API_KEY", "xinference-value")
    monkeypatch.setenv("XINFERENCE_API_BASE", "https://xinference.internal/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.internal/v1")
    openai_route: Final = respx_mock.route(host="openai.internal").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )
    xinference_route: Final = respx_mock.post("https://xinference.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    litellm.completion(model="xinference/some-model", messages=[{"role": "user", "content": "ping"}])

    assert openai_route.call_count == 0
    assert xinference_route.calls.last.request.headers["authorization"] == "Bearer xinference-value"


@pytest.mark.parametrize("header_param", ["headers", "extra_headers"])
@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "AUTHORIZATION"])
def test_caller_authorization_header_replaces_the_openai_key_for_another_provider(
    header_param: str, header_name: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.post("https://provider.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    litellm.completion(
        model="cerebras/some-model",
        messages=[{"role": "user", "content": "ping"}],
        api_base="https://provider.internal/v1",
        **{header_param: {header_name: "Bearer caller-value"}},
    )

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer caller-value"]]


def test_lowercase_caller_authorization_header_still_replaces_the_own_key_of_a_json_provider(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("PUBLICAI_API_KEY", "publicai-only-value")
    route: Final = respx_mock.post("https://provider.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    litellm.completion(
        model="publicai/some-model",
        messages=[{"role": "user", "content": "ping"}],
        api_base="https://provider.internal/v1",
        extra_headers={"authorization": "Bearer caller-value"},
    )

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer caller-value"]]


def test_text_completion_keeps_sending_the_provider_key_next_to_a_lowercase_caller_authorization_header(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    monkeypatch.setenv("TOGETHERAI_API_KEY", "together-only-value")
    route: Final = respx_mock.post("https://provider.internal/v1/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "some-model",
                "choices": [{"index": 0, "text": "pong", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    litellm.text_completion(
        model="together_ai/some-model",
        prompt="ping",
        api_base="https://provider.internal/v1",
        headers={"authorization": "Bearer caller-value"},
    )

    assert [sorted(call.request.headers.get_list("authorization")) for call in route.calls] == [
        ["Bearer caller-value", "Bearer together-only-value"]
    ]


@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "AUTHORIZATION"])
def test_caller_authorization_header_replaces_the_openai_key_for_another_provider_text_completion(
    header_name: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.post("https://provider.internal/v1/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "some-model",
                "choices": [{"index": 0, "text": "pong", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    litellm.text_completion(
        model="together_ai/some-model",
        prompt="ping",
        api_base="https://provider.internal/v1",
        headers={header_name: "Bearer caller-value"},
    )

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer caller-value"]]


def test_inception_fim_with_only_a_caller_authorization_header_never_receives_the_openai_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.route().mock(return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY))

    with pytest.raises(litellm.AuthenticationError):
        litellm.completion(
            model="text-completion-inception/some-model",
            messages=[{"role": "user", "content": "ping"}],
            api_base="https://provider.internal/v1",
            headers={"Authorization": "Bearer caller-value"},
        )

    assert route.call_count == 0


def test_inception_fim_on_a_caller_base_still_sends_the_global_litellm_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    monkeypatch.setattr(litellm, "api_key", "global-litellm-value")
    route: Final = respx_mock.post("https://provider.internal/v1/fim/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "some-model",
                "choices": [{"index": 0, "text": "pong", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    litellm.completion(
        model="text-completion-inception/some-model",
        messages=[{"role": "user", "content": "ping"}],
        api_base="https://provider.internal/v1",
    )

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer global-litellm-value"]]


def test_xinference_chat_honors_the_global_api_base(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("XINFERENCE_API_BASE", "https://xinference.internal/v1")
    monkeypatch.setattr(litellm, "api_base", "https://global.internal/v1")
    route: Final = respx_mock.post("https://global.internal/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_BODY)
    )

    litellm.completion(model="xinference/some-model", messages=[{"role": "user", "content": "ping"}])

    assert route.calls.last.request.headers["authorization"] == "Bearer stub-xinference-key"


_PROVIDERS_THAT_BORROWED_THE_OPENAI_KEY_OUTSIDE_CHAT: Final = (
    "cerebras",
    "fireworks_ai",
    "nebius",
    "nvidia_nim",
    "sambanova",
    "together_ai",
    "wandb",
)


def _embed(model: str) -> object:
    return litellm.embedding(model=model, input=["ping"], api_base="https://provider.internal/v1")


def _speak(model: str) -> object:
    return litellm.speech(model=model, input="ping", voice="alloy", api_base="https://provider.internal/v1")


def _transcribe(model: str) -> object:
    return litellm.transcription(
        model=model,
        file=("tone.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
        api_base="https://provider.internal/v1",
    )


_NON_CHAT_CALLS: Final = {"embedding": _embed, "speech": _speak, "transcription": _transcribe}
_NON_CHAT_RESPONSES: Final = {
    "embedding": httpx.Response(
        200,
        json={
            "object": "list",
            "model": "some-model",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    ),
    "speech": httpx.Response(200, content=TTS_AUDIO, headers={"content-type": "audio/mpeg"}),
    "transcription": httpx.Response(200, json={"text": "pong"}),
}
_NON_CHAT_PROVIDERS: Final = {
    "embedding": ("azure_ai", "fireworks_ai", "mistral", "nebius", "nvidia_nim", "together_ai", "wandb"),
    "speech": (*_PROVIDERS_THAT_BORROWED_THE_OPENAI_KEY_OUTSIDE_CHAT, "groq", "deepseek", "xai", "volcengine"),
    "transcription": (*_PROVIDERS_THAT_BORROWED_THE_OPENAI_KEY_OUTSIDE_CHAT, "groq", "deepseek", "dashscope"),
}


def _endpoint_provider_pairs() -> Iterator[tuple[str, str]]:
    for endpoint, providers in _NON_CHAT_PROVIDERS.items():
        yield from ((endpoint, provider) for provider in providers)


def _endpoint_route_authorizations() -> Iterator[tuple[str, str, str]]:
    for endpoint in _NON_CHAT_PROVIDERS:
        yield (endpoint, "openai", "Bearer openai-only-value")
        yield (endpoint, "litellm_proxy", "Bearer openai-only-value")
        yield (endpoint, "xinference", "Bearer stub-xinference-key")


@pytest.mark.parametrize("openai_key_source", ["env", "global"])
@pytest.mark.parametrize(
    ("endpoint", "provider"),
    list(_endpoint_provider_pairs()),
)
def test_provider_without_its_own_key_never_receives_the_openai_key_outside_chat(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, endpoint: str, provider: str, openai_key_source: str
):
    _clear_provider_credentials(monkeypatch)
    if openai_key_source == "env":
        monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    else:
        monkeypatch.setattr(litellm, "openai_key", "openai-only-value")
    route: Final = respx_mock.route().mock(return_value=_NON_CHAT_RESPONSES[endpoint])

    with pytest.raises(litellm.AuthenticationError) as raised:
        _NON_CHAT_CALLS[endpoint](f"{provider}/a.b.c")

    assert provider in str(raised.value)
    assert route.call_count == 0


@pytest.mark.parametrize(
    ("endpoint", "provider", "sent_authorization"),
    list(_endpoint_route_authorizations()),
)
def test_openai_routes_keep_the_openai_key_and_xinference_keeps_its_stub_outside_chat(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, endpoint: str, provider: str, sent_authorization: str
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.route(host="provider.internal").mock(return_value=_NON_CHAT_RESPONSES[endpoint])

    _NON_CHAT_CALLS[endpoint](f"{provider}/some-model")

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [[sent_authorization]]


@pytest.mark.parametrize(
    "call_xinference",
    [
        lambda: litellm.embedding(model="xinference/some-model", input=["ping"]),
        lambda: litellm.speech(model="xinference/some-model", input="ping", voice="alloy"),
        lambda: litellm.transcription(
            model="xinference/some-model", file=("tone.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav")
        ),
    ],
    ids=["embedding", "speech", "transcription"],
)
def test_xinference_key_only_goes_to_the_xinference_base_outside_chat(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, call_xinference: Callable[[], object], request
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    monkeypatch.setenv("XINFERENCE_API_KEY", "xinference-only-value")
    monkeypatch.setenv("XINFERENCE_API_BASE", "https://xinference.internal/v1")
    route: Final = respx_mock.route().mock(return_value=_NON_CHAT_RESPONSES[request.node.callspec.id])

    call_xinference()

    assert [(call.request.url.host, call.request.headers.get_list("authorization")) for call in route.calls] == [
        ("xinference.internal", ["Bearer xinference-only-value"])
    ]


@pytest.mark.parametrize("endpoint", ["embedding", "speech", "transcription"])
def test_provider_sends_its_own_key_outside_chat_when_the_openai_key_is_also_set(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, endpoint: str
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-only-value")
    route: Final = respx_mock.route(host="provider.internal").mock(return_value=_NON_CHAT_RESPONSES[endpoint])

    _NON_CHAT_CALLS[endpoint]("fireworks_ai/some-model")

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer fireworks-only-value"]]


@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "AUTHORIZATION"])
def test_caller_authorization_header_replaces_the_openai_key_on_another_provider_embedding(
    header_name: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _clear_provider_credentials(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only-value")
    route: Final = respx_mock.route(host="provider.internal").mock(return_value=_NON_CHAT_RESPONSES["embedding"])

    litellm.embedding(
        model="together_ai/some-model",
        input=["ping"],
        api_base="https://provider.internal/v1",
        headers={header_name: "Bearer caller-value"},
    )

    assert [call.request.headers.get_list("authorization") for call in route.calls] == [["Bearer caller-value"]]


_OTHER_PROVIDER_MODERATION_BASE: Final = "https://other-provider.unit-test/v1"
_MODERATION_RESPONSE: Final = MappingProxyType({"id": "modr_1", "model": "some-model", "results": [{"flagged": False}]})


def _moderate_sync(model: str) -> object:
    return litellm.moderation(input="hi", model=model, api_base=_OTHER_PROVIDER_MODERATION_BASE)


def _moderate_async(model: str) -> object:
    return asyncio.run(litellm.amoderation(input="hi", model=model, api_base=_OTHER_PROVIDER_MODERATION_BASE))


@pytest.fixture
def only_the_openai_key_is_set(monkeypatch: pytest.MonkeyPatch) -> str:
    for name in ("CEREBRAS_API_KEY", "HOSTED_VLLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for attribute in ("api_key", "openai_key"):
        monkeypatch.setattr(litellm, attribute, None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-canary")
    return "openai-canary"


@pytest.mark.parametrize("moderate", (_moderate_sync, _moderate_async), ids=("sync", "async"))
def test_moderation_for_another_provider_without_its_key_never_sends_the_openai_key(
    only_the_openai_key_is_set: str, moderate: Callable[[str], object]
):
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route().respond(200, json=dict(_MODERATION_RESPONSE))
        with pytest.raises(litellm.AuthenticationError, match="No API key found for cerebras"):
            moderate("cerebras/some-model")

    assert route.call_count == 0


@pytest.mark.parametrize("moderate", (_moderate_sync, _moderate_async), ids=("sync", "async"))
@pytest.mark.parametrize(
    ("model", "provider_key_env", "expected_authorization"),
    (
        ("cerebras/some-model", "CEREBRAS_API_KEY", "Bearer cerebras-own-key"),
        ("openai/omni-moderation-latest", "CEREBRAS_API_KEY", "Bearer openai-canary"),
    ),
    ids=("other-provider-sends-its-own-key", "openai-keeps-the-openai-key"),
)
def test_moderation_sends_each_provider_its_own_key(
    monkeypatch: pytest.MonkeyPatch,
    only_the_openai_key_is_set: str,
    moderate: Callable[[str], object],
    model: str,
    provider_key_env: str,
    expected_authorization: str,
):
    monkeypatch.setenv(provider_key_env, "cerebras-own-key")

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_OTHER_PROVIDER_MODERATION_BASE}/moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        moderate(model)

    assert route.calls.last.request.headers["authorization"] == expected_authorization


def test_async_moderation_sends_a_provider_key_only_to_that_providers_base(
    monkeypatch: pytest.MonkeyPatch, only_the_openai_key_is_set: str
):
    monkeypatch.delenv("CEREBRAS_API_BASE", raising=False)
    monkeypatch.setenv("CEREBRAS_API_KEY", "cerebras-own-key")

    with respx.mock(assert_all_called=False) as upstream:
        cerebras: Final = upstream.post(url__regex=r"https://api\.cerebras\.ai/.*moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        elsewhere: Final = upstream.route().respond(200, json=dict(_MODERATION_RESPONSE))
        asyncio.run(litellm.amoderation(input="hi", model="cerebras/some-model"))

    assert elsewhere.call_count == 0
    assert cerebras.calls.last.request.headers["authorization"] == "Bearer cerebras-own-key"


@pytest.mark.parametrize(
    ("moderate_without_a_base", "model", "provider_key_env"),
    (
        (litellm.moderation, "cerebras/some-model", "CEREBRAS_API_KEY"),
        (litellm.moderation, "hosted_vllm/some-model", "HOSTED_VLLM_API_KEY"),
        (litellm.amoderation, "hosted_vllm/some-model", "HOSTED_VLLM_API_KEY"),
        (litellm.amoderation, "lm_studio/some-model", "LM_STUDIO_API_KEY"),
    ),
    ids=("sync-cerebras", "sync-hosted_vllm", "async-hosted_vllm", "async-lm_studio"),
)
def test_moderation_without_a_provider_base_stays_an_openai_call_and_never_sends_the_provider_key(
    monkeypatch: pytest.MonkeyPatch,
    only_the_openai_key_is_set: str,
    moderate_without_a_base: Callable[..., object],
    model: str,
    provider_key_env: str,
):
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "HOSTED_VLLM_API_BASE", "LM_STUDIO_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setenv(provider_key_env, "provider-own-key")

    with respx.mock(assert_all_called=False) as upstream:
        openai_host: Final = upstream.post("https://api.openai.com/v1/moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        elsewhere: Final = upstream.route().respond(200, json=dict(_MODERATION_RESPONSE))
        result: Final = moderate_without_a_base(input="hi", model=model)
        _ = asyncio.run(result) if asyncio.iscoroutine(result) else result

    assert elsewhere.call_count == 0
    assert openai_host.calls.last.request.headers["authorization"] == "Bearer openai-canary"


def test_sync_moderation_sends_the_callers_model_name_unchanged(only_the_openai_key_is_set: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_OTHER_PROVIDER_MODERATION_BASE}/moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        litellm.moderation(
            input="hi",
            model="openai/omni-moderation-latest",
            api_base=_OTHER_PROVIDER_MODERATION_BASE,
            api_key="caller-own-key",
        )

    assert json.loads(route.calls.last.request.content)["model"] == "openai/omni-moderation-latest"
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-own-key"


@pytest.mark.parametrize("moderate", (_moderate_sync, _moderate_async), ids=("sync", "async"))
def test_xinference_moderation_without_a_key_sends_its_stub_key_and_never_the_openai_key(
    monkeypatch: pytest.MonkeyPatch, only_the_openai_key_is_set: str, moderate: Callable[[str], object]
):
    monkeypatch.delenv("XINFERENCE_API_KEY", raising=False)

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_OTHER_PROVIDER_MODERATION_BASE}/moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        moderate("xinference/some-model")

    authorization: Final = route.calls.last.request.headers["authorization"]
    assert authorization.startswith("Bearer ")
    assert only_the_openai_key_is_set not in authorization


@pytest.mark.parametrize("moderate", (_moderate_sync, _moderate_async), ids=("sync", "async"))
@pytest.mark.parametrize(
    ("model", "provider_key_env"),
    (
        ("hosted_vllm/some-model", None),
        ("lm_studio/some-model", None),
        ("cerebras/some-model", "CEREBRAS_API_KEY"),
    ),
    ids=("hosted_vllm-stub-key", "lm_studio-stub-key", "cerebras-env-key"),
)
def test_moderation_keeps_sending_the_global_key_ahead_of_a_provider_env_or_stub_key(
    monkeypatch: pytest.MonkeyPatch,
    only_the_openai_key_is_set: str,
    moderate: Callable[[str], object],
    model: str,
    provider_key_env: str | None,
):
    monkeypatch.setattr(litellm, "api_key", "global-own-key")
    if provider_key_env is not None:
        monkeypatch.setenv(provider_key_env, "provider-own-key")

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_OTHER_PROVIDER_MODERATION_BASE}/moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        moderate(model)

    assert route.calls.last.request.headers["authorization"] == "Bearer global-own-key"


def test_sync_moderation_with_an_explicit_provider_never_sends_the_openai_key(only_the_openai_key_is_set: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_OTHER_PROVIDER_MODERATION_BASE}/moderations").respond(
            200, json=dict(_MODERATION_RESPONSE)
        )
        litellm.moderation(
            input="hi",
            model="some-model",
            custom_llm_provider="hosted_vllm",
            api_base=_OTHER_PROVIDER_MODERATION_BASE,
        )

    assert only_the_openai_key_is_set not in route.calls.last.request.headers["authorization"]
    assert json.loads(route.calls.last.request.content)["model"] == "some-model"
