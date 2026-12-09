import json
from typing import Final
from unittest.mock import patch

import httpx
import pytest

import litellm
from litellm.constants import DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET
from litellm.litellm_core_utils.reasoning_effort_capability import provider_reads_thinking
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.sglang.chat.transformation import SGLangChatConfig
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

_CHAT_RESPONSE: Final = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1,
    "model": "test",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


@pytest.mark.parametrize(
    "input_api_base, input_api_key, env, expected",
    [
        ("http://user.test/v1", "user-key", {}, ("http://user.test/v1", "user-key")),
        (
            "http://user.test/v1",
            "user-key",
            {"SGLANG_API_BASE": "http://env.test/v1", "SGLANG_API_KEY": "env-key"},
            ("http://user.test/v1", "user-key"),
        ),
        (
            None,
            None,
            {"SGLANG_API_BASE": "http://env.test/v1", "SGLANG_API_KEY": "env-key"},
            ("http://env.test/v1", "env-key"),
        ),
        (None, None, {"SGLANG_API_BASE": "http://env.test/v1"}, ("http://env.test/v1", "fake-api-key")),
        (None, None, {}, (None, "fake-api-key")),
        (
            None,
            None,
            {"HOSTED_VLLM_API_BASE": "http://vllm.test/v1", "HOSTED_VLLM_API_KEY": "vllm-key"},
            (None, "fake-api-key"),
        ),
    ],
)
def test_sglang_resolves_api_base_and_key_from_its_own_env_vars(
    input_api_base: str | None,
    input_api_key: str | None,
    env: dict[str, str],
    expected: tuple[str | None, str],
) -> None:
    with patch.dict("os.environ", env, clear=True):
        assert SGLangChatConfig().get_openai_compatible_provider_info(input_api_base, input_api_key) == expected


def test_get_llm_provider_routes_the_sglang_prefix_to_the_sglang_provider() -> None:
    with patch.dict("os.environ", {"SGLANG_API_BASE": "http://env.test/v1"}, clear=True):
        model, custom_llm_provider, dynamic_api_key, api_base = litellm.get_llm_provider(
            model="sglang/meta-llama/Llama-3.1-8B-Instruct"
        )
    assert custom_llm_provider == "sglang"
    assert model == "meta-llama/Llama-3.1-8B-Instruct"
    assert dynamic_api_key == "fake-api-key"
    assert api_base == "http://env.test/v1"


def test_sglang_is_registered_as_a_chat_provider() -> None:
    assert "sglang" in litellm.provider_list
    assert "sglang" in litellm.openai_compatible_providers
    config: Final = ProviderConfigManager.get_provider_chat_config(model="test", provider=LlmProviders.SGLANG)
    assert isinstance(config, SGLangChatConfig)


def test_sglang_supports_the_reasoning_params_its_server_accepts() -> None:
    params: Final = litellm.get_supported_openai_params(model="test", custom_llm_provider="sglang")
    assert params is not None
    assert {"reasoning_effort", "thinking", "tools", "response_format", "stream"} <= set(params)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_sglang_completion_posts_to_the_chat_completions_route_of_the_env_api_base(
    asynchronous: bool,
) -> None:
    sent_requests: Final[list[httpx.Request]] = []
    messages: Final = [{"role": "user", "content": "Say OK"}]

    def respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200, json=_CHAT_RESPONSE)

    with patch.dict("os.environ", {"SGLANG_API_BASE": "http://sglang.test/v1"}, clear=True):
        if asynchronous:
            async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
            try:
                response = await litellm.acompletion(
                    model="sglang/test", messages=messages, client=async_client, temperature=0.2
                )
            finally:
                await async_client.close()
        else:
            with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
                response = litellm.completion(
                    model="sglang/test", messages=messages, client=HTTPHandler(client=sync_client), temperature=0.2
                )

    assert len(sent_requests) == 1
    assert str(sent_requests[0].url) == "http://sglang.test/v1/chat/completions"
    assert sent_requests[0].headers["authorization"] == "Bearer fake-api-key"
    assert json.loads(sent_requests[0].content) == {"model": "test", "messages": messages, "temperature": 0.2}
    assert response.choices[0].message.content == "OK"
    assert response.usage.total_tokens == 4


def test_sglang_completion_sends_the_caller_api_key_and_extra_sampling_params() -> None:
    sent_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200, json=_CHAT_RESPONSE)

    with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
        litellm.completion(
            model="sglang/test",
            api_base="http://sglang.test/v1",
            api_key="server-key",
            messages=[{"role": "user", "content": "Say OK"}],
            client=HTTPHandler(client=sync_client),
            top_k=20,
            regex="OK",
        )

    assert sent_requests[0].headers["authorization"] == "Bearer server-key"
    body: Final = json.loads(sent_requests[0].content)
    assert body["top_k"] == 20
    assert body["regex"] == "OK"


def test_sglang_stream_yields_content_and_reasoning_content() -> None:
    chunks: Final = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "think"}}]},
        {"choices": [{"index": 0, "delta": {"content": "OK"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    sse_body: Final = (
        "".join(
            f"data: {json.dumps({'id': 'chatcmpl-test', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'test', **chunk})}\n\n"
            for chunk in chunks
        )
        + "data: [DONE]\n\n"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
        stream: Final = litellm.completion(
            model="sglang/test",
            api_base="http://sglang.test/v1",
            messages=[{"role": "user", "content": "Say OK"}],
            client=HTTPHandler(client=sync_client),
            stream=True,
        )
        deltas: Final = [chunk.choices[0].delta for chunk in stream]

    assert "".join(delta.content or "" for delta in deltas) == "OK"
    assert "".join(getattr(delta, "reasoning_content", None) or "" for delta in deltas) == "think"


def test_sglang_sends_anthropic_style_thinking_as_reasoning_effort() -> None:
    sent_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200, json=_CHAT_RESPONSE)

    with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
        litellm.completion(
            model="sglang/test",
            api_base="http://sglang.test/v1",
            messages=[{"role": "user", "content": "Say OK"}],
            client=HTTPHandler(client=sync_client),
            thinking={"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1},
        )

    body: Final = json.loads(sent_requests[0].content)
    assert "thinking" not in body
    assert body["reasoning_effort"] == "minimal"
    assert not provider_reads_thinking(
        {"type": "enabled", "budget_tokens": 1024}, model="test", custom_llm_provider="sglang", drop_params=False
    )
