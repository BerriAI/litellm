import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.gradient_ai.chat.transformation import (
    GradientAIConfig,
    GRADIENT_AI_SERVERLESS_ENDPOINT,
)

DO_ENDPOINT_PATH = "/api/v1/chat/completions"
DO_BASE_URL = "https://api.gradient_ai.com"


@pytest.fixture
def config():
    return GradientAIConfig()


def test_validate_environment_sets_headers(monkeypatch, config):
    monkeypatch.setenv("GRADIENT_AI_API_KEY", "test-key")
    headers = {}
    result = config.validate_environment(
        headers=headers,
        model="gradient_ai/test-model",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )
    assert result["Authorization"] == "Bearer test-key"
    assert result["Content-Type"] == "application/json"


def test_get_complete_url_custom_base(config):
    url = config.get_complete_url(
        api_base=DO_BASE_URL,
        api_key="test-key",
        model="gradient_ai/test-model",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{DO_BASE_URL}{DO_ENDPOINT_PATH}"


def test_get_complete_url_default_serverless(monkeypatch, config):
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    url = config.get_complete_url(
        api_base=None,
        api_key="test-key",
        model="gradient_ai/test-model",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/v1/chat/completions"


def test_get_complete_url_with_env_endpoint(monkeypatch, config):
    monkeypatch.setenv("GRADIENT_AI_AGENT_ENDPOINT", DO_BASE_URL)
    url = config.get_complete_url(
        api_base=None,
        api_key="test-key",
        model="gradient_ai/test-model",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{DO_BASE_URL}{DO_ENDPOINT_PATH}"


def test_transform_messages_handles_dicts_only(config):
    messages = [
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Hi!"},
    ]
    out = config.transform_messages(messages, model="gradient_ai/test-model")
    assert out[0]["role"] == "assistant"
    assert out[0]["content"] == "Hello!"
    assert out[1]["role"] == "user"
    assert out[1]["content"] == "Hi!"


def test_get_openai_compatible_provider_info_env(monkeypatch, config):
    monkeypatch.setenv("GRADIENT_AI_AGENT_ENDPOINT", DO_BASE_URL)
    monkeypatch.setenv("GRADIENT_AI_API_KEY", "env-key")
    api_base, api_key = config.get_openai_compatible_provider_info(None, None)
    assert api_base == DO_BASE_URL
    assert api_key == "env-key"


def test_get_openai_compatible_provider_info_default(monkeypatch, config):
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    monkeypatch.setenv("GRADIENT_AI_API_KEY", "env-key")
    api_base, api_key = config.get_openai_compatible_provider_info(None, None)
    assert api_base == GRADIENT_AI_SERVERLESS_ENDPOINT
    assert api_key == "env-key"


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        (f"{DO_BASE_URL}/", f"{DO_BASE_URL}{DO_ENDPOINT_PATH}"),
        (f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/", f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/v1/chat/completions"),
    ],
)
def test_get_complete_url_ignores_a_trailing_slash_on_api_base(monkeypatch, config, api_base, expected_url):
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    url = config.get_complete_url(
        api_base=api_base,
        api_key="test-key",
        model="gradient_ai/test-model",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == expected_url


@respx.mock
@pytest.mark.parametrize(
    ("passthrough_params", "forwarded_params"),
    [({"max_retries": 2}, {}), ({"user": "user-1"}, {"user": "user-1"})],
)
def test_completion_sends_request_when_caller_sets_provider_unvalidated_params(
    monkeypatch, passthrough_params, forwarded_params
):
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    messages = [{"role": "user", "content": "hi"}]
    route = respx.post(f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-gradient",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            },
        )
    )

    response = litellm.completion(
        model="gradient_ai/test-model",
        messages=messages,
        api_key="test-key",
        temperature=0.5,
        **passthrough_params,
    )

    assert response.choices[0].message.content == "ok"
    assert json.loads(route.calls.last.request.content) == {
        "model": "test-model",
        "messages": messages,
        "temperature": 0.5,
        **forwarded_params,
    }


@respx.mock
def test_completion_forwards_tool_calling_and_sampling_params_and_returns_the_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    messages: Final = [{"role": "user", "content": "Weather in Paris?"}]
    tool_call: Final = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    documented_params: Final = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        "tool_choice": "auto",
        "logprobs": True,
        "top_logprobs": 2,
        "logit_bias": {"50256": -100},
        "n": 2,
        "seed": 7,
        "parallel_tool_calls": False,
        "response_format": {"type": "json_object"},
    }
    route: Final = respx.post(f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-gradient",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    }
                ],
            },
        )
    )

    response: Final = litellm.completion(
        model="gradient_ai/test-model",
        messages=messages,
        api_key="test-key",
        **documented_params,
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "test-model",
        "messages": messages,
        **documented_params,
    }
    (returned_call,) = response.choices[0].message.tool_calls
    assert returned_call.model_dump() == tool_call
