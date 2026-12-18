from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.core_helpers import loads_json_object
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
def test_completion_sends_the_tool_calling_params_serverless_inference_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    sent_bodies: Final[list[Mapping[str, object] | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(loads_json_object(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-gradient",
                "object": "chat.completion",
                "created": 1,
                "model": "llama3.3-70b-instruct",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            },
        )

    respx.post(f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/v1/chat/completions").mock(side_effect=respond)
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    documented_params: Final = {
        "tools": tools,
        "tool_choice": "auto",
        "logprobs": True,
        "top_logprobs": 2,
        "logit_bias": {"50256": -100},
        "n": 2,
        "seed": 7,
        "reasoning_effort": "low",
        "user": "user-1",
    }

    litellm.completion(
        model="gradient_ai/llama3.3-70b-instruct",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        api_key="test-key",
        **documented_params,
    )

    (sent_body,) = sent_bodies
    assert sent_body is not None
    assert {key: sent_body.get(key) for key in documented_params} == documented_params
