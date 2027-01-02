import json
import logging
from collections.abc import Sequence
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm._logging import verbose_logger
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
def test_completion_forwards_tools_and_seed_to_serverless_inference_and_returns_the_tool_call(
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
        "seed": 7,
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


AGENT_ENDPOINT: Final = "https://agent.example.com"
AGENT_MESSAGES: Final = [{"role": "user", "content": "Weather in Paris?"}]
AGENT_UNSUPPORTED_PARAMS: Final = {
    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
    "tool_choice": "auto",
    "seed": 7,
}


@pytest.mark.parametrize("endpoint_source", ["api_base", "env", "global"])
@respx.mock
def test_completion_to_an_agent_endpoint_drops_tools_and_seed_when_drop_params_is_set(
    monkeypatch: pytest.MonkeyPatch, endpoint_source: str
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    if endpoint_source == "env":
        monkeypatch.setenv("GRADIENT_AI_AGENT_ENDPOINT", AGENT_ENDPOINT)
    if endpoint_source == "global":
        monkeypatch.setattr(litellm, "api_base", AGENT_ENDPOINT)
    route: Final = respx.post(f"{AGENT_ENDPOINT}/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-agent",
                "object": "chat.completion",
                "created": 1,
                "model": "agent",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Sunny"}}
                ],
            },
        )
    )

    response: Final = litellm.completion(
        model="gradient_ai/agent",
        messages=AGENT_MESSAGES,
        api_key="test-key",
        api_base=AGENT_ENDPOINT if endpoint_source == "api_base" else None,
        drop_params=True,
        temperature=0.5,
        **AGENT_UNSUPPORTED_PARAMS,
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "agent",
        "messages": AGENT_MESSAGES,
        "temperature": 0.5,
    }
    assert response.choices[0].message.content == "Sunny"


@pytest.mark.parametrize("endpoint_source", ["api_base", "global"])
@pytest.mark.parametrize("mock_response", [None, "Sunny"])
@respx.mock
def test_completion_to_an_agent_endpoint_rejects_tools_and_seed_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, endpoint_source: str, mock_response: str | None
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    if endpoint_source == "global":
        monkeypatch.setattr(litellm, "api_base", AGENT_ENDPOINT)
    route: Final = respx.post(f"{AGENT_ENDPOINT}/api/v1/chat/completions").mock(return_value=httpx.Response(200))

    with pytest.raises(litellm.UnsupportedParamsError, match="seed"):
        litellm.completion(
            model="gradient_ai/agent",
            messages=AGENT_MESSAGES,
            api_key="test-key",
            api_base=AGENT_ENDPOINT if endpoint_source == "api_base" else None,
            mock_response=mock_response,
            **AGENT_UNSUPPORTED_PARAMS,
        )

    assert not route.called


def test_completion_to_an_agent_endpoint_logs_the_params_it_drops(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    monkeypatch.setattr(verbose_logger, "propagate", True)

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        litellm.completion(
            model="gradient_ai/agent-that-logs-dropped-params",
            messages=AGENT_MESSAGES,
            api_key="test-key",
            api_base=AGENT_ENDPOINT,
            drop_params=True,
            mock_response="Sunny",
            **AGENT_UNSUPPORTED_PARAMS,
        )

    dropped_params_warnings: Final = [
        record.getMessage() for record in caplog.records if "Dropping unsupported params" in record.getMessage()
    ]
    assert len(dropped_params_warnings) == 1
    assert all(param in dropped_params_warnings[0] for param in AGENT_UNSUPPORTED_PARAMS)


@pytest.mark.parametrize("allowed_openai_params", [["seed"], ("seed",)])
@respx.mock
def test_completion_to_an_agent_endpoint_forwards_a_param_the_caller_explicitly_allows(
    monkeypatch: pytest.MonkeyPatch, allowed_openai_params: Sequence[str]
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    route: Final = respx.post(f"{AGENT_ENDPOINT}/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-agent",
                "object": "chat.completion",
                "created": 1,
                "model": "agent",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Sunny"}}
                ],
            },
        )
    )

    litellm.completion(
        model="gradient_ai/agent",
        messages=AGENT_MESSAGES,
        api_key="test-key",
        api_base=AGENT_ENDPOINT,
        seed=7,
        allowed_openai_params=allowed_openai_params,
    )

    assert json.loads(route.calls.last.request.content) == {"model": "agent", "messages": AGENT_MESSAGES, "seed": 7}
