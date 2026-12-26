import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://droprouter.com/v1"
_MODEL: Final = "droprouter/glm-5.4"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_droprouter",
    "object": "chat.completion",
    "created": 1_797_000_000,
    "model": "glm-5.4",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from DropRouter"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}


def test_droprouter_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DROPROUTER_API_KEY", "droprouter-env-key")
    monkeypatch.delenv("DROPROUTER_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_MODEL)

    assert (model, provider, api_key, api_base) == ("glm-5.4", "droprouter", "droprouter-env-key", _DEFAULT_API_BASE)


def test_droprouter_credentials_prefer_explicit_values(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DROPROUTER_API_KEY", "droprouter-env-key")
    monkeypatch.setenv("DROPROUTER_API_BASE", "https://droprouter.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_MODEL, api_base="https://droprouter.internal.example/v1", api_key="droprouter-explicit-key"
    )

    assert (provider, api_key, api_base) == (
        "droprouter",
        "droprouter-explicit-key",
        "https://droprouter.internal.example/v1",
    )


def test_droprouter_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="droprouter-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer droprouter-test-key"
    assert body == {
        "model": "glm-5.4",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_completion_tokens": 64,
    }
    assert response.choices[0].message.content == "Hello from DropRouter"


def test_droprouter_sends_tools_to_the_provider():
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=tools,
            tool_choice="auto",
            api_key="droprouter-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == tools
    assert body["tool_choice"] == "auto"
