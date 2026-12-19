import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_PLATFORM_API_BASE: Final = "https://katonic.platform.example/public/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_PLATFORM_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "katonic/gpt-5.4-mini"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_katonic",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "gpt-5.4-mini",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def test_katonic_reads_the_platform_api_base_and_key_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KATONIC_API_KEY", "katonic-env-key")
    monkeypatch.setenv("KATONIC_API_BASE", _PLATFORM_API_BASE)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == ("gpt-5.4-mini", "katonic", "katonic-env-key", _PLATFORM_API_BASE)


def test_katonic_explicit_api_base_and_key_win_over_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KATONIC_API_KEY", "katonic-env-key")
    monkeypatch.setenv("KATONIC_API_BASE", "https://other.platform.example/public/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=_PLATFORM_API_BASE, api_key="katonic-explicit-key"
    )

    assert (provider, api_key, api_base) == ("katonic", "katonic-explicit-key", _PLATFORM_API_BASE)


def test_katonic_without_an_api_base_never_resolves_to_a_real_host(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KATONIC_API_KEY", "katonic-env-key")
    monkeypatch.delenv("KATONIC_API_BASE", raising=False)

    _, provider, _, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert provider == "katonic"
    assert api_base is not None
    assert api_base.split("/")[2].endswith(".invalid")


def test_katonic_chat_completion_sends_tools_and_reasoning_effort_to_the_platform():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="required",
            reasoning_effort="low",
            api_base=_PLATFORM_API_BASE,
            api_key="katonic-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer katonic-test-key"
    assert body["model"] == "gpt-5.4-mini"
    assert body["tools"] == [_WEATHER_TOOL]
    assert body["tool_choice"] == "required"
    assert body["reasoning_effort"] == "low"
    tool_call: Final = response.choices[0].message.tool_calls[0]
    assert (tool_call.function.name, tool_call.function.arguments) == ("get_weather", '{"city":"Paris"}')
