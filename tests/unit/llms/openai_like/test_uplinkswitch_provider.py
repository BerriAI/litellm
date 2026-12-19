import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.uplinkswitch.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_CHAT_MODEL: Final = "uplinkswitch/glm-5.3"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_uplinkswitch",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "glm-5.3",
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
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
}
_RESPONSE: Final = {
    "id": "resp_uplinkswitch",
    "object": "response",
    "created_at": 1_790_000_000,
    "status": "completed",
    "model": "glm-5.3",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello from UplinkSwitch", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def test_uplinkswitch_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UPLINKSWITCH_API_KEY", "uplinkswitch-test-key")
    monkeypatch.delenv("UPLINKSWITCH_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("glm-5.3", "uplinkswitch", "uplinkswitch-test-key")
    assert api_base == _DEFAULT_API_BASE


def test_uplinkswitch_api_base_env_overrides_the_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UPLINKSWITCH_API_KEY", "uplinkswitch-env-key")
    monkeypatch.setenv("UPLINKSWITCH_API_BASE", "https://uplinkswitch.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (provider, api_key, api_base) == (
        "uplinkswitch",
        "uplinkswitch-env-key",
        "https://uplinkswitch.env.example/v1",
    )


def test_uplinkswitch_chat_completion_sends_tools_and_returns_tool_calls():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            api_key="uplinkswitch-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer uplinkswitch-test-key"
    assert body["model"] == "glm-5.3"
    assert body["tools"] == [_WEATHER_TOOL]
    tool_calls: Final = response.choices[0].message.tool_calls
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "Paris"}


def test_uplinkswitch_responses_request_goes_to_the_native_responses_endpoint():
    with respx.mock(assert_all_called=False) as upstream:
        responses_route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSE)
        chat_route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="uplinkswitch-test-key")

    body: Final = json.loads(responses_route.calls.last.request.content)
    assert responses_route.call_count == 1
    assert chat_route.call_count == 0
    assert body["model"] == "glm-5.3"
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from UplinkSwitch"
