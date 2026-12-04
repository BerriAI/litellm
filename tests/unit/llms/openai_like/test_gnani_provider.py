import json
from typing import Final

import httpx
import pytest
import respx

import litellm


def test_evon_chat_uses_gnani_credentials_and_returns_tool_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    function: Final = {"name": "get_time", "parameters": {"type": "object"}}
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "evon-v3.5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-time",
                                    "type": "function",
                                    "function": {"name": "get_time", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
        )
    )
    result: Final = litellm.completion(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "What time is it?"}],
        tools=[{"type": "function", "function": function}],
        reasoning_effort="none",
    )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer gnani-test-value"
    assert json.loads(request.content) == {
        "model": "evon-v3.5",
        "messages": [{"role": "user", "content": "What time is it?"}],
        "tools": [{"type": "function", "function": function}],
        "reasoning_effort": "none",
    }
    assert isinstance(result, litellm.ModelResponse)
    calls: Final = result.choices[0].message.tool_calls
    assert calls and calls[0].type == "function" and calls[0].function.name == "get_time"


@pytest.mark.parametrize("configured_base", ["https://gnani.example.test", "https://gnani.example.test/v1/"])
@pytest.mark.parametrize("from_env", [True, False])
def test_evon_chat_adds_the_v1_path_to_a_configured_gnani_host(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, configured_base: str, from_env: bool
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.setenv("GNANI_API_BASE", configured_base) if from_env else monkeypatch.delenv(
        "GNANI_API_BASE", raising=False
    )
    route: Final = respx_mock.post("https://gnani.example.test/v1/chat/completions").respond(
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "evon-v3.5",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "mango"}}],
        }
    )
    result: Final = litellm.completion(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "Reply only with mango."}],
        api_base=None if from_env else configured_base,
    )
    assert route.called
    assert isinstance(result, litellm.ModelResponse)
    assert result.choices[0].message.content == "mango"
