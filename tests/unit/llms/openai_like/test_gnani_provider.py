import json
from typing import Final

import httpx
import pytest
import respx

import litellm


def test_evon_chat_uses_gnani_credentials_and_returns_tool_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    key: Final = "<API_KEY>"
    monkeypatch.setenv("GNANI_API_KEY", key)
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
    assert request.headers["authorization"] == " ".join(("Bearer", key))
    assert json.loads(request.content) == {
        "model": "evon-v3.5",
        "messages": [{"role": "user", "content": "What time is it?"}],
        "tools": [{"type": "function", "function": function}],
        "reasoning_effort": "none",
    }
    assert isinstance(result, litellm.ModelResponse)
    calls: Final = result.choices[0].message.tool_calls
    assert calls and calls[0].type == "function" and calls[0].function.name == "get_time"
