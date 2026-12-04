import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

_MANGO_REPLY: Final = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1,
    "model": "evon-v3.5",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "mango"}}],
}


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


@pytest.mark.parametrize(
    "configured_base",
    [
        "https://gnani.example.test",
        "https://gnani.example.test/v1/",
        "https://gnani.example.test/v1/chat/completions",
        "https://gnani.example.test/v1/chat/completions/",
    ],
)
@pytest.mark.parametrize("from_env", [True, False])
def test_evon_chat_adds_the_v1_path_to_a_configured_gnani_host(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, configured_base: str, from_env: bool
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    if from_env:
        monkeypatch.setenv("GNANI_API_BASE", configured_base)
    else:
        monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://gnani.example.test/v1/chat/completions").respond(json=_MANGO_REPLY)
    result: Final = litellm.completion(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "Reply only with mango."}],
        api_base=None if from_env else configured_base,
    )
    assert route.called
    assert isinstance(result, litellm.ModelResponse)
    assert result.choices[0].message.content == "mango"


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        (None, "https://api.vachana.ai/v1/chat/completions"),
        ("https://gnani.example.test", "https://gnani.example.test/v1/chat/completions"),
        ("https://gnani.example.test/v1/", "https://gnani.example.test/v1/chat/completions"),
        ("https://gnani.example.test/v1/chat/completions", "https://gnani.example.test/v1/chat/completions"),
        ("https://gateway.example.test/gnani/chat/completions", "https://gateway.example.test/gnani/chat/completions"),
    ],
)
def test_evon_chat_url_from_the_provider_config_carries_the_v1_path(api_base: str | None, expected_url: str) -> None:
    provider: Final = JSONProviderRegistry.get("gnani")
    assert provider is not None
    url: Final = create_config_class(provider)().get_complete_url(
        api_base=api_base, api_key=None, model="gnani/evon-v3.5", optional_params={}, litellm_params={}
    )
    assert url == expected_url


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("web_search_options", {"search_context_size": "low"}),
        ("audio", {"voice": "alloy", "format": "wav"}),
        ("modalities", ["text", "audio"]),
    ],
)
def test_evon_chat_drops_settings_gnani_rejects_only_when_drop_params_is_set(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, param: str, value: dict[str, str] | list[str]
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    messages: Final = [{"role": "user", "content": "Reply only with mango."}]
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(model="gnani/evon-v3.5", messages=messages, **{param: value})
    assert not route.called
    litellm.completion(model="gnani/evon-v3.5", messages=messages, drop_params=True, temperature=0.2, **{param: value})
    assert json.loads(route.calls.last.request.content) == {
        "model": "evon-v3.5",
        "messages": messages,
        "temperature": 0.2,
    }


def test_evon_chat_forwards_the_text_only_modality_gnani_accepts(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    litellm.completion(
        model="gnani/evon-v3.5", messages=[{"role": "user", "content": "Reply only with mango."}], modalities=["text"]
    )
    assert json.loads(route.calls.last.request.content)["modalities"] == ["text"]
