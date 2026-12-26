import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_CHAT_URL: Final = "https://ai.lingapp.io/v1/chat/completions"


def test_lingshu_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LINGSHU_API_KEY", "lingshu-test-key")
    monkeypatch.delenv("LINGSHU_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="lingshu/flash-std",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "flash-std"
    assert provider == "lingshu"
    assert api_key == "lingshu-test-key"
    assert api_base == "https://ai.lingapp.io/v1"


def test_lingshu_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LINGSHU_API_KEY", "lingshu-env-key")

    _, provider, api_key, api_base = get_llm_provider(
        model="lingshu/flash-std",
        custom_llm_provider=None,
        api_base="https://lingshu.internal.example/v1",
        api_key="lingshu-explicit-key",
    )

    assert provider == "lingshu"
    assert api_key == "lingshu-explicit-key"
    assert api_base == "https://lingshu.internal.example/v1"


def test_lingshu_api_base_env_replaces_the_default_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LINGSHU_API_KEY", "lingshu-env-key")
    monkeypatch.setenv("LINGSHU_API_BASE", "https://lingshu.proxy.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="lingshu/flash-std",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "lingshu"
    assert api_base == "https://lingshu.proxy.example/v1"


def test_lingshu_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200,
            json={
                "id": "chatcmpl_lingshu",
                "object": "chat.completion",
                "created": 1_792_000_000,
                "model": "flash-std",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from Lingshu"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.completion(
            model="lingshu/flash-std",
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="lingshu-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_URL
    assert request.headers["authorization"] == "Bearer lingshu-test-key"
    assert body["model"] == "flash-std"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response.choices[0].message.content == "Hello from Lingshu"
