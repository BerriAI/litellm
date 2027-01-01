import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_MODEL: Final = "z-ai/glm-5.3-flash"
_ROUTE: Final = f"closerouter/{_MODEL}"
_BASE: Final = "https://api.closerouter.dev/v1"
_COMPLETION: Final = {
    "id": "chatcmpl_test",
    "object": "chat.completion",
    "created": 1,
    "model": _MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLOSEROUTER_API_KEY", "env-key")
    monkeypatch.delenv("CLOSEROUTER_API_BASE", raising=False)


def test_resolves_prefix_and_keeps_the_developer_namespace() -> None:
    assert get_llm_provider(model=_ROUTE) == (_MODEL, "closerouter", "env-key", _BASE)


def test_explicit_credentials_win_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLOSEROUTER_API_BASE", "https://env.example/v1")

    assert get_llm_provider(model=_ROUTE)[3] == "https://env.example/v1"
    assert get_llm_provider(model=_ROUTE, api_key="explicit", api_base="https://custom.example/v1") == (
        _MODEL,
        "closerouter",
        "explicit",
        "https://custom.example/v1",
    )


def test_api_base_alone_selects_the_provider() -> None:
    assert get_llm_provider(model=_MODEL, api_base=_BASE) == (_MODEL, "closerouter", "env-key", _BASE)


def test_chat_sends_tools_and_reasoning_effort_to_closerouter(respx_mock: respx.MockRouter) -> None:
    tools: Final = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(json=_COMPLETION)

    response: Final = litellm.completion(
        model=_ROUTE,
        messages=[{"role": "user", "content": "Hi"}],
        tools=tools,
        reasoning_effort="high",
        max_tokens=16,
    )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer env-key"
    assert json.loads(request.content) == {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": tools,
        "reasoning_effort": "high",
        "max_tokens": 16,
    }
    assert response.choices[0].message.content == "OK"
    assert response.usage.total_tokens == 5


def test_rejected_key_raises_authentication_error(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{_BASE}/chat/completions").respond(
        status_code=401, json={"error": {"code": "invalid_api_key", "message": "Invalid API key", "status": 401}}
    )

    with pytest.raises(litellm.AuthenticationError, match="Invalid API key"):
        litellm.completion(model=_ROUTE, messages=[{"role": "user", "content": "Hi"}])
