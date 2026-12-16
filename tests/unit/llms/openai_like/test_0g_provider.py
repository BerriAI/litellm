import json
import platform
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://router-api.0g.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "0g/glm-5.3-flash"
_TEST_KEY: Final = "zg-test-key"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_0g",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "glm-5.3-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from 0G"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_ZEROG_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("0g/"))


def test_0g_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZG_API_KEY", "zg-env-key")
    monkeypatch.delenv("ZG_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == ("glm-5.3-flash", "0g", "zg-env-key", _DEFAULT_API_BASE)


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://zg.env.example/v1", "zg-env-key"),
        ("https://zg.internal.example/v1", "zg-explicit-key", "https://zg.internal.example/v1", "zg-explicit-key"),
    ),
)
def test_0g_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("ZG_API_KEY", "zg-env-key")
    monkeypatch.setenv("ZG_API_BASE", "https://zg.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("0g", expected_api_key, expected_api_base)


def test_0g_api_base_routes_an_unprefixed_model_to_0g(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZG_API_KEY", "zg-env-key")

    model, provider, api_key, _ = get_llm_provider(model="glm-5.3-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("glm-5.3-flash", "0g", "zg-env-key")


@pytest.mark.parametrize("model", (_CHAT_MODEL, "0g/a-model-the-cost-map-does-not-list-yet"))
def test_0g_chat_completion_request_sends_tools_and_reasoning_effort(model: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            tools=[_WEATHER_TOOL],
            reasoning_effort="high",
            api_key=_TEST_KEY,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == f"Bearer {_TEST_KEY}"
    assert request.headers["user-agent"].startswith("litellm/")
    assert request.headers["user-agent"].endswith(f" Python/{platform.python_version()}")
    assert body["model"] == model.removeprefix("0g/")
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["tools"] == [_WEATHER_TOOL]
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from 0G"


@pytest.mark.parametrize("openai_key", (None, "openai-key-that-must-stay-with-openai"))
def test_0g_missing_key_fails_before_sending_any_request(openai_key: str | None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ZG_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    if openai_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", openai_key)

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route(host="router-api.0g.ai").respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError, match="ZG_API_KEY"):
            litellm.completion(model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}])

    assert route.call_count == 0


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_chat_cost_uses_the_cost_map_row():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key=_TEST_KEY
        )

    expected: Final = 10 * row["input_cost_per_token"] + 3 * row["output_cost_per_token"]
    assert expected > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_0g_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key=_TEST_KEY)

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from 0G"


@pytest.mark.asyncio
async def test_0g_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key=_TEST_KEY,
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from 0G" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_wildcard_lists_every_0g_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _ZEROG_ROWS
    assert set(get_known_models_from_wildcard("0g/*")) == _ZEROG_ROWS
