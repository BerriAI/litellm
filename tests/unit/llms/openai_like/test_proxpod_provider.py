import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.proxpod.net/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "proxpod/Qwen4-35B-A3B"
_EMBEDDING_MODEL: Final = "proxpod/bge-m3"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_proxpod",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "Qwen4-35B-A3B",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from ProxPod"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}
_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "bge-m3",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_PROXPOD_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("proxpod/"))


def test_proxpod_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROXPOD_API_KEY", "proxpod-test-key")
    monkeypatch.delenv("PROXPOD_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("Qwen4-35B-A3B", "proxpod", "proxpod-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://proxpod.env.example/v1", "proxpod-env-key"),
        (
            "https://proxpod.internal.example/v1",
            "proxpod-explicit-key",
            "https://proxpod.internal.example/v1",
            "proxpod-explicit-key",
        ),
    ),
)
def test_proxpod_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("PROXPOD_API_KEY", "proxpod-env-key")
    monkeypatch.setenv("PROXPOD_API_BASE", "https://proxpod.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("proxpod", expected_api_key, expected_api_base)


def test_proxpod_api_base_routes_an_unprefixed_model_to_proxpod(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROXPOD_API_KEY", "proxpod-env-key")

    model, provider, api_key, _ = get_llm_provider(model="Qwen4-35B-A3B", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("Qwen4-35B-A3B", "proxpod", "proxpod-env-key")


def test_proxpod_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            tools=[_TOOL],
            tool_choice="auto",
            api_key="proxpod-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer proxpod-test-key"
    assert body["model"] == "Qwen4-35B-A3B"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert body["tools"] == [_TOOL]
    assert body["tool_choice"] == "auto"
    assert response.choices[0].message.content == "Hello from ProxPod"


@pytest.mark.usefixtures("local_model_cost_map")
def test_proxpod_chat_cost_uses_the_cost_map_rates():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="proxpod-test-key"
        )

    expected: Final = 10 * row["input_cost_per_token"] + 3 * row["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_proxpod_embedding_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="proxpod-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "bge-m3"
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


def test_proxpod_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="proxpod-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "Qwen4-35B-A3B"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from ProxPod"


@pytest.mark.asyncio
async def test_proxpod_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="proxpod-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "Qwen4-35B-A3B"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from ProxPod" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_proxpod_wildcard_lists_every_proxpod_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _PROXPOD_ROWS
    assert set(get_known_models_from_wildcard("proxpod/*")) == _PROXPOD_ROWS
