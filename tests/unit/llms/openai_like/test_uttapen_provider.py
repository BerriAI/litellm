import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.uttapen.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_UPSTREAM_MODEL: Final = "moonshotai/kimi-k3.1-pro"
_CHAT_MODEL: Final = f"uttapen/{_UPSTREAM_MODEL}"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_uttapen",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _UPSTREAM_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Uttapen"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_UTTAPEN_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("uttapen/"))


def test_uttapen_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UTTAPEN_API_KEY", "sk-up-test-key")
    monkeypatch.delenv("UTTAPEN_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == (_UPSTREAM_MODEL, "uttapen", "sk-up-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://uttapen.env.example/v1", "sk-up-env-key"),
        (
            "https://uttapen.internal.example/v1",
            "sk-up-explicit-key",
            "https://uttapen.internal.example/v1",
            "sk-up-explicit-key",
        ),
    ),
)
def test_uttapen_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("UTTAPEN_API_KEY", "sk-up-env-key")
    monkeypatch.setenv("UTTAPEN_API_BASE", "https://uttapen.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("uttapen", expected_api_key, expected_api_base)


def test_uttapen_api_base_routes_an_unprefixed_model_to_uttapen(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UTTAPEN_API_KEY", "sk-up-env-key")

    model, provider, api_key, _ = get_llm_provider(model=_UPSTREAM_MODEL, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (_UPSTREAM_MODEL, "uttapen", "sk-up-env-key")


def test_uttapen_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="sk-up-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer sk-up-test-key"
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Uttapen"


@pytest.mark.usefixtures("local_model_cost_map")
def test_uttapen_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="sk-up-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_uttapen_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="sk-up-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Uttapen"


@pytest.mark.asyncio
async def test_uttapen_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="sk-up-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Uttapen" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_uttapen_wildcard_lists_every_uttapen_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _UTTAPEN_ROWS
    assert set(get_known_models_from_wildcard("uttapen/*")) == _UTTAPEN_ROWS
