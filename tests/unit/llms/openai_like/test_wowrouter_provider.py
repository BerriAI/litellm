import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.wowrouter.org/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "wowrouter/anthropic/claude-sonnet-5.5"
_FREE_MODEL: Final = "wowrouter/deepseek/deepseek-v4.1-flash-free"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_wowrouter",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "anthropic/claude-sonnet-5.5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from WowRouter"},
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
_STREAM_BODY: Final = (
    'data: {"id":"chatcmpl_wowrouter","object":"chat.completion.chunk","created":1790000000,'
    '"model":"deepseek/deepseek-v4.1-flash-free","choices":[{"index":0,"delta":{"role":"assistant",'
    '"content":"Hello"},"finish_reason":null}]}\n\n'
    'data: {"id":"chatcmpl_wowrouter","object":"chat.completion.chunk","created":1790000000,'
    '"model":"deepseek/deepseek-v4.1-flash-free","choices":[{"index":0,"delta":{"content":" there"},'
    '"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_WOWROUTER_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("wowrouter/"))


def test_wowrouter_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WOWROUTER_API_KEY", "wowrouter-test-key")
    monkeypatch.delenv("WOWROUTER_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == (
        "anthropic/claude-sonnet-5.5",
        "wowrouter",
        "wowrouter-test-key",
        _DEFAULT_API_BASE,
    )


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://wowrouter.env.example/v1", "wowrouter-env-key"),
        (
            "https://wowrouter.internal.example/v1",
            "wowrouter-explicit-key",
            "https://wowrouter.internal.example/v1",
            "wowrouter-explicit-key",
        ),
    ),
)
def test_wowrouter_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("WOWROUTER_API_KEY", "wowrouter-env-key")
    monkeypatch.setenv("WOWROUTER_API_BASE", "https://wowrouter.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("wowrouter", expected_api_key, expected_api_base)


def test_wowrouter_api_base_routes_an_unprefixed_model_to_wowrouter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WOWROUTER_API_KEY", "wowrouter-env-key")

    model, provider, api_key, _ = get_llm_provider(model="moonshotai/kimi-k3.1-pro", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("moonshotai/kimi-k3.1-pro", "wowrouter", "wowrouter-env-key")


def test_wowrouter_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="wowrouter-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer wowrouter-test-key"
    assert body["model"] == "anthropic/claude-sonnet-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "Hello from WowRouter"


def test_wowrouter_streaming_chat_completion_yields_every_chunk():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, headers={"content-type": "text/event-stream"}, content=_STREAM_BODY
        )
        stream: Final = litellm.completion(
            model=_FREE_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            stream=True,
            api_key="wowrouter-test-key",
        )
        text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in stream)

    body: Final = json.loads(route.calls.last.request.content)
    assert body["model"] == "deepseek/deepseek-v4.1-flash-free"
    assert body["stream"] is True
    assert text == "Hello there"


@pytest.mark.usefixtures("local_model_cost_map")
def test_wowrouter_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="wowrouter-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_wowrouter_free_model_costs_nothing():
    free_completion: Final = {**_CHAT_COMPLETION, "model": "deepseek/deepseek-v4.1-flash-free"}
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=free_completion)
        response: Final = litellm.completion(
            model=_FREE_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="wowrouter-test-key"
        )

    assert litellm.completion_cost(completion_response=response) == 0


def test_wowrouter_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="wowrouter-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "anthropic/claude-sonnet-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from WowRouter"


@pytest.mark.usefixtures("local_model_cost_map")
def test_wowrouter_wildcard_lists_every_wowrouter_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _WOWROUTER_ROWS
    assert set(get_known_models_from_wildcard("wowrouter/*")) == _WOWROUTER_ROWS
