import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.x-apikey.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "x_apikey/deepseek-v4.1-flash-1017"
_EMBEDDING_MODEL: Final = "x_apikey/text-embedding-3-small"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_xapikey",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek-v4.1-flash-1017",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from X-APIKEY", "reasoning_content": "Thinking"},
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
_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text(encoding="utf-8")
)
_XAPIKEY_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("x_apikey/"))


def test_x_apikey_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XAPIKEY_API_KEY", "xapikey-mock-token")
    monkeypatch.delenv("XAPIKEY_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("deepseek-v4.1-flash-1017", "x_apikey", "xapikey-mock-token")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://xapikey.env.example/v1", "xapikey-env-key"),
        (
            "https://xapikey.internal.example/v1",
            "xapikey-explicit-key",
            "https://xapikey.internal.example/v1",
            "xapikey-explicit-key",
        ),
    ),
)
def test_x_apikey_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("XAPIKEY_API_KEY", "xapikey-env-key")
    monkeypatch.setenv("XAPIKEY_API_BASE", "https://xapikey.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("x_apikey", expected_api_key, expected_api_base)


def test_x_apikey_api_base_routes_an_unprefixed_model_to_x_apikey(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XAPIKEY_API_KEY", "xapikey-env-key")

    model, provider, api_key, _ = get_llm_provider(model="deepseek-v4.1-flash-1017", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("deepseek-v4.1-flash-1017", "x_apikey", "xapikey-env-key")


def test_x_apikey_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="xapikey-mock-token",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer xapikey-mock-token"
    assert body["model"] == "deepseek-v4.1-flash-1017"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from X-APIKEY"
    assert response.choices[0].message.reasoning_content == "Thinking"


@pytest.mark.usefixtures("local_model_cost_map")
def test_x_apikey_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="xapikey-mock-token"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_x_apikey_embedding_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="xapikey-mock-token")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "text-embedding-3-small"
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


def test_x_apikey_responses_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(
            200,
            json={
                "id": "resp_xapikey",
                "object": "response",
                "created_at": 1_790_000_000,
                "model": "deepseek-v4.1-flash-1017",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_xapikey",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Hello from X-APIKEY", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
            },
        )
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="xapikey-mock-token")

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _RESPONSES_URL
    assert request.headers["authorization"] == "Bearer xapikey-mock-token"
    assert body["model"] == "deepseek-v4.1-flash-1017"
    assert body["input"] == "Say hello"
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from X-APIKEY"


@pytest.mark.asyncio
async def test_x_apikey_anthropic_messages_request(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(
            200,
            json={
                "id": "msg_xapikey",
                "type": "message",
                "role": "assistant",
                "model": "deepseek-v4.1-flash-1017",
                "content": [{"type": "text", "text": "Hello from X-APIKEY"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="xapikey-mock-token",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _MESSAGES_URL
    assert request.headers["authorization"] == "Bearer xapikey-mock-token"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == "deepseek-v4.1-flash-1017"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from X-APIKEY" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_x_apikey_wildcard_lists_every_x_apikey_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _XAPIKEY_ROWS
    assert set(get_known_models_from_wildcard("x_apikey/*")) == _XAPIKEY_ROWS
