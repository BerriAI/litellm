import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.unorouter.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "unorouter/gpt-5.5"
_FREE_MODEL: Final = "unorouter/glm-5.3-flash:free"
_EMBEDDING_MODEL: Final = "unorouter/jina-embeddings-v4:free"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_unorouter",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "gpt-5.5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from UnoRouter", "reasoning_content": "Say hi"},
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
_RESPONSE: Final = {
    "id": "resp_unorouter",
    "object": "response",
    "created_at": 1_790_000_000,
    "status": "completed",
    "model": "gpt-5.5",
    "output": [
        {
            "type": "message",
            "id": "msg_unorouter",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello from UnoRouter", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
}
_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "jina-embeddings-v4:free",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_UNOROUTER_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("unorouter/"))


def test_unorouter_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNOROUTER_API_KEY", "unorouter-test-key")
    monkeypatch.delenv("UNOROUTER_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("gpt-5.5", "unorouter", "unorouter-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://unorouter.env.example/v1", "unorouter-env-key"),
        (
            "https://unorouter.internal.example/v1",
            "unorouter-explicit-key",
            "https://unorouter.internal.example/v1",
            "unorouter-explicit-key",
        ),
    ),
)
def test_unorouter_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("UNOROUTER_API_KEY", "unorouter-env-key")
    monkeypatch.setenv("UNOROUTER_API_BASE", "https://unorouter.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("unorouter", expected_api_key, expected_api_base)


def test_unorouter_api_base_routes_an_unprefixed_model_to_unorouter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNOROUTER_API_KEY", "unorouter-env-key")

    model, provider, api_key, _ = get_llm_provider(model="gpt-5.5", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("gpt-5.5", "unorouter", "unorouter-env-key")


def test_unorouter_missing_key_raises_instead_of_sending_the_openai_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("UNOROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-must-not-leak")
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", "sk-openai-must-not-leak")
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError, match="UNOROUTER_API_KEY") as raised:
            litellm.completion(model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}])

    assert route.call_count == 0
    assert raised.value.llm_provider == "unorouter"
    assert "sk-openai-must-not-leak" not in str(raised.value)


def test_unorouter_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="unorouter-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer unorouter-test-key"
    assert body["model"] == "gpt-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from UnoRouter"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_unorouter_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="unorouter-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_unorouter_free_model_costs_nothing():
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json={**_CHAT_COMPLETION, "model": "glm-5.3-flash:free"})
        response: Final = litellm.completion(
            model=_FREE_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="unorouter-test-key"
        )

    assert litellm.completion_cost(completion_response=response) == 0.0


def test_unorouter_embedding_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="unorouter-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "jina-embeddings-v4:free"
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


def test_unorouter_responses_request_goes_to_the_native_responses_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSE)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="unorouter-test-key")

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer unorouter-test-key"
    assert body["model"] == "gpt-5.5"
    assert body["input"] == "Say hello"
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from UnoRouter"


@pytest.mark.asyncio
async def test_unorouter_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="unorouter-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "gpt-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from UnoRouter" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_unorouter_wildcard_lists_every_unorouter_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _UNOROUTER_ROWS
    assert set(get_known_models_from_wildcard("unorouter/*")) == _UNOROUTER_ROWS
