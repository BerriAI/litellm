import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.lazu.ai/v1"
_TEST_API_KEY: Final = "<API_KEY>"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "lazu/claude-sonnet-5-5"
_EMBEDDING_MODEL: Final = "lazu/text-embedding-3-small"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_lazu",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "claude-sonnet-5-5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Lazu", "reasoning_content": "Say hi"},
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
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_LAZU_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("lazu/"))


def test_lazu_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LAZU_API_KEY", _TEST_API_KEY)
    monkeypatch.delenv("LAZU_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == ("claude-sonnet-5-5", "lazu", _TEST_API_KEY, _DEFAULT_API_BASE)


def test_lazu_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LAZU_API_KEY", "lazu-env-key")
    monkeypatch.setenv("LAZU_API_BASE", "https://selfhosted.example.com/v1")

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == (
        "claude-sonnet-5-5",
        "lazu",
        "lazu-env-key",
        "https://selfhosted.example.com/v1",
    )


def test_lazu_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key=_TEST_API_KEY,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == " ".join(("Bearer", _TEST_API_KEY))
    assert body == {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_completion_tokens": 64,
    }
    assert response.choices[0].message.content == "Hello from Lazu"


@pytest.mark.usefixtures("local_model_cost_map")
def test_lazu_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key=_TEST_API_KEY
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_lazu_embedding_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key=_TEST_API_KEY)

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body == {
        "model": "text-embedding-3-small",
        "input": ["Say hello"],
    }
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


def test_lazu_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key=_TEST_API_KEY)

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body == {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": "Say hello"}],
    }
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Lazu"


@pytest.mark.asyncio
async def test_lazu_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key=_TEST_API_KEY,
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body == {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
    }
    assert any(block.get("text") == "Hello from Lazu" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_lazu_wildcard_lists_every_lazu_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _LAZU_ROWS
    assert set(get_known_models_from_wildcard("lazu/*")) == _LAZU_ROWS
