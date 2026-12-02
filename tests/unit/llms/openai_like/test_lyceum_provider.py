import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.lyceum.technology/openai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "lyceum/z-ai/glm-5.3-flash"
_EMBEDDING_MODEL: Final = "lyceum/qwen/qwen3-embedding-8b"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_lyceum",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "z-ai/glm-5.3-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Lyceum", "reasoning_content": "Say hi"},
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
    "model": "qwen/qwen3-embedding-8b",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_LYCEUM_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("lyceum/"))


def test_lyceum_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LYCEUM_API_KEY", "lyceum-test-key")
    monkeypatch.delenv("LYCEUM_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("z-ai/glm-5.3-flash", "lyceum", "lyceum-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://lyceum.env.example/v1", "lyceum-env-key"),
        (
            "https://lyceum.internal.example/v1",
            "lyceum-explicit-key",
            "https://lyceum.internal.example/v1",
            "lyceum-explicit-key",
        ),
    ),
)
def test_lyceum_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("LYCEUM_API_KEY", "lyceum-env-key")
    monkeypatch.setenv("LYCEUM_API_BASE", "https://lyceum.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("lyceum", expected_api_key, expected_api_base)


def test_lyceum_api_base_routes_an_unprefixed_model_to_lyceum(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LYCEUM_API_KEY", "lyceum-env-key")

    model, provider, api_key, _ = get_llm_provider(model="z-ai/glm-5.3-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("z-ai/glm-5.3-flash", "lyceum", "lyceum-env-key")


def test_lyceum_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="lyceum-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer lyceum-test-key"
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Lyceum"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_lyceum_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="lyceum-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_lyceum_embedding_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="lyceum-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "qwen/qwen3-embedding-8b"
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


def test_lyceum_embedding_sends_extra_headers_as_http_headers():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        litellm.embedding(
            model=_EMBEDDING_MODEL,
            input=["Say hello"],
            api_key="lyceum-test-key",
            extra_headers={"X-Trace-Id": "trace-1"},
        )

    request: Final = route.calls.last.request
    assert json.loads(request.content) == {"model": "qwen/qwen3-embedding-8b", "input": ["Say hello"]}
    assert request.headers.get_list("x-trace-id") == ["trace-1"]
    assert request.headers.get_list("authorization") == ["Bearer lyceum-test-key"]


def test_lyceum_embedding_drops_non_text_extra_headers_under_drop_params():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        with pytest.raises(litellm.UnsupportedParamsError, match="X-Debug"):
            litellm.embedding(
                model=_EMBEDDING_MODEL,
                input=["Say hello"],
                api_key="lyceum-test-key",
                extra_headers={"X-Debug": True, "X-Trace-Id": "trace-1"},
            )
        litellm.embedding(
            model=_EMBEDDING_MODEL,
            input=["Say hello"],
            api_key="lyceum-test-key",
            extra_headers={"X-Debug": True, "X-Trace-Id": "trace-1"},
            drop_params=True,
        )

    request: Final = route.calls.last.request
    assert route.call_count == 1
    assert "x-debug" not in request.headers
    assert request.headers.get_list("x-trace-id") == ["trace-1"]


def test_lyceum_embedding_never_borrows_the_openai_like_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LYCEUM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_LIKE_API_KEY", "openai-like-secret")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        with pytest.raises(litellm.BadRequestError, match="Missing API Key"):
            litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"])

    assert route.call_count == 0


def test_lyceum_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="lyceum-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Lyceum"


@pytest.mark.asyncio
async def test_lyceum_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="lyceum-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Lyceum" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_lyceum_wildcard_lists_every_lyceum_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _LYCEUM_ROWS
    assert set(get_known_models_from_wildcard("lyceum/*")) == _LYCEUM_ROWS
