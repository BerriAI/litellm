import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

_DEFAULT_API_BASE: Final = "https://api.sparkray.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL_ID: Final = "deepseek/v4.1-flash/chat"
_CHAT_MODEL: Final = f"sparkray/{_CHAT_MODEL_ID}"
_EMBEDDING_MODEL_ID: Final = "openai/text-embedding-3-small/embedding"
_EMBEDDING_MODEL: Final = f"sparkray/{_EMBEDDING_MODEL_ID}"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_sparkray",
    "object": "chat.completion",
    "created": 1_798_000_000,
    "model": _CHAT_MODEL_ID,
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello from SparkRay",
                "reasoning_content": "Greet the user",
            },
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
_RESPONSES_BODY: Final = {
    "id": "resp_sparkray",
    "object": "response",
    "created_at": 1_798_000_000,
    "model": _CHAT_MODEL_ID,
    "status": "completed",
    "output": [
        {
            "id": "msg_sparkray",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello from SparkRay", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
}
_MESSAGES_BODY: Final = {
    "id": "msg_sparkray",
    "type": "message",
    "role": "assistant",
    "model": _CHAT_MODEL_ID,
    "content": [{"type": "text", "text": "Hello from SparkRay"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 3},
}
_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": _EMBEDDING_MODEL_ID,
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_SPARKRAY_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("sparkray/"))


def test_sparkray_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKRAY_API_KEY", "sk-sr-test-key")
    monkeypatch.delenv("SPARKRAY_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == (_CHAT_MODEL_ID, "sparkray", "sk-sr-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://sparkray.env.example/v1", "sk-sr-env-key"),
        (
            "https://sparkray.internal.example/v1",
            "sk-sr-explicit-key",
            "https://sparkray.internal.example/v1",
            "sk-sr-explicit-key",
        ),
    ),
)
def test_sparkray_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
) -> None:
    monkeypatch.setenv("SPARKRAY_API_KEY", "sk-sr-env-key")
    monkeypatch.setenv("SPARKRAY_API_BASE", "https://sparkray.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("sparkray", expected_api_key, expected_api_base)


def test_sparkray_api_base_routes_unprefixed_model_to_sparkray(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKRAY_API_KEY", "sk-sr-env-key")

    unprefixed_model = "alibaba/qwen-4-max/chat"
    model, provider, api_key, _ = get_llm_provider(model=unprefixed_model, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (unprefixed_model, "sparkray", "sk-sr-env-key")


def test_sparkray_chat_completion_preserves_multi_slash_model_id() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="sk-sr-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer sk-sr-test-key"
    assert body["model"] == _CHAT_MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from SparkRay"
    assert response.choices[0].message.reasoning_content == "Greet the user"


@pytest.mark.usefixtures("local_model_cost_map")
def test_sparkray_chat_cost_bills_cached_prompt_tokens_at_cached_rate() -> None:
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="sk-sr-test-key",
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_sparkray_embedding_request_and_cost() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="sk-sr-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _EMBEDDING_MODEL_ID
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


def test_sparkray_responses_request_is_sent_natively() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSES_BODY)
        response: Final = litellm.responses(
            model=_CHAT_MODEL,
            input="Say hello",
            api_key="sk-sr-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer sk-sr-test-key"
    assert body["model"] == _CHAT_MODEL_ID
    assert response.output[0].content[0].text == "Hello from SparkRay"


@pytest.mark.asyncio
async def test_sparkray_anthropic_messages_request_is_sent_natively() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(200, json=_MESSAGES_BODY)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="sk-sr-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer sk-sr-test-key"
    assert body["model"] == _CHAT_MODEL_ID
    assert body["max_tokens"] == 32
    assert response["content"][0]["text"] == "Hello from SparkRay"


@pytest.mark.usefixtures("local_model_cost_map")
def test_sparkray_wildcard_lists_every_sparkray_row() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _SPARKRAY_ROWS
    assert set(get_known_models_from_wildcard("sparkray/*")) == _SPARKRAY_ROWS
