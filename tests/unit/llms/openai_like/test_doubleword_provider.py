import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.doubleword.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "doubleword/deepseek-ai/DeepSeek-V4.1-Flash-1017"
_EMBEDDING_MODEL: Final = "doubleword/Qwen/Qwen3-Embedding-8B"
_USAGE: Final = {
    "prompt_tokens": 10,
    "completion_tokens": 3,
    "total_tokens": 13,
    "prompt_tokens_details": {"cached_tokens": 4},
}


def _chat_completion(service_tier: str | None = None) -> dict[str, object]:
    return {
        "id": "chatcmpl_doubleword",
        "object": "chat.completion",
        "created": 1_790_000_000,
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Doubleword", "reasoning_content": "Say hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": _USAGE,
        **({"service_tier": service_tier} if service_tier else {}),
    }


_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "Qwen/Qwen3-Embedding-8B",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_DOUBLEWORD_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("doubleword/"))


def test_doubleword_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "doubleword-test-key")
    monkeypatch.delenv("DOUBLEWORD_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "doubleword", "doubleword-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://doubleword.env.example/v1", "doubleword-env-key"),
        (
            "https://doubleword.internal.example/v1",
            "doubleword-explicit-key",
            "https://doubleword.internal.example/v1",
            "doubleword-explicit-key",
        ),
    ),
)
def test_doubleword_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "doubleword-env-key")
    monkeypatch.setenv("DOUBLEWORD_API_BASE", "https://doubleword.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("doubleword", expected_api_key, expected_api_base)


def test_doubleword_api_base_routes_an_unprefixed_model_to_doubleword(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "doubleword-env-key")

    model, provider, api_key, _ = get_llm_provider(
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017", api_base=_DEFAULT_API_BASE
    )

    assert (model, provider, api_key) == ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "doubleword", "doubleword-env-key")


def test_doubleword_chat_completion_request_passes_service_tier_through():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion("flex"))
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            service_tier="flex",
            api_key="doubleword-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer doubleword-test-key"
    assert body["model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert body["service_tier"] == "flex"
    assert response.choices[0].message.content == "Hello from Doubleword"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(("service_tier", "rate_suffix"), ((None, ""), ("flex", "_flex")))
def test_doubleword_chat_cost_uses_the_rate_of_the_served_tier(service_tier: str | None, rate_suffix: str):
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion(service_tier))
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="doubleword-test-key",
            **({"service_tier": service_tier} if service_tier else {}),
        )

    expected: Final = (
        6 * row[f"input_cost_per_token{rate_suffix}"]
        + 4 * row[f"cache_read_input_token_cost{rate_suffix}"]
        + 3 * row[f"output_cost_per_token{rate_suffix}"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_doubleword_flex_rates_are_below_the_realtime_rates():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]

    assert row["input_cost_per_token_flex"] < row["input_cost_per_token"]
    assert row["output_cost_per_token_flex"] < row["output_cost_per_token"]
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_doubleword_embedding_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="doubleword-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "Qwen/Qwen3-Embedding-8B"
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_doubleword_wildcard_lists_every_doubleword_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _DOUBLEWORD_ROWS
    assert set(get_known_models_from_wildcard("doubleword/*")) == _DOUBLEWORD_ROWS
