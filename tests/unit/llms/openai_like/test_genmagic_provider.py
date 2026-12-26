import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://genmagic.co/api/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "genmagic/google/gemini-3.5-flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_genmagic",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "google/gemini-3.5-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from GenMagic", "reasoning_content": "Say hi"},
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
_GENMAGIC_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("genmagic/"))


def test_genmagic_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GENMAGIC_API_KEY", "genmagic-test-key")
    monkeypatch.delenv("GENMAGIC_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("google/gemini-3.5-flash", "genmagic", "genmagic-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://genmagic.env.example/v1", "genmagic-env-key"),
        (
            "https://genmagic.internal.example/v1",
            "genmagic-explicit-key",
            "https://genmagic.internal.example/v1",
            "genmagic-explicit-key",
        ),
    ),
)
def test_genmagic_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("GENMAGIC_API_KEY", "genmagic-env-key")
    monkeypatch.setenv("GENMAGIC_API_BASE", "https://genmagic.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("genmagic", expected_api_key, expected_api_base)


def test_genmagic_api_base_routes_an_unprefixed_model_to_genmagic(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GENMAGIC_API_KEY", "genmagic-env-key")

    model, provider, api_key, _ = get_llm_provider(model="google/gemini-3.5-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("google/gemini-3.5-flash", "genmagic", "genmagic-env-key")


def test_genmagic_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="genmagic-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer genmagic-test-key"
    assert body["model"] == "google/gemini-3.5-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from GenMagic"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_genmagic_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="genmagic-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_genmagic_wildcard_lists_every_genmagic_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _GENMAGIC_ROWS
    assert set(get_known_models_from_wildcard("genmagic/*")) == _GENMAGIC_ROWS
