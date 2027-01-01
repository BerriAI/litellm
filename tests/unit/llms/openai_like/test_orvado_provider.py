import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://orvado.dev/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "orvado/gpt-6.1-sol"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_orvado",
    "object": "chat.completion",
    "created": 1_798_000_000,
    "model": "gpt-6.1-sol",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Orvado"},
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
_ORVADO_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("orvado/"))


def test_orvado_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ORVADO_API_KEY", "orvado-test-key")
    monkeypatch.delenv("ORVADO_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("gpt-6.1-sol", "orvado", "orvado-test-key")
    assert api_base == _DEFAULT_API_BASE


def test_orvado_api_base_routes_unprefixed_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ORVADO_API_KEY", "orvado-env-key")

    model, provider, api_key, _ = get_llm_provider(model="gpt-6.1-sol", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("gpt-6.1-sol", "orvado", "orvado-env-key")


def test_orvado_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="orvado-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer orvado-test-key"
    assert body["model"] == "gpt-6.1-sol"
    assert response.choices[0].message.content == "Hello from Orvado"


@pytest.mark.usefixtures("local_model_cost_map")
def test_orvado_chat_cost_bills_cached_prompt_tokens():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="orvado-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_orvado_wildcard_lists_every_orvado_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _ORVADO_ROWS
    assert set(get_known_models_from_wildcard("orvado/*")) == _ORVADO_ROWS
