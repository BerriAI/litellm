import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://vuto.ai/v2"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "vuto/vuto-2"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_vuto",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "vuto-2",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello from Vuto",
                "reasoning_content": "Respond concisely",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 25,
        "total_tokens": 125,
        "prompt_tokens_details": {"cached_tokens": 40},
    },
}
_ROOT: Final = Path(litellm.__file__).parent.parent
_COST_MAP: Final = json.loads((_ROOT / "model_prices_and_context_window.json").read_text())
_BACKUP_COST_MAP: Final = json.loads(
    (_ROOT / "litellm" / "model_prices_and_context_window_backup.json").read_text()
)


def test_vuto_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VUTO_API_KEY", "vuto-test-key")
    monkeypatch.delenv("VUTO_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("vuto-2", "vuto", "vuto-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://vuto.env.example/v2", "vuto-env-key"),
        (
            "https://vuto.explicit.example/v2",
            "vuto-explicit-key",
            "https://vuto.explicit.example/v2",
            "vuto-explicit-key",
        ),
    ),
)
def test_vuto_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("VUTO_API_KEY", "vuto-env-key")
    monkeypatch.setenv("VUTO_API_BASE", "https://vuto.env.example/v2")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("vuto", expected_api_key, expected_api_base)


def test_vuto_api_base_routes_unprefixed_model_to_vuto(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VUTO_API_KEY", "vuto-env-key")

    model, provider, api_key, _ = get_llm_provider(model="vuto-2", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("vuto-2", "vuto", "vuto-env-key")


def test_vuto_chat_completion_request():
    with respx.mock() as mock:
        route = mock.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="vuto-test-key",
        )

    assert route.called
    assert response.choices[0].message.content == "Hello from Vuto"
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "vuto-2"
    assert route.calls[0].request.headers["authorization"] == "Bearer vuto-test-key"


def test_vuto_cost_map_and_backup_match():
    assert _CHAT_MODEL in _COST_MAP
    assert _COST_MAP[_CHAT_MODEL] == _BACKUP_COST_MAP[_CHAT_MODEL]
    row = _COST_MAP[_CHAT_MODEL]
    assert row["litellm_provider"] == "vuto"
    assert row["input_cost_per_token"] == 1e-06
    assert row["cache_read_input_token_cost"] == 3e-08
    assert row["output_cost_per_token"] == 4e-06
    assert row["max_input_tokens"] == 524288
    assert row["max_output_tokens"] == 16384
