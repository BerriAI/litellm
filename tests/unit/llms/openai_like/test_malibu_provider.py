import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.malibu.tech/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_malibu",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek/deepseek-v4.1-flash-uncensored",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Malibu"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
MALIBU_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("malibu/")))


def test_malibu_provider_resolution_preserves_nested_model_slug(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MALIBU_API_KEY", "mp-env-key")
    monkeypatch.delenv("MALIBU_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="malibu/deepseek/deepseek-v4.1-flash-uncensored",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "deepseek/deepseek-v4.1-flash-uncensored"
    assert provider == "malibu"
    assert api_key == "mp-env-key"
    assert api_base == _DEFAULT_API_BASE


def test_malibu_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MALIBU_API_KEY", "mp-env-key")
    monkeypatch.setenv("MALIBU_API_BASE", "https://malibu.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="malibu/zai-org/glm-5.3-flash-uncensored",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "malibu"
    assert api_base == "https://malibu.env.example/v1"


def test_malibu_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MALIBU_API_KEY", "mp-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="claude-sonnet-5-5",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "claude-sonnet-5-5"
    assert provider == "malibu"
    assert api_key == "mp-env-key"
    assert api_base == _DEFAULT_API_BASE


def test_malibu_chat_completion_request_maps_max_completion_tokens():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="malibu/deepseek/deepseek-v4.1-flash-uncensored",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="mp-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer mp-test-key"
    assert body["model"] == "deepseek/deepseek-v4.1-flash-uncensored"
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert response.choices[0].message.content == "Hello from Malibu"


def test_malibu_missing_key_rejects_before_openai_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MALIBU_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError, match="MALIBU_API_KEY"):
            litellm.completion(
                model="malibu/deepseek/deepseek-v4.1-flash",
                messages=[{"role": "user", "content": "Hello"}],
            )
    assert route.call_count == 0


def test_malibu_models_registered_and_maps_match_backup():
    from litellm.utils import get_valid_models

    assert MALIBU_MODELS
    assert set(litellm.models_by_provider["malibu"]) == set(MALIBU_MODELS)
    assert set(MALIBU_MODELS) <= set(get_valid_models(custom_llm_provider="malibu"))

    pkg_dir: Final = Path(litellm.__file__).parent
    root_dir: Final = pkg_dir.parent
    cost_map: Final = json.loads((root_dir / "model_prices_and_context_window.json").read_text())
    cost_backup: Final = json.loads((pkg_dir / "model_prices_and_context_window_backup.json").read_text())
    malibu_rows: Final = {k: v for k, v in cost_map.items() if k.startswith("malibu/")}
    assert tuple(sorted(malibu_rows)) == MALIBU_MODELS
    assert malibu_rows == {k: cost_backup[k] for k in malibu_rows}

    endpoints: Final = json.loads((root_dir / "provider_endpoints_support.json").read_text())["providers"]["malibu"]
    endpoints_backup: Final = json.loads(
        (pkg_dir / "provider_endpoints_support_backup.json").read_text()
    )["providers"]["malibu"]
    assert endpoints == endpoints_backup
    assert endpoints["endpoints"]["chat_completions"] is True
