import json
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://wormgpt.app/v1"
_CHAT_MODEL: Final = "wormgpt/wormgpt-line-v8"
_VISION_MODEL: Final = "wormgpt/wormgpt-vision"
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_WORMGPT_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("wormgpt/"))


def test_wormgpt_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WORMGPT_API_KEY", "wormgpt-test-key")
    monkeypatch.delenv("WORMGPT_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("wormgpt-line-v8", "wormgpt", "wormgpt-test-key")
    assert api_base == _DEFAULT_API_BASE


def test_wormgpt_credentials_prefer_explicit_values_then_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WORMGPT_API_KEY", "wormgpt-env-key")
    monkeypatch.setenv("WORMGPT_API_BASE", "https://wormgpt.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (provider, api_key, api_base) == ("wormgpt", "wormgpt-env-key", "https://wormgpt.env.example/v1")


def test_wormgpt_api_base_routes_an_unprefixed_model_to_wormgpt(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WORMGPT_API_KEY", "wormgpt-env-key")

    model, provider, api_key, _ = get_llm_provider(model="wormgpt-line-v8", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("wormgpt-line-v8", "wormgpt", "wormgpt-env-key")


@pytest.mark.usefixtures("local_model_cost_map")
def test_wormgpt_cost_map_rows_cover_every_published_line():
    expected = {
        "wormgpt/wormgpt-line-v1", "wormgpt/wormgpt-line-v2", "wormgpt/wormgpt-line-v3",
        "wormgpt/wormgpt-line-v4", "wormgpt/wormgpt-line-v5", "wormgpt/wormgpt-line-v6",
        "wormgpt/wormgpt-line-v7", "wormgpt/wormgpt-line-v8", "wormgpt/wormgpt-vision",
    }
    assert _WORMGPT_ROWS == expected

    v8 = _COST_MAP_ROWS["wormgpt/wormgpt-line-v8"]
    assert v8["input_cost_per_token"] == pytest.approx(2.45 / 1_000_000)
    assert v8["output_cost_per_token"] == pytest.approx(4.9 / 1_000_000)
    assert v8["max_input_tokens"] == 1_000_000
    assert v8["max_output_tokens"] == 131_072
    assert v8["litellm_provider"] == "wormgpt"
    assert v8["supports_function_calling"] is True
    assert v8["supports_reasoning"] is True

    # V7's per-line `tools` flag is false in the host's own catalog; vision carries no tools.
    assert _COST_MAP_ROWS["wormgpt/wormgpt-line-v7"]["supports_function_calling"] is False
    vision = _COST_MAP_ROWS["wormgpt/wormgpt-vision"]
    assert vision["supports_vision"] is True
    # Vision is metered per image credit: no token prices are invented for it.
    assert "input_cost_per_token" not in vision and "output_cost_per_token" not in vision


def test_wormgpt_wildcard_lists_every_wormgpt_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _WORMGPT_ROWS
    assert set(get_known_models_from_wildcard("wormgpt/*")) == _WORMGPT_ROWS
