import json
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import LlmProviders

_DEFAULT_API_BASE: Final = "https://api.gptcoming.cn/v1"
_CHAT_MODEL: Final = "aicoming/deepseek-v4.1-flash"
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_AICOMING_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("aicoming/"))


def test_aicoming_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AICOMING_API_KEY", "aicoming-test-key")
    monkeypatch.delenv("AICOMING_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("deepseek-v4.1-flash", "aicoming", "aicoming-test-key")
    assert api_base == _DEFAULT_API_BASE


def test_aicoming_provider_enum_and_env_base_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AICOMING_API_KEY", "aicoming-test-key")
    monkeypatch.setenv("AICOMING_API_BASE", "https://custom.example.com/v1")

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert LlmProviders.AICOMING.value == "aicoming"
    assert (model, provider, api_key, api_base) == (
        "deepseek-v4.1-flash",
        "aicoming",
        "aicoming-test-key",
        "https://custom.example.com/v1",
    )


def test_aicoming_cost_map_rows_present():
    assert _CHAT_MODEL in _AICOMING_ROWS
    assert len(_AICOMING_ROWS) == 8
    for name in _AICOMING_ROWS:
        row = _COST_MAP_ROWS[name]
        assert row["litellm_provider"] == "aicoming"
        assert row["mode"] == "chat"
        assert row["input_cost_per_token"] > 0
        assert row["output_cost_per_token"] > 0
