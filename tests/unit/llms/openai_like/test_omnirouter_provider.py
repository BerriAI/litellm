"""Offline coverage for OmniRouter Chat Completions and provider discovery."""
import json
from pathlib import Path

import litellm
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.types.utils import LlmProviders


def test_omnirouter_provider() -> None:
    name = "omnirouter"
    assert LlmProviders.OMNIROUTER.value == name
    config = JSONProviderRegistry.get(name)
    assert config is not None
    assert config.base_url == "https://omnirouter.omniailabg.com/v1"
    assert config.api_key_env == "OMNI_API_KEY"
    assert not JSONProviderRegistry.supports_responses_api(name)
    assert not JSONProviderRegistry.supports_embeddings(name)
    assert name in litellm.openai_compatible_providers


def test_omnirouter_catalog() -> None:
    root = Path(litellm.__file__).parent
    prices = json.loads((root / "model_prices_and_context_window_backup.json").read_text(encoding="utf-8"))
    rows = {k: v for k, v in prices.items() if k.startswith("omnirouter/")}
    assert "omnirouter/deepseek-v4-pro" in rows
    for key, row in rows.items():
        model, provider, *_ = litellm.get_llm_provider(model=key)
        assert (model, provider) == (key.split("/", 1)[1], "omnirouter")
        assert row["mode"] == "chat"
        assert row["litellm_provider"] == provider
        assert row["max_output_tokens"] == 32000
        assert 0 < row["cache_read_input_token_cost"] < row["input_cost_per_token"] <= row["output_cost_per_token"]
