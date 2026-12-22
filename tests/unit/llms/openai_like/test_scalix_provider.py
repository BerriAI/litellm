"""Unit tests for Scalix AI OpenAI-compatible provider registration."""

import json
from pathlib import Path

from litellm.constants import openai_compatible_providers
from litellm.types.utils import LlmProviders


def test_scalix_provider_registered():
    assert LlmProviders.SCALIX.value == "scalix"
    assert "scalix" in openai_compatible_providers

    providers = json.loads(
        Path("litellm/llms/openai_like/providers.json").read_text(encoding="utf-8")
    )
    cfg = providers["scalix"]
    assert cfg["base_url"] == "https://api.scalix.world/v1"
    assert cfg["api_key_env"] == "SCALIX_API_KEY"
    assert cfg["api_base_env"] == "SCALIX_API_BASE"


def test_scalix_free_model_in_price_map():
    prices = json.loads(
        Path("model_prices_and_context_window.json").read_text(encoding="utf-8")
    )
    entry = prices["scalix/scalix-auto/free"]
    assert entry["litellm_provider"] == "scalix"
    assert entry["mode"] == "chat"
    assert entry["input_cost_per_token"] == 0.0
    assert entry["output_cost_per_token"] == 0.0
