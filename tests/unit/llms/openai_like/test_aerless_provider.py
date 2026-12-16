"""
Unit tests for the Aerless OpenAI-like provider.
"""

import json
import os
import sys
from typing import Final

import respx

import litellm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

AERLESS_BASE_URL: Final = "https://api.aerless.ai/v1"


def _get_config():
    provider = JSONProviderRegistry.get("aerless")
    assert provider is not None
    return create_config_class(provider)()


def test_aerless_provider_registered():
    provider = JSONProviderRegistry.get("aerless")
    assert provider is not None
    assert provider.base_url == AERLESS_BASE_URL
    assert provider.api_key_env == "AERLESS_API_KEY"
    assert provider.api_base_env == "AERLESS_API_BASE"


def test_aerless_resolves_env_api_key_and_base(monkeypatch):
    config = _get_config()
    monkeypatch.setenv("AERLESS_API_KEY", "test-key")
    monkeypatch.delenv("AERLESS_API_BASE", raising=False)
    assert config.get_openai_compatible_provider_info(None, None) == (AERLESS_BASE_URL, "test-key")
    monkeypatch.setenv("AERLESS_API_BASE", "https://example.test/v1")
    api_base, _ = config.get_openai_compatible_provider_info(None, None)
    assert api_base == "https://example.test/v1"


def test_aerless_chat_completion_hits_chat_completions_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{AERLESS_BASE_URL}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen4-35b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
        response = litellm.completion(
            model="aerless/qwen4-35b",
            messages=[{"role": "user", "content": "hello"}],
            api_key="test-key",
        )
    assert response.choices[0].message.content == "hi"
    body = json.loads(route.calls.last.request.content)
    assert body["model"] == "qwen4-35b"
    assert route.calls.last.request.headers["authorization"] == "Bearer test-key"


def test_aerless_cost_map_rows(local_model_cost_map: None) -> None:
    rows: Final = {k: v for k, v in litellm.model_cost.items() if k.startswith("aerless/")}
    assert rows
    for row in rows.values():
        assert row["litellm_provider"] == "aerless"
        assert row["mode"] == "chat"
        assert row["source"].startswith("https://aerless.ai/models/")
        assert row["input_cost_per_token"] > 0 and row["output_cost_per_token"] > 0
