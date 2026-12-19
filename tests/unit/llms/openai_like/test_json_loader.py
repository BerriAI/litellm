"""
Tests for Crusoe provider integration
"""

import asyncio
import importlib
import os
from unittest import mock

from typing import Final

import pytest

import litellm
from litellm.llms.openai_like.json_loader import SimpleProviderConfig
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

CRUSOE_API_BASE = "https://api.inference.crusoecloud.com/v1"


def test_crusoe_json_registry():
    """Test CrusoeChatConfig is loaded from JSON provider registry"""
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    assert JSONProviderRegistry.exists("crusoe")
    config = JSONProviderRegistry.get("crusoe")
    assert config is not None
    assert config.base_url == CRUSOE_API_BASE
    assert config.api_key_env == "CRUSOE_API_KEY"
    assert config.api_base_env == "CRUSOE_API_BASE"


def test_crusoe_get_openai_compatible_provider_info():
    """Test Crusoe provider info retrieval"""
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = create_config_class(JSONProviderRegistry.get("crusoe"))()

    # Test with default values (no env vars set)
    with mock.patch.dict(os.environ, {}, clear=True):
        api_base, api_key = config.get_openai_compatible_provider_info(None, None)
        assert api_base == CRUSOE_API_BASE
        assert api_key is None

    # Test with environment variables
    with mock.patch.dict(
        os.environ,
        {
            "CRUSOE_API_KEY": "test-key",
            "CRUSOE_API_BASE": "https://custom.crusoecloud.com/v1",
        },
    ):
        api_base, api_key = config.get_openai_compatible_provider_info(None, None)
        assert api_base == "https://custom.crusoecloud.com/v1"
        assert api_key == "test-key"

    # Test with explicit parameters (should override env vars)
    with mock.patch.dict(
        os.environ,
        {
            "CRUSOE_API_KEY": "env-key",
            "CRUSOE_API_BASE": "https://env.crusoecloud.com/v1",
        },
    ):
        api_base, api_key = config.get_openai_compatible_provider_info("https://param.crusoecloud.com/v1", "param-key")
        assert api_base == "https://param.crusoecloud.com/v1"
        assert api_key == "param-key"


_ROUTED_BY_MODEL: Final = SimpleProviderConfig(
    "routed",
    {
        "base_url": "https://api.example.com/v1",
        "api_key_env": "ROUTED_API_KEY",
        "supported_endpoints": ["/v1/chat/completions"],
        "model_supported_endpoints": {
            "claude-*": ["/v1/messages"],
            "claude-opus-*": ["/v1/messages", "/v1/responses"],
            "claude-opus-legacy": [],
            "gpt-5": ["/v1/responses"],
        },
    },
)


@pytest.mark.parametrize(
    ("model", "endpoint", "served"),
    [
        pytest.param("routed/claude-sonnet-9", "/v1/messages", True, id="prefix_key_covers_an_unlisted_model"),
        pytest.param("claude-sonnet-9", "/v1/messages", True, id="model_without_the_provider_prefix"),
        pytest.param("routed/claude-sonnet-9", "/v1/responses", False, id="prefix_key_adds_only_its_endpoints"),
        pytest.param("routed/claude-opus-9", "/v1/responses", True, id="longest_prefix_key_wins"),
        pytest.param("routed/claude-opus-legacy", "/v1/messages", False, id="exact_key_wins_over_prefix_keys"),
        pytest.param("routed/gpt-5", "/v1/responses", True, id="exact_key"),
        pytest.param("routed/gpt-5-mini", "/v1/responses", False, id="exact_key_is_not_a_prefix"),
        pytest.param("routed/my-claude-9", "/v1/messages", False, id="prefix_must_start_the_name"),
        pytest.param(None, "/v1/messages", False, id="no_model"),
        pytest.param("routed/claude-opus-legacy", "/v1/chat/completions", True, id="provider_endpoints_still_apply"),
    ],
)
def test_model_supported_endpoints_match_exact_names_then_the_longest_prefix(
    model: str | None, endpoint: str, served: bool
):
    assert _ROUTED_BY_MODEL.serves_endpoint(model, endpoint) is served


def test_get_llm_provider_crusoe():
    """Test that get_llm_provider correctly identifies Crusoe"""
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    # Test with crusoe/model-name format
    model, provider, api_key, api_base = get_llm_provider("crusoe/meta-llama/Llama-3.3-70B-Instruct")
    assert model == "meta-llama/Llama-3.3-70B-Instruct"
    assert provider == "crusoe"


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function", autouse=True)
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}
