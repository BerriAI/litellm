import asyncio
import importlib
import json
from collections.abc import Iterator
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm import get_llm_provider
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


def test_get_llm_provider_hyperbolic():
    """Test that hyperbolic/ prefix returns the correct provider"""
    model, provider, _, _ = get_llm_provider(model="hyperbolic/deepseek-v3")
    assert provider == "hyperbolic"
    assert model == "deepseek-v3"


def test_hyperbolic_completion_call():
    """Test basic completion call structure for Hyperbolic"""
    # This is primarily a structure test since we don't have actual API keys
    litellm.set_verbose = True
    response = litellm.completion(
        model="hyperbolic/qwen-2.5-72b",
        messages=[{"role": "user", "content": "Hello!"}],
        mock_response="Hi there!",
    )
    assert response is not None


def test_hyperbolic_config_initialization():
    """Test that HyperbolicChatConfig initializes correctly"""
    from litellm.llms.hyperbolic.chat.transformation import HyperbolicChatConfig

    config = HyperbolicChatConfig()
    assert config.custom_llm_provider == "hyperbolic"


def test_hyperbolic_get_openai_compatible_provider_info():
    """Test API base and key handling"""
    from litellm.llms.hyperbolic.chat.transformation import HyperbolicChatConfig

    config = HyperbolicChatConfig()

    # Test custom API base
    custom_base = "https://custom.hyperbolic.com/v1"
    api_base, api_key = config.get_openai_compatible_provider_info(custom_base, "test-key")
    assert api_base == custom_base
    assert api_key == "test-key"


def test_hyperbolic_default_api_base_is_the_live_inference_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HYPERBOLIC_API_BASE", raising=False)

    _, _, _, api_base = get_llm_provider(model="hyperbolic/deepseek-v3")

    # https://hyperbolic.ai/docs/inference/overview.md, read 2026-12-07: api.hyperbolic.xyz/v1 is decommissioned (404)
    assert api_base == "https://api.hyperbolic.ai/inference/v1"


def test_hyperbolic_default_api_base_resolves_back_to_hyperbolic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HYPERBOLIC_API_BASE", raising=False)
    _, _, _, default_api_base = get_llm_provider(model="hyperbolic/deepseek-v3")

    model, provider, _, _ = get_llm_provider(model="deepseek-v3", api_base=default_api_base)

    assert (model, provider) == ("deepseek-v3", "hyperbolic")


def test_hyperbolic_in_provider_lists():
    """Test that hyperbolic is in all relevant provider lists"""
    from litellm.constants import (
        openai_compatible_providers,
        openai_text_completion_compatible_providers,
    )

    assert "hyperbolic" in openai_compatible_providers
    assert "hyperbolic" in openai_text_completion_compatible_providers


def test_hyperbolic_supported_params():
    """Test that supported OpenAI parameters are correctly configured"""
    from litellm.llms.hyperbolic.chat.transformation import HyperbolicChatConfig

    config = HyperbolicChatConfig()
    supported_params = config.get_supported_openai_params("hyperbolic/deepseek-v3")

    # Check for essential parameters
    assert "messages" in supported_params
    assert "model" in supported_params
    assert "stream" in supported_params
    assert "temperature" in supported_params
    assert "max_tokens" in supported_params
    assert "tools" in supported_params
    assert "tool_choice" in supported_params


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


def test_hyperbolic_retired_api_base_still_resolves_to_hyperbolic() -> None:
    model, provider, _, api_base = get_llm_provider(model="deepseek-v3", api_base="https://api.hyperbolic.xyz/v1")

    assert (model, provider, api_base) == ("deepseek-v3", "hyperbolic", "https://api.hyperbolic.xyz/v1")


@pytest.fixture
def local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def test_hyperbolic_current_model_is_priced_with_cheaper_cached_input(local_model_cost_map: None) -> None:
    # https://hyperbolic.ai/docs/inference/overview.md, read 2026-12-07: glm-5.3-flash is a current model ID
    model: Final = "hyperbolic/glm-5.3-flash"

    uncached_cost, output_cost = litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=1000)
    cached_cost, _ = litellm.cost_per_token(
        model=model, prompt_tokens=1000, completion_tokens=1000, cache_read_input_tokens=1000
    )

    assert 0 < cached_cost < uncached_cost
    assert output_cost > 0


def test_hyperbolic_current_model_is_marked_as_supporting_tools(local_model_cost_map: None) -> None:
    assert litellm.supports_function_calling(model="hyperbolic/kimi-k3") is True


@pytest.mark.parametrize(
    "api_base",
    ["https://api.hyperbolic.ai/inference/v1", "https://api.hyperbolic.xyz/v1"],
)
def test_hyperbolic_inferred_from_api_base_keeps_the_explicit_api_key(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "env-key")

    _, provider, dynamic_api_key, _ = get_llm_provider(model="glm-5.3-flash", api_base=api_base, api_key="caller-key")

    assert (provider, dynamic_api_key) == ("hyperbolic", "caller-key")


@pytest.mark.parametrize(
    "api_base",
    ["https://api.hyperbolic.ai/inference/v1", "https://api.hyperbolic.ai:443/inference/v1"],
)
def test_hyperbolic_env_api_key_is_attached_on_the_default_https_origin(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "env-key")

    _, provider, dynamic_api_key, _ = get_llm_provider(model="glm-5.3-flash", api_base=api_base)

    assert (provider, dynamic_api_key) == ("hyperbolic", "env-key")


@pytest.mark.parametrize(
    "api_base",
    ["http://api.hyperbolic.ai/inference/v1", "https://api.hyperbolic.ai:8443/inference/v1"],
)
def test_hyperbolic_is_not_inferred_off_the_default_https_origin(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "env-key")

    _, provider, dynamic_api_key, _ = get_llm_provider(model="glm-5.3-flash", api_base=api_base)

    assert (provider, dynamic_api_key) == (None, None)


@pytest.mark.parametrize("stream_options", [{"include_usage": True}, {"include_usage": False}])
def test_hyperbolic_stream_request_carries_stream_options_and_the_completion_token_cap(
    respx_mock: respx.MockRouter, stream_options: dict[str, bool]
) -> None:
    messages: Final = [{"role": "user", "content": "hi"}]
    route: Final = respx_mock.post("https://api.hyperbolic.ai/inference/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n"
        )
    )

    list(
        litellm.completion(
            model="hyperbolic/glm-5.3-flash",
            messages=messages,
            stream=True,
            stream_options=stream_options,
            max_completion_tokens=50,
            api_key="-".join(("test", "key")),
        )
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "glm-5.3-flash",
        "messages": messages,
        "stream": True,
        "stream_options": stream_options,
        "max_tokens": 50,
    }
