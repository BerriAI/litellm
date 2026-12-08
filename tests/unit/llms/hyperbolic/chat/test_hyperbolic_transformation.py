import asyncio
import importlib
from typing import Final

import httpx
import pytest

import litellm
from litellm import get_llm_provider
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


def test_get_llm_provider_hyperbolic():
    """Test that hyperbolic/ prefix returns the correct provider"""
    model, provider, _, _ = get_llm_provider(model="hyperbolic/deepseek-v3")
    assert provider == "hyperbolic"
    assert model == "deepseek-v3"


def test_get_llm_provider_detects_hyperbolic_from_default_api_base():
    from litellm.llms.hyperbolic.chat.transformation import HyperbolicChatConfig

    default_api_base, _ = HyperbolicChatConfig().get_openai_compatible_provider_info(None, None)
    model, provider, _, api_base = get_llm_provider(model="deepseek-v3", api_base=default_api_base)
    assert (model, provider, api_base) == ("deepseek-v3", "hyperbolic", default_api_base)


def test_get_llm_provider_keeps_legacy_hyperbolic_api_base_on_hyperbolic(monkeypatch):
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    legacy_api_base = "https://api.hyperbolic.xyz/v1"
    model, provider, api_key, api_base = get_llm_provider(model="gpt-4o", api_base=legacy_api_base)
    assert (model, provider, api_key, api_base) == ("gpt-4o", "hyperbolic", "hyperbolic-env-key", legacy_api_base)


def test_get_llm_provider_hyperbolic_api_base_prefers_explicit_api_key(monkeypatch):
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    _, provider, api_key, _ = get_llm_provider(
        model="deepseek-v3", api_base="https://api.hyperbolic.ai/inference/v1", api_key="caller-key"
    )
    assert (provider, api_key) == ("hyperbolic", "caller-key")


@pytest.mark.parametrize("api_base", ["http://api.hyperbolic.ai/inference/v1", "HTTP://api.hyperbolic.xyz/v1"])
def test_get_llm_provider_rejects_plaintext_hyperbolic_api_base(monkeypatch, api_base):
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    with pytest.raises(litellm.exceptions.BadRequestError, match="Hyperbolic api_base must use https"):
        get_llm_provider(model="deepseek-v3", api_base=api_base)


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

    # Test default API base
    api_base, api_key = config.get_openai_compatible_provider_info(None, None)
    assert api_base == "https://api.hyperbolic.ai/inference/v1"
    # api_key may be set from environment, so we don't test for None

    # Test custom API base
    custom_base = "https://custom.hyperbolic.com/v1"
    api_base, api_key = config.get_openai_compatible_provider_info(custom_base, "test-key")
    assert api_base == custom_base
    assert api_key == "test-key"


def test_hyperbolic_in_provider_lists():
    """Test that hyperbolic is in all relevant provider lists"""
    from litellm.constants import (
        openai_compatible_endpoints,
        openai_compatible_providers,
        openai_text_completion_compatible_providers,
    )

    assert "hyperbolic" in openai_compatible_providers
    assert "hyperbolic" in openai_text_completion_compatible_providers
    assert "https://api.hyperbolic.ai/inference/v1" in openai_compatible_endpoints
    assert "https://api.hyperbolic.xyz/v1" in openai_compatible_endpoints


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


@pytest.mark.parametrize("model", ["deepseek-v3", "hyperbolic/deepseek-v3"])
@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.hyperbolic.ai:8443/inference/v1",
        "https://api.hyperbolic.ai/inference/v1/../../v2/ssh-keys",
        "https://api.hyperbolic.ai/inference/v1?x=1",
        "https://api.hyperbolic.ai/inference/v1#x",
        "https://api.hyperbolic.ai/inference/v1?",
        "https://user@api.hyperbolic.ai/inference/v1",
        "https://api.hyperbolic.ai/inference/v1/%2e%2e/x",
        "https://api.hyperbolic.xyz/v1/extra",
    ],
)
def test_get_llm_provider_hyperbolic_withholds_stored_key_from_non_canonical_api_base(
    monkeypatch: pytest.MonkeyPatch, model: str, api_base: str
) -> None:
    _assert_stored_key_withheld(monkeypatch, model, api_base)


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.hyperbolic.ai./inference/v1",
        "https://api%2ehyperbolic.ai/inference/v1",
        "http://localhost:8080/v1",
    ],
)
def test_get_llm_provider_hyperbolic_prefix_withholds_stored_key_from_other_host(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    _assert_stored_key_withheld(monkeypatch, "hyperbolic/deepseek-v3", api_base)


def _assert_stored_key_withheld(monkeypatch: pytest.MonkeyPatch, model: str, api_base: str) -> None:
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    _, provider, api_key, resolved = get_llm_provider(model=model, api_base=api_base)
    assert (provider, api_key, resolved) == ("hyperbolic", None, api_base)
    _, provider, api_key, resolved = get_llm_provider(model=model, api_base=api_base, api_key="caller-key")
    assert (provider, api_key, resolved) == ("hyperbolic", "caller-key", api_base)


@pytest.mark.parametrize(
    "api_base",
    [
        "http://api.hyperbolic.ai/inference/v1",
        "http://api.hyperbolic.ai./inference/v1",
        "http://api%2ehyperbolic.ai/inference/v1",
    ],
)
def test_get_llm_provider_rejects_plaintext_hyperbolic_api_base_with_provider_prefix(monkeypatch, api_base):
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    with pytest.raises(litellm.exceptions.BadRequestError, match="Hyperbolic api_base must use https"):
        get_llm_provider(model="hyperbolic/deepseek-v3", api_base=api_base, api_key="caller-key")


def test_get_llm_provider_hyperbolic_env_api_base_uses_stored_key(monkeypatch):
    api_base = "http://localhost:8080/v1"
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    monkeypatch.setenv("HYPERBOLIC_API_BASE", api_base)
    _, provider, api_key, resolved = get_llm_provider(model="hyperbolic/deepseek-v3")
    assert (provider, api_key, resolved) == ("hyperbolic", "hyperbolic-env-key", api_base)


def _capture_outbound_requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    sent: Final[list[tuple[str, str | None]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(404, json={"error": "not found"})

    monkeypatch.setattr(litellm, "client_session", httpx.Client(transport=httpx.MockTransport(handler)))
    return sent


@pytest.mark.parametrize(
    ("stored_key", "global_key", "api_base"),
    [
        (None, None, None),
        ("hyperbolic-env-key", None, "http://localhost:8080/v1"),
        (None, "global-key", "http://localhost:8080/v1"),
    ],
)
def test_hyperbolic_completion_without_usable_key_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, stored_key: str | None, global_key: str | None, api_base: str | None
) -> None:
    monkeypatch.delenv("HYPERBOLIC_API_KEY", raising=False)
    if stored_key:
        monkeypatch.setenv("HYPERBOLIC_API_KEY", stored_key)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")
    monkeypatch.setattr(litellm, "api_key", global_key)
    sent: Final = _capture_outbound_requests(monkeypatch)
    with pytest.raises(litellm.exceptions.AuthenticationError, match="pass api_key"):
        litellm.completion(
            model="hyperbolic/deepseek-v3", messages=[{"role": "user", "content": "hi"}], api_base=api_base
        )
    assert sent == []


def test_hyperbolic_completion_sends_global_key_to_default_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HYPERBOLIC_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", "global-key")
    sent: Final = _capture_outbound_requests(monkeypatch)
    with pytest.raises(litellm.exceptions.NotFoundError):
        litellm.completion(model="hyperbolic/deepseek-v3", messages=[{"role": "user", "content": "hi"}], num_retries=0)
    assert sent == [("https://api.hyperbolic.ai/inference/v1/chat/completions", " ".join(("Bearer", "global-key")))]


@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "AUTHORIZATION"])
@pytest.mark.parametrize("global_key", [None, "global-key"])
@pytest.mark.parametrize("header_param", ["headers", "extra_headers"])
def test_hyperbolic_completion_with_authorization_header_sends_only_that_header(
    monkeypatch: pytest.MonkeyPatch, header_name: str, global_key: str | None, header_param: str
) -> None:
    monkeypatch.delenv("HYPERBOLIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")
    monkeypatch.setattr(litellm, "api_key", global_key)
    sent: Final = _capture_outbound_requests(monkeypatch)
    with pytest.raises(litellm.exceptions.NotFoundError):
        litellm.completion(
            model="hyperbolic/deepseek-v3",
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://gateway.test/v1",
            num_retries=0,
            **{header_param: {header_name: " ".join(("Bearer", "caller-token"))}},
        )
    assert sent == [("https://gateway.test/v1/chat/completions", " ".join(("Bearer", "caller-token")))]


def test_hyperbolic_completion_prefers_the_canonical_authorization_header_over_other_casings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HYPERBOLIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")
    monkeypatch.setattr(litellm, "api_key", None)
    sent: Final = _capture_outbound_requests(monkeypatch)
    with pytest.raises(litellm.exceptions.NotFoundError):
        litellm.completion(
            model="hyperbolic/deepseek-v3",
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://gateway.test/v1",
            num_retries=0,
            headers={
                "Authorization": " ".join(("Bearer", "canonical-token")),
                "authorization": " ".join(("Bearer", "other-token")),
            },
        )
    assert sent == [("https://gateway.test/v1/chat/completions", " ".join(("Bearer", "canonical-token")))]


@pytest.mark.parametrize("model", ["deepseek-v3", "hyperbolic/deepseek-v3"])
@pytest.mark.parametrize(
    ("api_base", "sent_api_base"),
    [
        ("https://api.hyperbolic.ai:443/inference/v1", "https://api.hyperbolic.ai:443/inference/v1"),
        ("https://API.hyperbolic.ai/inference/v1/", "https://API.hyperbolic.ai/inference/v1/"),
        ("api.hyperbolic.ai/inference/v1", "https://api.hyperbolic.ai/inference/v1"),
    ],
)
def test_get_llm_provider_hyperbolic_equivalent_api_base_uses_stored_key(
    monkeypatch: pytest.MonkeyPatch, model: str, api_base: str, sent_api_base: str
) -> None:
    monkeypatch.setenv("HYPERBOLIC_API_KEY", "hyperbolic-env-key")
    _, provider, api_key, resolved = get_llm_provider(model=model, api_base=api_base)
    assert (provider, api_key, resolved) == ("hyperbolic", "hyperbolic-env-key", sent_api_base)
