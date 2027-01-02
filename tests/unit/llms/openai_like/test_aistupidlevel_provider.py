"""
Tests for the AI Stupid Level provider (JSON-configured, OpenAI-compatible).

AI Stupid Level is a router: the model id is a routing mode such as ``auto-coding``,
or a real model id to pin one model.
"""

import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_BASE: Final = "https://aistupidlevel.info/v1"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_asl",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "claude-opus-5-5",
    "system_fingerprint": "aism_v1_anthropic",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from the router"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8},
}


def test_aistupidlevel_is_a_registered_provider():
    assert litellm.LlmProviders.AISTUPIDLEVEL.value == "aistupidlevel"
    assert "aistupidlevel" in litellm.provider_list
    assert "aistupidlevel" in litellm.constants.openai_compatible_providers
    assert _BASE in litellm.constants.openai_compatible_endpoints


def test_aistupidlevel_json_config():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = JSONProviderRegistry.get("aistupidlevel")
    assert config is not None
    assert config.base_url == _BASE
    assert config.api_key_env == "AISTUPIDLEVEL_API_KEY"
    assert config.api_base_env == "AISTUPIDLEVEL_API_BASE"
    # The router accepts max_completion_tokens as sent, so nothing is remapped.
    assert config.param_mappings == {}


def test_aistupidlevel_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AISTUPIDLEVEL_API_KEY", "aism-env-key")
    monkeypatch.delenv("AISTUPIDLEVEL_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model="aistupidlevel/auto-coding")

    assert model == "auto-coding"
    assert provider == "aistupidlevel"
    assert api_key == "aism-env-key"
    assert api_base == _BASE


def test_aistupidlevel_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AISTUPIDLEVEL_API_KEY", "aism-env-key")
    monkeypatch.setenv("AISTUPIDLEVEL_API_BASE", "https://router.example/v1")

    _, provider, _, api_base = get_llm_provider(model="aistupidlevel/auto-reasoning")

    assert provider == "aistupidlevel"
    assert api_base == "https://router.example/v1"


def test_aistupidlevel_api_base_autodetects_provider():
    _, provider, _, api_base = get_llm_provider(model="auto-coding", api_base=_BASE)

    assert provider == "aistupidlevel"
    assert api_base == _BASE


def test_aistupidlevel_routed_models_support_tools():
    """Every routed or pinned model can call tools, so tool params must not be dropped."""
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    assert litellm.supports_function_calling(model="aistupidlevel/auto-tooling") is True

    config = create_config_class(JSONProviderRegistry.get("aistupidlevel"))()
    supported: Final = config.get_supported_openai_params("auto-tooling")
    assert "tools" in supported
    assert "tool_choice" in supported


def test_aistupidlevel_routing_modes_are_in_the_model_cost_map(monkeypatch: pytest.MonkeyPatch):
    """Routing modes carry the router's limits and no fixed price: each request is billed
    by the routed model's provider to the caller's own key."""
    cost_map_path = Path(litellm.__file__).parent / "model_prices_and_context_window_backup.json"
    modes = {k: v for k, v in json.loads(cost_map_path.read_text()).items() if k.startswith("aistupidlevel/")}

    assert "aistupidlevel/auto-coding" in modes
    for name, info in modes.items():
        assert info["litellm_provider"] == "aistupidlevel", name
        assert info["mode"] == "chat", name
        assert (info["max_input_tokens"], info["max_output_tokens"]) == (262144, 64000), name
        assert info["supports_function_calling"] is True, name
        assert info["supports_vision"] is False, name
        assert not any("cost" in field for field in info), name

    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **modes})
    info = litellm.get_model_info(model="aistupidlevel/auto-coding")
    assert info["max_input_tokens"] == 262144
    assert info["supports_function_calling"] is True


def test_aistupidlevel_is_available_in_add_model_form():
    fields_path = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers = json.loads(fields_path.read_text())
    entry = next(p for p in providers if p["litellm_provider"] == "aistupidlevel")

    assert entry["provider_display_name"] == "AI Stupid Level"
    assert entry["default_model_placeholder"] == "aistupidlevel/auto-coding"
    assert {field["key"]: field["required"] for field in entry["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_aistupidlevel_supported_endpoints():
    expected: Final = {
        "chat_completions": True,
        "messages": True,
        "responses": True,
        "embeddings": False,
        "image_generations": False,
        "audio_transcriptions": False,
        "audio_speech": False,
        "moderations": False,
        "batches": False,
        "rerank": False,
    }
    backup_path = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["aistupidlevel"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["aistupidlevel"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in expected} == expected


def test_aistupidlevel_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="aistupidlevel/auto-coding",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="aism-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == f"{_BASE}/chat/completions"
    assert request.headers["authorization"] == "Bearer aism-test-key"
    assert body["model"] == "auto-coding"
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "Hello from the router"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_aistupidlevel_missing_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, use_async: bool
):
    monkeypatch.delenv("AISTUPIDLEVEL_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setattr(litellm, "openai_key", "sk-openai-secret")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        kwargs: Final = {
            "model": "aistupidlevel/auto-coding",
            "messages": [{"role": "user", "content": "Say hello"}],
        }
        if use_async:
            with pytest.raises(litellm.AuthenticationError, match="AISTUPIDLEVEL_API_KEY"):
                await litellm.acompletion(**kwargs)
        else:
            with pytest.raises(litellm.AuthenticationError, match="AISTUPIDLEVEL_API_KEY"):
                litellm.completion(**kwargs)

    assert route.call_count == 0


def test_aistupidlevel_env_key_is_sent_instead_of_openai_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AISTUPIDLEVEL_API_KEY", "aism-env-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setattr(litellm, "openai_key", "sk-openai-secret")
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        litellm.completion(model="aistupidlevel/auto-coding", messages=[{"role": "user", "content": "Say hello"}])

    assert route.calls.last.request.headers["authorization"] == "Bearer aism-env-key"


def test_aistupidlevel_tools_are_forwarded():
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model="aistupidlevel/auto-tooling",
            messages=[{"role": "user", "content": "Weather in Oslo?"}],
            tools=tools,
            tool_choice="required",
            api_key="aism-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == tools
    assert body["tool_choice"] == "required"


def test_aistupidlevel_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="aistupidlevel/auto-best",
            input="Say hello",
            api_key="aism-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "auto-best"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response.output[0].content[0].text == "Hello from the router"


@pytest.mark.asyncio
async def test_aistupidlevel_anthropic_messages_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="aistupidlevel/auto-coding",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="aism-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer aism-test-key"
    assert body["model"] == "auto-coding"
    assert body["max_tokens"] == 32
    assert response["content"][0]["text"] == "Hello from the router"
