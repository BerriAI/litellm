import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.bazaarlink.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MODEL: Final = "bazaarlink/glm-5.3-flash-abliterated"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_bazaarlink",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "glm-5.3-flash-abliterated",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from BazaarLink", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "text_completion": False,
    "embeddings": False,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
BAZAARLINK_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("bazaarlink/")))


def test_bazaarlink_is_a_registered_provider():
    assert litellm.LlmProviders.BAZAARLINK.value == "bazaarlink"
    assert "bazaarlink" in litellm.provider_list
    assert "bazaarlink" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_bazaarlink_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BAZAARLINK_API_KEY", "bazaarlink-test-key")
    monkeypatch.delenv("BAZAARLINK_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "glm-5.3-flash-abliterated"
    assert provider == "bazaarlink"
    assert api_key == "bazaarlink-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_bazaarlink_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BAZAARLINK_API_KEY", "bazaarlink-env-key")
    monkeypatch.setenv("BAZAARLINK_API_BASE", "https://bazaarlink.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base="https://bazaarlink.internal.example/v1",
        api_key="bazaarlink-explicit-key",
    )

    assert provider == "bazaarlink"
    assert api_key == "bazaarlink-explicit-key"
    assert api_base == "https://bazaarlink.internal.example/v1"


def test_bazaarlink_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BAZAARLINK_API_KEY", "bazaarlink-env-key")
    monkeypatch.setenv("BAZAARLINK_API_BASE", "https://bazaarlink.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "bazaarlink"
    assert api_base == "https://bazaarlink.env.example/v1"


def test_bazaarlink_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BAZAARLINK_API_KEY", "bazaarlink-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="glm-5.3-flash-abliterated",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "glm-5.3-flash-abliterated"
    assert provider == "bazaarlink"
    assert api_key == "bazaarlink-env-key"
    assert api_base == _DEFAULT_API_BASE


def test_bazaarlink_lists_six_models():
    assert len(BAZAARLINK_MODELS) == 6


@pytest.mark.parametrize("model", BAZAARLINK_MODELS)
def test_bazaarlink_model_cost_and_capabilities(model: str):
    from litellm.cost_calculator import cost_per_token
    from litellm.utils import (
        supports_function_calling,
        supports_prompt_caching,
        supports_reasoning,
        supports_response_schema,
        supports_tool_choice,
        supports_vision,
    )

    entry: Final = litellm.model_cost[model]
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        custom_llm_provider="bazaarlink",
    )
    cached_prompt_cost, _ = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cache_read_input_tokens=1_000_000,
        custom_llm_provider="bazaarlink",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000_000)
    assert cached_prompt_cost == pytest.approx(entry["cache_read_input_token_cost"] * 1_000_000)
    assert model_info["max_input_tokens"] == entry["max_input_tokens"]
    assert model_info["litellm_provider"] == "bazaarlink"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_bazaarlink_wildcard_expands_to_every_bazaarlink_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("bazaarlink/*")) == set(BAZAARLINK_MODELS)


def test_bazaarlink_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("bazaarlink/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("bazaarlink/a-model-not-in-the-cost-map") is True


def test_bazaarlink_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("bazaarlink/")}

    assert entries
    assert tuple(sorted(entries)) == BAZAARLINK_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_bazaarlink_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    bazaarlink: Final = next(provider for provider in providers if provider["litellm_provider"] == "bazaarlink")

    assert bazaarlink["provider"] == "BAZAARLINK"
    assert bazaarlink["provider_display_name"] == "BazaarLink"
    assert bazaarlink["default_model_placeholder"] in BAZAARLINK_MODELS
    assert {field["key"]: field["required"] for field in bazaarlink["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_bazaarlink_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["bazaarlink"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["bazaarlink"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["low", "high"])
def test_bazaarlink_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="bazaarlink-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer bazaarlink-test-key"
    assert body["model"] == "glm-5.3-flash-abliterated"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from BazaarLink"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_bazaarlink_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model=_MODEL,
            input="Say hello",
            api_key="bazaarlink-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer bazaarlink-test-key"
    assert body["model"] == "glm-5.3-flash-abliterated"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from BazaarLink"


@pytest.mark.asyncio
async def test_bazaarlink_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="bazaarlink-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer bazaarlink-test-key"
    assert body["model"] == "glm-5.3-flash-abliterated"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from BazaarLink" for block in response["content"])
