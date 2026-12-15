import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.vanjobber.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_vanjobber",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "glm-5.3-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from VanJobber", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
_EXPECTED_ENDPOINTS: Final = {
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
VANJOBBER_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("vanjobber/")))


def test_vanjobber_is_a_registered_provider():
    assert litellm.LlmProviders.VANJOBBER.value == "vanjobber"
    assert "vanjobber" in litellm.provider_list
    assert "vanjobber" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_vanjobber_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VANJOBBER_API_KEY", "vanjobber-test-key")
    monkeypatch.delenv("VANJOBBER_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="vanjobber/glm-5.3-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "glm-5.3-flash"
    assert provider == "vanjobber"
    assert api_key == "vanjobber-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_vanjobber_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VANJOBBER_API_KEY", "vanjobber-env-key")
    monkeypatch.setenv("VANJOBBER_API_BASE", "https://vanjobber.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="vanjobber/glm-5.3-flash",
        custom_llm_provider=None,
        api_base="https://vanjobber.internal.example/v1",
        api_key="vanjobber-explicit-key",
    )

    assert provider == "vanjobber"
    assert api_key == "vanjobber-explicit-key"
    assert api_base == "https://vanjobber.internal.example/v1"


def test_vanjobber_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VANJOBBER_API_KEY", "vanjobber-env-key")
    monkeypatch.setenv("VANJOBBER_API_BASE", "https://vanjobber.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="vanjobber/glm-5.3-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "vanjobber"
    assert api_base == "https://vanjobber.env.example/v1"


def test_vanjobber_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VANJOBBER_API_KEY", "vanjobber-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="glm-5.3-flash",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "glm-5.3-flash"
    assert provider == "vanjobber"
    assert api_key == "vanjobber-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", VANJOBBER_MODELS)
def test_vanjobber_model_cost_and_capabilities(model: str):
    from litellm.cost.dispatch import cost_per_token
    from litellm.utils import (
        supports_function_calling,
        supports_prompt_caching,
        supports_reasoning,
        supports_response_schema,
        supports_tool_choice,
        supports_vision,
    )

    entry: Final = litellm.model_cost[model]
    # 100k tokens stays below every long-prompt tier (minimax-m3 changes price above 512k prompt tokens)
    tokens: Final = 100_000
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=tokens,
        completion_tokens=tokens,
        custom_llm_provider="vanjobber",
    )
    cached_prompt_cost, _ = cost_per_token(
        model=model,
        prompt_tokens=tokens,
        completion_tokens=0,
        cache_read_input_tokens=tokens,
        custom_llm_provider="vanjobber",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * tokens)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * tokens)
    assert cached_prompt_cost == pytest.approx(entry["cache_read_input_token_cost"] * tokens)
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["litellm_provider"] == "vanjobber"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_vanjobber_wildcard_expands_to_every_vanjobber_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("vanjobber/*")) == set(VANJOBBER_MODELS)


def test_vanjobber_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("vanjobber/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("vanjobber/a-model-not-in-the-cost-map") is True


def test_vanjobber_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    vanjobber_entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("vanjobber/")}

    assert vanjobber_entries
    assert tuple(sorted(vanjobber_entries)) == VANJOBBER_MODELS
    assert vanjobber_entries == {name: backup[name] for name in vanjobber_entries}


def test_vanjobber_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    vanjobber: Final = next(provider for provider in providers if provider["litellm_provider"] == "vanjobber")

    assert vanjobber["provider"] == "VANJOBBER"
    assert vanjobber["provider_display_name"] == "1489258 B.C. LTD."
    assert vanjobber["default_model_placeholder"] in VANJOBBER_MODELS
    assert {field["key"]: field["required"] for field in vanjobber["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_vanjobber_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["vanjobber"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["vanjobber"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["none", "max"])
def test_vanjobber_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="vanjobber/glm-5.3-flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="vanjobber-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer vanjobber-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from VanJobber"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_vanjobber_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="vanjobber/glm-5.3-flash",
            input="Say hello",
            api_key="vanjobber-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer vanjobber-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from VanJobber"


@pytest.mark.asyncio
async def test_vanjobber_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="vanjobber/glm-5.3-flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="vanjobber-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer vanjobber-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from VanJobber" for block in response["content"])
