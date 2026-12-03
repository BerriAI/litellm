import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.saanora.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_saanora",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "mark-1x-27b-2026-11-19",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello from Saanora",
                "reasoning": "Say hi",
                "reasoning_content": "Say hi",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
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
SAANORA_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("saanora/")))


def test_saanora_is_a_registered_provider():
    assert litellm.LlmProviders.SAANORA.value == "saanora"
    assert "saanora" in litellm.provider_list
    assert "saanora" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert SAANORA_MODELS
    assert set(litellm.models_by_provider["saanora"]) == set(SAANORA_MODELS)


def test_saanora_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SAANORA_API_KEY", "saanora-test-key")
    monkeypatch.delenv("SAANORA_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="saanora/mark-1x-27b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "mark-1x-27b"
    assert provider == "saanora"
    assert api_key == "saanora-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_saanora_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SAANORA_API_KEY", "saanora-env-key")
    monkeypatch.setenv("SAANORA_API_BASE", "https://saanora.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="saanora/mark-1x-27b",
        custom_llm_provider=None,
        api_base="https://saanora.internal.example/v1",
        api_key="saanora-explicit-key",
    )

    assert provider == "saanora"
    assert api_key == "saanora-explicit-key"
    assert api_base == "https://saanora.internal.example/v1"


def test_saanora_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SAANORA_API_KEY", "saanora-env-key")
    monkeypatch.setenv("SAANORA_API_BASE", "https://saanora.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="saanora/mark-1x-27b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "saanora"
    assert api_base == "https://saanora.env.example/v1"


def test_saanora_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SAANORA_API_KEY", "saanora-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="mark-1x-27b",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "mark-1x-27b"
    assert provider == "saanora"
    assert api_key == "saanora-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", SAANORA_MODELS)
def test_saanora_model_cost_and_capabilities(model: str):
    from litellm.cost_calculator import cost_per_token
    from litellm.utils import (
        supports_function_calling,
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
        custom_llm_provider="saanora",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000_000)
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert entry["max_output_tokens"] <= entry["max_input_tokens"]
    assert model_info["litellm_provider"] == "saanora"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


def test_saanora_snapshot_rows_match_the_alias_row():
    alias: Final = litellm.model_cost["saanora/mark-1x-27b"]
    snapshots: Final = [name for name in SAANORA_MODELS if name.startswith("saanora/mark-1x-27b-")]

    assert snapshots
    assert all(litellm.model_cost[name] == alias for name in snapshots)


@pytest.mark.usefixtures("local_model_cost_map")
def test_saanora_wildcard_expands_to_every_saanora_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("saanora/*")) == set(SAANORA_MODELS)


def test_saanora_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("saanora/")}

    assert tuple(sorted(entries)) == SAANORA_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_saanora_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    saanora: Final = next(provider for provider in providers if provider["litellm_provider"] == "saanora")

    assert saanora["provider"] == "SAANORA"
    assert saanora["default_model_placeholder"] in SAANORA_MODELS
    assert {field["key"]: field["required"] for field in saanora["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_saanora_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["saanora"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["saanora"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["low", "high"])
def test_saanora_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="saanora/mark-1x-27b",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="saanora-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer saanora-test-key"
    assert body["model"] == "mark-1x-27b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from Saanora"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_saanora_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="saanora/mark-1x-27b",
            input="Say hello",
            api_key="saanora-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer saanora-test-key"
    assert body["model"] == "mark-1x-27b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Saanora"


@pytest.mark.asyncio
async def test_saanora_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="saanora/mark-1x-27b",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="saanora-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer saanora-test-key"
    assert body["model"] == "mark-1x-27b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Saanora" for block in response["content"])
