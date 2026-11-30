import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://infer.industrialdata.ca/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_ide",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "qwen3.6-35b-a3b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from IDE"},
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
IDE_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("ide/")))


def test_ide_is_a_registered_provider():
    assert litellm.LlmProviders.IDE.value == "ide"
    assert "ide" in litellm.provider_list
    assert "ide" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_ide_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDE_API_KEY", "ide-test-key")
    monkeypatch.delenv("IDE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="ide/qwen3.6-35b-a3b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "qwen3.6-35b-a3b"
    assert provider == "ide"
    assert api_key == "ide-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_ide_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDE_API_KEY", "ide-env-key")
    monkeypatch.setenv("IDE_API_BASE", "https://ide.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="ide/qwen3.6-35b-a3b",
        custom_llm_provider=None,
        api_base="https://ide.internal.example/v1",
        api_key="ide-explicit-key",
    )

    assert provider == "ide"
    assert api_key == "ide-explicit-key"
    assert api_base == "https://ide.internal.example/v1"


def test_ide_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDE_API_KEY", "ide-env-key")
    monkeypatch.setenv("IDE_API_BASE", "https://ide.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="ide/qwen3.6-35b-a3b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "ide"
    assert api_base == "https://ide.env.example/v1"


def test_ide_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDE_API_KEY", "ide-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="qwen3.6-35b-a3b",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "qwen3.6-35b-a3b"
    assert provider == "ide"
    assert api_key == "ide-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", IDE_MODELS)
def test_ide_model_cost_and_capabilities(model: str):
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
        custom_llm_provider="ide",
    )
    cached_prompt_cost, _ = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cache_read_input_tokens=1_000_000,
        custom_llm_provider="ide",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000_000)
    assert cached_prompt_cost == pytest.approx(entry["cache_read_input_token_cost"] * 1_000_000)
    assert entry["cache_read_input_token_cost"] <= entry["input_cost_per_token"]
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["litellm_provider"] == "ide"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_ide_wildcard_expands_to_every_ide_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("ide/*")) == set(IDE_MODELS)


def test_ide_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("ide/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("ide/a-model-not-in-the-cost-map") is True


def test_ide_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    ide_entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("ide/")}

    assert ide_entries
    assert tuple(sorted(ide_entries)) == IDE_MODELS
    assert ide_entries == {name: backup[name] for name in ide_entries}


def test_ide_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    ide: Final = next(provider for provider in providers if provider["litellm_provider"] == "ide")

    assert ide["provider"] == "IDE"
    assert ide["provider_display_name"] == "Industrial Data"
    assert ide["default_model_placeholder"] in IDE_MODELS
    assert {field["key"]: field["required"] for field in ide["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_ide_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["ide"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["ide"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


def test_ide_chat_completion_request():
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
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="ide/qwen3.6-35b-a3b",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            tools=tools,
            tool_choice="auto",
            api_key="ide-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer ide-test-key"
    assert body["model"] == "qwen3.6-35b-a3b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["tools"] == tools
    assert body["tool_choice"] == "auto"
    assert response.choices[0].message.content == "Hello from IDE"


def test_ide_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="ide/qwen3.6-35b-a3b",
            input="Say hello",
            api_key="ide-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ide-test-key"
    assert body["model"] == "qwen3.6-35b-a3b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from IDE"


@pytest.mark.asyncio
async def test_ide_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="ide/qwen3.6-35b-a3b",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="ide-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ide-test-key"
    assert body["model"] == "qwen3.6-35b-a3b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from IDE" for block in response["content"])
