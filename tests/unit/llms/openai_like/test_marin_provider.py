import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://fabric.marin.io/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MODEL: Final = "deepseek-v4.1-flash-1214"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_marin",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Marin", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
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
MARIN_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("marin/")))


def test_marin_is_a_registered_provider():
    assert litellm.LlmProviders.MARIN.value == "marin"
    assert "marin" in litellm.provider_list
    assert "marin" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert MARIN_MODELS
    assert set(litellm.models_by_provider["marin"]) == set(MARIN_MODELS)


def test_marin_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MARIN_API_KEY", "marin-test-key")
    monkeypatch.delenv("MARIN_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=f"marin/{_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == _MODEL
    assert provider == "marin"
    assert api_key == "marin-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_marin_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MARIN_API_KEY", "marin-env-key")
    monkeypatch.setenv("MARIN_API_BASE", "https://marin.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=f"marin/{_MODEL}",
        custom_llm_provider=None,
        api_base="https://marin.internal.example/v1",
        api_key="marin-explicit-key",
    )

    assert provider == "marin"
    assert api_key == "marin-explicit-key"
    assert api_base == "https://marin.internal.example/v1"


def test_marin_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MARIN_API_KEY", "marin-env-key")
    monkeypatch.setenv("MARIN_API_BASE", "https://marin.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=f"marin/{_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "marin"
    assert api_base == "https://marin.env.example/v1"


def test_marin_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MARIN_API_KEY", "marin-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == _MODEL
    assert provider == "marin"
    assert api_key == "marin-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", MARIN_MODELS)
def test_marin_model_cost_and_capabilities(model: str):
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
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        custom_llm_provider="marin",
    )
    cached_prompt_cost, _ = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cache_read_input_tokens=1_000_000,
        custom_llm_provider="marin",
    )

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000_000)
    assert cached_prompt_cost == pytest.approx(entry["cache_read_input_token_cost"] * 1_000_000)
    assert cached_prompt_cost < prompt_cost
    assert litellm.get_model_info(model)["litellm_provider"] == "marin"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is entry["supports_vision"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_marin_wildcard_expands_to_every_marin_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("marin/*")) == set(MARIN_MODELS)


def test_marin_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("marin/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("marin/a-model-not-in-the-cost-map") is True


def test_marin_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("marin/")}

    assert tuple(sorted(entries)) == MARIN_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_marin_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    marin: Final = next(provider for provider in providers if provider["litellm_provider"] == "marin")

    assert marin["provider"] == "MARIN"
    assert marin["default_model_placeholder"] in MARIN_MODELS
    assert {field["key"]: field["required"] for field in marin["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_marin_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["marin"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["marin"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


def test_marin_chat_completion_sends_max_tokens_and_reads_cached_tokens():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=f"marin/{_MODEL}",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="none",
            api_key="marin-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer marin-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == "none"
    assert response.choices[0].message.content == "Hello from Marin"
    assert response.choices[0].message.reasoning_content == "Say hi"
    assert response.usage.prompt_tokens == 10
    assert response.usage.prompt_tokens_details.cached_tokens == 4


def test_marin_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model=f"marin/{_MODEL}",
            input="Say hello",
            api_key="marin-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer marin-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Marin"


@pytest.mark.asyncio
async def test_marin_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"marin/{_MODEL}",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="marin-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer marin-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Marin" for block in response["content"])
