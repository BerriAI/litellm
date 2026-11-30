import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://api.paramhub.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_paramhub",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "kimi-k3.1-pro",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from ParamHub", "reasoning_content": "Say hi"},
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
    "text_completion": False,
    "embeddings": False,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
# USD per million tokens (input, cached input, output), read on 2026-11-30 from https://paramhub.com/pricing
_LISTED_RATES: Final = {
    "paramhub/kimi-k3.1-pro": (1.70, 0.17, 8.50),
    "paramhub/GLM-5.3": (0.91, 0.17, 2.86),
    "paramhub/GLM-5.2": (0.84, 0.16, 2.64),
    "paramhub/candid": (0.15, 0.03, 0.60),
}
PARAMHUB_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("paramhub/")))


def test_paramhub_is_a_registered_provider():
    assert litellm.LlmProviders.PARAMHUB.value == "paramhub"
    assert "paramhub" in litellm.provider_list
    assert "paramhub" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert set(PARAMHUB_MODELS) == set(_LISTED_RATES)
    assert set(litellm.models_by_provider["paramhub"]) == set(PARAMHUB_MODELS)


def test_paramhub_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PARAMHUB_API_KEY", "paramhub-test-key")
    monkeypatch.delenv("PARAMHUB_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="paramhub/GLM-5.3",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "GLM-5.3"
    assert provider == "paramhub"
    assert api_key == "paramhub-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_paramhub_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PARAMHUB_API_KEY", "paramhub-env-key")
    monkeypatch.setenv("PARAMHUB_API_BASE", "https://paramhub.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="paramhub/GLM-5.3",
        custom_llm_provider=None,
        api_base="https://paramhub.internal.example/v1",
        api_key="paramhub-explicit-key",
    )

    assert provider == "paramhub"
    assert api_key == "paramhub-explicit-key"
    assert api_base == "https://paramhub.internal.example/v1"


def test_paramhub_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PARAMHUB_API_KEY", "paramhub-env-key")
    monkeypatch.setenv("PARAMHUB_API_BASE", "https://paramhub.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="paramhub/GLM-5.3",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "paramhub"
    assert api_base == "https://paramhub.env.example/v1"


def test_paramhub_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PARAMHUB_API_KEY", "paramhub-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="GLM-5.3",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "GLM-5.3"
    assert provider == "paramhub"
    assert api_key == "paramhub-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", sorted(_LISTED_RATES))
def test_paramhub_bills_the_listed_rates_with_cache_hits_at_the_cached_rate(model: str):
    listed_input, listed_cached, listed_output = _LISTED_RATES[model]
    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=1_000_000,
                completion_tokens=1_000_000,
                total_tokens=2_000_000,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400_000),
            ),
        ),
        model=model,
        custom_llm_provider="paramhub",
    )

    assert cost == pytest.approx(0.6 * listed_input + 0.4 * listed_cached + listed_output)


def test_paramhub_rows_declare_what_each_model_takes():
    limits: Final = {
        (row["max_input_tokens"], row["max_output_tokens"]) for row in map(litellm.model_cost.get, PARAMHUB_MODELS)
    }
    assert limits == {(1_048_576, 131_072)}
    assert {name: litellm.model_cost[name].get("reasoning_effort_levels") for name in PARAMHUB_MODELS} == {
        "paramhub/kimi-k3.1-pro": ["low", "high", "max"],
        "paramhub/GLM-5.3": ["low", "high", "max"],
        "paramhub/GLM-5.2": ["high", "max"],
        "paramhub/candid": None,
    }
    assert {name: litellm.supports_reasoning(model=name) for name in PARAMHUB_MODELS} == {
        "paramhub/kimi-k3.1-pro": True,
        "paramhub/GLM-5.3": True,
        "paramhub/GLM-5.2": True,
        "paramhub/candid": False,
    }
    assert all(litellm.supports_function_calling(model=name) for name in PARAMHUB_MODELS)


def test_paramhub_model_missing_from_cost_map_still_takes_tools():
    assert litellm.supports_function_calling(model="paramhub/a-model-not-in-the-cost-map") is True
    assert litellm.supports_reasoning(model="paramhub/a-model-not-in-the-cost-map") is False

    tools: Final = [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model="paramhub/a-model-not-in-the-cost-map",
            messages=[{"role": "user", "content": "Say hello"}],
            tools=tools,
            api_key="paramhub-test-key",
        )

    assert json.loads(route.calls.last.request.content)["tools"] == tools


@pytest.mark.usefixtures("local_model_cost_map")
def test_paramhub_wildcard_expands_to_every_paramhub_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("paramhub/*")) == set(PARAMHUB_MODELS)


def test_paramhub_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("paramhub/")}

    assert tuple(sorted(entries)) == PARAMHUB_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_paramhub_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    paramhub: Final = next(provider for provider in providers if provider["litellm_provider"] == "paramhub")

    assert paramhub["provider"] == "PARAMHUB"
    assert paramhub["default_model_placeholder"] in PARAMHUB_MODELS
    assert {field["key"]: field["required"] for field in paramhub["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_paramhub_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["paramhub"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["paramhub"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


def test_paramhub_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="paramhub/kimi-k3.1-pro",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="max",
            api_key="paramhub-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer paramhub-test-key"
    assert body["model"] == "kimi-k3.1-pro"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "max"
    assert response.choices[0].message.content == "Hello from ParamHub"
    assert response.choices[0].message.reasoning_content == "Say hi"
    assert response.usage.prompt_tokens == 10
    assert response.usage.prompt_tokens_details.cached_tokens == 4


def test_paramhub_keeps_the_case_of_a_model_id():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION | {"model": "GLM-5.3"})
        litellm.completion(
            model="paramhub/GLM-5.3",
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="paramhub-test-key",
        )

    assert json.loads(route.calls.last.request.content)["model"] == "GLM-5.3"


def test_paramhub_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="paramhub/kimi-k3.1-pro",
            input="Say hello",
            api_key="paramhub-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer paramhub-test-key"
    assert body["model"] == "kimi-k3.1-pro"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from ParamHub"


@pytest.mark.asyncio
async def test_paramhub_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="paramhub/kimi-k3.1-pro",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="paramhub-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer paramhub-test-key"
    assert body["model"] == "kimi-k3.1-pro"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from ParamHub" for block in response["content"])
