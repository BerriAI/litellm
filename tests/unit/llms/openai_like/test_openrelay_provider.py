import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage
from litellm.utils import supports_function_calling, supports_reasoning, supports_response_schema

_DEFAULT_API_BASE: Final = "https://inference.openrelay.inc/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_JSON_SCHEMA_FORMAT: Final = {
    "type": "json_schema",
    "json_schema": {"name": "city", "schema": {"type": "object"}, "strict": True},
}
_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "embeddings": True,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
OPENRELAY_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("openrelay/")))
OPENRELAY_TOOL_MODELS: Final = tuple(
    name for name in OPENRELAY_MODELS if litellm.model_cost[name].get("supports_function_calling") is True
)
OPENRELAY_CACHED_CHAT_MODELS: Final = tuple(
    name
    for name in OPENRELAY_MODELS
    if litellm.model_cost[name]["mode"] == "chat" and "cache_read_input_token_cost" in litellm.model_cost[name]
)


def _chat_completion(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl_openrelay",
        "object": "chat.completion",
        "created": 1_790_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from OpenRelay", "reasoning_content": "Say hi"},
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


def _cost_with_cache_hits(rates: dict[str, float], prompt: int, cached: int, completion: int) -> float:
    return (
        (prompt - cached) * rates["input_cost_per_token"]
        + cached * rates["cache_read_input_token_cost"]
        + completion * rates["output_cost_per_token"]
    )


def test_openrelay_is_a_registered_provider():
    assert litellm.LlmProviders.OPENRELAY.value == "openrelay"
    assert "openrelay" in litellm.provider_list
    assert "openrelay" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert OPENRELAY_MODELS
    assert set(litellm.models_by_provider["openrelay"]) == set(OPENRELAY_MODELS)


def test_openrelay_sends_the_bare_model_id_upstream(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENRELAY_API_KEY", "openrelay-env-key")
    monkeypatch.delenv("OPENRELAY_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="openrelay/glm-5.3-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "glm-5.3-flash"
    assert provider == "openrelay"
    assert api_key == "openrelay-env-key"
    assert api_base == _DEFAULT_API_BASE


def test_openrelay_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENRELAY_API_KEY", "openrelay-env-key")
    monkeypatch.setenv("OPENRELAY_API_BASE", "https://openrelay.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="openrelay/glm-5.3-flash",
        custom_llm_provider=None,
        api_base="https://openrelay.internal.example/v1",
        api_key="openrelay-explicit-key",
    )

    assert provider == "openrelay"
    assert api_key == "openrelay-explicit-key"
    assert api_base == "https://openrelay.internal.example/v1"


def test_openrelay_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENRELAY_API_KEY", "openrelay-env-key")
    monkeypatch.setenv("OPENRELAY_API_BASE", "https://openrelay.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="openrelay/glm-5.3-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "openrelay"
    assert api_base == "https://openrelay.env.example/v1"


@pytest.mark.parametrize("model", OPENRELAY_CACHED_CHAT_MODELS)
def test_openrelay_bills_cache_hits_at_the_cached_input_rate(model: str):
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
        custom_llm_provider="openrelay",
    )

    assert cost == pytest.approx(_cost_with_cache_hits(litellm.model_cost[model], 1_000_000, 400_000, 1_000_000))


@pytest.mark.parametrize("model", OPENRELAY_TOOL_MODELS)
def test_openrelay_chat_completion_forwards_tools_reasoning_and_json_schema(model: str):
    upstream_model: Final = model.removeprefix("openrelay/")
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion(model))
        response: Final = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            reasoning_effort="low",
            response_format=_JSON_SCHEMA_FORMAT,
            max_completion_tokens=64,
            api_key="openrelay-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer openrelay-test-key"
    assert body["model"] == upstream_model
    assert body["tools"] == [_WEATHER_TOOL]
    assert body["reasoning_effort"] == "low"
    assert body["response_format"] == _JSON_SCHEMA_FORMAT
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "Hello from OpenRelay"
    assert response.choices[0].message.reasoning_content == "Say hi"
    assert response.usage.prompt_tokens_details.cached_tokens == 4
    assert response._hidden_params["response_cost"] == pytest.approx(
        _cost_with_cache_hits(litellm.model_cost[model], 10, 4, 3)
    )


@pytest.mark.parametrize("model", OPENRELAY_MODELS)
def test_openrelay_capabilities_come_from_each_row(model: str):
    row: Final = litellm.model_cost[model]

    assert supports_function_calling(model) is (row.get("supports_function_calling") is True)
    assert supports_reasoning(model) is (row.get("supports_reasoning") is True)
    assert supports_response_schema(model) is (row.get("supports_response_schema") is True)


def test_openrelay_embedding_request():
    embedding: Final = "openrelay/bge-m3"
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.5] * 4}],
                "model": "openrelay/bge-m3",
                "usage": {"prompt_tokens": 1_000, "total_tokens": 1_000},
            },
        )
        response: Final = litellm.embedding(model=embedding, input=["Hello"], api_key="openrelay-test-key")

    request: Final = route.calls.last.request
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer openrelay-test-key"
    assert json.loads(request.content) == {"model": "bge-m3", "input": ["Hello"]}
    assert response.data[0]["embedding"] == [0.5] * 4
    assert response._hidden_params["response_cost"] == pytest.approx(
        1_000 * litellm.model_cost[embedding]["input_cost_per_token"]
    )


@pytest.mark.asyncio
async def test_openrelay_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, json=_chat_completion("openrelay/glm-5.3-flash")
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model="openrelay/glm-5.3-flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="openrelay-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer openrelay-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from OpenRelay" for block in response["content"])


def test_openrelay_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, json=_chat_completion("openrelay/glm-5.3-flash")
        )
        response: Final = litellm.responses(
            model="openrelay/glm-5.3-flash",
            input="Say hello",
            api_key="openrelay-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer openrelay-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from OpenRelay"


@pytest.mark.usefixtures("local_model_cost_map")
def test_openrelay_wildcard_expands_to_every_openrelay_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("openrelay/*")) == set(OPENRELAY_MODELS)


def test_openrelay_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("openrelay/")}

    assert tuple(sorted(entries)) == OPENRELAY_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_openrelay_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    openrelay: Final = next(provider for provider in providers if provider["litellm_provider"] == "openrelay")

    assert openrelay["provider"] == "OPENRELAY"
    assert openrelay["default_model_placeholder"] in OPENRELAY_MODELS
    assert {field["key"]: field["required"] for field in openrelay["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_openrelay_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["openrelay"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["openrelay"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS
