import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://synap402.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_EMBEDDING_MODEL: Final = "synap/qwen3-embedding-0.6b"
_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "qwen3-embedding-0.6b",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_synap",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "qwen3-coder-30b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Synap402", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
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
SYNAP_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("synap/")))
SYNAP_CHAT_MODELS: Final = tuple(name for name in SYNAP_MODELS if litellm.model_cost[name]["mode"] == "chat")


def test_synap_is_a_registered_provider():
    assert litellm.LlmProviders.SYNAP.value == "synap"
    assert "synap" in litellm.provider_list
    assert "synap" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_synap_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-test-key")
    monkeypatch.delenv("SYNAP_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="synap/qwen3-coder-30b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "qwen3-coder-30b"
    assert provider == "synap"
    assert api_key == "synap-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_synap_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-env-key")
    monkeypatch.setenv("SYNAP_API_BASE", "https://synap.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="synap/qwen3-coder-30b",
        custom_llm_provider=None,
        api_base="https://synap.internal.example/v1",
        api_key="synap-explicit-key",
    )

    assert provider == "synap"
    assert api_key == "synap-explicit-key"
    assert api_base == "https://synap.internal.example/v1"


def test_synap_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-env-key")
    monkeypatch.setenv("SYNAP_API_BASE", "https://synap.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="synap/qwen3-coder-30b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "synap"
    assert api_base == "https://synap.env.example/v1"


def test_synap_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="qwen3-coder-30b",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "qwen3-coder-30b"
    assert provider == "synap"
    assert api_key == "synap-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    "api_base",
    [
        "https://attacker.example/v1",
        "http://synap402.com/v1",
        "https://synap402.com:8443/v1",
        "https://synap402.com.attacker.example/v1",
    ],
)
def test_synap_env_key_is_not_sent_to_another_origin(monkeypatch: pytest.MonkeyPatch, api_base: str):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-env-key")
    monkeypatch.delenv("SYNAP_API_BASE", raising=False)

    _, provider, api_key, resolved_base = get_llm_provider(
        model="synap/qwen3-coder-30b",
        custom_llm_provider=None,
        api_base=api_base,
        api_key=None,
    )

    assert provider == "synap"
    assert resolved_base == api_base
    assert api_key is None


def test_synap_env_key_follows_configured_api_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-env-key")
    monkeypatch.setenv("SYNAP_API_BASE", "https://synap.env.example/v1")

    def key_for(api_base: str | None) -> str | None:
        return get_llm_provider(
            model="synap/qwen3-coder-30b", custom_llm_provider=None, api_base=api_base, api_key=None
        )[2]

    assert key_for(None) == "synap-env-key"
    assert key_for("https://synap.env.example/v1") == "synap-env-key"
    assert key_for("https://SYNAP.env.example:443/other") == "synap-env-key"
    assert key_for(_DEFAULT_API_BASE) is None


def test_synap_explicit_key_is_kept_for_any_origin(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SYNAP_API_KEY", "synap-env-key")
    monkeypatch.delenv("SYNAP_API_BASE", raising=False)

    _, _, api_key, _ = get_llm_provider(
        model="synap/qwen3-coder-30b",
        custom_llm_provider=None,
        api_base="https://self-hosted.example/v1",
        api_key="explicit-key",
    )

    assert api_key == "explicit-key"


@pytest.mark.parametrize("model", SYNAP_CHAT_MODELS)
def test_synap_model_cost_and_capabilities(model: str):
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
        custom_llm_provider="synap",
    )
    cached_prompt_cost, _ = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cache_read_input_tokens=1_000_000,
        custom_llm_provider="synap",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000_000)
    # Rows without a published cache price bill cached prompt tokens at the normal input price.
    cache_read_cost_per_token: Final = entry.get("cache_read_input_token_cost", entry["input_cost_per_token"])
    assert cached_prompt_cost == pytest.approx(cache_read_cost_per_token * 1_000_000)
    assert supports_prompt_caching(model) is ("cache_read_input_token_cost" in entry)
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["litellm_provider"] == "synap"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_synap_wildcard_expands_to_every_synap_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("synap/*")) == set(SYNAP_MODELS)


def test_synap_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("synap/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("synap/a-model-not-in-the-cost-map") is False


def test_synap_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    synap_entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("synap/")}

    assert synap_entries
    assert tuple(sorted(synap_entries)) == SYNAP_MODELS
    assert synap_entries == {name: backup[name] for name in synap_entries}


def test_synap_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    synap: Final = next(provider for provider in providers if provider["litellm_provider"] == "synap")

    assert synap["provider"] == "SYNAP"
    assert synap["provider_display_name"] == "Synap402"
    assert synap["default_model_placeholder"] in SYNAP_MODELS
    assert {field["key"]: field["required"] for field in synap["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_synap_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["synap"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["synap"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["low", "high"])
def test_synap_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="synap/gpt-oss-20b",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="synap-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer synap-test-key"
    assert body["model"] == "gpt-oss-20b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from Synap402"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_synap_embedding_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(model=_EMBEDDING_MODEL, input=["Say hello"], api_key="synap-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "qwen3-embedding-0.6b"
    assert body["input"] == ["Say hello"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        5 * litellm.model_cost[_EMBEDDING_MODEL]["input_cost_per_token"]
    )


def test_synap_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="synap/qwen3-coder-30b",
            input="Say hello",
            api_key="synap-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer synap-test-key"
    assert body["model"] == "qwen3-coder-30b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Synap402"


@pytest.mark.asyncio
async def test_synap_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="synap/qwen3-coder-30b",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="synap-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer synap-test-key"
    assert body["model"] == "qwen3-coder-30b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Synap402" for block in response["content"])
