import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.tokenlab.amd.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_amd_tokenlab",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "DeepSeek-V4.1-Flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Token Lab", "reasoning_content": "Say hi"},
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
# Model ids exactly as GET https://api.tokenlab.amd.com/v1/models lists them
_SERVED_MODELS: Final = (
    "DeepSeek-V4-Flash",
    "DeepSeek-V4.1-Flash",
    "Gemma-4-31B-IT",
    "MiniCPM-V-4.7-1B",
    "MiniCPM-V-4.7-35B-A3B",
    "MiniCPM5-2B",
    "Qwen3.8-27B",
)
AMD_TOKENLAB_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("amd_tokenlab/")))


def test_amd_tokenlab_is_a_registered_provider():
    assert litellm.LlmProviders.AMD_TOKENLAB.value == "amd_tokenlab"
    assert "amd_tokenlab" in litellm.provider_list
    assert "amd_tokenlab" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_amd_tokenlab_cost_map_lists_every_served_model():
    assert AMD_TOKENLAB_MODELS == tuple(sorted(f"amd_tokenlab/{model}" for model in _SERVED_MODELS))


def test_amd_tokenlab_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-test-key")
    monkeypatch.delenv("AMD_TOKENLAB_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="amd_tokenlab/DeepSeek-V4.1-Flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "DeepSeek-V4.1-Flash"
    assert provider == "amd_tokenlab"
    assert api_key == "tokenlab-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_amd_tokenlab_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-env-key")
    monkeypatch.setenv("AMD_TOKENLAB_API_BASE", "https://tokenlab.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="amd_tokenlab/DeepSeek-V4.1-Flash",
        custom_llm_provider=None,
        api_base="https://tokenlab.internal.example/v1",
        api_key="tokenlab-explicit-key",
    )

    assert provider == "amd_tokenlab"
    assert api_key == "tokenlab-explicit-key"
    assert api_base == "https://tokenlab.internal.example/v1"


def test_amd_tokenlab_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-env-key")
    monkeypatch.setenv("AMD_TOKENLAB_API_BASE", "https://tokenlab.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="amd_tokenlab/DeepSeek-V4.1-Flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "amd_tokenlab"
    assert api_base == "https://tokenlab.env.example/v1"


def test_amd_tokenlab_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="DeepSeek-V4.1-Flash",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "DeepSeek-V4.1-Flash"
    assert provider == "amd_tokenlab"
    assert api_key == "tokenlab-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", AMD_TOKENLAB_MODELS)
def test_amd_tokenlab_model_is_free_and_reports_its_capabilities(model: str):
    from litellm.cost_calculator import cost_per_token
    from litellm.utils import supports_function_calling, supports_reasoning, supports_response_schema, supports_vision

    entry: Final = litellm.model_cost[model]
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        custom_llm_provider="amd_tokenlab",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == 0.0
    assert completion_cost == 0.0
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["max_output_tokens"] <= model_info["max_input_tokens"]
    assert model_info["litellm_provider"] == "amd_tokenlab"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_reasoning(model) is True
    assert supports_response_schema(model) is True
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_amd_tokenlab_wildcard_expands_to_every_amd_tokenlab_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("amd_tokenlab/*")) == set(AMD_TOKENLAB_MODELS)


def test_amd_tokenlab_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("amd_tokenlab/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("amd_tokenlab/a-model-not-in-the-cost-map") is True


def test_amd_tokenlab_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("amd_tokenlab/")}

    assert tuple(sorted(entries)) == AMD_TOKENLAB_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_amd_tokenlab_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    tokenlab: Final = next(provider for provider in providers if provider["litellm_provider"] == "amd_tokenlab")

    assert tokenlab["provider"] == "AMD_TOKENLAB"
    assert tokenlab["provider_display_name"] == "AMD Token Lab"
    assert tokenlab["default_model_placeholder"] in AMD_TOKENLAB_MODELS
    assert {field["key"]: field["required"] for field in tokenlab["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_amd_tokenlab_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["amd_tokenlab"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["amd_tokenlab"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["none", "max"])
def test_amd_tokenlab_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="amd_tokenlab/DeepSeek-V4.1-Flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="tokenlab-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer tokenlab-test-key"
    assert request.headers.get_list("x-source") == ["litellm"]
    assert body["model"] == "DeepSeek-V4.1-Flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from Token Lab"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.parametrize("header_kwarg", ["headers", "extra_headers"])
@pytest.mark.parametrize(
    ("caller_headers", "expected_source"),
    [
        pytest.param({"X-Request-Tag": "nightly"}, "litellm", id="other_caller_header_keeps_x_source"),
        pytest.param({"X-Source": "my-app", "X-Request-Tag": "nightly"}, "my-app", id="caller_x_source_wins"),
        pytest.param({"x-source": "my-app", "X-Request-Tag": "nightly"}, "my-app", id="caller_x_source_any_casing"),
    ],
)
def test_amd_tokenlab_x_source_header_merges_with_caller_headers(
    header_kwarg: str, caller_headers: dict[str, str], expected_source: str
):
    sent_headers: Final = dict(caller_headers)

    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model="amd_tokenlab/DeepSeek-V4.1-Flash",
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="tokenlab-test-key",
            **{header_kwarg: sent_headers},
        )

    request: Final = route.calls.last.request
    assert request.headers.get_list("x-source") == [expected_source]
    assert request.headers.get_list("x-request-tag") == ["nightly"]
    assert sent_headers == caller_headers


def test_amd_tokenlab_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="amd_tokenlab/DeepSeek-V4.1-Flash",
            input="Say hello",
            api_key="tokenlab-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer tokenlab-test-key"
    assert request.headers.get_list("x-source") == ["litellm"]
    assert body["model"] == "DeepSeek-V4.1-Flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Token Lab"


@pytest.mark.asyncio
async def test_amd_tokenlab_anthropic_messages_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="amd_tokenlab/DeepSeek-V4.1-Flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="tokenlab-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer tokenlab-test-key"
    assert request.headers.get_list("x-source") == ["litellm"]
    assert body["model"] == "DeepSeek-V4.1-Flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Token Lab" for block in response["content"])
