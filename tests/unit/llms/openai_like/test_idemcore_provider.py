import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.idemcore.net/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_idemcore",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "qwen3.8-27b-idna",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Idemcore"},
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
IDEMCORE_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("idemcore/")))


def test_idemcore_is_a_registered_provider():
    assert litellm.LlmProviders.IDEMCORE.value == "idemcore"
    assert "idemcore" in litellm.provider_list
    assert "idemcore" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_idemcore_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "idemcore-test-key")
    monkeypatch.delenv("IDEMCORE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="idemcore/qwen3.8-27b-idna",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "qwen3.8-27b-idna"
    assert provider == "idemcore"
    assert api_key == "idemcore-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_idemcore_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "idemcore-env-key")
    monkeypatch.setenv("IDEMCORE_API_BASE", "https://idemcore.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="idemcore/qwen3.8-27b-idna",
        custom_llm_provider=None,
        api_base="https://idemcore.internal.example/v1",
        api_key="idemcore-explicit-key",
    )

    assert provider == "idemcore"
    assert api_key == "idemcore-explicit-key"
    assert api_base == "https://idemcore.internal.example/v1"


def test_idemcore_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "idemcore-env-key")
    monkeypatch.setenv("IDEMCORE_API_BASE", "https://idemcore.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="idemcore/qwen3.8-27b-idna",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "idemcore"
    assert api_base == "https://idemcore.env.example/v1"


def test_idemcore_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "idemcore-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="gpt-oss-120b",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "gpt-oss-120b"
    assert provider == "idemcore"
    assert api_key == "idemcore-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", IDEMCORE_MODELS)
def test_idemcore_model_cost_and_capabilities(model: str):
    from litellm.cost.dispatch import cost_per_token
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
        custom_llm_provider="idemcore",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000_000)
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["max_input_tokens"] == entry["max_input_tokens"]
    assert model_info["litellm_provider"] == "idemcore"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_idemcore_wildcard_expands_to_every_idemcore_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("idemcore/*")) == set(IDEMCORE_MODELS)


def test_idemcore_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    idemcore_entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("idemcore/")}

    assert idemcore_entries
    assert tuple(sorted(idemcore_entries)) == IDEMCORE_MODELS
    assert idemcore_entries == {name: backup[name] for name in idemcore_entries}


def test_idemcore_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    idemcore: Final = next(provider for provider in providers if provider["litellm_provider"] == "idemcore")

    assert idemcore["provider"] == "IDEMCORE"
    assert idemcore["provider_display_name"] == "Idemcore"
    assert idemcore["default_model_placeholder"] in IDEMCORE_MODELS
    assert {field["key"]: field["required"] for field in idemcore["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_idemcore_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["idemcore"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["idemcore"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


def test_idemcore_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="idemcore/qwen3.8-27b-idna",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=64,
            temperature=0,
            api_key="idemcore-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer idemcore-test-key"
    assert body["model"] == "qwen3.8-27b-idna"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert body["temperature"] == 0
    assert response.choices[0].message.content == "Hello from Idemcore"
    assert response._hidden_params["custom_llm_provider"] == "idemcore"


def test_idemcore_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="idemcore/qwen3.8-27b-idna",
            input="Say hello",
            api_key="idemcore-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer idemcore-test-key"
    assert body["model"] == "qwen3.8-27b-idna"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Idemcore"


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [(400, litellm.BadRequestError), (401, litellm.AuthenticationError), (429, litellm.RateLimitError)],
)
def test_idemcore_upstream_errors_map_to_litellm_exceptions(status_code: int, expected_error: type[Exception]):
    error_body: Final = {"error": {"message": "upstream error", "type": "invalid_request_error"}}
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(status_code, json=error_body)
        with pytest.raises(expected_error) as raised:
            litellm.completion(
                model="idemcore/qwen3.8-27b-idna",
                messages=[{"role": "user", "content": "Say hello"}],
                api_key="idemcore-test-key",
                num_retries=0,
            )

    assert raised.value.llm_provider == "idemcore"
