import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.ulkcloud.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl-ulk",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "glm-5.3",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from ULK Cloud", "reasoning_content": "Say hi"},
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
_RESPONSE: Final = {
    "id": "resp_ulk",
    "object": "response",
    "created_at": 1_790_000_000,
    "model": "glm-5.3",
    "status": "completed",
    "output": [
        {
            "id": "msg_ulk",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello from ULK Cloud", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
_PACKAGE_ROOT: Final = Path(litellm.__file__).parent
_COST_MAP: Final = json.loads((_PACKAGE_ROOT.parent / "model_prices_and_context_window.json").read_text())
ULK_CLOUD_MODELS: Final = tuple(
    sorted(name for name, row in _COST_MAP.items() if row.get("litellm_provider") == "ulk_cloud")
)


def test_ulk_cloud_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ULK_CLOUD_API_KEY", "ulk-env-key")
    monkeypatch.delenv("ULK_CLOUD_API_BASE", raising=False)

    assert get_llm_provider(model="ulk_cloud/glm-5.3") == ("glm-5.3", "ulk_cloud", "ulk-env-key", _DEFAULT_API_BASE)


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://ulk.env.example/v1", "ulk-env-key"),
        ("https://ulk.internal.example/v1", "ulk-explicit-key", "https://ulk.internal.example/v1", "ulk-explicit-key"),
    ),
)
def test_ulk_cloud_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("ULK_CLOUD_API_KEY", "ulk-env-key")
    monkeypatch.setenv("ULK_CLOUD_API_BASE", "https://ulk.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="ulk_cloud/glm-5.3", api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("ulk_cloud", expected_api_key, expected_api_base)


def test_ulk_cloud_api_base_routes_an_unprefixed_model_to_ulk_cloud(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ULK_CLOUD_API_KEY", "ulk-env-key")

    model, provider, api_key, _ = get_llm_provider(model="glm-5.3", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("glm-5.3", "ulk_cloud", "ulk-env-key")


def test_ulk_cloud_chat_completion_sends_only_openai_fields():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="ulk_cloud/glm-5.3",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="ulk-test-key",
        )

    request: Final = route.calls.last.request
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ulk-test-key"
    assert json.loads(request.content) == {
        "model": "glm-5.3",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_completion_tokens": 64,
        "reasoning_effort": "high",
    }
    assert response.choices[0].message.content == "Hello from ULK Cloud"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.parametrize(
    ("model", "forwards_tools"),
    (("ulk_cloud/glm-5.3", True), ("ulk_cloud/ulk-3-abliterated", False)),
)
def test_ulk_cloud_tools_reach_only_models_that_support_them(model: str, forwards_tools: bool):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            drop_params=True,
            api_key="ulk-test-key",
        )

    tools: Final = {"tools": [_WEATHER_TOOL], "tool_choice": "auto"} if forwards_tools else {}
    assert json.loads(route.calls.last.request.content) == {
        "model": model.removeprefix("ulk_cloud/"),
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        **tools,
    }


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ULK_CLOUD_MODELS)
def test_ulk_cloud_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate(model: str):
    row: Final = _COST_MAP[model]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, json={**_CHAT_COMPLETION, "model": model.removeprefix("ulk_cloud/")}
        )
        response: Final = litellm.completion(
            model=model, messages=[{"role": "user", "content": "Say hello"}], api_key="ulk-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_ulk_cloud_responses_request_reaches_the_native_responses_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSE)
        response: Final = litellm.responses(model="ulk_cloud/glm-5.3", input="Say hello", api_key="ulk-test-key")

    request: Final = route.calls.last.request
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ulk-test-key"
    assert json.loads(request.content) == {"model": "glm-5.3", "input": "Say hello"}
    assert response.output[0].content[0].text == "Hello from ULK Cloud"


@pytest.mark.asyncio
async def test_ulk_cloud_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="ulk_cloud/glm-5.3",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="ulk-test-key",
        )

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content) == {
        "model": "glm-5.3",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
    }
    assert any(block.get("text") == "Hello from ULK Cloud" for block in response["content"])


@pytest.mark.parametrize("model", ULK_CLOUD_MODELS)
def test_ulk_cloud_model_info_matches_its_cost_map_row(model: str):
    from litellm.utils import supports_function_calling, supports_reasoning, supports_vision

    row: Final = _COST_MAP[model]
    model_info: Final = litellm.get_model_info(model)

    assert model_info["litellm_provider"] == "ulk_cloud"
    assert model_info["max_output_tokens"] == row["max_output_tokens"]
    assert model_info["max_input_tokens"] == row["max_input_tokens"]
    assert supports_function_calling(model) is row["supports_function_calling"]
    assert supports_reasoning(model) is row["supports_reasoning"]
    assert supports_vision(model) is ("image" in row["supported_modalities"])


def test_ulk_cloud_model_missing_from_the_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_vision

    assert supports_function_calling("ulk_cloud/a-model-not-in-the-cost-map") is True
    assert supports_vision("ulk_cloud/a-model-not-in-the-cost-map") is False


@pytest.mark.usefixtures("local_model_cost_map")
def test_ulk_cloud_wildcard_lists_every_ulk_cloud_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert ULK_CLOUD_MODELS
    assert set(get_known_models_from_wildcard("ulk_cloud/*")) == set(ULK_CLOUD_MODELS)


def test_ulk_cloud_backup_registries_mirror_the_root_files():
    backup_cost_map: Final = json.loads((_PACKAGE_ROOT / "model_prices_and_context_window_backup.json").read_text())
    root_endpoints: Final = json.loads((_PACKAGE_ROOT.parent / "provider_endpoints_support.json").read_text())
    backup_endpoints: Final = json.loads((_PACKAGE_ROOT / "provider_endpoints_support_backup.json").read_text())

    assert {name: _COST_MAP[name] for name in ULK_CLOUD_MODELS} == {
        name: backup_cost_map[name] for name in ULK_CLOUD_MODELS
    }
    assert root_endpoints["providers"]["ulk_cloud"] == backup_endpoints["providers"]["ulk_cloud"]


def test_ulk_cloud_is_available_in_the_add_model_form():
    fields_path: Final = _PACKAGE_ROOT / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    ulk_cloud: Final = next(provider for provider in providers if provider["litellm_provider"] == "ulk_cloud")

    assert ulk_cloud["default_model_placeholder"] in ULK_CLOUD_MODELS
    assert {field["key"]: field["required"] for field in ulk_cloud["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }
