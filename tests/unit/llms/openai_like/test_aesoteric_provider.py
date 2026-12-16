import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.reasoning_effort_capability import resolve_supported_reasoning_efforts
from litellm.utils import (
    supports_function_calling,
    supports_parallel_function_calling,
    supports_prompt_caching,
    supports_reasoning,
    supports_response_schema,
    supports_tool_choice,
    supports_vision,
)

_DEFAULT_API_BASE: Final = "https://api.aesoteric.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL_ID: Final = "DeepSeek-V4.1-Flash-1214-aeso"
_CHAT_MODEL: Final = f"aesoteric/{_CHAT_MODEL_ID}"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_aesoteric",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _CHAT_MODEL_ID,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Aesoteric", "reasoning_content": "Say hi"},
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
_REPO_ROOT: Final = Path(litellm.__file__).parent.parent
_COST_MAP_ROWS: Final = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text())
_AESOTERIC_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("aesoteric/"))


def test_aesoteric_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AESOTERIC_API_KEY", "aesoteric-test-key")
    monkeypatch.delenv("AESOTERIC_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == (_CHAT_MODEL_ID, "aesoteric", "aesoteric-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://aesoteric.env.example/v1", "aesoteric-env-key"),
        (
            "https://aesoteric.internal.example/v1",
            "aesoteric-explicit-key",
            "https://aesoteric.internal.example/v1",
            "aesoteric-explicit-key",
        ),
    ),
)
def test_aesoteric_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
) -> None:
    monkeypatch.setenv("AESOTERIC_API_KEY", "aesoteric-env-key")
    monkeypatch.setenv("AESOTERIC_API_BASE", "https://aesoteric.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("aesoteric", expected_api_key, expected_api_base)


def test_aesoteric_api_base_routes_unprefixed_model_to_aesoteric(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AESOTERIC_API_KEY", "aesoteric-env-key")

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL_ID, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key, api_base) == (_CHAT_MODEL_ID, "aesoteric", "aesoteric-env-key", _DEFAULT_API_BASE)


@pytest.mark.parametrize("reasoning_effort", ("none", "high", "max"))
def test_aesoteric_chat_completion_request(reasoning_effort: str) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="aesoteric-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer aesoteric-test-key"
    assert body["model"] == _CHAT_MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from Aesoteric"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_aesoteric_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate() -> None:
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="aesoteric-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_aesoteric_model_capabilities_match_cost_map() -> None:
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    info: Final = litellm.get_model_info(_CHAT_MODEL)

    assert info["litellm_provider"] == "aesoteric"
    assert info["mode"] == row["mode"]
    assert info["max_input_tokens"] == row["max_input_tokens"]
    assert info["max_output_tokens"] == row["max_output_tokens"]
    assert info["max_tokens"] == row["max_output_tokens"]
    assert supports_function_calling(_CHAT_MODEL) is row["supports_function_calling"]
    assert supports_parallel_function_calling(_CHAT_MODEL) is row["supports_parallel_function_calling"]
    assert supports_tool_choice(_CHAT_MODEL) is row["supports_tool_choice"]
    assert supports_reasoning(_CHAT_MODEL) is row["supports_reasoning"]
    assert supports_prompt_caching(_CHAT_MODEL) is row["supports_prompt_caching"]
    assert supports_response_schema(_CHAT_MODEL) is row["supports_response_schema"]
    assert supports_vision(_CHAT_MODEL) is ("image" in row["supported_modalities"])
    assert resolve_supported_reasoning_efforts(row, deployment_is_mapped=True) == tuple(row["reasoning_effort_levels"])


def test_aesoteric_uncatalogued_model_uses_provider_defaults() -> None:
    assert supports_function_calling("aesoteric/unlisted-model") is True
    assert supports_reasoning("aesoteric/unlisted-model") is True


def test_aesoteric_responses_request_is_bridged_to_chat_completions() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="aesoteric-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _CHAT_MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Aesoteric"


@pytest.mark.asyncio
async def test_aesoteric_anthropic_messages_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="aesoteric-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _CHAT_MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Aesoteric" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_aesoteric_wildcard_lists_every_aesoteric_row() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _AESOTERIC_ROWS
    assert set(get_known_models_from_wildcard("aesoteric/*")) == _AESOTERIC_ROWS


def test_aesoteric_registries_stay_in_sync() -> None:
    backup_cost_map: Final = json.loads(
        (_REPO_ROOT / "litellm/model_prices_and_context_window_backup.json").read_text()
    )
    assert {name: _COST_MAP_ROWS[name] for name in _AESOTERIC_ROWS} == {
        name: backup_cost_map[name] for name in _AESOTERIC_ROWS
    }

    root_endpoints: Final = json.loads((_REPO_ROOT / "provider_endpoints_support.json").read_text())["providers"][
        "aesoteric"
    ]
    backup_endpoints: Final = json.loads((_REPO_ROOT / "litellm/provider_endpoints_support_backup.json").read_text())[
        "providers"
    ]["aesoteric"]
    assert root_endpoints == backup_endpoints
    assert root_endpoints["endpoints"]["chat_completions"] is True
    assert root_endpoints["endpoints"]["embeddings"] is any(
        _COST_MAP_ROWS[name].get("mode") == "embedding" for name in _AESOTERIC_ROWS
    )
