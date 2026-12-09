import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import LlmProviders

_DEFAULT_API_BASE: Final = "https://api.waveformer.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_CHAT_MODEL: Final = "waveformer/riptide-1"
_ANTHROPIC_MESSAGE: Final = {
    "id": "msg_waveformer",
    "type": "message",
    "role": "assistant",
    "model": "waveformer/riptide-1",
    "content": [{"type": "text", "text": "Hello from Waveformer Riptide 1"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 5},
}
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_waveformer",
    "object": "chat.completion",
    "created": 1_796_515_200,
    "model": "waveformer/riptide-1",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello from Waveformer Riptide 1",
                "reasoning_content": "Greet the user",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_REPO_ROOT: Final = Path(litellm.__file__).parent.parent
_COST_MAP_ROWS: Final = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text())
_WAVEFORMER_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("waveformer/"))


def test_waveformer_registered_as_openai_compatible_provider() -> None:
    assert LlmProviders.WAVEFORMER.value == "waveformer"
    assert "waveformer" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_waveformer_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WAVEFORMER_API_KEY", "wf_live_test_key")
    monkeypatch.delenv("WAVEFORMER_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("riptide-1", "waveformer", "wf_live_test_key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://waveformer.env.example/v1", "wf_live_env_key"),
        (
            "https://waveformer.explicit.example/v1",
            "wf_live_explicit_key",
            "https://waveformer.explicit.example/v1",
            "wf_live_explicit_key",
        ),
    ),
)
def test_waveformer_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
) -> None:
    monkeypatch.setenv("WAVEFORMER_API_KEY", "wf_live_env_key")
    monkeypatch.setenv("WAVEFORMER_API_BASE", "https://waveformer.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("waveformer", expected_api_key, expected_api_base)


def test_waveformer_chat_completion_request() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="wf_live_test_key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer wf_live_test_key"
    assert body["model"] == "riptide-1"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Waveformer Riptide 1"
    assert response.choices[0].message.reasoning_content == "Greet the user"


@pytest.mark.usefixtures("local_model_cost_map")
def test_waveformer_chat_cost_bills_cached_prompt_tokens_at_cached_rate() -> None:
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    assert row["input_cost_per_token"] == pytest.approx(0.0000002)
    assert row["output_cost_per_token"] == pytest.approx(0.0000008)
    assert row["cache_read_input_token_cost"] == pytest.approx(0.00000003)
    assert row["max_input_tokens"] == 262144
    assert row["max_output_tokens"] == 131072
    assert row["supports_vision"] is True
    assert row["supports_function_calling"] is True
    assert row["supports_reasoning"] is True
    assert row["supports_response_schema"] is True

    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="wf_live_test_key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 5 * row["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.asyncio
async def test_waveformer_anthropic_messages_request_uses_native_messages_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(200, json=_ANTHROPIC_MESSAGE)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="wf_live_test_key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer wf_live_test_key"
    assert body["model"] == "riptide-1"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Waveformer Riptide 1" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_waveformer_wildcard_lists_live_model() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _WAVEFORMER_ROWS == frozenset({_CHAT_MODEL})
    assert set(get_known_models_from_wildcard("waveformer/*")) == _WAVEFORMER_ROWS


def test_waveformer_backup_files_match_root_files() -> None:
    assert (_REPO_ROOT / "model_prices_and_context_window.json").read_bytes() == (
        _REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"
    ).read_bytes()
    assert (_REPO_ROOT / "provider_endpoints_support.json").read_bytes() == (
        _REPO_ROOT / "litellm" / "provider_endpoints_support_backup.json"
    ).read_bytes()
