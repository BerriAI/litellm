import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.aifromu.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_CHAT_MODEL: Final = "aifromu/sol-6.2"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_aifromu",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "sol-6.2",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from AI From U"},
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
    "id": "resp_aifromu",
    "object": "response",
    "created_at": 1_790_000_000,
    "model": "sol-6.2",
    "status": "completed",
    "output": [
        {
            "id": "msg_aifromu",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello from AI From U", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_AIFROMU_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("aifromu/"))


def test_aifromu_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AI_FROM_U_API_KEY", "aifromu-test-key")
    monkeypatch.delenv("AI_FROM_U_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("sol-6.2", "aifromu", "aifromu-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://aifromu.env.example/v1", "aifromu-env-key"),
        (
            "https://aifromu.internal.example/v1",
            "aifromu-explicit-key",
            "https://aifromu.internal.example/v1",
            "aifromu-explicit-key",
        ),
    ),
)
def test_aifromu_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("AI_FROM_U_API_KEY", "aifromu-env-key")
    monkeypatch.setenv("AI_FROM_U_API_BASE", "https://aifromu.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("aifromu", expected_api_key, expected_api_base)


def test_aifromu_api_base_routes_an_unprefixed_model_to_aifromu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AI_FROM_U_API_KEY", "aifromu-env-key")

    model, provider, api_key, _ = get_llm_provider(model="sol-6.2", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("sol-6.2", "aifromu", "aifromu-env-key")


def test_aifromu_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="aifromu-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer aifromu-test-key"
    assert body["model"] == "sol-6.2"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from AI From U"


@pytest.mark.usefixtures("local_model_cost_map")
def test_aifromu_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="aifromu-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_aifromu_responses_request_uses_the_native_responses_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSE)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="aifromu-test-key")

    request: Final = route.calls.last.request
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer aifromu-test-key"
    assert json.loads(request.content)["model"] == "sol-6.2"
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from AI From U"


@pytest.mark.asyncio
async def test_aifromu_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="aifromu-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "sol-6.2"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from AI From U" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_aifromu_wildcard_lists_every_aifromu_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _AIFROMU_ROWS
    assert set(get_known_models_from_wildcard("aifromu/*")) == _AIFROMU_ROWS
