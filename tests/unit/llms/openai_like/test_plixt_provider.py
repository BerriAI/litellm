import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.plixt.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_CHAT_MODEL: Final = "plixt/deepseek-v4.1-flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_plixt",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "pong", "reasoning_content": "Say pong"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "total_tokens": 105,
        "prompt_tokens_details": {"cached_tokens": 80},
    },
}
_MESSAGE_RESPONSE: Final = {
    "id": "msg_plixt",
    "type": "message",
    "role": "assistant",
    "model": "deepseek-v4.1-flash",
    "content": [{"type": "text", "text": "pong"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 1},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_PLIXT_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("plixt/"))


def test_plixt_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLIXT_API_KEY", "plixt-environment-key")

    assert get_llm_provider(model=_CHAT_MODEL) == (
        "deepseek-v4.1-flash",
        "plixt",
        "plixt-environment-key",
        _DEFAULT_API_BASE,
    )
    assert get_llm_provider(
        model=_CHAT_MODEL, api_key="plixt-explicit-key", api_base="https://gateway.example/v1"
    ) == ("deepseek-v4.1-flash", "plixt", "plixt-explicit-key", "https://gateway.example/v1")


@pytest.mark.usefixtures("local_model_cost_map")
def test_plixt_chat_forwards_reasoning_and_bills_cached_tokens_at_the_cached_rate() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say pong"}],
            max_tokens=32,
            reasoning_effort="low",
            api_key="plixt-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer plixt-test-key"
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say pong"}]
    assert body["max_tokens"] == 32
    assert body["reasoning_effort"] == "low"
    assert response.choices[0].message.content == "pong"
    assert response.choices[0].message.reasoning_content == "Say pong"

    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    expected: Final = (
        20 * row["input_cost_per_token"] + 80 * row["cache_read_input_token_cost"] + 5 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert row["reasoning_effort_levels"] == ["low", "high", "max"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
async def test_plixt_anthropic_messages_go_to_the_native_messages_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PLIXT_API_KEY", "plixt-environment-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(_MESSAGES_URL).respond(200, json=_MESSAGE_RESPONSE)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=32,
            stop_sequences=["END"],
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert request.headers["authorization"] == "Bearer plixt-environment-key"
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["stop_sequences"] == ["END"]
    assert response["content"][0]["text"] == "pong"


def test_plixt_wildcard_lists_every_plixt_row() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert len(_PLIXT_ROWS) == 11
    assert set(get_known_models_from_wildcard("plixt/*")) == _PLIXT_ROWS
