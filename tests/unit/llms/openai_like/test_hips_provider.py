import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://ai.hips.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MODEL_ID: Final = "deepseek-v4.1-flash"
_MODEL: Final = f"hips/{_MODEL_ID}"
_KEY: Final = "-".join(("hips", "unit", "test"))
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_hips",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _MODEL_ID,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from HIPS", "reasoning_content": "Say hi"},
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
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_HIPS_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("hips/"))
_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}


def test_hips_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)
    monkeypatch.delenv("HIPS_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_MODEL)

    assert (model, provider, api_key, api_base) == (_MODEL_ID, "hips", _KEY, _DEFAULT_API_BASE)


@pytest.mark.parametrize(
    ("explicit_api_base", "expected_api_base"),
    ((None, "https://hips.env.example/v1"), ("https://hips.explicit.example/v1", "https://hips.explicit.example/v1")),
)
def test_hips_api_base_prefers_the_explicit_value_then_env(
    monkeypatch: pytest.MonkeyPatch, explicit_api_base: str | None, expected_api_base: str
) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)
    monkeypatch.setenv("HIPS_API_BASE", "https://hips.env.example/v1")

    _, provider, _, api_base = get_llm_provider(model=_MODEL, api_base=explicit_api_base)

    assert (provider, api_base) == ("hips", expected_api_base)


def test_hips_api_base_routes_an_unprefixed_model_to_hips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)

    model, provider, api_key, _ = get_llm_provider(model=_MODEL_ID, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (_MODEL_ID, "hips", _KEY)


def test_hips_chat_completion_sends_tools_and_reasoning_effort() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            tools=[_TOOL],
            tool_choice="auto",
            api_key=_KEY,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert body == {
        "model": _MODEL_ID,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_completion_tokens": 64,
        "reasoning_effort": "high",
        "tools": [_TOOL],
        "tool_choice": "auto",
    }
    assert response.choices[0].message.content == "Hello from HIPS"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.parametrize(
    "refused",
    (
        {"modalities": ["text"]},
        {"prediction": {"type": "content", "content": "Hello"}},
        {"web_search_options": {}},
        {"prompt_cache_retention": "24h"},
        {"n": 2},
        {"store": True},
        {"service_tier": "flex"},
    ),
    ids=lambda refused: next(iter(refused)),
)
def test_hips_refuses_or_drops_what_the_api_does_not_accept(refused: Mapping[str, object]) -> None:
    messages: Final = [{"role": "user", "content": "Say hello"}]
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.UnsupportedParamsError):
            litellm.completion(model=_MODEL, messages=messages, api_key=_KEY, **refused)
        assert route.call_count == 0

        litellm.completion(model=_MODEL, messages=messages, api_key=_KEY, drop_params=True, **refused)

    assert set(json.loads(route.calls.last.request.content)) == {"model", "messages"}


@pytest.mark.usefixtures("local_model_cost_map")
def test_hips_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate() -> None:
    row: Final = _COST_MAP_ROWS[_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key=_KEY
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_hips_responses_request_is_bridged_to_chat_completions() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_MODEL, input="Say hello", api_key=_KEY)

    body: Final = json.loads(route.calls.last.request.content)
    assert body == {"model": _MODEL_ID, "messages": [{"role": "user", "content": "Say hello"}]}
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from HIPS"


@pytest.mark.asyncio
async def test_hips_anthropic_messages_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_MODEL, messages=[{"role": "user", "content": "Say hello"}], max_tokens=32, api_key=_KEY
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body == {"model": _MODEL_ID, "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 32}
    assert any(block.get("text") == "Hello from HIPS" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_hips_models_are_listed_for_the_provider_and_its_wildcard() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _MODEL in _HIPS_ROWS
    assert set(litellm.models_by_provider["hips"]) == _HIPS_ROWS
    assert set(get_known_models_from_wildcard("hips/*")) == _HIPS_ROWS
