import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://models.relace.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_CHAT_MODEL: Final = "relace/z-ai/glm-5.3-flash"
_UNLISTED_MODEL: Final = "relace/lit-model-missing-from-the-cost-map"
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up the weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_relace",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "z-ai/glm-5.3-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Relace", "reasoning_content": "Say hi"},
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
    "id": "resp_relace",
    "object": "response",
    "created_at": 1_790_000_000,
    "status": "completed",
    "error": None,
    "incomplete_details": None,
    "model": "z-ai/glm-5.3-flash",
    "output": [
        {
            "type": "reasoning",
            "id": "rs_relace_0",
            "status": "completed",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "Say hi"}],
        },
        {
            "type": "message",
            "id": "msg_relace_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello from Relace", "annotations": [], "logprobs": []}],
        },
    ],
    "instructions": None,
    "metadata": {},
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "temperature": None,
    "top_p": None,
    "text": {"format": {"type": "text"}},
    "store": False,
    "background": False,
    "previous_response_id": None,
    "truncation": "disabled",
    "usage": {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 4},
        "output_tokens": 3,
        "output_tokens_details": {"reasoning_tokens": 1},
        "total_tokens": 13,
    },
}
_MESSAGE: Final = {
    "id": "msg_relace",
    "type": "message",
    "role": "assistant",
    "model": "z-ai/glm-5.3-flash",
    "content": [
        {"type": "thinking", "thinking": "Say hi", "signature": ""},
        {"type": "text", "text": "Hello from Relace"},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 4, "output_tokens": 3},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_RELACE_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("relace/"))


def test_relace_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RELACE_API_KEY", "relace-test-key")
    monkeypatch.delenv("RELACE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("z-ai/glm-5.3-flash", "relace", "relace-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://relace.env.example/v1", "relace-env-key"),
        (
            "https://relace.internal.example/v1",
            "relace-explicit-key",
            "https://relace.internal.example/v1",
            "relace-explicit-key",
        ),
    ),
)
def test_relace_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("RELACE_API_KEY", "relace-env-key")
    monkeypatch.setenv("RELACE_API_BASE", "https://relace.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("relace", expected_api_key, expected_api_base)


def test_relace_api_base_routes_an_unprefixed_model_to_relace(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RELACE_API_KEY", "relace-env-key")

    model, provider, api_key, _ = get_llm_provider(model="z-ai/glm-5.3-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("z-ai/glm-5.3-flash", "relace", "relace-env-key")


def test_relace_chat_completion_sends_the_output_cap_as_max_tokens():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="relace-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer relace-test-key"
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Relace"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_relace_model_missing_from_the_cost_map_still_sends_tools_and_reasoning_effort():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=_UNLISTED_MODEL,
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            reasoning_effort="low",
            api_key="relace-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert _UNLISTED_MODEL not in _COST_MAP_ROWS
    assert body["model"] == "lit-model-missing-from-the-cost-map"
    assert body["tools"] == [_WEATHER_TOOL]
    assert body["tool_choice"] == "auto"
    assert body["reasoning_effort"] == "low"


@pytest.mark.usefixtures("local_model_cost_map")
def test_relace_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="relace-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_relace_responses_request_goes_to_the_responses_endpoint():
    with respx.mock(assert_all_called=False) as upstream:
        chat_route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSE)
        response: Final = litellm.responses(
            model=_CHAT_MODEL, input="Say hello", max_output_tokens=64, api_key="relace-test-key"
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert (route.call_count, chat_route.call_count) == (1, 0)
    assert request.headers["authorization"] == "Bearer relace-test-key"
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["input"] == "Say hello"
    assert body["max_output_tokens"] == 64
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Relace"


@pytest.mark.asyncio
async def test_relace_anthropic_messages_request_goes_to_the_messages_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        chat_route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(_MESSAGES_URL).respond(200, json=_MESSAGE)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="relace-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert (route.call_count, chat_route.call_count) == (1, 0)
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Relace" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_relace_wildcard_lists_every_relace_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _RELACE_ROWS
    assert set(get_known_models_from_wildcard("relace/*")) == _RELACE_ROWS
