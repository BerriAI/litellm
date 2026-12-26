import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

CHAT_URL: Final = "https://sinfano.com/v1/chat/completions"
MODEL: Final = "sf-glm5.3-fl-uncensored"
UNLISTED_MODEL: Final = "sf-model-the-map-has-not-listed"
TOOL: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}
TOOL_CALL: Final = {"id": "call-test", "type": "function", "function": {"name": "get_number", "arguments": "{}"}}


def _completion(message: dict[str, object], finish_reason: str, cached_tokens: int = 0) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


@pytest.mark.parametrize("provider_key", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_sinfano_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, provider_key: str | None, asynchronous: bool
) -> None:
    monkeypatch.delenv("SINFANO_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    request: Final = {
        "model": f"sinfano/{MODEL}",
        "messages": [{"role": "user", "content": "Hello"}],
        "api_key": provider_key,
        "num_retries": 0,
    }
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(CHAT_URL).respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="SINFANO_API_KEY"):
                await litellm.acompletion(**request)
        else:
            with pytest.raises(litellm.AuthenticationError, match="SINFANO_API_KEY"):
                litellm.completion(**request)
        assert len(upstream.calls) == 0


def test_sinfano_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SINFANO_API_BASE", raising=False)
    monkeypatch.setenv("SINFANO_API_KEY", "fake-environment-key")
    assert get_llm_provider(model=f"sinfano/{MODEL}") == (
        MODEL,
        "sinfano",
        "fake-environment-key",
        "https://sinfano.com/v1",
    )
    assert get_llm_provider(
        model=f"sinfano/{MODEL}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (MODEL, "sinfano", "fake-explicit-key", "https://gateway.example/v1")
    monkeypatch.setenv("SINFANO_API_BASE", "https://environment.example/v1")
    assert get_llm_provider(model=f"sinfano/{MODEL}")[3] == "https://environment.example/v1"


@pytest.mark.parametrize("cached_tokens", [0, 80])
def test_sinfano_chat_forwards_tools_and_prices_cached_tokens(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, cached_tokens: int
) -> None:
    monkeypatch.setenv("SINFANO_API_KEY", "fake-environment-key")
    with respx.mock() as upstream:
        route: Final = upstream.post(CHAT_URL).respond(
            200, json=_completion({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls", cached_tokens)
        )
        response: Final = litellm.completion(
            model=f"sinfano/{MODEL}",
            messages=[{"role": "user", "content": "Get a number"}],
            max_tokens=64,
            tools=[TOOL],
            tool_choice="required",
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Get a number"}],
        "max_tokens": 64,
        "tools": [TOOL],
        "tool_choice": "required",
    }
    assert response.choices[0].message.tool_calls[0].model_dump() == TOOL_CALL
    rates: Final = litellm.model_cost[f"sinfano/{MODEL}"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        (100 - cached_tokens) * rates["input_cost_per_token"]
        + cached_tokens * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )


# Sinfano answers 200 and ignores these fields, verified live on 2026-12-26, so the caller must hear about it here
@pytest.mark.parametrize(
    ("param", "value"), [("n", 2), ("logprobs", True), ("web_search_options", {"search_context_size": "low"})]
)
def test_a_field_sinfano_ignores_is_refused_or_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, param: str, value: object
) -> None:
    monkeypatch.setenv("SINFANO_API_KEY", "fake-environment-key")
    request: Final = {
        "model": f"sinfano/{MODEL}",
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 16,
        param: value,
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(CHAT_URL).respond(200, json=_completion({"content": "pong"}, "stop"))
        with pytest.raises(litellm.UnsupportedParamsError, match=param):
            litellm.completion(**request)
        assert route.call_count == 0
        litellm.completion(**request, drop_params=True)
    body: Final = json.loads(route.calls.last.request.content)
    assert param not in body
    assert body["max_tokens"] == 16


@pytest.mark.parametrize("model", [MODEL, UNLISTED_MODEL])
@pytest.mark.asyncio
async def test_a_coding_agent_request_with_thinking_and_tools_reaches_sinfano_chat(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, model: str
) -> None:
    monkeypatch.setenv("SINFANO_API_KEY", "fake-environment-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(CHAT_URL).respond(
            200, json=_completion({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls")
        )
        messages_response: Final = await litellm.anthropic.messages.acreate(
            model=f"sinfano/{model}",
            messages=[{"role": "user", "content": "Get a number"}],
            max_tokens=4096,
            thinking={"type": "enabled", "budget_tokens": 1024},
            tools=[{"name": "get_number", "input_schema": {"type": "object", "properties": {}}}],
        )
        responses_response: Final = litellm.responses(
            model=f"sinfano/{model}",
            input="Get a number",
            reasoning={"effort": "low"},
            tools=[{"type": "function", "name": "get_number", "parameters": {"type": "object", "properties": {}}}],
        )
    sent_tools: Final = [json.loads(call.request.content)["tools"][0]["function"]["name"] for call in route.calls]
    assert sent_tools == ["get_number", "get_number"]
    assert [block["name"] for block in messages_response["content"] if block["type"] == "tool_use"] == ["get_number"]
    assert [item.name for item in responses_response.output if item.type == "function_call"] == ["get_number"]
