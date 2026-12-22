import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

OATHBREAKER_MODELS: Final = (
    "oathbreaker-glm-5.3",
    "oathbreaker-glm-5.4",
    "oathbreaker-glm-5.3-flash",
    "oathbreaker-deepseek-v4.1-flash",
    "oathbreaker-deepseek-v4.1-flash-1214",
    "oathbreaker-deepseek-v4.1-flash-fast",
    "oathbreaker-kimi-k3.1-pro",
    "oathbreaker-qwen4-35b-a3b",
)


@pytest.mark.parametrize("provider_key", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_oathbreaker_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, provider_key: str | None, asynchronous: bool
) -> None:
    monkeypatch.delenv("OATHBREAKER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://oathbreaker.ai/v1/chat/completions").respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="OATHBREAKER_API_KEY"):
                await litellm.acompletion(
                    model="oathbreaker/oathbreaker-glm-5.3",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        else:
            with pytest.raises(litellm.AuthenticationError, match="OATHBREAKER_API_KEY"):
                litellm.completion(
                    model="oathbreaker/oathbreaker-glm-5.3",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        assert len(upstream.calls) == 0


@pytest.mark.parametrize("model", OATHBREAKER_MODELS)
def test_oathbreaker_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    assert get_llm_provider(model=f"oathbreaker/{model}") == (
        model,
        "oathbreaker",
        "fake-environment-key",
        "https://oathbreaker.ai/v1",
    )
    assert get_llm_provider(
        model=f"oathbreaker/{model}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (model, "oathbreaker", "fake-explicit-key", "https://gateway.example/v1")


@pytest.mark.parametrize("cached_tokens", [0, 80])
@pytest.mark.parametrize("model", OATHBREAKER_MODELS)
def test_oathbreaker_chat_forwards_tools_and_accounts_for_cache(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, cached_tokens: int, model: str
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    tool: Final = {
        "type": "function",
        "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
    }
    tool_call: Final = {
        "id": "call-test",
        "type": "function",
        "function": {"name": "get_number", "arguments": "{}"},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post("https://oathbreaker.ai/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            },
        )
        response: Final = litellm.completion(
            model=f"oathbreaker/{model}",
            messages=[{"role": "user", "content": "Get a number"}],
            max_tokens=64,
            reasoning_effort="low",
            tools=[tool],
            tool_choice="required",
            parallel_tool_calls=False,
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert body == {
        "model": model,
        "messages": [{"role": "user", "content": "Get a number"}],
        "max_tokens": 64,
        "reasoning_effort": "low",
        "tools": [tool],
        "tool_choice": "required",
        "parallel_tool_calls": False,
    }
    assert response.choices[0].message.tool_calls[0].model_dump() == tool_call
    assert response.choices[0].finish_reason == "tool_calls"
    rates: Final = litellm.model_cost[f"oathbreaker/{model}"]
    expected: Final = (
        (100 - cached_tokens) * rates["input_cost_per_token"]
        + cached_tokens * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def _plain_chat_completion(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }


# Oathbreaker answers 400 to these fields, verified live on 2026-12-17 through the proxy:
# "The request contains unsupported fields: web_search_options, prompt_cache_key." (BerriAI/litellm#51231 review)
@pytest.mark.parametrize(
    ("param", "value"), [("prompt_cache_key", "session-1"), ("web_search_options", {"search_context_size": "low"})]
)
def test_a_field_oathbreaker_rejects_answers_400_or_drops_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, param: str, value: object
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    model: Final = "oathbreaker-qwen4-35b-a3b"
    with respx.mock() as upstream:
        route: Final = upstream.post("https://oathbreaker.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        with pytest.raises(litellm.UnsupportedParamsError, match=param):
            litellm.completion(
                model=f"oathbreaker/{model}", messages=[{"role": "user", "content": "ping"}], **{param: value}
            )
        assert route.call_count == 0

        litellm.completion(
            model=f"oathbreaker/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=16,
            drop_params=True,
            **{param: value},
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert param not in body
    assert body["max_tokens"] == 16


def test_a_codex_style_responses_request_goes_to_oathbreaker_responses_with_its_fields(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    model: Final = "oathbreaker-qwen4-35b-a3b"
    shell_tool: Final = {
        "type": "function",
        "name": "shell",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    }
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post("https://oathbreaker.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        route: Final = upstream.post("https://oathbreaker.ai/v1/responses").respond(
            200,
            json={
                "id": "resp_oathbreaker",
                "object": "response",
                "created_at": 1,
                "model": model,
                "status": "completed",
                "output": [
                    {
                        "id": "msg_oathbreaker",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            },
        )
        response: Final = litellm.responses(
            model=f"oathbreaker/{model}",
            input="ping",
            tools=[shell_tool],
            reasoning={"effort": "high"},
            prompt_cache_key="codex-session",
            store=False,
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert body["model"] == model
    assert body["prompt_cache_key"] == "codex-session"
    assert body["store"] is False
    assert [tool["name"] for tool in body["tools"]] == ["shell"]
    assert response.output[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_an_anthropic_messages_request_goes_to_oathbreaker_messages_with_stop_sequences(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    model: Final = "oathbreaker-qwen4-35b-a3b"
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post("https://oathbreaker.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        route: Final = upstream.post("https://oathbreaker.ai/v1/messages").respond(
            200,
            json={
                "id": "msg_oathbreaker",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            client=AsyncHTTPHandler(),
            model=f"oathbreaker/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=512,
            stop_sequences=["END"],
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert body["model"] == model
    assert body["stop_sequences"] == ["END"]
    assert response["content"][0]["text"] == "pong"


@pytest.mark.parametrize("model", ["oathbreaker-qwen4-35b-a3b", "oathbreaker-model-the-map-has-not-listed"])
@pytest.mark.parametrize(
    "thinking_params",
    [
        {"thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "low"}},
        {"thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "max"}},
        {"thinking": {"type": "enabled", "budget_tokens": 2048}},
    ],
)
@pytest.mark.asyncio
async def test_a_callers_thinking_and_effort_reach_oathbreaker_messages_unchanged(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, model: str, thinking_params: dict[str, object]
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post("https://oathbreaker.ai/v1/messages").respond(
            200,
            json={
                "id": "msg_oathbreaker",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )
        await litellm.anthropic.messages.acreate(
            client=AsyncHTTPHandler(),
            model=f"oathbreaker/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=4096,
            **thinking_params,
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert {key: body.get(key) for key in thinking_params} == thinking_params
    assert ("output_config" in body) == ("output_config" in thinking_params)


def test_a_model_the_map_has_not_listed_keeps_its_tools_and_stays_unpriced(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", "fake-environment-key")
    model: Final = "oathbreaker-model-the-map-has-not-listed"
    tool: Final = {
        "type": "function",
        "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post("https://oathbreaker.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        response: Final = litellm.completion(
            model=f"oathbreaker/{model}",
            messages=[{"role": "user", "content": "Get a number"}],
            max_tokens=64,
            tools=[tool],
            tool_choice="auto",
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == [tool]
    assert body["tool_choice"] == "auto"
    with pytest.raises(litellm.ModelNotMappedError):
        litellm.completion_cost(completion_response=response)
