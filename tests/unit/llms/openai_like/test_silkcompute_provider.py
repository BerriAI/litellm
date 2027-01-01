import json
from collections.abc import Mapping
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

BASE: Final = "https://api.silkcompute.com/v1"
MODELS: Final = (
    "kimi-k3.1-pro-uncensored",
    "hy4-uncensored",
    "deepseek-v4.1-flash-1214-uncensored",
    "glm-5.4-uncensored",
    "glm-5.3-uncensored",
    "glm-5.3-flash-uncensored",
    "qwen4-35b-a3b-uncensored",
    "ergo-1.0-cyber",
)
MODEL: Final = MODELS[0]
UNLISTED_MODEL: Final = "a-model-the-map-has-not-listed"
TOOL: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}
TOOL_CALL: Final = {"id": "call-test", "type": "function", "function": {"name": "get_number", "arguments": "{}"}}


@pytest.fixture(autouse=True)
def silkcompute_environment(monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> None:
    monkeypatch.setenv("SILKCOMPUTE_API_KEY", "fake-environment-key")
    monkeypatch.delenv("SILK_API_KEY", raising=False)
    monkeypatch.delenv("SILKCOMPUTE_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())


def _chat_completion(model: str, message: Mapping[str, object], cached_tokens: int = 0) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def _messages_reply(model: str) -> dict[str, object]:
    return {
        "id": "msg-test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "pong"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "cache_read_input_tokens": 80, "output_tokens": 5},
    }


def _expected_cost(model: str, cached_tokens: int) -> float:
    rates: Final = litellm.model_cost[f"silkcompute/{model}"]
    return (
        (100 - cached_tokens) * rates["input_cost_per_token"]
        + cached_tokens * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )


def test_silkcompute_api_key_wins_over_the_silk_api_key_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SILK_API_KEY", "fake-fallback-key")
    assert get_llm_provider(model=f"silkcompute/{MODEL}") == (MODEL, "silkcompute", "fake-environment-key", BASE)
    monkeypatch.delenv("SILKCOMPUTE_API_KEY")
    assert get_llm_provider(model=f"silkcompute/{MODEL}") == (MODEL, "silkcompute", "fake-fallback-key", BASE)


def test_explicit_credentials_win_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SILKCOMPUTE_API_BASE", "https://env.example/v1")
    assert get_llm_provider(model=f"silkcompute/{MODEL}") == (
        MODEL,
        "silkcompute",
        "fake-environment-key",
        "https://env.example/v1",
    )
    assert get_llm_provider(
        model=f"silkcompute/{MODEL}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (MODEL, "silkcompute", "fake-explicit-key", "https://gateway.example/v1")


def test_the_silkcompute_base_url_alone_selects_the_provider() -> None:
    assert get_llm_provider(model=MODEL, api_base=BASE) == (MODEL, "silkcompute", "fake-environment-key", BASE)


@pytest.mark.parametrize("key_name", ["SILKCOMPUTE_API_KEY", "SILK_API_KEY"])
def test_validate_environment_accepts_either_key_and_names_the_missing_one(
    monkeypatch: pytest.MonkeyPatch, key_name: str
) -> None:
    monkeypatch.delenv("SILKCOMPUTE_API_KEY")
    assert litellm.validate_environment(f"silkcompute/{MODEL}") == {
        "keys_in_environment": False,
        "missing_keys": ["SILKCOMPUTE_API_KEY"],
    }
    monkeypatch.setenv(key_name, "fake-key")
    assert litellm.validate_environment(f"silkcompute/{MODEL}") == {"keys_in_environment": True, "missing_keys": []}


def test_a_missing_key_fails_before_the_request_and_never_sends_the_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SILKCOMPUTE_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    with respx.mock(assert_all_called=False) as upstream:
        upstream.route().respond(401)
        with pytest.raises(litellm.AuthenticationError, match="SILKCOMPUTE_API_KEY"):
            litellm.completion(
                model=f"silkcompute/{MODEL}", messages=[{"role": "user", "content": "Hello"}], num_retries=0
            )
        with pytest.raises(litellm.AuthenticationError, match="SILKCOMPUTE_API_KEY"):
            litellm.text_completion(model=f"silkcompute/{MODEL}", prompt="Hello", num_retries=0)
        assert len(upstream.calls) == 0


@pytest.mark.parametrize("cached_tokens", [0, 80])
@pytest.mark.parametrize("model", MODELS)
def test_chat_sends_tools_and_effort_and_bills_cached_input(model: str, cached_tokens: int) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/chat/completions").respond(
            json=_chat_completion(model, {"content": None, "tool_calls": [TOOL_CALL]}, cached_tokens)
        )
        response: Final = litellm.completion(
            model=f"silkcompute/{model}",
            messages=[{"role": "user", "content": "Get a number"}],
            max_tokens=64,
            reasoning_effort="max",
            tools=[TOOL],
            tool_choice="auto",
            parallel_tool_calls=True,
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {
        "model": model,
        "messages": [{"role": "user", "content": "Get a number"}],
        "max_tokens": 64,
        "reasoning_effort": "max",
        "tools": [TOOL],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    assert response.choices[0].message.tool_calls[0].model_dump() == TOOL_CALL
    assert litellm.completion_cost(completion_response=response) == pytest.approx(_expected_cost(model, cached_tokens))


def test_streamed_reasoning_tool_calls_and_usage_are_rebuilt_whole() -> None:
    deltas: Final = (
        {"role": "assistant", "reasoning_content": "Think"},
        {"reasoning_content": "ing"},
        {"tool_calls": [{"index": 0, **TOOL_CALL, "function": {"name": "get_number", "arguments": '{"a"'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]},
    )
    chunk: Final = {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": MODEL}
    usage: Final = _chat_completion(MODEL, {}, cached_tokens=80)["usage"]
    events: Final = (
        *({**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas),
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {**chunk, "choices": [], "usage": usage},
    )
    messages: Final = [{"role": "user", "content": "Get a number"}]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/chat/completions").respond(
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
        )
        chunks: Final = tuple(
            litellm.completion(
                model=f"silkcompute/{MODEL}",
                messages=messages,
                tools=[TOOL],
                stream=True,
                stream_options={"include_usage": True},
            )
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert (body["stream"], body["stream_options"]) == (True, {"include_usage": True})
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks), messages=messages)
    message: Final = rebuilt.choices[0].message
    assert message.reasoning_content == "Thinking"
    assert [(call.id, call.function.name, call.function.arguments) for call in message.tool_calls] == [
        ("call-test", "get_number", '{"a":1}')
    ]
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    assert litellm.completion_cost(completion_response=rebuilt, model=f"silkcompute/{MODEL}") == pytest.approx(
        _expected_cost(MODEL, 80)
    )


def test_reasoning_and_media_in_the_history_reach_silkcompute_unchanged() -> None:
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            ],
        },
        {"role": "assistant", "content": "One moment", "reasoning_content": "I need 7", "tool_calls": [TOOL_CALL]},
        {"role": "tool", "tool_call_id": "call-test", "content": "7"},
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/chat/completions").respond(
            json=_chat_completion(MODEL, {"content": "Seven", "reasoning_content": "It is 7"})
        )
        response: Final = litellm.completion(model=f"silkcompute/{MODEL}", messages=messages, tools=[TOOL])
    assert json.loads(route.calls.last.request.content)["messages"] == messages
    assert response.choices[0].message.reasoning_content == "It is 7"


def test_text_completion_uses_the_native_completions_endpoint() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/completions").respond(
            json={
                "id": "cmpl-test",
                "object": "text_completion",
                "created": 1,
                "model": MODEL,
                "choices": [{"index": 0, "text": "pong", "finish_reason": "stop", "logprobs": None}],
                "usage": _chat_completion(MODEL, {}, cached_tokens=80)["usage"],
            }
        )
        response: Final = litellm.text_completion(model=f"silkcompute/{MODEL}", prompt="ping", max_tokens=8)
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {"model": MODEL, "prompt": "ping", "max_tokens": 8}
    assert response.choices[0].text == "pong"
    assert litellm.completion_cost(completion_response=response, model=f"silkcompute/{MODEL}") == pytest.approx(
        _expected_cost(MODEL, 80)
    )


def test_responses_requests_go_to_the_native_endpoint_and_bill_cached_input() -> None:
    tool: Final = {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {}}}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/responses").respond(
            json={
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "model": MODEL,
                "status": "completed",
                "output": [
                    {
                        "id": "msg-test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 5,
                    "total_tokens": 105,
                    "input_tokens_details": {"cached_tokens": 80},
                },
            }
        )
        response: Final = litellm.responses(
            model=f"silkcompute/{MODEL}", input="ping", tools=[tool], reasoning={"effort": "high"}, store=False
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert (body["model"], body["input"], body["reasoning"], body["store"]) == (
        MODEL,
        "ping",
        {"effort": "high"},
        False,
    )
    assert [sent["name"] for sent in body["tools"]] == ["shell"]
    assert response.output[0].content[0].text == "pong"
    assert litellm.completion_cost(completion_response=response, model=f"silkcompute/{MODEL}") == pytest.approx(
        _expected_cost(MODEL, 80)
    )


@pytest.mark.parametrize("model", [MODEL, UNLISTED_MODEL])
@pytest.mark.parametrize(
    "thinking_params",
    [
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}},
        {"thinking": {"type": "enabled", "budget_tokens": 2048}},
    ],
)
@pytest.mark.asyncio
async def test_messages_requests_go_to_the_native_endpoint_with_thinking_unchanged(
    model: str, thinking_params: dict[str, object]
) -> None:
    tool: Final = {"name": "get_number", "input_schema": {"type": "object", "properties": {}}}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/messages").respond(json=_messages_reply(model))
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"silkcompute/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=4096,
            stop_sequences=["END"],
            tools=[tool],
            **thinking_params,
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert {key: body[key] for key in ("thinking", "output_config") if key in body} == thinking_params
    assert (body["model"], body["stop_sequences"], body["tools"]) == (model, ["END"], [tool])
    assert response["content"][0]["text"] == "pong"


@pytest.mark.asyncio
async def test_messages_replies_bill_cache_reads_at_the_cached_rate() -> None:
    with respx.mock() as upstream:
        upstream.post(f"{BASE}/messages").respond(json=_messages_reply(MODEL))
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"silkcompute/{MODEL}", messages=[{"role": "user", "content": "ping"}], max_tokens=64
        )
    assert litellm.completion_cost(
        completion_response=response, model=f"silkcompute/{MODEL}", custom_llm_provider="silkcompute"
    ) == pytest.approx(_expected_cost(MODEL, 80))


def test_a_model_the_map_has_not_listed_keeps_tools_and_effort_and_stays_unpriced() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/chat/completions").respond(
            json=_chat_completion(UNLISTED_MODEL, {"content": "pong"})
        )
        response: Final = litellm.completion(
            model=f"silkcompute/{UNLISTED_MODEL}",
            messages=[{"role": "user", "content": "ping"}],
            tools=[TOOL],
            reasoning_effort="low",
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert (body["tools"], body["reasoning_effort"]) == ([TOOL], "low")
    with pytest.raises(litellm.ModelNotMappedError):
        litellm.completion_cost(completion_response=response)


@pytest.mark.parametrize(
    ("status", "code", "message", "error"),
    [
        (
            400,
            "context_length_exceeded",
            "This model's maximum context length is 1048576 tokens.",
            litellm.ContextWindowExceededError,
        ),
        (401, "invalid_api_key", "The key was refused.", litellm.AuthenticationError),
        (404, "model_not_found", "There is no such model.", litellm.NotFoundError),
        (429, "concurrent_request_limit", "Too many requests at once.", litellm.RateLimitError),
        (503, "under_capacity", "Try again shortly.", litellm.ServiceUnavailableError),
    ],
)
def test_silkcompute_errors_raise_the_matching_openai_exception(
    status: int, code: str, message: str, error: type[Exception]
) -> None:
    with respx.mock() as upstream:
        upstream.post(f"{BASE}/chat/completions").respond(
            status, json={"error": {"message": message, "type": "api_error", "code": code}}
        )
        with pytest.raises(error, match=message) as raised:
            litellm.completion(
                model=f"silkcompute/{MODEL}",
                messages=[{"role": "user", "content": "ping"}],
                num_retries=0,
                max_retries=0,
            )
    assert raised.value.llm_provider == "silkcompute"


def test_the_wildcard_lists_every_silkcompute_row() -> None:
    rows: Final = {name for name, row in litellm.model_cost.items() if row.get("litellm_provider") == "silkcompute"}
    assert rows == {f"silkcompute/{model}" for model in MODELS}
    assert set(get_known_models_from_wildcard("silkcompute/*")) == rows


@pytest.mark.parametrize("model", MODELS)
def test_each_row_is_consistent_with_itself(model: str) -> None:
    row: Final = litellm.model_cost[f"silkcompute/{model}"]
    assert 0 < row["cache_read_input_token_cost"] < row["input_cost_per_token"] < row["output_cost_per_token"]
    assert 0 < row["max_output_tokens"] <= row["max_input_tokens"]
    assert litellm.supports_vision(f"silkcompute/{model}") is ("image" in row["supported_modalities"])
    assert litellm.supports_video_input(f"silkcompute/{model}") is ("video" in row["supported_modalities"])
