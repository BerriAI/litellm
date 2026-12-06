import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.types.utils import ModelResponse


def test_exaone_continues_a_tool_turn_with_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAONE_API_KEY", "exaone-test-key")
    messages: Final = [
        {"role": "user", "content": "Check ticket T-42."},
        {
            "role": "assistant",
            "reasoning_content": "I need to look up the ticket.",
            "tool_calls": [
                {
                    "id": "call_ticket",
                    "type": "function",
                    "function": {"name": "get_ticket", "arguments": '{"id":"T-42"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_ticket", "content": "Resolved"},
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.exaone.ai/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-exaone",
                "object": "chat.completion",
                "created": 1_790_000_000,
                "model": "k-exaone_v2.5",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "T-42 is resolved.",
                            "reasoning_content": "The tool says resolved.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )
        response: Final = litellm.completion(
            model="exaone/k-exaone_v2.5",
            messages=messages,
            reasoning_effort="max",
            extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
        )

    request: Final = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer exaone-test-key"
    assert json.loads(request.content) == {
        "model": "k-exaone_v2.5",
        "messages": messages,
        "reasoning_effort": "max",
        "chat_template_kwargs": {"preserve_thinking": True},
    }
    assert response.choices[0].message.content == "T-42 is resolved."
    assert response.choices[0].message.reasoning_content == "The tool says resolved."


def _exaone_event_stream(
    *chunks: tuple[dict[str, object], str | None],
) -> httpx.Response:
    events: Final = [
        {
            "id": "chatcmpl-exaone-stream",
            "object": "chat.completion.chunk",
            "created": 1_790_000_000,
            "model": "k-exaone_v2.5",
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }
        for delta, reason in chunks
    ]
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
    )


def test_exaone_replays_streamed_reasoning_after_a_tool_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAONE_API_KEY", "exaone-test-key")
    messages: Final = [{"role": "user", "content": "Check ticket T-42."}]
    tool_call: Final = {
        "id": "call_ticket",
        "type": "function",
        "function": {"name": "get_ticket", "arguments": '{"id":"T-42"}'},
    }
    thinking: Final = {"chat_template_kwargs": {"preserve_thinking": True}}
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.exaone.ai/v1/chat/completions").mock(
            side_effect=[
                _exaone_event_stream(
                    ({"role": "assistant", "reasoning_content": "Check "}, None),
                    ({"reasoning_content": "the ticket."}, None),
                    ({"tool_calls": [{"index": 0, **tool_call}]}, None),
                    ({}, "tool_calls"),
                ),
                _exaone_event_stream(
                    ({"role": "assistant", "content": "T-42 is resolved."}, None),
                    ({}, "stop"),
                ),
            ],
        )
        first_stream: Final = litellm.completion(
            model="exaone/k-exaone_v2.5",
            messages=messages,
            tools=[{"type": "function", "function": {"name": "get_ticket"}}],
            stream=True,
            reasoning_effort="max",
            extra_body=thinking,
        )
        assert isinstance(first_stream, litellm.CustomStreamWrapper)
        first: Final = litellm.stream_chunk_builder(list(first_stream))
        assert isinstance(first, ModelResponse)
        assert first.choices[0].finish_reason == "tool_calls"
        reply: Final = first.choices[0].message
        assert reply.reasoning_content == "Check the ticket."
        assert reply.tool_calls is not None
        assert [call.model_dump(exclude_none=True) for call in reply.tool_calls] == [tool_call]
        result: Final = {"role": "tool", "tool_call_id": reply.tool_calls[0].id, "content": "Resolved"}
        second_stream: Final = litellm.completion(
            model="exaone/k-exaone_v2.5",
            messages=[*messages, reply.model_dump(exclude_none=True), result],
            stream=True,
            reasoning_effort="max",
            extra_body=thinking,
        )
        assert isinstance(second_stream, litellm.CustomStreamWrapper)
        second: Final = litellm.stream_chunk_builder(list(second_stream))
        assert isinstance(second, ModelResponse)
        assert second.choices[0].message.content == "T-42 is resolved."

    assert route.call_count == 2
    assert json.loads(route.calls.last.request.content) == {
        "model": "k-exaone_v2.5",
        "messages": [
            *messages,
            {"role": "assistant", "reasoning_content": "Check the ticket.", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call_ticket", "content": "Resolved"},
        ],
        "stream": True,
        "reasoning_effort": "max",
        **thinking,
    }
