import json
from typing import Final

import pytest
import respx

import litellm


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
