import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

BASE: Final = "https://api.muken.ai/v1"
MODEL_ID: Final = "qwen4-35b-a3b-base"
MODEL: Final = f"muken/{MODEL_ID}"
MESSAGES: Final = [{"role": "user", "content": "Say hello"}]


def test_muken_chat_reads_project_key_and_strips_provider_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MUKEN_API_KEY", "test-key")
    with respx.mock() as upstream:
        route = upstream.post(f"{BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "created": 1_789_550_000,
                "model": MODEL_ID,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
                ],
            },
        )
        result = litellm.completion(model=MODEL, messages=MESSAGES, extra_body={"policy_ids": ["pol_test"]})

    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == MODEL_ID
    assert body["policy_ids"] == ["pol_test"]
    assert result.choices[0].message.content == "Hello"


def test_muken_responses_uses_native_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MUKEN_API_KEY", "env-key")
    with respx.mock() as upstream:
        route = upstream.post(f"{BASE}/responses").respond(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1_789_550_000,
                "model": MODEL_ID,
                "status": "completed",
                "output": [],
            },
        )
        litellm.responses(model=MODEL, input="Say hello", api_key="explicit-key")

    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer explicit-key"
    body = json.loads(request.content)
    assert body["model"] == MODEL_ID
    assert body["input"] == "Say hello"


@pytest.mark.asyncio
async def test_muken_messages_uses_native_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MUKEN_API_KEY", "test-key")
    with respx.mock() as upstream:
        route = upstream.post(f"{BASE}/messages").respond(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": MODEL_ID,
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        )
        result = await litellm.anthropic.messages.acreate(
            model=MODEL,
            messages=MESSAGES,
            max_tokens=32,
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == MODEL_ID
    assert body["messages"] == MESSAGES
    assert result["content"][0]["text"] == "Hello"
