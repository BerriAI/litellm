import json

import httpx
import pytest

import litellm


def test_chat_uses_modelfold_key_and_removes_provider_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx.Request] = []

    def respond(
        _transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-example",
                "object": "chat.completion",
                "created": 1,
                "model": "example-chat",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Hello back"},
                    }
                ],
            },
        )

    monkeypatch.setenv("MODELFOLD_API_KEY", "fixture-only")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    reply = litellm.completion(
        model="modelfold/example-chat",
        messages=[{"role": "user", "content": "Hello"}],
        num_retries=0,
    )

    assert [(r.method, str(r.url)) for r in sent] == [
        ("POST", "https://modelfold.ai/v1/chat/completions")
    ]
    assert sent[0].headers["Authorization"] == "Bearer fixture-only"
    assert json.loads(sent[0].content)["model"] == "example-chat"
    assert reply.choices[0].message.content == "Hello back"
