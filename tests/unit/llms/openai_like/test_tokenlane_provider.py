import json

import httpx
import pytest
import respx

import litellm


def test_tokenlane_routes_namespaced_model(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter):
    monkeypatch.setenv("TOKENLANE_API_KEY", "workspace-key")
    monkeypatch.delenv("TOKENLANE_API_BASE", raising=False)
    route = respx_mock.post("https://api.tokenlane.de/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "test",
                "model": "lab/model",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Ready"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    response = litellm.completion(
        model="tokenlane/lab/model",
        messages=[{"role": "user", "content": "Test"}],
        num_retries=0,
    )
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer workspace-key"
    assert json.loads(request.read())["model"] == "lab/model"
    assert response.choices[0].message.content == "Ready"
