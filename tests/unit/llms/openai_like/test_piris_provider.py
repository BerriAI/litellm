import json

import httpx
import pytest

import litellm


@pytest.mark.parametrize("use_overrides", [False, True], ids=["default", "overrides"])
def test_piris_chat_routes_to_expected_endpoint(monkeypatch, use_overrides):
    model = "z-ai/glm-5.3"
    monkeypatch.setenv("PIRIS_API_KEY", "piris-test-key")
    monkeypatch.delenv("PIRIS_API_BASE", raising=False)
    options = {}
    if use_overrides:
        monkeypatch.setenv("PIRIS_API_BASE", "https://env.example/v1")
        options = {"api_base": "https://override.example/v1", "api_key": "override-test-key"}

    requests = []

    def send(_client, request, **_kwargs):
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "piris-test",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    response = litellm.completion(
        model=f"piris/{model}",
        messages=[{"role": "user", "content": "Hello"}],
        num_retries=0,
        **options,
    )

    (request,) = requests
    base = options.get("api_base", "https://api.pirislabs.io/v1")
    key = options.get("api_key", "piris-test-key")
    assert request.method == "POST"
    assert str(request.url) == f"{base}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {key}"
    assert json.loads(request.content)["model"] == model
    assert response.choices[0].message.content == "Hello"
