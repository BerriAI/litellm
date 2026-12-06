import json
from typing import Final

import pytest
import respx

import litellm


def test_niuron_chat_routes_to_its_endpoint_with_its_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    credential: Final = "niuron-fixture"
    model: Final = "example-model"
    monkeypatch.setenv("NIURON_API_KEY", credential)

    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.niuron.ai/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
                ],
            },
        )
        response: Final = litellm.completion(
            model=f"niuron/{model}",
            messages=[{"role": "user", "content": "Say hello"}],
        )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {credential}"
    assert json.loads(request.content)["model"] == model
    assert response.choices[0].message.content == "Hello"
