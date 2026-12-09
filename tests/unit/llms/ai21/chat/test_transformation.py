import json
from typing import Final

import httpx
import pytest
import respx

import litellm

_CHAT_RESPONSE: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "jamba-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


# AI21's Jamba chat API documents top_p: "Limit the pool of next tokens in each step to the top N
# percentile of possible tokens" (https://docs.ai21.com/reference/jamba-1-6-api-ref, checked 2026-12-09).
@pytest.mark.respx()
def test_top_p_reaches_ai21(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI21_API_KEY", "test-key")
    route: Final = respx_mock.post("https://api.ai21.com/studio/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_RESPONSE)
    )

    _ = litellm.completion(model="ai21_chat/jamba-mini", messages=[{"role": "user", "content": "hi"}], top_p=0.5)

    assert json.loads(route.calls.last.request.content)["top_p"] == 0.5
