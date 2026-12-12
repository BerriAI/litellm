import json
from typing import Final
from unittest.mock import patch

import pytest
import respx

import litellm
from litellm.constants import DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET
from litellm.llms.sglang.chat.transformation import SGLangChatConfig

_SGLANG_ENV: Final = {"SGLANG_API_BASE": "http://env.test/v1", "SGLANG_API_KEY": "env-key"}


@pytest.mark.parametrize(
    "api_base, api_key, env, expected",
    [
        ("http://user.test/v1", "user-key", _SGLANG_ENV, ("http://user.test/v1", "user-key")),
        (None, None, _SGLANG_ENV, ("http://env.test/v1", "env-key")),
        (None, None, {}, ("http://127.0.0.1:30000/v1", "fake-api-key")),
    ],
)
def test_sglang_resolves_api_base_and_key_from_its_own_env_vars(
    api_base: str | None, api_key: str | None, env: dict[str, str], expected: tuple[str | None, str]
) -> None:
    with patch.dict("os.environ", env, clear=True):
        assert SGLangChatConfig().get_openai_compatible_provider_info(api_base, api_key) == expected


def test_sglang_completion_posts_to_the_env_api_base_with_thinking_as_reasoning_effort() -> None:
    messages: Final = [{"role": "user", "content": "Say OK"}]
    with (
        patch.dict("os.environ", {"SGLANG_API_BASE": "http://sglang.test/v1"}, clear=True),
        respx.mock() as router,
    ):
        route: Final = router.post("http://sglang.test/v1/chat/completions").respond(
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
        )
        response: Final = litellm.completion(
            model="sglang/test",
            messages=messages,
            top_k=20,
            thinking={"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1},
        )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-api-key"
    assert json.loads(request.content) == {
        "model": "test",
        "messages": messages,
        "top_k": 20,
        "reasoning_effort": "minimal",
    }
    assert response.choices[0].message.content == "OK"
