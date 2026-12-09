import json
from typing import Final
from unittest.mock import patch

import httpx
import pytest

import litellm
from litellm.constants import DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.sglang.chat.transformation import SGLangChatConfig

_SGLANG_ENV: Final = {"SGLANG_API_BASE": "http://env.test/v1", "SGLANG_API_KEY": "env-key"}
_HOSTED_VLLM_ENV: Final = {"HOSTED_VLLM_API_BASE": "http://vllm.test/v1", "HOSTED_VLLM_API_KEY": "vllm-key"}


@pytest.mark.parametrize(
    "api_base, api_key, env, expected",
    [
        ("http://user.test/v1", "user-key", _SGLANG_ENV, ("http://user.test/v1", "user-key")),
        (None, None, _SGLANG_ENV, ("http://env.test/v1", "env-key")),
        (None, None, _HOSTED_VLLM_ENV, (None, "fake-api-key")),
    ],
)
def test_sglang_resolves_api_base_and_key_from_its_own_env_vars(
    api_base: str | None, api_key: str | None, env: dict[str, str], expected: tuple[str | None, str]
) -> None:
    with patch.dict("os.environ", env, clear=True):
        assert SGLangChatConfig().get_openai_compatible_provider_info(api_base, api_key) == expected


def test_sglang_completion_posts_to_the_env_api_base_with_thinking_as_reasoning_effort() -> None:
    sent_requests: Final[list[httpx.Request]] = []
    messages: Final = [{"role": "user", "content": "Say OK"}]

    def respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    with (
        patch.dict("os.environ", {"SGLANG_API_BASE": "http://sglang.test/v1"}, clear=True),
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
    ):
        response: Final = litellm.completion(
            model="sglang/test",
            messages=messages,
            client=HTTPHandler(client=client),
            top_k=20,
            thinking={"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1},
        )

    assert str(sent_requests[0].url) == "http://sglang.test/v1/chat/completions"
    assert sent_requests[0].headers["authorization"] == "Bearer fake-api-key"
    assert json.loads(sent_requests[0].content) == {
        "model": "test",
        "messages": messages,
        "top_k": 20,
        "reasoning_effort": "minimal",
    }
    assert response.choices[0].message.content == "OK"
