"""A chat content part of an unknown type and a completions prompt of the wrong type are the caller's mistake, so the
proxy answers 400 naming the field and never calls the deployment."""

from __future__ import annotations

from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration.compatibility._status_code_audit import (
    CHAT,
    assert_no_provider_call,
    invalid_request,
    json_response,
    one_outbound,
    post,
    register,
)
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

_TEXT_COMPLETION: Final[dict[str, JsonValue]] = {
    "id": "cmpl-$UNIQUE_ID",
    "object": "text_completion",
    "created": 1,
    "model": "Qwen/Qwen3-0.6B",
    "choices": [{"index": 0, "text": "scripted", "finish_reason": "stop", "logprobs": None}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_TEXT_PART: Final[dict[str, JsonValue]] = {"type": "text", "text": "Reply with the single word: ok"}


@pytest.mark.parametrize(
    ("path", "upstream", "malformed", "param", "valid"),
    (
        pytest.param(
            "/v1/chat/completions",
            CHAT,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [_TEXT_PART, {"type": "future_block", "future_block": {"value": "ignore me"}}],
                    }
                ]
            },
            "messages[0].content[1].type",
            {"messages": [{"role": "user", "content": [_TEXT_PART]}]},
            id="chat_unknown_content_part_type",
        ),
        pytest.param(
            "/v1/chat/completions",
            CHAT,
            {
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [{"text": "a part with no type"}]},
                ]
            },
            "messages[1].content[0].type",
            {"messages": [{"role": "user", "content": "Hello"}]},
            id="chat_content_part_without_type",
        ),
        pytest.param(
            "/v1/completions",
            _TEXT_COMPLETION,
            {"prompt": {"not": "a prompt"}},
            "prompt",
            {"prompt": "Reply with the single word: ok"},
            id="completions_object_prompt",
        ),
        pytest.param(
            "/v1/completions",
            _TEXT_COMPLETION,
            {"prompt": 7},
            "prompt",
            {"prompt": ["Reply with the single word: ok"]},
            id="completions_number_prompt",
        ),
    ),
)
def test_malformed_input_is_a_400_naming_the_field(
    gateway: Gateway,
    scenario: Scenario,
    path: str,
    upstream: dict[str, JsonValue],
    malformed: dict[str, JsonValue],
    param: str,
    valid: dict[str, JsonValue],
) -> None:
    identity, handle = register(scenario, "malformed-input", json_response(upstream))
    model: Final = scenario.model(model="hosted_vllm/Qwen/Qwen3-0.6B", api_base=handle.api_base(), api_key=identity)

    error: Final = invalid_request(post(gateway, path, {"model": model, **malformed}))

    assert error.get("param") == param, error
    assert param in str(error.get("message")), error
    assert_no_provider_call(gateway, identity)

    accepted: Final = post(gateway, path, {"model": model, **valid})
    assert accepted.status_code == 200, accepted.text
    one_outbound(gateway, identity)
