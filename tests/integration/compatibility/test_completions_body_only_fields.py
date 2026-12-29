"""A `/v1/completions` request field the OpenAI SDK's completions call has no keyword for reaches the provider in the
request body, and the provider's own answer comes back, whether it accepts the field or rejects it."""

from __future__ import annotations

from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration.compatibility._status_code_audit import (
    invalid_request,
    json_response,
    one_outbound,
    openai_error,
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
_PROMPT: Final = "The capital of France is"
_TOOLS: Final[list[JsonValue]] = [
    {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
]
_FIELDS: Final = (
    pytest.param("response_format", {"type": "json_object"}, id="response_format"),
    pytest.param("tools", _TOOLS, id="tools"),
    pytest.param("tool_choice", "auto", id="tool_choice"),
)


@pytest.mark.parametrize(("field", "value"), _FIELDS)
def test_completions_field_reaches_the_provider_in_the_body(
    gateway: Gateway, scenario: Scenario, field: str, value: JsonValue
) -> None:
    identity, handle = register(scenario, "completions-body-field", json_response(_TEXT_COMPLETION))
    model: Final = scenario.model(model="hosted_vllm/Qwen/Qwen3-0.6B", api_base=handle.api_base(), api_key=identity)

    response: Final = post(
        gateway, "/v1/completions", {"model": model, "prompt": _PROMPT, "max_tokens": 16, field: value}
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["text"] == "scripted"
    outbound: Final = one_outbound(gateway, identity)
    assert outbound[field] == value, outbound
    assert (outbound["prompt"], outbound["max_tokens"]) == (_PROMPT, 16), outbound


@pytest.mark.parametrize(("field", "value"), _FIELDS)
def test_completions_field_the_provider_rejects_comes_back_as_its_400(
    gateway: Gateway, scenario: Scenario, field: str, value: JsonValue
) -> None:
    rejection: Final = f"Unrecognized request argument supplied: {field}"
    identity, handle = register(scenario, "completions-body-field-rejected", openai_error(rejection, field))
    model: Final = scenario.model(
        model="text-completion-openai/scripted-instruct", api_base=handle.api_base(), api_key=identity
    )

    error: Final = invalid_request(post(gateway, "/v1/completions", {"model": model, "prompt": _PROMPT, field: value}))

    assert rejection in str(error.get("message")), error
    assert one_outbound(gateway, identity)[field] == value
