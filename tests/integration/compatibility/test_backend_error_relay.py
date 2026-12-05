"""An OpenAI-compatible backend that rejects a request names the field it rejected, and the proxy relays that name and
the backend's plain message whether the error object arrives wrapped in ``error`` or flat with ``object: error``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration.compatibility._status_code_audit import (
    USER_MESSAGES,
    error_body,
    json_response,
    one_outbound,
    post,
    register,
)
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

_PROMPT: Final = "Reply with the single word: ok"


def _backend_error(param: str) -> dict[str, JsonValue]:
    return {
        "message": f"{param} must be at least 1, got -5. (parameter={param}, value=-5)",
        "type": "BadRequestError",
        "param": param,
        "code": 400,
    }


def _wrapped(error: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"error": error}


def _flat(error: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"object": "error", **error}


@pytest.mark.parametrize("stream", (False, True), ids=("unary", "stream"))
@pytest.mark.parametrize("shape", (_wrapped, _flat), ids=("wrapped", "flat"))
@pytest.mark.parametrize(
    ("path", "request_body", "param", "relays_param"),
    (
        pytest.param(
            "/v1/chat/completions", {"messages": USER_MESSAGES, "max_tokens": -5}, "max_tokens", True, id="chat"
        ),
        pytest.param("/v1/completions", {"prompt": _PROMPT, "max_tokens": -5}, "max_tokens", True, id="completions"),
        pytest.param(
            "/v1/responses", {"input": _PROMPT, "max_output_tokens": -5}, "max_output_tokens", True, id="responses"
        ),
        pytest.param("/v1/messages", {"messages": USER_MESSAGES, "max_tokens": -5}, "max_tokens", False, id="messages"),
    ),
)
def test_backend_rejection_is_relayed_with_its_param_and_plain_message(
    gateway: Gateway,
    scenario: Scenario,
    path: str,
    request_body: dict[str, JsonValue],
    param: str,
    relays_param: bool,
    shape: Callable[[dict[str, JsonValue]], dict[str, JsonValue]],
    stream: bool,
) -> None:
    backend_error: Final = _backend_error(param)
    identity, handle = register(scenario, "backend-error-relay", json_response(shape(backend_error), 400))
    model: Final = scenario.model(model="hosted_vllm/Qwen/Qwen3-0.6B", api_base=handle.api_base(), api_key=identity)

    response: Final = post(gateway, path, {"model": model, **request_body, "stream": stream})

    assert response.status_code == 400, response.text
    error: Final = error_body(response)
    message: Final = str(error.get("message"))
    assert error.get("type") == "invalid_request_error", response.text
    assert str(backend_error["message"]) in message, response.text
    assert "'param'" not in message and '"param"' not in message, response.text
    if relays_param:
        assert error.get("param") == param, response.text
    one_outbound(gateway, identity)
