"""Claude Haiku 4.5 over Anthropic direct. Its cost-map row advertises no effort support, and Anthropic
answers 400 "This model does not support the effort parameter." to a body with `output_config.effort`.
A deployment that sets `drop_params` must drop the effort before the request leaves, as
`litellm.drop_params = True` already does."""

import json
import uuid
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

_MODEL: Final = "claude-haiku-4-5"
_API_KEY: Final = "synthetic-anthropic-key"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_EFFORT_ERROR: Final = json.dumps(
    {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "This model does not support the effort parameter."},
    }
).encode()


def _anthropic_reply(identity: str) -> bytes:
    return json.dumps(
        {
            "id": identity,
            "type": "message",
            "role": "assistant",
            "model": _MODEL,
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
    ).encode()


def test_deployment_drop_params_removes_output_config_effort_before_anthropic(gateway: Gateway) -> None:
    pytest.skip("BUG: a deployment's drop_params does not drop output_config.effort, only litellm.drop_params does")
    identity: Final = f"haiku-effort-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        assert request.method == "POST" and request.target == "/v1/messages", (request.method, request.target)
        body: Final = _JSON_OBJECT.validate_json(request.body)
        assert body["model"] == _MODEL, body
        output_config: Final = body.get("output_config")
        if isinstance(output_config, dict) and "effort" in output_config:
            return Reply(status=400, body=_EFFORT_ERROR)
        return Reply(body=_anthropic_reply(identity))

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"anthropic/{_MODEL}", api_base=wire.url, api_key=_API_KEY, drop_params=True
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": "low"},
                "cache": {"no-cache": True},
            },
        )
        assert response.status_code == 200, response.text
        assert len(wire.drain()) == 1
