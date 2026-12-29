from __future__ import annotations

from typing import Final
from urllib.parse import urlsplit

import pytest
from integration._support.client import Gateway
from integration._support.openai_wire import responses_reply
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

_UPSTREAM_MODEL: Final = "gpt-6-sol"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _reply(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    return responses_reply("resp_bridge_extra_body", _UPSTREAM_MODEL, "bridge answered", stream=bool(body.get("stream")))


def _only_post(wire: Wire) -> tuple[str, dict[str, JsonValue]]:
    posts: Final = tuple(request for request in wire.drain() if request.method == "POST")
    assert len(posts) == 1, [request.target for request in posts]
    return urlsplit(posts[0].target).path, _JSON_OBJECT.validate_json(posts[0].body)


def test_direct_responses_endpoint_forwards_deployment_extra_body(gateway: Gateway) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/responses/{_UPSTREAM_MODEL}",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-openai-key",
            extra_body={"access_programs": {"cyber": "standard"}},
        )
        response: Final = gateway.request(
            "POST",
            "/v1/responses",
            {"model": model, "input": "hi"},
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        path, body = _only_post(wire)
        assert path == "/v1/responses", path
        assert body["access_programs"] == {"cyber": "standard"}, body
        assert "extra_body" not in body, body


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_chat_to_responses_bridge_forwards_deployment_unknown_extra_body_keys(
    gateway: Gateway, stream: bool
) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/responses/{_UPSTREAM_MODEL}",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-openai-key",
            extra_body={"access_programs": {"cyber": "standard"}},
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream},
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        assert "bridge answered" in response.text, response.text
        path, body = _only_post(wire)
        assert path == "/v1/responses", path
        assert body["access_programs"] == {"cyber": "standard"}, body
        assert "extra_body" not in body, body


def test_chat_to_responses_bridge_lifts_supported_params_and_keeps_unknown_extra_body_keys(
    gateway: Gateway,
) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/responses/{_UPSTREAM_MODEL}",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-openai-key",
            extra_body={"store": False, "access_programs": {"cyber": "standard"}},
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}]},
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        path, body = _only_post(wire)
        assert path == "/v1/responses", path
        assert body["store"] is False, body
        assert body["access_programs"] == {"cyber": "standard"}, body
        assert "extra_body" not in body, body


def test_chat_to_responses_bridge_forwards_request_level_unknown_extra_body_keys(gateway: Gateway) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/responses/{_UPSTREAM_MODEL}",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-openai-key",
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"access_programs": {"cyber": "standard"}},
            },
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        path, body = _only_post(wire)
        assert path == "/v1/responses", path
        assert body["access_programs"] == {"cyber": "standard"}, body
        assert "extra_body" not in body, body


def test_chat_to_responses_bridge_request_extra_body_overrides_deployment_extra_body(gateway: Gateway) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/responses/{_UPSTREAM_MODEL}",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-openai-key",
            extra_body={"access_programs": {"cyber": "standard"}, "deployment_flag": True},
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"access_programs": {"cyber": "override"}, "request_flag": "yes"},
            },
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        path, body = _only_post(wire)
        assert path == "/v1/responses", path
        assert body["access_programs"] == {"cyber": "override"}, body
        assert body["request_flag"] == "yes", body
        assert "extra_body" not in body, body


def test_chat_to_responses_bridge_drops_reserved_extra_body_keys(gateway: Gateway) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/responses/{_UPSTREAM_MODEL}",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-openai-key",
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {
                    "conversation": "conv_other_tenant",
                    "input": "bypassed_prompt",
                    "access_programs": {"cyber": "standard"},
                },
            },
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        path, body = _only_post(wire)
        assert path == "/v1/responses", path
        assert body["access_programs"] == {"cyber": "standard"}, body
        assert "conversation" not in body, body
        assert body["input"] == [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        ], body
        assert "extra_body" not in body, body
