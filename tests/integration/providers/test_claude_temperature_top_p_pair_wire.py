"""Claude 4.5 and 4.6 answer 400 when `temperature` and `top_p` arrive in one request, and their cost-map
rows say `supports_temperature_with_top_p: false`. GitHub Copilot Chat sends both on every request, so the
proxy has to send only one of them, or refuse the request itself when drop_params is off. On this line
Copilot's user agent does not turn drop_params on, so its deployments set it the way an admin would. The scripted
upstream is what proves the outbound body, a leaked field is invisible in the response."""

import json
import uuid
from collections.abc import Callable
from typing import Final

from integration._support.client import Gateway
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

_ANTHROPIC_MODEL: Final = "claude-haiku-4-5"
_ANTHROPIC_KEY: Final = "synthetic-anthropic-key"
_BEDROCK_MODEL_ID: Final = "us.anthropic.claude-sonnet-4-6"
_BEDROCK_TOKEN: Final = "synthetic-bedrock-bearer"
_COPILOT_HEADERS: Final = {"User-Agent": "GitHubCopilotChat/0.37.0"}
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _anthropic_reply(identity: str) -> bytes:
    return json.dumps(
        {
            "id": identity,
            "type": "message",
            "role": "assistant",
            "model": _ANTHROPIC_MODEL,
            "content": [{"type": "text", "text": "READY"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 2},
        }
    ).encode()


def _anthropic_peer(on_body: Callable[[dict[str, JsonValue]], None]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        assert request.method == "POST" and request.target == "/v1/messages", (request.method, request.target)
        assert request.headers["x-api-key"] == _ANTHROPIC_KEY
        body: Final = _JSON_OBJECT.validate_json(request.body)
        on_body(body)
        return Reply(body=_anthropic_reply(f"pair-{uuid.uuid4().hex}"))

    return respond


def _chat_body(model: str, **extra: JsonValue) -> dict[str, JsonValue]:
    return {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with the single word READY"}],
        "cache": {"no-cache": True},
        **extra,
    }


def _sampling(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {name: body[name] for name in ("temperature", "top_p") if name in body}


def test_copilot_chat_request_reaches_anthropic_with_temperature_only(gateway: Gateway) -> None:
    def on_body(body: dict[str, JsonValue]) -> None:
        assert _sampling(body) == {"temperature": 0.1}, body

    with wire_server(_anthropic_peer(on_body)) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"anthropic/{_ANTHROPIC_MODEL}", api_base=wire.url, api_key=_ANTHROPIC_KEY, drop_params=True
        )
        response: Final = gateway.request(
            "POST", "/v1/chat/completions", _chat_body(model, temperature=0.1, top_p=1), headers=_COPILOT_HEADERS
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "READY", response.text
        assert len(wire.drain()) == 1


def test_drop_params_keeps_top_p_when_temperature_is_the_default(gateway: Gateway) -> None:
    def on_body(body: dict[str, JsonValue]) -> None:
        assert _sampling(body) == {"top_p": 0.9}, body

    with wire_server(_anthropic_peer(on_body)) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"anthropic/{_ANTHROPIC_MODEL}", api_base=wire.url, api_key=_ANTHROPIC_KEY, drop_params=True
        )
        response: Final = gateway.request("POST", "/v1/chat/completions", _chat_body(model, temperature=1, top_p=0.9))
        assert response.status_code == 200, response.text
        assert len(wire.drain()) == 1


def test_temperature_with_top_p_is_refused_before_reaching_anthropic_without_drop_params(gateway: Gateway) -> None:
    def on_body(body: dict[str, JsonValue]) -> None:
        raise AssertionError(f"a request with temperature and top_p reached Anthropic: {body!r}")

    with wire_server(_anthropic_peer(on_body)) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"anthropic/{_ANTHROPIC_MODEL}", api_base=wire.url, api_key=_ANTHROPIC_KEY)
        response: Final = gateway.request("POST", "/v1/chat/completions", _chat_body(model, temperature=0.1, top_p=1))
        assert response.status_code == 400, response.text
        assert "temperature and top_p" in response.text and "drop_params" in response.text, response.text
        assert wire.drain() == ()


def test_copilot_responses_request_reaches_anthropic_with_temperature_only(gateway: Gateway) -> None:
    def on_body(body: dict[str, JsonValue]) -> None:
        assert _sampling(body) == {"temperature": 0.1}, body

    with wire_server(_anthropic_peer(on_body)) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"anthropic/{_ANTHROPIC_MODEL}", api_base=wire.url, api_key=_ANTHROPIC_KEY, drop_params=True
        )
        response: Final = gateway.request(
            "POST",
            "/v1/responses",
            {"model": model, "input": "Reply with the single word READY", "temperature": 0.1, "top_p": 1},
            headers=_COPILOT_HEADERS,
        )
        assert response.status_code == 200, response.text
        assert len(wire.drain()) == 1


def test_copilot_chat_request_reaches_bedrock_converse_with_temperature_only(gateway: Gateway) -> None:
    def respond(request: Request) -> Reply:
        assert request.target == f"/model/{_BEDROCK_MODEL_ID}/converse", request.target
        body: Final = _JSON_OBJECT.validate_json(request.body)
        assert body["inferenceConfig"] == {"maxTokens": 16, "temperature": 0.1}, body
        return Reply(
            body=json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": "READY"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 12, "outputTokens": 2, "totalTokens": 14},
                    "metrics": {"latencyMs": 1},
                }
            ).encode()
        )

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"bedrock/converse/{_BEDROCK_MODEL_ID}",
            api_key=_BEDROCK_TOKEN,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint=wire.url,
            num_retries=0,
            drop_params=True,
        )
        response: Final = gateway.request(
            "POST", "/v1/chat/completions", _chat_body(model, temperature=0.1, top_p=1), headers=_COPILOT_HEADERS
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "READY", response.text
        assert len(wire.drain()) == 1
