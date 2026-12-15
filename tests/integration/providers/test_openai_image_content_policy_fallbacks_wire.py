import json
import threading
from collections.abc import Callable
from typing import Final

import httpx
import pytest
from integration._support.client import Gateway, eventually, held
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

# Body shape from a customer report (Pylon #12371) and a live OpenAI repro on 2026-11-24
_MODERATION_BLOCKED: Final[dict[str, JsonValue]] = {
    "error": {
        "message": "Your request was rejected by the safety system. If you believe this is an error, contact us "
        "at help.openai.com and include the request ID req_integration.",
        "type": "image_generation_user_error",
        "param": None,
        "code": "moderation_blocked",
    }
}
_FALLBACK_IMAGE: Final = "ZmFsbGJhY2s="


def test_moderation_blocked_image_prompt_triggers_content_policy_fallback(gateway: Gateway) -> None:
    def respond(request: Request) -> Reply:
        if request.target.startswith("/blocked/"):
            return Reply(status=400, body=json.dumps(_MODERATION_BLOCKED).encode())
        return Reply(body=json.dumps({"created": 1700000000, "data": [{"b64_json": _FALLBACK_IMAGE}]}).encode())

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/blocked", api_key="synthetic-openai-key"
        )
        fallback: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/fallback", api_key="synthetic-openai-key"
        )
        response: Final = gateway.request(
            "POST",
            "/v1/images/generations",
            {
                "model": blocked,
                "prompt": "a transparent lighthouse at dawn",
                "content_policy_fallbacks": [{blocked: [fallback]}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["b64_json"] == _FALLBACK_IMAGE
        assert [request.target for request in wire.drain()] == [
            "/blocked/images/generations",
            "/fallback/images/generations",
        ]


def test_moderation_blocked_chat_on_an_openai_compatible_provider_stays_a_bad_request(gateway: Gateway) -> None:
    def respond(request: Request) -> Reply:
        return Reply(status=400, body=json.dumps(_MODERATION_BLOCKED).encode())

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="hosted_vllm/served-model", api_base=f"{wire.url}/blocked", api_key="synthetic-vllm-key"
        )
        fallback: Final = scenario.model(
            model="hosted_vllm/served-model", api_base=f"{wire.url}/fallback", api_key="synthetic-vllm-key"
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": blocked,
                "messages": [{"role": "user", "content": "describe a lighthouse"}],
                "content_policy_fallbacks": [{blocked: [fallback]}],
            },
        )
        assert response.status_code == 400, response.text
        assert [request.target for request in wire.drain()] == ["/blocked/chat/completions"]


_PNG: Final = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDAT\x08\xd7c\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff"
    b"\x89\x99=\x1d\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _blocked_then_image(request: Request) -> Reply:
    if request.target.startswith("/blocked/"):
        return Reply(status=400, body=json.dumps(_MODERATION_BLOCKED).encode())
    return Reply(body=json.dumps({"created": 1700000000, "data": [{"b64_json": _FALLBACK_IMAGE}]}).encode())


def test_moderation_blocked_image_edit_triggers_content_policy_fallback(gateway: Gateway) -> None:
    with wire_server(_blocked_then_image) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/blocked", api_key="synthetic-openai-key"
        )
        fallback: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/fallback", api_key="synthetic-openai-key"
        )
        key: Final = scenario.key(router_settings={"content_policy_fallbacks": [{blocked: [fallback]}]})
        response: Final = gateway.request_multipart(
            "/v1/images/edits",
            {"model": blocked, "prompt": "turn the lighthouse green"},
            {"image": ("lighthouse.png", _PNG, "image/png")},
            key=key,
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["b64_json"] == _FALLBACK_IMAGE
        assert [request.target for request in wire.drain()] == ["/blocked/images/edits", "/fallback/images/edits"]


def test_moderation_blocked_openai_chat_stays_a_bad_request(gateway: Gateway) -> None:
    def respond(request: Request) -> Reply:
        return Reply(status=400, body=json.dumps(_MODERATION_BLOCKED).encode())

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="openai/gpt-6.2-sol", api_base=f"{wire.url}/blocked", api_key="synthetic-openai-key"
        )
        fallback: Final = scenario.model(
            model="openai/gpt-6.2-sol", api_base=f"{wire.url}/fallback", api_key="synthetic-openai-key"
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": blocked,
                "messages": [{"role": "user", "content": "describe a lighthouse"}],
                "content_policy_fallbacks": [{blocked: [fallback]}],
            },
        )
        assert response.status_code == 400, response.text
        assert [request.target for request in wire.drain()] == ["/blocked/chat/completions"]


def test_moderation_blocked_image_edit_on_hosted_vllm_stays_a_bad_request(gateway: Gateway) -> None:
    with wire_server(_blocked_then_image) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="hosted_vllm/served-image-model", api_base=f"{wire.url}/blocked", api_key="synthetic-vllm-key"
        )
        fallback: Final = scenario.model(
            model="hosted_vllm/served-image-model", api_base=f"{wire.url}/fallback", api_key="synthetic-vllm-key"
        )
        key: Final = scenario.key(router_settings={"content_policy_fallbacks": [{blocked: [fallback]}]})
        response: Final = gateway.request_multipart(
            "/v1/images/edits",
            {"model": blocked, "prompt": "turn the lighthouse green"},
            {"image": ("lighthouse.png", _PNG, "image/png")},
            key=key,
        )
        assert response.status_code == 400, response.text
        assert [request.target for request in wire.drain()] == ["/blocked/v1/images/edits"]


def _sse(event: dict[str, JsonValue]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _streamed_moderation_blocked(sequence_number: int = 0) -> bytes:
    return _sse({"type": "error", "error": _MODERATION_BLOCKED["error"], "sequence_number": sequence_number})


def _streamed_completed_image(prefix: str) -> bytes:
    return _sse(
        {
            "type": f"{prefix}.completed",
            "b64_json": _FALLBACK_IMAGE,
            "created_at": 1700000000,
            "size": "1024x1024",
            "quality": "low",
            "background": "opaque",
            "output_format": "png",
            "usage": {
                "total_tokens": 220,
                "input_tokens": 20,
                "output_tokens": 200,
                "input_tokens_details": {"text_tokens": 20, "image_tokens": 0},
            },
        }
    )


def _streamed_blocked_then_image(prefix: str, gate: threading.Event | None = None) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.target.startswith("/blocked/"):
            return Reply(
                content_type="text/event-stream", chunks=(_streamed_moderation_blocked(),), gate_before_first=gate
            )
        return Reply(content_type="text/event-stream", chunks=(_streamed_completed_image(prefix),))

    return respond


def _stream_image(
    gateway: Gateway, kind: str, model: str, key: str, timeout: httpx.Timeout | None = None
) -> httpx.Response:
    headers: Final = {"Authorization": f"Bearer {key}"}
    request_timeout: Final = gateway.client.timeout if timeout is None else timeout
    if kind == "edit":
        return gateway.client.post(
            "/v1/images/edits",
            data={"model": model, "prompt": "turn the lighthouse green", "stream": "true"},
            files={"image": ("lighthouse.png", _PNG, "image/png")},
            headers=headers,
            timeout=request_timeout,
        )
    return gateway.client.post(
        "/v1/images/generations",
        json={"model": model, "prompt": "a transparent lighthouse at dawn", "stream": True},
        headers=headers,
        timeout=request_timeout,
    )


def _targets(wire: Wire) -> tuple[str, ...]:
    return tuple(request.target for request in wire.drain())


_STREAMED_KINDS: Final = pytest.mark.parametrize(
    ("kind", "path"), [("generation", "generations"), ("edit", "edits")], ids=["generation", "edit"]
)


@_STREAMED_KINDS
def test_streamed_image_blocked_before_its_first_event_falls_back(gateway: Gateway, kind: str, path: str) -> None:
    with wire_server(_streamed_blocked_then_image(f"image_{kind}")) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/blocked", api_key="synthetic-openai-key"
        )
        fallback: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/fallback", api_key="synthetic-openai-key"
        )
        key: Final = scenario.key(router_settings={"content_policy_fallbacks": [{blocked: [fallback]}]})
        response: Final = _stream_image(gateway, kind, blocked, key)
        assert response.status_code == 200, response.text
        assert _FALLBACK_IMAGE in response.text, response.text
        assert _targets(wire) == (f"/blocked/images/{path}", f"/fallback/images/{path}")


@_STREAMED_KINDS
def test_client_leaving_before_a_streamed_image_is_blocked_does_not_start_the_fallback(
    gateway: Gateway, kind: str, path: str
) -> None:
    release: Final = threading.Event()
    with wire_server(_streamed_blocked_then_image(f"image_{kind}", release)) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/blocked", api_key="synthetic-openai-key"
        )
        fallback: Final = scenario.model(
            model="openai/gpt-image-1", api_base=f"{wire.url}/fallback", api_key="synthetic-openai-key"
        )
        key: Final = scenario.key(router_settings={"content_policy_fallbacks": [{blocked: [fallback]}]})
        with pytest.raises(httpx.ReadTimeout):
            _ = _stream_image(gateway, kind, blocked, key, timeout=httpx.Timeout(15, read=3))
        seen: Final = list(_targets(wire))
        assert seen == [f"/blocked/images/{path}"], seen
        _ = held(wire.received.qsize, lambda later_requests: later_requests == 0, holding=1)
        release.set()
        _ = eventually(wire.open_connections, lambda open_connections: open_connections == 0, seconds=30)
        _ = held(wire.received.qsize, lambda later_requests: later_requests == 0, holding=3)
        assert _targets(wire) == ()
