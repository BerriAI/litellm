import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Final

import httpx
import pytest

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.router_strategy.emissary_router.client import (
    COUNTED_FAILURES,
    EmissaryCallFailure,
    EmissaryClient,
    EmissaryRouteResponse,
    route_body,
)
from litellm.router_strategy.emissary_router.config import EmissaryConnection

_CONNECTION: Final = EmissaryConnection(api_key="k", api_base="https://e.test")
_OK: Final = {"decision_id": "d1", "candidates": [{"model": "m", "model_id": "id", "extra": 1}], "unknown": True}
Responder = Callable[[httpx.Request], Awaitable[httpx.Response] | httpx.Response]


def _client(respond: Responder, timeout_s: float = 5.0) -> EmissaryClient:
    http: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    return EmissaryClient(_CONNECTION, http, timeout_s)


def _raise_connect(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down", request=request)


@pytest.mark.asyncio
async def test_route_parses_candidates_and_sends_auth() -> None:
    seen: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_OK)

    result: Final = await _client(respond).route({"model": "r"})

    assert isinstance(result, EmissaryRouteResponse)
    assert result.decision_id == "d1"
    assert result.candidates[0].model_id == "id"
    assert str(seen[0].url) == "https://e.test/v1/route"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert seen[0].headers["user-agent"].startswith("litellm/")
    assert json.loads(seen[0].content) == {"model": "r"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("respond", "reason"),
    [
        (_raise_connect, "connection_error"),
        (lambda request: httpx.Response(500), "http_5xx"),
        (lambda request: httpx.Response(401), "unauthorized"),
        (lambda request: httpx.Response(403), "unauthorized"),
        (
            lambda request: httpx.Response(
                400, json={"error": "Invalid router_config", "details": [{"field": "default"}]}
            ),
            "invalid_router_config",
        ),
        (lambda request: httpx.Response(400, json={"error": "other"}), "invalid_response"),
        (lambda request: httpx.Response(422), "invalid_response"),
        (lambda request: httpx.Response(200, json={"candidates": "x"}), "invalid_response"),
        (lambda request: httpx.Response(200, content=b"not json"), "invalid_response"),
    ],
)
async def test_failure_classification(respond: Responder, reason: str) -> None:
    result: Final = await _client(respond).route({})

    assert isinstance(result, EmissaryCallFailure)
    assert result.reason == reason


@pytest.mark.asyncio
async def test_failure_carries_status_and_detail() -> None:
    body: Final = {"error": "Invalid router_config", "details": [{"field": "default"}]}

    result: Final = await _client(lambda request: httpx.Response(400, json=body)).route({})

    assert isinstance(result, EmissaryCallFailure)
    assert result.status == 400
    assert result.detail is not None and "default" in result.detail


@pytest.mark.asyncio
async def test_timeout() -> None:
    async def respond(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json=_OK)

    assert await _client(respond, timeout_s=0.01).route({}) == EmissaryCallFailure("timeout")


def test_counted_failures() -> None:
    assert COUNTED_FAILURES == {"timeout", "connection_error", "http_5xx"}


def test_route_body_uses_proxy_body_and_allowlisted_headers() -> None:
    proxy_body: Final = {"model": "r", "messages": [{"role": "user", "content": "hi"}]}
    kwargs: Final = {
        "proxy_server_request": {
            "body": proxy_body,
            "headers": {
                "Authorization": "x",
                "x-api-key": "x",
                "cookie": "x",
                "x-litellm-key": "x",
                "User-Agent": "claude-cli/2",
                "x-claude-code-session-id": "s",
            },
        },
        "litellm_call_id": "c1",
    }

    body: Final = route_body(template={"t": 1}, model="r", messages=None, input=None, request_kwargs=kwargs)

    assert body["body"] == proxy_body
    assert body["router_config"] == {"t": 1}
    assert body["headers"] == {"user-agent": "claude-cli/2", "x-claude-code-session-id": "s"}
    assert body["request_id"] == "c1"
    assert "session_id" not in body


def test_route_body_without_proxy_builds_chat_or_input() -> None:
    messages: Final = [{"role": "user", "content": "hi"}]

    chat: Final = route_body(template={}, model="r", messages=messages, input=None, request_kwargs={})
    responses: Final = route_body(template={}, model="r", messages=None, input="hello", request_kwargs={})

    assert chat["body"] == {"model": "r", "messages": messages}
    assert responses["body"] == {"model": "r", "input": "hello"}


def test_route_body_scopes_session_to_caller() -> None:
    kwargs: Final = {"litellm_session_id": "s1", "metadata": {"user_api_key_hash": "h"}}

    body: Final = route_body(template={}, model="r", messages=None, input="x", request_kwargs=kwargs)

    assert body["session_id"] == hashlib.sha256(b"h\x00s1").hexdigest()


@pytest.mark.asyncio
async def test_report_usage_posts_to_decision() -> None:
    seen: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202)

    result: Final = await _client(respond).report_usage("d1", {"tokens": 3}, timeout_s=1.0)

    assert result is None
    assert str(seen[0].url) == "https://e.test/v1/route/d1/usage"
    assert json.loads(seen[0].content) == {"tokens": 3}
    assert seen[0].headers["authorization"] == "Bearer k"


@pytest.mark.asyncio
async def test_report_usage_percent_encodes_decision_id() -> None:
    seen: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202)

    assert await _client(respond).report_usage("a/../b", {}, timeout_s=1.0) is None
    assert seen[0].url.raw_path == b"/v1/route/a%2F..%2Fb/usage"


@pytest.mark.asyncio
@pytest.mark.parametrize("decision_id", [".", ".."])
async def test_report_usage_refuses_dot_segment_decision_id(decision_id: str) -> None:
    seen: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202)

    result: Final = await _client(respond).report_usage(decision_id, {}, timeout_s=1.0)

    assert result == EmissaryCallFailure("invalid_response")
    assert seen == []
