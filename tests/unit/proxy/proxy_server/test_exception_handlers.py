"""Behavior pins for the proxy_server exception handlers.

Pins covered:
- ``openai_exception_handler``
- ``_close_dangling_otel_server_span``
- ``otel_request_validation_exception_handler``
- ``otel_unhandled_exception_handler``
- ``otlp_http_exception_handler``
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import weakref
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.testclient import WebSocketDenialResponse
from starlette.types import Message
from starlette.websockets import WebSocket, WebSocketDisconnect

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.proxy._types import (
    AwsErrorTypeProxyException,
    ModelAccessDeniedProxyException,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.openai_error_payload import OverloadedProxyException
from litellm.proxy.proxy_server import (
    ProxyConfig,
    _close_dangling_otel_server_span,
    aws_error_type_exception_handler,
    openai_exception_handler,
    otel_request_validation_exception_handler,
    otel_unhandled_exception_handler,
    otlp_http_exception_handler,
)
from litellm.proxy.utils import ProxyLogging

from .conftest import normalize


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("error_envelope", ("proxy", "http", "aws"))
@pytest.mark.parametrize("num_retries", (0, None), ids=("retries-zero", "default-retries"))
async def test_failed_endpoint_releases_request_body_without_cyclic_gc(
    error_envelope: str,
    num_retries: int | None,
    caplog: pytest.LogCaptureFixture,
    failure_fields_executor: ThreadPoolExecutor,
) -> None:
    caplog.set_level(logging.CRITICAL, logger="LiteLLM Proxy")
    caplog.set_level(logging.CRITICAL, logger="LiteLLM")

    class Body(str):
        def __repr__(self) -> str:
            return f"<Body length={len(self)}>"

    references: Final[asyncio.Queue[weakref.ReferenceType[Body]]] = asyncio.Queue()
    router: Final = Router(
        model_list=[
            {
                "model_name": "judge",
                "litellm_params": {
                    "model": "openai/judge",
                    "api_base": "https://failure.example/v1",
                    "api_key": "fake",
                },
            }
        ],
        **({} if num_retries is None else {"num_retries": num_retries}),
        retry_after=0,
    )
    app: Final = FastAPI(
        exception_handlers={
            ProxyException: openai_exception_handler,
            StarletteHTTPException: otlp_http_exception_handler,
            AwsErrorTypeProxyException: aws_error_type_exception_handler,
        }
    )

    @app.post("/v1/chat/completions")
    async def endpoint(request: Request) -> None:
        body: Final = Body((await request.body()).decode())
        await references.put(weakref.ref(body))
        processor: Final = ProxyBaseLLMRequestProcessing(
            data={"model": "judge", "messages": [{"role": "user", "content": body}]}
        )
        try:
            await processor.base_process_llm_request(
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
                route_type="acompletion",
                proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
                general_settings={},
                proxy_config=ProxyConfig(),
                llm_router=router,
            )
        except Exception as error:
            try:
                await processor.handle_llm_api_exception(
                    e=error,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
                )
            except ProxyException as proxy_error:
                if error_envelope == "http":
                    raise HTTPException(status_code=500, detail=proxy_error.message) from proxy_error
                if error_envelope == "aws":
                    raise AwsErrorTypeProxyException(proxy_error, "InternalServerException") from proxy_error
                raise

    gc.disable()
    try:
        with respx.mock as upstream:
            upstream.post("https://failure.example/v1/chat/completions").respond(
                500, json={"error": {"message": "server failed", "type": "server_error"}}
            )
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
                response: Final = await asyncio.create_task(client.post("/v1/chat/completions", content=b"x" * 1024**2))
            reference: Final = await references.get()
        failure_fields_executor.shutdown(wait=True)
        assert response.status_code == 500, response.text
        assert "server failed" in response.text
        assert reference() is None
    finally:
        gc.enable()
        router.reset()


def _make_request(parent_otel_span=None, path="/chat/completions", headers=()):
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": list(headers),
            "state": {"parent_otel_span": parent_otel_span},
        }
    )


# ---------------------------------------------------------------------------
# openai_exception_handler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_exception_handler_returns_mapped_payload():
    exc = ProxyException(
        message="bad input",
        type="invalid_request_error",
        param="model",
        code=400,
    )
    request = _make_request()

    response = await openai_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 400
    assert normalize(body) == {
        "error": {
            "message": "bad input",
            "type": "invalid_request_error",
            "param": "model",
            "code": "400",
        }
    }


@pytest.mark.asyncio
async def test_openai_exception_handler_answers_an_error_raised_without_a_status_as_json_500():
    exc = ProxyException(message="guardrail rejected the prompt", type="server_error", param=None)
    request = _make_request()

    response = await openai_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 500
    assert body == {
        "error": {
            "message": "guardrail rejected the prompt",
            "type": "server_error",
            "param": None,
            "code": "500",
        }
    }


@pytest.mark.asyncio
async def test_openai_exception_handler_keeps_a_redirect_a_guardrail_raised():
    exc = ProxyException(
        message="sign in first",
        type="auth_error",
        param=None,
        code=302,
        headers={"location": "https://sso.example.com/login"},
    )

    response = await openai_exception_handler(request=_make_request(), exc=exc)

    assert response.status_code == 302
    assert response.headers["location"] == "https://sso.example.com/login"
    assert json.loads(response.body)["error"]["code"] == "302"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [102, 204, 205, 304])
async def test_openai_exception_handler_answers_500_for_a_code_no_error_body_can_carry(code):
    exc = ProxyException(message="still working", type="server_error", param=None, code=code)

    response = await openai_exception_handler(request=_make_request(), exc=exc)

    assert response.status_code == 500
    assert json.loads(response.body)["error"]["code"] == "500"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [" 429", "+429", "4_29", "429\n"])
async def test_openai_exception_handler_reads_a_padded_code_the_way_int_does(code):
    exc = ProxyException(message="slow down", type="rate_limit_error", param=None, code=code)

    response = await openai_exception_handler(request=_make_request(), exc=exc)

    assert response.status_code == 429
    assert json.loads(response.body)["error"]["code"] == code


@pytest.mark.asyncio
async def test_openai_exception_handler_keeps_an_overloaded_errors_own_code():
    exc = OverloadedProxyException(message="Overloaded", headers=None, provider_specific_fields=None)
    request = _make_request()

    response = await openai_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 503
    assert body["error"]["code"] == "server_is_overloaded"


def _call_id_exception(headers):
    return ProxyException(
        message="bad input",
        type="invalid_request_error",
        param="model",
        code=400,
        headers=headers,
    )


@pytest.mark.asyncio
async def test_openai_exception_handler_copies_the_call_id_into_the_error_when_opted_in(monkeypatch):
    """With include_call_id_in_error_body on, error.litellm_call_id is byte-identical to the
    x-litellm-call-id header, so a pasted str(e) names the request to look up."""
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"include_call_id_in_error_body": True})
    exc = _call_id_exception({"x-litellm-call-id": "call-8302"})

    response = await openai_exception_handler(request=_make_request(), exc=exc)
    body = json.loads(response.body)

    assert response.headers["x-litellm-call-id"] == "call-8302"
    assert body == {
        "error": {
            "message": "bad input",
            "type": "invalid_request_error",
            "param": "model",
            "code": "400",
            "litellm_call_id": "call-8302",
        }
    }


@pytest.mark.asyncio
async def test_openai_exception_handler_leaves_the_error_alone_when_opted_out(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    exc = _call_id_exception({"x-litellm-call-id": "call-8302"})

    response = await openai_exception_handler(request=_make_request(), exc=exc)
    body = json.loads(response.body)

    assert response.headers["x-litellm-call-id"] == "call-8302"
    assert body == {
        "error": {
            "message": "bad input",
            "type": "invalid_request_error",
            "param": "model",
            "code": "400",
        }
    }


@pytest.mark.asyncio
async def test_openai_exception_handler_never_fabricates_a_call_id(monkeypatch):
    """An error raised before a call id exists (auth failures, say) carries no header,
    and the body must not invent one."""
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"include_call_id_in_error_body": True})
    exc = _call_id_exception({})

    response = await openai_exception_handler(request=_make_request(), exc=exc)
    body = json.loads(response.body)

    assert "x-litellm-call-id" not in response.headers
    assert "litellm_call_id" not in body["error"]


def _model_access_denied_exception() -> ModelAccessDeniedProxyException:
    return ModelAccessDeniedProxyException(
        message="Team not allowed to access model. Tried to access gpt-5.6",
        internal_message="Team not allowed to access model. This team can only access models=['gpt-5.5']",
        type="team_model_access_denied",
        param="model",
        code=403,
    )


_MESSAGES_ROUTES: Final = (
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/claude_code_gateway/v1/messages",
    "/claude_code_gateway/v1/messages/count_tokens",
)
_ANTHROPIC_PASS_THROUGH_ROUTES: Final = (
    "/anthropic/v1/messages",
    "/anthropic/v1/messages/count_tokens",
    "/anthropic/v1/models",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", (*_MESSAGES_ROUTES, *_ANTHROPIC_PASS_THROUGH_ROUTES))
async def test_a_model_access_denial_answers_the_anthropic_not_found_error_on_the_messages_routes(path: str) -> None:
    response: Final = await openai_exception_handler(
        request=_make_request(path=path), exc=_model_access_denied_exception()
    )
    body: Final = json.loads(response.body)

    assert response.status_code == 404
    assert body == {
        "type": "error",
        "error": {
            "type": "not_found_error",
            "message": "Team not allowed to access model. Tried to access gpt-5.6",
            "litellm_error_type": "team_model_access_denied",
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,anthropic_type",
    [
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "not_found_error"),
        (429, "rate_limit_error"),
        (402, "billing_error"),
        (409, "conflict_error"),
        (504, "timeout_error"),
        (405, "invalid_request_error"),
        (408, "api_error"),
        (502, "api_error"),
    ],
)
async def test_openai_exception_handler_maps_messages_failures_to_anthropic_error_types(
    status_code: int, anthropic_type: str
) -> None:
    exc: Final = ProxyException(message="denied", type="key_model_access_denied", param="model", code=status_code)

    response: Final = await openai_exception_handler(request=_make_request(path="/v1/messages"), exc=exc)

    assert response.status_code == status_code
    assert json.loads(response.body)["error"]["type"] == anthropic_type


@pytest.mark.asyncio
async def test_openai_exception_handler_keeps_the_status_of_a_budget_failure_on_messages() -> None:
    exc: Final = ProxyException(message="Budget exceeded", type="budget_exceeded", param=None, code=422)

    response: Final = await openai_exception_handler(request=_make_request(path="/v1/messages/count_tokens"), exc=exc)
    body: Final = json.loads(response.body)

    assert response.status_code == 422
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["message"] == "Budget exceeded"
    assert body["error"]["litellm_error_type"] == "budget_exceeded"
    assert "param" not in body["error"] and "code" not in body["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [0, 100, 102, 204, 205, 304, 600, "²"])
async def test_openai_exception_handler_answers_an_anthropic_500_for_a_code_no_error_response_can_carry(
    code: int | str,
) -> None:
    exc: Final = ProxyException(message="custom auth rejected", type="auth_error", param=None, code=code)

    response: Final = await openai_exception_handler(request=_make_request(path="/v1/messages"), exc=exc)

    assert response.status_code == 500
    assert json.loads(response.body) == {
        "type": "error",
        "error": {"type": "api_error", "message": "custom auth rejected", "litellm_error_type": "auth_error"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [302, 418, " 429", "+429", "429\n"])
async def test_openai_exception_handler_answers_messages_with_the_status_other_routes_answer(code: int | str) -> None:
    exc: Final = ProxyException(message="rejected", type="auth_error", param=None, code=code)

    messages: Final = await openai_exception_handler(request=_make_request(path="/v1/messages"), exc=exc)
    chat: Final = await openai_exception_handler(request=_make_request(path="/v1/chat/completions"), exc=exc)

    assert messages.status_code == chat.status_code
    assert json.loads(messages.body)["type"] == "error"


@pytest.mark.asyncio
async def test_openai_exception_handler_keeps_the_openai_envelope_off_the_messages_routes() -> None:
    response: Final = await openai_exception_handler(
        request=_make_request(path="/v1/chat/completions"), exc=_model_access_denied_exception()
    )
    body: Final = json.loads(response.body)

    assert response.status_code == 403
    assert body == {
        "error": {
            "message": "Team not allowed to access model. Tried to access gpt-5.6",
            "type": "team_model_access_denied",
            "param": "model",
            "code": "403",
        }
    }


_ANTHROPIC_VERSION: Final = ((b"anthropic-version", b"2023-06-01"),)
_ANTHROPIC_VERSION_GATED_MODEL_LIST_PATHS: Final = ("/v1/models", "/models", "/claude_code_gateway/v1/models")
_ANTHROPIC_VERSION_GATED_LOOKUP_PATHS: Final = (
    "/v1/models/claude-haiku-5-5",
    "/models/claude-haiku-5-5",
    "/v1/models/anthropic.claude-haiku-5-5-v1:0",
    "/v1/models/anthropic/claude-haiku-5-5",
    "/v1/skills",
    "/v1/skills/skill_01AbCdEf",
    "/v1/skills/skill_01AbCdEf/versions",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "anthropic_status", "anthropic_type"),
    (
        *((path, 404, "not_found_error") for path in _ANTHROPIC_VERSION_GATED_MODEL_LIST_PATHS),
        *((path, 403, "permission_error") for path in _ANTHROPIC_VERSION_GATED_LOOKUP_PATHS),
    ),
)
async def test_an_anthropic_sdk_route_answers_errors_in_the_shape_its_caller_asked_for(
    path: str, anthropic_status: int, anthropic_type: str
) -> None:
    anthropic: Final = await openai_exception_handler(
        request=_make_request(path=path, headers=_ANTHROPIC_VERSION), exc=_model_access_denied_exception()
    )
    openai: Final = await openai_exception_handler(
        request=_make_request(path=path), exc=_model_access_denied_exception()
    )

    assert (anthropic.status_code, openai.status_code) == (anthropic_status, 403)
    assert json.loads(anthropic.body) == {
        "type": "error",
        "error": {
            "type": anthropic_type,
            "message": "Team not allowed to access model. Tried to access gpt-5.6",
            "litellm_error_type": "team_model_access_denied",
        },
    }
    assert json.loads(openai.body)["error"]["type"] == "team_model_access_denied"
    assert "type" not in json.loads(openai.body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    (
        "/v1/skillsets",
        "/v1/skills/skill_01AbCdEf/archive",
        "/v1/model/info",
        "/v1/chat/completions",
        "/v1/models/gemini-2.5-flash:generateContent",
        "/v1/models/gemini-2.5-flash:streamGenerateContent",
        "/models/gemini-2.5-flash:countTokens",
        "/v1/models/bedrock/claude-haiku-5-5:generateContent",
    ),
)
async def test_a_route_outside_the_anthropic_sdk_surface_keeps_the_openai_envelope_with_anthropic_version(
    path: str,
) -> None:
    response: Final = await openai_exception_handler(
        request=_make_request(path=path, headers=_ANTHROPIC_VERSION), exc=_model_access_denied_exception()
    )
    body: Final = json.loads(response.body)

    assert response.status_code == 403
    assert "type" not in body
    assert body["error"]["type"] == "team_model_access_denied"


@pytest.mark.asyncio
async def test_openai_exception_handler_messages_route_copies_the_call_id_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"include_call_id_in_error_body": True})
    exc: Final = ProxyException(
        message="denied",
        type="team_model_access_denied",
        param="model",
        code=403,
        headers={"x-litellm-call-id": "call-8302"},
        provider_specific_fields={"guardrail": "keyword-block"},
    )

    response: Final = await openai_exception_handler(request=_make_request(path="/v1/messages"), exc=exc)
    body: Final = json.loads(response.body)

    assert response.headers["x-litellm-call-id"] == "call-8302"
    assert body["error"] == {
        "type": "permission_error",
        "message": "denied",
        "provider_specific_fields": {"guardrail": "keyword-block"},
        "litellm_error_type": "team_model_access_denied",
        "litellm_call_id": "call-8302",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/v1/messages", "/anthropic/v1/messages"))
async def test_a_messages_request_with_no_key_answers_the_anthropic_authentication_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "test-master-key")
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    response: Final = client.post(path, json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]})
    body: Final = response.json()

    assert response.status_code == 401
    assert body["type"] == "error"
    assert body["error"]["type"] == "authentication_error"
    assert "param" not in body["error"]


# ---------------------------------------------------------------------------
# _close_dangling_otel_server_span
# ---------------------------------------------------------------------------


def test_close_dangling_otel_server_span_records_status_and_ends(monkeypatch):
    """Happy path: with a logger and an active span, the handler sets the
    response status, marks ERROR (>=400), ends the span, and clears state."""
    import litellm.proxy.proxy_server as ps

    span = MagicMock()
    fake_logger = MagicMock()
    monkeypatch.setattr(ps, "open_telemetry_logger", fake_logger, raising=False)
    request = _make_request(parent_otel_span=span)

    _close_dangling_otel_server_span(request=request, status_code=502)

    observed = {
        "status_attr_called": fake_logger.set_response_status_code_attribute.called,
        "set_status_called": span.set_status.called,
        "ended": span.end.called,
        "state_cleared": request.state.parent_otel_span is None,
    }
    assert normalize(observed) == {
        "status_attr_called": True,
        "set_status_called": True,
        "ended": True,
        "state_cleared": True,
    }


def test_close_dangling_otel_server_span_v2_stamps_error_without_ending(monkeypatch):
    """LIT-4179: under OTel v2 the FastAPI instrumentor owns the SERVER span, so
    the handler must only stamp error.* on it (via record_error_attributes_on_span)
    and must NOT set status, end the span, or clear request state — otherwise the
    instrumentor's http.* attributes and span close are lost."""
    import litellm.integrations.otel.model.config as otel_config
    import litellm.proxy.proxy_server as ps

    span = MagicMock()
    fake_logger = MagicMock()
    monkeypatch.setattr(ps, "open_telemetry_logger", fake_logger, raising=False)
    monkeypatch.setattr(otel_config, "is_otel_v2_enabled", lambda: True)
    request = _make_request(parent_otel_span=span)
    exc = ProxyException(message="bad", type="bad_request_error", param=None, code=400)

    _close_dangling_otel_server_span(request=request, status_code=422, exc=exc)

    fake_logger.record_error_attributes_on_span.assert_called_once_with(span, exc, 422)
    assert not span.end.called
    assert not span.set_status.called
    assert not fake_logger.set_response_status_code_attribute.called
    assert request.state.parent_otel_span is span


def test_close_dangling_otel_server_span_v2_success_does_not_stamp(monkeypatch):
    """Under v2 a sub-400 status must not stamp an error onto the SERVER span."""
    import litellm.integrations.otel.model.config as otel_config
    import litellm.proxy.proxy_server as ps

    span = MagicMock()
    fake_logger = MagicMock()
    monkeypatch.setattr(ps, "open_telemetry_logger", fake_logger, raising=False)
    monkeypatch.setattr(otel_config, "is_otel_v2_enabled", lambda: True)
    request = _make_request(parent_otel_span=span)

    _close_dangling_otel_server_span(request=request, status_code=200)

    assert not fake_logger.record_error_attributes_on_span.called
    assert not span.end.called


def test_close_dangling_otel_server_span_missing_span_is_noop_error():
    """When parent_otel_span is missing the call short-circuits — no error."""
    request = _make_request(parent_otel_span=None)

    result = _close_dangling_otel_server_span(request=request, status_code=200)
    assert result is None
    assert request.state.parent_otel_span is None


def test_close_dangling_otel_server_span_logger_raises_state_cleared_error(monkeypatch):
    """Logger raising is caught; state.parent_otel_span is cleared regardless."""
    import litellm.proxy.proxy_server as ps

    span = MagicMock()
    fake_logger = MagicMock()
    fake_logger.set_response_status_code_attribute.side_effect = RuntimeError("boom")
    monkeypatch.setattr(ps, "open_telemetry_logger", fake_logger, raising=False)
    request = _make_request(parent_otel_span=span)

    _close_dangling_otel_server_span(request=request, status_code=500)

    assert request.state.parent_otel_span is None


# ---------------------------------------------------------------------------
# otel_request_validation_exception_handler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_returns_422_detail():
    errors = [{"loc": ["body", "model"], "msg": "field required", "type": "missing", "input": {"messages": []}}]
    exc = RequestValidationError(errors)
    request = _make_request()

    response = await otel_request_validation_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 422
    assert body == {"detail": [{"type": "missing", "loc": ["body", "model"], "msg": "field required"}]}


@pytest.mark.asyncio
async def test_a_bad_query_value_from_an_anthropic_client_answers_the_anthropic_invalid_request_error() -> None:
    errors: Final = [
        {"type": "int_parsing", "loc": ["query", "limit"], "msg": "Input should be a valid integer", "input": "abc"}
    ]
    request: Final = _make_request(path="/v1/skills", headers=_ANTHROPIC_VERSION)

    anthropic: Final = await otel_request_validation_exception_handler(request, RequestValidationError(errors))
    openai: Final = await otel_request_validation_exception_handler(
        _make_request(path="/v1/skills"), RequestValidationError(errors)
    )

    assert (anthropic.status_code, openai.status_code) == (422, 422)
    assert json.loads(anthropic.body) == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "query.limit: Input should be a valid integer"},
    }
    assert json.loads(openai.body) == {
        "detail": [{"type": "int_parsing", "loc": ["query", "limit"], "msg": "Input should be a valid integer"}]
    }


_SUBMITTED_PASSWORD: Final = "hunter2-Sup3rSecret!"
_PASSWORD_LEAKING_ERRORS: Final = (
    {
        "type": "missing",
        "loc": ["body", "new_password"],
        "msg": "Field required",
        "input": {"current_password": _SUBMITTED_PASSWORD},
    },
    {
        "type": "value_error",
        "loc": ["body", "password"],
        "msg": "Value error, password cannot be set via /user/new",
        "input": _SUBMITTED_PASSWORD,
        "ctx": {"error": ValueError(_SUBMITTED_PASSWORD)},
    },
)
_PUBLIC_ERRORS: Final = (
    {"type": "missing", "loc": ["body", "new_password"], "msg": "Field required"},
    {"type": "value_error", "loc": ["body", "password"], "msg": "Value error, password cannot be set via /user/new"},
)


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_never_echoes_the_submitted_body():
    """A pydantic error carries the offending value as ``input`` (the whole body for a
    ``missing`` error) and input-derived values in ``ctx``; a caller who mistyped a
    request holding a password must not get that password back."""
    exc = RequestValidationError(list(_PASSWORD_LEAKING_ERRORS))

    response = await otel_request_validation_exception_handler(request=_make_request(), exc=exc)

    assert response.status_code == 422
    assert json.loads(response.body) == {"detail": list(_PUBLIC_ERRORS)}
    assert _SUBMITTED_PASSWORD.encode() not in response.body


@pytest.mark.asyncio
async def test_a_validation_error_to_an_anthropic_client_never_echoes_the_submitted_body() -> None:
    request: Final = _make_request(path="/v1/models", headers=_ANTHROPIC_VERSION)

    response: Final = await otel_request_validation_exception_handler(
        request, RequestValidationError(list(_PASSWORD_LEAKING_ERRORS))
    )

    assert response.status_code == 422
    assert json.loads(response.body)["error"]["message"] == (
        "body.new_password: Field required; body.password: Value error, password cannot be set via /user/new"
    )
    assert _SUBMITTED_PASSWORD.encode() not in response.body


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_hands_the_span_only_the_public_errors(monkeypatch):
    """The OTEL SERVER span's error message is ``str(exc)``, which FastAPI builds from
    every error dict ``input`` included, so the span gets the same public-only errors
    the caller does, and keeps the traceback the original carried."""
    import litellm.proxy.proxy_server as ps

    fake_logger = MagicMock()
    monkeypatch.setattr(ps, "open_telemetry_logger", fake_logger, raising=False)
    exc = RequestValidationError(list(_PASSWORD_LEAKING_ERRORS))
    try:
        raise exc
    except RequestValidationError as raised:
        original_traceback = raised.__traceback__
    request = _make_request(parent_otel_span=MagicMock())

    await otel_request_validation_exception_handler(request=request, exc=exc)

    (_span, span_exc, status_code) = fake_logger.record_error_attributes_on_span.call_args.args
    assert status_code == 422
    assert isinstance(span_exc, RequestValidationError)
    assert list(span_exc.errors()) == list(_PUBLIC_ERRORS)
    assert _SUBMITTED_PASSWORD not in str(span_exc)
    assert span_exc.__traceback__ is original_traceback


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_empty_errors_invalid_payload():
    """An empty error list still returns 422 — the validator emitted nothing
    but the handler must not crash and the body must remain well-formed."""
    exc = RequestValidationError([])
    request = _make_request()

    response = await otel_request_validation_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 422
    assert body == {"detail": []}


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_returns_a_problem_on_the_control_plane():
    """`/management/v1` answers validation errors as RFC 9457, so a caller there gets a
    400 problem document rather than the proxy-wide 422 `{"detail": [...]}` shape."""
    errors = [
        {"loc": ["query", "page_size"], "msg": "Input should be less than or equal to 100", "type": "less_than_equal"}
    ]
    exc = RequestValidationError(errors)
    request = _make_request(path="/management/v1/spend_logs/end_users")

    response = await otel_request_validation_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 400
    assert response.media_type == "application/problem+json"
    assert body["type"].startswith("urn:")
    assert body["status"] == 400
    assert "page_size" in body["detail"]
    assert "detail" in body and not isinstance(body["detail"], list)


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_answers_a_bad_control_plane_body_with_422():
    """A request body that fails validation, an unknown field included, is 422 on
    `/management/v1`; only query parameter problems are 400."""
    errors = [
        {"loc": ["body", "users", 0, "user_emial"], "msg": "Extra inputs are not permitted", "type": "extra_forbidden"}
    ]
    exc = RequestValidationError(errors)
    request = _make_request(path="/management/v1/users/bulk")

    response = await otel_request_validation_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 422
    assert response.media_type == "application/problem+json"
    assert body["type"] == "urn:litellm:error:invalid-request-body"
    assert body["status"] == 422
    assert "users.0.user_emial: Extra inputs are not permitted" in body["detail"]


@pytest.mark.asyncio
async def test_otel_request_validation_exception_handler_leaves_other_routes_on_422():
    """The problem+json branch is scoped by path prefix. A route that merely contains
    the word management, or sits above the prefix, keeps the shape its callers parse."""
    exc = RequestValidationError([])

    for path in ("/management", "/v1/management/foo", "/customer/list"):
        response = await otel_request_validation_exception_handler(request=_make_request(path=path), exc=exc)

        assert response.status_code == 422, path
        assert json.loads(response.body) == {"detail": []}, path


# ---------------------------------------------------------------------------
# otel_unhandled_exception_handler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_otel_unhandled_exception_handler_returns_500_generic_payload():
    exc = RuntimeError("kaboom")
    request = _make_request()

    response = await otel_unhandled_exception_handler(request=request, exc=exc)
    body = json.loads(response.body)

    assert response.status_code == 500
    assert normalize(body) == {
        "error": {
            "message": "Internal server error",
            "type": "internal_server_error",
        }
    }


def test_an_unloaded_credential_refusal_a_route_lets_escape_answers_400_inside_the_middleware_stack() -> None:
    from litellm.proxy.proxy_server import app as proxy_app
    from litellm.utils import unloaded_credential_error

    async def refused_pass_through() -> None:
        raise unloaded_credential_error({"litellm_credential_name": "gone-cred", "model": "anthropic/claude-haiku-5-5"})

    app: Final = FastAPI(exception_handlers=dict(proxy_app.exception_handlers))
    app.add_middleware(CORSMiddleware, allow_origins=["*"])
    app.add_api_route("/anthropic/v1/messages", refused_pass_through, methods=["POST"])

    response: Final = TestClient(app).post("/anthropic/v1/messages", headers={"Origin": "https://ui.example"})

    assert response.status_code == 400
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "No credential named 'gone-cred' is loaded, so the request was not sent" in response.json()["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("include", [True, False])
async def test_otel_unhandled_exception_handler_honors_the_litellm_header_opt_out(
    include: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "include_litellm_headers", include)
    request: Final = _make_request()
    request.state.litellm_call_id = "call-123"

    response: Final = await otel_unhandled_exception_handler(request=request, exc=RuntimeError("kaboom"))

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    assert Headers(raw=response.raw_headers).get("x-litellm-call-id") == ("call-123" if include else None)


_DB_OUTAGE_503_BODY: Final = {
    "error": {
        "message": "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly.",
        "type": "no_db_connection",
        "param": None,
        "code": "503",
    }
}


def _raised_from(outer: Exception, cause: Exception) -> Exception:
    try:
        raise outer from cause
    except Exception as chained:
        return chained


async def _raised_by_prisma_http(error: Exception) -> Exception:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error

    from prisma._async_http import HTTP as PrismaHTTP

    engine_http: Final = PrismaHTTP(transport=httpx.MockTransport(fail))
    try:
        await engine_http.request("POST", "http://query-engine/")
    except Exception as raised:
        return raised
    finally:
        await engine_http.close()
    raise AssertionError("the prisma http client swallowed the transport error")


async def _timed_out_waiting_on_prisma_http() -> Exception:
    sent: Final = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        sent.set()
        await asyncio.Event().wait()
        return httpx.Response(200)

    from prisma._async_http import HTTP as PrismaHTTP

    engine_http: Final = PrismaHTTP(transport=httpx.MockTransport(hang))
    query: Final = asyncio.ensure_future(engine_http.request("POST", "http://query-engine/"))
    await sent.wait()
    query.cancel()
    try:
        try:
            await query
        except asyncio.CancelledError as cancelled:
            raise asyncio.TimeoutError from cancelled
    except asyncio.TimeoutError as raised:
        return raised
    finally:
        await engine_http.close()
    raise AssertionError("the hung prisma request was not cancelled")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_error",
    [
        httpx.ConnectError("All connection attempts failed"),
        httpx.ReadTimeout("timed out"),
        ConnectionResetError("Connection reset by peer"),
    ],
    ids=lambda error: type(error).__name__,
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["raw", "as_cause"])
async def test_otel_unhandled_exception_handler_answers_a_db_outage_with_503_no_db_connection(
    transport_error: Exception, wrapped: bool
):
    outage: Final = await _raised_by_prisma_http(transport_error)
    exc: Final = _raised_from(RuntimeError("user read failed"), outage) if wrapped else outage

    response = await otel_unhandled_exception_handler(request=_make_request(path="/v2/team/list"), exc=exc)

    assert response.status_code == 503
    assert json.loads(response.body) == _DB_OUTAGE_503_BODY


@pytest.mark.asyncio
async def test_otel_unhandled_exception_handler_answers_a_timed_out_db_call_with_503_no_db_connection():
    exc: Final = await _timed_out_waiting_on_prisma_http()

    response = await otel_unhandled_exception_handler(request=_make_request(path="/v2/team/list"), exc=exc)

    assert response.status_code == 503
    assert json.loads(response.body) == _DB_OUTAGE_503_BODY


@pytest.mark.asyncio
async def test_otel_unhandled_exception_handler_answers_a_stalled_db_lookup_with_503_no_db_connection():
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    response = await otel_unhandled_exception_handler(
        request=_make_request(path="/v2/team/list"), exc=DBLookupDeadlineExceeded("team", 5.0)
    )

    assert response.status_code == 503
    assert json.loads(response.body) == _DB_OUTAGE_503_BODY


async def _raised_by_provider_http(error: Exception) -> Exception:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as provider_http:
        try:
            await provider_http.post("http://guardrail-host/check")
        except Exception as raised:
            return raised
    raise AssertionError("the http client swallowed the transport error")


def _raised_by_the_filesystem(path: str) -> Exception:
    try:
        open(path, "rb").close()
    except OSError as raised:
        return raised
    raise AssertionError(f"{path} exists")


async def _timed_out_outside_the_database() -> Exception:
    try:
        await asyncio.wait_for(asyncio.Event().wait(), timeout=0)
    except asyncio.TimeoutError as raised:
        return raised
    raise AssertionError("the wait did not time out")


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["raw", "as_cause"])
@pytest.mark.parametrize(
    "failure",
    ["missing_file", "permission", "builtin_timeout", "asyncio_timeout", "connect_error", "read_timeout", "reset"],
)
async def test_otel_unhandled_exception_handler_answers_a_failure_outside_the_database_with_500(
    failure: str, wrapped: bool, tmp_path
):
    if failure == "missing_file":
        raised = _raised_by_the_filesystem(str(tmp_path / "missing-logo.png"))
    elif failure == "permission":
        raised = PermissionError(13, "Permission denied")
    elif failure == "builtin_timeout":
        raised = TimeoutError("guardrail timed out")
    elif failure == "asyncio_timeout":
        raised = await _timed_out_outside_the_database()
    elif failure == "connect_error":
        raised = await _raised_by_provider_http(httpx.ConnectError("All connection attempts failed"))
    elif failure == "read_timeout":
        raised = await _raised_by_provider_http(httpx.ReadTimeout("timed out"))
    else:
        raised = await _raised_by_provider_http(ConnectionResetError("Connection reset by peer"))
    exc: Final = _raised_from(RuntimeError("callback failed"), raised) if wrapped else raised

    response = await otel_unhandled_exception_handler(request=_make_request(path="/upload/logo"), exc=exc)

    assert response.status_code == 500
    assert json.loads(response.body) == {"error": {"message": "Internal server error", "type": "internal_server_error"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/v1/messages", "/claude_code_gateway/v1/messages", "/anthropic/v1/messages"))
async def test_otel_unhandled_exception_handler_answers_the_anthropic_api_error_on_the_messages_routes(
    path: str,
) -> None:
    response: Final = await otel_unhandled_exception_handler(
        request=_make_request(path=path), exc=RuntimeError("kaboom")
    )

    assert response.status_code == 500
    assert json.loads(response.body) == {
        "type": "error",
        "error": {"type": "api_error", "message": "Internal server error"},
    }


@pytest.mark.asyncio
async def test_otel_unhandled_exception_handler_reraises_proxy_exception_error():
    """ProxyException / HTTPException / RequestValidationError are re-raised
    so the dedicated handler runs."""
    exc = ProxyException(message="m", type="t", param="p", code=403)
    request = _make_request()

    with pytest.raises(ProxyException):
        await otel_unhandled_exception_handler(request=request, exc=exc)


@pytest.mark.asyncio
async def test_otel_unhandled_exception_handler_reraises_http_exception_invalid():
    request = _make_request()
    with pytest.raises(HTTPException):
        await otel_unhandled_exception_handler(request=request, exc=HTTPException(status_code=418, detail="teapot"))


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", ["application/json", "application/x-protobuf"])
@pytest.mark.parametrize("root_path", ["", "/tenant-a"])
@pytest.mark.parametrize(
    "error",
    [
        ProxyException("database credentials: secret", "auth_error", None, 401),
        HTTPException(403, "database credentials: secret"),
    ],
)
async def test_otlp_auth_errors_hide_internal_details(
    media_type: str,
    root_path: str,
    error: ProxyException | HTTPException,
) -> None:
    from google.rpc.status_pb2 import Status

    from litellm.proxy.proxy_server import otlp_http_exception_handler

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": root_path + "/v1/traces",
            "root_path": root_path,
            "headers": [(b"content-type", media_type.encode())],
        }
    )
    response: Final = (
        await openai_exception_handler(request, error)
        if isinstance(error, ProxyException)
        else await otlp_http_exception_handler(request, error)
    )
    assert response is not None
    assert response.status_code == (401 if isinstance(error, ProxyException) else 403)
    assert response.headers["content-type"].startswith(media_type)
    message: Final = (
        json.loads(response.body)["message"]
        if media_type == "application/json"
        else Status.FromString(response.body).message
    )
    expected: Final = "Unauthorized" if isinstance(error, ProxyException) else "Forbidden"
    assert message == expected


def _websocket(sent: list[Message]) -> WebSocket:
    async def receive() -> Message:
        return {"type": "websocket.connect"}

    async def send(message: Message) -> None:
        sent.append(message)

    return WebSocket({"type": "websocket", "path": "/v1/responses", "headers": [], "query_string": b""}, receive, send)


@pytest.mark.asyncio
async def test_http_exception_on_a_plain_http_request_keeps_the_default_json_body() -> None:
    request: Final = _make_request(path="/v1/models")

    response: Final = await otlp_http_exception_handler(request, HTTPException(404, "not found"))

    assert response is not None
    assert response.status_code == 404
    assert json.loads(bytes(response.body)) == {"detail": "not found"}


@pytest.mark.asyncio
async def test_a_missing_model_looked_up_by_an_anthropic_client_answers_the_anthropic_not_found_error() -> None:
    message: Final = "The model `no-such-model` does not exist or is not accessible"
    request: Final = _make_request(path="/v1/models/no-such-model", headers=_ANTHROPIC_VERSION)

    response: Final = await otlp_http_exception_handler(request, HTTPException(404, message))

    assert response is not None
    assert response.status_code == 404
    assert json.loads(bytes(response.body)) == {"type": "error", "error": {"type": "not_found_error", "message": message}}


@pytest.mark.asyncio
async def test_a_model_lookup_refusal_keeps_its_raised_status_whatever_its_message_says() -> None:
    message: Final = "The model `No deployments available` does not exist or is not accessible"
    request: Final = _make_request(path="/v1/models/No deployments available", headers=_ANTHROPIC_VERSION)

    response: Final = await otlp_http_exception_handler(request, HTTPException(404, message))

    assert response is not None
    assert response.status_code == 404
    assert json.loads(bytes(response.body)) == {"type": "error", "error": {"type": "not_found_error", "message": message}}


@pytest.mark.asyncio
async def test_a_skill_search_refusal_to_an_anthropic_client_reads_its_reason_and_keeps_its_error_code() -> None:
    detail: Final = {"error": "skill_search_not_configured", "message": "Skill search needs an embedding model"}
    request: Final = _make_request(path="/v1/skills", headers=_ANTHROPIC_VERSION)

    response: Final = await otlp_http_exception_handler(request, HTTPException(400, detail))

    assert response is not None
    assert response.status_code == 400
    assert json.loads(bytes(response.body)) == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "Skill search needs an embedding model",
            "provider_specific_fields": detail,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "connect",
    [lambda: _make_request(path="/v1/models"), lambda: _websocket([])],
    ids=["http", "connecting-websocket"],
)
async def test_http_exception_answers_with_only_the_raised_headers_http_can_carry(
    connect: Callable[[], Request | WebSocket],
) -> None:
    raised: Final = HTTPException(
        429, "busy", headers={"Retry-After": "3", "Content-Length": "1", "X-Busy-Reason": "queue full \u2192 retry"}
    )

    response: Final = await otlp_http_exception_handler(connect(), raised)

    assert response is not None
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert response.headers["content-length"] == str(len(bytes(response.body)))
    assert "x-busy-reason" not in response.headers


def _busy_proxy_exception() -> ProxyException:
    return ProxyException(
        message="busy",
        type="rate_limit_error",
        param=None,
        code=429,
        headers={
            "Retry-After": "3",
            "x-api-key": "<HOOK_API_KEY>",
            "X-Busy-Reason": "queue full \u2192 retry",
            "X-Padded": " 3",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        lambda: openai_exception_handler(request=_make_request(), exc=_busy_proxy_exception()),
        lambda: openai_exception_handler(request=_make_request(path="/v1/messages"), exc=_busy_proxy_exception()),
        lambda: aws_error_type_exception_handler(
            _make_request(), AwsErrorTypeProxyException(_busy_proxy_exception(), "ThrottlingException")
        ),
    ],
    ids=["openai", "anthropic", "aws"],
)
async def test_a_proxy_exception_answers_its_status_with_only_the_headers_http_can_carry(
    answer: Callable[[], Awaitable[Response]],
) -> None:
    response: Final = await answer()

    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert response.headers["x-api-key"] == "<HOOK_API_KEY>"
    assert "x-busy-reason" not in response.headers
    assert response.headers["x-padded"] == "3"


@pytest.mark.asyncio
async def test_an_aws_error_answers_one_error_type_even_when_the_raised_headers_spell_it_differently() -> None:
    raised: Final = ProxyException(
        message="busy",
        type="rate_limit_error",
        param=None,
        code=429,
        headers={"Retry-After": "3", "X-Amzn-ErrorType": "Raised"},
    )

    response: Final = await aws_error_type_exception_handler(
        _make_request(), AwsErrorTypeProxyException(raised, "ThrottlingException")
    )

    assert response.headers.getlist("x-amzn-errortype") == ["ThrottlingException"]
    assert response.headers["retry-after"] == "3"


@pytest.mark.asyncio
async def test_a_disabled_claude_code_gateway_answers_the_anthropic_not_found_error() -> None:
    request: Final = _make_request(path="/claude_code_gateway/v1/messages")

    response: Final = await otlp_http_exception_handler(
        request, HTTPException(404, "Claude Code gateway is not enabled")
    )

    assert response is not None
    assert response.status_code == 404
    assert json.loads(bytes(response.body)) == {
        "type": "error",
        "error": {"type": "not_found_error", "message": "Claude Code gateway is not enabled"},
    }


def test_a_get_on_messages_answers_the_anthropic_envelope_and_keeps_the_allow_header(client: TestClient) -> None:
    response: Final = client.get("/v1/messages")

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert response.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "Method Not Allowed"},
    }


@pytest.mark.asyncio
async def test_http_exception_on_a_websocket_closed_before_accept_sends_nothing_more() -> None:
    sent: Final[list[Message]] = []
    websocket: Final = _websocket(sent)
    await websocket.close(code=1008)

    response: Final = await otlp_http_exception_handler(websocket, HTTPException(403, "No API key provided"))

    assert response is None
    assert sent == [{"type": "websocket.close", "code": 1008, "reason": ""}]


@pytest.mark.asyncio
async def test_http_exception_on_a_connecting_websocket_denies_the_upgrade_with_its_status() -> None:
    websocket: Final = _websocket([])

    response: Final = await otlp_http_exception_handler(websocket, HTTPException(403, "No API key provided"))

    assert response is not None
    assert response.status_code == 403
    assert json.loads(bytes(response.body)) == {"detail": "No API key provided"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("status_code", "close_code"), [(403, 1008), (429, 1008), (500, 1011), (503, 1011)])
async def test_http_exception_on_an_accepted_websocket_closes_it_with_a_matching_code(
    status_code: int, close_code: int
) -> None:
    sent: Final[list[Message]] = []
    websocket: Final = _websocket(sent)
    await websocket.accept()

    response: Final = await otlp_http_exception_handler(websocket, HTTPException(status_code, "late failure"))

    assert response is None
    assert sent[-1] == {"type": "websocket.close", "code": close_code, "reason": ""}


def test_websocket_auth_rejection_reaches_the_client_as_a_denial_instead_of_a_server_error() -> None:
    async def reject_like_user_api_key_auth_websocket(websocket: WebSocket) -> None:
        await websocket.close(code=1008)
        raise HTTPException(status_code=403, detail="No API key provided")

    async def responses(websocket: WebSocket, _: None = Depends(reject_like_user_api_key_auth_websocket)) -> None:
        await websocket.accept()

    app: Final = FastAPI()
    app.exception_handler(HTTPException)(otlp_http_exception_handler)
    app.add_api_websocket_route("/v1/responses", responses)

    with pytest.raises(WebSocketDisconnect) as disconnect, TestClient(app).websocket_connect("/v1/responses"):
        pass

    assert disconnect.value.code == 1008


def test_websocket_rejected_before_any_close_reaches_the_client_as_an_http_denial_with_the_status() -> None:
    async def reject_without_closing(websocket: WebSocket) -> None:
        raise HTTPException(status_code=403, detail="No API key provided")

    async def responses(websocket: WebSocket, _: None = Depends(reject_without_closing)) -> None:
        await websocket.accept()

    app: Final = FastAPI()
    app.exception_handler(HTTPException)(otlp_http_exception_handler)
    app.add_api_websocket_route("/v1/responses", responses)

    with pytest.raises(WebSocketDenialResponse) as denial, TestClient(app).websocket_connect("/v1/responses"):
        pass

    assert denial.value.status_code == 403
    assert denial.value.json() == {"detail": "No API key provided"}
