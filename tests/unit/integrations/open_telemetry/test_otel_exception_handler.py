"""LIT-3193 — exception-handler path. Closes SERVER spans for requests
that fail after auth but before the route handler runs (e.g. /model/new
TypeError or RequestValidationError)."""

import asyncio
import logging
from collections.abc import Callable
from typing import Final

import pytest
from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import litellm.proxy.proxy_server as proxy_server_module
from litellm.proxy._types import ProxyException
from litellm.proxy.management_endpoints.scim.scim_errors import scim_error_from
from litellm.proxy.proxy_server import (
    _close_dangling_otel_server_span,
    openai_exception_handler,
    otel_request_validation_exception_handler,
    otel_unhandled_exception_handler,
    scim_error_exception_handler,
)

from litellm.integrations._types.open_inference import ErrorAttributes

from ._helpers import assert_server_span_attrs, get_server_span


def _fake_request(parent_otel_span: object | None = None, path: str = "/key/generate") -> Request:
    return Request({
        "type": "http", "method": "POST", "path": path, "headers": [],
        "state": {"parent_otel_span": parent_otel_span},
    })


@pytest.fixture
def wired_otel(otel_with_exporter, monkeypatch):
    otel, exporter = otel_with_exporter
    monkeypatch.setattr(proxy_server_module, "open_telemetry_logger", otel)
    return exporter


@pytest.mark.parametrize("status,path", [(500, "/model/new"), (422, "/key/generate")])
def test_close_dangling_span_stamps_status(
    wired_otel, server_span_factory, status, path
):
    request = _fake_request(parent_otel_span=server_span_factory(path), path=path)
    _close_dangling_otel_server_span(request, status)
    assert_server_span_attrs(
        wired_otel,
        expected_status=status,
        expected_url_path=path,
        where=f"{path} {status}",
    )
    assert request.state.parent_otel_span is None


def test_close_dangling_span_noop_when_no_span(wired_otel):
    _close_dangling_otel_server_span(_fake_request(), 500)
    assert wired_otel.get_finished_spans() == ()


def test_close_dangling_span_noop_when_otel_absent(server_span_factory, monkeypatch):
    monkeypatch.setattr(proxy_server_module, "open_telemetry_logger", None)
    request = _fake_request(parent_otel_span=server_span_factory("/key/generate"), path="/key/generate")
    _close_dangling_otel_server_span(request, 500)


@pytest.mark.parametrize(
    "handler,exc,status,path",
    [
        (
            otel_request_validation_exception_handler,
            RequestValidationError(errors=[]),
            422,
            "/key/generate",
        ),
        (
            otel_unhandled_exception_handler,
            TypeError("Deployment.__init__() missing required positional arg"),
            500,
            "/model/new",
        ),
    ],
)
def test_exception_handler_closes_span(
    wired_otel, server_span_factory, handler, exc, status, path
):
    request = _fake_request(parent_otel_span=server_span_factory(path), path=path)
    response = asyncio.run(handler(request, exc))
    assert response.status_code == status
    assert_server_span_attrs(
        wired_otel,
        expected_status=status,
        expected_url_path=path,
        where=f"{handler.__name__} ({type(exc).__name__})",
    )


def test_validation_handler_closes_span_on_the_control_plane_too(wired_otel, server_span_factory):
    """The control plane answers validation errors with a 400 problem document
    instead of the proxy-wide 422, and that branch returns early. It must still
    close the dangling SERVER span, or those requests leak a span apiece."""
    path = "/management/v1/spend_logs/end_users"
    request = _fake_request(parent_otel_span=server_span_factory(path), path=path)

    response = asyncio.run(otel_request_validation_exception_handler(request, RequestValidationError(errors=[])))

    assert response.status_code == 400
    assert response.media_type == "application/problem+json"
    assert_server_span_attrs(
        wired_otel,
        expected_status=400,
        expected_url_path=path,
        where="otel_request_validation_exception_handler (control plane)",
    )


@pytest.mark.parametrize("path", ["/team/list", "/organization/list"])
def test_openai_exception_handler_stamps_structured_error_on_span(
    wired_otel, server_span_factory, path
):
    """A ProxyException 401 (invalid/expired key on a management endpoint) must
    leave error.type, error.code AND error.message on the SERVER span. Pre-fix,
    ProxyException stringified to "" so error.message was dropped — the span
    showed an error with no message."""
    msg = "Authentication Error, Invalid proxy server token passed."
    request = _fake_request(parent_otel_span=server_span_factory(path), path=path)
    exc = ProxyException(message=msg, type="auth_error", param="key", code=401)

    response = asyncio.run(openai_exception_handler(request, exc))
    assert response.status_code == 401

    assert_server_span_attrs(
        wired_otel,
        expected_status=401,
        expected_url_path=path,
        where=f"openai_exception_handler ({path})",
    )
    server_span = get_server_span(wired_otel)
    attrs = server_span.attributes
    assert attrs.get(ErrorAttributes.ERROR_MESSAGE) == msg
    assert attrs.get(ErrorAttributes.ERROR_TYPE) == "ProxyException"
    assert attrs.get(ErrorAttributes.ERROR_CODE) == "401"
    assert server_span.status.description == msg


def test_validation_handler_puts_the_error_message_on_the_span_status(
    wired_otel: InMemorySpanExporter, server_span_factory: Callable[[str], object]
) -> None:
    path: Final = "/team/new"
    request: Final = _fake_request(parent_otel_span=server_span_factory(path), path=path)
    exc: Final = RequestValidationError(
        errors=[{"type": "float_parsing", "loc": ("body", "max_budget"), "msg": "Input should be a valid number"}]
    )

    response: Final = asyncio.run(otel_request_validation_exception_handler(request, exc))

    assert response.status_code == 422
    server_span: Final = get_server_span(wired_otel)
    description: Final = server_span.status.description or ""
    assert "Input should be a valid number" in description
    assert description == server_span.attributes.get(ErrorAttributes.ERROR_MESSAGE)


@pytest.mark.parametrize(
    ("failure", "error_type"),
    [
        (
            ProxyException(
                message="Authentication Error, Invalid API key provided.", type="auth_error", param="key", code=401
            ),
            "ProxyException",
        ),
        (
            RequestValidationError(
                errors=[
                    {
                        "type": "bool_parsing",
                        "loc": ("body", "active"),
                        "msg": "Input should be a valid boolean",
                        "input": "s3cret-input",
                    }
                ]
            ),
            "RequestValidationError",
        ),
        (
            HTTPException(status_code=409, detail={"error": "User already exists with username: erin@example.com"}),
            "HTTPException",
        ),
    ],
    ids=["auth", "validation", "duplicate"],
)
def test_a_scim_error_keeps_the_error_type_the_route_raised_on_the_span(
    wired_otel: InMemorySpanExporter,
    server_span_factory: Callable[[str], object],
    failure: ProxyException | RequestValidationError | HTTPException,
    error_type: str,
) -> None:
    path: Final = "/scim/v2/Users"
    request: Final = _fake_request(parent_otel_span=server_span_factory(path), path=path)
    answered: Final = scim_error_from(failure)

    response: Final = asyncio.run(scim_error_exception_handler(request, answered))

    attributes: Final = get_server_span(wired_otel).attributes
    assert (response.status_code, attributes.get(ErrorAttributes.ERROR_TYPE)) == (answered.status_code, error_type)
    assert "s3cret-input" not in str(attributes.get(ErrorAttributes.ERROR_MESSAGE))


def test_unhandled_handler_reraises_known_exceptions(wired_otel, server_span_factory):
    """ProxyException / HTTPException / RequestValidationError have dedicated handlers."""
    request = _fake_request(parent_otel_span=server_span_factory("/key/generate"), path="/key/generate")
    with pytest.raises(HTTPException):
        asyncio.run(
            otel_unhandled_exception_handler(
                request, HTTPException(status_code=403, detail="forbidden")
            )
        )


# Covers ProxyException raised after auth stashed the span (e.g., invalid-JSON
# body via _read_request_body) — handler must close the dangling SERVER span.
@pytest.mark.parametrize(
    "code,path",
    [
        (400, "/v1/chat/completions"),
        (400, "/v1/messages"),
        (400, "/v1/responses"),
        (429, "/v1/chat/completions"),
        (503, "/v1/chat/completions"),
    ],
)
def test_openai_exception_handler_closes_span(
    wired_otel, server_span_factory, code, path
):
    request = _fake_request(parent_otel_span=server_span_factory(path), path=path)
    exc = ProxyException(
        message="boom",
        type="invalid_request_error",
        param="request_body",
        code=code,
    )
    response = asyncio.run(openai_exception_handler(request, exc))
    assert response.status_code == code
    assert_server_span_attrs(
        wired_otel,
        expected_status=code,
        expected_url_path=path,
        where=f"openai_exception_handler ({path} code={code})",
    )
    assert request.state.parent_otel_span is None


@pytest.mark.parametrize(
    ("handler", "exc", "status"),
    [
        (
            openai_exception_handler,
            ProxyException(message="Rejected by pre-call hook", type="bad_request_error", param=None, code=400),
            400,
        ),
        (otel_request_validation_exception_handler, RequestValidationError(errors=[]), 422),
    ],
    ids=["proxy_exception", "request_validation"],
)
def test_exception_handler_leaves_a_span_ended_by_the_failure_hook_alone(
    wired_otel: InMemorySpanExporter,
    otel_with_exporter,
    server_span_factory: Callable[[str], object],
    user_api_key_dict_factory,
    caplog: pytest.LogCaptureFixture,
    handler,
    exc: ProxyException | RequestValidationError,
    status: int,
) -> None:
    otel, _ = otel_with_exporter
    path: Final = "/chat/completions"
    span: Final = server_span_factory(path)
    request: Final = _fake_request(parent_otel_span=span, path=path)
    asyncio.run(
        otel.async_post_call_failure_hook(
            request_data={}, original_exception=exc, user_api_key_dict=user_api_key_dict_factory(span)
        )
    )
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="opentelemetry"):
        response: Final = asyncio.run(handler(request, exc))

    assert response.status_code == status
    assert [r.getMessage() for r in caplog.records if r.name.startswith("opentelemetry")] == []
    assert request.state.parent_otel_span is None
