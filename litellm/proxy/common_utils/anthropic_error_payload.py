"""Auth, budget and model-access failures are raised by ``user_api_key_auth`` before the Messages
handler runs, so the central handlers pick the Anthropic envelope from the request route."""

import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.types import Scope

from litellm.anthropic_interface.exceptions import (
    ANTHROPIC_ERROR_TYPE_MAP,
    AnthropicErrorDetail,
    AnthropicErrorResponse,
    AnthropicErrorType,
    AnthropicExceptionMapping,
)
from litellm.constants import GITHUB_COPILOT_NOT_CONNECTED_ERROR_TYPE
from litellm.litellm_core_utils.core_helpers import http_response_status
from litellm.proxy._types import ModelAccessDeniedProxyException, ProxyException
from litellm.proxy.auth.auth_utils import get_request_route, is_google_native_model_route
from litellm.proxy.common_utils.error_body_call_id import error_body_call_id
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    openai_error_type_for_status,
    sendable_headers,
)
from litellm.proxy.common_utils.validation_error_body import ValidationErrorDetail

ANTHROPIC_MESSAGES_ROUTES: Final[frozenset[str]] = frozenset(
    {
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/claude_code_gateway/v1/messages",
        "/claude_code_gateway/v1/messages/count_tokens",
    }
)
ANTHROPIC_PASS_THROUGH_PREFIX: Final = "/anthropic/"
ANTHROPIC_SKILLS_ROUTE: Final = "/v1/skills"
ANTHROPIC_MODEL_ROUTES: Final = frozenset({"/v1/models", "/models", "/claude_code_gateway/v1/models"})
LITELLM_SKILL_ARCHIVE_ROUTE: Final = re.compile(r"/v1/skills/[^/]+/archive")
PROXY_ERROR_TYPE_BY_STATUS: Final[Mapping[int, AnthropicErrorType]] = MappingProxyType(
    {**ANTHROPIC_ERROR_TYPE_MAP, 402: "billing_error", 409: "conflict_error", 504: "timeout_error"}
)


def proxy_error_type(status_code: int) -> AnthropicErrorType:
    named: Final = PROXY_ERROR_TYPE_BY_STATUS.get(status_code)
    if named is not None:
        return named
    if status_code == status.HTTP_408_REQUEST_TIMEOUT or not 400 <= status_code < 500:
        return "api_error"
    return "invalid_request_error"


def _is_at_or_under(route: str, root: str) -> bool:
    return route == root or route.startswith(f"{root}/")


def _is_litellm_skill_archive(route: str) -> bool:
    return LITELLM_SKILL_ARCHIVE_ROUTE.fullmatch(route) is not None


def _is_messages_or_model_list_route(route: str) -> bool:
    return (
        route in ANTHROPIC_MESSAGES_ROUTES
        or route.startswith(ANTHROPIC_PASS_THROUGH_PREFIX)
        or route in ANTHROPIC_MODEL_ROUTES
    )


def keeps_raised_http_status(request: Request) -> bool:
    return not _is_messages_or_model_list_route(get_request_route(request))


def uses_anthropic_error_envelope(request: Request) -> bool:
    route: Final = get_request_route(request)
    if route in ANTHROPIC_MESSAGES_ROUTES or route.startswith(ANTHROPIC_PASS_THROUGH_PREFIX):
        return True
    if "anthropic-version" not in request.headers or is_google_native_model_route(route):
        return False
    if _is_at_or_under(route, ANTHROPIC_SKILLS_ROUTE):
        return not _is_litellm_skill_archive(route)
    return any(_is_at_or_under(route, root) for root in ANTHROPIC_MODEL_ROUTES)


def route_error_content(
    scope: Scope, anthropic_type: AnthropicErrorType, message: str, openai_content: Mapping[str, object]
) -> Mapping[str, object]:
    request: Final = Request(scope)
    if not uses_anthropic_error_envelope(request):
        return openai_content
    content: Final[AnthropicErrorResponse] = {"type": "error", "error": {"type": anthropic_type, "message": message}}
    request_id: Final = request.headers.get("x-request-id")
    return content if request_id is None else {**content, "request_id": request_id}


def anthropic_error_status_code(exc: ProxyException, *, model_denial_as_not_found: bool) -> int:
    if isinstance(exc, ModelAccessDeniedProxyException) and model_denial_as_not_found:
        return status.HTTP_404_NOT_FOUND
    return http_response_status(exc.code) or status.HTTP_500_INTERNAL_SERVER_ERROR


def _with_provider_specific_fields(exc: ProxyException, detail: AnthropicErrorDetail) -> AnthropicErrorDetail:
    if not exc.provider_specific_fields:
        return detail
    with_fields: Final[AnthropicErrorDetail] = {**detail, "provider_specific_fields": exc.provider_specific_fields}
    return with_fields


def _with_litellm_error_type(
    exc: ProxyException, status_code: int, detail: AnthropicErrorDetail
) -> AnthropicErrorDetail:
    if not exc.type or exc.type in (detail["type"], openai_error_type_for_status(status_code)):
        return detail
    with_type: Final[AnthropicErrorDetail] = {**detail, "litellm_error_type": exc.type}
    return with_type


def _with_call_id(detail: AnthropicErrorDetail, call_id: str | None) -> AnthropicErrorDetail:
    if call_id is None:
        return detail
    with_call_id: Final[AnthropicErrorDetail] = {**detail, "litellm_call_id": call_id}
    return with_call_id


def _anthropic_content(
    exc: ProxyException,
    status_code: int,
    request_id: str | None,
    general_settings: Mapping[str, object],
    error_type: AnthropicErrorType | None,
) -> AnthropicErrorResponse:
    envelope: Final = AnthropicExceptionMapping.transform_to_anthropic_error(
        status_code=status_code,
        raw_message=exc.message,
        request_id=request_id,
        error_type=error_type,
    )
    body_call_id: Final = error_body_call_id(general_settings, exc.headers.get(LITELLM_CALL_ID_HEADER))
    content: Final[AnthropicErrorResponse] = {
        **envelope,
        "error": _with_call_id(_with_provider_specific_fields(exc, envelope["error"]), body_call_id),
    }
    return content


def _content_with_litellm_error_type(
    exc: ProxyException, status_code: int, content: AnthropicErrorResponse
) -> AnthropicErrorResponse:
    with_type: Final[AnthropicErrorResponse] = {
        **content,
        "error": _with_litellm_error_type(exc, status_code, content["error"]),
    }
    return with_type


def anthropic_handler_error_content(
    exc: ProxyException,
    status_code: int,
    request_id: str | None,
    general_settings: Mapping[str, object],
) -> AnthropicErrorResponse:
    content: Final = _anthropic_content(exc, status_code, request_id, general_settings, None)
    if not isinstance(exc, ModelAccessDeniedProxyException) and exc.type != GITHUB_COPILOT_NOT_CONNECTED_ERROR_TYPE:
        return content
    return _content_with_litellm_error_type(exc, status_code, content)


def anthropic_error_content(
    exc: ProxyException,
    status_code: int,
    request_id: str | None,
    general_settings: Mapping[str, object],
) -> AnthropicErrorResponse:
    content: Final = _anthropic_content(exc, status_code, request_id, general_settings, proxy_error_type(status_code))
    return _content_with_litellm_error_type(exc, status_code, content)


def _anthropic_json_response(
    exc: ProxyException,
    request: Request,
    build_content: Callable[[ProxyException, int, str | None, Mapping[str, object]], AnthropicErrorResponse],
    *,
    model_denial_as_not_found: bool,
) -> JSONResponse:
    from litellm.proxy.proxy_server import (
        _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; a JSONResponse returned instead of a raised error must stamp the OTel server span like the global ProxyException handler does
        general_settings_view,
    )

    status_code: Final = anthropic_error_status_code(exc, model_denial_as_not_found=model_denial_as_not_found)
    _close_dangling_otel_server_span(request, status_code, exc=exc)
    content: Final = build_content(exc, status_code, request.headers.get("x-request-id"), general_settings_view())
    return JSONResponse(status_code=status_code, content=content, headers=sendable_headers(exc.headers))


def anthropic_error_json_response(exc: ProxyException, request: Request) -> JSONResponse:
    return _anthropic_json_response(
        exc,
        request,
        anthropic_error_content,
        model_denial_as_not_found=_is_messages_or_model_list_route(get_request_route(request)),
    )


def anthropic_handler_error_json_response(exc: ProxyException, request: Request) -> JSONResponse:
    return _anthropic_json_response(exc, request, anthropic_handler_error_content, model_denial_as_not_found=True)


def anthropic_validation_error_response(request: Request, errors: Sequence[ValidationErrorDetail]) -> JSONResponse:
    message: Final = "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in errors)
    content: Final = AnthropicExceptionMapping.transform_to_anthropic_error(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        raw_message=message or "The request is invalid.",
        request_id=request.headers.get("x-request-id"),
        error_type="invalid_request_error",
    )
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=content)


def anthropic_internal_server_error_response(request: Request) -> JSONResponse:
    content: Final = AnthropicExceptionMapping.transform_to_anthropic_error(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        raw_message="Internal server error",
        request_id=request.headers.get("x-request-id"),
    )
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=content)
