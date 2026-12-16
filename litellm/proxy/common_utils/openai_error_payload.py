"""Shapes the ``error`` object the proxy answers with so it matches OpenAI's contract:
``type`` is a required string and ``param`` is nullable, neither of which the literal
string ``"None"`` satisfies."""

import json
import re
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

from fastapi import HTTPException, status
from pydantic import TypeAdapter

from litellm._logging import (
    redact_internal_details_from_client_fields,
    redact_internal_details_from_client_message,
)
from litellm.constants import (
    CREDENTIAL_HEADER_NAMES,
    PROVIDER_ERROR_BODY_ATTRIBUTE,
    STRINGIFIED_NONE,
    UNSAFE_PROXY_RESPONSE_HEADERS,
)
from litellm.litellm_core_utils.core_helpers import error_status_code, http_error_status
from litellm.llms.openai.common_utils import CreatedResource, create_may_already_exist
from litellm.proxy._types import ProxyErrorTypes, ProxyException, proxy_exception_status_code
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, exception_chain
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_has_admin_view

LITELLM_CALL_ID_HEADER: Final = "x-litellm-call-id"
SHOULD_RETRY_HEADER: Final = "x-should-retry"
_SERVER_IS_OVERLOADED_CODE: Final = "server_is_overloaded"

_OPENAI_ERROR_TYPE_BY_STATUS: Final[Mapping[int, str]] = MappingProxyType(
    {
        status.HTTP_401_UNAUTHORIZED: "authentication_error",
        status.HTTP_403_FORBIDDEN: "permission_error",
        status.HTTP_429_TOO_MANY_REQUESTS: "rate_limit_error",
    }
)

_AUTH_FAILURE_STATUS_CODES: Final = frozenset({status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN})

_ERROR_BODY: Final = TypeAdapter(dict[str, object])

_NO_PROVIDER_SPECIFIC_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})

_OPENAI_ERROR_TYPE_SHAPE: Final = re.compile(r"[a-z][a-z0-9_]*")

_HTTP_FIELD_NAME: Final = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")

_HTTP_FIELD_VALUE: Final = re.compile(r"[\t\x20-\x7e\x80-\xff]*")

_UNRELAYABLE_HEADER_NAMES: Final = UNSAFE_PROXY_RESPONSE_HEADERS | CREDENTIAL_HEADER_NAMES

_OPENAI_ERROR_OBJECT_FIELDS: Final = frozenset(
    {"object", "message", "type", "param", "code", "provider_specific_fields"}
)

_FAILOVER_SQLSTATES: Final = frozenset({"25006", "57P01", "57P02", "57P03"})

_FAILOVER_REFUSALS: Final = (
    "is not currently accepting connections",
    "the database system is starting up",
    "the database system is shutting down",
    "the database system is in recovery mode",
    "the database system is not yet accepting connections",
    "terminating connection due to administrator command",
)


class OverloadedProxyException(ProxyException):
    def __init__(
        self,
        message: str,
        headers: dict[str, str] | None,  # mutable-ok: matches ProxyException's constructor
        provider_specific_fields: dict[str, object] | None,  # mutable-ok: matches ProxyException's constructor
    ) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # ProxyException omits generic arguments
            message=message,
            type="service_unavailable_error",
            param=None,
            code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers=None if headers is None else dict(headers),
            provider_specific_fields=provider_specific_fields,
        )

    def to_dict(self) -> dict[str, object]:  # mutable-ok: matches ProxyException.to_dict
        return {
            **_ERROR_BODY.validate_python(
                super().to_dict()  # pyright: ignore[reportUnknownMemberType]  # ProxyException omits generic arguments
            ),
            "code": _SERVER_IS_OVERLOADED_CODE,
        }


def attribute_of(value: object, name: str, default: object = None) -> object:
    return getattr(value, name, default)


def openai_error_type(exc: object, status_code: int) -> str:
    """OpenAI types ``error.type`` as a required snake_case string, so an exception carrying none,
    or a backend's own class name such as vLLM's ``BadRequestError``, falls back to the type its
    status code stands for."""
    carried: Final = _relayable_text(attribute_of(exc, "type"))
    if is_error_kind(carried):
        return carried
    return openai_error_type_for_status(status_code)


def is_error_kind(text: str) -> bool:
    return _OPENAI_ERROR_TYPE_SHAPE.fullmatch(text) is not None


def openai_error_type_for_status(status_code: int) -> str:
    mapped: Final = _OPENAI_ERROR_TYPE_BY_STATUS.get(status_code)
    if mapped is not None:
        return mapped
    if status_code < status.HTTP_500_INTERNAL_SERVER_ERROR:
        return "invalid_request_error"
    return "internal_server_error"


def openai_error_param(exc: object) -> str | None:
    """OpenAI types ``error.param`` as nullable, so an exception carrying none
    serializes as JSON ``null``."""
    return _relayable_text(attribute_of(exc, "param")) or None


def detail_error_param(detail: object) -> str | None:
    match detail:
        case {"param": str() as param}:
            return _relayable_text(param) or None
        case _:
            return None


def _relayable_text(carried: object) -> str:
    if not isinstance(carried, str) or carried == STRINGIFIED_NONE:
        return ""
    return redact_internal_details_from_client_message(carried).strip()


def relayed_provider_specific_fields(
    exc: object,
) -> dict[str, object] | None:  # mutable-ok: ProxyException.provider_specific_fields is a dict
    carried: Final = attribute_of(exc, "provider_specific_fields")
    relayed: Final = {
        **_error_body_provider_specific_fields(exc),
        **(_ERROR_BODY.validate_python(carried) if isinstance(carried, dict) else {}),
    }
    return redacted_provider_specific_fields(relayed) if relayed else None


def redacted_provider_specific_fields(
    carried: object,
) -> dict[str, object] | None:  # mutable-ok: ProxyException.provider_specific_fields is a dict
    if not isinstance(carried, dict):
        return None
    redacted: Final = _ERROR_BODY.validate_python(
        redact_internal_details_from_client_fields(_ERROR_BODY.validate_python(carried))
    )
    return redacted if _is_json_compliant(redacted) else None


def _error_body_provider_specific_fields(exc: object) -> Mapping[str, object]:
    body: Final = attribute_of(exc, "body")
    carried: Final = body if isinstance(body, dict) else attribute_of(exc, PROVIDER_ERROR_BODY_ATTRIBUTE)
    if not isinstance(carried, dict):
        return _NO_PROVIDER_SPECIFIC_FIELDS
    error_object: Final = _ERROR_BODY.validate_python(carried)
    declared: Final = error_object.get("provider_specific_fields")
    if isinstance(declared, dict):
        return _ERROR_BODY.validate_python(declared)
    return _openai_error_object_extras(error_object)


def _is_json_compliant(fields: Mapping[str, object]) -> bool:
    try:
        _ = json.dumps(fields, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _openai_error_object_extras(error_object: Mapping[str, object]) -> Mapping[str, object]:
    relayable: Final = error_object.keys() if isinstance(error_object.get("message"), str) else {"code"}
    return MappingProxyType(
        {key: value for key, value in error_object.items() if key in relayable and _is_provider_specific(key, value)}
    )


def _is_provider_specific(key: str, value: object) -> bool:
    if key == "code":
        return value not in (None, "") and http_error_status(value) is None
    return key not in _OPENAI_ERROR_OBJECT_FIELDS


def proxy_exception_for(exc: Exception, default_status_code: int) -> ProxyException:
    match exc:
        case ProxyException():
            return exc
        case _ if _is_database_outage(exc):
            return ProxyException(
                message=PrismaDBExceptionHandler.database_unavailable_message(exc),
                type=ProxyErrorTypes.no_db_connection.value,
                param=None,
                code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        case HTTPException(status_code=status_code, detail=detail):
            return openai_shaped_proxy_exception(exc, str(detail), status_code)
        case _:
            return openai_shaped_proxy_exception(
                exc, str(exc) or type(exc).__name__, error_status_code(exc, default_status_code)
            )


def _is_database_outage(exc: Exception) -> bool:
    return any(map(_is_database_outage_link, exception_chain(exc)))


def _is_database_outage_link(exc: BaseException) -> bool:
    match exc:
        case DBLookupDeadlineExceeded():
            return True
        case Exception() if _prisma_is_loaded():
            return _is_prisma_outage(exc)
        case _:
            return False


def _prisma_is_loaded() -> bool:
    return sys.modules.get("prisma") is not None


def _is_prisma_outage(exc: Exception) -> bool:
    if PrismaDBExceptionHandler.is_prisma_engine_internal_error(exc):
        return True
    if type(exc).__module__.partition(".")[0] != "prisma":
        return False
    return PrismaDBExceptionHandler.is_database_service_unavailable_error(exc) or _is_failover_refusal(exc)


def _is_failover_refusal(exc: Exception) -> bool:
    if PrismaDBExceptionHandler.is_read_only_transaction_error(exc):
        return True
    if PrismaDBExceptionHandler.postgres_sqlstate(exc) in _FAILOVER_SQLSTATES:
        return True
    message: Final = str(exc).lower()
    return any(refusal in message for refusal in _FAILOVER_REFUSALS)


def answered_status_code(message: str, status_code: int) -> int:
    return int(proxy_exception_status_code(message, str(status_code)))


def route_failure_proxy_exception(
    exc: Exception,
    message: str,
    default_status_code: int,
    headers: dict[str, str] | None = None,  # mutable-ok: ProxyException.headers
    openai_code: str | None = None,
) -> ProxyException:
    raised_status: Final = error_status_code(exc, default_status_code)
    answered_status: Final = answered_status_code(message, raised_status)
    return ProxyException(
        message=message,
        type=_route_failure_error_type(exc, raised_status, answered_status),
        param=openai_error_param(exc),
        headers=under_caller_headers(relayable_raised_headers(exc), headers or {}),
        openai_code=openai_code,
        code=answered_status,
        provider_specific_fields=relayed_provider_specific_fields(exc),
    )


def _route_failure_error_type(exc: Exception, raised_status: int, answered_status: int) -> str:
    if answered_status != raised_status and answered_status in _AUTH_FAILURE_STATUS_CODES:
        return ProxyErrorTypes.auth_error.value
    return openai_error_type(exc, answered_status)


def openai_shaped_proxy_exception(
    exc: Exception, message: str, status_code: int, caller_headers: Mapping[str, str] | None = None
) -> ProxyException:
    answered_status: Final = answered_status_code(message, status_code)
    return _proxy_exception(
        exc, message, answered_status, _catch_all_error_type(exc, answered_status), caller_headers or {}
    )


def status_typed_proxy_exception(exc: HTTPException) -> ProxyException:
    message: Final = str(exc.detail)
    answered_status: Final = answered_status_code(message, exc.status_code)
    return _proxy_exception(exc, message, answered_status, openai_error_type(exc, answered_status), {})


def _proxy_exception(
    exc: Exception, message: str, answered_status: int, error_type: str, caller_headers: Mapping[str, str]
) -> ProxyException:
    return ProxyException(
        message=message,
        type=error_type,
        param=openai_error_param(exc),
        code=answered_status,
        headers=under_caller_headers(relayable_raised_headers(exc), caller_headers),
    )


class ProxyHeadersHTTPException(HTTPException):
    pass


def relayable_raised_headers(exc: Exception) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    if not isinstance(exc, HTTPException) or not exc.headers:
        return {}
    return relayable_headers(exc.headers)


def relayable_headers(headers: Mapping[str, object]) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    return {
        name: value
        for name, value in sendable_headers(headers).items()
        if name.lower() not in _UNRELAYABLE_HEADER_NAMES
    }


def under_caller_headers(
    raised: Mapping[str, str], caller: Mapping[str, str]
) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    caller_names: Final = frozenset(name.lower() for name in caller)
    return {**{name: value for name, value in raised.items() if name.lower() not in caller_names}, **caller}


def sendable_headers(headers: Mapping[str, object]) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    stringified: Final = ((name, str(value).strip(" \t")) for name, value in headers.items())
    return {name: value for name, value in stringified if _is_sendable_header(name, value)}


def _is_sendable_header(name: str, value: str) -> bool:
    return _HTTP_FIELD_NAME.fullmatch(name) is not None and _HTTP_FIELD_VALUE.fullmatch(value) is not None


def _catch_all_error_type(exc: Exception, status_code: int) -> str:
    if _rejects_the_caller(exc, status_code):
        return ProxyErrorTypes.auth_error.value
    return openai_error_type(exc, status_code)


def _rejects_the_caller(exc: Exception, status_code: int) -> bool:
    raised_as_http_answer: Final = isinstance(exc, HTTPException)
    status_from_upstream: Final = error_status_code(exc, 0) == status_code
    return status_code in _AUTH_FAILURE_STATUS_CODES and (raised_as_http_answer or not status_from_upstream)


def litellm_call_id_headers(litellm_call_id: str | None) -> dict[str, str] | None:  # mutable-ok: ProxyException.headers
    if litellm_call_id is None:
        return None
    return {LITELLM_CALL_ID_HEADER: litellm_call_id}


def failed_call_headers(
    litellm_call_id: str | None, response_cost: float
) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    cost_headers: Final = {"x-litellm-response-cost": str(response_cost)} if response_cost > 0 else {}
    return {**(litellm_call_id_headers(litellm_call_id) or {}), **cost_headers}


def with_litellm_call_id(exc: ProxyException, litellm_call_id: str | None) -> ProxyException:
    """The same error object, answering with ``x-litellm-call-id`` when it was raised without one."""
    if litellm_call_id is not None:
        exc.headers.setdefault(LITELLM_CALL_ID_HEADER, litellm_call_id)
    return exc


_CREATE_MAY_EXIST_NOTICES: Final[Mapping[CreatedResource, str]] = MappingProxyType(
    {
        "file": "The provider may already have created this file, so check your newest files before you send it again",
        "batch": "The provider may already have created this batch, so check your newest batches before you send it again",
        "video": (
            "The provider may already have created this video, so check with the provider before you send it again"
        ),
        "character": (
            "The provider may already have created this character, so check with the provider before you send it again"
        ),
        "container": (
            "The provider may already have created this container, "
            "so check your newest containers before you send it again"
        ),
    }
)

_UNLISTED_CREATE_NOTICES: Final[Mapping[tuple[Literal["file", "batch"], Literal["user", "admin"]], str]] = (
    MappingProxyType(
        {
            ("file", "user"): (
                "The provider may already have created this file, but LiteLLM has no record of it, "
                "so it will not show in your file list. Send it again to get a file id you can use"
            ),
            ("batch", "user"): (
                "The provider may already have created this batch, but LiteLLM has no record of it, "
                "so it will not show in your batch list and you cannot cancel it here. "
                "Ask your LiteLLM admin to look for it at the provider before you send it again, "
                "since a second send may run it twice"
            ),
            ("file", "admin"): (
                "The provider may already have created this file, but LiteLLM has no record of it, "
                "so your file list here may not show it. Check the provider's own file list before you send it again"
            ),
            ("batch", "admin"): (
                "The provider may already have created this batch, but LiteLLM has no record of it, "
                "so it will not show in your batch list. Look for it at the provider before you send it again, "
                "since a second send may run it twice"
            ),
        }
    )
)


def _unlisted_reader(
    managed_files_hook: object | None, user_api_key_dict: UserAPIKeyAuth
) -> Literal["user", "admin"] | None:
    if managed_files_hook is None:
        return None
    if user_api_key_has_admin_view(user_api_key_dict):
        return "admin"
    return "user"


def with_notice_when_the_create_may_exist(
    exc: ProxyException, error: BaseException, created: CreatedResource
) -> ProxyException:
    return _with_create_notice(exc, error, _CREATE_MAY_EXIST_NOTICES[created])


def with_notice_when_the_file_or_batch_create_may_exist(
    exc: ProxyException,
    error: BaseException,
    created: Literal["file", "batch"],
    managed_files_hook: object | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> ProxyException:
    reader: Final = _unlisted_reader(managed_files_hook, user_api_key_dict)
    notice: Final = (
        _CREATE_MAY_EXIST_NOTICES[created] if reader is None else _UNLISTED_CREATE_NOTICES[(created, reader)]
    )
    return _with_create_notice(exc, error, notice)


def _with_create_notice(exc: ProxyException, error: BaseException, notice: str) -> ProxyException:
    if not create_may_already_exist(error):
        return exc
    return ProxyException(
        message=f"{exc.message}\n\n{notice}",
        type=exc.type,
        param=exc.param,
        code=exc.code,
        headers={**exc.headers, SHOULD_RETRY_HEADER: "false"},
        openai_code=None if exc.openai_code is None else str(exc.openai_code),
        provider_specific_fields=exc.provider_specific_fields,  # pyright: ignore[reportUnknownMemberType]  # ProxyException omits generic arguments
    )


def headers_with_litellm_call_id(headers: Mapping[str, str] | None, litellm_call_id: str) -> Mapping[str, str]:
    """``headers`` plus ``x-litellm-call-id``, keeping the value they already carry under that name."""
    if headers is None:
        return MappingProxyType({LITELLM_CALL_ID_HEADER: litellm_call_id})
    return MappingProxyType({LITELLM_CALL_ID_HEADER: litellm_call_id, **headers})
