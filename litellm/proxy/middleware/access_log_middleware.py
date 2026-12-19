"""One structured access log record per HTTP request, written on the access logging facility."""

import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Final, Literal, Protocol, TypeAlias, overload
from urllib.parse import quote

from opentelemetry import trace
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm._logging import disabled_access_log_paths, verbose_access_logger, verbose_proxy_logger
from litellm.proxy.auth.network import TrustedProxyConfig, resolve_client_ip
from litellm.proxy.auth.trusted_proxy_utils import get_trusted_proxy_cidrs
from litellm.proxy.request_auth_context import REQUEST_AUTH
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

EXCLUDED_PATH_PREFIXES: Final = (
    "/health",
    "/metrics",
    "/litellm-asset-prefix",
    "/_next",
    "/ui",
    "/swagger",
    "/scalar",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/favicon.ico",
    "/get_favicon",
    "/.well-known",
)

_CALL_ID_HEADER: Final = b"x-litellm-call-id"
_USER_AGENT_HEADER: Final = b"user-agent"
_STORED_KEY_HASH: Final = re.compile(r"[0-9a-f]{64}")

Headers: TypeAlias = Sequence[tuple[bytes, bytes]]


class _ScopeFields(Protocol):
    @overload
    def get(self, key: Literal["type", "method", "path", "root_path"], default: str, /) -> str: ...

    @overload
    def get(self, key: Literal["headers"], default: Headers, /) -> Headers: ...

    @overload
    def get(self, key: Literal["route"], default: None, /) -> object: ...


class _MessageFields(Protocol):
    @overload
    def get(self, key: Literal["type"], default: str, /) -> str: ...

    @overload
    def get(self, key: Literal["status"], default: int, /) -> int: ...

    @overload
    def get(self, key: Literal["headers"], default: Headers, /) -> Headers: ...


def _scope_fields(scope: _ScopeFields) -> _ScopeFields:
    return scope


def _message_fields(message: _MessageFields) -> _MessageFields:
    return message


def _header(headers: Headers, name: bytes) -> str | None:
    return next((value.decode("latin-1") for key, value in headers if key.lower() == name), None)


def _relative_path(path: str, root_path: str) -> str:
    return path[len(root_path) :] if root_path and path.startswith(root_path) else path


def is_excluded_path(path: str, root_path: str = "") -> bool:
    """Health probes, metrics scrapes, the admin UI's static assets, and docs pages are never access-logged,
    nor are the paths listed in LITELLM_DISABLE_ACCESS_LOG_PATHS."""
    relative: Final = _relative_path(path, root_path)
    is_default_excluded: Final = any(
        relative == prefix or relative.startswith(f"{prefix}/") for prefix in EXCLUDED_PATH_PREFIXES
    )
    return is_default_excluded or path in disabled_access_log_paths()


def stored_key_hash(auth: UserAPIKeyAuth) -> str | None:
    """Only a virtual key the proxy verified carries its stored hash as ``token``. Any other token, a custom auth
    credential say, can be the raw secret whatever its shape, so it is never logged."""
    token: Final = auth.token
    if not auth.via_virtual_key or token is None or _STORED_KEY_HASH.fullmatch(token) is None:
        return None
    return token


def _caller_fields(auth: UserAPIKeyAuth | None) -> Iterator[tuple[str, str]]:
    if auth is None:
        return
    candidates: Final = (
        ("key_alias", auth.key_alias),
        ("key_hash", stored_key_hash(auth)),
        ("user_id", auth.user_id),
        ("end_user_id", auth.end_user_id),
        ("team_id", auth.team_id),
        ("team_alias", auth.team_alias),
        ("org_id", auth.org_id),
    )
    yield from ((name, value) for name, value in candidates if value)


def _otel_trace_id() -> str | None:
    span_context: Final = trace.get_current_span().get_span_context()
    return format(span_context.trace_id, "032x") if span_context.is_valid else None


def _route_template(route: object) -> str | None:
    template: Final = getattr(route, "path", None)
    return template if isinstance(template, str) else None


def _status_of(response: "_ObservedResponse", failure: BaseException | None) -> int:
    if response.status is not None:
        return response.status
    return 500 if failure is not None else 0


def _error_type(status: int, failure: BaseException | None) -> str | None:
    if failure is not None:
        return type(failure).__name__
    return str(status) if status >= 500 else None


class _ObservedResponse:
    __slots__ = ("call_id", "status")

    def __init__(self) -> None:
        self.status: int | None = None
        self.call_id: str | None = None

    def observe(self, message: Message) -> None:
        fields: Final = _message_fields(message)
        if fields.get("type", "") != "http.response.start":
            return
        self.status = fields.get("status", 0)
        self.call_id = _header(fields.get("headers", ()), _CALL_ID_HEADER)


async def _run_app(app: ASGIApp, scope: Scope, receive: Receive, send: Send) -> BaseException | None:
    try:
        await app(scope, receive, send)
    except BaseException as exc:  # noqa: BLE001  # re-raised by the caller once the access record is written
        return exc
    return None


class AccessLogMiddleware:
    """Pure ASGI middleware that writes one INFO record per HTTP request on the access facility.

    The query string is never logged, since it can carry credentials. ``error_type`` follows the OpenTelemetry
    HTTP server convention: the class of an exception that escaped the app, else the status code of a 5xx.
    The request path goes into the message percent-encoded, so it can never parse as JSON fields.
    """

    def __init__(
        self,
        app: ASGIApp,
        logger: logging.Logger = verbose_access_logger,
        trusted_proxy_cidrs: Callable[[], Sequence[str]] = get_trusted_proxy_cidrs,
    ) -> None:
        self.app: Final = app
        self.logger: Final = logger
        self.trusted_proxy_cidrs: Final = trusted_proxy_cidrs

    def _is_logged(self, scope: _ScopeFields) -> bool:
        if scope.get("type", "") != "http" or self.logger.disabled or not self.logger.isEnabledFor(logging.INFO):
            return False
        return not is_excluded_path(scope.get("path", ""), scope.get("root_path", ""))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._is_logged(_scope_fields(scope)):
            await self.app(scope, receive, send)
            return

        response: Final = _ObservedResponse()

        async def observing_send(message: Message) -> None:
            response.observe(message)
            await send(message)

        started_ns: Final = time.perf_counter_ns()
        auth_token: Final = REQUEST_AUTH.set(None)
        failure: Final = await _run_app(self.app, scope, receive, observing_send)
        auth: Final = REQUEST_AUTH.get()
        REQUEST_AUTH.reset(auth_token)
        duration_ms: Final = round((time.perf_counter_ns() - started_ns) / 1_000_000, 3)

        try:
            self._write(scope, response, failure, auth, duration_ms)
        except Exception:  # noqa: BLE001  # the access log must never fail a request that was already served
            verbose_proxy_logger.warning("access log record failed", exc_info=True)
        if failure is not None:
            raise failure

    def _client_ip(self, scope: Scope) -> str | None:
        cidrs: Final = self.trusted_proxy_cidrs()
        return resolve_client_ip(
            Request(scope), TrustedProxyConfig(use_forwarded_for=bool(cidrs), trusted_proxy_cidrs=cidrs)
        )[0]

    def _write(
        self,
        scope: Scope,
        response: _ObservedResponse,
        failure: BaseException | None,
        auth: UserAPIKeyAuth | None,
        duration_ms: float,
    ) -> None:
        fields: Final = _scope_fields(scope)
        method: Final = fields.get("method", "")
        path: Final = fields.get("path", "")
        status: Final = _status_of(response, failure)
        client_ip: Final = self._client_ip(scope)
        record_fields: Final[Mapping[str, object]] = {
            "duration_ms": duration_ms,
            "client_ip": client_ip,
            "method": method,
            "path": path,
            "route": _route_template(fields.get("route", None)),
            "status": status,
            "user_agent": _header(fields.get("headers", ()), _USER_AGENT_HEADER),
            **dict(_caller_fields(auth)),
            "error_type": _error_type(status, failure),
            "otel_trace_id": _otel_trace_id(),
            "call_id": response.call_id,
        }
        self.logger.info(
            '%s "%s %s" %s %sms',
            client_ip or "-",
            quote(method, safe=""),
            quote(path, safe="/"),
            status,
            duration_ms,
            extra={name: value for name, value in record_fields.items() if value is not None},
        )
