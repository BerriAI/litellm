"""One structured access log record per HTTP request or WebSocket connection, written on the access logging facility."""

import asyncio
import functools
import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from http import HTTPStatus
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias, overload
from urllib.parse import quote

from opentelemetry import trace
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm._logging import (
    SCRUBBED_ACCESS_RECORD_LOG_EXTRA,
    disabled_access_log_paths,
    scrub_access_values,
    verbose_access_logger,
    verbose_proxy_logger,
)
from litellm.proxy.auth.network import TrustedProxyConfig, parse_trusted_proxy_ranges, resolve_client_ip
from litellm.proxy.auth.trusted_proxy_utils import get_trusted_proxy_cidrs
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.request_auth_context import RequestAuthSlot, capture_request_auth
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_CALL_ID_HEADER: Final = b"x-litellm-call-id"
_USER_AGENT_HEADER: Final = b"user-agent"
_STORED_KEY_HASH: Final = re.compile(r"[0-9a-f]{64}")
_KEY_HASH_FIELD: Final = "key_hash"
_LOGGED_SCOPE_TYPES: Final = frozenset({"http", "websocket"})
_WEBSOCKET_HANDSHAKE_METHOD: Final = "GET"
_RESPONSE_START_TYPES: Final = frozenset({"http.response.start", "websocket.http.response.start"})
_WEBSOCKET_HANDSHAKE_STATUS: Final = MappingProxyType({"websocket.accept": 101, "websocket.close": 403})
_CLIENT_CLOSED_REQUEST: Final = 499
_NO_STATE: Final[Mapping[str, object]] = MappingProxyType({})

Headers: TypeAlias = Sequence[tuple[bytes, bytes]]


class _ScopeFields(Protocol):
    @overload
    def get(self, key: Literal["type", "method", "path"], default: str, /) -> str: ...

    @overload
    def get(self, key: Literal["headers"], default: Headers, /) -> Headers: ...

    @overload
    def get(self, key: Literal["route"], default: None, /) -> object: ...

    @overload
    def get(self, key: Literal["state"], default: Mapping[str, object], /) -> Mapping[str, object]: ...


class _MessageFields(Protocol):
    @overload
    def get(self, key: Literal["type"], default: str, /) -> str: ...

    @overload
    def get(self, key: Literal["status"], default: int, /) -> int: ...

    @overload
    def get(self, key: Literal["headers"], default: Headers, /) -> Headers: ...

    @overload
    def get(self, key: Literal["more_body"], default: bool, /) -> bool: ...


def _scope_fields(scope: _ScopeFields) -> _ScopeFields:
    return scope


def _message_fields(message: _MessageFields) -> _MessageFields:
    return message


def _header(headers: Headers, name: bytes) -> str | None:
    return next((value.decode("latin-1") for key, value in headers if key.lower() == name), None)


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
        (_KEY_HASH_FIELD, stored_key_hash(auth)),
        ("user_id", auth.user_id),
        ("end_user_id", auth.end_user_id),
        ("team_id", auth.team_id),
        ("team_alias", auth.team_alias),
        ("org_id", auth.org_id),
        ("impersonated_by", auth.impersonated_by),
    )
    yield from ((name, value) for name, value in candidates if value)


def _scrubbed(values: Mapping[str, str | None]) -> Mapping[str, str]:
    present: Final = {name: value for name, value in values.items() if value is not None}
    return dict(zip(present, scrub_access_values(tuple(present.values())), strict=True))


def _otel_trace_id() -> str | None:
    span_context: Final = trace.get_current_span().get_span_context()
    return format(span_context.trace_id, "032x") if span_context.is_valid else None


def _route_template(route: object) -> str | None:
    template: Final = getattr(route, "path", None)
    return template if isinstance(template, str) else None


def unhandled_exception_status(failure: BaseException) -> int:
    if PrismaDBExceptionHandler.is_database_outage_in_chain(failure):
        return HTTPStatus.SERVICE_UNAVAILABLE.value
    return HTTPStatus.INTERNAL_SERVER_ERROR.value


def _state_call_id(scope: _ScopeFields) -> str | None:
    call_id: Final = scope.get("state", _NO_STATE).get("litellm_call_id")
    return call_id if isinstance(call_id, str) else None


def _call_id_set_during(scope: _ScopeFields, before: str | None) -> str | None:
    after: Final = _state_call_id(scope)
    return after if after != before else None


@functools.lru_cache(maxsize=8)
def _valid_trusted_proxy_cidrs(cidrs: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(network) for network in parse_trusted_proxy_ranges(cidrs))


def _status_of(
    response: "_ObservedResponse", failure: BaseException | None, escaped_status: Callable[[BaseException], int]
) -> int:
    if response.client_left_ns is not None:
        return _CLIENT_CLOSED_REQUEST
    if response.status is not None:
        return response.status
    if isinstance(failure, asyncio.CancelledError):
        return _CLIENT_CLOSED_REQUEST
    return escaped_status(failure) if failure is not None else 0


def _error_type(status: int, failure: BaseException | None) -> str | None:
    if failure is not None:
        return type(failure).__name__
    return str(status) if status >= 500 else None


class _ObservedResponse:
    __slots__ = ("call_id", "client_left_ns", "clock", "complete", "handshake_sent", "sent_ns", "status")

    def __init__(self, clock: Callable[[], int]) -> None:
        self.clock: Final = clock
        self.status: int | None = None
        self.call_id: str | None = None
        self.complete: bool = False
        self.client_left_ns: int | None = None
        self.sent_ns: int | None = None
        self.handshake_sent: bool = False

    def observe(self, message: Message) -> None:
        fields: Final = _message_fields(message)
        message_type: Final = fields.get("type", "")
        if message_type in _RESPONSE_START_TYPES:
            self.status = fields.get("status", 0)
            self.call_id = _header(fields.get("headers", ()), _CALL_ID_HEADER)
            return
        if message_type == "http.response.body":
            self.complete = not fields.get("more_body", False)
            return
        if self.status is None and message_type in _WEBSOCKET_HANDSHAKE_STATUS:
            self.status = _WEBSOCKET_HANDSHAKE_STATUS[message_type]

    def observe_sent(self, message: Message) -> None:
        if _message_fields(message).get("type", "") in _WEBSOCKET_HANDSHAKE_STATUS:
            self.handshake_sent = True
        if self.complete and self.sent_ns is None:
            self.sent_ns = self.clock()

    def observe_send_failed(self, message: Message) -> None:
        message_type: Final = _message_fields(message).get("type", "")
        handshake_undelivered: Final = message_type in _WEBSOCKET_HANDSHAKE_STATUS and not self.handshake_sent
        if self.client_left_ns is None and (message_type.startswith("http.") or handshake_undelivered):
            self.client_left_ns = self.clock()

    def observe_received(self, message: Message) -> None:
        if self.complete or self.client_left_ns is not None:
            return
        if _message_fields(message).get("type", "") == "http.disconnect":
            self.client_left_ns = self.clock()

    def ended_ns(self) -> int:
        if self.client_left_ns is not None:
            return self.client_left_ns
        if self.sent_ns is not None:
            return self.sent_ns
        return self.clock()


async def _run_app(app: ASGIApp, scope: Scope, receive: Receive, send: Send) -> BaseException | None:
    try:
        await app(scope, receive, send)
    except BaseException as exc:  # noqa: BLE001  # re-raised by the caller once the access record is written
        return exc
    return None


class AccessLogMiddleware:
    """Pure ASGI middleware that writes one INFO record per HTTP request or WebSocket connection on the access facility.

    The query string is never logged, since it can carry credentials. ``error_type`` follows the OpenTelemetry
    HTTP server convention: the class of an exception that escaped the app, else the status code of a 5xx. A client
    the proxy sees hang up before the whole response was sent is logged as 499, with the duration up to that moment.
    Otherwise the duration ends once the last of the response was sent, so background work after it is not counted.
    The request path and the caller's identity go into the message percent-encoded, so plain-text logs carry
    who called and no value can parse as JSON fields or forge another pair. A WebSocket connection is logged when it
    closes, as the GET handshake that opened it, with 101 once accepted and 403 when closed before that.
    """

    def __init__(
        self,
        app: ASGIApp,
        logger: logging.Logger = verbose_access_logger,
        trusted_proxy_cidrs: Callable[[], Sequence[str]] = get_trusted_proxy_cidrs,
        clock: Callable[[], int] = time.perf_counter_ns,
        escaped_status: Callable[[BaseException], int] = unhandled_exception_status,
    ) -> None:
        self.app: Final = app
        self.logger: Final = logger
        self.trusted_proxy_cidrs: Final = trusted_proxy_cidrs
        self.clock: Final = clock
        self.escaped_status: Final = escaped_status

    def _is_logged(self, scope: _ScopeFields) -> bool:
        if (
            scope.get("type", "") not in _LOGGED_SCOPE_TYPES
            or self.logger.disabled
            or not self.logger.isEnabledFor(logging.INFO)
        ):
            return False
        return scope.get("path", "") not in disabled_access_log_paths()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._is_logged(_scope_fields(scope)):
            await self.app(scope, receive, send)
            return

        response: Final = _ObservedResponse(self.clock)

        async def observing_receive() -> Message:
            message: Final = await receive()
            response.observe_received(message)
            return message

        async def observing_send(message: Message) -> None:
            response.observe(message)
            try:
                await send(message)
            except OSError:
                response.observe_send_failed(message)
                raise
            response.observe_sent(message)

        started_ns: Final = self.clock()
        state_call_id_before: Final = _state_call_id(_scope_fields(scope))
        auth_slot: Final = RequestAuthSlot()
        with capture_request_auth(auth_slot):
            failure: Final = await _run_app(self.app, scope, observing_receive, observing_send)
        duration_ms: Final = round((response.ended_ns() - started_ns) / 1_000_000, 3)
        escaped_call_id: Final = (
            _call_id_set_during(_scope_fields(scope), state_call_id_before) if failure is not None else None
        )

        try:
            self._write(scope, response, failure, auth_slot.auth, duration_ms, escaped_call_id)
        except Exception:  # noqa: BLE001  # the access log must never fail a request that was already served
            verbose_proxy_logger.warning("access log record failed", exc_info=True)
        if failure is not None:
            raise failure

    def _client_ip(self, scope: Scope) -> str | None:
        cidrs: Final = _valid_trusted_proxy_cidrs(tuple(self.trusted_proxy_cidrs()))
        return resolve_client_ip(
            HTTPConnection(scope), TrustedProxyConfig(use_forwarded_for=bool(cidrs), trusted_proxy_cidrs=cidrs)
        )[0]

    def _write(
        self,
        scope: Scope,
        response: _ObservedResponse,
        failure: BaseException | None,
        auth: UserAPIKeyAuth | None,
        duration_ms: float,
        escaped_call_id: str | None,
    ) -> None:
        fields: Final = _scope_fields(scope)
        status: Final = _status_of(response, failure, self.escaped_status)
        raw_caller: Final = tuple(_caller_fields(auth))
        supplied: Final = _scrubbed(
            {
                "client_ip": self._client_ip(scope),
                "method": fields.get("method", _WEBSOCKET_HANDSHAKE_METHOD),
                "path": fields.get("path", ""),
                "user_agent": _header(fields.get("headers", ()), _USER_AGENT_HEADER),
                "call_id": response.call_id or escaped_call_id,
                **{name: value for name, value in raw_caller if name != _KEY_HASH_FIELD},
            }
        )
        client_ip: Final = supplied.get("client_ip")
        method: Final = supplied["method"]
        path: Final = supplied["path"]
        caller: Final = tuple((name, supplied.get(name, value)) for name, value in raw_caller)
        record_fields: Final[Mapping[str, object]] = {
            "duration_ms": duration_ms,
            "client_ip": client_ip,
            "method": method,
            "path": path,
            "route": _route_template(fields.get("route", None)),
            "status": status,
            "user_agent": supplied.get("user_agent"),
            **dict(caller),
            "error_type": _error_type(status, failure),
            "otel_trace_id": _otel_trace_id(),
            "call_id": supplied.get("call_id"),
        }
        self.logger.info(
            '%s "%s %s" %s %sms%s',
            quote(client_ip or "-", safe=":."),
            quote(method, safe=""),
            quote(path, safe="/"),
            status,
            duration_ms,
            "".join(f" {name}={quote(value, safe='')}" for name, value in caller),
            extra={
                **{name: value for name, value in record_fields.items() if value is not None},
                **SCRUBBED_ACCESS_RECORD_LOG_EXTRA,
            },
        )
