"""Per-server outcomes for the aggregate MCP tools/list fan-out.

The aggregate listing deliberately keeps serving the healthy subset when one server fails, but a
failed server must contribute a classified outcome instead of silently shrinking the list: an empty
contribution with no signal makes a broken upstream indistinguishable from a healthy server with no
tools. Outcomes carry machine fields and controlled diagnostics so nothing from an upstream body
crosses the trust boundary; classification is total, so any exception out of a server fetch
becomes an outcome, never a second failure.
"""

from __future__ import annotations

import email.utils
import random
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Final, Literal, NamedTuple, NoReturn, TypeAlias, TypeVar
from urllib.request import parse_http_list, parse_keqv_list

import anyio
import httpx
import httpx2
from fastapi import HTTPException
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED
from mcp.types import Tool as MCPTool
from pydantic import ConfigDict, PositiveInt, TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_logger
from litellm.constants import (
    MCP_UPSTREAM_RATE_LIMIT_BASE_DELAY_SECONDS,
    MCP_UPSTREAM_RATE_LIMIT_MAX_DELAY_SECONDS,
    MCP_UPSTREAM_RATE_LIMIT_MAX_RETRIES,
)
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.mcp_server.exceptions import (
    MCPServerListError,
    MCPUpstreamAuthError,
)
from litellm.proxy.mcp_server.faults.traversal import iter_exception_tree
from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import PER_USER_OAUTH_RECOVERY_EXTENSION
from litellm.proxy.mcp_server.outbound_credentials.types import CredError
from litellm.types.llms.base import LiteLLMBaseModel

ListFaultCategory: TypeAlias = Literal[
    "auth_required",
    "forbidden",
    "rate_limited",
    "timeout",
    "unreachable",
    "upstream_error",
    "internal",
]


class ServerListOk(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    tag: Literal["ok"] = "ok"
    tool_count: int


class ServerListFault(LiteLLMBaseModel):
    """Why a server contributed nothing to a listing: the caller must authenticate upstream
    (``auth_required``/``forbidden``), the upstream did not answer (``timeout``/``unreachable``),
    the upstream answered outside its contract (``upstream_error``), or the gateway itself failed
    (``internal``). ``status_code`` is the upstream HTTP status when one exists."""

    model_config = ConfigDict(frozen=True)
    tag: ListFaultCategory
    status_code: int | None = None
    sse_event_limit_bytes: PositiveInt | None = None

    @property
    def public_message(self) -> str | None:
        if self.sse_event_limit_bytes is None:
            return None
        return (
            f"Upstream MCP SSE event exceeded the {self.sse_event_limit_bytes} byte per-event limit. "
            "Paginate tools/list responses so each event stays below the limit."
        )


ServerOutcome: TypeAlias = ServerListOk | ServerListFault

SERVER_OUTCOMES_META_KEY: Final = "litellm.ai/server_outcomes"
"""The tools/list result ``_meta`` key carrying per-server outcomes. Prefixed with the litellm.ai
domain per the MCP spec's ``_meta`` key format so it cannot collide with spec-reserved names."""


class AggregateToolListing(NamedTuple):
    tools: list[MCPTool]
    outcomes: dict[str, ServerOutcome]
    next_cursor: str | None = None
    ttl_ms: int = 0


def _iter_upstream_responses(exc: BaseException) -> Iterator[httpx.Response | httpx2.Response]:
    """Yield every upstream ``httpx``/``httpx2`` ``Response`` in the exception tree, in the shared traversal's deliberate
    order (explicit causes first, ExceptionGroup members in raise order, the incidental
    ``__context__`` chain last), so a response raised while handling the real failure can never
    shadow one on the explicit causal chain. Consumers apply their own predicate over the stream:
    selecting the first response and THEN testing it would miss a causal auth response sitting
    behind an unrelated earlier one."""
    for current in iter_exception_tree(exc):
        response = getattr(current, "response", None)
        if isinstance(response, (httpx.Response, httpx2.Response)):
            yield response


def _find_upstream_response(exc: BaseException) -> httpx.Response | httpx2.Response | None:
    return next(_iter_upstream_responses(exc), None)


def per_user_oauth_recovery_error(exc: BaseException) -> CredError | None:
    for current in iter_exception_tree(exc):
        response = getattr(current, "response", None)
        if isinstance(response, (httpx.Response, httpx2.Response)):
            recovery_error = response.extensions.get(PER_USER_OAUTH_RECOVERY_EXTENSION)
            if isinstance(recovery_error, CredError):
                return recovery_error
    return None


def upstream_auth_challenge(exc: BaseException) -> tuple[int, str | None] | None:
    """The first upstream 401/403 in deliberate order and its ``WWW-Authenticate`` challenge, both
    read from the SAME response, so the status that picks the carrier channel and the challenge that
    rides with it can never come from two different responses in the tree. Non-auth responses do not
    end the scan: a causal 401 behind an unrelated 5xx must still be found, or the client never
    receives the challenge it needs to re-authenticate."""
    for response in _iter_upstream_responses(exc):
        if response.status_code in (401, 403):
            return response.status_code, response.headers.get("www-authenticate")
    return None


def upstream_insufficient_scope(exc: BaseException) -> str | None:
    auth: Final = upstream_auth_challenge(exc)
    if auth is None or auth[0] != 403 or not auth[1]:
        return None
    scheme, _, parameters = auth[1].partition(" ")
    if scheme.lower() != "bearer":
        return None
    fields: Final = parse_http_list(parameters)
    if any("=" not in field or not field.split("=", 1)[1] for field in fields):
        return None
    keys: Final = tuple(field.split("=", 1)[0].strip().lower() for field in fields)
    if len(set(keys)) != len(keys) or any(re.fullmatch(r"[!#$%&'*+.^_`|~0-9a-z-]+", key) is None for key in keys):
        return None
    parsed: Final = TypeAdapter(dict[str, str]).validate_python(parse_keqv_list(fields))
    values: Final = {key: value for key, value in zip(keys, parsed.values())}
    if values.get("error") != "insufficient_scope":
        return None
    scope: Final = values.get("scope", "")
    if scope and re.fullmatch(r"[!#-\[\]-~]+(?: [!#-\[\]-~]+)*", scope) is None:
        return None
    return scope


def raise_classified_list_failure(
    exc: BaseException,
    server_name: str,
    suppress_challenge: bool = False,
) -> NoReturn:
    """The one place a failed server fetch chooses its carrier: an upstream 401/403 travels as
    ``MCPUpstreamAuthError`` with the upstream's own challenge preserved (a challenge is only ever
    fabricated at the HTTP edge, and only for a 401), everything else as ``MCPServerListError`` with
    a classified fault. Every fetch site delegates here so the two channels cannot drift apart per
    call site. ``suppress_challenge`` is for dcr_bridge servers, whose upstream challenge points
    clients at the wrong protected-resource metadata and must never relay."""
    recovery_error: Final = per_user_oauth_recovery_error(exc)
    auth: Final = upstream_auth_challenge(exc)
    if recovery_error is not None and recovery_error.tag != "unauthorized":
        fault: Final = "unreachable" if recovery_error.tag == "upstream_unavailable" else "internal"
        raise MCPServerListError(ServerListFault(tag=fault), server_name) from exc
    if auth is not None:
        status_code, challenge = auth
        is_managed_reauth: Final = recovery_error is not None and recovery_error.tag == "unauthorized"
        raise MCPUpstreamAuthError(
            status_code=status_code,
            www_authenticate=None if (suppress_challenge or is_managed_reauth) else challenge,
            server_name=server_name,
            managed_reauth=is_managed_reauth,
        ) from exc
    raise MCPServerListError(classify_list_exception(exc), server_name) from exc


def _sse_event_limit(exc: BaseException) -> int | None:
    """The SDK replaces decoder exceptions with CONNECTION_CLOSED and a fixed diagnostic."""
    if not isinstance(exc, (httpx2.SSEError, MCPError)):
        return None
    if isinstance(exc, MCPError) and exc.error.code != CONNECTION_CLOSED:
        return None
    prefix: Final = "SSE stream failed: " if isinstance(exc, MCPError) else ""
    message: Final = exc.error.message if isinstance(exc, MCPError) else str(exc)
    matched: Final = re.fullmatch(prefix + r"Server-sent event exceeded the ([1-9][0-9]{0,18}) byte limit\.", message)
    return int(matched[1]) if matched is not None else None


def _connection_closed_list_failure(exc: BaseException) -> bool:
    """True when the listing died because the connection closed under it, as happens when a
    sibling session's teardown ends a shared response stream, rather than because the upstream
    answered or refused. An upstream response anywhere in the tree, or an SSE event that broke
    the per-event size limit, is a deterministic answer a retry would only repeat, so neither
    counts here."""
    if _find_upstream_response(exc) is not None:
        return False
    for error in iter_exception_tree(exc):
        if isinstance(error, (httpx.RemoteProtocolError, httpx2.RemoteProtocolError)):
            return True
        if isinstance(error, MCPError) and error.error.code == CONNECTION_CLOSED and _sse_event_limit(error) is None:
            return True
        if isinstance(error, RuntimeError) and str(error) == "MCP response stream failed":
            return True
    return False


def classify_list_exception(exc: BaseException) -> ServerListFault:
    """Classify a per-server listing failure into exactly one outcome. Total: an exception this
    function cannot recognize is the gateway's own fault (``internal``), never a re-raise."""
    if isinstance(exc, MCPServerListError) and isinstance(exc.fault, ServerListFault):
        return exc.fault
    if isinstance(exc, MCPUpstreamAuthError):
        tag: Final = "forbidden" if exc.status_code == 403 else "auth_required"
        return ServerListFault(tag=tag, status_code=exc.status_code)
    if isinstance(exc, ProxyRateLimitError):
        return ServerListFault(tag="rate_limited", status_code=429)
    if isinstance(exc, HTTPException) and exc.status_code == 503:
        return ServerListFault(tag="internal", status_code=503)
    if isinstance(exc, TimeoutError):
        return ServerListFault(tag="timeout")
    if isinstance(exc, ConnectionError):
        return ServerListFault(tag="unreachable")
    auth: Final = upstream_auth_challenge(exc)
    if auth is not None:
        status_code, _ = auth
        return ServerListFault(
            tag="forbidden" if status_code == 403 else "auth_required",
            status_code=status_code,
        )
    response: Final = _find_upstream_response(exc)
    if response is not None:
        return ServerListFault(tag="upstream_error", status_code=response.status_code)
    sse_event_limit: Final = next(
        (limit for error in iter_exception_tree(exc) if (limit := _sse_event_limit(error)) is not None), None
    )
    if sse_event_limit is not None:
        return ServerListFault(tag="upstream_error", sse_event_limit_bytes=sse_event_limit)
    if isinstance(exc, (httpx.TimeoutException, httpx2.TimeoutException)):
        return ServerListFault(tag="timeout")
    if isinstance(exc, (httpx.TransportError, httpx2.TransportError)):
        return ServerListFault(tag="unreachable")
    if _connection_closed_list_failure(exc):
        return ServerListFault(tag="unreachable")
    return ServerListFault(tag="internal")


class UpstreamRateLimit(NamedTuple):
    retry_after_seconds: float | None


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    stripped: Final = value.strip()
    if re.fullmatch(r"\d+", stripped):
        return float(stripped)
    try:
        parsed: Final = email.utils.parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    aware: Final = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (aware - datetime.now(timezone.utc)).total_seconds())


def upstream_rate_limit(exc: BaseException) -> UpstreamRateLimit | None:
    """The upstream 429 signal for the tools/list retry loop: an auth challenge wins over rate
    limiting so a 401/403 anywhere in the tree keeps its own channel, then the first 429 response
    in deliberate order carries its Retry-After hint. Anything else is not retryable here."""
    if upstream_auth_challenge(exc) is not None:
        return None
    for response in _iter_upstream_responses(exc):
        if response.status_code == 429:
            return UpstreamRateLimit(_parse_retry_after(response.headers.get("retry-after")))
    return None


def rate_limit_retry_delay(
    attempt: int,
    retry_after_seconds: float | None,
    *,
    base_delay: float,
    max_delay: float,
    jitter: float,
) -> float:
    if retry_after_seconds is not None:
        return min(retry_after_seconds, max_delay)
    return min(max_delay, base_delay * 2.0**attempt * (1 + jitter))


T = TypeVar("T")


async def retry_transient_list_failure(
    fetch: Callable[[], Awaitable[T]],
    server_name: str,
    *,
    max_retries: int = MCP_UPSTREAM_RATE_LIMIT_MAX_RETRIES,
    base_delay: float = MCP_UPSTREAM_RATE_LIMIT_BASE_DELAY_SECONDS,
    max_delay: float = MCP_UPSTREAM_RATE_LIMIT_MAX_DELAY_SECONDS,
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    jitter: Callable[[], float] = random.random,
    deadline_seconds: float | None = None,
    clock: Callable[[], float] = anyio.current_time,
) -> T:
    """Retry a tools/list fetch through the two transient failures a fresh attempt can clear.

    An upstream 429 backs off up to ``max_retries`` times, honoring Retry-After. A connection
    that closed under the listing, which a sibling session's teardown can cause on a healthy
    upstream, retries exactly once on a fresh session. A second failure of either kind raises
    as before, so a genuinely down upstream still surfaces, and every retry stays inside the
    caller's deadline when one is set."""
    attempts: Final = max(0, max_retries)
    deadline: Final = None if deadline_seconds is None else clock() + deadline_seconds
    rate_limit_retries = 0  # rebind-ok: counts the 429 retries spent so far
    connection_closed_retried = False  # rebind-ok: the one connection-closed retry, once spent
    last_transient: BaseException | None = None  # rebind-ok: cause a retry deadline re-raises
    while True:
        try:
            if last_transient is not None and deadline is not None:
                try:
                    with anyio.fail_after(max(0.0, deadline - clock())):
                        return await fetch()
                except TimeoutError as timeout:
                    raise last_transient from timeout
            return await fetch()
        except Exception as exc:
            limit = upstream_rate_limit(exc)
            if limit is not None and rate_limit_retries < attempts:
                delay = rate_limit_retry_delay(
                    rate_limit_retries,
                    limit.retry_after_seconds,
                    base_delay=base_delay,
                    max_delay=max_delay,
                    jitter=jitter(),
                )
                if deadline is not None and clock() + delay >= deadline:
                    raise
                verbose_logger.warning(
                    "MCP server %s answered 429 to tools/list; retry %d/%d in %.2fs",
                    server_name,
                    rate_limit_retries + 1,
                    max_retries,
                    delay,
                )
                last_transient = exc
                rate_limit_retries += 1
                await sleep(delay)
                continue
            if limit is None and not connection_closed_retried and _connection_closed_list_failure(exc):
                verbose_logger.warning(
                    "MCP server %s connection closed during tools/list, retrying once",
                    server_name,
                )
                last_transient = exc
                connection_closed_retried = True
                continue
            raise


def listing_failed_outright(outcomes: Mapping[str, ServerOutcome]) -> bool:
    """True only when every server in scope contributed a non-auth fault: an auth outcome means a
    caller can fix the listing by authenticating, so the aggregate stays a 200 with outcomes."""
    return bool(outcomes) and all(
        isinstance(outcome, ServerListFault) and outcome.tag not in ("auth_required", "forbidden")
        for outcome in outcomes.values()
    )


def outcome_wire_value(outcome: ServerOutcome) -> dict[str, object]:
    """The client-visible form of one outcome, for the tools/list result ``_meta`` and the REST
    response: category, status code and controlled diagnostics, never upstream prose or URLs."""
    match outcome.tag:
        case "ok":
            return {"status": "ok", "tool_count": outcome.tool_count}
        case "auth_required" | "forbidden" | "rate_limited" | "timeout" | "unreachable" | "upstream_error" | "internal":
            return {
                "status": outcome.tag,
                **({"http_status": outcome.status_code} if outcome.status_code is not None else {}),
                **(
                    {
                        "reason": "sse_event_too_large",
                        "limit_bytes": outcome.sse_event_limit_bytes,
                        "message": outcome.public_message,
                    }
                    if outcome.sse_event_limit_bytes is not None
                    else {}
                ),
            }
        case _:
            assert_never(outcome.tag)


def list_fault_http_status(fault: ServerListFault) -> int:
    """The truthful HTTP status for a single-upstream listing fault per RFC 9110: the upstream's own
    401/403 for auth, 504 for a timeout, 502 for an unreachable or misbehaving upstream, and 500 only
    for the gateway's own failure."""
    match fault.tag:
        case "auth_required":
            return fault.status_code or 401
        case "forbidden":
            return 403
        case "rate_limited":
            return 429
        case "timeout":
            return 504
        case "unreachable" | "upstream_error":
            return 502
        case "internal":
            return 503 if fault.status_code == 503 else 500
        case _:
            assert_never(fault.tag)
