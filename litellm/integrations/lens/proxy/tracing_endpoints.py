"""
Agent tracing endpoints. Thin wrappers over `TraceReceiver`: auth -> tenant/scope -> one call.

POST /v1/traces                              OTLP/HTTP trace export (protobuf or JSON)
GET  /v1/traces                              TracePage
GET  /v1/traces/agents                       TraceAgentList
GET  /v1/traces/{trace_id}                   Trace
GET  /v1/traces/{trace_id}/spans/{span_id}   SpanDetail
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from http.client import responses
from types import MappingProxyType
from typing import Annotated, Final, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import ConfigDict
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    DEFAULT_AGENT_TRACING_RETENTION_DAYS,
    OTLP_RETRY_AFTER_SECONDS,
    TRACE_READ_RETRY_AFTER_SECONDS,
)
from litellm.integrations.lens import TraceReceiver
from litellm.integrations.lens.errors import TraceChanged
from litellm.integrations.lens.generated.models import TraceQueryHelp
from litellm.integrations.lens.generated.requests import (
    TraceAgentsRequest,
    TraceConversationRequest,
    TraceDetailRequest,
    TraceErrorPageRequest,
    TraceListRequest,
    TraceQueryRequest,
    TraceSpanRequest,
)
from litellm.integrations.lens.generated.responses import TraceSQLResponse
from litellm.integrations.lens.generated.types import (
    AllQueryScope,
    OwnedQueryScope,
    QueryScope,
    SpanDetail,
    SpanErrorPage,
    Trace,
    TraceConversationPage,
    TracePage,
    TraceScope,
)
from litellm.integrations.lens.otlp_http import encode_otlp_response
from litellm.integrations.lens.policy import (
    lens_export_allowed,
    lens_policy_for_auth,
    managed_collection_active,
    upload_paused,
)
from litellm.integrations.lens.proxy.buffering import FORWARD_BUFFER_BUDGET, BodyReservation, request_body
from litellm.integrations.lens.proxy.tracing_runtime import provide_receiver, require_receiver
from litellm.integrations.lens.storage import LensTraceStorage
from litellm.integrations.lens.types import TraceAgentList
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.authorization import AllRows, ReadScope, resolve_trace_read_scope
from litellm.proxy.auth.authorization_dependencies import LogTeamLookupDependency
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import is_otlp_trace_request
from litellm.proxy.db.db_lookup_gate import LoopBoundSemaphore
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.types.llms.base import LiteLLMBaseModel

router = APIRouter(tags=["agent tracing"])

MS_PER_DAY: Final = 24 * 60 * 60 * 1000


async def current_time_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class TraceAccessContext:
    receiver: TraceReceiver | None
    read_scope: ReadScope | None

    def reader(self, team_id: str | None = None, api_key_hash: str | None = None) -> tuple[TraceReceiver, TraceScope]:
        tracing: Final = require_receiver(self.receiver)
        if self.read_scope is None:
            raise HTTPException(status_code=403, detail="Not allowed to view agent traces")
        scope: Final = _trace_scope(self.read_scope)
        if not team_id and not api_key_hash:
            return tracing, scope
        filtered: Final[TraceScope] = {
            **scope,
            "filter_team_id": team_id or "",
            "filter_api_key_hash": api_key_hash or "",
        }
        return tracing, filtered


async def provide_trace_access(
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    tracing: Annotated[TraceReceiver | None, Depends(provide_receiver)],
    log_team_lookup: LogTeamLookupDependency,
) -> TraceAccessContext:
    read_scope: Final = await resolve_trace_read_scope(auth, partial(log_team_lookup, auth))
    return TraceAccessContext(tracing, read_scope)


def _trace_scope(scope: ReadScope) -> TraceScope:
    if isinstance(scope, AllRows):
        return TraceScope(all_teams=1, user_id="", team_ids=())
    return TraceScope(
        all_teams=0,
        user_id=scope.user_id or "",
        team_ids=scope.team_ids,
    )


def otlp_error_response(
    request: Request, status_code: int, headers: Mapping[str, str] | None = None
) -> Response | None:
    if not is_otlp_trace_request(request):
        return None
    body, media_type = encode_otlp_response(
        request.headers.get("content-type"), responses.get(status_code, "Trace request failed")
    )
    return Response(content=body, status_code=status_code, media_type=media_type, headers=headers)


def _otlp_error(content_type: str | None, status_code: int, message: str, retry: bool = False) -> Response:
    body, media_type = encode_otlp_response(content_type, message)
    return Response(
        content=body,
        status_code=status_code,
        media_type=media_type,
        headers=MappingProxyType({"Retry-After": str(OTLP_RETRY_AFTER_SECONDS)}) if retry else None,
    )


_UPLOAD_POLICY_READS: Final = LoopBoundSemaphore(4)


def _discarded(content_type: str | None) -> Response:
    empty_body, media_type = encode_otlp_response(content_type)
    return Response(content=empty_body, media_type=media_type)


async def _managed_upload_refusal(auth: UserAPIKeyAuth, content_type: str | None) -> Response | None:
    if upload_paused():
        return _discarded(content_type)
    async with _UPLOAD_POLICY_READS.current():
        allowed: Final = await lens_export_allowed(lens_policy_for_auth(auth))
    if allowed is None:
        return _otlp_error(content_type, 503, "Collection policy is unavailable. Please retry.", retry=True)
    return None if allowed else _discarded(content_type)


async def _forward_to_lens(
    path: Literal["/v1/traces", "/v1/logs"], request: Request, auth: UserAPIKeyAuth, tracing: TraceReceiver | None
) -> Response:
    content_type: Final = request.headers.get("content-type")
    if tracing is None:
        return _otlp_error(content_type, 501, "Agent tracing is not enabled on this gateway.")
    if managed_collection_active():
        early: Final = await _managed_upload_refusal(auth, content_type)
        if early is not None:
            return early
    elif not await lens_export_allowed(lens_policy_for_auth(auth)):
        return _discarded(content_type)
    owner: Final = {
        "x-litellm-api-key-hash": LiteLLMProxyRequestSetup.get_logged_api_key(auth),
        "x-litellm-team-id": auth.team_id,
        "x-litellm-org-id": auth.org_id,
        "x-litellm-user-id": auth.user_id,
        "x-litellm-key-alias": quote(auth.key_alias, safe="") if auth.key_alias else None,
        "x-litellm-user-email": quote(auth.user_email, safe="") if auth.user_email else None,
        "content-type": content_type or "application/x-protobuf",
        "content-encoding": request.headers.get("content-encoding"),
    }
    reservation: Final = BodyReservation(FORWARD_BUFFER_BUDGET)
    try:
        upload: Final = await request_body(request, reservation=reservation)
        refusal: Final = await _managed_upload_refusal(auth, content_type) if managed_collection_active() else None
        if refusal is not None:
            return refusal
        forwarded: Final = await tracing.storage.forward(
            path,
            upload,
            {name: value for name, value in owner.items() if value},
        )
    finally:
        reservation.release()
    if forwarded is None:
        return _otlp_error(content_type, 503, "Lens is unavailable. Please try again.", retry=True)
    status_code, body = forwarded
    return Response(
        content=body,
        status_code=status_code,
        media_type=(content_type or "application/x-protobuf").split(";", 1)[0],
    )


@router.post("/v1/traces", include_in_schema=False)
async def forward_otlp_traces(
    request: Request,
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    tracing: Annotated[TraceReceiver | None, Depends(provide_receiver)],
) -> Response:
    """An agent that traces itself sends its spans here with its gateway key; they go to Lens as sent, filed under that key's owner."""
    return await _forward_to_lens("/v1/traces", request, auth, tracing)


@router.post("/v1/logs", include_in_schema=False)
async def forward_otlp_logs(
    request: Request,
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    tracing: Annotated[TraceReceiver | None, Depends(provide_receiver)],
) -> Response:
    """The agent's log events carry what its spans leave out, such as each reply; they go to Lens the same way."""
    return await _forward_to_lens("/v1/logs", request, auth, tracing)


class TraceReadFailure(LiteLLMBaseModel):
    """The body of every failed trace read. Clients branch on `code`, never on `message`."""

    model_config = ConfigDict(frozen=True)

    code: Literal["invalid_request", "trace_changed", "too_large", "unavailable"]
    message: str


def read_failure(error: TraceChanged | ValueError | OverflowError | RuntimeError) -> HTTPException:
    """One status per failure kind, so a client can tell a bad cursor (400, fix the request) from a
    traversal it must restart (409), a result it cannot page through (413), and an outage it should
    retry after `Retry-After` (503)."""
    match error:
        case TraceChanged():
            return HTTPException(
                status_code=409,
                detail=TraceReadFailure(code="trace_changed", message=str(error)).model_dump(),
            )
        case ValueError():
            return HTTPException(
                status_code=400, detail=TraceReadFailure(code="invalid_request", message=str(error)).model_dump()
            )
        case OverflowError():
            return HTTPException(
                status_code=413,
                detail=TraceReadFailure(
                    code="too_large", message="Trace is too large for this view. Use a filtered trace query."
                ).model_dump(),
            )
        case RuntimeError():
            verbose_proxy_logger.warning("Trace read unavailable: %s", error)
            return HTTPException(
                status_code=503,
                detail=TraceReadFailure(
                    code="unavailable", message="Traces are temporarily unavailable. Please try again."
                ).model_dump(),
                headers={"Retry-After": str(TRACE_READ_RETRY_AFTER_SECONDS)},
            )
        case _:
            return assert_never(error)


@router.get("/v1/traces", response_model=TracePage)
async def list_agent_traces(
    context: Annotated[TraceAccessContext, Depends(provide_trace_access)],
    now_ms: Annotated[int, Depends(current_time_ms)],
    request: Annotated[TraceListRequest, Query()],
) -> TracePage:
    try:
        tracing, scope = context.reader(request.team_id, request.api_key_hash)
        return await tracing.list_traces(
            scope=scope,
            start_ms=request.start_ms if request.start_ms is not None else now_ms - MS_PER_DAY,
            end_ms=request.end_ms if request.end_ms is not None else now_ms,
            cursor=request.cursor,
        )
    except (TraceChanged, ValueError, OverflowError, RuntimeError) as error:
        raise read_failure(error) from error


@router.get("/v1/traces/agents", response_model=TraceAgentList)
async def list_trace_agents(
    context: Annotated[TraceAccessContext, Depends(provide_trace_access)],
    now_ms: Annotated[int, Depends(current_time_ms)],
    request: Annotated[TraceAgentsRequest, Query()],
) -> TraceAgentList:
    try:
        tracing, scope = context.reader(request.team_id, request.api_key_hash)
        return await tracing.list_agents(
            scope=scope,
            start_ms=(
                request.start_ms
                if request.start_ms is not None
                else now_ms - DEFAULT_AGENT_TRACING_RETENTION_DAYS * MS_PER_DAY
            ),
            end_ms=request.end_ms if request.end_ms is not None else now_ms,
        )
    except (ValueError, OverflowError, RuntimeError) as error:
        raise read_failure(error) from error


@dataclass(frozen=True, slots=True)
class TraceQueryAccess:
    storage: LensTraceStorage
    scope: ReadScope
    secret: str


def provide_trace_query_secret() -> str:
    from litellm.proxy.proxy_server import master_key

    if not master_key:
        raise HTTPException(status_code=503, detail="Trace SQL queries require a configured proxy master key")
    return master_key


def trace_query_scope(scope: ReadScope) -> QueryScope:
    if isinstance(scope, AllRows):
        return AllQueryScope(kind="all")
    return OwnedQueryScope(
        kind="owned",
        user_id=scope.user_id or "",
        team_ids=scope.team_ids,
    )


async def provide_trace_query_access(
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    tracing: Annotated[TraceReceiver | None, Depends(provide_receiver)],
    secret: Annotated[str, Depends(provide_trace_query_secret)],
    log_team_lookup: LogTeamLookupDependency,
) -> TraceQueryAccess:
    storage: Final = require_receiver(tracing).storage
    scope: Final = await resolve_trace_read_scope(auth, partial(log_team_lookup, auth))
    if scope is None:
        raise HTTPException(status_code=403, detail="Not allowed to view logs")
    return TraceQueryAccess(storage, scope, secret)


@router.post("/v1/traces/query", response_model=TraceSQLResponse, response_model_exclude_unset=True)
async def query_agent_traces(
    body: TraceQueryRequest,
    access: Annotated[TraceQueryAccess, Depends(provide_trace_query_access)],
) -> TraceSQLResponse:
    try:
        return await access.storage.query_sql(body.sql, trace_query_scope(access.scope), access.secret)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        verbose_proxy_logger.warning("Trace SQL query unavailable: %s", error)
        raise HTTPException(status_code=503, detail="Trace SQL query failed or exceeded reader limits") from error


@router.get("/v1/traces/query/help", response_model=TraceQueryHelp, response_model_exclude_unset=True)
async def help_agent_trace_queries(
    access: Annotated[TraceQueryAccess, Depends(provide_trace_query_access)],
) -> TraceQueryHelp:
    try:
        return await access.storage.query_help(trace_query_scope(access.scope), access.secret)
    except RuntimeError as error:
        verbose_proxy_logger.warning("Trace query help unavailable: %s", error)
        raise HTTPException(status_code=503, detail="Trace query help is temporarily unavailable") from error


@router.get("/v1/traces/{trace_id}", response_model=Trace)
async def get_agent_trace(
    trace_id: str,
    context: Annotated[TraceAccessContext, Depends(provide_trace_access)],
    request: Annotated[TraceDetailRequest, Query()],
) -> Trace:
    tracing, scope = context.reader(request.team_id, request.api_key_hash)
    try:
        trace: Final = await tracing.get_trace(trace_id, scope, request.trace_ref, request.cursor, request.page_size)
    except (TraceChanged, ValueError, OverflowError, RuntimeError) as error:
        raise read_failure(error) from error
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id} not found")
    return trace


@router.get("/v1/traces/{trace_id}/conversation", response_model=TraceConversationPage)
async def get_agent_trace_conversation(
    trace_id: str,
    context: Annotated[TraceAccessContext, Depends(provide_trace_access)],
    request: Annotated[TraceConversationRequest, Query()],
) -> TraceConversationPage:
    tracing, scope = context.reader(request.team_id, request.api_key_hash)
    try:
        page: Final = await tracing.get_conversation(
            trace_id, scope, request.trace_ref, request.cursor, request.page_size
        )
    except (TraceChanged, ValueError, OverflowError, RuntimeError) as error:
        raise read_failure(error) from error
    if page is None:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id} not found")
    return page


@router.get("/v1/traces/{trace_id}/spans/{span_id}", response_model=SpanDetail)
async def get_agent_trace_span(
    trace_id: str,
    span_id: str,
    context: Annotated[TraceAccessContext, Depends(provide_trace_access)],
    request: Annotated[TraceSpanRequest, Query()],
) -> SpanDetail:
    tracing, scope = context.reader(request.team_id, request.api_key_hash)
    try:
        span: Final = await tracing.get_span(trace_id, span_id, scope, request.trace_ref)
    except (TraceChanged, ValueError, OverflowError, RuntimeError) as error:
        raise read_failure(error) from error
    if span is None:
        raise HTTPException(status_code=404, detail=f"Span {span_id} not found")
    return span


@router.get("/v1/traces/{trace_id}/spans/{span_id}/error", response_model=SpanErrorPage)
async def get_agent_trace_span_error(
    trace_id: str,
    span_id: str,
    context: Annotated[TraceAccessContext, Depends(provide_trace_access)],
    request: Annotated[TraceErrorPageRequest, Query()],
) -> SpanErrorPage:
    try:
        tracing, scope = context.reader(request.team_id, request.api_key_hash)
        page: Final = await tracing.get_span_error(trace_id, span_id, scope, request.trace_ref, request.cursor)
    except (TraceChanged, ValueError, OverflowError, RuntimeError) as error:
        raise read_failure(error) from error
    if page is None:
        raise HTTPException(status_code=404, detail="Span diagnostic not found or no longer available")
    return page
