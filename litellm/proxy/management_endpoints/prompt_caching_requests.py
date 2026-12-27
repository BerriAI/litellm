from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import Json, TypeAdapter

from litellm.proxy._types import CommonProxyErrors, UserAPIKeyAuth, user_api_key_has_admin_view
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.savings import (
    extract_cache_creation_tokens,
    extract_cache_read_tokens,
    marks_gateway_injection,
    prompt_caching_savings_for_request,
)
from litellm.proxy.utils import read_spend_rows
from litellm.repositories import rows as database_rows
from litellm.types.integrations.anthropic_cache_control_hook import GATEWAY_INJECTED_CACHE_METADATA_KEY
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.management_endpoints.prompt_caching_requests import (
    PromptCachingRequest,
    PromptCachingRequestCursor,
    PromptCachingRequestFilter,
    PromptCachingRequestsResponse,
)

if TYPE_CHECKING:
    from litellm.router import Router

router: Final = APIRouter()


class _PromptCachingRow(LiteLLMBaseModel):
    request_id: str
    start_time: datetime
    end_time: datetime
    model: str
    model_id: str | None
    custom_llm_provider: str | None
    spend: float
    usage_object: Json[Mapping[str, object]] | Mapping[str, object] | None
    cost_breakdown: Json[Mapping[str, object]] | Mapping[str, object] | None
    gateway_marker: str | None


_REQUEST_ROWS: Final = TypeAdapter(tuple[_PromptCachingRow, ...])


def _request_result(row: _PromptCachingRow, llm_router: "Callable[[], Router | None]") -> PromptCachingRequest:
    return PromptCachingRequest(
        request_id=row.request_id,
        start_time=row.start_time.replace(tzinfo=timezone.utc) if row.start_time.tzinfo is None else row.start_time,
        model=row.model,
        gateway_injected=marks_gateway_injection(
            MappingProxyType({GATEWAY_INJECTED_CACHE_METADATA_KEY: row.gateway_marker}), row.model_id
        ),
        cache_read_tokens=extract_cache_read_tokens(row.usage_object),
        cache_creation_tokens=extract_cache_creation_tokens(row.usage_object),
        spend=row.spend,
        net_savings=prompt_caching_savings_for_request(
            model=row.model,
            custom_llm_provider=row.custom_llm_provider,
            usage_object=row.usage_object,
            model_id=row.model_id,
            llm_router=llm_router,
            cost_breakdown=row.cost_breakdown,
            billed_at=row.end_time,
        ),
    )


@router.get(
    "/cost_optimization/prompt_caching/requests",
    tags=["Cost Optimization"],
    response_model=PromptCachingRequestsResponse,
)
async def get_prompt_caching_requests(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: datetime,
    end_date: datetime,
    page_size: Annotated[int, Query(ge=1, le=100)] = 50,
    filter: PromptCachingRequestFilter = "all",
    cursor_start_time: datetime | None = None,
    cursor_request_id: Annotated[str | None, Query(min_length=1)] = None,
) -> PromptCachingRequestsResponse:
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if not user_api_key_has_admin_view(user_api_key_dict):
        raise HTTPException(status_code=403, detail="Only proxy admin roles can view prompt caching requests")
    if (cursor_start_time is None) != (cursor_request_id is None):
        raise HTTPException(status_code=400, detail="cursor_start_time and cursor_request_id must be provided together")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    start: Final = start_date.replace(tzinfo=timezone.utc) if start_date.tzinfo is None else start_date
    end: Final = end_date.replace(tzinfo=timezone.utc) if end_date.tzinfo is None else end_date
    if end < start:
        raise HTTPException(status_code=400, detail="end_date must not be earlier than start_date")
    cursor_time: Final = (
        cursor_start_time.replace(tzinfo=timezone.utc)
        if cursor_start_time is not None and cursor_start_time.tzinfo is None
        else cursor_start_time
    )
    rows: Final = _REQUEST_ROWS.validate_python(
        await read_spend_rows(
            prisma_client,
            lambda tx: database_rows.SpendLogRowsRepository(tx).prompt_caching_requests(
                start.isoformat(),
                end.isoformat(),
                page_size + 1,
                cursor_time.isoformat() if cursor_time is not None else None,
                cursor_request_id,
                filter,
            ),
            what="Prompt caching requests",
        )
    )

    def current_router() -> "Router | None":
        return llm_router

    requests: Final = tuple(_request_result(row, current_router) for row in rows[:page_size])
    has_more: Final = len(rows) > page_size
    return PromptCachingRequestsResponse(
        requests=requests,
        page_size=page_size,
        has_more=has_more,
        next_cursor=PromptCachingRequestCursor(start_time=requests[-1].start_time, request_id=requests[-1].request_id)
        if has_more
        else None,
    )
