import asyncio
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, TypedDict

from fastapi import APIRouter, Depends
from pydantic import ConfigDict, Field, TypeAdapter
from typing_extensions import ReadOnly

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import float_of
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.utils import PrismaClient
from litellm.types.utils import LiteLLMBaseModel

router: Final = APIRouter()

_MAX_THREAD_IDS_PER_QUERY: Final = 500
_MICROS_PER_USD: Final = 1_000_000

_THREAD_SPEND_SQL: Final = """
SELECT session_id, COALESCE(SUM(spend), 0)::double precision AS total_spend
FROM "LiteLLM_SpendLogs"
WHERE session_id = ANY($1::text[])
  AND api_key = $2
GROUP BY session_id
"""


class _ThreadSpendRow(TypedDict):
    session_id: ReadOnly[str]
    total_spend: ReadOnly[float | int | str | None]


_THREAD_SPEND_ROWS: Final = TypeAdapter(tuple[_ThreadSpendRow, ...])


class CodexThreadUsageQueryRequest(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    thread_ids: tuple[str, ...] = Field(
        default=(),
        max_length=_MAX_THREAD_IDS_PER_QUERY,
        description="Codex thread IDs to aggregate estimated spend for.",
    )


class CodexThreadUsageItem(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(description="Requested Codex thread ID.")
    estimated_usage_credits_micros: int = Field(
        description="Estimated spend in micro-dollars, mirrored into credits micros for Codex CLI compatibility.",
    )
    estimated_usage_usd_micros: int = Field(
        description="Estimated spend in micro-dollars (round(spend_usd * 1_000_000)).",
    )


class CodexThreadUsageQueryResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    items: tuple[CodexThreadUsageItem, ...] = Field(
        default=(),
        description="Per-thread spend entries for requested thread IDs belonging to the caller's virtual key.",
    )


def _dedupe_thread_ids(thread_ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(stripped for raw_id in thread_ids if (stripped := raw_id.strip())))


def _usd_to_micros(spend_usd: float) -> int:
    return max(0, round(spend_usd * _MICROS_PER_USD))


def _thread_usage_item(thread_id: str, spend_usd: float) -> CodexThreadUsageItem:
    micros: Final = _usd_to_micros(spend_usd)
    return CodexThreadUsageItem(
        thread_id=thread_id,
        estimated_usage_credits_micros=micros,
        estimated_usage_usd_micros=micros,
    )


async def _fetch_thread_spend_from_db(
    prisma_client: PrismaClient,
    thread_ids: Sequence[str],
    api_key: str,
) -> Mapping[str, float]:
    from prisma.errors import PrismaError

    try:
        raw_rows: Final = await prisma_client.db.query_raw(_THREAD_SPEND_SQL, list(thread_ids), api_key)
    except PrismaError:
        verbose_proxy_logger.exception("Failed to query LiteLLM_SpendLogs for Codex thread usage")
        raise
    rows: Final = _THREAD_SPEND_ROWS.validate_python(raw_rows)
    return {row["session_id"]: float_of(row["total_spend"]) for row in rows}


async def _fetch_thread_spend_from_redis(
    thread_ids: Sequence[str],
    api_key: str,
) -> Mapping[str, float]:
    from litellm.proxy.proxy_server import proxy_logging_obj

    reads: Final = await asyncio.gather(
        *(proxy_logging_obj.session_spend_totals.read(api_key, thread_id) for thread_id in thread_ids)
    )
    return {thread_id: spend for thread_id, spend in zip(thread_ids, reads, strict=True) if spend is not None}


async def _query_codex_thread_usage(
    request_body: CodexThreadUsageQueryRequest,
    user_api_key_dict: UserAPIKeyAuth,
) -> CodexThreadUsageQueryResponse:
    from litellm.proxy.proxy_server import (
        disable_spend_logs,  # pyright: ignore[reportUnknownVariableType]  # legacy untyped proxy_server global
        prisma_client,
    )

    thread_ids: Final = _dedupe_thread_ids(request_body.thread_ids)
    api_key: Final = user_api_key_dict.api_key
    if not thread_ids or not api_key:
        return CodexThreadUsageQueryResponse(items=())

    spend_by_thread: Final = (
        await _fetch_thread_spend_from_db(prisma_client, thread_ids, api_key)
        if prisma_client is not None and disable_spend_logs is not True
        else await _fetch_thread_spend_from_redis(thread_ids, api_key)
    )
    items: Final = tuple(
        _thread_usage_item(thread_id, spend_by_thread[thread_id])
        for thread_id in thread_ids
        if thread_id in spend_by_thread
    )
    return CodexThreadUsageQueryResponse(items=items)


@router.post(
    "/wham/usage/thread_usage/query",
    tags=["Spend Tracking"],
    response_model=CodexThreadUsageQueryResponse,
    summary="Query Codex thread usage (WHAM path)",
)
async def wham_codex_thread_usage_query(
    request_body: CodexThreadUsageQueryRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> CodexThreadUsageQueryResponse:
    """Return per-thread spend in micro-dollars for the authenticated virtual key in Codex CLI's WHAM response format."""
    return await _query_codex_thread_usage(request_body=request_body, user_api_key_dict=user_api_key_dict)


@router.post(
    "/api/codex/usage/thread_usage/query",
    tags=["Spend Tracking"],
    response_model=CodexThreadUsageQueryResponse,
    summary="Query Codex thread usage (Codex API path)",
)
async def api_codex_thread_usage_query(
    request_body: CodexThreadUsageQueryRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> CodexThreadUsageQueryResponse:
    """Return per-thread spend in micro-dollars for the authenticated virtual key in Codex CLI's API response format."""
    return await _query_codex_thread_usage(request_body=request_body, user_api_key_dict=user_api_key_dict)
