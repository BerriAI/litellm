import json
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.proxy._types import LiteLLMRoutes
from litellm.proxy.auth.authorization import ReadScope, read_scope_bind_params
from litellm.proxy.utils import query_raw_within_statement_timeout
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

UNKNOWN_CALL_TYPE: Final = "Unknown"
INFO_ROUTES_JSON: Final = json.dumps(LiteLLMRoutes.info_routes.value)


class CacheActivityGroup(LiteLLMBaseModel):
    call_type: str
    api_requests: int
    cache_hits: int
    failed_requests: int
    cached_completion_tokens: int
    generated_completion_tokens: int


class CacheActivityTotals(LiteLLMBaseModel):
    api_requests: int
    cache_hits: int
    failed_requests: int
    cached_completion_tokens: int
    cache_hit_ratio: float


class CacheActivityFilterOptions(LiteLLMBaseModel):
    key_aliases: list[str]
    models: list[str]


class CacheActivityErrorBucket(LiteLLMBaseModel):
    call_type: str
    error_code: str
    error_class: str
    count: int


class CacheActivityResponse(LiteLLMBaseModel):
    groups: list[CacheActivityGroup]
    totals: CacheActivityTotals
    filter_options: CacheActivityFilterOptions
    error_breakdown: tuple[CacheActivityErrorBucket, ...]


_CALL_TYPE_SET: Final = 15
_ERROR_SET: Final = 3
_KEY_ALIAS_SET: Final = 29
_MODEL_SET: Final = 30

CACHE_ACTIVITY_SQL: Final = """
    SELECT
        GROUPING(call_type, error_code, error_class, key_alias, model)::int AS grouping_id,
        call_type,
        error_code,
        error_class,
        key_alias,
        model,
        (COUNT(*) FILTER (WHERE matches))::int AS matched_requests,
        (COUNT(*) FILTER (WHERE matches AND is_cache_hit))::int AS cache_hits,
        (COUNT(*) FILTER (WHERE matches AND is_failure))::int AS failed_requests,
        (COALESCE(SUM(completion_tokens) FILTER (WHERE matches AND is_cache_hit), 0))::int
            AS cached_completion_tokens,
        (COALESCE(SUM(completion_tokens) FILTER (WHERE matches AND NOT is_cache_hit), 0))::int
            AS generated_completion_tokens
    FROM (
        SELECT
            CASE WHEN sl."call_type" = '' THEN 'Unknown' ELSE sl."call_type" END AS call_type,
            CASE WHEN sl."status" = 'failure'
                THEN COALESCE(NULLIF(sl."metadata"->'error_information'->>'error_code', ''), 'Unknown')
            END AS error_code,
            CASE WHEN sl."status" = 'failure'
                THEN COALESCE(NULLIF(sl."metadata"->'error_information'->>'error_class', ''), 'Unknown')
            END AS error_class,
            COALESCE(vt."key_alias", 'Unnamed Key') AS key_alias,
            sl."model" AS model,
            COALESCE(sl."cache_hit", '') = 'True' AS is_cache_hit,
            COALESCE(sl."status" = 'failure', false) AS is_failure,
            sl."completion_tokens" AS completion_tokens,
            ($3::jsonb = '[]'::jsonb
                OR COALESCE(vt."key_alias", 'Unnamed Key') IN (SELECT jsonb_array_elements_text($3::jsonb)))
            AND ($4::jsonb = '[]'::jsonb
                OR sl."model" IN (SELECT jsonb_array_elements_text($4::jsonb))) AS matches
        FROM "LiteLLM_SpendLogs" sl
        LEFT JOIN "LiteLLM_VerificationToken" vt ON sl."api_key" = vt."token"
        WHERE
            sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
            AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            AND sl."call_type" NOT IN (SELECT jsonb_array_elements_text($5::jsonb))
            AND ($6::boolean
                OR sl."user" = $7
                OR sl."team_id" IN (SELECT jsonb_array_elements_text($8::jsonb)))
    ) scoped_logs
    GROUP BY GROUPING SETS ((call_type), (call_type, error_code, error_class), (key_alias), (model))
    ORDER BY
        grouping_id,
        CASE WHEN GROUPING(key_alias, model) = 3 THEN COUNT(*) FILTER (WHERE matches) END DESC,
        key_alias,
        model
"""


class _CacheActivityRow(LiteLLMBaseModel):
    grouping_id: int
    call_type: str | None
    error_code: str | None
    error_class: str | None
    key_alias: str | None
    model: str | None
    matched_requests: int
    cache_hits: int
    failed_requests: int
    cached_completion_tokens: int
    generated_completion_tokens: int


_rows_adapter: Final = TypeAdapter(list[_CacheActivityRow])


def compute_totals(groups: Sequence[CacheActivityGroup]) -> CacheActivityTotals:
    api_requests: Final = sum(group.api_requests for group in groups)
    cache_hits: Final = sum(group.cache_hits for group in groups)
    failed_requests: Final = sum(group.failed_requests for group in groups)
    all_requests: Final = api_requests + cache_hits + failed_requests
    return CacheActivityTotals(
        api_requests=api_requests,
        cache_hits=cache_hits,
        failed_requests=failed_requests,
        cached_completion_tokens=sum(group.cached_completion_tokens for group in groups),
        cache_hit_ratio=(cache_hits / all_requests) * 100 if all_requests > 0 else 0.0,
    )


async def get_cache_activity(
    prisma_client: "PrismaClient",
    read_scope: ReadScope,
    start_date: datetime,
    end_date: datetime,
    key_aliases: Sequence[str],
    models: Sequence[str],
) -> CacheActivityResponse:
    key_aliases_json: Final = json.dumps(list(key_aliases))
    models_json: Final = json.dumps(list(models))
    scope_params: Final = read_scope_bind_params(read_scope)
    rows: Final = _rows_adapter.validate_python(
        await query_raw_within_statement_timeout(
            prisma_client,
            CACHE_ACTIVITY_SQL,
            start_date,
            end_date,
            key_aliases_json,
            models_json,
            INFO_ROUTES_JSON,
            *scope_params,
            what="Cache activity",
        )
        or []
    )
    groups: Final = [
        CacheActivityGroup(
            call_type=row.call_type,
            api_requests=row.matched_requests - row.cache_hits - row.failed_requests,
            cache_hits=row.cache_hits,
            failed_requests=row.failed_requests,
            cached_completion_tokens=row.cached_completion_tokens,
            generated_completion_tokens=row.generated_completion_tokens,
        )
        for row in rows
        if row.grouping_id == _CALL_TYPE_SET and row.call_type is not None and row.matched_requests > 0
    ]
    return CacheActivityResponse(
        groups=groups,
        totals=compute_totals(groups),
        filter_options=CacheActivityFilterOptions(
            key_aliases=[
                row.key_alias for row in rows if row.grouping_id == _KEY_ALIAS_SET and row.key_alias is not None
            ],
            models=[row.model for row in rows if row.grouping_id == _MODEL_SET and row.model],
        ),
        error_breakdown=tuple(
            CacheActivityErrorBucket(
                call_type=row.call_type,
                error_code=row.error_code,
                error_class=row.error_class,
                count=row.failed_requests,
            )
            for row in rows
            if row.grouping_id == _ERROR_SET
            and row.call_type is not None
            and row.error_code is not None
            and row.error_class is not None
            and row.failed_requests > 0
        ),
    )
