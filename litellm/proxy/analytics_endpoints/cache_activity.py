import asyncio
import json
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.proxy._types import LiteLLMRoutes
from litellm.proxy.auth.authorization import ReadScope, read_scope_bind_params
from litellm.proxy.utils import read_spend_rows
from litellm.repositories import rows as database_rows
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


class _KeyAliasRow(LiteLLMBaseModel):
    key_alias: str


class _ModelRow(LiteLLMBaseModel):
    model: str


_groups_adapter: Final = TypeAdapter(list[CacheActivityGroup])
_error_buckets_adapter: Final = TypeAdapter(tuple[CacheActivityErrorBucket, ...])
_key_alias_rows_adapter: Final = TypeAdapter(list[_KeyAliasRow])
_model_rows_adapter: Final = TypeAdapter(list[_ModelRow])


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
    group_rows, error_rows, key_alias_rows, model_rows = await asyncio.gather(
        read_spend_rows(
            prisma_client,
            lambda tx: database_rows.SpendLogRowsRepository(tx).cache_activity_groups(
                start_date, end_date, key_aliases_json, models_json, INFO_ROUTES_JSON, *scope_params
            ),
            what="Cache activity",
        ),
        read_spend_rows(
            prisma_client,
            lambda tx: database_rows.SpendLogRowsRepository(tx).cache_activity_errors(
                start_date, end_date, key_aliases_json, models_json, INFO_ROUTES_JSON, *scope_params
            ),
            what="Cache activity",
        ),
        read_spend_rows(
            prisma_client,
            lambda tx: database_rows.SpendLogRowsRepository(tx).cache_key_alias_options(
                start_date, end_date, INFO_ROUTES_JSON, *scope_params
            ),
            what="Cache activity",
        ),
        read_spend_rows(
            prisma_client,
            lambda tx: database_rows.SpendLogRowsRepository(tx).cache_model_options(
                start_date, end_date, INFO_ROUTES_JSON, *scope_params
            ),
            what="Cache activity",
        ),
    )
    groups: Final = _groups_adapter.validate_python(group_rows or [])
    return CacheActivityResponse(
        groups=groups,
        totals=compute_totals(groups),
        filter_options=CacheActivityFilterOptions(
            key_aliases=[row.key_alias for row in _key_alias_rows_adapter.validate_python(key_alias_rows or [])],
            models=[row.model for row in _model_rows_adapter.validate_python(model_rows or [])],
        ),
        error_breakdown=_error_buckets_adapter.validate_python(error_rows or []),
    )
