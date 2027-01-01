import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import asdict, fields, replace
from datetime import date, datetime
from types import MappingProxyType
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter

from litellm import constants
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import CommonProxyErrors, UserAPIKeyAuth, user_api_key_has_admin_view
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.csv_export import csv_row
from litellm.proxy.management_endpoints.common_daily_activity import (
    DailyActivityJSONResponse,
    InvalidDateRange,
    ScopeDenied,
    daily_activity_repository,
    get_daily_activity_aggregated,
    get_user_daily_report,
    parse_canonical_date_range,
    raise_public,
    spend_logs_window,
    sum_spend_metrics,
    unless_database_fails,
)
from litellm.proxy.management_endpoints.daily_activity_scopes import (
    AGENT_RESOLVER,
    CUSTOMER_RESOLVER,
    ORGANIZATION_RESOLVER,
    TAG_RESOLVER,
    TEAM_RESOLVER,
    USER_RESOLVER,
    EntityQuery,
    EntityScopeResolver,
    ResolvedScope,
)
from litellm.proxy.management_endpoints.ptu_consumption import single_team_id, with_ptu_consumption
from litellm.proxy.management_endpoints.team_endpoints import aggregated_date_range_error
from litellm.proxy.management_helpers.utils import management_endpoint_wrapper
from litellm.proxy.utils import PrismaClient, get_prisma_client_or_throw, query_raw_within_statement_timeout
from litellm.repositories.daily_activity_buckets import api_key_bucket
from litellm.repositories.daily_activity_repository import DailyActivityRepository
from litellm.repositories.daily_activity_sql import BATCH_DAILY_USER_SPEND_SQL
from litellm.router import Router
from litellm.types.proxy.management_endpoints.common_daily_activity import (
    BatchDailyUserSpendRequest,
    BatchDailyUserSpendResponse,
    BatchDailyUserSpendRow,
    CacheLeakageKeysResponse,
    DailyActivityKeyPageResponse,
    DailyActivityKeySearchResponse,
    DailyActivityUserPageResponse,
    KeyActivityRow,
    KeyMetadata,
    KeySpendActivityRow,
    KeySpendMetrics,
    ModelTopKeysResponse,
    SpendAnalyticsPaginatedResponse,
    SpendMetrics,
    UserActivityRow,
)
from litellm.types.repositories.daily_activity import (
    ExportRow,
    ExportType,
    KeyMetadataRow,
    KeySpendRow,
    UserMetadataRow,
    UserSpendRow,
)

router = APIRouter()

_BATCH_DAILY_USER_SPEND_ROWS: Final = TypeAdapter(tuple[BatchDailyUserSpendRow, ...])


def get_daily_activity_prisma_client() -> PrismaClient:
    return get_prisma_client_or_throw(CommonProxyErrors.db_not_connected_error.value)


@router.post(
    "/user/daily/activity/batch",
    tags=["Budget & Spend Tracking", "Internal User management"],
    response_model=BatchDailyUserSpendResponse,
)
@management_endpoint_wrapper
async def batch_daily_user_spend(
    payload: BatchDailyUserSpendRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
) -> BatchDailyUserSpendResponse:
    """Read spend for selected users and teams from the daily rollups over up to 31 UTC days."""
    if not user_api_key_has_admin_view(user_api_key_dict):
        raise HTTPException(status_code=403, detail={"error": "Batch user spend is restricted to proxy admins"})
    date_range: Final = parse_canonical_date_range(payload.start_date, payload.end_date)
    if isinstance(date_range, InvalidDateRange):
        raise_public(date_range)
    if (date_range.end - date_range.start).days >= 31:
        raise HTTPException(status_code=400, detail={"error": "Use a date range of at most 31 days"})
    rows: Final = await query_raw_within_statement_timeout(
        prisma_client,
        BATCH_DAILY_USER_SPEND_SQL,
        list(payload.user_ids),
        payload.start_date,
        payload.end_date,
        payload.limit + 1,
        payload.offset,
        what="Batch daily user spend",
        hint="Use fewer user IDs or a shorter date range",
    )
    return BatchDailyUserSpendResponse(
        data=_BATCH_DAILY_USER_SPEND_ROWS.validate_python(rows[: payload.limit]), has_more=len(rows) > payload.limit
    )


def get_daily_activity_repository() -> DailyActivityRepository:
    return daily_activity_repository(get_daily_activity_prisma_client())


def get_daily_activity_llm_router() -> Router | None:
    from litellm.proxy.proxy_server import llm_router

    return llm_router


def _date_range_error(query: EntityQuery, *, user_aggregated: bool) -> InvalidDateRange | None:
    if user_aggregated:
        date_range: Final = parse_canonical_date_range(query.start_date, query.end_date)
        return date_range if isinstance(date_range, InvalidDateRange) else None

    range_error: Final[str | None] = aggregated_date_range_error(query.start_date, query.end_date)
    return None if range_error is None else InvalidDateRange(reason=range_error)


async def _resolved_scope(
    resolver: EntityScopeResolver,
    query: EntityQuery,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    *,
    user_aggregated: bool,
) -> ResolvedScope:
    date_error: Final[InvalidDateRange | None] = _date_range_error(query, user_aggregated=user_aggregated)
    if date_error is not None:
        raise_public(date_error)
    result: ResolvedScope | ScopeDenied = await resolver.resolve(user_api_key_dict, query, prisma_client)
    if isinstance(result, ScopeDenied):
        raise_public(result)
    return result


def _key_metadata(api_key: str, metadata: Mapping[str, KeyMetadataRow]) -> KeyMetadata:
    if not api_key:
        return KeyMetadata(key_alias="Unattributed", key_exists=False)
    row: Final[KeyMetadataRow | None] = metadata.get(api_key)
    if row is None:
        return KeyMetadata()
    return KeyMetadata(
        key_alias=row.key_alias,
        team_id=row.team_id,
        user_id=row.user_id,
        user_email=row.user_email,
        key_exists=row.key_exists,
    )


def _key_activity_row(row: KeySpendRow, metadata: Mapping[str, KeyMetadataRow]) -> KeySpendActivityRow:
    return KeySpendActivityRow(
        api_key=api_key_bucket(row.api_key),
        metrics=KeySpendMetrics(
            spend=row.spend,
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            total_tokens=row.total_tokens,
            api_requests=row.api_requests,
            successful_requests=row.successful_requests,
            failed_requests=row.failed_requests,
            cache_read_input_tokens=row.cache_read_input_tokens,
            cache_creation_input_tokens=row.cache_creation_input_tokens,
        ),
        metadata=_key_metadata(row.api_key, metadata),
    )


async def _key_activity_rows(
    repository: DailyActivityRepository,
    rows: Sequence[KeySpendRow],
    resolved_scope: ResolvedScope,
) -> list[KeySpendActivityRow]:
    spend_window: Final[tuple[datetime, datetime] | None] = spend_logs_window(
        frozenset((resolved_scope.scope.start_date, resolved_scope.scope.end_date))
    )
    metadata: Final[Mapping[str, KeyMetadataRow]] = await unless_database_fails(
        repository.key_metadata(frozenset(row.api_key for row in rows if row.api_key), spend_window),
        MappingProxyType({}),
        "its key metadata",
    )
    return [_key_activity_row(row, metadata) for row in rows]


def _user_activity_row(row: UserSpendRow, metadata: Mapping[str, UserMetadataRow]) -> UserActivityRow:
    meta: Final = metadata.get(row.user_id) if row.user_id is not None else None
    return UserActivityRow(
        user_id=row.user_id,
        user_email=meta.user_email if meta is not None else None,
        user_alias=meta.user_alias if meta is not None else None,
        spend=row.spend,
        prompt_tokens=row.prompt_tokens,
        completion_tokens=row.completion_tokens,
        total_tokens=row.total_tokens,
        api_requests=row.api_requests,
        successful_requests=row.successful_requests,
        failed_requests=row.failed_requests,
    )


async def _user_activity_rows(
    repository: DailyActivityRepository,
    rows: Sequence[UserSpendRow],
) -> Sequence[UserActivityRow]:
    metadata: Final[Mapping[str, UserMetadataRow]] = await unless_database_fails(
        repository.user_metadata(frozenset(user_id for row in rows if (user_id := row.user_id) is not None)),
        MappingProxyType({}),
        "its user metadata",
    )
    return [_user_activity_row(row, metadata) for row in rows]


def _export_filename(
    entity: str,
    start_date: date,
    end_date: date,
    export_type: ExportType,
    file_format: Literal["csv", "json"],
) -> str:
    extension: Final[str] = "csv" if file_format == "csv" else "json"
    return f"{entity}-usage-{start_date.isoformat()}-{end_date.isoformat()}-{export_type.value}.{extension}"


def _content_disposition(
    entity: str,
    start_date: date,
    end_date: date,
    export_type: ExportType,
    file_format: Literal["csv", "json"],
) -> str:
    filename: Final = _export_filename(entity, start_date, end_date, export_type, file_format)
    return f'attachment; filename="{filename}"'


def _fold_key_metrics(api_key: str, response: SpendAnalyticsPaginatedResponse) -> KeyActivityRow | None:
    metrics: Final[tuple[SpendMetrics, ...]] = tuple(
        day.breakdown.api_keys[api_key].metrics for day in response.results if api_key in day.breakdown.api_keys
    )
    if not metrics:
        return None
    metadata: Final[KeyMetadata] = next(
        day.breakdown.api_keys[api_key].metadata for day in response.results if api_key in day.breakdown.api_keys
    )
    return KeyActivityRow(api_key=api_key, metrics=sum_spend_metrics(metrics), metadata=metadata)


def _search_rows(keys: Sequence[str], response: SpendAnalyticsPaginatedResponse) -> list[KeyActivityRow]:
    return [row for key in keys if (row := _fold_key_metrics(api_key_bucket(key), response)) is not None]


_EXPORT_METADATA_COLUMNS: Final = frozenset({"key_metadata", "user_metadata"})


def _export_columns(include_metadata: bool) -> tuple[str, ...]:
    return tuple(
        field.name for field in fields(ExportRow) if include_metadata or field.name not in _EXPORT_METADATA_COLUMNS
    )


def _export_values(row: ExportRow, columns: Sequence[str]) -> Mapping[str, object]:
    values: Final = asdict(row)
    return {column: values[column] for column in columns}


def _json_export_row(row: ExportRow, columns: Sequence[str]) -> bytes:
    return json.dumps(jsonable_encoder(_export_values(row, columns)), separators=(",", ":")).encode()


def _stream_export_rows(
    first_row: ExportRow | None,
    rows: AsyncIterator[ExportRow],
    file_format: Literal["csv", "json"],
    include_metadata: bool,
) -> AsyncIterator[bytes]:
    columns: Final = _export_columns(include_metadata)

    async def stream() -> AsyncIterator[bytes]:
        if file_format == "csv":
            yield csv_row(columns)
            if first_row is not None:
                yield csv_row(tuple(_export_values(first_row, columns).values()))
            async for row in rows:
                yield csv_row(tuple(_export_values(row, columns).values()))
            return

        if first_row is None:
            yield b"[]"
            return
        yield b"[" + _json_export_row(first_row, columns)
        async for row in rows:
            yield b"," + _json_export_row(row, columns)
        yield b"]"

    return stream()


def _register_aggregated_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def aggregated(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        llm_router: Annotated[Router | None, Depends(get_daily_activity_llm_router)],
        api_key_limit: Annotated[
            int, Query(ge=1, le=constants.USAGE_TOP_API_KEYS_MAX)
        ] = constants.USAGE_TOP_API_KEYS_DEFAULT,
        entity_limit: Annotated[
            int | None,
            Query(
                ge=1,
                le=constants.USAGE_TOP_ENTITIES_MAX,
                description="Number of entities, highest spend first, in the per-entity usage and key counts. "
                "Omit to return every entity.",
            ),
        ] = None,
        include_entity_breakdown: Annotated[bool, Query(description="Include per-entity usage and key counts.")] = True,
        page: Annotated[
            int | None, Query(ge=1, description="Newest-first date page. Omit to return the entire range.")
        ] = None,
        page_size: Annotated[
            int,
            Query(ge=1, le=constants.USAGE_AGGREGATE_PAGE_MAX_DAYS, description="Number of calendar days per page."),
        ] = constants.USAGE_AGGREGATE_PAGE_DAYS,
    ) -> SpendAnalyticsPaginatedResponse | Response:
        try:
            resolved: ResolvedScope = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=resolver.entity == "user",
            )
            if (
                page is None
                and resolver.entity == "user"
                and (date.fromisoformat(resolved.scope.end_date) - date.fromisoformat(resolved.scope.start_date)).days
                >= 30
            ):
                return await get_user_daily_report(
                    repository,
                    resolved.scope,
                    entity_metadata_field=resolved.entity_metadata,
                    include_entity_breakdown=resolver.include_entity_breakdown and include_entity_breakdown,
                    include_guardrail_breakdown=resolver.include_guardrail_breakdown,
                    api_key_limit=api_key_limit,
                    entity_limit=entity_limit,
                )
            activity: Final = await get_daily_activity_aggregated(
                repository,
                resolved.scope,
                entity_metadata_field=resolved.entity_metadata,
                include_entity_breakdown=resolver.include_entity_breakdown and include_entity_breakdown,
                include_guardrail_breakdown=resolver.include_guardrail_breakdown,
                api_key_limit=api_key_limit,
                entity_limit=entity_limit,
                page=page,
                page_size=page_size,
            )
            if resolver.entity == "user" and page is not None:
                return DailyActivityJSONResponse(
                    activity.model_dump_json().encode(), len(activity.results), activity.metadata
                )
            if resolver.entity != "team":
                return activity
            return with_ptu_consumption(activity, llm_router, single_team_id(resolved.scope.entity_ids))
        except HTTPException:
            raise
        except Exception as exc:
            verbose_proxy_logger.exception("Daily activity aggregation failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/aggregated",
        aggregated,
        methods=["GET"],
        name=resolver.operation_names["aggregated"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_model=SpendAnalyticsPaginatedResponse,
        include_in_schema=prefix != "/end_user",
    )

    if resolver.entity == "user":
        aggregated.__doc__ = (
            "Aggregated analytics for a user's daily activity. Pass page to paginate by calendar day.\n"
            "Totals and top API key ranking cover the whole date range.\n\n"
            "Reads daily spend records that only ever accumulate and are never affected by budget\n"
            "resets. Their total can legitimately exceed the `spend` field returned by\n"
            "`/v2/user/info`, which is a running budget counter that every budget reset sets back\n"
            "to zero (or to the overage above `max_budget` when `budget_rollover` is enabled)."
        )
    elif resolver.entity == "team":
        aggregated.__doc__ = (
            "Aggregated daily activity for teams, including per-team breakdown.\n\n"
            "Pass page to paginate by calendar day. Totals and top API key ranking cover the whole date range.\n\n"
            "Args:\n"
            "    team_ids (Optional[str]): Comma-separated list of team IDs to filter by. If not provided, "
            "returns data for all teams.\n"
            "    start_date (Optional[str]): Start date for the activity period (YYYY-MM-DD).\n"
            "    end_date (Optional[str]): End date for the activity period (YYYY-MM-DD).\n"
            "    model (Optional[str]): Filter by model name.\n"
            "    api_key (Optional[str]): Filter by API key.\n"
            "    exclude_team_ids (Optional[str]): Comma-separated list of team IDs to exclude.\n"
            "    timezone (Optional[int]): Timezone offset in minutes from UTC, matching JavaScript's "
            "Date.getTimezoneOffset() convention.\n"
            "Returns:\n"
            "    SpendAnalyticsPaginatedResponse: Daily activity for the requested page or date range."
        )


def _register_key_page_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def key_page(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=constants.USAGE_KEY_PAGE_MAX)] = constants.USAGE_KEY_PAGE_DEFAULT,
    ) -> DailyActivityKeyPageResponse:
        try:
            resolved: Final = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=False,
            )
            page: Final = await repository.key_page(resolved.scope, offset=offset, limit=limit)
            return DailyActivityKeyPageResponse(
                api_keys=await _key_activity_rows(repository, page.rows, resolved),
                total_api_keys=page.total_api_keys,
                offset=offset,
                limit=limit,
            )
        except HTTPException:
            raise
        except Exception as exc:
            verbose_proxy_logger.exception("Daily activity key page failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/aggregated/keys",
        key_page,
        methods=["GET"],
        name=resolver.operation_names["key_page"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_model=DailyActivityKeyPageResponse,
        include_in_schema=prefix != "/end_user",
    )


def _register_search_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def search(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        search: Annotated[str, Query(min_length=1)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        limit: Annotated[int, Query(ge=1, le=constants.USAGE_KEY_SEARCH_MAX)] = constants.USAGE_KEY_SEARCH_DEFAULT,
    ) -> DailyActivityKeySearchResponse:
        try:
            resolved: ResolvedScope = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=False,
            )
            keys: tuple[str, ...] = await repository.search_keys(
                resolved.scope,
                search=search,
                limit=limit,
            )
            if not keys:
                return DailyActivityKeySearchResponse(api_keys=[])
            search_response: SpendAnalyticsPaginatedResponse = await get_daily_activity_aggregated(
                repository,
                replace(resolved.scope, api_keys=keys),
                include_entity_breakdown=False,
            )
            return DailyActivityKeySearchResponse(api_keys=_search_rows(keys, search_response))
        except HTTPException:
            raise
        except Exception as exc:
            verbose_proxy_logger.exception("Daily activity key search failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/aggregated/search",
        search,
        methods=["GET"],
        name=resolver.operation_names["search"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_model=DailyActivityKeySearchResponse,
        include_in_schema=prefix != "/end_user",
    )


def _register_model_top_keys_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def model_top_keys(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        model_group: Annotated[str, Query(min_length=1)],
        by_model_group: Annotated[bool, Query()] = True,
        limit: Annotated[int, Query(ge=1, le=constants.USAGE_MODEL_TOP_KEYS_MAX)] = (
            constants.USAGE_MODEL_TOP_KEYS_DEFAULT
        ),
    ) -> ModelTopKeysResponse:
        try:
            resolved: ResolvedScope = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=False,
            )
            rows: tuple[KeySpendRow, ...] = await repository.model_top_keys(
                resolved.scope,
                model_group=model_group,
                by_model_group=by_model_group,
                limit=limit,
            )
            return ModelTopKeysResponse(
                model=model_group,
                by_model_group=by_model_group,
                api_keys=await _key_activity_rows(repository, rows, resolved),
            )
        except HTTPException:
            raise
        except Exception as exc:
            verbose_proxy_logger.exception("Daily activity model top keys failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/aggregated/model_top_keys",
        model_top_keys,
        methods=["GET"],
        name=resolver.operation_names["model_top_keys"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_model=ModelTopKeysResponse,
        include_in_schema=prefix != "/end_user",
    )


def _register_export_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def export(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        export_type: Annotated[ExportType, Query()] = ExportType.DAILY,
        file_format: Annotated[Literal["csv", "json"], Query(alias="format")] = "csv",
        include_metadata: Annotated[
            bool,
            Query(description="Add key_metadata and user_metadata for admin callers. Ignored for everyone else."),
        ] = False,
    ) -> StreamingResponse:
        try:
            resolved: ResolvedScope = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=False,
            )
            with_metadata: Final = include_metadata and user_api_key_has_admin_view(user_api_key_dict)
            rows: Final = repository.export_rows(
                resolved.scope, export_type=export_type, include_metadata=with_metadata
            )
            first_row: Final = await anext(rows, None)
            return StreamingResponse(
                _stream_export_rows(first_row, rows, file_format, with_metadata),
                media_type="text/csv" if file_format == "csv" else "application/json",
                headers={
                    "Cache-Control": "no-store",
                    "Content-Disposition": _content_disposition(
                        resolver.entity,
                        date.fromisoformat(resolved.scope.start_date),
                        date.fromisoformat(resolved.scope.end_date),
                        export_type,
                        file_format,
                    ),
                },
            )
        except HTTPException:
            raise
        except Exception as exc:
            verbose_proxy_logger.exception("Daily activity export failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/export",
        export,
        methods=["GET"],
        name=resolver.operation_names["export"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_class=StreamingResponse,
        responses={
            200: {
                "description": "Streamed daily activity export",
                "content": {
                    "text/csv": {"schema": {"type": "string"}},
                    "application/json": {"schema": {"type": "array", "items": {"type": "object"}}},
                },
            }
        },
        include_in_schema=prefix != "/end_user",
    )


def _register_user_page_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def user_page(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=constants.USAGE_USER_PAGE_MAX)] = constants.USAGE_USER_PAGE_DEFAULT,
    ) -> DailyActivityUserPageResponse:
        try:
            resolved: Final = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=False,
            )
            page: Final = await repository.user_page(resolved.scope, offset=offset, limit=limit)
            return DailyActivityUserPageResponse(
                users=await _user_activity_rows(repository, page.rows),
                total_users=page.total_users,
                offset=offset,
                limit=limit,
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001, LIT003  # mirrors the sibling daily-activity routes' 500 mapping
            verbose_proxy_logger.exception("Daily activity user page failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/aggregated/users",
        user_page,
        methods=["GET"],
        name=resolver.operation_names["user_page"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_model=DailyActivityUserPageResponse,
        include_in_schema=prefix != "/end_user",
    )


def _register_cache_leakage_route(router: APIRouter, resolver: EntityScopeResolver, prefix: str) -> None:
    @management_endpoint_wrapper
    async def cache_leakage_keys(
        entity_query: Annotated[EntityQuery, Depends(resolver.query)],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        repository: Annotated[DailyActivityRepository, Depends(get_daily_activity_repository)],
        prisma_client: Annotated[PrismaClient, Depends(get_daily_activity_prisma_client)],
        limit: Annotated[
            int, Query(ge=1, le=constants.USAGE_CACHE_LEAKAGE_KEYS_MAX)
        ] = constants.USAGE_CACHE_LEAKAGE_KEYS_DEFAULT,
    ) -> CacheLeakageKeysResponse:
        try:
            resolved: ResolvedScope = await _resolved_scope(
                resolver,
                entity_query,
                user_api_key_dict,
                prisma_client,
                user_aggregated=False,
            )
            rows: tuple[KeySpendRow, ...] = await repository.cache_leakage_keys(
                resolved.scope,
                limit=limit,
            )
            return CacheLeakageKeysResponse(
                api_keys=await _key_activity_rows(repository, rows, resolved),
            )
        except HTTPException:
            raise
        except Exception as exc:
            verbose_proxy_logger.exception("Daily activity cache leakage keys failed: %s", exc)
            raise HTTPException(status_code=500, detail={"error": f"Failed to fetch analytics: {exc}"})

    router.add_api_route(
        f"{prefix}/daily/activity/aggregated/cache_leakage_keys",
        cache_leakage_keys,
        methods=["GET"],
        name=resolver.operation_names["cache_leakage_keys"],
        tags=list(resolver.tags),
        dependencies=(Depends(user_api_key_auth),),
        response_model=CacheLeakageKeysResponse,
        include_in_schema=prefix != "/end_user",
    )


def register_daily_activity_routes(router: APIRouter, resolver: EntityScopeResolver) -> None:
    for prefix in resolver.route_prefixes:
        _register_aggregated_route(router, resolver, prefix)
        _register_key_page_route(router, resolver, prefix)
        _register_search_route(router, resolver, prefix)
        _register_model_top_keys_route(router, resolver, prefix)
        _register_export_route(router, resolver, prefix)
        if resolver.entity == "user":
            _register_user_page_route(router, resolver, prefix)
            _register_cache_leakage_route(router, resolver, prefix)


for _resolver in (
    USER_RESOLVER,
    TEAM_RESOLVER,
    TAG_RESOLVER,
    ORGANIZATION_RESOLVER,
    CUSTOMER_RESOLVER,
    AGENT_RESOLVER,
):
    register_daily_activity_routes(router, _resolver)
