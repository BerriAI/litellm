from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import count, islice
from types import MappingProxyType
from typing import Final

from typing_extensions import assert_never

from litellm import constants
from litellm.constants import CALLBACK_CONFIG_METADATA_SLOTS, PTU_SENTINEL_API_KEY, UNKNOWN_MODEL_SPEND_LOG_MODEL
from litellm.repositories.daily_activity_buckets import UNATTRIBUTED_API_KEY, UNKNOWN_MODEL_GROUP
from litellm.repositories.key_metadata_sql import ACTIVE_TOKEN_DIGEST_SQL, DELETED_TOKEN_DIGEST_SQL
from litellm.types.proxy.management_endpoints.scim_v2 import SCIM_DIRECTORY_METADATA_KEYS
from litellm.types.repositories.daily_activity import DailyActivityScope, DailyActivityTable, ExportType

_API_KEY_ROLLED_UP_BIT: Final = 32
_MODEL_EXPR: Final = f"COALESCE(NULLIF(model, ''), '{UNKNOWN_MODEL_SPEND_LOG_MODEL}')"
_MODEL_GROUP_EXPR: Final = f"COALESCE(NULLIF(model_group, ''), NULLIF(model, ''), '{UNKNOWN_MODEL_GROUP}')"

_API_KEY_EXPR: Final = (
    f"CASE WHEN api_key = '' THEN '{UNATTRIBUTED_API_KEY}' "
    f"WHEN api_key = '{UNATTRIBUTED_API_KEY}' OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END"
)


@dataclass(frozen=True, slots=True)
class SqlQuery:
    sql: str
    params: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class ExportCursor:
    date: str
    entity_id: str
    group_key: str


PRISMA_TO_PG_TABLE: Final[Mapping[DailyActivityTable, str]] = MappingProxyType(
    {
        DailyActivityTable.USER: "LiteLLM_DailyUserSpend",
        DailyActivityTable.TEAM: "LiteLLM_DailyTeamSpend",
        DailyActivityTable.TAG: "LiteLLM_DailyTagSpend",
        DailyActivityTable.ORGANIZATION: "LiteLLM_DailyOrganizationSpend",
        DailyActivityTable.CUSTOMER: "LiteLLM_DailyEndUserSpend",
        DailyActivityTable.CUSTOMER_MEMBER: "LiteLLM_DailyCustomerMemberSpend",
        DailyActivityTable.AGENT: "LiteLLM_DailyAgentSpend",
    }
)


def adjust_dates_for_timezone(
    start_date: str,
    end_date: str,
    timezone_offset_minutes: int | None,
    include_current_utc_day: bool = False,
    utc_now: datetime | None = None,
) -> tuple[str, str]:
    if not include_current_utc_day or timezone_offset_minutes is None:
        return start_date, end_date
    now: Final = utc_now if utc_now is not None else datetime.now(timezone.utc)
    caller_local_today: Final = (now - timedelta(minutes=timezone_offset_minutes)).date().isoformat()
    if end_date < caller_local_today:
        return start_date, end_date
    return start_date, max(end_date, now.date().isoformat())


def build_where_clause(scope: DailyActivityScope, *, start_index: int = 1) -> tuple[str, tuple[object, ...]]:
    adjusted_start, adjusted_end = adjust_dates_for_timezone(
        scope.start_date,
        scope.end_date,
        scope.timezone_offset_minutes,
        scope.include_current_utc_day,
    )
    entity_index: Final = start_index + 2
    has_entity_array: Final = scope.entity_ids is not None and bool(scope.entity_ids)
    exclusion_index: Final = entity_index + int(has_entity_array)
    model_index: Final = exclusion_index + int(bool(scope.exclude_entity_ids))
    api_keys_index: Final = model_index + int(bool(scope.model))
    team_index: Final = api_keys_index + int(bool(scope.api_keys))
    app_index: Final = team_index + int(scope.table is DailyActivityTable.CUSTOMER and scope.team_ids is not None)
    conditions: Final = (
        f"date >= ${start_index}",
        f"date <= ${start_index + 1}",
        *(
            ("FALSE",)
            if scope.entity_ids == ()
            else (f'"{scope.entity_id_field}" = ANY(${entity_index}::text[])',)
            if has_entity_array
            else ()
        ),
        *(
            (
                f'("{scope.entity_id_field}" IS NULL '
                f'OR NOT ("{scope.entity_id_field}" = ANY(${exclusion_index}::text[])))',
            )
            if scope.exclude_entity_ids
            else ()
        ),
        *(
            (f"{_MODEL_EXPR if scope.model == UNKNOWN_MODEL_SPEND_LOG_MODEL else 'model'} = ${model_index}",)
            if scope.model
            else ()
        ),
        *(
            ("FALSE",)
            if scope.api_keys == ()
            else (f"api_key = ANY(${api_keys_index}::text[])",)
            if scope.api_keys
            else ()
        ),
        *(
            (
                f"api_key IN (SELECT api_key FROM ({_customer_key_teams_sql(scope)}) customer_keys "
                f"WHERE team_id = ANY(${team_index}::text[]))",
            )
            if scope.table is DailyActivityTable.CUSTOMER and scope.team_ids is not None
            else ()
        ),
    )
    group_index: Final = app_index + int(scope.app_id is not None)
    app_conditions: Final = (
        *conditions,
        *((f'"app_id" = ${app_index}',) if scope.app_id is not None else ()),
        *((f'"app_group_id" = ${group_index}',) if scope.app_group_id is not None else ()),
    )
    params: Final = (
        adjusted_start,
        adjusted_end,
        *((list(scope.entity_ids or ()),) if has_entity_array else ()),
        *((list(scope.exclude_entity_ids),) if scope.exclude_entity_ids else ()),
        *((scope.model,) if scope.model else ()),
        *((list(scope.api_keys),) if scope.api_keys else ()),
        *((list(scope.team_ids),) if scope.table is DailyActivityTable.CUSTOMER and scope.team_ids is not None else ()),
        *((scope.app_id,) if scope.app_id is not None else ()),
        *((scope.app_group_id,) if scope.app_group_id is not None else ()),
    )
    return " AND ".join(app_conditions), params


def _customer_key_teams_sql(scope: DailyActivityScope) -> str:
    table: Final = PRISMA_TO_PG_TABLE[scope.table]
    where_clause, _ = build_where_clause(replace(scope, team_ids=None))
    direct: Final = (
        "SELECT current_key.token, current_key.team_id FROM ("
        'SELECT token, team_id, 0 AS priority, NULL::timestamp AS deleted_at FROM "LiteLLM_VerificationToken" '
        "UNION ALL "
        'SELECT token, team_id, 1 AS priority, deleted_at FROM "LiteLLM_DeletedVerificationToken"'
        ") current_key WHERE current_key.token = scoped_keys.api_key "
        "ORDER BY priority, deleted_at DESC LIMIT 1"
    )
    active_digest: Final = ACTIVE_TOKEN_DIGEST_SQL.replace("$1", "ARRAY(SELECT api_key FROM missing)")
    deleted_digest: Final = DELETED_TOKEN_DIGEST_SQL.replace("$1", "ARRAY(SELECT api_key FROM still_missing)")
    return f'''WITH scoped_keys AS MATERIALIZED (
            SELECT DISTINCT api_key FROM "{table}" WHERE {where_clause}
        ), direct AS MATERIALIZED (
            SELECT scoped_keys.api_key, current_key.token, current_key.team_id
            FROM scoped_keys LEFT JOIN LATERAL ({direct}) current_key ON TRUE
        ), missing AS MATERIALIZED (
            SELECT api_key FROM direct WHERE token IS NULL AND api_key ~ '^[0-9a-f]{{64}}$'
        ), active_recovered AS MATERIALIZED (
            SELECT * FROM ({active_digest}) recovered WHERE EXISTS (SELECT 1 FROM missing)
        ), still_missing AS MATERIALIZED (
            SELECT api_key FROM missing WHERE NOT EXISTS (
                SELECT 1 FROM active_recovered WHERE digest = missing.api_key
            )
        ), deleted_recovered AS MATERIALIZED (
            SELECT * FROM ({deleted_digest}) recovered WHERE EXISTS (SELECT 1 FROM still_missing)
        )
        SELECT direct.api_key, COALESCE(NULLIF(
            CASE WHEN direct.token IS NOT NULL THEN direct.team_id
            ELSE COALESCE(active_recovered.team_id, deleted_recovered.team_id) END, ''), 'Unassigned') AS team_id
        FROM direct LEFT JOIN active_recovered ON direct.api_key = active_recovered.digest
        LEFT JOIN deleted_recovered ON direct.api_key = deleted_recovered.digest'''


def build_customer_team_rollup_sql(scope: DailyActivityScope, *, row_ids: tuple[str, ...] | None = None) -> SqlQuery:
    where_clause, params = build_where_clause(replace(scope, team_ids=None))
    team_filter: Final = (
        f" AND customer_keys.team_id = ANY(${len(params) + 1}::text[])" if scope.team_ids is not None else ""
    )
    rows_filter: Final = (
        f" AND id = ANY(${len(params) + int(scope.team_ids is not None) + 1}::text[])" if row_ids is not None else ""
    )
    return SqlQuery(
        sql=f'''WITH customer_keys AS MATERIALIZED ({_customer_key_teams_sql(scope)})
            SELECT date, NULL::text AS api_key, customer_team_id AS team_id,
            (SELECT team_alias FROM "LiteLLM_TeamTable" WHERE team_id = scoped.customer_team_id) AS team_alias,
            {_rollup_metric_select(scope.table)}
            FROM (SELECT daily.*, customer_keys.team_id AS customer_team_id
                FROM "{PRISMA_TO_PG_TABLE[scope.table]}" daily JOIN customer_keys USING (api_key)
                WHERE {where_clause}{team_filter}{rows_filter}) scoped
            GROUP BY date, customer_team_id''',
        params=(
            *params,
            *((list(scope.team_ids),) if scope.team_ids is not None else ()),
            *((list(row_ids),) if row_ids is not None else ()),
        ),
    )


def build_customer_daily_rows_sql(scope: DailyActivityScope, *, page: int, page_size: int) -> SqlQuery:
    where_clause, params = build_where_clause(scope)
    return SqlQuery(
        sql=f'''WITH filtered AS MATERIALIZED (
                SELECT * FROM "{PRISMA_TO_PG_TABLE[scope.table]}" WHERE {where_clause}
            )
            SELECT (SELECT COUNT(*) FROM filtered)::bigint AS total_count,
                COALESCE((SELECT jsonb_agg(page_rows) FROM (
                    SELECT * FROM filtered ORDER BY date DESC, id ASC
                    OFFSET ${len(params) + 1} LIMIT ${len(params) + 2}
                ) page_rows), '[]'::jsonb) AS rows''',
        params=(*params, (page - 1) * page_size, page_size),
    )


def _ptu_flat_cost_select(table: DailyActivityTable, *, aggregate: bool = True) -> str:
    if table is DailyActivityTable.TEAM:
        return "SUM(ptu_flat_cost)::float AS ptu_flat_cost" if aggregate else "SUM(scoped.ptu_flat_cost)::float"
    return "0::float AS ptu_flat_cost" if aggregate else "0::float"


def _rollup_metric_select(table: DailyActivityTable) -> str:
    cache_cost: Final = "SUM(cache_cost)::float" if table is DailyActivityTable.CUSTOMER_MEMBER else "0::float"
    priced_cache_tokens: Final = (
        "SUM(priced_cache_tokens)::bigint" if table is DailyActivityTable.CUSTOMER_MEMBER else "0::bigint"
    )
    return f"""
            SUM(spend)::float AS spend,
            {_ptu_flat_cost_select(table)},
            SUM(prompt_tokens)::bigint AS prompt_tokens,
            SUM(completion_tokens)::bigint AS completion_tokens,
            SUM(cache_read_input_tokens)::bigint AS cache_read_input_tokens,
            SUM(cache_creation_input_tokens)::bigint AS cache_creation_input_tokens,
            {cache_cost} AS cache_cost,
            {priced_cache_tokens} AS priced_cache_tokens,
            SUM(compression_saved_tokens)::bigint AS compression_saved_tokens,
            SUM(compression_savings_spend)::float AS compression_savings_spend,
            SUM(prompt_caching_savings_spend)::float AS prompt_caching_savings_spend,
            SUM(gateway_injected_caching_savings_spend)::float AS gateway_injected_caching_savings_spend,
            SUM(autorouter_savings_spend)::float AS autorouter_savings_spend,
            SUM(guardrail_spend)::float AS guardrail_spend,
            SUM(customer_margin_spend)::float AS customer_margin_spend,
            SUM(api_requests)::bigint AS api_requests,
            SUM(successful_requests)::bigint AS successful_requests,
            SUM(failed_requests)::bigint AS failed_requests,
            SUM(total_response_time_ms)::bigint AS total_response_time_ms,
            SUM(timed_requests)::bigint AS timed_requests"""


def _validate_api_key_limit(api_key_limit: int) -> None:
    if not 1 <= api_key_limit <= constants.USAGE_TOP_API_KEYS_MAX:
        raise ValueError(f"api_key_limit must be between 1 and {constants.USAGE_TOP_API_KEYS_MAX}")


def _validate_entity_limit(entity_limit: int | None) -> None:
    if entity_limit is not None and not 1 <= entity_limit <= constants.USAGE_TOP_ENTITIES_MAX:
        raise ValueError(f"entity_limit must be between 1 and {constants.USAGE_TOP_ENTITIES_MAX}")


def _top_api_keys_sql(pg_table: str, where_clause: str, *, sentinel_param: int, limit_param: int) -> str:
    return f"""
            SELECT api_key, COUNT(*) OVER () AS distinct_api_keys
            FROM "{pg_table}"
            WHERE {where_clause} AND api_key <> ${sentinel_param}
            GROUP BY api_key
            ORDER BY SUM(spend::numeric) DESC, {_API_KEY_EXPR}
            LIMIT ${limit_param}
        """


def _aggregate_page_filter(page_dates: tuple[str, str] | None, *, next_param: int) -> str:
    if page_dates is None:
        return ""
    return f" AND date >= ${next_param} AND date <= ${next_param + 1}"


def build_aggregated_sql(
    scope: DailyActivityScope, *, api_key_limit: int, page_dates: tuple[str, str] | None = None
) -> SqlQuery:
    pg_table: Final = PRISMA_TO_PG_TABLE[scope.table]
    where_clause, where_params = build_where_clause(scope)
    _validate_api_key_limit(api_key_limit)
    sentinel_param: Final = len(where_params) + 1
    top_keys_limit_param: Final = len(where_params) + 2
    top_api_keys: Final = _top_api_keys_sql(
        pg_table, where_clause, sentinel_param=sentinel_param, limit_param=top_keys_limit_param
    )
    metric_select: Final = _rollup_metric_select(scope.table)
    page_filter: Final = _aggregate_page_filter(page_dates, next_param=top_keys_limit_param + 1)
    grand_total_group: Final = ", ()" if page_dates is None else ""
    page_metadata_columns: Final = (
        ", NULL::text AS first_date, NULL::text AS last_date" if page_dates is not None else ""
    )
    grand_total_query: Final = (
        ""
        if page_dates is None
        else f"""
        UNION ALL
        (SELECT NULL::text AS date, NULL::text AS api_key, NULL::text AS model,
                NULL::text AS model_group, NULL::text AS custom_llm_provider,
                NULL::text AS mcp_namespaced_tool_name, NULL::text AS endpoint,
                127 AS group_level, (SELECT MAX(distinct_api_keys) FROM top_api_keys) AS distinct_api_keys,
                {metric_select}, MIN(date) AS first_date, MAX(date) AS last_date
         FROM "{pg_table}"
         WHERE {where_clause})
        """
    )
    top_keys_cte: Final = f"WITH top_api_keys AS ({top_api_keys})"
    leading_cte: Final = top_keys_cte if page_dates is not None else ""
    inner_cte: Final = top_keys_cte if page_dates is None else ""
    sql: Final = f"""
        {leading_cte}
        (SELECT
            date,
            NULL::text AS api_key,
            {_MODEL_EXPR} AS model,
            {_MODEL_GROUP_EXPR} AS model_group,
            custom_llm_provider,
            mcp_namespaced_tool_name,
            endpoint,
            (GROUPING(date) << 6) | {_API_KEY_ROLLED_UP_BIT}
                | GROUPING({_MODEL_EXPR}, {_MODEL_GROUP_EXPR},
                           custom_llm_provider, mcp_namespaced_tool_name,
                           endpoint) AS group_level,
            NULL::bigint AS distinct_api_keys,{metric_select}{page_metadata_columns}
        FROM "{pg_table}"
        WHERE {where_clause}{page_filter}
        GROUP BY GROUPING SETS (
            (date),
            (date, {_MODEL_EXPR}),
            (date, {_MODEL_GROUP_EXPR}),
            (date, custom_llm_provider),
            (date, mcp_namespaced_tool_name),
            (date, endpoint){grand_total_group}
        ))
        UNION ALL
        ({inner_cte}
        SELECT
            date,
            api_key,
            {_MODEL_EXPR} AS model,
            {_MODEL_GROUP_EXPR} AS model_group,
            custom_llm_provider,
            mcp_namespaced_tool_name,
            endpoint,
            GROUPING(date, api_key, {_MODEL_EXPR}, {_MODEL_GROUP_EXPR},
                     custom_llm_provider, mcp_namespaced_tool_name,
                     endpoint) AS group_level,
            MAX(top_api_keys.distinct_api_keys) AS distinct_api_keys,{metric_select}{page_metadata_columns}
        FROM "{pg_table}" JOIN top_api_keys USING (api_key)
        WHERE {where_clause}{page_filter}
        GROUP BY GROUPING SETS (
            (date, api_key),
            (date, {_MODEL_EXPR}, api_key),
            (date, {_MODEL_GROUP_EXPR}, api_key),
            (date, custom_llm_provider, api_key),
            (date, mcp_namespaced_tool_name, api_key),
            (date, endpoint, api_key)
        ))
        {grand_total_query}
    """
    return SqlQuery(
        sql=sql,
        params=(*where_params, PTU_SENTINEL_API_KEY, api_key_limit, *(page_dates or ())),
    )


def build_entity_rollup_sql(
    scope: DailyActivityScope,
    *,
    api_key_limit: int,
    entity_limit: int | None = None,
    page_dates: tuple[str, str] | None = None,
) -> SqlQuery:
    pg_table: Final = PRISMA_TO_PG_TABLE[scope.table]
    where_clause, where_params = build_where_clause(scope)
    _validate_api_key_limit(api_key_limit)
    _validate_entity_limit(entity_limit)
    sentinel_param: Final = len(where_params) + 1
    top_keys_limit_param: Final = len(where_params) + 2
    capped: Final = entity_limit is not None
    top_entities_limit_param: Final = top_keys_limit_param + 1
    top_api_keys: Final = _top_api_keys_sql(
        pg_table, where_clause, sentinel_param=sentinel_param, limit_param=top_keys_limit_param
    )
    metric_select: Final = _rollup_metric_select(scope.table)
    page_filter: Final = _aggregate_page_filter(
        page_dates, next_param=top_entities_limit_param + 1 if capped else top_entities_limit_param
    )
    entity_id: Final = f"COALESCE(\"{scope.entity_id_field}\", '')"
    top_entities: Final = (
        f"""
        top_entities AS (
            SELECT {entity_id} AS entity_id
            FROM "{pg_table}"
            WHERE {where_clause}
            GROUP BY {entity_id}
            ORDER BY SUM((GREATEST(LEAST(spend, 9e9), -9e9) * 1e9)::bigint) DESC, SUM(api_requests) DESC, {entity_id}
            LIMIT ${top_entities_limit_param}
        ),"""
        if capped
        else ""
    )
    in_top_entities: Final = f" JOIN top_entities ON top_entities.entity_id = {entity_id}" if capped else ""
    sql: Final = f"""
        WITH top_api_keys AS (
            {top_api_keys}
        ),{top_entities}
        entity_api_keys AS (
            SELECT {entity_id} AS entity_id,
                   COUNT(DISTINCT api_key)::bigint AS distinct_api_keys
            FROM "{pg_table}"{in_top_entities}
            WHERE {where_clause} AND api_key <> ${sentinel_param}
            GROUP BY {entity_id}
        )
        (SELECT e.*, COALESCE(k.distinct_api_keys, 0)::bigint AS distinct_api_keys
         FROM (
             SELECT {entity_id} AS entity_id,
                    date,
                    NULL::text AS api_key,
                    1 AS api_key_rolled,{metric_select}
             FROM "{pg_table}"{in_top_entities}
             WHERE {where_clause}{page_filter}
             GROUP BY date, {entity_id}
         ) e
         LEFT JOIN entity_api_keys k ON k.entity_id = e.entity_id)
        UNION ALL
        (SELECT {entity_id} AS entity_id,
                date,
                api_key,
                0 AS api_key_rolled,{metric_select},
                NULL::bigint AS distinct_api_keys
         FROM "{pg_table}"{in_top_entities}
         JOIN top_api_keys USING (api_key)
         WHERE {where_clause}{page_filter}
         GROUP BY date, {entity_id}, api_key)
    """
    return SqlQuery(
        sql=sql,
        params=(
            *where_params,
            PTU_SENTINEL_API_KEY,
            api_key_limit,
            *((entity_limit,) if entity_limit is not None else ()),
            *(page_dates or ()),
        ),
    )


def build_guardrail_spend_sql(scope: DailyActivityScope) -> SqlQuery:
    pg_table: Final = PRISMA_TO_PG_TABLE[scope.table]
    where_clause, where_params = build_where_clause(scope)
    sql: Final = f"""
        SELECT g.date, g.guardrail_id, COALESCE(t.guardrail_name, g.guardrail_id) AS guardrail_name, g.api_key,
               COALESCE(SUM(g.cost), 0)::float AS spend,
               COALESCE(SUM(CASE WHEN g.cost IS NULL THEN g.units ELSE g.untracked_units END), 0)::bigint AS untracked_units
        FROM "LiteLLM_DailyGuardrailUsageUnits" g
        LEFT JOIN "LiteLLM_GuardrailsTable" t ON t.guardrail_id = g.guardrail_id
        WHERE g.date >= $1 AND g.date <= $2
          AND EXISTS (
              SELECT 1 FROM "{pg_table}"
              WHERE {where_clause} AND "{pg_table}".date = g.date AND "{pg_table}".api_key = g.api_key
          )
        GROUP BY g.date, g.guardrail_id, t.guardrail_name, g.api_key
    """
    return SqlQuery(sql=sql, params=where_params)


def _key_spend_select() -> str:
    return """
            COALESCE(SUM(spend), 0)::float AS spend,
            COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
            COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
            (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0))::bigint AS total_tokens,
            COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
            COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests,
            COALESCE(SUM(failed_requests), 0)::bigint AS failed_requests,
            COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
            COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens"""


def build_key_page_sql(scope: DailyActivityScope, *, offset: int, limit: int) -> SqlQuery:
    if not 1 <= limit <= constants.USAGE_KEY_PAGE_MAX:
        raise ValueError(f"limit must be between 1 and {constants.USAGE_KEY_PAGE_MAX}")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    where_clause, where_params = build_where_clause(scope)
    sentinel_param: Final = len(where_params) + 1
    limit_param: Final = sentinel_param + 1
    offset_param: Final = limit_param + 1
    sql: Final = f"""
        WITH ranked AS (
            SELECT api_key,{_key_spend_select()}, SUM(spend::numeric) AS rank_spend
            FROM "{PRISMA_TO_PG_TABLE[scope.table]}"
            WHERE {where_clause} AND api_key <> ${sentinel_param}
            GROUP BY api_key
        )
        SELECT (SELECT COUNT(*) FROM ranked)::bigint AS total_api_keys, page.*
        FROM (SELECT 1) AS one
        LEFT JOIN LATERAL (
            SELECT * FROM ranked
            ORDER BY rank_spend DESC, {_API_KEY_EXPR}
            LIMIT ${limit_param} OFFSET ${offset_param}
        ) AS page ON TRUE
    """
    return SqlQuery(sql=sql, params=(*where_params, PTU_SENTINEL_API_KEY, limit, offset))


def _user_spend_select() -> str:
    return """
            COALESCE(SUM(spend), 0)::float AS spend,
            COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
            COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
            (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0))::bigint AS total_tokens,
            COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
            COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests,
            COALESCE(SUM(failed_requests), 0)::bigint AS failed_requests"""


def build_user_page_sql(scope: DailyActivityScope, *, offset: int, limit: int) -> SqlQuery:
    if not 1 <= limit <= constants.USAGE_USER_PAGE_MAX:
        raise ValueError(f"limit must be between 1 and {constants.USAGE_USER_PAGE_MAX}")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    where_clause, where_params = build_where_clause(scope)
    limit_param: Final = len(where_params) + 1
    offset_param: Final = limit_param + 1
    group_expr: Final = f"NULLIF(\"{scope.entity_id_field}\", '')"
    sql: Final = f"""
        WITH ranked AS (
            SELECT {group_expr} AS user_id,{_user_spend_select()}, SUM(spend::numeric) AS rank_spend
            FROM "{PRISMA_TO_PG_TABLE[scope.table]}"
            WHERE {where_clause}
            GROUP BY {group_expr}
        )
        SELECT (SELECT COUNT(*) FROM ranked)::bigint AS total_users, page.*
        FROM (SELECT 1) AS one
        LEFT JOIN LATERAL (
            SELECT * FROM ranked
            ORDER BY rank_spend DESC, user_id ASC NULLS LAST
            LIMIT ${limit_param} OFFSET ${offset_param}
        ) AS page ON TRUE
    """
    return SqlQuery(sql=sql, params=(*where_params, limit, offset))


def _bounded_limit(limit: int, *, minimum: int = 1) -> None:
    if limit < minimum:
        raise ValueError(f"limit must be at least {minimum}")


def build_key_search_sql(scope: DailyActivityScope, *, search: str, limit: int) -> SqlQuery:
    _bounded_limit(limit)
    where_clause, where_params = build_where_clause(scope)
    search_param: Final = len(where_params) + 1
    sentinel_param: Final = search_param + 1
    limit_param: Final = sentinel_param + 1
    escaped: Final = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    sql: Final = f"""
        SELECT api_key,{_key_spend_select()}
        FROM "{PRISMA_TO_PG_TABLE[scope.table]}"
        WHERE {where_clause}
          AND api_key <> ${sentinel_param}
          AND (
            {_API_KEY_EXPR} ILIKE ${search_param} ESCAPE '\\'
            OR api_key IN (
                SELECT v.token FROM "LiteLLM_VerificationToken" v
                LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = v.user_id
                WHERE v.key_alias ILIKE ${search_param} ESCAPE '\\'
                   OR v.user_id ILIKE ${search_param} ESCAPE '\\'
                   OR u.user_email ILIKE ${search_param} ESCAPE '\\'
                UNION
                SELECT d.token FROM "LiteLLM_DeletedVerificationToken" d
                LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = d.user_id
                WHERE d.key_alias ILIKE ${search_param} ESCAPE '\\'
                   OR d.user_id ILIKE ${search_param} ESCAPE '\\'
                   OR u.user_email ILIKE ${search_param} ESCAPE '\\'
            )
          )
        GROUP BY api_key
        ORDER BY SUM(spend::numeric) DESC, {_API_KEY_EXPR}
        LIMIT ${limit_param}
    """
    return SqlQuery(sql=sql, params=(*where_params, f"%{escaped}%", PTU_SENTINEL_API_KEY, limit))


def build_model_top_keys_sql(
    scope: DailyActivityScope, *, model_group: str, by_model_group: bool, limit: int
) -> SqlQuery:
    _bounded_limit(limit)
    where_clause, where_params = build_where_clause(scope)
    model_param: Final = len(where_params) + 1
    sentinel_param: Final = model_param + 1
    limit_param: Final = sentinel_param + 1
    model_clause: Final = f"{_MODEL_GROUP_EXPR if by_model_group else _MODEL_EXPR} = ${model_param}"
    sql: Final = f"""
        SELECT api_key,{_key_spend_select()}
        FROM "{PRISMA_TO_PG_TABLE[scope.table]}"
        WHERE {where_clause} AND {model_clause} AND api_key <> ${sentinel_param}
        GROUP BY api_key
        ORDER BY SUM(spend::numeric) DESC, {_API_KEY_EXPR}
        LIMIT ${limit_param}
    """
    return SqlQuery(sql=sql, params=(*where_params, model_group, PTU_SENTINEL_API_KEY, limit))


def build_cache_leakage_keys_sql(scope: DailyActivityScope, *, limit: int) -> SqlQuery:
    _bounded_limit(limit)
    where_clause, where_params = build_where_clause(scope)
    sentinel_param: Final = len(where_params) + 1
    limit_param: Final = sentinel_param + 1
    sql: Final = f"""
        SELECT api_key,{_key_spend_select()}
        FROM "{PRISMA_TO_PG_TABLE[scope.table]}"
        WHERE {where_clause} AND api_key <> ${sentinel_param}
        GROUP BY api_key
        HAVING SUM(prompt_tokens) - SUM(cache_read_input_tokens) > 0
        ORDER BY SUM(prompt_tokens) - SUM(cache_read_input_tokens) DESC, {_API_KEY_EXPR}
        LIMIT ${limit_param}
    """
    return SqlQuery(sql=sql, params=(*where_params, PTU_SENTINEL_API_KEY, limit))


def build_export_sql(
    scope: DailyActivityScope,
    *,
    export_type: ExportType,
    after: ExportCursor | None,
    batch_size: int,
    include_metadata: bool = False,
) -> SqlQuery:
    _bounded_limit(batch_size)
    where_clause, where_params = build_where_clause(scope)
    group_key, output_key, user_fields, type_joins = _export_grouping(
        export_type, include_metadata=include_metadata, user_id=_export_user_id(scope.table)
    )
    grouping_keys: Final = (
        f"scoped.date, COALESCE(scoped.\"{scope.entity_id_field}\", '')",
        *((group_key,) if export_type is not ExportType.DAILY else ()),
    )
    entity_joins: Final = (
        ('LEFT JOIN "LiteLLM_TeamTable" tt ON tt.team_id = scoped.team_id',)
        if scope.table is DailyActivityTable.TEAM
        else ('LEFT JOIN "LiteLLM_OrganizationTable" ot ON ot.organization_id = scoped.organization_id',)
        if scope.table is DailyActivityTable.ORGANIZATION
        else ()
    )
    joins: Final = (*type_joins, *entity_joins)
    alias_expression: Final = (
        "MAX(tt.team_alias)"
        if scope.table is DailyActivityTable.TEAM
        else "MAX(ot.organization_alias)"
        if scope.table is DailyActivityTable.ORGANIZATION
        else "NULL::text"
    )
    parameter_indexes: Final = count(len(where_params) + 1)
    sentinel_param: Final = next(parameter_indexes) if export_type is not ExportType.DAILY else None
    cursor_indexes: Final = tuple(islice(parameter_indexes, 3)) if after is not None else ()
    limit_param: Final = next(parameter_indexes)
    cursor_clause, cursor_params = _export_cursor_clause(
        scope, after=after, cursor_indexes=cursor_indexes, group_key=group_key
    )
    sentinel_clause: Final = f" AND api_key <> ${sentinel_param}" if sentinel_param is not None else ""
    table: Final = PRISMA_TO_PG_TABLE[scope.table]
    flat_cost: Final = _ptu_flat_cost_select(scope.table, aggregate=False)
    sql: Final = f"""
        WITH scoped AS (
            SELECT * FROM "{table}"
            WHERE {where_clause}{sentinel_clause}
        )
        SELECT
            scoped.date,
            COALESCE(scoped."{scope.entity_id_field}", '') AS entity_id,
            {alias_expression} AS entity_alias,
            {output_key} AS api_key,
            {user_fields},
            {_MODEL_EXPR if export_type is ExportType.DAILY_WITH_MODELS else "NULL::text"} AS model,
            COALESCE(SUM(scoped.spend), 0)::float AS spend,
            {flat_cost} AS flat_cost,
            COALESCE(SUM(scoped.prompt_tokens), 0)::bigint AS prompt_tokens,
            COALESCE(SUM(scoped.completion_tokens), 0)::bigint AS completion_tokens,
            COALESCE(SUM(scoped.api_requests), 0)::bigint AS api_requests,
            COALESCE(SUM(scoped.successful_requests), 0)::bigint AS successful_requests,
            COALESCE(SUM(scoped.failed_requests), 0)::bigint AS failed_requests,
            COALESCE(SUM(scoped.cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
            COALESCE(SUM(scoped.cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens
        FROM scoped
        {" ".join(joins)}
        WHERE TRUE{cursor_clause}
        GROUP BY {", ".join(grouping_keys)}
        ORDER BY {", ".join(grouping_keys)}
        LIMIT ${limit_param}
    """
    return SqlQuery(
        sql=sql,
        params=(
            *where_params,
            *((PTU_SENTINEL_API_KEY,) if export_type is not ExportType.DAILY else ()),
            *cursor_params,
            batch_size,
        ),
    )


def _metadata_object_field(expression: str, redacted_keys: frozenset[str], alias: str) -> str:
    redacted: Final = " - ".join((expression, *(f"'{key}'" for key in sorted(redacted_keys))))
    return (
        f"COALESCE(MIN(CASE WHEN jsonb_typeof({expression}) = 'object' THEN ({redacted})::text END), '{{}}')::jsonb "
        f"AS {alias}"
    )


_EMPTY_KEY_METADATA_FIELD: Final = "'{}'::jsonb AS key_metadata"
_EMPTY_USER_METADATA_FIELD: Final = "'{}'::jsonb AS user_metadata"
_EMPTY_METADATA_FIELDS: Final = f", {_EMPTY_KEY_METADATA_FIELD}, {_EMPTY_USER_METADATA_FIELD}"
EXPORT_METADATA_DROPPED_KEYS: Final[frozenset[str]] = CALLBACK_CONFIG_METADATA_SLOTS | SCIM_DIRECTORY_METADATA_KEYS
_USER_METADATA_FIELD: Final = _metadata_object_field("u.metadata", EXPORT_METADATA_DROPPED_KEYS, "user_metadata")
_KEY_METADATA_FIELD: Final = _metadata_object_field(
    "COALESCE(vt.metadata, dvt.metadata)", EXPORT_METADATA_DROPPED_KEYS, "key_metadata"
)


def _export_user_id(table: DailyActivityTable) -> str:
    token_owner: Final = "COALESCE(vt.user_id, dvt.user_id)"
    if table is not DailyActivityTable.USER:
        return token_owner
    return (
        f"CASE WHEN NULLIF({token_owner}, '') IS NOT NULL AND NULLIF(scoped.user_id, '') IS NOT NULL "
        f"THEN scoped.user_id ELSE {token_owner} END"
    )


def _export_grouping(
    export_type: ExportType, *, include_metadata: bool, user_id: str
) -> tuple[str, str, str, tuple[str, ...]]:
    key_metadata: Final = _KEY_METADATA_FIELD if include_metadata else _EMPTY_KEY_METADATA_FIELD
    user_metadata: Final = _USER_METADATA_FIELD if include_metadata else _EMPTY_USER_METADATA_FIELD
    if export_type is ExportType.DAILY:
        return (
            "''",
            "NULL::text",
            "NULL::text AS key_alias, NULL::text AS user_id, NULL::text AS user_email" + _EMPTY_METADATA_FIELDS,
            (),
        )
    if export_type is ExportType.DAILY_WITH_KEYS:
        return (
            _API_KEY_EXPR,
            _API_KEY_EXPR,
            "MAX(CASE WHEN scoped.api_key = '' THEN 'Unattributed' "
            "ELSE COALESCE(vt.key_alias, dvt.key_alias) END) AS key_alias, "
            f"MAX({user_id}) AS user_id, MAX(u.user_email) AS user_email, "
            f"{key_metadata}, {user_metadata}",
            (
                "LEFT JOIN \"LiteLLM_VerificationToken\" vt ON vt.token = scoped.api_key AND scoped.api_key <> ''",
                """LEFT JOIN LATERAL (
                    SELECT key_alias, user_id, metadata
                    FROM "LiteLLM_DeletedVerificationToken"
                    WHERE token = scoped.api_key
                    ORDER BY deleted_at DESC
                    LIMIT 1
                ) dvt ON vt.token IS NULL AND scoped.api_key <> ''""",
                f'LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = {user_id}',
            ),
        )
    if export_type is ExportType.DAILY_WITH_MODELS:
        return (
            _MODEL_EXPR,
            "NULL::text",
            "NULL::text AS key_alias, NULL::text AS user_id, NULL::text AS user_email" + _EMPTY_METADATA_FIELDS,
            (),
        )
    if export_type is ExportType.DAILY_WITH_USERS:
        return (
            f"COALESCE({user_id}, '')",
            "NULL::text",
            f"NULL::text AS key_alias, MAX({user_id}) AS user_id, "
            f"MAX(u.user_email) AS user_email, {_EMPTY_KEY_METADATA_FIELD}, {user_metadata}",
            (
                'LEFT JOIN "LiteLLM_VerificationToken" vt ON vt.token = scoped.api_key',
                """LEFT JOIN LATERAL (
                    SELECT key_alias, user_id, metadata
                    FROM "LiteLLM_DeletedVerificationToken"
                    WHERE token = scoped.api_key
                    ORDER BY deleted_at DESC
                    LIMIT 1
                ) dvt ON vt.token IS NULL""",
                f'LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = {user_id}',
            ),
        )
    assert_never(export_type)
    raise AssertionError("unreachable")


def _export_cursor_clause(
    scope: DailyActivityScope,
    *,
    after: ExportCursor | None,
    cursor_indexes: tuple[int, ...],
    group_key: str,
) -> tuple[str, tuple[object, ...]]:
    if after is None:
        return "", ()
    first_cursor_index: Final = cursor_indexes[0]
    clause: Final = (
        f""" AND (scoped.date, COALESCE(scoped."{scope.entity_id_field}", ''), {group_key}) """
        f"> (${first_cursor_index}, ${cursor_indexes[1]}, ${cursor_indexes[2]})"
    )
    return clause, (after.date, after.entity_id, after.group_key)


# The user and team rollups do not store both IDs together. Attribute a key-day
# only when the ledger records one user and one team covering the full key-day.
BATCH_DAILY_USER_SPEND_SQL: Final = """
    WITH user_days AS (
        SELECT user_id, date, api_key,
               SUM(spend::numeric) AS spend, SUM(api_requests) AS api_requests
        FROM "LiteLLM_DailyUserSpend"
        WHERE user_id = ANY($1::text[]) AND date BETWEEN $2 AND $3
        GROUP BY user_id, date, api_key
    ), attributed AS (
        SELECT u.user_id, u.spend,
               CASE WHEN u.api_key <> '' AND u.api_requests > 0 AND NOT EXISTS (
                   SELECT 1 FROM "LiteLLM_DailyUserSpend" other
                   WHERE other.api_key = u.api_key AND other.date = u.date
                     AND other.user_id IS DISTINCT FROM u.user_id
               ) THEN (
                   SELECT MIN(t.team_id) FROM "LiteLLM_DailyTeamSpend" t
                   WHERE t.api_key = u.api_key AND t.date = u.date AND t.team_id IS NOT NULL
                   HAVING COUNT(DISTINCT t.team_id) = 1
                       AND SUM(t.api_requests) = u.api_requests
                       AND ABS(SUM(t.spend::numeric) - u.spend) <= 0.000000001
               ) END AS team_id
        FROM user_days u
    )
    SELECT user_id, team_id, SUM(spend)::double precision AS spend
    FROM attributed
    GROUP BY user_id, team_id
    ORDER BY user_id, team_id NULLS LAST
    LIMIT $4 OFFSET $5
"""
