from collections.abc import Sequence
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, TypeAdapter

from litellm.proxy.utils import PrismaClient, query_raw_within_statement_timeout
from litellm.types.llms.base import LiteLLMBaseModel

UsageClient: TypeAlias = Literal["claude-code", "claude-desktop"]

_DESKTOP: Final = r"^claude[-_ ]desktop\y|^claude-cli/[^[:space:]]+[[:space:]]+\(([^)]*,[[:space:]]*)?claude-desktop-3p[[:space:]]*[,)]"
_CODE: Final = r"^(claude-code|claude_code|claude-user)\y|^claude-cli/[^[:space:]]+[[:space:]]+\(([^)]*,[[:space:]]*)?cli[[:space:]]*[,)]"
_AGENT_PREFIX: Final = r"^user[- ]agent:[[:space:]]*"


class ClientUsageGroup(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    model: str
    model_group: str
    provider: str
    spend: float
    guardrail_spend: float
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    api_requests: int
    successful_requests: int
    failed_requests: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    cache_available: bool
    total_response_time_ms: int
    timed_requests: int


_GROUPS: Final = TypeAdapter(tuple[ClientUsageGroup, ...])


def _cache_tokens_sql(*paths: str) -> str:
    values: Final = (
        *(f"metadata #> '{{additional_usage_values,{path}}}'" for path in paths),
        *(f"metadata #> '{{usage_object,{path}}}'" for path in paths),
    )
    return (
        "COALESCE("
        + ", ".join(
            f"CASE WHEN jsonb_typeof({value}) = 'number' AND ({value})::numeric >= 0 THEN ({value})::numeric END"
            for value in values
        )
        + ")"
    )


_CACHE_READ: Final = _cache_tokens_sql(
    "cache_read_input_tokens", "prompt_tokens_details,cached_tokens", "input_tokens_details,cached_tokens"
)
_CACHE_WRITE: Final = _cache_tokens_sql(
    "cache_creation_input_tokens",
    "prompt_tokens_details,cache_creation_tokens",
    "prompt_tokens_details,cache_write_tokens",
    "input_tokens_details,cache_creation_tokens",
    "input_tokens_details,cache_write_tokens",
)

_CLIENT_CANDIDATES: Final = """
    SELECT metadata->>'user_agent' AS agent
    UNION ALL
    SELECT tag FROM jsonb_array_elements_text(
        CASE jsonb_typeof(request_tags)
            WHEN 'array' THEN request_tags
            WHEN 'string' THEN jsonb_build_array(request_tags)
            ELSE '[]'::jsonb
        END
    ) tags(tag) WHERE ltrim(tag) ~* '^user[- ]agent:'
    UNION ALL
    SELECT CASE WHEN ltrim(key) ~* '^user[- ]agent:' THEN key ELSE value #>> '{}' END
    FROM jsonb_each(CASE WHEN jsonb_typeof(request_tags) = 'object' THEN request_tags ELSE '{}'::jsonb END)
    WHERE ltrim(key) ~* '^user[- ]agent:'
       OR (lower(btrim(key)) IN ('user-agent', 'user agent') AND jsonb_typeof(value) = 'string')
"""

_GUARDRAIL_SPEND: Final = """
    LEAST(GREATEST(spend, 0), COALESCE((
        SELECT SUM(GREATEST((entry->>'guardrail_cost')::double precision, 0))
        FROM jsonb_array_elements(CASE jsonb_typeof(metadata->'guardrail_information')
            WHEN 'array' THEN metadata->'guardrail_information'
            WHEN 'object' THEN jsonb_build_array(metadata->'guardrail_information')
            ELSE '[]'::jsonb
        END) AS guardrails(entry)
        WHERE jsonb_typeof(entry->'guardrail_cost') = 'number'
          AND entry->'guardrail_cost_in_spend' IS DISTINCT FROM 'false'::jsonb
    ), 0))
"""


async def read_client_usage_groups(
    prisma_client: PrismaClient,
    conditions: Sequence[str],
    params: Sequence[object],
    *,
    client: UsageClient,
    timezone_name: str,
) -> tuple[ClientUsageGroup, ...]:
    zone: Final = len(params) + 1
    prefix: Final = zone + 1
    desktop: Final = prefix + 1
    code: Final = desktop + 1
    where: Final = " AND ".join(conditions)
    sql: Final = f"""
        WITH matching AS (
            SELECT (("startTime" AT TIME ZONE 'UTC') AT TIME ZONE ${zone})::date::text AS date,
                   COALESCE(model, '') AS model, COALESCE(model_group, '') AS model_group,
                   COALESCE(custom_llm_provider, '') AS provider, spend, total_tokens, prompt_tokens,
                   completion_tokens, COALESCE(status, metadata->>'status') AS outcome, request_duration_ms,
                   {_CACHE_READ} AS cache_read, {_CACHE_WRITE} AS cache_write, {_GUARDRAIL_SPEND} AS guardrail_spend
            FROM "LiteLLM_SpendLogs"
            WHERE {where} AND (
                SELECT CASE WHEN bool_or(agent ~* ${desktop}) THEN 'claude-desktop'
                            WHEN bool_or(agent ~* ${code}) THEN 'claude-code' END
                FROM (
                    SELECT regexp_replace(ltrim(agent), ${prefix}, '', 'i') AS agent
                    FROM ({_CLIENT_CANDIDATES}) AS candidates
                ) AS normalized
            ) = ${code + 1}
        )
        SELECT date, model, model_group, provider, SUM(spend) AS spend, SUM(guardrail_spend) AS guardrail_spend,
               SUM(total_tokens) AS total_tokens, SUM(prompt_tokens) AS prompt_tokens,
               SUM(completion_tokens) AS completion_tokens, COUNT(*) AS api_requests,
               COUNT(*) FILTER (WHERE outcome = 'success') AS successful_requests,
               COUNT(*) FILTER (WHERE outcome = 'failure') AS failed_requests,
               COALESCE(SUM(cache_read), 0) AS cache_read_input_tokens,
               COALESCE(SUM(cache_write), 0) AS cache_creation_input_tokens,
               bool_and(cache_read IS NOT NULL AND cache_write IS NOT NULL) AS cache_available,
               COALESCE(SUM(request_duration_ms) FILTER (WHERE outcome = 'success'), 0) AS total_response_time_ms,
               COUNT(request_duration_ms) FILTER (WHERE outcome = 'success') AS timed_requests
        FROM matching
        GROUP BY date, model, model_group, provider
        ORDER BY date, model, model_group, provider
    """
    rows: Final = await query_raw_within_statement_timeout(
        prisma_client, sql, *params, timezone_name, _AGENT_PREFIX, _DESKTOP, _CODE, client, what="Client usage"
    )
    return _GROUPS.validate_python(rows)
