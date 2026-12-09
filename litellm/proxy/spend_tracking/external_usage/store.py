import json
from collections.abc import Mapping
from dataclasses import asdict
from datetime import date, timedelta
from typing import TYPE_CHECKING, Final

from .sources import Provider, Usage

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_ADMIN: Final = "external_usage_admin"
_OTEL: Final = "external_usage_otel"

_WRITE_DAILY_USAGE: Final = """
WITH incoming AS (
    SELECT usage.*, COALESCE($6::jsonb ->> lower(trim(usage.email)), lower(trim(usage.email))) AS user_id
    FROM jsonb_to_recordset($1::jsonb) AS usage(
        email text, model text, spend double precision, input_tokens bigint, output_tokens bigint,
        cache_read_tokens bigint, cache_write_tokens bigint, requests bigint
    )
    WHERE trim(usage.email) <> ''
), totals AS (
    SELECT user_id, model, sum(spend) AS spend,
           sum(input_tokens) AS prompt_tokens, sum(output_tokens) AS completion_tokens,
           sum(cache_read_tokens) AS cache_read_input_tokens,
           sum(cache_write_tokens) AS cache_creation_input_tokens,
           sum(requests) AS api_requests
    FROM incoming GROUP BY user_id, model
), removed_provisional AS (
    DELETE FROM "LiteLLM_DailyUserSpend" AS old USING totals
    WHERE NOT $5::boolean AND old.endpoint = 'external_usage_otel'
      AND old.user_id = totals.user_id AND old.model = totals.model
      AND old.date = $2 AND old.custom_llm_provider = $3
)
INSERT INTO "LiteLLM_DailyUserSpend" AS daily (
    id, user_id, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint,
    spend, prompt_tokens, completion_tokens, cache_read_input_tokens, cache_creation_input_tokens,
    api_requests, successful_requests, updated_at
)
SELECT gen_random_uuid()::text, user_id, $2, '', model, $3, '', $4,
       spend, prompt_tokens, completion_tokens, cache_read_input_tokens, cache_creation_input_tokens,
       api_requests, api_requests, now()
FROM totals
WHERE NOT $5 OR NOT EXISTS (
    SELECT 1 FROM "LiteLLM_DailyUserSpend" AS admin
    WHERE admin.user_id = totals.user_id AND admin.model = totals.model
      AND admin.date = $2 AND admin.custom_llm_provider = $3 AND admin.endpoint = 'external_usage_admin'
)
ON CONFLICT (user_id, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint)
DO UPDATE SET
    spend = CASE WHEN $5 THEN daily.spend ELSE 0 END + EXCLUDED.spend,
    prompt_tokens = CASE WHEN $5 THEN daily.prompt_tokens ELSE 0 END + EXCLUDED.prompt_tokens,
    completion_tokens = CASE WHEN $5 THEN daily.completion_tokens ELSE 0 END + EXCLUDED.completion_tokens,
    cache_read_input_tokens =
        CASE WHEN $5 THEN daily.cache_read_input_tokens ELSE 0 END + EXCLUDED.cache_read_input_tokens,
    cache_creation_input_tokens =
        CASE WHEN $5 THEN daily.cache_creation_input_tokens ELSE 0 END + EXCLUDED.cache_creation_input_tokens,
    api_requests = CASE WHEN $5 THEN daily.api_requests ELSE 0 END + EXCLUDED.api_requests,
    successful_requests = CASE WHEN $5 THEN daily.successful_requests ELSE 0 END + EXCLUDED.successful_requests,
    updated_at = now()
"""


async def write_daily_usage(
    prisma: "PrismaClient",
    provider: Provider,
    day: date,
    usage: tuple[Usage, ...],
    *,
    user_mapping: Mapping[str, str],
    provisional: bool = False,
) -> int:
    if not usage:
        return 0
    async with prisma.tx() as tx:
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", f"external_usage:{provider}:{day}"
        )
        return await tx.execute_raw(
            _WRITE_DAILY_USAGE,
            json.dumps(tuple(asdict(row) for row in usage)),
            day.isoformat(),
            provider,
            _OTEL if provisional else _ADMIN,
            provisional,
            json.dumps({email.strip().lower(): user_id for email, user_id in user_mapping.items()}),
        )


def pull_days(today: date, lookback_days: int) -> tuple[date, ...]:
    return tuple(today - timedelta(days=offset) for offset in range(1, lookback_days + 1))
