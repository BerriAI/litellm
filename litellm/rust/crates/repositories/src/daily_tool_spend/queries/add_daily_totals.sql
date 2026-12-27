INSERT INTO "LiteLLM_DailyToolSpend" AS d (date, tool_name, spend, total_tokens, request_count, updated_at)
SELECT date, tool_name, spend, total_tokens, request_count, NOW() AT TIME ZONE 'UTC'
FROM jsonb_populate_recordset(NULL::"LiteLLM_DailyToolSpend", $1)
ORDER BY date, tool_name
ON CONFLICT (date, tool_name) DO UPDATE SET
    spend = d.spend + EXCLUDED.spend,
    total_tokens = d.total_tokens + EXCLUDED.total_tokens,
    request_count = d.request_count + EXCLUDED.request_count,
    updated_at = EXCLUDED.updated_at
