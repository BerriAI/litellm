INSERT INTO "LiteLLM_DailyGuardrailMetrics" AS d (
    guardrail_id, date, requests_evaluated, passed_count, blocked_count, flagged_count, total_latency_ms, latency_count, created_at, updated_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC')
ON CONFLICT (guardrail_id, date) DO UPDATE SET
    requests_evaluated = d.requests_evaluated + EXCLUDED.requests_evaluated,
    passed_count = d.passed_count + EXCLUDED.passed_count,
    blocked_count = d.blocked_count + EXCLUDED.blocked_count,
    flagged_count = d.flagged_count + EXCLUDED.flagged_count,
    total_latency_ms = d.total_latency_ms + EXCLUDED.total_latency_ms,
    latency_count = d.latency_count + EXCLUDED.latency_count,
    updated_at = EXCLUDED.updated_at
