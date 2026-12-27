SELECT to_jsonb(r) || jsonb_build_object(
    'latency_count', r.latency_count, 'total_latency_ms', r.total_latency_ms,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_DailyGuardrailMetrics" AS r
WHERE r."guardrail_id" = $1
LIMIT 1
