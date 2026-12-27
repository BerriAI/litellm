SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT enabled, alerts_used FROM "LiteLLM_PerformanceAlertState" WHERE id = 1 FOR UPDATE
) AS result
