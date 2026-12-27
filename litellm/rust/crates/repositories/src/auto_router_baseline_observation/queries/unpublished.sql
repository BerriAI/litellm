SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS present FROM "LiteLLM_AutoRouterBaselineObservation" AS observation WHERE scope=$1 AND publication IS NULL AND NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogs" AS log WHERE log.request_id=observation.request_id) LIMIT 1
) AS result
