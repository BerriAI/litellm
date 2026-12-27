SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS present FROM "LiteLLM_AutoRouterBaselineObservation" WHERE scope = $1 AND revision > $2::bigint AND started_at <= $3::float8 LIMIT 1
) AS result
