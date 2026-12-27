SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT end_user FROM "LiteLLM_SpendLogs"
) AS result
