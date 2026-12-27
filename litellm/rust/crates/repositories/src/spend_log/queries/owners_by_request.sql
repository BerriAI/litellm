SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT "user", team_id
FROM "LiteLLM_SpendLogs"
WHERE request_id = $1::text
) AS result
