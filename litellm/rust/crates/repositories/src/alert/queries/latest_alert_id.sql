SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT COALESCE(MAX(id), 0) AS id FROM "LiteLLM_Alert"
) AS result
