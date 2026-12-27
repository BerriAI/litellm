SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS present FROM "LiteLLM_MemoryTable" WHERE key=$1 AND scope='agent'
) AS result
