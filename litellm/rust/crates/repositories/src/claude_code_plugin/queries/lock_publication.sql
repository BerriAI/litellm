SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT id FROM "LiteLLM_ClaudeCodePluginTable" WHERE name = $1 FOR UPDATE
) AS result
