SELECT to_jsonb(r) || jsonb_build_object(
    'published_at', to_char(r."published_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'content', replace(encode(r."content", 'base64'), E'\n', '')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ClaudeCodePluginVersion" AS r
WHERE r."id" = $1 AND r."plugin_id" = $2 AND EXISTS (
  SELECT 1 FROM "LiteLLM_ClaudeCodePluginTable" p WHERE p."id" = r."plugin_id" AND p."enabled" = $3
)
LIMIT 1
