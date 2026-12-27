SELECT to_jsonb(r) || jsonb_build_object(
    'content', replace(encode(r."content", 'base64'), E'\n', '')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ClaudeCodePluginUpload" AS r
WHERE r."plugin_name" = $1 AND EXISTS (
  SELECT 1 FROM "LiteLLM_ClaudeCodePluginTable" p
  WHERE p."name" = r."plugin_name" AND p."id" = $2
    AND p."manifest_json" IS NOT DISTINCT FROM $3 AND p."enabled" = $4
)
LIMIT 1
