SELECT to_jsonb(r) || jsonb_build_object(
    'content', replace(encode(r."content", 'base64'), E'\n', '')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ClaudeCodePluginUpload" AS r
WHERE r."plugin_name" = $1
