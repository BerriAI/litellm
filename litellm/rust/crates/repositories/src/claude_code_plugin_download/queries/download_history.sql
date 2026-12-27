SELECT to_jsonb(r) || jsonb_build_object(
    'downloaded_at', to_char(r."downloaded_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ClaudeCodePluginDownload" AS r
WHERE r."plugin_id" = $1 AND ($2::bigint IS NULL OR r."id" < $2)
ORDER BY r."id" DESC LIMIT $3
