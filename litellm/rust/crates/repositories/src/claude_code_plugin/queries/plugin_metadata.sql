SELECT to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ClaudeCodePluginTable" AS r
WHERE ($1::boolean IS NULL OR r."enabled" = $1) AND ($2::text IS NULL OR r."name" > $2)
ORDER BY r."name" ASC LIMIT $3
