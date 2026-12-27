UPDATE "LiteLLM_ClaudeCodePluginTable" AS r
SET "enabled" = $2,
    "updated_at" = ($3::timestamptz AT TIME ZONE 'UTC')
WHERE r."name" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
