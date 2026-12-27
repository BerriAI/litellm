UPDATE "LiteLLM_ClaudeCodePluginTable" AS r
SET ("version", "description", "manifest_json", "files_json", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'version' THEN v."version" ELSE r."version" END,
        CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'manifest_json' THEN v."manifest_json" ELSE r."manifest_json" END,
        CASE WHEN $2::jsonb ? 'files_json' THEN v."files_json" ELSE r."files_json" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_ClaudeCodePluginTable", $2::jsonb) AS v
)
WHERE r."id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
