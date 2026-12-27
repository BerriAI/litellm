INSERT INTO "LiteLLM_ClaudeCodePluginTable" AS r ("version", "description", "manifest_json", "files_json", "updated_at", "name", "created_by", "id")
SELECT v."version",
        v."description",
        v."manifest_json",
        CASE WHEN $1::jsonb ? 'files_json' THEN v."files_json" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."name",
        v."created_by",
        gen_random_uuid()::text
FROM jsonb_populate_record(NULL::"LiteLLM_ClaudeCodePluginTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
