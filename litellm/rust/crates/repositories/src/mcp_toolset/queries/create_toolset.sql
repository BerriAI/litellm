INSERT INTO "LiteLLM_MCPToolsetTable" AS r ("toolset_id", "toolset_name", "description", "tools", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'toolset_id' THEN v."toolset_id" ELSE gen_random_uuid()::text END,
        v."toolset_name",
        v."description",
        CASE WHEN $1::jsonb ? 'tools' THEN ($1::jsonb ->> 'tools')::jsonb ELSE '[]'::jsonb END,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_MCPToolsetTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'tools', r."tools"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
