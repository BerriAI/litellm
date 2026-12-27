UPDATE "LiteLLM_MCPToolsetTable" AS r
SET ("toolset_name", "description", "tools", "updated_at", "updated_by") = (
    SELECT CASE WHEN $2::jsonb ? 'toolset_name' THEN v."toolset_name" ELSE r."toolset_name" END,
        CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'tools' THEN ($2::jsonb ->> 'tools')::jsonb ELSE r."tools" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END
    FROM jsonb_populate_record(NULL::"LiteLLM_MCPToolsetTable", $2::jsonb) AS v
)
WHERE r."toolset_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'tools', r."tools"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
