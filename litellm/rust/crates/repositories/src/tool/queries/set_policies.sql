INSERT INTO "LiteLLM_ToolTable" AS r ("tool_id", "tool_name", "input_policy", "output_policy", "created_by", "updated_by", "created_at", "updated_at")
SELECT CASE WHEN $1::jsonb ? 'tool_id' THEN v."tool_id" ELSE gen_random_uuid()::text END,
        v."tool_name",
        CASE WHEN $1::jsonb ? 'input_policy' THEN v."input_policy" ELSE 'untrusted' END,
        CASE WHEN $1::jsonb ? 'output_policy' THEN v."output_policy" ELSE 'untrusted' END,
        v."created_by",
        v."updated_by",
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_ToolTable", $1::jsonb) AS v
ON CONFLICT ("tool_name") DO UPDATE
SET ("input_policy", "output_policy", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'input_policy' THEN v."input_policy" ELSE r."input_policy" END,
        CASE WHEN $2::jsonb ? 'output_policy' THEN v."output_policy" ELSE r."output_policy" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_ToolTable", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'assignments', r."assignments"::text,
    'last_used_at', to_char(r."last_used_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
