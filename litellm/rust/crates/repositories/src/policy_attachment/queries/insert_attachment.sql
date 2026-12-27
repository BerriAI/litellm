INSERT INTO "LiteLLM_PolicyAttachmentTable" AS r ("attachment_id", "policy_name", "scope", "teams", "keys", "models", "tags", "priority", "is_default", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'attachment_id' THEN v."attachment_id" ELSE gen_random_uuid()::text END,
        v."policy_name",
        v."scope",
        CASE WHEN $1::jsonb ? 'teams' THEN v."teams" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'keys' THEN v."keys" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'models' THEN v."models" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'tags' THEN v."tags" ELSE '{}' END,
        v."priority",
        CASE WHEN $1::jsonb ? 'is_default' THEN v."is_default" ELSE false END,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_PolicyAttachmentTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'teams', COALESCE(to_jsonb(r."teams"), '[]'::jsonb),
    'keys', COALESCE(to_jsonb(r."keys"), '[]'::jsonb),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'tags', COALESCE(to_jsonb(r."tags"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
