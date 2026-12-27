INSERT INTO "LiteLLM_ManagedObjectTable" AS r ("unified_object_id", "model_object_id", "file_purpose", "created_by", "team_id", "org_id", "api_key", "request_tags", "end_user_id", "file_object", "updated_by", "status", "creator_billing_context", "batch_processed", "id", "updated_at")
SELECT v."unified_object_id",
        v."model_object_id",
        v."file_purpose",
        v."created_by",
        v."team_id",
        v."org_id",
        v."api_key",
        CASE WHEN $1::jsonb ? 'request_tags' THEN ($1::jsonb ->> 'request_tags')::jsonb ELSE '[]'::jsonb END,
        v."end_user_id",
        ($1::jsonb ->> 'file_object')::jsonb,
        v."updated_by",
        v."status",
        ($1::jsonb ->> 'creator_billing_context')::jsonb,
        CASE WHEN $1::jsonb ? 'batch_processed' THEN v."batch_processed" ELSE false END,
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_ManagedObjectTable", $1::jsonb) AS v
ON CONFLICT ("unified_object_id") DO UPDATE
SET ("file_object", "updated_by", "status", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'file_object' THEN ($2::jsonb ->> 'file_object')::jsonb ELSE r."file_object" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        CASE WHEN $2::jsonb ? 'status' THEN v."status" ELSE r."status" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_ManagedObjectTable", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
