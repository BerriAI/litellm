INSERT INTO "LiteLLM_ManagedObjectTable" AS r ("unified_object_id", "model_object_id", "file_object", "file_purpose", "created_by", "updated_by", "id", "updated_at")
SELECT v."unified_object_id",
        v."model_object_id",
        ($1::jsonb ->> 'file_object')::jsonb,
        v."file_purpose",
        v."created_by",
        v."updated_by",
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_ManagedObjectTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
