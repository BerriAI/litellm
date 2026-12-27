UPDATE "LiteLLM_ManagedObjectTable" AS r
SET "unified_object_id" = $2,
    "file_object" = $3,
    "updated_by" = $4,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."model_object_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
