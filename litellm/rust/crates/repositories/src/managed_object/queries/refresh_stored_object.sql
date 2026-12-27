UPDATE "LiteLLM_ManagedObjectTable" AS r
SET ("file_object", "updated_by", "status", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'file_object' THEN ($2::jsonb ->> 'file_object')::jsonb ELSE r."file_object" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        CASE WHEN $2::jsonb ? 'status' THEN v."status" ELSE r."status" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_ManagedObjectTable", $2::jsonb) AS v
)
WHERE r."unified_object_id" = $1
