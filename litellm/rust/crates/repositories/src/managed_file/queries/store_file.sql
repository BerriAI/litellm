INSERT INTO "LiteLLM_ManagedFileTable" AS r ("unified_file_id", "created_by", "team_id", "model_mappings", "flat_model_file_ids", "file_object", "updated_by", "storage_backend", "storage_url", "id", "updated_at")
SELECT v."unified_file_id",
        v."created_by",
        v."team_id",
        ($1::jsonb ->> 'model_mappings')::jsonb,
        CASE WHEN $1::jsonb ? 'flat_model_file_ids' THEN v."flat_model_file_ids" ELSE '{}' END,
        ($1::jsonb ->> 'file_object')::jsonb,
        v."updated_by",
        v."storage_backend",
        v."storage_url",
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_ManagedFileTable", $1::jsonb) AS v
ON CONFLICT ("unified_file_id") DO UPDATE
SET ("model_mappings", "flat_model_file_ids", "file_object", "updated_by", "storage_backend", "storage_url", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'model_mappings' THEN ($2::jsonb ->> 'model_mappings')::jsonb ELSE r."model_mappings" END,
        CASE WHEN $2::jsonb ? 'flat_model_file_ids' THEN v."flat_model_file_ids" ELSE r."flat_model_file_ids" END,
        CASE WHEN $2::jsonb ? 'file_object' THEN ($2::jsonb ->> 'file_object')::jsonb ELSE r."file_object" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        CASE WHEN $2::jsonb ? 'storage_backend' THEN v."storage_backend" ELSE r."storage_backend" END,
        CASE WHEN $2::jsonb ? 'storage_url' THEN v."storage_url" ELSE r."storage_url" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_ManagedFileTable", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_file_ids', COALESCE(to_jsonb(r."flat_model_file_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
