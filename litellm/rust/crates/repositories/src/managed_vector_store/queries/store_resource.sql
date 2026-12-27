INSERT INTO "LiteLLM_ManagedVectorStoreTable" AS r ("id", "unified_resource_id", "resource_object", "model_mappings", "flat_model_resource_ids", "storage_backend", "storage_url", "created_at", "created_by", "team_id", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'id' THEN v."id" ELSE gen_random_uuid()::text END,
        v."unified_resource_id",
        ($1::jsonb ->> 'resource_object')::jsonb,
        ($1::jsonb ->> 'model_mappings')::jsonb,
        CASE WHEN $1::jsonb ? 'flat_model_resource_ids' THEN v."flat_model_resource_ids" ELSE '{}' END,
        v."storage_backend",
        v."storage_url",
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        v."team_id",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_ManagedVectorStoreTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'resource_object', r."resource_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_resource_ids', COALESCE(to_jsonb(r."flat_model_resource_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
