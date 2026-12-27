UPDATE "LiteLLM_ManagedVectorStoresTable" AS r
SET "vector_store_metadata" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."vector_store_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'vector_store_metadata', r."vector_store_metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'litellm_params', r."litellm_params"::text
) AS "row!: crate::RawJson"
