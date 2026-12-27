SELECT to_jsonb(r) || jsonb_build_object(
    'vector_store_metadata', r."vector_store_metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'litellm_params', r."litellm_params"::text
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedVectorStoresTable" AS r
WHERE r."vector_store_name" IS NOT DISTINCT FROM $1
ORDER BY r."created_at" DESC
