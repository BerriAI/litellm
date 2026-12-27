SELECT to_jsonb(r) || jsonb_build_object(
    'resource_object', r."resource_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_resource_ids', COALESCE(to_jsonb(r."flat_model_resource_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedVectorStoreTable" AS r
WHERE r."unified_resource_id" = $1
LIMIT 1
