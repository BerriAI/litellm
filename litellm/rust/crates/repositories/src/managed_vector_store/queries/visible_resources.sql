SELECT to_jsonb(r) || jsonb_build_object(
    'resource_object', r."resource_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_resource_ids', COALESCE(to_jsonb(r."flat_model_resource_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedVectorStoreTable" AS r
WHERE ($1::bool OR r.created_by = $2 OR r.team_id = $3)
    AND ($4::text IS NULL OR r.id > $4)
    AND ($5::jsonb IS NULL OR to_jsonb(r) @> $5)
ORDER BY r.created_at DESC
LIMIT $6
