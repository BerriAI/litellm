SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_file_ids', COALESCE(to_jsonb(r."flat_model_file_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedFileTable" AS r
WHERE ($1::boolean OR r.created_by = $2::text OR r.team_id = $3::text) AND r.flat_model_file_ids && $4::text[]
