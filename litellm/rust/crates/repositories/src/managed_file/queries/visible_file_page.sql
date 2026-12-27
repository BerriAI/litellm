SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_file_ids', COALESCE(to_jsonb(r."flat_model_file_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedFileTable" AS r
WHERE ($1::boolean OR r.created_by = $2::text OR r.team_id = $3::text)
  AND ($4::text[] IS NULL OR r.model_mappings ?| $4 OR r.storage_backend IS NOT NULL)
  AND ($5::text IS NULL OR CASE WHEN $6::boolean THEN
    (r.created_at, r.unified_file_id) > (SELECT created_at, unified_file_id FROM "LiteLLM_ManagedFileTable" WHERE unified_file_id = $5)
  ELSE
    (r.created_at, r.unified_file_id) < (SELECT created_at, unified_file_id FROM "LiteLLM_ManagedFileTable" WHERE unified_file_id = $5)
  END)
ORDER BY CASE WHEN $6 THEN r.created_at END ASC, CASE WHEN $6 THEN r.unified_file_id END ASC,
         r.created_at DESC, r.unified_file_id DESC LIMIT $7
