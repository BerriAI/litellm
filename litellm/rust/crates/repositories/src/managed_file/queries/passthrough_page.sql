SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'model_mappings', r."model_mappings"::text,
    'flat_model_file_ids', COALESCE(to_jsonb(r."flat_model_file_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedFileTable" AS r
WHERE ($1::boolean OR r.created_by = $2::text OR r.team_id = $3::text)
  AND $4::text = ANY(r.flat_model_file_ids)
  AND ($5::timestamptz IS NULL OR CASE WHEN $7::boolean THEN
      (r.created_at, r.unified_file_id) > ($5 AT TIME ZONE 'UTC', $6::text)
    ELSE (r.created_at, r.unified_file_id) < ($5 AT TIME ZONE 'UTC', $6::text) END)
ORDER BY CASE WHEN $7 THEN r.created_at END ASC, CASE WHEN $7 THEN r.unified_file_id END ASC,
         r.created_at DESC, r.unified_file_id DESC LIMIT $8
