SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedObjectTable" AS r
WHERE ($1::boolean OR r.created_by = $2::text OR r.team_id = $3::text)
  AND r.file_purpose = 'batch' AND r.model_object_id LIKE $4 || '%'
  AND ($5::timestamptz IS NULL OR CASE WHEN $7::boolean THEN
      (r.created_at, r.unified_object_id) > ($5 AT TIME ZONE 'UTC', $6::text)
    ELSE (r.created_at, r.unified_object_id) < ($5 AT TIME ZONE 'UTC', $6::text) END)
ORDER BY CASE WHEN $7 THEN r.created_at END ASC, CASE WHEN $7 THEN r.unified_object_id END ASC,
         r.created_at DESC, r.unified_object_id DESC LIMIT $8
