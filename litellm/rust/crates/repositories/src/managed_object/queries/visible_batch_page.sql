SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedObjectTable" AS r
WHERE ($1::boolean OR r.created_by = $2::text OR r.team_id = $3::text)
  AND r.file_purpose = 'batch'
  AND ($4::text IS NULL OR (r.created_at, r.unified_object_id) < (
    SELECT created_at, unified_object_id FROM "LiteLLM_ManagedObjectTable" WHERE unified_object_id = $4
  ))
ORDER BY r.created_at DESC, r.unified_object_id DESC LIMIT $5
