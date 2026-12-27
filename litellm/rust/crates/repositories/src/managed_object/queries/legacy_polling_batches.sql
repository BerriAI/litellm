SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) || jsonb_build_object('batch_processed', false) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedObjectTable" AS r
WHERE r.file_purpose = 'batch' AND r.status <> ALL($1::text[])
  AND ($2::text IS NULL OR starts_with(r.unified_object_id, $2))
  AND r.created_at <= ($3::timestamptz AT TIME ZONE 'UTC')
  AND ($4::timestamptz IS NULL OR r.created_at > ($4 AT TIME ZONE 'UTC'))
  AND ($5::timestamptz IS NULL OR (r.created_at, r.id) > (($5 AT TIME ZONE 'UTC'), $6))
ORDER BY r.created_at ASC, r.id ASC LIMIT $7
