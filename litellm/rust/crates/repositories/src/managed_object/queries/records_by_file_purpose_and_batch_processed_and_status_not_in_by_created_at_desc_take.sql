SELECT to_jsonb(r) || jsonb_build_object(
    'file_object', r."file_object"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'request_tags', r."request_tags"::text,
    'creator_billing_context', r."creator_billing_context"::text,
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedObjectTable" AS r
WHERE r."file_purpose" = $1
  AND r."batch_processed" = $2
  AND r."status" <> ALL($3::text[])
ORDER BY r."created_at" DESC
LIMIT $4
