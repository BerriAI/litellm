SELECT to_jsonb(r) || jsonb_build_object(
    'create_context', r."create_context"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'poll_lease_expires_at', to_char(r."poll_lease_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_BackgroundResponseCreator" AS r
WHERE r.created_at > ($1::timestamptz AT TIME ZONE 'UTC')
  AND (r.poll_lease_expires_at IS NULL OR r.poll_lease_expires_at < ($2::timestamptz AT TIME ZONE 'UTC'))
