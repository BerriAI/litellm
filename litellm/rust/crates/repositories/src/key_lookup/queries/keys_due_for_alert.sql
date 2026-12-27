SELECT to_jsonb(result) || jsonb_build_object('expires', to_char(result."expires", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT token, key_alias, key_name, user_id, expires, metadata
FROM "LiteLLM_VerificationToken"
WHERE expires IS NOT NULL AND expires > ($1::timestamptz AT TIME ZONE 'UTC') AND expires <= ($2::timestamptz AT TIME ZONE 'UTC')
  AND (metadata ? 'key_expiry_alert_days' OR expires <= ($3::timestamptz AT TIME ZONE 'UTC'))
  AND user_id IS NOT NULL AND (blocked = FALSE OR blocked IS NULL)
) AS result
