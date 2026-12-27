UPDATE "LiteLLM_InvitationLink" AS r
SET is_accepted = $2, accepted_at = $3::timestamptz AT TIME ZONE 'UTC',
    updated_at = $3::timestamptz AT TIME ZONE 'UTC', updated_by = $4
WHERE r.id = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'accepted_at', to_char(r."accepted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'expires_at', to_char(r."expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
