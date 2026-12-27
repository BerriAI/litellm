SELECT to_jsonb(r) || jsonb_build_object(
    'accepted_at', to_char(r."accepted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'expires_at', to_char(r."expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_InvitationLink" AS r
WHERE r."user_id" = $1
ORDER BY r."created_at" DESC
LIMIT 1
