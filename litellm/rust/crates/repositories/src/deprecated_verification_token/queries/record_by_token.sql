SELECT to_jsonb(r) || jsonb_build_object(
    'revoke_at', to_char(r."revoke_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_DeprecatedVerificationToken" AS r
WHERE r."token" = $1
