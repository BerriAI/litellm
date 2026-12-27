SELECT to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_UserProviderCredentials" AS r
WHERE r."credential_name" = ANY($1::text[])
  AND r."user_id" = $2
