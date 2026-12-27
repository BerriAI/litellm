INSERT INTO "LiteLLM_UserProviderCredentials" AS r ("user_id", "credential_name", "provider", "credential_b64", "id", "updated_at")
VALUES ($1, $2, $3, $4, gen_random_uuid()::text, (now() AT TIME ZONE 'UTC'))
ON CONFLICT ("user_id", "credential_name") DO UPDATE
SET "credential_b64" = $5,
    "provider" = EXCLUDED."provider",
    "updated_at" = (now() AT TIME ZONE 'UTC')
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
