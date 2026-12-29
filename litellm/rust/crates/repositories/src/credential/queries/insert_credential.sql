INSERT INTO "LiteLLM_CredentialsTable" (
    credential_id,
    credential_name,
    display_name,
    credential_values,
    credential_info,
    created_at,
    created_by,
    updated_at,
    updated_by
)
VALUES (
    gen_random_uuid(),
    $1,
    $2,
    $3,
    $4,
    NOW() AT TIME ZONE 'UTC',
    $5,
    NOW() AT TIME ZONE 'UTC',
    $5
)
ON CONFLICT (credential_name) DO NOTHING
