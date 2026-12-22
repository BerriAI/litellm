UPDATE "LiteLLM_CredentialsTable"
SET display_name = $2,
    credential_values = $3,
    credential_info = $4,
    updated_at = NOW() AT TIME ZONE 'UTC',
    updated_by = $5
WHERE credential_name = $1
