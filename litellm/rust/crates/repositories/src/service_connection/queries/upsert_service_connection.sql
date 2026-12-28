INSERT INTO "LiteLLM_UserProviderCredentials" (
    id, user_id, credential_name, provider, credential_b64, created_at, updated_at
)
VALUES ($1, $2, $3, 'agent_service', $4, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC')
ON CONFLICT (user_id, credential_name) DO UPDATE
SET credential_b64 = EXCLUDED.credential_b64,
    updated_at = EXCLUDED.updated_at
WHERE "LiteLLM_UserProviderCredentials".provider = 'agent_service'
