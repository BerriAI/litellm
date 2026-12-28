DELETE FROM "LiteLLM_UserProviderCredentials"
WHERE provider = 'agent_service'
  AND credential_name = $1
  AND ($2::text IS NULL OR user_id = $2)
