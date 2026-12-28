SELECT credential_name,
       credential_b64
FROM "LiteLLM_UserProviderCredentials"
WHERE provider = 'agent_service'
  AND user_id = $1
  AND credential_name = ANY($2)
