UPDATE "LiteLLM_UserProviderCredentials"
SET "credential_b64" = $1
WHERE "id" = $2 AND "credential_b64" = $3
