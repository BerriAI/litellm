UPDATE "LiteLLM_MCPUserCredentials"
SET "credential_b64" = $1
WHERE "id" = $2 AND "credential_b64" = $3
