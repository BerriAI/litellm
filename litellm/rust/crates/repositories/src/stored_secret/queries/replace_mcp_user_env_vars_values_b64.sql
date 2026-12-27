UPDATE "LiteLLM_MCPUserEnvVars"
SET "values_b64" = $1
WHERE "id" = $2 AND "values_b64" = $3
