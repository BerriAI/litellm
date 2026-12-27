DELETE FROM "LiteLLM_MCPUserCredentials" AS r
WHERE r."user_id" = $1
  AND r."server_id" = $2
  AND r."credential_b64" = $3
