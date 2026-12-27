DELETE FROM "LiteLLM_MCPUserCredentials" AS r
WHERE r."server_id" = $1
  AND r."user_id" = ANY($2::text[])
