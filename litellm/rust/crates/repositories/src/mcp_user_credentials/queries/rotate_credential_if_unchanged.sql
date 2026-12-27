UPDATE "LiteLLM_MCPUserCredentials" AS r
SET "credential_b64" = $4,
    "updated_at" = ($5::timestamptz AT TIME ZONE 'UTC')
WHERE r."user_id" = $1
  AND r."server_id" = $2
  AND r."credential_b64" = $3
