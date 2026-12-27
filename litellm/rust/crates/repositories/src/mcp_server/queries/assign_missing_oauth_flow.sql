UPDATE "LiteLLM_MCPServerTable" AS r
SET "oauth2_flow" = $2,
    "updated_by" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."server_id" = ANY($1::text[])
  AND r."oauth2_flow" IS NULL
