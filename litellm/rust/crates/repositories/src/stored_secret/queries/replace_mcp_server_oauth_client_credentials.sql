UPDATE "LiteLLM_MCPServerOAuthClient"
SET "credentials" = $1::text::jsonb
WHERE "server_id" = $2 AND "credentials" = $3::text::jsonb
