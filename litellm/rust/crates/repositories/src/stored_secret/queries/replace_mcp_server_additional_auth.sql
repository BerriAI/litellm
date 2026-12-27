UPDATE "LiteLLM_MCPServerTable"
SET "additional_auth" = $1::text::jsonb
WHERE "server_id" = $2 AND "additional_auth" = $3::text::jsonb
