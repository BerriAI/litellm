UPDATE "LiteLLM_MCPServerTable"
SET "env" = $1::text::jsonb
WHERE "server_id" = $2 AND "env" = $3::text::jsonb
