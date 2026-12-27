UPDATE "LiteLLM_MCPServerTable"
SET "env_vars" = $1::text::jsonb
WHERE "server_id" = $2 AND "env_vars" = $3::text::jsonb
