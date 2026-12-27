UPDATE "LiteLLM_MCPServerTable"
SET "static_headers" = $1::text::jsonb
WHERE "server_id" = $2 AND "static_headers" = $3::text::jsonb
