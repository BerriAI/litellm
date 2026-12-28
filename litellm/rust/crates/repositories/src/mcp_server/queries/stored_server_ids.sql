SELECT server_id
FROM "LiteLLM_MCPServerTable"
WHERE server_id = ANY($1::text[])
