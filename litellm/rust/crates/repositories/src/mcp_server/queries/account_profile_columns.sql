SELECT server_id, additional_auth::text AS "stored!"
FROM "LiteLLM_MCPServerTable"
WHERE server_id = ANY($1::text[]) AND additional_auth IS NOT NULL
