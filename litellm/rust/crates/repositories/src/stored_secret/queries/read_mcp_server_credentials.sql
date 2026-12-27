SELECT jsonb_build_object('server_id', "server_id", 'credentials', "credentials") AS "row!: crate::RawJson"
FROM "LiteLLM_MCPServerTable"
WHERE "credentials" IS NOT NULL
