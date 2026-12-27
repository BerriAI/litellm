SELECT jsonb_build_object('server_id', "server_id", 'env', "env") AS "row!: crate::RawJson"
FROM "LiteLLM_MCPServerTable"
WHERE "env" IS NOT NULL
