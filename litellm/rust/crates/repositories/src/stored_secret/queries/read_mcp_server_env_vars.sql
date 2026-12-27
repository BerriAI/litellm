SELECT jsonb_build_object('server_id', "server_id", 'env_vars', "env_vars") AS "row!: crate::RawJson"
FROM "LiteLLM_MCPServerTable"
WHERE "env_vars" IS NOT NULL
