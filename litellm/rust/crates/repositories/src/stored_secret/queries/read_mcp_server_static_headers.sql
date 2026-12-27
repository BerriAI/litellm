SELECT jsonb_build_object('server_id', "server_id", 'static_headers', "static_headers") AS "row!: crate::RawJson"
FROM "LiteLLM_MCPServerTable"
WHERE "static_headers" IS NOT NULL
