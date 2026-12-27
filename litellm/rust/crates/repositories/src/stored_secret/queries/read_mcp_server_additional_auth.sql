SELECT jsonb_build_object('server_id', "server_id", 'additional_auth', "additional_auth") AS "row!: crate::RawJson"
FROM "LiteLLM_MCPServerTable"
WHERE "additional_auth" IS NOT NULL
ORDER BY "server_id" COLLATE "C"
