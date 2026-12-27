SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "credentials", "env_vars", "static_headers", "env" FROM "LiteLLM_MCPServerTable"
) AS result
