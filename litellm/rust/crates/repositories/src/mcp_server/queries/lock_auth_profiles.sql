SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT additional_auth::text AS stored FROM "LiteLLM_MCPServerTable" WHERE server_id = $1 FOR UPDATE
) AS result
