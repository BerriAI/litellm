SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT server_id, alias, server_name, mcp_access_groups FROM "LiteLLM_MCPServerTable"
WHERE server_id <> $1 AND approval_status IS DISTINCT FROM $2
) AS result
