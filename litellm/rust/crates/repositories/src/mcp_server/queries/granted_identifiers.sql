SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS granted FROM "LiteLLM_ObjectPermissionTable"
WHERE mcp_servers && $1::text[] OR mcp_tool_permissions ?| $1::text[]
UNION ALL
SELECT 1 FROM "LiteLLM_AccessGroupTable"
WHERE access_mcp_server_ids && $1::text[] OR mcp_tool_permissions ?| $1::text[]
UNION ALL
SELECT 1
FROM "LiteLLM_MCPToolsetTable" AS toolset,
    jsonb_array_elements(CASE jsonb_typeof(toolset.tools) WHEN 'array' THEN toolset.tools ELSE '[]' END) AS tool
WHERE tool ->> 'server_id' = ANY($1::text[])
UNION ALL
SELECT 1 FROM "LiteLLM_MCPToolsetTable" WHERE toolset_name = ANY($1::text[])
UNION ALL
SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE mcp_access_groups && $1::text[]
LIMIT 1
) AS result
