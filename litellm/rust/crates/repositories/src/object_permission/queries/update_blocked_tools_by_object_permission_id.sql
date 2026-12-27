UPDATE "LiteLLM_ObjectPermissionTable" AS r
SET "blocked_tools" = $2
WHERE r."object_permission_id" = $1
RETURNING jsonb_build_object(
    'object_permission_id', r."object_permission_id",
    'mcp_servers', COALESCE(to_jsonb(r."mcp_servers"), '[]'::jsonb),
    'mcp_access_groups', COALESCE(to_jsonb(r."mcp_access_groups"), '[]'::jsonb),
    'mcp_tool_permissions', r."mcp_tool_permissions"::text,
    'vector_stores', COALESCE(to_jsonb(r."vector_stores"), '[]'::jsonb),
    'agents', COALESCE(to_jsonb(r."agents"), '[]'::jsonb),
    'agent_access_groups', COALESCE(to_jsonb(r."agent_access_groups"), '[]'::jsonb),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'blocked_tools', COALESCE(to_jsonb(r."blocked_tools"), '[]'::jsonb),
    'mcp_toolsets', COALESCE(to_jsonb(r."mcp_toolsets"), '[]'::jsonb),
    'search_tools', COALESCE(to_jsonb(r."search_tools"), '[]'::jsonb),
    'mcp_tool_search_enabled', r."mcp_tool_search_enabled",
    'mcp_tool_search_ranking', r."mcp_tool_search_ranking",
    'mcp_tool_search_embedding_model', r."mcp_tool_search_embedding_model",
    'skills', COALESCE(to_jsonb(r."skills"), '[]'::jsonb),
    'apps', COALESCE(to_jsonb(r."apps"), '[]'::jsonb)
) AS "row!: crate::RawJson"
