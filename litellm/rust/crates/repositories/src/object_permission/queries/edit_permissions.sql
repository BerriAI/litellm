UPDATE "LiteLLM_ObjectPermissionTable" AS r
SET ("mcp_servers", "mcp_access_groups", "mcp_tool_permissions", "vector_stores", "agents", "agent_access_groups", "models", "blocked_tools", "mcp_toolsets", "search_tools", "mcp_tool_search_enabled", "mcp_tool_search_ranking", "mcp_tool_search_embedding_model", "skills") = (
    SELECT CASE WHEN $2::jsonb ? 'mcp_servers' THEN v."mcp_servers" ELSE r."mcp_servers" END,
        CASE WHEN $2::jsonb ? 'mcp_access_groups' THEN v."mcp_access_groups" ELSE r."mcp_access_groups" END,
        CASE WHEN $2::jsonb ? 'mcp_tool_permissions' THEN ($2::jsonb ->> 'mcp_tool_permissions')::jsonb ELSE r."mcp_tool_permissions" END,
        CASE WHEN $2::jsonb ? 'vector_stores' THEN v."vector_stores" ELSE r."vector_stores" END,
        CASE WHEN $2::jsonb ? 'agents' THEN v."agents" ELSE r."agents" END,
        CASE WHEN $2::jsonb ? 'agent_access_groups' THEN v."agent_access_groups" ELSE r."agent_access_groups" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'blocked_tools' THEN v."blocked_tools" ELSE r."blocked_tools" END,
        CASE WHEN $2::jsonb ? 'mcp_toolsets' THEN v."mcp_toolsets" ELSE r."mcp_toolsets" END,
        CASE WHEN $2::jsonb ? 'search_tools' THEN v."search_tools" ELSE r."search_tools" END,
        CASE WHEN $2::jsonb ? 'mcp_tool_search_enabled' THEN v."mcp_tool_search_enabled" ELSE r."mcp_tool_search_enabled" END,
        CASE WHEN $2::jsonb ? 'mcp_tool_search_ranking' THEN v."mcp_tool_search_ranking" ELSE r."mcp_tool_search_ranking" END,
        CASE WHEN $2::jsonb ? 'mcp_tool_search_embedding_model' THEN v."mcp_tool_search_embedding_model" ELSE r."mcp_tool_search_embedding_model" END,
        CASE WHEN $2::jsonb ? 'skills' THEN v."skills" ELSE r."skills" END
    FROM jsonb_populate_record(NULL::"LiteLLM_ObjectPermissionTable", $2::jsonb) AS v
)
WHERE r."object_permission_id" = $1
