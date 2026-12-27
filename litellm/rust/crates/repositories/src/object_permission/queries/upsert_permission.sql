INSERT INTO "LiteLLM_ObjectPermissionTable" AS r ("object_permission_id", "mcp_servers", "mcp_access_groups", "mcp_tool_permissions", "vector_stores", "agents", "agent_access_groups", "models", "blocked_tools", "mcp_toolsets", "search_tools", "mcp_tool_search_enabled", "mcp_tool_search_ranking", "mcp_tool_search_embedding_model", "skills", "apps")
SELECT CASE WHEN $1::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE gen_random_uuid()::text END,
        CASE WHEN $1::jsonb ? 'mcp_servers' THEN v."mcp_servers" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'mcp_access_groups' THEN v."mcp_access_groups" ELSE '{}' END,
        ($1::jsonb ->> 'mcp_tool_permissions')::jsonb,
        CASE WHEN $1::jsonb ? 'vector_stores' THEN v."vector_stores" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'agents' THEN v."agents" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'agent_access_groups' THEN v."agent_access_groups" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'models' THEN v."models" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'blocked_tools' THEN v."blocked_tools" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'mcp_toolsets' THEN v."mcp_toolsets" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'search_tools' THEN v."search_tools" ELSE '{}' END,
        v."mcp_tool_search_enabled",
        v."mcp_tool_search_ranking",
        v."mcp_tool_search_embedding_model",
        CASE WHEN $1::jsonb ? 'skills' THEN v."skills" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'apps' THEN v."apps" ELSE '{}' END
FROM jsonb_populate_record(NULL::"LiteLLM_ObjectPermissionTable", $1::jsonb) AS v
ON CONFLICT ("object_permission_id") DO UPDATE
SET ("mcp_servers", "mcp_access_groups", "mcp_tool_permissions", "vector_stores", "agents", "agent_access_groups", "models", "blocked_tools", "mcp_toolsets", "search_tools", "mcp_tool_search_enabled", "mcp_tool_search_ranking", "mcp_tool_search_embedding_model", "skills", "apps") = (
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
        CASE WHEN $2::jsonb ? 'skills' THEN v."skills" ELSE r."skills" END,
        CASE WHEN $2::jsonb ? 'apps' THEN v."apps" ELSE r."apps" END
    FROM jsonb_populate_record(NULL::"LiteLLM_ObjectPermissionTable", $2::jsonb) AS v
)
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
