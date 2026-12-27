SELECT (to_jsonb(r) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
    'budget_limits', r."budget_limits"::text,
    'last_breach_check_at', to_char(r."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'teams', COALESCE(to_jsonb(r."teams"), '[]'::jsonb),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'object_permission', (
        SELECT jsonb_build_object(
            'object_permission_id', j0."object_permission_id",
            'mcp_servers', COALESCE(to_jsonb(j0."mcp_servers"), '[]'::jsonb),
            'mcp_access_groups', COALESCE(to_jsonb(j0."mcp_access_groups"), '[]'::jsonb),
            'mcp_tool_permissions', j0."mcp_tool_permissions"::text,
            'vector_stores', COALESCE(to_jsonb(j0."vector_stores"), '[]'::jsonb),
            'agents', COALESCE(to_jsonb(j0."agents"), '[]'::jsonb),
            'agent_access_groups', COALESCE(to_jsonb(j0."agent_access_groups"), '[]'::jsonb),
            'models', COALESCE(to_jsonb(j0."models"), '[]'::jsonb),
            'blocked_tools', COALESCE(to_jsonb(j0."blocked_tools"), '[]'::jsonb),
            'mcp_toolsets', COALESCE(to_jsonb(j0."mcp_toolsets"), '[]'::jsonb),
            'search_tools', COALESCE(to_jsonb(j0."search_tools"), '[]'::jsonb),
            'mcp_tool_search_enabled', j0."mcp_tool_search_enabled",
            'mcp_tool_search_ranking', j0."mcp_tool_search_ranking",
            'mcp_tool_search_embedding_model', j0."mcp_tool_search_embedding_model",
            'skills', COALESCE(to_jsonb(j0."skills"), '[]'::jsonb),
            'apps', COALESCE(to_jsonb(j0."apps"), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" AS j0
        WHERE j0."object_permission_id" = r."object_permission_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_UserTable" AS r
WHERE r."user_id" = $1
