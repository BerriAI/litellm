SELECT to_jsonb(r) || jsonb_build_object(
    'expires', to_char(r."expires", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'aliases', r."aliases"::text,
    'config', r."config"::text,
    'router_settings', r."router_settings"::text,
    'permissions', r."permissions"::text,
    'metadata', r."metadata"::text,
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'allowed_routes', COALESCE(to_jsonb(r."allowed_routes"), '[]'::jsonb),
    'allowed_ips', COALESCE(to_jsonb(r."allowed_ips"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'budget_fallbacks', r."budget_fallbacks"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'settings_updated_at', to_char(r."settings_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_active', to_char(r."last_active", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_rotation_at', to_char(r."last_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'key_rotation_at', to_char(r."key_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'budget_limits', r."budget_limits"::text,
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
FROM "LiteLLM_VerificationToken" AS r
WHERE r."key_id" IS NOT DISTINCT FROM $1
