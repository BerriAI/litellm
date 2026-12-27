SELECT jsonb_build_object(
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
    'apps', COALESCE(to_jsonb(r."apps"), '[]'::jsonb),
    'verification_tokens', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j0) || jsonb_build_object(
            'expires', to_char(j0."expires", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'models', COALESCE(to_jsonb(j0."models"), '[]'::jsonb),
            'aliases', j0."aliases"::text,
            'config', j0."config"::text,
            'router_settings', j0."router_settings"::text,
            'permissions', j0."permissions"::text,
            'metadata', j0."metadata"::text,
            'budget_reset_at', to_char(j0."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'allowed_cache_controls', COALESCE(to_jsonb(j0."allowed_cache_controls"), '[]'::jsonb),
            'allowed_routes', COALESCE(to_jsonb(j0."allowed_routes"), '[]'::jsonb),
            'allowed_ips', COALESCE(to_jsonb(j0."allowed_ips"), '[]'::jsonb),
            'policies', COALESCE(to_jsonb(j0."policies"), '[]'::jsonb),
            'access_group_ids', COALESCE(to_jsonb(j0."access_group_ids"), '[]'::jsonb),
            'model_spend', j0."model_spend"::text,
            'model_max_budget', j0."model_max_budget"::text,
            'budget_fallbacks', j0."budget_fallbacks"::text,
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'settings_updated_at', to_char(j0."settings_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'last_active', to_char(j0."last_active", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'last_rotation_at', to_char(j0."last_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'key_rotation_at', to_char(j0."key_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'budget_limits', j0."budget_limits"::text
        )), '[]'::jsonb)
        FROM "LiteLLM_VerificationToken" AS j0
        WHERE j0."object_permission_id" = r."object_permission_id"
    ),
    'teams', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j1) || jsonb_build_object(
            'admins', COALESCE(to_jsonb(j1."admins"), '[]'::jsonb),
            'members', COALESCE(to_jsonb(j1."members"), '[]'::jsonb),
            'members_with_roles', j1."members_with_roles"::text,
            'metadata', j1."metadata"::text,
            'models', COALESCE(to_jsonb(j1."models"), '[]'::jsonb),
            'budget_reset_at', to_char(j1."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j1."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j1."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'model_spend', j1."model_spend"::text,
            'model_max_budget', j1."model_max_budget"::text,
            'router_settings', j1."router_settings"::text,
            'team_member_permissions', COALESCE(to_jsonb(j1."team_member_permissions"), '[]'::jsonb),
            'access_group_ids', COALESCE(to_jsonb(j1."access_group_ids"), '[]'::jsonb),
            'policies', COALESCE(to_jsonb(j1."policies"), '[]'::jsonb),
            'default_team_member_models', COALESCE(to_jsonb(j1."default_team_member_models"), '[]'::jsonb),
            'budget_limits', j1."budget_limits"::text
        )), '[]'::jsonb)
        FROM "LiteLLM_TeamTable" AS j1
        WHERE j1."object_permission_id" = r."object_permission_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_ObjectPermissionTable" AS r
WHERE r."blocked_tools" @> ARRAY[$1]::text[]
