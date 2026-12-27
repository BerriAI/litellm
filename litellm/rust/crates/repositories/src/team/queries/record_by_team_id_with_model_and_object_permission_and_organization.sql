SELECT to_jsonb(r) || jsonb_build_object(
    'admins', COALESCE(to_jsonb(r."admins"), '[]'::jsonb),
    'members', COALESCE(to_jsonb(r."members"), '[]'::jsonb),
    'members_with_roles', r."members_with_roles"::text,
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'router_settings', r."router_settings"::text,
    'team_member_permissions', COALESCE(to_jsonb(r."team_member_permissions"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'default_team_member_models', COALESCE(to_jsonb(r."default_team_member_models"), '[]'::jsonb),
    'budget_limits', r."budget_limits"::text,
    'litellm_model_table', (
        SELECT (to_jsonb(j0) - 'aliases') || jsonb_build_object(
            'model_aliases', j0."aliases"::text,
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_ModelTable" AS j0
        WHERE j0."id" = r."model_id"
    ),
    'object_permission', (
        SELECT jsonb_build_object(
            'object_permission_id', j1."object_permission_id",
            'mcp_servers', COALESCE(to_jsonb(j1."mcp_servers"), '[]'::jsonb),
            'mcp_access_groups', COALESCE(to_jsonb(j1."mcp_access_groups"), '[]'::jsonb),
            'mcp_tool_permissions', j1."mcp_tool_permissions"::text,
            'vector_stores', COALESCE(to_jsonb(j1."vector_stores"), '[]'::jsonb),
            'agents', COALESCE(to_jsonb(j1."agents"), '[]'::jsonb),
            'agent_access_groups', COALESCE(to_jsonb(j1."agent_access_groups"), '[]'::jsonb),
            'models', COALESCE(to_jsonb(j1."models"), '[]'::jsonb),
            'blocked_tools', COALESCE(to_jsonb(j1."blocked_tools"), '[]'::jsonb),
            'mcp_toolsets', COALESCE(to_jsonb(j1."mcp_toolsets"), '[]'::jsonb),
            'search_tools', COALESCE(to_jsonb(j1."search_tools"), '[]'::jsonb),
            'mcp_tool_search_enabled', j1."mcp_tool_search_enabled",
            'mcp_tool_search_ranking', j1."mcp_tool_search_ranking",
            'mcp_tool_search_embedding_model', j1."mcp_tool_search_embedding_model",
            'skills', COALESCE(to_jsonb(j1."skills"), '[]'::jsonb),
            'apps', COALESCE(to_jsonb(j1."apps"), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" AS j1
        WHERE j1."object_permission_id" = r."object_permission_id"
    ),
    'litellm_organization_table', (
        SELECT to_jsonb(j2) || jsonb_build_object(
            'metadata', j2."metadata"::text,
            'models', COALESCE(to_jsonb(j2."models"), '[]'::jsonb),
            'model_spend', j2."model_spend"::text,
            'created_at', to_char(j2."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j2."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_OrganizationTable" AS j2
        WHERE j2."organization_id" = r."organization_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_TeamTable" AS r
WHERE r."team_id" = $1
