UPDATE "LiteLLM_TeamTable" AS r
SET "metadata" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."team_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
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
