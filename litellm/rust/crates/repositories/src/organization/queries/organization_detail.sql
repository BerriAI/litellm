SELECT to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'litellm_budget_table', (
        SELECT to_jsonb(j0) || jsonb_build_object(
            'model_max_budget', j0."model_max_budget"::text,
            'model_tpm_limit', j0."model_tpm_limit"::text,
            'model_rpm_limit', j0."model_rpm_limit"::text,
            'budget_limits', j0."budget_limits"::text,
            'budget_reset_at', to_char(j0."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'allowed_models', COALESCE(to_jsonb(j0."allowed_models"), '[]'::jsonb),
            'temp_budget_expiry', to_char(j0."temp_budget_expiry", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_BudgetTable" AS j0
        WHERE j0."budget_id" = r."budget_id"
    ),
    'members', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j1) || jsonb_build_object(
            'created_at', to_char(j1."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j1."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'user', (
                SELECT (to_jsonb(member_user) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
                    'budget_limits', member_user."budget_limits"::text,
                    'last_breach_check_at', to_char(member_user."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
                    'teams', COALESCE(to_jsonb(member_user."teams"), '[]'::jsonb),
                    'models', COALESCE(to_jsonb(member_user."models"), '[]'::jsonb),
                    'metadata', member_user."metadata"::text,
                    'budget_reset_at', to_char(member_user."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
                    'allowed_cache_controls', COALESCE(to_jsonb(member_user."allowed_cache_controls"), '[]'::jsonb),
                    'policies', COALESCE(to_jsonb(member_user."policies"), '[]'::jsonb),
                    'model_spend', member_user."model_spend"::text,
                    'model_max_budget', member_user."model_max_budget"::text,
                    'created_at', to_char(member_user."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
                    'updated_at', to_char(member_user."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
                )
                FROM "LiteLLM_UserTable" AS member_user
                WHERE member_user."user_id" = j1."user_id"
            )
        )), '[]'::jsonb)
        FROM "LiteLLM_OrganizationMembership" AS j1
        WHERE j1."organization_id" = r."organization_id"
    ),
    'teams', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j2) || jsonb_build_object(
            'admins', COALESCE(to_jsonb(j2."admins"), '[]'::jsonb),
            'members', COALESCE(to_jsonb(j2."members"), '[]'::jsonb),
            'members_with_roles', j2."members_with_roles"::text,
            'metadata', j2."metadata"::text,
            'models', COALESCE(to_jsonb(j2."models"), '[]'::jsonb),
            'budget_reset_at', to_char(j2."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j2."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j2."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'model_spend', j2."model_spend"::text,
            'model_max_budget', j2."model_max_budget"::text,
            'router_settings', j2."router_settings"::text,
            'team_member_permissions', COALESCE(to_jsonb(j2."team_member_permissions"), '[]'::jsonb),
            'access_group_ids', COALESCE(to_jsonb(j2."access_group_ids"), '[]'::jsonb),
            'policies', COALESCE(to_jsonb(j2."policies"), '[]'::jsonb),
            'default_team_member_models', COALESCE(to_jsonb(j2."default_team_member_models"), '[]'::jsonb),
            'budget_limits', j2."budget_limits"::text
        )), '[]'::jsonb)
        FROM "LiteLLM_TeamTable" AS j2
        WHERE j2."organization_id" = r."organization_id"
    ),
    'object_permission', (
        SELECT jsonb_build_object(
            'object_permission_id', j3."object_permission_id",
            'mcp_servers', COALESCE(to_jsonb(j3."mcp_servers"), '[]'::jsonb),
            'mcp_access_groups', COALESCE(to_jsonb(j3."mcp_access_groups"), '[]'::jsonb),
            'mcp_tool_permissions', j3."mcp_tool_permissions"::text,
            'vector_stores', COALESCE(to_jsonb(j3."vector_stores"), '[]'::jsonb),
            'agents', COALESCE(to_jsonb(j3."agents"), '[]'::jsonb),
            'agent_access_groups', COALESCE(to_jsonb(j3."agent_access_groups"), '[]'::jsonb),
            'models', COALESCE(to_jsonb(j3."models"), '[]'::jsonb),
            'blocked_tools', COALESCE(to_jsonb(j3."blocked_tools"), '[]'::jsonb),
            'mcp_toolsets', COALESCE(to_jsonb(j3."mcp_toolsets"), '[]'::jsonb),
            'search_tools', COALESCE(to_jsonb(j3."search_tools"), '[]'::jsonb),
            'mcp_tool_search_enabled', j3."mcp_tool_search_enabled",
            'mcp_tool_search_ranking', j3."mcp_tool_search_ranking",
            'mcp_tool_search_embedding_model', j3."mcp_tool_search_embedding_model",
            'skills', COALESCE(to_jsonb(j3."skills"), '[]'::jsonb),
            'apps', COALESCE(to_jsonb(j3."apps"), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" AS j3
        WHERE j3."object_permission_id" = r."object_permission_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_OrganizationTable" AS r
WHERE r.organization_id = $1
