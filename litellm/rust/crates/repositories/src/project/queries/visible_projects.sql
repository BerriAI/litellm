SELECT to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_rpm_limit', r."model_rpm_limit"::text,
    'model_tpm_limit', r."model_tpm_limit"::text,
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
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_ProjectTable" AS r
WHERE r.team_id = ANY($1::text[]) OR EXISTS (
    SELECT 1 FROM "LiteLLM_TeamTable" t WHERE t.team_id = r.team_id AND t.organization_id = ANY($2::text[])
)
