INSERT INTO "LiteLLM_EndUserTable" AS r ("user_id", "alias", "spend", "spend_reset_window", "allowed_model_region", "default_model", "models", "budget_id", "object_permission_id", "blocked")
SELECT v."user_id",
        v."alias",
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE 0.0 END,
        v."spend_reset_window",
        v."allowed_model_region",
        v."default_model",
        CASE WHEN $1::jsonb ? 'models' THEN v."models" ELSE '{}' END,
        v."budget_id",
        v."object_permission_id",
        CASE WHEN $1::jsonb ? 'blocked' THEN v."blocked" ELSE false END
FROM jsonb_populate_record(NULL::"LiteLLM_EndUserTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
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
