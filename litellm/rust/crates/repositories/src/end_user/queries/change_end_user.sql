UPDATE "LiteLLM_EndUserTable" AS r
SET ("alias", "spend", "spend_reset_window", "allowed_model_region", "default_model", "models", "budget_id", "object_permission_id", "blocked") = (
    SELECT CASE WHEN $2::jsonb ? 'alias' THEN v."alias" ELSE r."alias" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'spend_reset_window' THEN v."spend_reset_window" ELSE r."spend_reset_window" END,
        CASE WHEN $2::jsonb ? 'allowed_model_region' THEN v."allowed_model_region" ELSE r."allowed_model_region" END,
        CASE WHEN $2::jsonb ? 'default_model' THEN v."default_model" ELSE r."default_model" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'blocked' THEN v."blocked" ELSE r."blocked" END
    FROM jsonb_populate_record(NULL::"LiteLLM_EndUserTable", $2::jsonb) AS v
)
WHERE r."user_id" = $1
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
