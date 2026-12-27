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
    'litellm_project_table', (
        SELECT to_jsonb(j1) || jsonb_build_object(
            'metadata', j1."metadata"::text,
            'models', COALESCE(to_jsonb(j1."models"), '[]'::jsonb),
            'model_spend', j1."model_spend"::text,
            'model_rpm_limit', j1."model_rpm_limit"::text,
            'model_tpm_limit', j1."model_tpm_limit"::text,
            'created_at', to_char(j1."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j1."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'litellm_budget_table', (
                SELECT to_jsonb(nested_budget) || jsonb_build_object(
                    'model_max_budget', nested_budget."model_max_budget"::text,
                    'model_tpm_limit', nested_budget."model_tpm_limit"::text,
                    'model_rpm_limit', nested_budget."model_rpm_limit"::text,
                    'budget_limits', nested_budget."budget_limits"::text,
                    'budget_reset_at', to_char(nested_budget."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
                    'allowed_models', COALESCE(to_jsonb(nested_budget."allowed_models"), '[]'::jsonb),
                    'temp_budget_expiry', to_char(nested_budget."temp_budget_expiry", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
                    'created_at', to_char(nested_budget."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
                    'updated_at', to_char(nested_budget."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
                )
                FROM "LiteLLM_BudgetTable" AS nested_budget
                WHERE nested_budget."budget_id" = j1."budget_id"
            )
        )
        FROM "LiteLLM_ProjectTable" AS j1
        WHERE j1."project_id" = r."project_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_VerificationToken" AS r
WHERE r.token = $1
