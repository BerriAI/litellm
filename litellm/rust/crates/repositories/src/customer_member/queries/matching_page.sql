SELECT to_jsonb(r) || jsonb_build_object(
    'parent_team_ids', COALESCE(to_jsonb(r."parent_team_ids"), '[]'::jsonb),
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'budget', (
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
    'budget_override', (
        SELECT to_jsonb(j1) || jsonb_build_object(
            'model_max_budget', j1."model_max_budget"::text,
            'model_tpm_limit', j1."model_tpm_limit"::text,
            'model_rpm_limit', j1."model_rpm_limit"::text,
            'budget_limits', j1."budget_limits"::text,
            'budget_reset_at', to_char(j1."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'allowed_models', COALESCE(to_jsonb(j1."allowed_models"), '[]'::jsonb),
            'temp_budget_expiry', to_char(j1."temp_budget_expiry", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j1."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j1."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_BudgetTable" AS j1
        WHERE j1."budget_id" = r."budget_override_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE ($1::text IS NULL OR parent_org_id = $1)
    AND ($2::text IS NULL OR parent_team_ids @> ARRAY[$2]::text[])
    AND ($3 = '' OR alias ILIKE $3 OR customer_member_id ILIKE $3)
ORDER BY created_at, customer_member_id
OFFSET $4 LIMIT $5
