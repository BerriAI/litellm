SELECT to_jsonb(r) || jsonb_build_object(
    'budget_template_ids', COALESCE(to_jsonb(r."budget_template_ids"), '[]'::jsonb),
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
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerOrganizationTable" AS r
WHERE ($1 = '' OR alias ILIKE $1 OR customer_org_id ILIKE $1)
ORDER BY created_at, customer_org_id
OFFSET $2 LIMIT $3
