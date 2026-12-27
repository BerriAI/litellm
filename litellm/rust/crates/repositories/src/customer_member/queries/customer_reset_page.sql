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
WHERE r.customer_member_id > $3 AND r.spend > 0
AND (
    (r.budget_id = ANY($1::text[]) AND (
        r.budget_override_id IS NULL OR r.budget_override_expires_at <= ($2::timestamptz AT TIME ZONE 'UTC')
        OR EXISTS (SELECT 1 FROM "LiteLLM_BudgetTable" b
                   WHERE b.budget_id = r.budget_override_id AND b.budget_duration IS NULL)
    ))
    OR (r.budget_override_id = ANY($1::text[]) AND (
        r.budget_override_expires_at IS NULL OR r.budget_override_expires_at > ($2::timestamptz AT TIME ZONE 'UTC')
    ))
)
ORDER BY r.customer_member_id ASC LIMIT $4
