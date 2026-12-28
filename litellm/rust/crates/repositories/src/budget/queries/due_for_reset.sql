WITH page AS (
    SELECT r.*
    FROM "LiteLLM_BudgetTable" AS r
    WHERE r.budget_duration IS NOT NULL
      AND (r.budget_reset_at IS NULL OR r.budget_reset_at < ($1::timestamptz AT TIME ZONE 'UTC'))
    ORDER BY CASE WHEN $2::int4 > 0 THEN r.budget_id END,
             CASE WHEN $2::int4 < 0 THEN r.budget_id END DESC
    LIMIT abs($2::bigint)
)
SELECT to_jsonb(r) || jsonb_build_object(
    'model_max_budget', r."model_max_budget"::text,
    'model_tpm_limit', r."model_tpm_limit"::text,
    'model_rpm_limit', r."model_rpm_limit"::text,
    'budget_limits', r."budget_limits"::text,
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_models', COALESCE(to_jsonb(r."allowed_models"), '[]'::jsonb),
    'temp_budget_expiry', to_char(r."temp_budget_expiry", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM page AS r
ORDER BY CASE WHEN $2 IS NOT NULL THEN r.budget_id END
