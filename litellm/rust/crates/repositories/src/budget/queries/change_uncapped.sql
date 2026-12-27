UPDATE "LiteLLM_BudgetTable" AS r
SET ("rollover_max_budget", "name", "max_budget", "soft_budget", "max_parallel_requests", "tpm_limit", "rpm_limit", "tpd_limit", "model_max_budget", "model_tpm_limit", "model_rpm_limit", "budget_duration", "budget_limits", "cap_policy", "budget_reset_at", "budget_reset_count", "allowed_models", "temp_budget_increase", "temp_budget_expiry", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'rollover_max_budget' THEN v."rollover_max_budget" ELSE r."rollover_max_budget" END,
        CASE WHEN $2::jsonb ? 'name' THEN v."name" ELSE r."name" END,
        CASE WHEN $2::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END,
        CASE WHEN $2::jsonb ? 'soft_budget' THEN v."soft_budget" ELSE r."soft_budget" END,
        CASE WHEN $2::jsonb ? 'max_parallel_requests' THEN v."max_parallel_requests" ELSE r."max_parallel_requests" END,
        CASE WHEN $2::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END,
        CASE WHEN $2::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END,
        CASE WHEN $2::jsonb ? 'tpd_limit' THEN v."tpd_limit" ELSE r."tpd_limit" END,
        CASE WHEN $2::jsonb ? 'model_max_budget' THEN ($2::jsonb ->> 'model_max_budget')::jsonb ELSE r."model_max_budget" END,
        CASE WHEN $2::jsonb ? 'model_tpm_limit' THEN ($2::jsonb ->> 'model_tpm_limit')::jsonb ELSE r."model_tpm_limit" END,
        CASE WHEN $2::jsonb ? 'model_rpm_limit' THEN ($2::jsonb ->> 'model_rpm_limit')::jsonb ELSE r."model_rpm_limit" END,
        CASE WHEN $2::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $2::jsonb ? 'budget_limits' THEN ($2::jsonb ->> 'budget_limits')::jsonb ELSE r."budget_limits" END,
        CASE WHEN $2::jsonb ? 'cap_policy' THEN v."cap_policy" ELSE r."cap_policy" END,
        CASE WHEN $2::jsonb ? 'budget_reset_at' THEN v."budget_reset_at" ELSE r."budget_reset_at" END,
        CASE WHEN $2::jsonb ? 'budget_reset_count' THEN v."budget_reset_count" ELSE r."budget_reset_count" END,
        CASE WHEN $2::jsonb ? 'allowed_models' THEN v."allowed_models" ELSE r."allowed_models" END,
        CASE WHEN $2::jsonb ? 'temp_budget_increase' THEN v."temp_budget_increase" ELSE r."temp_budget_increase" END,
        CASE WHEN $2::jsonb ? 'temp_budget_expiry' THEN v."temp_budget_expiry" ELSE r."temp_budget_expiry" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_BudgetTable", $2::jsonb) AS v
)
WHERE r."budget_id" = $1 AND r.rollover_max_budget IS NULL
RETURNING to_jsonb(r) || jsonb_build_object(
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
