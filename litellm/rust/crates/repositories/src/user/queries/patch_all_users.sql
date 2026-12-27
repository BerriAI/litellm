UPDATE "LiteLLM_UserTable" AS r
SET ("user_alias", "team_id", "user_role", "max_budget", "spend", "max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration", "budget_reset_at", "rollover_max_budget", "rollover_credit", "models", "allowed_cache_controls", "policies", "model_max_budget", "metadata", "updated_at") = (
    SELECT CASE WHEN $1::jsonb ? 'user_alias' THEN v."user_alias" ELSE r."user_alias" END,
        CASE WHEN $1::jsonb ? 'team_id' THEN v."team_id" ELSE r."team_id" END,
        CASE WHEN $1::jsonb ? 'user_role' THEN v."user_role" ELSE r."user_role" END,
        CASE WHEN $1::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END,
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $1::jsonb ? 'max_parallel_requests' THEN v."max_parallel_requests" ELSE r."max_parallel_requests" END,
        CASE WHEN $1::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END,
        CASE WHEN $1::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END,
        CASE WHEN $1::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $1::jsonb ? 'budget_reset_at' THEN v."budget_reset_at" ELSE r."budget_reset_at" END,
        CASE WHEN $1::jsonb ? 'rollover_max_budget' THEN v."rollover_max_budget" ELSE r."rollover_max_budget" END,
        CASE WHEN $1::jsonb ? 'rollover_credit' THEN v."rollover_credit" ELSE r."rollover_credit" END,
        CASE WHEN $1::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $1::jsonb ? 'allowed_cache_controls' THEN v."allowed_cache_controls" ELSE r."allowed_cache_controls" END,
        CASE WHEN $1::jsonb ? 'policies' THEN v."policies" ELSE r."policies" END,
        CASE WHEN $1::jsonb ? 'model_max_budget' THEN ($1::jsonb ->> 'model_max_budget')::jsonb ELSE r."model_max_budget" END,
        CASE WHEN $1::jsonb ? 'metadata' THEN ($1::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_UserTable", $1::jsonb) AS v
)
