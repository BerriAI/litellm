INSERT INTO "LiteLLM_UserTable" AS r ("rollover_max_budget", "rollover_credit", "budget_limits", "user_id", "user_alias", "team_id", "sso_user_id", "organization_id", "object_permission_id", "password", "password_reset_required", "last_breach_check_at", "teams", "user_role", "max_budget", "spend", "user_email", "models", "metadata", "max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration", "budget_reset_at", "allowed_cache_controls", "policies", "model_spend", "model_max_budget", "created_at", "updated_at")
SELECT v."rollover_max_budget",
        v."rollover_credit",
        ($1::jsonb ->> 'budget_limits')::jsonb,
        v."user_id",
        v."user_alias",
        v."team_id",
        v."sso_user_id",
        v."organization_id",
        v."object_permission_id",
        v."password",
        v."password_reset_required",
        v."last_breach_check_at",
        CASE WHEN $1::jsonb ? 'teams' THEN v."teams" ELSE '{}' END,
        v."user_role",
        v."max_budget",
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE 0.0 END,
        v."user_email",
        v."models",
        CASE WHEN $1::jsonb ? 'metadata' THEN ($1::jsonb ->> 'metadata')::jsonb ELSE '{}'::jsonb END,
        v."max_parallel_requests",
        v."tpm_limit",
        v."rpm_limit",
        v."budget_duration",
        v."budget_reset_at",
        CASE WHEN $1::jsonb ? 'allowed_cache_controls' THEN v."allowed_cache_controls" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'policies' THEN v."policies" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'model_spend' THEN ($1::jsonb ->> 'model_spend')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'model_max_budget' THEN ($1::jsonb ->> 'model_max_budget')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_UserTable", $1::jsonb) AS v
ON CONFLICT ("user_id") DO UPDATE
SET ("rollover_max_budget", "rollover_credit", "budget_limits", "user_alias", "team_id", "sso_user_id", "organization_id", "object_permission_id", "password", "password_reset_required", "last_breach_check_at", "teams", "user_role", "max_budget", "spend", "user_email", "models", "metadata", "max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration", "budget_reset_at", "allowed_cache_controls", "policies", "model_spend", "model_max_budget", "created_at", "updated_at") = (
    SELECT CASE $3::jsonb ->> 'rollover_max_budget'
            WHEN 'increment' THEN r."rollover_max_budget" + v."rollover_max_budget"
            WHEN 'decrement' THEN r."rollover_max_budget" - v."rollover_max_budget"
            WHEN 'multiply' THEN r."rollover_max_budget" * v."rollover_max_budget"
            WHEN 'divide' THEN r."rollover_max_budget" / v."rollover_max_budget"
            ELSE CASE WHEN $2::jsonb ? 'rollover_max_budget' THEN v."rollover_max_budget" ELSE r."rollover_max_budget" END
        END,
        CASE $3::jsonb ->> 'rollover_credit'
            WHEN 'increment' THEN r."rollover_credit" + v."rollover_credit"
            WHEN 'decrement' THEN r."rollover_credit" - v."rollover_credit"
            WHEN 'multiply' THEN r."rollover_credit" * v."rollover_credit"
            WHEN 'divide' THEN r."rollover_credit" / v."rollover_credit"
            ELSE CASE WHEN $2::jsonb ? 'rollover_credit' THEN v."rollover_credit" ELSE r."rollover_credit" END
        END,
        CASE WHEN $2::jsonb ? 'budget_limits' THEN ($2::jsonb ->> 'budget_limits')::jsonb ELSE r."budget_limits" END,
        CASE WHEN $2::jsonb ? 'user_alias' THEN v."user_alias" ELSE r."user_alias" END,
        CASE WHEN $2::jsonb ? 'team_id' THEN v."team_id" ELSE r."team_id" END,
        CASE WHEN $2::jsonb ? 'sso_user_id' THEN v."sso_user_id" ELSE r."sso_user_id" END,
        CASE WHEN $2::jsonb ? 'organization_id' THEN v."organization_id" ELSE r."organization_id" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'password' THEN v."password" ELSE r."password" END,
        CASE WHEN $2::jsonb ? 'password_reset_required' THEN v."password_reset_required" ELSE r."password_reset_required" END,
        CASE WHEN $2::jsonb ? 'last_breach_check_at' THEN v."last_breach_check_at" ELSE r."last_breach_check_at" END,
        CASE $3::jsonb ->> 'teams'
            WHEN 'push' THEN r."teams" || v."teams"
            ELSE CASE WHEN $2::jsonb ? 'teams' THEN v."teams" ELSE r."teams" END
        END,
        CASE WHEN $2::jsonb ? 'user_role' THEN v."user_role" ELSE r."user_role" END,
        CASE $3::jsonb ->> 'max_budget'
            WHEN 'increment' THEN r."max_budget" + v."max_budget"
            WHEN 'decrement' THEN r."max_budget" - v."max_budget"
            WHEN 'multiply' THEN r."max_budget" * v."max_budget"
            WHEN 'divide' THEN r."max_budget" / v."max_budget"
            ELSE CASE WHEN $2::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END
        END,
        CASE $3::jsonb ->> 'spend'
            WHEN 'increment' THEN r."spend" + v."spend"
            WHEN 'decrement' THEN r."spend" - v."spend"
            WHEN 'multiply' THEN r."spend" * v."spend"
            WHEN 'divide' THEN r."spend" / v."spend"
            ELSE CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END
        END,
        CASE WHEN $2::jsonb ? 'user_email' THEN v."user_email" ELSE r."user_email" END,
        CASE $3::jsonb ->> 'models'
            WHEN 'push' THEN r."models" || v."models"
            ELSE CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END
        END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE $3::jsonb ->> 'max_parallel_requests'
            WHEN 'increment' THEN r."max_parallel_requests" + v."max_parallel_requests"
            WHEN 'decrement' THEN r."max_parallel_requests" - v."max_parallel_requests"
            WHEN 'multiply' THEN r."max_parallel_requests" * v."max_parallel_requests"
            WHEN 'divide' THEN r."max_parallel_requests" / v."max_parallel_requests"
            ELSE CASE WHEN $2::jsonb ? 'max_parallel_requests' THEN v."max_parallel_requests" ELSE r."max_parallel_requests" END
        END,
        CASE $3::jsonb ->> 'tpm_limit'
            WHEN 'increment' THEN r."tpm_limit" + v."tpm_limit"
            WHEN 'decrement' THEN r."tpm_limit" - v."tpm_limit"
            WHEN 'multiply' THEN r."tpm_limit" * v."tpm_limit"
            WHEN 'divide' THEN r."tpm_limit" / v."tpm_limit"
            ELSE CASE WHEN $2::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END
        END,
        CASE $3::jsonb ->> 'rpm_limit'
            WHEN 'increment' THEN r."rpm_limit" + v."rpm_limit"
            WHEN 'decrement' THEN r."rpm_limit" - v."rpm_limit"
            WHEN 'multiply' THEN r."rpm_limit" * v."rpm_limit"
            WHEN 'divide' THEN r."rpm_limit" / v."rpm_limit"
            ELSE CASE WHEN $2::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END
        END,
        CASE WHEN $2::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $2::jsonb ? 'budget_reset_at' THEN v."budget_reset_at" ELSE r."budget_reset_at" END,
        CASE $3::jsonb ->> 'allowed_cache_controls'
            WHEN 'push' THEN r."allowed_cache_controls" || v."allowed_cache_controls"
            ELSE CASE WHEN $2::jsonb ? 'allowed_cache_controls' THEN v."allowed_cache_controls" ELSE r."allowed_cache_controls" END
        END,
        CASE $3::jsonb ->> 'policies'
            WHEN 'push' THEN r."policies" || v."policies"
            ELSE CASE WHEN $2::jsonb ? 'policies' THEN v."policies" ELSE r."policies" END
        END,
        CASE WHEN $2::jsonb ? 'model_spend' THEN ($2::jsonb ->> 'model_spend')::jsonb ELSE r."model_spend" END,
        CASE WHEN $2::jsonb ? 'model_max_budget' THEN ($2::jsonb ->> 'model_max_budget')::jsonb ELSE r."model_max_budget" END,
        CASE WHEN $2::jsonb ? 'created_at' THEN v."created_at" ELSE r."created_at" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_UserTable", $2::jsonb) AS v
)
RETURNING (to_jsonb(r) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
    'budget_limits', r."budget_limits"::text,
    'last_breach_check_at', to_char(r."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'teams', COALESCE(to_jsonb(r."teams"), '[]'::jsonb),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
