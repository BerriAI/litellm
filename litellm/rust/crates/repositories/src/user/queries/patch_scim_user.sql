UPDATE "LiteLLM_UserTable" AS r
SET ("user_alias", "user_email", "user_role", "sso_user_id", "metadata", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'user_alias' THEN v."user_alias" ELSE r."user_alias" END,
        CASE WHEN $2::jsonb ? 'user_email' THEN v."user_email" ELSE r."user_email" END,
        CASE WHEN $2::jsonb ? 'user_role' THEN v."user_role" ELSE r."user_role" END,
        CASE WHEN $2::jsonb ? 'sso_user_id' THEN v."sso_user_id" ELSE r."sso_user_id" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_UserTable", $2::jsonb) AS v
)
WHERE r."user_id" = $1
RETURNING jsonb_build_object(
    'rollover_max_budget', r."rollover_max_budget",
    'rollover_credit', r."rollover_credit",
    'budget_limits', r."budget_limits"::text,
    'user_id', r."user_id",
    'user_alias', r."user_alias",
    'team_id', r."team_id",
    'sso_user_id', r."sso_user_id",
    'organization_id', r."organization_id",
    'object_permission_id', r."object_permission_id",
    'password', r."password",
    'password_reset_required', r."password_reset_required",
    'last_breach_check_at', to_char(r."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'teams', COALESCE(to_jsonb(r."teams"), '[]'::jsonb),
    'user_role', r."user_role",
    'max_budget', r."max_budget",
    'spend', r."spend",
    'user_email', r."user_email",
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'max_parallel_requests', r."max_parallel_requests",
    'tpm_limit', r."tpm_limit",
    'rpm_limit', r."rpm_limit",
    'budget_duration', r."budget_duration",
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
