UPDATE "LiteLLM_UserTable" AS r
SET ("password", "password_reset_required", "last_breach_check_at", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'password' THEN v."password" ELSE r."password" END,
        CASE WHEN $2::jsonb ? 'password_reset_required' THEN v."password_reset_required" ELSE r."password_reset_required" END,
        CASE WHEN $2::jsonb ? 'last_breach_check_at' THEN v."last_breach_check_at" ELSE r."last_breach_check_at" END,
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
