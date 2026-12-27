UPDATE "LiteLLM_TeamTable" AS r
SET ("admins", "blocked", "budget_duration", "max_budget", "max_parallel_requests", "members", "members_with_roles", "metadata", "models", "object_permission_id", "organization_id", "rpm_limit", "soft_budget", "spend", "team_alias", "tpm_limit", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'admins' THEN v."admins" ELSE r."admins" END,
        CASE WHEN $2::jsonb ? 'blocked' THEN v."blocked" ELSE r."blocked" END,
        CASE WHEN $2::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $2::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END,
        CASE WHEN $2::jsonb ? 'max_parallel_requests' THEN v."max_parallel_requests" ELSE r."max_parallel_requests" END,
        CASE WHEN $2::jsonb ? 'members' THEN v."members" ELSE r."members" END,
        CASE WHEN $2::jsonb ? 'members_with_roles' THEN ($2::jsonb ->> 'members_with_roles')::jsonb ELSE r."members_with_roles" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'organization_id' THEN v."organization_id" ELSE r."organization_id" END,
        CASE WHEN $2::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END,
        CASE WHEN $2::jsonb ? 'soft_budget' THEN v."soft_budget" ELSE r."soft_budget" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'team_alias' THEN v."team_alias" ELSE r."team_alias" END,
        CASE WHEN $2::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_TeamTable", $2::jsonb) AS v
)
WHERE r."team_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'admins', COALESCE(to_jsonb(r."admins"), '[]'::jsonb),
    'members', COALESCE(to_jsonb(r."members"), '[]'::jsonb),
    'members_with_roles', r."members_with_roles"::text,
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'router_settings', r."router_settings"::text,
    'team_member_permissions', COALESCE(to_jsonb(r."team_member_permissions"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'default_team_member_models', COALESCE(to_jsonb(r."default_team_member_models"), '[]'::jsonb),
    'budget_limits', r."budget_limits"::text
) AS "row!: crate::RawJson"
