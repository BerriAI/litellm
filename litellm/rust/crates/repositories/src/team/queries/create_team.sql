INSERT INTO "LiteLLM_TeamTable" AS r ("team_id", "team_alias", "organization_id", "object_permission_id", "admins", "members", "members_with_roles", "metadata", "max_budget", "soft_budget", "spend", "models", "max_parallel_requests", "tpm_limit", "rpm_limit", "tpd_limit", "budget_duration", "budget_reset_at", "blocked", "created_at", "updated_at", "model_spend", "model_max_budget", "router_settings", "team_member_permissions", "access_group_ids", "policies", "default_team_member_models", "budget_limits", "model_id", "allow_team_guardrail_config")
SELECT CASE WHEN $1::jsonb ? 'team_id' THEN v."team_id" ELSE gen_random_uuid()::text END,
        v."team_alias",
        v."organization_id",
        v."object_permission_id",
        v."admins",
        v."members",
        CASE WHEN $1::jsonb ? 'members_with_roles' THEN ($1::jsonb ->> 'members_with_roles')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'metadata' THEN ($1::jsonb ->> 'metadata')::jsonb ELSE '{}'::jsonb END,
        v."max_budget",
        v."soft_budget",
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE 0.0 END,
        v."models",
        v."max_parallel_requests",
        v."tpm_limit",
        v."rpm_limit",
        v."tpd_limit",
        v."budget_duration",
        v."budget_reset_at",
        CASE WHEN $1::jsonb ? 'blocked' THEN v."blocked" ELSE false END,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'model_spend' THEN ($1::jsonb ->> 'model_spend')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'model_max_budget' THEN ($1::jsonb ->> 'model_max_budget')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'router_settings' THEN ($1::jsonb ->> 'router_settings')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'team_member_permissions' THEN v."team_member_permissions" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'access_group_ids' THEN v."access_group_ids" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'policies' THEN v."policies" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'default_team_member_models' THEN v."default_team_member_models" ELSE '{}' END,
        ($1::jsonb ->> 'budget_limits')::jsonb,
        v."model_id",
        CASE WHEN $1::jsonb ? 'allow_team_guardrail_config' THEN v."allow_team_guardrail_config" ELSE false END
FROM jsonb_populate_record(NULL::"LiteLLM_TeamTable", $1::jsonb) AS v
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
    'budget_limits', r."budget_limits"::text,
    'litellm_model_table', (
        SELECT (to_jsonb(j0) - 'aliases') || jsonb_build_object(
            'model_aliases', j0."aliases"::text,
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_ModelTable" AS j0
        WHERE j0."id" = r."model_id"
    )
) AS "row!: crate::RawJson"
