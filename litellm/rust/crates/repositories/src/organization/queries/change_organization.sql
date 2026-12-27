UPDATE "LiteLLM_OrganizationTable" AS r
SET ("organization_alias", "budget_id", "metadata", "models", "spend", "model_spend", "object_permission_id", "updated_at", "updated_by") = (
    SELECT CASE WHEN $2::jsonb ? 'organization_alias' THEN v."organization_alias" ELSE r."organization_alias" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'model_spend' THEN ($2::jsonb ->> 'model_spend')::jsonb ELSE r."model_spend" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END
    FROM jsonb_populate_record(NULL::"LiteLLM_OrganizationTable", $2::jsonb) AS v
)
WHERE r."organization_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'members', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j0) || jsonb_build_object(
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )), '[]'::jsonb)
        FROM "LiteLLM_OrganizationMembership" AS j0
        WHERE j0."organization_id" = r."organization_id"
    ),
    'teams', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j1) || jsonb_build_object(
            'admins', COALESCE(to_jsonb(j1."admins"), '[]'::jsonb),
            'members', COALESCE(to_jsonb(j1."members"), '[]'::jsonb),
            'members_with_roles', j1."members_with_roles"::text,
            'metadata', j1."metadata"::text,
            'models', COALESCE(to_jsonb(j1."models"), '[]'::jsonb),
            'budget_reset_at', to_char(j1."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j1."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j1."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'model_spend', j1."model_spend"::text,
            'model_max_budget', j1."model_max_budget"::text,
            'router_settings', j1."router_settings"::text,
            'team_member_permissions', COALESCE(to_jsonb(j1."team_member_permissions"), '[]'::jsonb),
            'access_group_ids', COALESCE(to_jsonb(j1."access_group_ids"), '[]'::jsonb),
            'policies', COALESCE(to_jsonb(j1."policies"), '[]'::jsonb),
            'default_team_member_models', COALESCE(to_jsonb(j1."default_team_member_models"), '[]'::jsonb),
            'budget_limits', j1."budget_limits"::text
        )), '[]'::jsonb)
        FROM "LiteLLM_TeamTable" AS j1
        WHERE j1."organization_id" = r."organization_id"
    ),
    'litellm_budget_table', (
        SELECT to_jsonb(j2) || jsonb_build_object(
            'model_max_budget', j2."model_max_budget"::text,
            'model_tpm_limit', j2."model_tpm_limit"::text,
            'model_rpm_limit', j2."model_rpm_limit"::text,
            'budget_limits', j2."budget_limits"::text,
            'budget_reset_at', to_char(j2."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'allowed_models', COALESCE(to_jsonb(j2."allowed_models"), '[]'::jsonb),
            'temp_budget_expiry', to_char(j2."temp_budget_expiry", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j2."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j2."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_BudgetTable" AS j2
        WHERE j2."budget_id" = r."budget_id"
    )
) AS "row!: crate::RawJson"
