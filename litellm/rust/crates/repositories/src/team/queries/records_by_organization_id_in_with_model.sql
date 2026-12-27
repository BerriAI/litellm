SELECT to_jsonb(r) || jsonb_build_object(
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
FROM "LiteLLM_TeamTable" AS r
WHERE r."organization_id" = ANY($1::text[])
