SELECT (to_jsonb(r) - 'aliases') || jsonb_build_object(
    'model_aliases', r."aliases"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'team', (
        SELECT to_jsonb(j0) || jsonb_build_object(
            'admins', COALESCE(to_jsonb(j0."admins"), '[]'::jsonb),
            'members', COALESCE(to_jsonb(j0."members"), '[]'::jsonb),
            'members_with_roles', j0."members_with_roles"::text,
            'metadata', j0."metadata"::text,
            'models', COALESCE(to_jsonb(j0."models"), '[]'::jsonb),
            'budget_reset_at', to_char(j0."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'model_spend', j0."model_spend"::text,
            'model_max_budget', j0."model_max_budget"::text,
            'router_settings', j0."router_settings"::text,
            'team_member_permissions', COALESCE(to_jsonb(j0."team_member_permissions"), '[]'::jsonb),
            'access_group_ids', COALESCE(to_jsonb(j0."access_group_ids"), '[]'::jsonb),
            'policies', COALESCE(to_jsonb(j0."policies"), '[]'::jsonb),
            'default_team_member_models', COALESCE(to_jsonb(j0."default_team_member_models"), '[]'::jsonb),
            'budget_limits', j0."budget_limits"::text
        )
        FROM "LiteLLM_TeamTable" AS j0
        WHERE j0."model_id" = r."id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_ModelTable" AS r
