SELECT to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) || jsonb_build_object(
    'owner', (SELECT (to_jsonb(owner) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
        'budget_limits', owner."budget_limits"::text,
        'last_breach_check_at', to_char(owner."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'teams', COALESCE(to_jsonb(owner."teams"), '[]'::jsonb),
        'models', COALESCE(to_jsonb(owner."models"), '[]'::jsonb),
        'metadata', owner."metadata"::text,
        'budget_reset_at', to_char(owner."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'allowed_cache_controls', COALESCE(to_jsonb(owner."allowed_cache_controls"), '[]'::jsonb),
        'policies', COALESCE(to_jsonb(owner."policies"), '[]'::jsonb),
        'model_spend', owner."model_spend"::text,
        'model_max_budget', owner."model_max_budget"::text,
        'created_at', to_char(owner."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'updated_at', to_char(owner."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
    ) FROM "LiteLLM_UserTable" AS owner WHERE owner.user_id = r.user_id),
    'shares', COALESCE((
        SELECT jsonb_agg(jsonb_build_object('artifact_id', r.artifact_id, 'user_id', s.user_id, 'user', (SELECT (to_jsonb(recipient) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
        'budget_limits', recipient."budget_limits"::text,
        'last_breach_check_at', to_char(recipient."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'teams', COALESCE(to_jsonb(recipient."teams"), '[]'::jsonb),
        'models', COALESCE(to_jsonb(recipient."models"), '[]'::jsonb),
        'metadata', recipient."metadata"::text,
        'budget_reset_at', to_char(recipient."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'allowed_cache_controls', COALESCE(to_jsonb(recipient."allowed_cache_controls"), '[]'::jsonb),
        'policies', COALESCE(to_jsonb(recipient."policies"), '[]'::jsonb),
        'model_spend', recipient."model_spend"::text,
        'model_max_budget', recipient."model_max_budget"::text,
        'created_at', to_char(recipient."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'updated_at', to_char(recipient."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
    ) FROM "LiteLLM_UserTable" AS recipient WHERE recipient.user_id = s.user_id)))
        FROM (SELECT prior.user_id FROM "LiteLLM_ArtifactShareTable" prior WHERE prior.artifact_id = r.artifact_id) s
    ), '[]'::jsonb),
    'pages', CASE WHEN $2 THEN COALESCE((
        SELECT jsonb_agg(jsonb_build_object('artifact_id', p.artifact_id, 'content', p.html))
        FROM "LiteLLM_ArtifactPageTable" AS p WHERE p.artifact_id = r.artifact_id
    ), '[]'::jsonb) END
) AS "row!: crate::RawJson"
FROM "LiteLLM_ArtifactTable" r WHERE r.artifact_id = $1
