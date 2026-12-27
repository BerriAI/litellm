SELECT (to_jsonb(r) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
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
FROM "LiteLLM_UserTable" AS r
WHERE ($1::text IS NULL
    OR ($1 = 'id' AND r."user_id" = $2)
    OR ($1 = 'email' AND r."user_email" = $2)
    OR ($1 = 'username' AND (r."user_id" = $2 OR r."user_email" = $2)))
ORDER BY r."created_at" DESC, r."user_id" ASC LIMIT $3 OFFSET $4
