WITH page AS (
    SELECT r.*
    FROM "LiteLLM_UserTable" AS r
    WHERE r.budget_duration IS NOT NULL
      AND (r.budget_reset_at IS NULL OR r.budget_reset_at < ($1::timestamptz AT TIME ZONE 'UTC'))
    ORDER BY CASE WHEN $2::int4 > 0 THEN r.user_id END,
             CASE WHEN $2::int4 < 0 THEN r.user_id END DESC
    LIMIT abs($2::bigint)
)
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
FROM page AS r
ORDER BY CASE WHEN $2 IS NOT NULL THEN r.user_id END
