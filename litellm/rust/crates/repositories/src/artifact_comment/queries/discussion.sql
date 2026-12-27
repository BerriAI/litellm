SELECT to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'author', (
        SELECT (to_jsonb(j0) - 'lens_self_opted_out' - 'lens_admin_excluded') || jsonb_build_object(
            'budget_limits', j0."budget_limits"::text,
            'last_breach_check_at', to_char(j0."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'teams', COALESCE(to_jsonb(j0."teams"), '[]'::jsonb),
            'models', COALESCE(to_jsonb(j0."models"), '[]'::jsonb),
            'metadata', j0."metadata"::text,
            'budget_reset_at', to_char(j0."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'allowed_cache_controls', COALESCE(to_jsonb(j0."allowed_cache_controls"), '[]'::jsonb),
            'policies', COALESCE(to_jsonb(j0."policies"), '[]'::jsonb),
            'model_spend', j0."model_spend"::text,
            'model_max_budget', j0."model_max_budget"::text,
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_UserTable" AS j0
        WHERE j0."user_id" = r."user_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_ArtifactCommentTable" AS r
WHERE r.artifact_id = $1
ORDER BY r.created_at ASC, r.comment_id ASC LIMIT $2
