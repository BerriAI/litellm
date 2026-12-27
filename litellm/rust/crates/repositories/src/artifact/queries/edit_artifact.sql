WITH saved AS (
    UPDATE "LiteLLM_ArtifactTable" AS r
    SET ("title", "visibility", "format", "storage_url", "updated_at") = (
        SELECT CASE WHEN $2::jsonb ? 'title' THEN v."title" ELSE r."title" END,
            CASE WHEN $2::jsonb ? 'visibility' THEN v."visibility" ELSE r."visibility" END,
            CASE WHEN $2::jsonb ? 'format' THEN v."format" ELSE r."format" END,
            CASE WHEN $2::jsonb ? 'storage_url' THEN v."storage_url" ELSE r."storage_url" END,
            CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
        FROM jsonb_populate_record(NULL::"LiteLLM_ArtifactTable", $2::jsonb) AS v
    )
    WHERE r."artifact_id" = $1
    RETURNING r.*
), removed_shares AS (
    DELETE FROM "LiteLLM_ArtifactShareTable" AS s USING saved
    WHERE s.artifact_id = saved.artifact_id AND $3::text[] IS NOT NULL
        AND NOT (s.user_id = ANY($3::text[]))
), removed_pages AS (
    DELETE FROM "LiteLLM_ArtifactPageTable" AS p USING saved
    WHERE p.artifact_id = saved.artifact_id AND $2::jsonb ? 'format' AND $4::text IS NULL
), added_shares AS (
    INSERT INTO "LiteLLM_ArtifactShareTable" (artifact_id, user_id)
    SELECT saved.artifact_id, unnest($3::text[]) FROM saved
    ON CONFLICT (artifact_id, user_id) DO NOTHING
), stored_page AS (
    INSERT INTO "LiteLLM_ArtifactPageTable" (artifact_id, html)
    SELECT saved.artifact_id, $4::text FROM saved WHERE $4::text IS NOT NULL
    ON CONFLICT (artifact_id) DO UPDATE SET html = EXCLUDED.html
)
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
        FROM (SELECT prior.user_id FROM "LiteLLM_ArtifactShareTable" prior WHERE prior.artifact_id = r.artifact_id AND $3::text[] IS NULL
            UNION ALL SELECT unnest($3::text[])) s
    ), '[]'::jsonb)
) AS "row!: crate::RawJson"
FROM saved r
