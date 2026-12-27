WITH options AS (
    SELECT * FROM jsonb_to_record($1::jsonb) AS q(
        viewer text, team_ids text[], own boolean, all_others boolean,
        shared boolean, everyone boolean, include_team boolean,
        newest boolean, title text, owner_name text
    )
), visible AS (
    SELECT a.artifact_id,
        CASE WHEN q.newest THEN a.created_at ELSE a.updated_at END AS sort_at
    FROM "LiteLLM_ArtifactTable" a
    CROSS JOIN options q
    JOIN "LiteLLM_UserTable" u ON u.user_id = a.user_id
    LEFT JOIN "LiteLLM_TeamTable" team ON team.team_id = a.team_id
    CROSS JOIN LATERAL (
        SELECT COALESCE(
            $2::jsonb->'artifact'->a.artifact_id,
            $2::jsonb->'user'->a.user_id,
            $2::jsonb->'team'->a.team_id,
            CASE WHEN $2::jsonb ? 'organization' THEN
                $2::jsonb->'organization'->COALESCE(team.organization_id, (
                    SELECT min(m.organization_id) FROM "LiteLLM_OrganizationMembership" AS m
                    WHERE m.user_id = a.user_id HAVING count(*) = 1
                ))
            END,
            $2::jsonb->'gateway'->'',
            '["users","team","everyone"]'::jsonb
        ) AS grants
    ) access
    WHERE (q.title IS NULL OR a.title ILIKE q.title)
        AND (q.owner_name IS NULL OR u.user_id ILIKE q.owner_name OR u.user_email ILIKE q.owner_name)
        AND (
            (q.own AND a.user_id = q.viewer)
            OR (q.all_others AND a.user_id <> q.viewer)
            OR ((a.user_id <> q.viewer OR q.newest) AND (
                (q.everyone AND a.visibility = 'everyone' AND access.grants ? 'everyone')
                OR (q.shared AND a.visibility = 'team' AND a.team_id = ANY(q.team_ids) AND access.grants ? 'team')
                OR (q.shared AND access.grants ? 'users' AND EXISTS (
                    SELECT 1 FROM "LiteLLM_ArtifactShareTable" s
                    WHERE s.artifact_id = a.artifact_id AND s.user_id = q.viewer
                ))
            ))
        )
    ORDER BY sort_at DESC, a.artifact_id ASC OFFSET $3 LIMIT $4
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
        FROM (SELECT prior.user_id FROM "LiteLLM_ArtifactShareTable" prior WHERE prior.artifact_id = r.artifact_id) s
    ), '[]'::jsonb),
    'team', CASE WHEN ($1::jsonb->>'include_team')::boolean THEN (SELECT to_jsonb(team) || jsonb_build_object(
        'admins', COALESCE(to_jsonb(team."admins"), '[]'::jsonb),
        'members', COALESCE(to_jsonb(team."members"), '[]'::jsonb),
        'members_with_roles', team."members_with_roles"::text,
        'metadata', team."metadata"::text,
        'models', COALESCE(to_jsonb(team."models"), '[]'::jsonb),
        'budget_reset_at', to_char(team."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'created_at', to_char(team."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'updated_at', to_char(team."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
        'model_spend', team."model_spend"::text,
        'model_max_budget', team."model_max_budget"::text,
        'router_settings', team."router_settings"::text,
        'team_member_permissions', COALESCE(to_jsonb(team."team_member_permissions"), '[]'::jsonb),
        'access_group_ids', COALESCE(to_jsonb(team."access_group_ids"), '[]'::jsonb),
        'policies', COALESCE(to_jsonb(team."policies"), '[]'::jsonb),
        'default_team_member_models', COALESCE(to_jsonb(team."default_team_member_models"), '[]'::jsonb),
        'budget_limits', team."budget_limits"::text
    ) FROM "LiteLLM_TeamTable" AS team WHERE team.team_id = r.team_id) END
) AS "row!: crate::RawJson"
FROM visible JOIN "LiteLLM_ArtifactTable" r USING(artifact_id)
ORDER BY visible.sort_at DESC, r.artifact_id ASC
