SELECT jsonb_build_object(
    'rollover_max_budget', r."rollover_max_budget",
    'rollover_credit', r."rollover_credit",
    'budget_limits', r."budget_limits"::text,
    'user_id', r."user_id",
    'user_alias', r."user_alias",
    'team_id', r."team_id",
    'sso_user_id', r."sso_user_id",
    'organization_id', r."organization_id",
    'object_permission_id', r."object_permission_id",
    'password', r."password",
    'password_reset_required', r."password_reset_required",
    'last_breach_check_at', to_char(r."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'teams', COALESCE(to_jsonb(r."teams"), '[]'::jsonb),
    'user_role', r."user_role",
    'max_budget', r."max_budget",
    'spend', r."spend",
    'user_email', r."user_email",
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'max_parallel_requests', r."max_parallel_requests",
    'tpm_limit', r."tpm_limit",
    'rpm_limit', r."rpm_limit",
    'budget_duration', r."budget_duration",
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_UserTable" AS r
WHERE NOT EXISTS (
    SELECT 1 FROM jsonb_array_elements($1::jsonb) AS criteria(options)
    WHERE NOT EXISTS (
        SELECT 1 FROM jsonb_array_elements(options) AS terms(item)
        WHERE CASE item->>0
            WHEN 'user_role.eq' THEN r.user_role = item->>1
            WHEN 'user_id.in' THEN r.user_id IN (SELECT jsonb_array_elements_text(item->1))
            WHEN 'sso_user_id.in' THEN r.sso_user_id IN (SELECT jsonb_array_elements_text(item->1))
            WHEN 'user_id.contains' THEN r.user_id ILIKE (item->>1)
            WHEN 'user_email.contains' THEN r.user_email ILIKE (item->>1)
            WHEN 'user_alias.contains' THEN r.user_alias ILIKE (item->>1)
            WHEN 'teams.has' THEN (item->>1) = ANY(r.teams)
            WHEN 'organization_memberships.some' THEN EXISTS (
                SELECT 1 FROM "LiteLLM_OrganizationMembership" m
                WHERE m.user_id = r.user_id
                  AND m.organization_id IN (SELECT jsonb_array_elements_text(item->1))
            )
        END
    )
)
ORDER BY
    CASE ($2::text[])[1] WHEN 'user_id' THEN r.user_id WHEN 'user_email' THEN r.user_email WHEN 'user_alias' THEN r.user_alias WHEN 'user_role' THEN r.user_role END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-user_id' THEN r.user_id WHEN '-user_email' THEN r.user_email WHEN '-user_alias' THEN r.user_alias WHEN '-user_role' THEN r.user_role END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'sso_user_id' THEN r.sso_user_id END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-sso_user_id' THEN r.sso_user_id END DESC NULLS LAST,
    CASE ($2::text[])[1] WHEN 'spend' THEN r.spend END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-spend' THEN r.spend END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'max_budget' THEN r.max_budget END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-max_budget' THEN r.max_budget END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'created_at' THEN r.created_at END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-created_at' THEN r.created_at END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'updated_at' THEN r.updated_at END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-updated_at' THEN r.updated_at END DESC NULLS LAST,
    CASE WHEN ($2::text[])[2] = 'user_id' THEN r.user_id END ASC
LIMIT $3 OFFSET $4
