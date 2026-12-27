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
WHERE NOT EXISTS (
    SELECT 1 FROM jsonb_array_elements($1::jsonb) AS criteria(options)
    WHERE NOT EXISTS (
        SELECT 1 FROM jsonb_array_elements(options) AS terms(item)
        WHERE CASE item->>0
            WHEN 'team_id.eq' THEN r.team_id = item->>1
            WHEN 'team_id.in' THEN r.team_id IN (SELECT jsonb_array_elements_text(item->1))
            WHEN 'team_id.contains' THEN r.team_id ILIKE (item->>1)
            WHEN 'team_id.startsWith' THEN r.team_id LIKE (item->>1)
            WHEN 'team_alias.eq' THEN r.team_alias = item->>1
            WHEN 'team_alias.in' THEN r.team_alias IN (SELECT jsonb_array_elements_text(item->1))
            WHEN 'team_alias.contains' THEN r.team_alias ILIKE (item->>1)
            WHEN 'team_alias.startsWith' THEN r.team_alias LIKE (item->>1)
            WHEN 'organization_id.eq' THEN r.organization_id = item->>1
            WHEN 'organization_id.in' THEN r.organization_id IN (SELECT jsonb_array_elements_text(item->1))
            WHEN 'organization_id.contains' THEN r.organization_id ILIKE (item->>1)
            WHEN 'organization_id.startsWith' THEN r.organization_id LIKE (item->>1)
        END
    )
)
ORDER BY
    CASE ($2::text[])[1] WHEN 'team_id' THEN r.team_id WHEN 'team_alias' THEN r.team_alias END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-team_id' THEN r.team_id WHEN '-team_alias' THEN r.team_alias END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'max_budget' THEN r.max_budget WHEN 'spend' THEN r.spend END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-max_budget' THEN r.max_budget WHEN '-spend' THEN r.spend END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'tpm_limit' THEN r.tpm_limit WHEN 'rpm_limit' THEN r.rpm_limit END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-tpm_limit' THEN r.tpm_limit WHEN '-rpm_limit' THEN r.rpm_limit END DESC NULLS FIRST,
    CASE ($2::text[])[1] WHEN 'created_at' THEN r.created_at WHEN 'updated_at' THEN r.updated_at END ASC NULLS LAST,
    CASE ($2::text[])[1] WHEN '-created_at' THEN r.created_at WHEN '-updated_at' THEN r.updated_at END DESC NULLS FIRST,
    CASE WHEN ($2::text[])[2] = 'team_id' THEN r.team_id END ASC
LIMIT $3 OFFSET $4
