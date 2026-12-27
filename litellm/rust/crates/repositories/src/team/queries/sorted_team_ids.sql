SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT r.team_id FROM "LiteLLM_TeamTable" r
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
        CASE $2::text
            WHEN 'organization_alias' THEN COALESCE(
                (SELECT NULLIF(o.organization_alias, '') FROM "LiteLLM_OrganizationTable" o
                 WHERE o.organization_id = r.organization_id), NULLIF(r.organization_id, ''))
        END ASC NULLS LAST,
        CASE $2::text
            WHEN '-organization_alias' THEN COALESCE(
                (SELECT NULLIF(o.organization_alias, '') FROM "LiteLLM_OrganizationTable" o
                 WHERE o.organization_id = r.organization_id), NULLIF(r.organization_id, ''))
        END DESC NULLS LAST,
        CASE $2::text
            WHEN 'members' THEN CASE WHEN jsonb_typeof(r.members_with_roles) = 'array' THEN jsonb_array_length(r.members_with_roles) ELSE 0 END
            WHEN 'models' THEN cardinality(r.models)
            WHEN 'keys_count' THEN (SELECT COUNT(*) FROM "LiteLLM_VerificationToken" k WHERE k.team_id = r.team_id)
        END ASC NULLS LAST,
        CASE $2::text
            WHEN '-members' THEN CASE WHEN jsonb_typeof(r.members_with_roles) = 'array' THEN jsonb_array_length(r.members_with_roles) ELSE 0 END
            WHEN '-models' THEN cardinality(r.models)
            WHEN '-keys_count' THEN (SELECT COUNT(*) FROM "LiteLLM_VerificationToken" k WHERE k.team_id = r.team_id)
        END DESC NULLS LAST,
        r.team_id ASC
    LIMIT $3 OFFSET $4
) AS result
