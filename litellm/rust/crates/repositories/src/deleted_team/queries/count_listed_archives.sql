SELECT COUNT(*) AS "count!"
FROM "LiteLLM_DeletedTeamTable" AS r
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
            WHEN 'members.has' THEN (item->>1) = ANY(r.members)
        END
    )
)
