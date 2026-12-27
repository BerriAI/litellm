SELECT COUNT(*) AS "count!"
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
