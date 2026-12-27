SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT u.user_id FROM "LiteLLM_UserTable" u
    WHERE ($1::text IS NULL OR u.user_role = $1)
      AND ($2::text[] IS NULL
           OR CASE WHEN cardinality($2::text[]) = 1
              THEN u.user_id ILIKE '%' || ($2::text[])[1] || '%'
              ELSE u.user_id = ANY($2::text[]) END)
      AND ($3::text IS NULL OR u.user_email ILIKE '%' || $3 || '%')
      AND ($4::text IS NULL OR $4 = ANY(u.teams))
      AND ($5::boolean OR u.sso_user_id = ANY($6::text[]))
      AND (cardinality($7::text[]) = 0 OR EXISTS (
           SELECT 1 FROM "LiteLLM_OrganizationMembership" m
           WHERE m.user_id = u.user_id AND m.organization_id = ANY($7::text[])))
      AND ($8::text IS NULL OR u.user_id ILIKE '%' || $8 || '%'
           OR u.user_email ILIKE '%' || $8 || '%'
           OR u.user_alias ILIKE '%' || $8 || '%')
    ORDER BY
        CASE $12::text
            WHEN 'status' THEN CASE WHEN u.metadata->'scim_active' = 'false'::jsonb THEN 1 ELSE 0 END
            WHEN 'key_count' THEN (SELECT COUNT(*) FROM "LiteLLM_VerificationToken" k
                WHERE k.user_id = u.user_id AND k.team_id IS DISTINCT FROM $11::text)
        END ASC NULLS LAST,
        CASE $12::text
            WHEN '-status' THEN CASE WHEN u.metadata->'scim_active' = 'false'::jsonb THEN 1 ELSE 0 END
            WHEN '-key_count' THEN (SELECT COUNT(*) FROM "LiteLLM_VerificationToken" k
                WHERE k.user_id = u.user_id AND k.team_id IS DISTINCT FROM $11::text)
        END DESC NULLS LAST,
        u.user_id ASC
    LIMIT $9 OFFSET $10
) AS result
