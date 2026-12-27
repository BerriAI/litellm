SELECT COUNT(*) AS "count!"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE ($1::text IS NULL OR parent_org_id = $1)
    AND ($2::text IS NULL OR parent_team_ids @> ARRAY[$2]::text[])
    AND ($3 = '' OR alias ILIKE $3 OR customer_member_id ILIKE $3)
