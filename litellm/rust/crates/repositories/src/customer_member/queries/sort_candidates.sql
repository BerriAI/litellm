SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT customer_member_id AS entity_id, budget_id, budget_override_id, budget_override_expires_at FROM "LiteLLM_CustomerMemberTable" WHERE ($1::text IS NULL OR parent_org_id = $1) AND ($2::text IS NULL OR parent_team_ids @> ARRAY[$2]::text[]) AND ($3 = '' OR alias ILIKE $3 OR customer_member_id ILIKE $3) ORDER BY created_at ASC, customer_member_id ASC
) AS result
