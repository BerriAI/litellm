SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT parent_org_id AS customer_org_id, COUNT(customer_member_id) AS member_count FROM "LiteLLM_CustomerMemberTable" WHERE parent_org_id = ANY($1::text[]) GROUP BY parent_org_id
) AS result
