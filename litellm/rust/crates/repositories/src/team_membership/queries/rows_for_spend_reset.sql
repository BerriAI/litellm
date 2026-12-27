SELECT to_jsonb(r) AS "row!: crate::RawJson"
FROM "LiteLLM_TeamMembership" AS r
WHERE r.budget_id = ANY($1::text[])
