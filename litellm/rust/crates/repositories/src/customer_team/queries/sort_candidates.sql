SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT customer_team_id AS entity_id, budget_id, budget_override_id, budget_override_expires_at FROM "LiteLLM_CustomerTeamTable" WHERE ($1::text IS NULL OR parent_org_id = $1) ORDER BY created_at ASC, customer_team_id ASC
) AS result
