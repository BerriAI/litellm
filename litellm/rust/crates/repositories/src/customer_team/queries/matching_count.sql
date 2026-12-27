SELECT COUNT(*) AS "count!"
FROM "LiteLLM_CustomerTeamTable" AS r
WHERE ($1::text IS NULL OR parent_org_id = $1)
