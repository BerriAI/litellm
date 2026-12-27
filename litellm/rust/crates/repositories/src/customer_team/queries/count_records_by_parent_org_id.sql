SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerTeamTable" AS r
WHERE r."parent_org_id" = $1
