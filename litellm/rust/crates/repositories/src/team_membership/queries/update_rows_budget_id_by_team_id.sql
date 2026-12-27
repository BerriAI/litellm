UPDATE "LiteLLM_TeamMembership" AS r
SET "budget_id" = $2
WHERE r."team_id" = $1
  AND r."budget_id" IS NULL
