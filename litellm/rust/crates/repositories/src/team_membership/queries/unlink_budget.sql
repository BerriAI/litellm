UPDATE "LiteLLM_TeamMembership"
SET budget_id = NULL
WHERE user_id = $1 AND team_id = $2
