INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id, budget_id)
VALUES ($1, $2, $3)
ON CONFLICT (user_id, team_id) DO UPDATE SET budget_id = EXCLUDED.budget_id
