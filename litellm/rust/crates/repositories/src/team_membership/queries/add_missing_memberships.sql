INSERT INTO "LiteLLM_TeamMembership" (team_id, user_id, budget_id)
SELECT team_id, user_id, budget_id
FROM jsonb_to_recordset($1::jsonb) AS members(team_id text, user_id text, budget_id text)
ON CONFLICT DO NOTHING
