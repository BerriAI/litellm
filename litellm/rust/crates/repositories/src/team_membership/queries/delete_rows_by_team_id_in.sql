DELETE FROM "LiteLLM_TeamMembership" WHERE team_id = ANY($1::text[])
