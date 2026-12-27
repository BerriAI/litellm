DELETE FROM "LiteLLM_TeamTable" WHERE team_id = ANY($1::text[])
