DELETE FROM "LiteLLM_CustomerTeamTable" WHERE customer_team_id = ANY($1::text[])
