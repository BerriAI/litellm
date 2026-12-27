SELECT 1 AS locked FROM "LiteLLM_CustomerTeamTable" WHERE customer_team_id = $1 FOR UPDATE
