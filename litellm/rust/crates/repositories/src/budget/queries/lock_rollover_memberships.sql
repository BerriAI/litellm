SELECT 1 AS locked FROM "LiteLLM_TeamMembership" WHERE budget_id = $1::text ORDER BY team_id COLLATE "C", user_id COLLATE "C" FOR UPDATE
