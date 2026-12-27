SELECT COUNT(*) AS "locked!" FROM (
    SELECT 1 AS locked FROM "LiteLLM_TeamMembership" WHERE budget_id = ANY($1::text[]) ORDER BY team_id COLLATE "C", user_id COLLATE "C" FOR UPDATE
) AS locked_rows
