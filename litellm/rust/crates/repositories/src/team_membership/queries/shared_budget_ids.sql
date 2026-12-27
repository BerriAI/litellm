SELECT budget_id AS "budget_id!"
FROM "LiteLLM_TeamMembership"
WHERE budget_id = ANY($1::text[])
GROUP BY budget_id HAVING count(*) > 1
