SELECT s.scope_id,
       s.budget_id,
       s.match AS "matches: Json<ScopeMatch>",
       COALESCE(s.group_by, '{}') AS "group_by!",
       b.max_budget AS "max_budget!",
       b.budget_duration AS "budget_duration!"
FROM "LiteLLM_BudgetScope" AS s
JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = s.budget_id
WHERE s.budget_id = $1
ORDER BY s.created_at, s.scope_id
