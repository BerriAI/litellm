SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT budget_id, budget_limits FROM "LiteLLM_BudgetTable"
WHERE budget_limits IS NOT NULL AND budget_id > $1
ORDER BY budget_id LIMIT $2
) AS result
