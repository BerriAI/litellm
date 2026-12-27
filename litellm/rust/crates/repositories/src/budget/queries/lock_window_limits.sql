SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT budget_limits FROM "LiteLLM_BudgetTable" WHERE budget_id = $1::text FOR UPDATE
) AS result
