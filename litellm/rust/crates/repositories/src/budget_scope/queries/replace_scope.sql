UPDATE "LiteLLM_BudgetScope"
SET scope_id = $2,
    budget_id = $3,
    anchor_type = $4,
    anchor_id = $5,
    match = $6,
    group_by = $7,
    updated_by = $8,
    updated_at = CURRENT_TIMESTAMP
WHERE scope_id = $1
