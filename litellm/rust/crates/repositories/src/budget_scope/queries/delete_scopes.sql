DELETE FROM "LiteLLM_BudgetScope"
WHERE scope_id = ANY($1)
RETURNING match AS "matches: Json<ScopeMatch>"
