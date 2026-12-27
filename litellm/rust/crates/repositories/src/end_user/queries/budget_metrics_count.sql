SELECT COUNT(*) AS "count!" FROM "LiteLLM_EndUserTable" r WHERE ($1::boolean OR r.budget_id IS NOT NULL)
