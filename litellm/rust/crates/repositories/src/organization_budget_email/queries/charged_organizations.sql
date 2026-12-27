SELECT to_jsonb(result) || jsonb_build_object('budget_reset_at', to_char(result."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT org.organization_id, org.spend, org.metadata->'max_budget_alert_emails' AS recipients,
       budget.max_budget, budget.budget_reset_at
FROM "LiteLLM_OrganizationTable" org
JOIN "LiteLLM_BudgetTable" budget ON budget.budget_id = org.budget_id
WHERE org.organization_id = ANY($1::text[])
  AND org.metadata ? 'max_budget_alert_emails'
  AND budget.max_budget > 0 AND budget.max_budget < 'Infinity'::float8
) AS result
