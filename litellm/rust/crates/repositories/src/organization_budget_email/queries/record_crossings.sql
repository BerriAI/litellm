INSERT INTO "LiteLLM_OrganizationBudgetEmail"
    (organization_id, period, budget_reset_at, spend, max_budget, percentage, pending)
SELECT organization_id, period, budget_reset_at, spend, max_budget, percentage, pending
FROM jsonb_to_recordset($1::jsonb) AS crossing(
    organization_id text, period text, budget_reset_at timestamp, spend float8,
    max_budget float8, percentage text, pending text[])
ON CONFLICT (organization_id, period, percentage) DO NOTHING
