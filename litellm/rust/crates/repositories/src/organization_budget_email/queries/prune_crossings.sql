WITH expired AS (
    SELECT mail.organization_id, mail.period, mail.percentage FROM "LiteLLM_OrganizationBudgetEmail" mail
    JOIN "LiteLLM_OrganizationTable" org USING (organization_id)
    JOIN "LiteLLM_BudgetTable" budget USING (budget_id)
    WHERE mail.next_attempt_at IS NULL AND mail.budget_reset_at < CURRENT_TIMESTAMP - INTERVAL '1 day'
      AND mail.budget_reset_at IS DISTINCT FROM budget.budget_reset_at
    ORDER BY mail.budget_reset_at LIMIT 32 FOR UPDATE OF mail SKIP LOCKED
)
DELETE FROM "LiteLLM_OrganizationBudgetEmail" mail USING expired
WHERE (mail.organization_id, mail.period, mail.percentage) = (expired.organization_id, expired.period, expired.percentage)
