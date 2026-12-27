UPDATE "LiteLLM_OrganizationBudgetEmail"
SET next_attempt_at = CURRENT_TIMESTAMP + INTERVAL '60 seconds'
WHERE organization_id = $1 AND period = $2 AND percentage = $3 AND attempt = $4 AND $5 = ANY(pending)
