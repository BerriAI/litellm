UPDATE "LiteLLM_OrganizationBudgetEmail"
SET pending = array_remove(pending, $5::text),
    next_attempt_at = CASE WHEN cardinality(pending) = 1 THEN NULL ELSE next_attempt_at END
WHERE organization_id = $1 AND period = $2 AND percentage = $3 AND attempt = $4 AND $5 = ANY(pending)
