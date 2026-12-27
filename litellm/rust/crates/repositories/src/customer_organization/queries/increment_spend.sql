UPDATE "LiteLLM_CustomerOrganizationTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE customer_org_id = $1
