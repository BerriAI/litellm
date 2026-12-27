UPDATE "LiteLLM_OrganizationTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE organization_id = $1
