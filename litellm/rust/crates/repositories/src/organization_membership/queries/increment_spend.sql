UPDATE "LiteLLM_OrganizationMembership"
SET spend = spend + $3,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE organization_id = $1 AND user_id = $2
