UPDATE "LiteLLM_CustomerMemberTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE customer_member_id = $1
