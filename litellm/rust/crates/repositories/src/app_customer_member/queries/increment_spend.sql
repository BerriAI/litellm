UPDATE "LiteLLM_AppCustomerMemberTable"
SET spend = spend + $3
WHERE app_id = $1 AND customer_member_id = $2
