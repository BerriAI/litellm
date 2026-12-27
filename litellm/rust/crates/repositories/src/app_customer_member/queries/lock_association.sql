SELECT app_id FROM "LiteLLM_AppCustomerMemberTable" WHERE app_id = $1 AND customer_member_id = $2 FOR UPDATE
