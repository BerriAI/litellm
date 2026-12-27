SELECT 1 AS locked FROM "LiteLLM_CustomerMemberTable" WHERE customer_member_id = $1 FOR UPDATE
