DELETE FROM "LiteLLM_CustomerMemberTable" WHERE customer_member_id = ANY($1::text[])
