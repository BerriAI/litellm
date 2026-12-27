SELECT 1 AS locked FROM "LiteLLM_CustomerOrganizationTable" WHERE customer_org_id = (SELECT parent_org_id FROM "LiteLLM_CustomerMemberTable" WHERE customer_member_id = $1) FOR UPDATE
