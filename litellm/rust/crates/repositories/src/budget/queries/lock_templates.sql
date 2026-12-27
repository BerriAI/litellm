SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id IN (SELECT unnest(budget_template_ids) FROM "LiteLLM_CustomerOrganizationTable" WHERE customer_org_id = $1) ORDER BY budget_id FOR UPDATE
