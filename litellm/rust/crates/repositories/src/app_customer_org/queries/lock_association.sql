SELECT app_id FROM "LiteLLM_AppCustomerOrgTable" WHERE app_id = $1 AND customer_org_id = $2 FOR UPDATE
