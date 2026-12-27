UPDATE "LiteLLM_AppCustomerOrgTable"
SET spend = spend + $3
WHERE app_id = $1 AND customer_org_id = $2
