UPDATE "LiteLLM_AppGroupCustomerOrgTable"
SET spend = spend + $3
WHERE app_group_id = $1 AND customer_org_id = $2
