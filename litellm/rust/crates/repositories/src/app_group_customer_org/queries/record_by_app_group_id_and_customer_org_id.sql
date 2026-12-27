SELECT to_jsonb(r) AS "row!: crate::RawJson"
FROM "LiteLLM_AppGroupCustomerOrgTable" AS r
WHERE r."app_group_id" = $1
  AND r."customer_org_id" = $2
