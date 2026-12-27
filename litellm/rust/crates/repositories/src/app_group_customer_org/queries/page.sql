SELECT to_jsonb(r) AS "row!: crate::RawJson"
FROM "LiteLLM_AppGroupCustomerOrgTable" AS r
WHERE r."app_group_id" = $1
ORDER BY r."customer_org_id" ASC
OFFSET $2
LIMIT $3
