UPDATE "LiteLLM_AppGroupCustomerOrgTable" AS r
SET ("budget_id") = (
    SELECT CASE WHEN $3::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AppGroupCustomerOrgTable", $3::jsonb) AS v
)
WHERE r."app_group_id" = $1 AND r."customer_org_id" = $2
RETURNING to_jsonb(r) AS "row!: crate::RawJson"
