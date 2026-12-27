INSERT INTO "LiteLLM_AppGroupCustomerOrgTable" AS r ("app_group_id", "customer_org_id")
SELECT v."app_group_id",
        v."customer_org_id"
FROM jsonb_populate_record(NULL::"LiteLLM_AppGroupCustomerOrgTable", $1::jsonb) AS v
ON CONFLICT (app_group_id, customer_org_id) DO NOTHING
RETURNING to_jsonb(r) AS "row!: crate::RawJson"
