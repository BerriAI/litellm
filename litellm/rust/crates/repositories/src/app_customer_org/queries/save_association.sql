INSERT INTO "LiteLLM_AppCustomerOrgTable" AS r ("app_id", "customer_org_id", "tier_budget_id", "budget_id", "budget_override_id", "budget_override_expires_at", "customer_member_budget_id")
SELECT v."app_id",
        v."customer_org_id",
        v."tier_budget_id",
        v."budget_id",
        v."budget_override_id",
        v."budget_override_expires_at",
        v."customer_member_budget_id"
FROM jsonb_populate_record(NULL::"LiteLLM_AppCustomerOrgTable", $1::jsonb) AS v
ON CONFLICT ("app_id", "customer_org_id") DO UPDATE
SET ("tier_budget_id", "budget_id", "budget_override_id", "budget_override_expires_at", "customer_member_budget_id") = (
    SELECT CASE WHEN $2::jsonb ? 'tier_budget_id' THEN v."tier_budget_id" ELSE r."tier_budget_id" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'budget_override_id' THEN v."budget_override_id" ELSE r."budget_override_id" END,
        CASE WHEN $2::jsonb ? 'budget_override_expires_at' THEN v."budget_override_expires_at" ELSE r."budget_override_expires_at" END,
        CASE WHEN $2::jsonb ? 'customer_member_budget_id' THEN v."customer_member_budget_id" ELSE r."customer_member_budget_id" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AppCustomerOrgTable", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
