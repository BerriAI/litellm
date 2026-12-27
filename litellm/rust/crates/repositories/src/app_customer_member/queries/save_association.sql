INSERT INTO "LiteLLM_AppCustomerMemberTable" AS r ("app_id", "customer_member_id", "budget_override_id", "budget_id", "budget_override_expires_at")
SELECT v."app_id",
        v."customer_member_id",
        v."budget_override_id",
        v."budget_id",
        v."budget_override_expires_at"
FROM jsonb_populate_record(NULL::"LiteLLM_AppCustomerMemberTable", $1::jsonb) AS v
ON CONFLICT ("app_id", "customer_member_id") DO UPDATE
SET ("budget_override_id", "budget_id", "budget_override_expires_at") = (
    SELECT CASE WHEN $2::jsonb ? 'budget_override_id' THEN v."budget_override_id" ELSE r."budget_override_id" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'budget_override_expires_at' THEN v."budget_override_expires_at" ELSE r."budget_override_expires_at" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AppCustomerMemberTable", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
