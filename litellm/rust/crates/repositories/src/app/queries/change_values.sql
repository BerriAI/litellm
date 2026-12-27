UPDATE "LiteLLM_AppTable" AS r
SET ("app_group_id", "alias", "budget_id", "default_tier_budget_id", "default_customer_member_budget_id", "auto_create_customers", "customer_margin", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'app_group_id' THEN v."app_group_id" ELSE r."app_group_id" END,
        CASE WHEN $2::jsonb ? 'alias' THEN v."alias" ELSE r."alias" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'default_tier_budget_id' THEN v."default_tier_budget_id" ELSE r."default_tier_budget_id" END,
        CASE WHEN $2::jsonb ? 'default_customer_member_budget_id' THEN v."default_customer_member_budget_id" ELSE r."default_customer_member_budget_id" END,
        CASE WHEN $2::jsonb ? 'auto_create_customers' THEN v."auto_create_customers" ELSE r."auto_create_customers" END,
        CASE WHEN $2::jsonb ? 'customer_margin' THEN v."customer_margin" ELSE r."customer_margin" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_AppTable", $2::jsonb) AS v
)
WHERE r."app_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
