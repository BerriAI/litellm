INSERT INTO "LiteLLM_AppTable" AS r ("app_group_id", "resource_type", "resource_id", "alias", "budget_id", "default_tier_budget_id", "default_customer_member_budget_id", "auto_create_customers", "customer_margin", "created_by", "updated_by", "app_id", "updated_at")
SELECT v."app_group_id",
        v."resource_type",
        v."resource_id",
        v."alias",
        v."budget_id",
        v."default_tier_budget_id",
        v."default_customer_member_budget_id",
        CASE WHEN $1::jsonb ? 'auto_create_customers' THEN v."auto_create_customers" ELSE true END,
        v."customer_margin",
        v."created_by",
        v."updated_by",
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_AppTable", $1::jsonb) AS v
ON CONFLICT (resource_type, resource_id) DO NOTHING
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
