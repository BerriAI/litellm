INSERT INTO "LiteLLM_SubscriptionAccountTable" AS r ("custom_llm_provider", "account_id", "monthly_fee", "currency", "billing_period_start", "label", "created_by", "updated_by", "subscription_account_id", "updated_at")
SELECT v."custom_llm_provider",
        v."account_id",
        v."monthly_fee",
        v."currency",
        v."billing_period_start",
        v."label",
        v."created_by",
        v."updated_by",
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_SubscriptionAccountTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
