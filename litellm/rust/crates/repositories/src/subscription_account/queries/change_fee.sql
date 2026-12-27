UPDATE "LiteLLM_SubscriptionAccountTable" AS r
SET ("monthly_fee", "currency", "billing_period_start", "label", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'monthly_fee' THEN v."monthly_fee" ELSE r."monthly_fee" END,
        CASE WHEN $2::jsonb ? 'currency' THEN v."currency" ELSE r."currency" END,
        CASE WHEN $2::jsonb ? 'billing_period_start' THEN v."billing_period_start" ELSE r."billing_period_start" END,
        CASE WHEN $2::jsonb ? 'label' THEN v."label" ELSE r."label" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_SubscriptionAccountTable", $2::jsonb) AS v
)
WHERE r."subscription_account_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
