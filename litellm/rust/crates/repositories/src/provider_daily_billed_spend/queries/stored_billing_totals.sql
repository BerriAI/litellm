SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT date, billed_spend AS spend
FROM "LiteLLM_ProviderDailyBilledSpend"
WHERE provider = $1 AND date >= $2 AND date <= $3 AND scope = $4
) AS result
