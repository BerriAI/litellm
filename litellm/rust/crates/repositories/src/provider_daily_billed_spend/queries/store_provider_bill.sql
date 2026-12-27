INSERT INTO "LiteLLM_ProviderDailyBilledSpend" (provider, date, billed_spend, scope, fetched_at)
SELECT $1, bill.day, bill.spend, $4, (NOW() AT TIME ZONE 'UTC')
FROM UNNEST($2::text[], $3::float8[]) AS bill(day, spend)
ON CONFLICT (provider, date)
DO UPDATE SET billed_spend = EXCLUDED.billed_spend, scope = EXCLUDED.scope, fetched_at = EXCLUDED.fetched_at
