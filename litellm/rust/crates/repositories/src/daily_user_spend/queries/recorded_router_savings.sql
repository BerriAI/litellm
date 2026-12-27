SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT COALESCE(SUM(autorouter_savings_spend), 0)::float8 AS saved
FROM "LiteLLM_DailyUserSpend"
WHERE date >= $1 AND date <= $2
  AND ($3::text IS NULL OR api_key = $3)
  AND ($4::text IS NULL OR user_id = $4)
) AS result
