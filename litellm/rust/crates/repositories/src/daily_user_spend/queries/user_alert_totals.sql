SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    user_id,
    COALESCE(SUM(spend) FILTER (WHERE date = $1), 0)::float AS daily_spend,
    COALESCE(SUM(spend) FILTER (WHERE date >= $2), 0)::float AS monthly_spend,
    COALESCE(SUM(spend) FILTER (WHERE date >= $3 AND date < $1), 0)::float AS baseline_spend
FROM "LiteLLM_DailyUserSpend"
WHERE date >= LEAST($2, $3) AND user_id IS NOT NULL
GROUP BY user_id
HAVING COALESCE(SUM(spend) FILTER (WHERE date >= $2), 0) > 0
) AS result
