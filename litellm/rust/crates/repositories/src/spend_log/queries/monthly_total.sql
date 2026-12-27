SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT SUM(spend) as total_spend FROM "MonthlyGlobalSpend"
) AS result
