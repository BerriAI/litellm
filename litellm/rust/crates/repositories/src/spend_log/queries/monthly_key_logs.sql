SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "MonthlyGlobalSpendPerKey"
WHERE "api_key" = $1
ORDER BY "date"
) AS result
