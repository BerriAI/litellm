SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "MonthlyGlobalSpendPerUserPerKey"
WHERE "api_key" = $1 AND "user" = $2
ORDER BY "date"
) AS result
