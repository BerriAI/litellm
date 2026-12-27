SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "MonthlyGlobalSpendPerUserPerKey"  WHERE "user" = $1 ORDER BY "date"
) AS result
