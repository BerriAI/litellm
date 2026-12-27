SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "MonthlyGlobalSpend" ORDER BY "date"
) AS result
