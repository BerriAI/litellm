SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT relname, relkind
FROM pg_class
WHERE relname = 'MonthlyGlobalSpend'
) AS result
