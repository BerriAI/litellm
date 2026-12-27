SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "Last30dModelsBySpend" LIMIT $1
) AS result
