SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "Last30dKeysBySpend"
) AS result
