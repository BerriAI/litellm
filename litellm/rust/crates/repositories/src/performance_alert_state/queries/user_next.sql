SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_id AS resource_id FROM "LiteLLM_DailyUserSpend"
WHERE date BETWEEN $2 AND $1 AND user_id > $4 AND ($5::text IS NULL OR user_id <= $5) AND user_id <> '' AND octet_length(user_id) <= 1024
ORDER BY user_id LIMIT $3::int
) AS result
