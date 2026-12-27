SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT api_key AS resource_id FROM "LiteLLM_DailyUserSpend"
WHERE date BETWEEN $2 AND $1 AND api_key > $4 AND ($5::text IS NULL OR api_key <= $5) AND api_key <> '' AND octet_length(api_key) <= 1024 AND api_key ~ '^[0-9a-f]{64}$'
ORDER BY api_key LIMIT $3::int
) AS result
