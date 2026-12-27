SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT model_group AS resource_id FROM "LiteLLM_DailyModelUsage"
WHERE date BETWEEN $2 AND $1 AND model_group > $4 AND ($5::text IS NULL OR model_group <= $5) AND model_group <> '' AND octet_length(model_group) <= 1024
ORDER BY model_group LIMIT $3::int
) AS result
