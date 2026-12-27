SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT DISTINCT api_key, tag
    FROM "LiteLLM_DailyTagSpend"
    WHERE api_key = ANY($1) AND model = $2 AND date BETWEEN $3 AND $4
      AND api_requests > 0 AND tag IS NOT NULL
) AS result
