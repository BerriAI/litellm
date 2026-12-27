SELECT jsonb_build_object('api_key', api_key, '_sum', jsonb_build_object('api_requests', sum(api_requests))) AS "row!: crate::RawJson"
FROM "LiteLLM_DailyUserSpend"
WHERE model = $1 AND date BETWEEN $2 AND $3 AND api_requests > 0
GROUP BY api_key
ORDER BY api_key OFFSET $4 LIMIT $5
