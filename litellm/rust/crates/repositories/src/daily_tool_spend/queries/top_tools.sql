SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT tool_name, jsonb_build_object(
        'spend', SUM(spend), 'request_count', SUM(request_count), 'total_tokens', SUM(total_tokens)
    ) AS "_sum"
    FROM "LiteLLM_DailyToolSpend"
    WHERE date BETWEEN $1 AND $2
    GROUP BY tool_name
    ORDER BY SUM(spend) DESC LIMIT $3::int
) AS result
