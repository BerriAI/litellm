SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT user_id, date, jsonb_build_object('spend',SUM(spend),'api_requests',SUM(api_requests)) AS "_sum"
    FROM "LiteLLM_DailyUserSpend"
    WHERE date BETWEEN $1 AND $2
    GROUP BY user_id, date
    ORDER BY date ASC
) AS result
