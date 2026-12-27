SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        dts.tag,
        COUNT(DISTINCT vt.user_id) as unique_users,
        SUM(dts.api_requests) as total_requests,
        SUM(dts.successful_requests) as successful_requests,
        SUM(dts.failed_requests) as failed_requests,
        SUM(dts.prompt_tokens + dts.completion_tokens) as total_tokens,
        SUM(dts.spend) as total_spend
    FROM "LiteLLM_DailyTagSpend" dts
    LEFT JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
    WHERE dts.date BETWEEN $1 AND $2
        AND (
        CASE WHEN cardinality($3::text[]) > 0 THEN dts.tag = ANY($3)
             WHEN $4::text IS NOT NULL THEN dts.tag ILIKE '%' || $4 || '%'
             ELSE TRUE END
    )
    GROUP BY dts.tag
    ORDER BY total_requests DESC
) AS result
