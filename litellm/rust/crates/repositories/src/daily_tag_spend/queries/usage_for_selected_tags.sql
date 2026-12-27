SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH user_totals AS (
        SELECT
            vt.user_id,
            SUM(rollup.successful_requests) AS successful_requests,
            SUM(rollup.failed_requests) AS failed_requests,
            SUM(rollup.api_requests) AS total_requests,
            SUM(rollup.prompt_tokens + rollup.completion_tokens) AS total_tokens,
            SUM(rollup.spend) AS spend
        FROM "LiteLLM_DailyTagSpend" rollup
        JOIN "LiteLLM_VerificationToken" vt ON vt.token = rollup.api_key
        WHERE rollup.date >= $1 AND rollup.date <= $2 AND vt.user_id IS NOT NULL AND vt.user_id <> '' AND (
        CASE WHEN cardinality($3::text[]) > 0 THEN rollup.tag = ANY($3)
             WHEN $4::text IS NOT NULL THEN strpos(rollup.tag, $4) > 0
             ELSE TRUE END
    )
        GROUP BY vt.user_id
    ),
    top_tag AS (
        SELECT DISTINCT ON (vt.user_id) vt.user_id, rollup.tag
        FROM "LiteLLM_DailyTagSpend" rollup
        JOIN "LiteLLM_VerificationToken" vt ON vt.token = rollup.api_key
        WHERE rollup.date >= $1 AND rollup.date <= $2 AND (
        CASE WHEN cardinality($3::text[]) > 0 THEN rollup.tag = ANY($3)
             WHEN $4::text IS NOT NULL THEN strpos(rollup.tag, $4) > 0
             ELSE TRUE END
    )
        GROUP BY vt.user_id, rollup.tag
        ORDER BY
            vt.user_id,

            SUM(rollup.api_requests) DESC,
            rollup.tag
    )
    SELECT
        ut.user_id,
        u.user_email,
        tt.tag AS user_agent,
        ut.successful_requests,
        ut.failed_requests,
        ut.total_requests,
        ut.total_tokens,
        ut.spend
    FROM user_totals ut
    LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = ut.user_id
    JOIN top_tag tt ON tt.user_id = ut.user_id
) AS result
