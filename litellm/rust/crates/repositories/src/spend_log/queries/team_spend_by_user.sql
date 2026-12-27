SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
        sl.team_id,
        sl."user" AS user_id,
        u.user_email,
        u.user_alias,
        SUM(sl.spend)::float AS spend,
        SUM(sl.prompt_tokens)::bigint AS prompt_tokens,
        SUM(sl.completion_tokens)::bigint AS completion_tokens,
        SUM(sl.total_tokens)::bigint AS total_tokens,
        COUNT(*)::bigint AS api_requests,
        COUNT(*) FILTER (WHERE sl.status IS DISTINCT FROM 'failure')::bigint AS successful_requests,
        COUNT(*) FILTER (WHERE sl.status = 'failure')::bigint AS failed_requests
    FROM "LiteLLM_SpendLogs" sl
    LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = sl."user"
    WHERE sl."startTime" >= $1::text::timestamp
        AND sl."startTime" < $2::text::timestamp + INTERVAL '1 day'
        AND sl.team_id = ANY($3::text[])
AND ($4::text IS NULL OR sl."user" = $4)
AND ($5::text[] IS NULL OR sl.api_key = ANY($5))
    GROUP BY sl.team_id, sl."user", u.user_email, u.user_alias
    ORDER BY spend DESC, sl.team_id, sl."user"
) AS result
