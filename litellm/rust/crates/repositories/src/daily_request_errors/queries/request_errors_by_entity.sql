SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT * FROM (
        SELECT 'key' AS kind, u.api_key AS id, MAX(v.key_alias) AS label,
            SUM(u.api_requests)::bigint AS api_requests, SUM(u.failed_requests)::bigint AS failed_requests
        FROM "LiteLLM_DailyUserSpend" u
        LEFT JOIN "LiteLLM_VerificationToken" v ON v.token = u.api_key
        WHERE u.date >= $1 AND u.date <= $2
        GROUP BY u.api_key HAVING SUM(u.failed_requests) > 0
        ORDER BY failed_requests DESC, id LIMIT $3
    ) keys
    UNION ALL
    SELECT * FROM (
        SELECT 'team' AS kind, t.team_id AS id, MAX(tt.team_alias) AS label,
            SUM(t.api_requests)::bigint, SUM(t.failed_requests)::bigint AS failed_requests
        FROM "LiteLLM_DailyTeamSpend" t
        LEFT JOIN "LiteLLM_TeamTable" tt ON tt.team_id = t.team_id
        WHERE t.date >= $1 AND t.date <= $2 AND t.team_id IS NOT NULL AND t.team_id <> ''
        GROUP BY t.team_id HAVING SUM(t.failed_requests) > 0
        ORDER BY failed_requests DESC, id LIMIT $3
    ) teams
    UNION ALL
    SELECT * FROM (
        SELECT 'user' AS kind, u.user_id AS id, MAX(ut.user_email) AS label,
            SUM(u.api_requests)::bigint, SUM(u.failed_requests)::bigint AS failed_requests
        FROM "LiteLLM_DailyUserSpend" u
        LEFT JOIN "LiteLLM_UserTable" ut ON ut.user_id = u.user_id
        WHERE u.date >= $1 AND u.date <= $2 AND u.user_id IS NOT NULL AND u.user_id <> ''
        GROUP BY u.user_id HAVING SUM(u.failed_requests) > 0
        ORDER BY failed_requests DESC, id LIMIT $3
    ) users
    UNION ALL
    SELECT * FROM (
        SELECT 'model' AS kind, u.model_group AS id, NULL::text AS label,
            SUM(u.api_requests)::bigint, SUM(u.failed_requests)::bigint AS failed_requests
        FROM "LiteLLM_DailyUserSpend" u
        WHERE u.date >= $1 AND u.date <= $2 AND u.model_group IS NOT NULL AND u.model_group <> ''
        GROUP BY u.model_group HAVING SUM(u.failed_requests) > 0
        ORDER BY failed_requests DESC, id LIMIT $3
    ) models
) AS result
