WITH result AS (
WITH requested AS (
    SELECT * FROM jsonb_to_recordset($1::jsonb)
    AS r(id text, resource_id text, resource_type text, day text, start text)
) SELECT r.id, LEFT('Gateway', 1024) AS resource_name, d.date,
        COALESCE(SUM(d.spend), 0)::float8 AS spend,
        COALESCE(SUM(d.request_count), 0)::bigint AS requests,
        COALESCE(SUM(d.failed_requests), 0)::bigint AS failed,
        COALESCE(SUM(d.total_response_time_ms), 0)::bigint AS response_ms,
        COALESCE(SUM(d.timed_requests), 0)::bigint AS timed
    FROM requested r
    LEFT JOIN "LiteLLM_DailyModelUsage" d ON 'gateway' = r.resource_id AND d.date BETWEEN r.start AND r.day

    WHERE r.resource_type = 'gateway'
    GROUP BY r.id, LEFT('Gateway', 1024), d.date UNION ALL SELECT r.id, LEFT(r.resource_id, 1024) AS resource_name, d.date,
        COALESCE(SUM(d.spend), 0)::float8 AS spend,
        COALESCE(SUM(d.request_count), 0)::bigint AS requests,
        COALESCE(SUM(d.failed_requests), 0)::bigint AS failed,
        COALESCE(SUM(d.total_response_time_ms), 0)::bigint AS response_ms,
        COALESCE(SUM(d.timed_requests), 0)::bigint AS timed
    FROM requested r
    LEFT JOIN "LiteLLM_DailyModelUsage" d ON d.model_group = r.resource_id AND d.date BETWEEN r.start AND r.day

    WHERE r.resource_type = 'model'
    GROUP BY r.id, LEFT(r.resource_id, 1024), d.date UNION ALL SELECT r.id, LEFT(m.team_alias, 1024) AS resource_name, d.date,
        COALESCE(SUM(d.spend), 0)::float8 AS spend,
        COALESCE(SUM(d.api_requests), 0)::bigint AS requests,
        COALESCE(SUM(d.failed_requests), 0)::bigint AS failed,
        COALESCE(SUM(d.total_response_time_ms), 0)::bigint AS response_ms,
        COALESCE(SUM(d.timed_requests), 0)::bigint AS timed
    FROM requested r
    LEFT JOIN "LiteLLM_DailyTeamSpend" d ON d.team_id = r.resource_id AND d.date BETWEEN r.start AND r.day
    LEFT JOIN "LiteLLM_TeamTable" m ON m.team_id = r.resource_id
    WHERE r.resource_type = 'team'
    GROUP BY r.id, LEFT(m.team_alias, 1024), d.date UNION ALL SELECT r.id, LEFT(COALESCE(NULLIF(TRIM(m.user_email), ''), m.user_alias), 1024) AS resource_name, d.date,
        COALESCE(SUM(d.spend), 0)::float8 AS spend,
        COALESCE(SUM(d.api_requests), 0)::bigint AS requests,
        COALESCE(SUM(d.failed_requests), 0)::bigint AS failed,
        COALESCE(SUM(d.total_response_time_ms), 0)::bigint AS response_ms,
        COALESCE(SUM(d.timed_requests), 0)::bigint AS timed
    FROM requested r
    LEFT JOIN "LiteLLM_DailyUserSpend" d ON d.user_id = r.resource_id AND d.date BETWEEN r.start AND r.day
    LEFT JOIN "LiteLLM_UserTable" m ON m.user_id = r.resource_id
    WHERE r.resource_type = 'user'
    GROUP BY r.id, LEFT(COALESCE(NULLIF(TRIM(m.user_email), ''), m.user_alias), 1024), d.date UNION ALL SELECT r.id, LEFT(m.key_alias, 1024) AS resource_name, d.date,
        COALESCE(SUM(d.spend), 0)::float8 AS spend,
        COALESCE(SUM(d.api_requests), 0)::bigint AS requests,
        COALESCE(SUM(d.failed_requests), 0)::bigint AS failed,
        COALESCE(SUM(d.total_response_time_ms), 0)::bigint AS response_ms,
        COALESCE(SUM(d.timed_requests), 0)::bigint AS timed
    FROM requested r
    LEFT JOIN "LiteLLM_DailyUserSpend" d ON d.api_key = r.resource_id AND d.date BETWEEN r.start AND r.day
    LEFT JOIN "LiteLLM_VerificationToken" m ON m.token = r.resource_id
    WHERE r.resource_type = 'key'
    GROUP BY r.id, LEFT(m.key_alias, 1024), d.date ORDER BY id, date
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
