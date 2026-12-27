SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH scanned AS (
        SELECT COALESCE(NULLIF(session_id, ''), request_id) AS session_key, api_key, "startTime", status, call_type, "endTime", request_id
        FROM "LiteLLM_SpendLogs"
        WHERE ($4::text[] IS NULL OR organization_id = ANY($4))
          AND (($1::jsonb ->> 'unrestricted')::boolean OR "user" = ($1 ->> 'owner') OR team_id = ANY($6::text[]))
          AND ($5::text[] IS NULL OR api_key = ANY($5))
          AND api_key <> ALL($7::text[])
          AND (
            (  ($2::timestamptz IS NULL OR "startTime" >= ($2 AT TIME ZONE 'UTC'))
               AND ($3::timestamptz IS NULL OR "startTime" <= ($3 AT TIME ZONE 'UTC'))
               AND (($1 ->> 'search') IS NULL OR ($1 ->> 'search') IN
                    (request_id, litellm_call_id, api_key, team_id, "user", end_user, session_id, model_id)))
            OR (($1 ->> 'search_all_dates')::boolean AND request_id = ($1 ->> 'search'))
        )
          AND (($1 ->> 'request_id') IS NULL OR request_id = ($1 ->> 'request_id') OR litellm_call_id = ($1 ->> 'request_id'))
          AND (($1 ->> 'api_key') IS NULL OR api_key = ($1 ->> 'api_key'))
          AND (($1 ->> 'user') IS NULL OR "user" = ($1 ->> 'user'))
          AND (($1 ->> 'team_id') IS NULL OR team_id = ($1 ->> 'team_id'))
          AND (($1 ->> 'model') IS NULL OR model = ($1 ->> 'model'))
          AND (($1 ->> 'model_id') IS NULL OR model_id = ($1 ->> 'model_id'))
          AND (($1 ->> 'model_group') IS NULL OR model_group = ($1 ->> 'model_group'))
          AND (($1 ->> 'end_user') IS NULL OR end_user = ($1 ->> 'end_user'))
          AND (($1 ->> 'session_pattern') IS NULL OR session_id LIKE ($1 ->> 'session_pattern'))
          AND (($1 ->> 'row_status') IS NULL OR COALESCE(status, 'success') = ($1 ->> 'row_status'))
          AND (($1 ->> 'cache_hit') IS NULL OR COALESCE(LOWER(cache_hit) = 'true', FALSE) = ($1 ->> 'cache_hit')::boolean)
          AND (($1 ->> 'span_type') IS NULL OR CASE
            WHEN call_type IN ('call_mcp_tool', 'list_mcp_tools') THEN 'mcp'
            WHEN call_type = 'asend_message' THEN 'agent'
            WHEN call_type IN ('acreate_batch', 'create_batch', 'aretrieve_batch', 'retrieve_batch') THEN 'batch'
            ELSE 'llm'
        END = ($1 ->> 'span_type'))
          AND (($1 ->> 'min_spend') IS NULL OR spend >= ($1 ->> 'min_spend')::float8)
          AND (($1 ->> 'max_spend') IS NULL OR spend <= ($1 ->> 'max_spend')::float8)
          AND (($1 ->> 'key_alias') IS NULL OR api_key = ($1 ->> 'key_alias') OR api_key IN (
            SELECT token FROM "LiteLLM_VerificationToken" WHERE key_alias = ($1 ->> 'key_alias')
            UNION ALL SELECT token FROM "LiteLLM_DeletedVerificationToken" WHERE key_alias = ($1 ->> 'key_alias')
        ))
          AND (($1 ->> 'project_id') IS NULL OR api_key IN (
            SELECT token FROM "LiteLLM_VerificationToken" WHERE project_id = ($1 ->> 'project_id')
            UNION ALL SELECT token FROM "LiteLLM_DeletedVerificationToken" WHERE project_id = ($1 ->> 'project_id')
        ))
          AND (($1 ->> 'error_code') IS NULL OR metadata -> 'error_information' ->> 'error_code' = ($1 ->> 'error_code'))
          AND (($1 ->> 'error_pattern') IS NULL OR metadata -> 'error_information' ->> 'error_message' LIKE ($1 ->> 'error_pattern'))
          AND (($1 ->> 'used_client_oauth_token') IS NULL OR metadata ->> 'used_client_oauth_token' = ($1 ->> 'used_client_oauth_token'))
        ORDER BY CASE WHEN $8::bigint IS NOT NULL THEN "startTime" END DESC LIMIT $8
    ), sessions AS (
        SELECT session_key, api_key, MAX("startTime") AS last_activity FROM scanned
        WHERE ($1 ->> 'session_status') IS NULL
        GROUP BY session_key, api_key
        UNION ALL
        SELECT session_key, api_key, last_activity FROM (
            SELECT DISTINCT ON (session_key, api_key) session_key, api_key, status,
                   MAX("startTime") OVER (PARTITION BY session_key, api_key) AS last_activity
            FROM scanned
            WHERE ($1 ->> 'session_status') IS NOT NULL
            ORDER BY session_key, api_key, (call_type = 'asend_message') DESC,
             CASE WHEN call_type = 'asend_message' THEN "endTime" END DESC NULLS LAST,
             call_type IN ('call_mcp_tool', 'list_mcp_tools'), "startTime" DESC, request_id
        ) AS outcomes WHERE (($1 ->> 'session_status') IS NULL OR COALESCE(status, 'success') = ($1 ->> 'session_status'))
    ), summary AS (
        SELECT COUNT(*) AS rows_read, MIN("startTime") AS oldest,
               (SELECT COUNT(*) FROM sessions) AS session_count
        FROM scanned
    )
    SELECT page.session_key, page.api_key, page.last_activity::text AS last_activity,
           page.last_activity > summary.oldest AS settled, summary.rows_read, summary.session_count
    FROM summary LEFT JOIN LATERAL (
        SELECT session_key, api_key, last_activity
        FROM sessions
        WHERE $9::text IS NULL
           OR ($12::boolean AND (last_activity, session_key, api_key) < ($9::timestamp, $10::text, $11::text))
           OR (NOT $12 AND (last_activity, session_key, api_key) > ($9::timestamp, $10, $11))
        ORDER BY CASE WHEN $12 THEN last_activity END DESC,
                 CASE WHEN $12 THEN session_key END DESC,
                 CASE WHEN $12 THEN api_key END DESC,
                 last_activity, session_key, api_key
        LIMIT $13 OFFSET $14
    ) AS page ON TRUE
    ORDER BY CASE WHEN $12 THEN page.last_activity END DESC,
             CASE WHEN $12 THEN page.session_key END DESC,
             CASE WHEN $12 THEN page.api_key END DESC,
             page.last_activity, page.session_key, page.api_key
) AS result
