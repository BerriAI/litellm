SELECT to_jsonb(result) || jsonb_build_object('startTime', to_char(result."startTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'endTime', to_char(result."endTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'completionStartTime', to_char(result."completionStartTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
    SELECT chosen.* FROM (
        SELECT DISTINCT ON (COALESCE(NULLIF(session_id, ''), request_id), api_key)
               request_id, call_type, api_key, spend, total_tokens, prompt_tokens, completion_tokens,
               "startTime", "endTime", "completionStartTime", model, model_id, model_group,
               custom_llm_provider, api_base, "user", metadata, cache_hit, cache_key, request_tags,
               team_id, organization_id, end_user, requester_ip_address, session_id, status,
               mcp_namespaced_tool_name, agent_id, litellm_call_id,
               COALESCE(request_duration_ms, (EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000)::integer) AS request_duration_ms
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
        ORDER BY COALESCE(NULLIF(session_id, ''), request_id), api_key, (call_type = 'asend_message') DESC,
                 CASE WHEN call_type = 'asend_message' THEN "endTime" END DESC NULLS LAST,
                 call_type IN ('call_mcp_tool', 'list_mcp_tools'), "startTime" DESC, request_id
    ) AS chosen
    LEFT JOIN LATERAL (
        SELECT SUM(calls.spend) AS session_sort_spend
        FROM "LiteLLM_SpendLogs" AS calls
        WHERE $8::text = 'spend' AND calls.session_id = chosen.session_id AND calls.api_key = chosen.api_key
          AND ($4 IS NULL OR calls.organization_id = ANY($4))
    ) AS totals ON chosen.session_id <> '' AND $8 = 'spend'
    WHERE (($1 ->> 'session_status') IS NULL OR COALESCE(status, 'success') = ($1 ->> 'session_status'))
    ORDER BY (request_id = ($1 ->> 'request_id')) DESC,
             CASE WHEN $8::text = 'startTime' AND $9::boolean THEN "startTime" END DESC,
             CASE WHEN $8::text = 'startTime' AND NOT $9::boolean THEN "startTime" END ASC,
             CASE WHEN $8::text = 'endTime' AND $9::boolean THEN "endTime" END DESC,
             CASE WHEN $8::text = 'endTime' AND NOT $9::boolean THEN "endTime" END ASC,
             CASE WHEN $8::text = 'total_tokens' AND $9::boolean THEN total_tokens END DESC,
             CASE WHEN $8::text = 'total_tokens' AND NOT $9::boolean THEN total_tokens END ASC,
             CASE WHEN $8::text = 'spend' AND $9::boolean THEN COALESCE(session_sort_spend, chosen.spend) END DESC,
             CASE WHEN $8::text = 'spend' AND NOT $9::boolean THEN COALESCE(session_sort_spend, chosen.spend) END ASC,
             CASE WHEN $8::text = 'model' AND $9::boolean THEN model END DESC,
             CASE WHEN $8::text = 'model' AND NOT $9::boolean THEN model END ASC,
             CASE WHEN $8::text = 'request_duration_ms' AND $9::boolean THEN request_duration_ms END DESC,
             CASE WHEN $8::text = 'request_duration_ms' AND NOT $9::boolean THEN request_duration_ms END ASC,
             CASE WHEN $8::text = 'ttft_ms' AND $9::boolean THEN CASE WHEN "completionStartTime" <> "endTime" THEN "completionStartTime" - "startTime" END END DESC NULLS LAST,
             CASE WHEN $8::text = 'ttft_ms' AND NOT $9::boolean THEN CASE WHEN "completionStartTime" <> "endTime" THEN "completionStartTime" - "startTime" END END ASC NULLS LAST,
             request_id
    LIMIT $10 OFFSET $11
) AS result
