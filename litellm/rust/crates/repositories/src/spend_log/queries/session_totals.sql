SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT s.*, COALESCE(m.session_models, ARRAY[]::text[]) AS session_models
FROM (
    SELECT session_id, api_key,
           COUNT(*)::int AS session_total_count,
           COALESCE(SUM(spend), 0)::double precision AS session_total_spend,
           COALESCE(SUM(
               COALESCE(
                   request_duration_ms,
                   (EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000)::INTEGER
               )
           ), 0)::bigint AS session_total_duration_ms,
           COUNT(*) FILTER (
               WHERE call_type IN ('call_mcp_tool', 'list_mcp_tools')
           )::int AS mcp_tool_call_count,
           COALESCE(SUM(spend) FILTER (
               WHERE call_type IN ('call_mcp_tool', 'list_mcp_tools')
           ), 0)::double precision AS mcp_tool_call_spend,
           COUNT(*) FILTER (WHERE LOWER(cache_hit) = 'true')::int AS session_cache_hit_count,
           COUNT(*) FILTER (
               WHERE call_type NOT IN ('call_mcp_tool', 'list_mcp_tools') AND call_type != 'asend_message'
           )::int AS session_llm_count,
           COUNT(*) FILTER (WHERE call_type = 'asend_message')::int AS session_agent_count,
           COALESCE(SUM(prompt_tokens), 0)::bigint AS session_total_prompt_tokens,
           COALESCE(SUM(completion_tokens), 0)::bigint AS session_total_completion_tokens,
           COALESCE(SUM(total_tokens), 0)::bigint AS session_total_tokens
    FROM "LiteLLM_SpendLogs"
    WHERE session_id = ANY($1::text[])
      AND api_key = ANY($2::text[])
      AND ($5::text[] IS NULL OR organization_id = ANY($5))
    GROUP BY session_id, api_key
) s
LEFT JOIN LATERAL (
    SELECT ARRAY_AGG(d.model ORDER BY d.model) AS session_models
    FROM (
        SELECT DISTINCT LEFT(model, $3::int) AS model
        FROM "LiteLLM_SpendLogs"
        WHERE session_id = s.session_id
          AND api_key = s.api_key
          AND ($5::text[] IS NULL OR organization_id = ANY($5))
          AND model IS NOT NULL AND model <> ''
        ORDER BY 1
        LIMIT $4::int
    ) d
) m ON TRUE
) AS result
