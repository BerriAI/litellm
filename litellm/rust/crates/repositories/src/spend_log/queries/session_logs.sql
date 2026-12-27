SELECT to_jsonb(result) || jsonb_build_object('startTime', to_char(result."startTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'endTime', to_char(result."endTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'completionStartTime', to_char(result."completionStartTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT
    request_id, call_type, api_key, spend, total_tokens,
    prompt_tokens, completion_tokens, "startTime", "endTime",
    "completionStartTime", model, model_id, model_group,
    custom_llm_provider, api_base, "user", metadata,
    cache_hit, cache_key, request_tags, team_id,
    organization_id, end_user, requester_ip_address,
    session_id, status, mcp_namespaced_tool_name, agent_id
FROM "LiteLLM_SpendLogs"
WHERE session_id = $1 AND ($4::boolean OR "user" = $5::text OR team_id = ANY($6::text[]))
ORDER BY "startTime" DESC
LIMIT $2 OFFSET $3
) AS result
