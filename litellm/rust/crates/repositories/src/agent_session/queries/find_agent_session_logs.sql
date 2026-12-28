SELECT "startTime" AS start_time,
       call_type,
       COALESCE(NULLIF(model_group, ''), NULLIF(model, '')) AS model,
       mcp_namespaced_tool_name,
       status,
       metadata -> 'error_information' ->> 'error_code' AS error_code,
       spend
FROM "LiteLLM_SpendLogs"
WHERE api_key = $1
ORDER BY "startTime" DESC
LIMIT $2
