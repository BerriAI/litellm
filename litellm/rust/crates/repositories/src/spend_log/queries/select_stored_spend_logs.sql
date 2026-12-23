SELECT stored."request_id" AS "request_id!"
FROM jsonb_populate_recordset(NULL::"LiteLLM_SpendLogs", $1::jsonb) AS written
JOIN "LiteLLM_SpendLogs" AS stored ON stored."request_id" = written."request_id"
WHERE stored."api_key" = written."api_key"
    AND stored."startTime" = written."startTime"
    AND stored."endTime" = written."endTime"
    AND stored."spend" = written."spend"
    AND stored."total_tokens" = written."total_tokens"
