SELECT written.position AS "position!"
FROM jsonb_array_elements($1::jsonb) WITH ORDINALITY AS record(log, position)
CROSS JOIN LATERAL (
    SELECT row.*, record.position
    FROM jsonb_populate_record(NULL::"LiteLLM_SpendLogs", record.log) AS row
) AS written
JOIN "LiteLLM_SpendLogs" AS stored ON stored."request_id" = written."request_id"
WHERE stored."api_key" = written."api_key"
    AND stored."startTime" = written."startTime"
    AND stored."endTime" = written."endTime"
    AND stored."spend" = written."spend"
    AND stored."total_tokens" = written."total_tokens"
