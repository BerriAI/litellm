SELECT count(*) AS "remaining!" FROM (
    SELECT "request_id", "startTime" FROM "LiteLLM_SpendLogs"
    WHERE "startTime" < $1
    LIMIT $2
) capped
