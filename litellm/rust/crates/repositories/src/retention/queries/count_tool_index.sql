SELECT count(*) AS "remaining!" FROM (
    SELECT "request_id", "tool_name" FROM "LiteLLM_SpendLogToolIndex"
    WHERE "start_time" < $1
    LIMIT $2
) capped
