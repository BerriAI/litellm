DELETE FROM "LiteLLM_SpendLogToolIndex"
WHERE ("request_id", "tool_name") IN (
    SELECT "request_id", "tool_name" FROM "LiteLLM_SpendLogToolIndex"
    WHERE "start_time" < $1
    LIMIT $2
)
