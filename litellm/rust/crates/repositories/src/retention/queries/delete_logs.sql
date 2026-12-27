DELETE FROM "LiteLLM_SpendLogs"
WHERE ("request_id", "startTime") IN (
    SELECT "request_id", "startTime" FROM "LiteLLM_SpendLogs"
    WHERE "startTime" < $1
    LIMIT $2
)
