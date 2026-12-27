DELETE FROM "LiteLLM_HealthCheckTable"
WHERE ("health_check_id") IN (
    SELECT "health_check_id" FROM "LiteLLM_HealthCheckTable"
    WHERE "checked_at" < $1
    LIMIT $2
)
