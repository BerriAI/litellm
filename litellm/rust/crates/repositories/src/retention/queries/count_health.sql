SELECT count(*) AS "remaining!" FROM (
    SELECT "health_check_id" FROM "LiteLLM_HealthCheckTable"
    WHERE "checked_at" < $1
    LIMIT $2
) capped
