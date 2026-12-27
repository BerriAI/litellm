SELECT to_jsonb(result) || jsonb_build_object('checked_at', to_char(result."checked_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT ON ("model_id", "model_name")
       "health_check_id", "model_name", "model_id", "status",
       "healthy_count", "unhealthy_count", "error_message",
       "response_time_ms", "details", "checked_by",
       "checked_at", "created_at", "updated_at"
FROM "LiteLLM_HealthCheckTable"
WHERE "model_name" = ANY($1)
ORDER BY "model_id" ASC, "model_name" ASC, "checked_at" DESC
) AS result
