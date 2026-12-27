INSERT INTO "LiteLLM_HealthCheckTable" AS r ("health_check_id", "model_name", "model_id", "status", "healthy_count", "unhealthy_count", "error_message", "response_time_ms", "details", "checked_by", "checked_at", "created_at", "updated_at")
SELECT CASE WHEN $1::jsonb ? 'health_check_id' THEN v."health_check_id" ELSE gen_random_uuid()::text END,
        v."model_name",
        v."model_id",
        v."status",
        CASE WHEN $1::jsonb ? 'healthy_count' THEN v."healthy_count" ELSE 0 END,
        CASE WHEN $1::jsonb ? 'unhealthy_count' THEN v."unhealthy_count" ELSE 0 END,
        v."error_message",
        v."response_time_ms",
        ($1::jsonb ->> 'details')::jsonb,
        v."checked_by",
        CASE WHEN $1::jsonb ? 'checked_at' THEN v."checked_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_HealthCheckTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'details', r."details"::text,
    'checked_at', to_char(r."checked_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
