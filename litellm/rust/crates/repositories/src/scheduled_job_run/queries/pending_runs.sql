SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT "id", "schedule", "scheduled_for" FROM "LiteLLM_ScheduledJobRun"
WHERE "job_name" = $1 AND "status" = 'PENDING'
ORDER BY "scheduled_for", "created_at"
) AS result
