WITH result AS (
UPDATE "LiteLLM_ScheduledJobRun"
SET "status" = 'FAILED', "finished_at" = now()
WHERE "lock_group" = $1 AND "status" = 'RUNNING' AND "lease_expires_at" < now()
RETURNING "id", "job_name"
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
