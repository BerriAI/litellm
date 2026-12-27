WITH result AS (
UPDATE "LiteLLM_ScheduledJobRun"
SET "status" = 'RUNNING', "claimed_by" = $2, "claimed_at" = now(),
    "lease_expires_at" = now() + $3::double precision * interval '1 second'
WHERE "id" = $1 AND "status" = 'PENDING'
RETURNING "id", "job_name"
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
