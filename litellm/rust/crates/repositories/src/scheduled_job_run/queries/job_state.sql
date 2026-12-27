SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT now() AS "now",
EXISTS (SELECT 1 FROM "LiteLLM_ScheduledJobRun" WHERE "lock_group" = $2 AND "status" = 'RUNNING') AS "group_running",
EXISTS (SELECT 1 FROM "LiteLLM_ScheduledJobRun" WHERE "job_name" = $1 AND "status" = 'RUNNING') AS "job_running",
(SELECT max("finished_at") FROM "LiteLLM_ScheduledJobRun"
    WHERE "job_name" = $1 AND "status" IN ('SUCCEEDED', 'FAILED')) AS "last_finished_at",
(SELECT max("scheduled_for") FROM "LiteLLM_ScheduledJobRun"
    WHERE "job_name" = $1 AND "status" NOT IN ('CANCELLED', 'PENDING')) AS "last_scheduled_for"
) AS result
