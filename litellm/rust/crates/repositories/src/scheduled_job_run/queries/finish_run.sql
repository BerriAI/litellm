UPDATE "LiteLLM_ScheduledJobRun" SET "status" = $3::text::"ScheduledJobRunStatus", "finished_at" = now()
WHERE "id" = $1 AND "claimed_by" = $2 AND "status" = 'RUNNING'
