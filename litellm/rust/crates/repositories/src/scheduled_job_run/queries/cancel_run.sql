UPDATE "LiteLLM_ScheduledJobRun" SET "status" = 'CANCELLED', "finished_at" = now()
WHERE "id" = $1 AND "status" = 'PENDING'
