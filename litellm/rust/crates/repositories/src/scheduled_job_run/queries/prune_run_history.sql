DELETE FROM "LiteLLM_ScheduledJobRun" WHERE "id" IN (
    SELECT "id" FROM "LiteLLM_ScheduledJobRun" WHERE "job_name" = $1 AND "finished_at" IS NOT NULL
    ORDER BY "finished_at" DESC OFFSET $2
)
