INSERT INTO "LiteLLM_ScheduledJobRun" ("id", "job_name", "lock_group", "schedule", "scheduled_for")
VALUES ($1, $2, $3, $4, $5::text::timestamptz)
