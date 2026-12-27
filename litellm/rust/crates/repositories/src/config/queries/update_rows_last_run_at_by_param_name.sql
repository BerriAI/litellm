UPDATE "LiteLLM_Config" AS r
SET "last_run_at" = ($2::timestamptz AT TIME ZONE 'UTC')
WHERE r."param_name" = $1
