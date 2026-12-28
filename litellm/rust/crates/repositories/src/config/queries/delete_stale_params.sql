DELETE FROM "LiteLLM_Config"
WHERE starts_with(param_name, $1) AND last_run_at < ($2::timestamptz AT TIME ZONE 'UTC')
