DELETE FROM "LiteLLM_Config"
WHERE param_name LIKE $1 || '%' AND last_run_at < ($2::timestamptz AT TIME ZONE 'UTC')
