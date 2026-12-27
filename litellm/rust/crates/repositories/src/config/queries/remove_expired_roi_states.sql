DELETE FROM "LiteLLM_Config" WHERE starts_with(param_name, $1) AND last_run_at < (NOW() AT TIME ZONE 'UTC') - INTERVAL '20 minutes'
