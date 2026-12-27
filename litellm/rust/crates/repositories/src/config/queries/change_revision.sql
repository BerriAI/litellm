UPDATE "LiteLLM_Config" SET param_value = $2::jsonb, last_run_at = (statement_timestamp() AT TIME ZONE 'UTC')
WHERE param_name = $1 AND COALESCE((param_value->>'revision')::int, 0) = $3::int
