INSERT INTO "LiteLLM_Config" (param_name, param_value, last_run_at)
SELECT $1, $2::jsonb, (statement_timestamp() AT TIME ZONE 'UTC') WHERE $3::int = 0
ON CONFLICT (param_name) DO UPDATE
SET param_value = EXCLUDED.param_value, last_run_at = (statement_timestamp() AT TIME ZONE 'UTC')
WHERE COALESCE(("LiteLLM_Config".param_value->>'revision')::int, 0) = $3::int
