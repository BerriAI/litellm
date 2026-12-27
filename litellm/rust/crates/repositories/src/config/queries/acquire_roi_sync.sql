WITH result AS (
    INSERT INTO "LiteLLM_Config" (param_name, param_value, last_run_at)
    VALUES ($1, $2::jsonb, (NOW() AT TIME ZONE 'UTC'))
    ON CONFLICT (param_name) DO UPDATE
    SET param_value = EXCLUDED.param_value, last_run_at = (NOW() AT TIME ZONE 'UTC')
    WHERE ("LiteLLM_Config".last_run_at < (NOW() AT TIME ZONE 'UTC') - INTERVAL '60 seconds'
       OR "LiteLLM_Config".param_value->'status'->>'running' = 'false')
      AND ($3::text::double precision = 0 OR "LiteLLM_Config".last_run_at <= (NOW() AT TIME ZONE 'UTC') - $3::text::double precision * INTERVAL '1 minute')
    RETURNING param_name
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
