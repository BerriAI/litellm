WITH result AS (
    UPDATE "LiteLLM_Config"
    SET param_value = jsonb_set(param_value, '{status}', $3::jsonb), last_run_at = (NOW() AT TIME ZONE 'UTC')
    WHERE param_name = $1 AND param_value->>'owner' = $2
      AND param_value->>'cancel' = 'false'
      AND param_value->'status'->>'running' = 'true'
      AND last_run_at >= (NOW() AT TIME ZONE 'UTC') - INTERVAL '60 seconds'
    RETURNING param_name
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
