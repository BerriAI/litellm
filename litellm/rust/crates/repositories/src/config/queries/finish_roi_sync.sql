WITH owned AS (
    SELECT param_name FROM "LiteLLM_Config"
    WHERE param_name = $1 AND param_value->>'owner' = $2
      AND last_run_at >= (NOW() AT TIME ZONE 'UTC') - INTERVAL '60 seconds'
      AND ($4::text IS NULL OR param_value->>'cancel' = 'false')
    FOR UPDATE
), report_write AS (
    INSERT INTO "LiteLLM_Config" (param_name, param_value)
    SELECT $5, $4::jsonb FROM owned WHERE $4::text IS NOT NULL
    ON CONFLICT (param_name) DO UPDATE SET param_value = EXCLUDED.param_value
), cache_cleanup AS (
    DELETE FROM "LiteLLM_Config" cached
    WHERE starts_with(cached.param_name, 'roi_calculator_pull_')
      AND EXISTS (SELECT 1 FROM owned) AND $4::text IS NOT NULL
      AND EXISTS (
          SELECT 1 FROM jsonb_array_elements($4::jsonb->'pulls') pull
          WHERE pull->>'url' = cached.param_value->>'url'
            AND pull->'estimate'->>'status' = 'estimated'
            AND pull->>'cache_key' IS NOT NULL
            AND cached.param_name <> 'roi_calculator_pull_' || (pull->>'cache_key')
      )
)
UPDATE "LiteLLM_Config" SET param_value = jsonb_set(param_value, '{status}', $3::jsonb),
    last_run_at = (NOW() AT TIME ZONE 'UTC')
WHERE param_name IN (SELECT param_name FROM owned)
RETURNING jsonb_build_object('param_name', param_name) AS "row!: crate::RawJson"
