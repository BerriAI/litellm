UPDATE "LiteLLM_Config" AS r
SET "last_run_at" = ($4::timestamptz AT TIME ZONE 'UTC')
WHERE r."param_name" = $1
  AND r."last_run_at" IS NOT DISTINCT FROM ($2::timestamptz AT TIME ZONE 'UTC')
  AND r."param_value" IS NOT DISTINCT FROM $3::jsonb
